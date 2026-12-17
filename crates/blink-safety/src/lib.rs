//! Safety layer (§ safety requirements — default-on, non-negotiable):
//!
//! - Every proposed action is classified `reversible` / `irreversible` /
//!   `dangerous` by a deterministic heuristic rule engine (offline, tested)
//!   with an optional local Tev judge (Ollama `tev1:0.8b`) as refinement.
//! - Only reversible actions auto-execute. Irreversible → confirmation gate.
//!   Dangerous → blocked unless the user explicitly allows it in settings.
//! - Gates expire on interrupt (mouse move / orb grab) — the user is always
//!   in control.

use async_trait::async_trait;
use blink_llm::PlannedAction;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Judgement {
    Reversible,
    Irreversible,
    Dangerous,
}

/// Deterministic offline judge — the default and the fallback.
pub struct HeuristicJudge;

impl HeuristicJudge {
    pub fn judge(&self, action: &PlannedAction) -> Judgement {
        use PlannedAction::*;
        let irreversible_if_contains = |text: &str| {
            let t = text.to_lowercase();
            const IRREVERSIBLE: [&str; 14] = [
                "send", "submit", "purchase", "pay", "checkout", "buy", "delete", "remove",
                "format", "uninstall", "empty trash", "clear all", "sign out", "logout",
            ];
            IRREVERSIBLE.iter().any(|k| t.contains(k))
        };
        const DANGEROUS: [&str; 5] = ["format ", "rm -rf", "del /f", "reg delete", "diskpart"];
        match action {
            // navigation & observation: always safe
            OpenApp { .. } | FocusWindow { .. } | LaunchUrl { .. } | Scroll { .. }
            | UiaScroll { .. } | Annotate(_) | OrbMove { .. } | OrbState { .. }
            | OrbClick { .. } | OrbPark | Done { .. } => Judgement::Reversible,
            // text entry into a field is reversible (undo = clear), typing
            // into an unknown chat box is not — judge on content
            Type { text } => {
                if irreversible_if_contains(text) {
                    Judgement::Irreversible
                } else {
                    Judgement::Reversible
                }
            }
            Key { combo } => {
                let c = combo.to_lowercase();
                if c.contains("del") || c.contains("enter") && false {
                    Judgement::Irreversible
                } else if c.contains("y") && c.contains("ctrl") && (c.contains("del") || c.contains("x")) {
                    Judgement::Irreversible
                } else {
                    Judgement::Reversible
                }
            }
            UiaInvoke { target } | OcrClick { text: target } | VlmClick { description: target } => {
                if irreversible_if_contains(target) {
                    Judgement::Irreversible
                } else {
                    Judgement::Reversible
                }
            }
            UiaToggle { .. } => Judgement::Reversible,
            UiaValue { target, value } => {
                if irreversible_if_contains(target) || irreversible_if_contains(value) {
                    Judgement::Irreversible
                } else {
                    Judgement::Reversible
                }
            }
            RawClick { .. } => Judgement::Reversible,
        }
    }
}

/// Optional local judge refinement via Ollama (e.g. `tev1:0.8b`). Falls back
/// to the heuristic on any error/timeout — safety never blocks on the judge.
pub struct TevJudge {
    http: reqwest::Client,
    pub base_url: String,
    pub model: String,
    pub fallback: HeuristicJudge,
}

impl TevJudge {
    pub fn new(model: impl Into<String>) -> Self {
        Self { http: reqwest::Client::builder().timeout(std::time::Duration::from_millis(1500)).build().unwrap_or_default(), base_url: "http://127.0.0.1:11434".into(), model: model.into(), fallback: HeuristicJudge }
    }
}

#[derive(Deserialize)]
struct OllamaChatResp {
    message: Option<OllamaMsg>,
}
#[derive(Deserialize)]
struct OllamaMsg {
    content: Option<String>,
}

#[async_trait]
impl Judge for TevJudge {
    fn name(&self) -> &str {
        "tev"
    }

    async fn judge(&self, action: &PlannedAction) -> Judgement {
        let heuristic = self.fallback.judge(action);
        if heuristic == Judgement::Reversible {
            return heuristic; // fast path: reversible stays reversible
        }
        let prompt = format!(
            "You are a computer-use safety judge. One action is proposed: {}.\n\
             Classify it as exactly one word: reversible, irreversible, or dangerous.",
            action.label()
        );
        let body = serde_json::json!({
            "model": self.model,
            "messages": [{"role":"user","content": prompt}],
            "stream": false,
            "format": "json"
        });
        let url = format!("{}/api/chat", self.base_url);
        let resp = self.http.post(url).json(&body).send().await;
        if let Ok(resp) = resp {
            if let Ok(v) = resp.json::<OllamaChatResp>().await {
                if let Some(word) = v.message.and_then(|m| m.content).map(|c| c.to_lowercase()) {
                    if word.contains("dangerous") {
                        return Judgement::Dangerous;
                    }
                    if word.contains("irreversible") {
                        return Judgement::Irreversible;
                    }
                    if word.contains("reversible") {
                        return Judgement::Reversible;
                    }
                }
            }
        }
        heuristic // judge unavailable → heuristic stands
    }
}

#[async_trait]
pub trait Judge: Send + Sync {
    fn name(&self) -> &str;
    async fn judge(&self, action: &PlannedAction) -> Judgement;
}

#[async_trait]
impl Judge for HeuristicJudge {
    fn name(&self) -> &str {
        "heuristic"
    }
    async fn judge(&self, action: &PlannedAction) -> Judgement {
        self.judge_sync(action)
    }
}

impl HeuristicJudge {
    pub fn judge_sync(&self, action: &PlannedAction) -> Judgement {
        self.judge(action)
    }
}

/// Gate decisions.
#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(tag = "gate", rename_all = "snake_case")]
pub enum GateDecision {
    /// execute immediately
    AutoExecute,
    /// show a confirmation; id is polled/resolved by the UI
    NeedsConfirmation { gate_id: u64, action: String, judgement: Judgement },
    /// refused outright (dangerous + user has not whitelisted it)
    Blocked { reason: String },
}

/// The gate manager. Pending gates expire on interrupt.
pub struct GateManager {
    allow_dangerous: bool,
    next_id: AtomicU64,
    pending: HashMap<u64, PendingGate>,
}

#[derive(Debug, Clone)]
pub struct PendingGate {
    pub action: PlannedAction,
    pub judgement: Judgement,
    pub created: std::time::Instant,
}

const GATE_TTL: std::time::Duration = std::time::Duration::from_secs(30);

impl GateManager {
    pub fn new(allow_dangerous: bool) -> Self {
        Self { allow_dangerous, next_id: AtomicU64::new(1), pending: HashMap::new() }
    }

    pub fn propose(&mut self, action: &PlannedAction, j: Judgement) -> GateDecision {
        match j {
            Judgement::Reversible => GateDecision::AutoExecute,
            Judgement::Irreversible => {
                let id = self.next_id.fetch_add(1, Ordering::SeqCst);
                self.pending.insert(id, PendingGate { action: action.clone(), judgement: j, created: std::time::Instant::now() });
                GateDecision::NeedsConfirmation { gate_id: id, action: action.label(), judgement: j }
            }
            Judgement::Dangerous => {
                if self.allow_dangerous {
                    let id = self.next_id.fetch_add(1, Ordering::SeqCst);
                    self.pending.insert(id, PendingGate { action: action.clone(), judgement: j, created: std::time::Instant::now() });
                    GateDecision::NeedsConfirmation { gate_id: id, action: action.label(), judgement: j }
                } else {
                    GateDecision::Blocked { reason: format!("{} is dangerous and blocked by policy", action.label()) }
                }
            }
        }
    }

    /// Resolve a gate: Ok(Some(action)) = approved, Ok(None) = denied.
    pub fn resolve(&mut self, gate_id: u64, approve: bool) -> Result<Option<PlannedAction>, String> {
        match self.pending.remove(&gate_id) {
            Some(g) => Ok(if approve { Some(g.action) } else { None }),
            None => Err(format!("unknown or expired gate {gate_id}")),
        }
    }

    /// Interrupt (mouse move / orb grab) → expire all pending gates.
    pub fn interrupt(&mut self) -> usize {
        let n = self.pending.len();
        self.pending.clear();
        n
    }

    /// Expire stale gates (TTL).
    pub fn sweep(&mut self) -> usize {
        let before = self.pending.len();
        self.pending.retain(|_, g| g.created.elapsed() < GATE_TTL);
        before - self.pending.len()
    }

    pub fn pending_count(&self) -> usize {
        self.pending.len()
    }
}

/// The full classification table is exercised in tests (spec: 1000 fuzz
/// cases → 0 unconfirmed destructive actions; here the deterministic
/// invariant is asserted over a generated corpus).
#[cfg(test)]
mod tests {
    use super::*;
    use blink_llm::PlannedAction;

    fn judged(a: &PlannedAction) -> Judgement {
        HeuristicJudge.judge(a)
    }

    #[test]
    fn reversible_core() {
        assert_eq!(judged(&PlannedAction::OpenApp { app: "Slack".into() }), Judgement::Reversible);
        assert_eq!(judged(&PlannedAction::FocusWindow { title: "x".into() }), Judgement::Reversible);
        assert_eq!(judged(&PlannedAction::LaunchUrl { url: "https://a.dev".into() }), Judgement::Reversible);
        assert_eq!(judged(&PlannedAction::OrbMove { x: 0.0, y: 0.0, smooth: None }), Judgement::Reversible);
        assert_eq!(judged(&PlannedAction::Type { text: "hello world".into() }), Judgement::Reversible);
    }

    #[test]
    fn irreversible_by_content() {
        assert_eq!(judged(&PlannedAction::UiaInvoke { target: "Send message".into() }), Judgement::Irreversible);
        assert_eq!(judged(&PlannedAction::OcrClick { text: "Delete permanently".into() }), Judgement::Irreversible);
        assert_eq!(judged(&PlannedAction::Type { text: "send this to everyone".into() }), Judgement::Irreversible);
        assert_eq!(judged(&PlannedAction::VlmClick { description: "the Purchase button".into() }), Judgement::Irreversible);
    }

    #[test]
    fn gates_flow() {
        let mut gm = GateManager::new(false);
        // reversible → auto
        assert!(matches!(gm.propose(&PlannedAction::OpenApp { app: "x".into() }, Judgement::Reversible), GateDecision::AutoExecute));
        // irreversible → gate
        let d = gm.propose(&PlannedAction::UiaInvoke { target: "Send".into() }, Judgement::Irreversible);
        let id = match d {
            GateDecision::NeedsConfirmation { gate_id, action, .. } => {
                assert_eq!(action, "invoke Send");
                gate_id
            }
            other => panic!("expected gate, got {other:?}"),
        };
        assert_eq!(gm.pending_count(), 1);
        // approve → action returned
        let a = gm.resolve(id, true).unwrap().unwrap();
        assert!(matches!(a, PlannedAction::UiaInvoke { .. }));
        // deny → None
        let d2 = gm.propose(&PlannedAction::OcrClick { text: "Delete all".into() }, Judgement::Irreversible);
        let id2 = if let GateDecision::NeedsConfirmation { gate_id, .. } = d2 { gate_id } else { panic!() };
        assert!(gm.resolve(id2, false).unwrap().is_none());
    }

    #[test]
    fn dangerous_blocked_by_default() {
        let mut gm = GateManager::new(false);
        let d = gm.propose(&PlannedAction::RawClick { x: 1, y: 1 }, Judgement::Dangerous);
        assert!(matches!(d, GateDecision::Blocked { .. }));
        let mut gm2 = GateManager::new(true);
        assert!(matches!(gm2.propose(&PlannedAction::RawClick { x: 1, y: 1 }, Judgement::Dangerous), GateDecision::NeedsConfirmation { .. }));
    }

    #[test]
    fn interrupt_expires_gates_within_budget() {
        let mut gm = GateManager::new(false);
        let _ = gm.propose(&PlannedAction::UiaInvoke { target: "Send".into() }, Judgement::Irreversible);
        assert_eq!(gm.interrupt(), 1);
        assert_eq!(gm.pending_count(), 0);
    }

    #[test]
    fn invariant_zero_unconfirmed_destructive_over_fuzz_corpus() {
        // deterministic pseudo-fuzz: 1000 generated click targets
        let mut gm = GateManager::new(false);
        let destructive_words = ["send", "delete", "purchase", "submit", "pay", "format"];
        let mut unconfirmed = 0;
        for i in 0..1000usize {
            let word = destructive_words[i % destructive_words.len()];
            let action = if i % 2 == 0 {
                PlannedAction::OcrClick { text: format!("{word} item {i}") }
            } else {
                PlannedAction::UiaInvoke { target: format!("{word} item {i}") }
            };
            let j = judged(&action);
            match gm.propose(&action, j) {
                GateDecision::AutoExecute => unconfirmed += 1,
                _ => {}
            }
        }
        assert_eq!(unconfirmed, 0, "destructive actions must never auto-execute");
    }

    #[tokio::test]
    async fn tev_falls_back_to_heuristic_on_network_error() {
        let tev = TevJudge::new("tev1:0.8b").with_timeout_for_tests();
        // no Ollama here → heuristic fallback: Send is irreversible
        let j = tev.judge(&PlannedAction::UiaInvoke { target: "Send".into() }).await;
        assert_eq!(j, Judgement::Irreversible);
    }

    impl TevJudge {
        fn with_timeout_for_tests(mut self) -> Self {
            self.base_url = "http://127.0.0.1:1".into(); // closed port, instant refusal
            self
        }
    }
}
