//! Speculative execution: **start on the first verb, commit on the final
//! transcript, roll back on redirect.**
//!
//! While the user is still speaking, the intent router keeps emitting
//! partials. When a warmable verb (open/focus/launch-url) clears the
//! confidence bar, the speculator issues a [`WarmAction`] — the shell runs
//! it immediately (launch/focus are reversible). On the final transcript the
//! warm action is committed with an undo receipt. If the user redirects
//! ("no wait, open slack"), the warm action is rolled back via its undo
//! receipt and the new intent is warmed instead.

use blink_intent::{Intent, IntentRouter};
use blink_llm::PlannedAction;
use serde::Serialize;
use std::time::Instant;

/// One undo receipt (§ safety: every action emits an undo receipt).
#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum UndoReceipt {
    LaunchedApp { app: String },
    FocusedWindow { previous: Option<String> },
    OpenedUrl { url: String },
    TypedText { chars: usize },
    CreatedAnnotation,
    Clicked { x: i32, y: i32 },
    NoUndo { reason: String },
}

impl UndoReceipt {
    /// Human description for the HUD ("undo" button).
    pub fn describe(&self) -> String {
        match self {
            UndoReceipt::LaunchedApp { app } => format!("launched {app}"),
            UndoReceipt::FocusedWindow { previous } => match previous {
                Some(p) => format!("focused window (was: {p})"),
                None => "focused a window".into(),
            },
            UndoReceipt::OpenedUrl { url } => format!("opened {url}"),
            UndoReceipt::TypedText { chars } => format!("typed {chars} chars"),
            UndoReceipt::CreatedAnnotation => "drew an annotation".into(),
            UndoReceipt::Clicked { x, y } => format!("clicked ({x},{y})"),
            UndoReceipt::NoUndo { reason } => format!("no undo: {reason}"),
        }
    }
}

/// A warm action issued from a partial transcript.
#[derive(Debug, Clone)]
pub struct WarmAction {
    pub intent: Intent,
    pub planned: PlannedAction,
    pub at: Instant,
}

/// State of the speculative pipeline.
#[derive(Debug, Clone, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SpecState {
    #[default]
    Idle,
    /// warm action issued from a partial — reversible, will roll back
    Warmed { verb: String, target: String },
    /// final transcript committed the plan
    Committed { steps: usize },
    /// redirect rolled the warm action back
    RolledBack { verb: String, target: String },
}

pub struct Speculator {
    router: IntentRouter,
    warm: Option<WarmAction>,
    receipts: Vec<UndoReceipt>,
    pub state: SpecState,
}

impl Speculator {
    pub fn new(router: IntentRouter) -> Self {
        Self { router, warm: None, receipts: Vec::new(), state: SpecState::Idle }
    }

    pub fn router(&self) -> &IntentRouter {
        &self.router
    }

    pub fn receipts(&self) -> &[UndoReceipt] {
        &self.receipts
    }

    /// A partial transcript arrived. Returns Some(warm action) the moment a
    /// warmable intent clears the bar — even mid-sentence.
    pub fn on_partial(&mut self, partial: &str, confidence_bar: f32) -> Option<WarmAction> {
        // Redirect: cancel whatever is warm and let the caller replan.
        if IntentRouter::is_redirect(partial) {
            if let Some(w) = self.take_warm() {
                self.state = SpecState::RolledBack { verb: format!("{:?}", w.intent.verb).to_lowercase(), target: w.intent.target.clone().unwrap_or_default() };
                return None;
            }
            return None;
        }
        for intent in self.router.route(partial, false) {
            if !intent.verb.is_warmable() || !intent.is_actionable(confidence_bar) {
                continue;
            }
            // Same target already warm → don't re-issue.
            if let Some(w) = &self.warm {
                if w.intent.verb == intent.verb && w.intent.target == intent.target {
                    return None;
                }
            }
            let planned = intent_to_planned(&intent)?;
            let warm = WarmAction { intent: intent.clone(), planned, at: Instant::now() };
            self.warm = Some(warm.clone());
            self.state = SpecState::Warmed {
                verb: format!("{:?}", intent.verb).to_lowercase(),
                target: intent.target.clone().unwrap_or_default(),
            };
            return Some(warm);
        }
        None
    }

    /// The final transcript arrived: commit. Returns the full ordered plan:
    /// the warm action first (already executed by the shell), then the rest.
    pub fn on_final(&mut self, final_text: &str) -> Vec<PlannedAction> {
        let intents = self.router.route(final_text, true);
        let mut plan = Vec::new();
        let mut first = true;
        for intent in &intents {
            if intent.verb == blink_intent::Verb::Stop {
                plan.clear();
                self.take_warm();
                self.state = SpecState::Idle;
                return vec![PlannedAction::Done { summary: "stopped".into() }];
            }
            if let Some(planned) = intent_to_planned(intent) {
                if first && intent.verb.is_warmable() {
                    if let Some(w) = &self.warm {
                        if w.intent.target == intent.target {
                            // warm action already executed — keep it, no duplicate
                            plan.push(w.planned.clone());
                            first = false;
                            continue;
                        }
                    }
                }
                first = false;
                plan.push(planned);
            }
        }
        // orb dressing: move+state before the first critical step (§3.1)
        if !plan.is_empty() {
            let mut dressed = vec![
                PlannedAction::OrbState { state: blink_orb::state::OrbState::Acting },
            ];
            dressed.extend(plan);
            dressed.push(PlannedAction::OrbState { state: blink_orb::state::OrbState::Idle });
            dressed.push(PlannedAction::Done { summary: describe(&dressed) });
            self.receipts = dressed.iter().filter_map(receipt_for).collect();
            self.warm = None;
            self.state = SpecState::Committed { steps: dressed.len() };
            return dressed;
        }
        self.state = SpecState::Idle;
        vec![]
    }

    /// Redirect after commit → undo everything we did, newest first.
    pub fn rollback(&mut self) -> Vec<UndoReceipt> {
        let out = self.receipts.drain(..).rev().collect();
        self.take_warm();
        self.state = SpecState::Idle;
        out
    }

    /// Record a receipt from the executor (shell calls after each action).
    pub fn record(&mut self, r: UndoReceipt) {
        self.receipts.push(r);
    }

    fn take_warm(&mut self) -> Option<WarmAction> {
        self.warm.take()
    }
}

fn describe(plan: &[PlannedAction]) -> String {
    let critical: Vec<String> = plan
        .iter()
        .filter(|a| !a.is_visual_only())
        .map(|a| a.label())
        .collect();
    if critical.is_empty() {
        "nothing to do".into()
    } else {
        critical.join(", ")
    }
}

/// Map a warmable intent to its planned action.
pub fn intent_to_planned(intent: &Intent) -> Option<PlannedAction> {
    match intent.verb {
        blink_intent::Verb::Open => intent.matched_app.clone().or_else(|| intent.target.clone()).map(|app| PlannedAction::OpenApp { app }),
        blink_intent::Verb::Focus => intent.matched_app.clone().or_else(|| intent.target.clone()).map(|t| PlannedAction::FocusWindow { title: t }),
        blink_intent::Verb::LaunchUrl => intent.target.clone().map(|url| PlannedAction::LaunchUrl { url }),
        _ => None,
    }
}

/// The receipt the executor should record for an action (shell helper).
pub fn receipt_for(a: &PlannedAction) -> Option<UndoReceipt> {
    match a {
        PlannedAction::OpenApp { app } => Some(UndoReceipt::LaunchedApp { app: app.clone() }),
        PlannedAction::FocusWindow { title: _ } => Some(UndoReceipt::FocusedWindow { previous: None }),
        PlannedAction::LaunchUrl { url } => Some(UndoReceipt::OpenedUrl { url: url.clone() }),
        PlannedAction::Type { text } => Some(UndoReceipt::TypedText { chars: text.chars().count() }),
        PlannedAction::Annotate(_) => Some(UndoReceipt::CreatedAnnotation),
        PlannedAction::RawClick { x, y } => Some(UndoReceipt::Clicked { x: *x, y: *y }),
        PlannedAction::OrbClick { x, y } => Some(UndoReceipt::Clicked { x: *x as i32, y: *y as i32 }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blink_intent::IntentRouter;

    fn spec() -> Speculator {
        Speculator::new(IntentRouter::new(vec!["Notion".into(), "Slack".into(), "Terminal".into()]))
    }

    #[test]
    fn partial_warms_reversible_target() {
        let mut s = spec();
        let warm = s.on_partial("open notion", 0.45).expect("should warm on partial");
        assert_eq!(warm.intent.matched_app.as_deref(), Some("Notion"));
        assert!(matches!(warm.planned, PlannedAction::OpenApp { .. }));
        assert!(matches!(s.state, SpecState::Warmed { .. }));
    }

    #[test]
    fn short_partial_does_not_warm() {
        let mut s = spec();
        assert!(s.on_partial("ope", 0.45).is_none());
    }

    #[test]
    fn redirect_cancels_warm() {
        let mut s = spec();
        let _ = s.on_partial("open notion", 0.45);
        let warm2 = s.on_partial("open notion no wait open slack", 0.45);
        assert!(warm2.is_none(), "redirect must not double-warm in the same call");
        assert!(matches!(s.state, SpecState::RolledBack { .. }));
        // next partial warms the new target
        let w = s.on_partial("open slack", 0.45).expect("new target warms");
        assert_eq!(w.intent.matched_app.as_deref(), Some("Slack"));
    }

    #[test]
    fn final_commits_without_duplicating_warm() {
        let mut s = spec();
        let w = s.on_partial("open notion", 0.45).unwrap();
        let plan = s.on_final("open notion and open terminal");
        let critical: Vec<&PlannedAction> = plan.iter().filter(|a| !a.is_visual_only()).collect();
        assert_eq!(critical[0], &w.planned, "warm action reused, not re-planned");
        assert!(matches!(critical[1], PlannedAction::OpenApp { ref app } if app == "Terminal"));
        assert!(matches!(s.state, SpecState::Committed { .. }));
        assert!(s.receipts().len() >= 2, "every action has a receipt");
    }

    #[test]
    fn stop_verb_aborts_plan() {
        let mut s = spec();
        let _ = s.on_partial("open notion", 0.45);
        let plan = s.on_final("stop");
        assert_eq!(plan.len(), 1);
        assert!(matches!(plan[0], PlannedAction::Done { .. }));
        assert!(matches!(s.state, SpecState::Idle));
    }

    #[test]
    fn rollback_reverses_receipt_order() {
        let mut s = spec();
        s.record(UndoReceipt::LaunchedApp { app: "a".into() });
        s.record(UndoReceipt::OpenedUrl { url: "u".into() });
        let undone = s.rollback();
        assert_eq!(undone.len(), 2);
        assert!(matches!(&undone[0], UndoReceipt::OpenedUrl { .. }), "newest first");
    }

    #[test]
    fn plan_is_dressed_with_orb_and_done() {
        let mut s = spec();
        let plan = s.on_final("open notion");
        let labels: Vec<&str> = plan.iter().map(|a| match a {
            PlannedAction::OrbState { .. } => "orb",
            PlannedAction::Done { .. } => "done",
            _ => "critical",
        }).collect();
        assert_eq!(labels.first(), Some(&"orb"));
        assert_eq!(labels.last(), Some(&"done"));
        assert!(labels.iter().any(|l| *l == "critical"));
    }

    #[test]
    fn receipts_describe_humanly() {
        assert_eq!(UndoReceipt::LaunchedApp { app: "Slack".into() }.describe(), "launched Slack");
        assert_eq!(UndoReceipt::NoUndo { reason: "sealed".into() }.describe(), "no undo: sealed");
    }
}
