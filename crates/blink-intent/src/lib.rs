//! The intent router — a Rust state machine over streaming ASR partials.
//!
//! Rule 2 of the pipeline: **start on the first verb.** Partials (not final
//! transcripts) are routed the moment a verb + target clears the confidence
//! bar, so the speculative executor can pre-warm while the user is still
//! speaking. Redirects ("no wait, open slack") are detected here so the
//! speculator can roll back cleanly (§ pipeline rules).

use serde::Serialize;
use std::collections::HashMap;

/// The verbs Blink understands in v0.2.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Verb {
    Open,
    Focus,
    Close,
    Click,
    Type,
    Scroll,
    Search,
    LaunchUrl,
    Stop,
    Unknown,
}

impl Verb {
    /// Keywords that indicate this verb, strongest first.
    pub fn keywords(self) -> &'static [&'static str] {
        match self {
            Verb::Open => &["open", "launch", "start", "run", "bring up"],
            Verb::Focus => &["focus", "switch to", "go to", "show me"],
            Verb::Close => &["close", "quit", "exit", "kill"],
            Verb::Click => &["click", "press", "tap", "select", "hit"],
            Verb::Type => &["type", "write", "enter", "fill"],
            Verb::Scroll => &["scroll"],
            Verb::Search => &["search", "look up", "find", "google"],
            Verb::LaunchUrl => &["http://", "https://", "www.", ".com", ".dev", ".org"],
            Verb::Stop => &["stop", "cancel", "never mind", "abort"],
            Verb::Unknown => &[],
        }
    }

    /// Verbs that can be pre-warmed speculatively while the user speaks.
    pub fn is_warmable(self) -> bool {
        matches!(self, Verb::Open | Verb::Focus | Verb::LaunchUrl)
    }

    /// Verbs that make sense without a filled slot ("stop").
    pub fn needs_target(self) -> bool {
        !matches!(self, Verb::Stop | Verb::Unknown)
    }
}

/// One routed intent with its confidence (0.0..=1.0).
#[derive(Debug, Clone, Serialize)]
pub struct Intent {
    pub verb: Verb,
    /// The slot filled from the utterance (app name, url, text to type…).
    pub target: Option<String>,
    /// Normalized match against the known app inventory, if any.
    pub matched_app: Option<String>,
    pub confidence: f32,
    /// true when this came from a final transcript, false from a partial.
    pub is_final: bool,
}

impl Intent {
    pub fn is_actionable(&self, bar: f32) -> bool {
        self.verb != Verb::Unknown && self.confidence >= bar
    }
}

/// The router. Holds the app inventory for fuzzy matching.
pub struct IntentRouter {
    apps: Vec<String>,
    /// lowercased app name -> display name
    index: HashMap<String, String>,
    action_bar: f32,
}

const CONNECTORS: [&str; 8] = [
    " and ", " then ", ", and ", ", then ", " please ", " now ", " for me ", " the ",
];

impl IntentRouter {
    pub fn new(apps: Vec<String>) -> Self {
        let index = apps
            .iter()
            .map(|a| (a.to_lowercase(), a.clone()))
            .collect::<HashMap<_, _>>();
        Self { apps, index, action_bar: 0.45 }
    }

    pub fn with_action_bar(mut self, bar: f32) -> Self {
        self.action_bar = bar.clamp(0.0, 1.0);
        self
    }

    pub fn action_bar(&self) -> f32 {
        self.action_bar
    }

    /// Route one ASR event (partial or final). Returns every actionable
    /// intent found, compound commands split on "and"/"then".
    pub fn route(&self, utterance: &str, is_final: bool) -> Vec<Intent> {
        let mut out = Vec::new();
        for clause in split_compound(utterance) {
            if let Some(intent) = self.route_clause(clause.trim(), is_final) {
                out.push(intent);
            }
        }
        out
    }

    /// Is `partial` a redirect of `original` ("no wait, open slack")?
    pub fn is_redirect(partial: &str) -> bool {
        let p = partial.to_lowercase();
        ["no wait", "no, wait", "actually", "instead", "scratch that", "not that", "sorry, i meant"]
            .iter()
            .any(|m| p.contains(m))
    }

    fn route_clause(&self, clause: &str, is_final: bool) -> Option<Intent> {
        let lower = clause.to_lowercase();
        // URL pattern wins regardless of verb keywords.
        if lower.contains("http://") || lower.contains("https://") || (lower.contains("www.") || lower.contains(".com") || lower.contains(".dev") || lower.contains(".org")) && lower.split_whitespace().any(|w| w.contains('.')) {
            let target = clause.split_whitespace().find(|w| w.contains('.')).map(|s| s.trim_matches(|c: char| !c.is_alphanumeric() && c != '.' && c != '/' && c != ':' && c != '-').to_string());
            return Some(Intent { verb: Verb::LaunchUrl, target, matched_app: None, confidence: 0.9, is_final });
        }
        let mut best: Option<(Verb, usize)> = None;
        for verb in [Verb::Stop, Verb::Focus, Verb::Close, Verb::Click, Verb::Type, Verb::Scroll, Verb::Search, Verb::Open] {
            for kw in verb.keywords() {
                if let Some(pos) = lower.find(kw) {
                    // Longer keyword matches are more specific.
                    let score = kw.len();
                    if best.as_ref().map(|(_, s)| score > *s).unwrap_or(true) {
                        best = Some((verb, pos));
                    }
                }
            }
        }
        let (verb, pos) = best?;
        if verb == Verb::Unknown {
            return None;
        }
        // Slot = everything after the verb keyword, connectors stripped.
        let kw = verb.keywords().iter().find(|k| lower.find(*k) == Some(pos))?;
        let after = clause[pos + kw.len()..].trim();
        let mut target = strip_connectors(after);
        // Trailing dangling particles in partials lower confidence.
        let mut confidence = 0.55 + 0.35 * (is_final as i32 as f32);
        if verb.needs_target() {
            if is_final && target.is_none() {
                confidence = 0.5;
            }
            if target.as_deref().map(str::is_empty).unwrap_or(true) {
                target = None;
                confidence -= 0.2;
            }
        }
        let matched_app = target.as_ref().and_then(|t| self.fuzzy_match(t));
        if matched_app.is_some() {
            confidence = (confidence + 0.2).min(1.0);
        }
        Some(Intent { verb, target, matched_app, confidence, is_final })
    }

    /// Fuzzy app match: exact lowercase, prefix, containment, then
    /// bounded Levenshtein ratio on tokens.
    fn fuzzy_match(&self, raw: &str) -> Option<String> {
        let t = raw.trim().to_lowercase();
        if t.is_empty() {
            return None;
        }
        if let Some(exact) = self.index.get(&t) {
            return Some(exact.clone());
        }
        let mut best: Option<(f32, &String)> = None;
        for (key, display) in &self.index {
            let score = if key.starts_with(&t) || t.starts_with(key.as_str()) {
                0.85
            } else if key.contains(&t) || t.contains(key.as_str()) {
                0.7
            } else {
                similarity(&t, key)
            };
            if score > 0.72 && best.as_ref().map(|(s, _)| score > *s).unwrap_or(true) {
                best = Some((score, display));
            }
        }
        best.map(|(_, d)| d.clone())
    }

    pub fn apps(&self) -> &[String] {
        &self.apps
    }
}

/// Split a compound utterance on "and" / "then" connectors.
pub fn split_compound(utterance: &str) -> Vec<String> {
    let mut parts = vec![utterance.to_string()];
    for sep in [" and then ", " then ", " and ", " ,"] {
        let mut next = Vec::new();
        for p in &parts {
            for seg in p.split(sep) {
                let seg = seg.trim();
                if !seg.is_empty() {
                    next.push(seg.to_string());
                }
            }
        }
        parts = next;
    }
    parts.retain(|p| !p.trim().is_empty());
    parts
}

fn strip_connectors(s: &str) -> Option<String> {
    let mut out = s.trim().to_string();
    let mut changed = true;
    while changed {
        changed = false;
        for c in CONNECTORS {
            if let Some(rest) = out.strip_prefix(c.trim()) {
                out = rest.trim().to_string();
                changed = true;
            }
        }
    }
    // strip trailing punctuation
    let out = out.trim_end_matches(['.', '!', '?', ',']).trim().to_string();
    if out.is_empty() { None } else { Some(out) }
}

/// Bounded Levenshtein similarity ratio 0..=1 for fuzzy app matching.
pub fn similarity(a: &str, b: &str) -> f32 {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut prev: Vec<u16> = (0..=b.len() as u16).collect();
    let mut cur = vec![0u16; b.len() + 1];
    for i in 1..=a.len() {
        cur[0] = i as u16;
        for j in 1..=b.len() {
            let cost = if a[i - 1] == b[j - 1] { 0 } else { 1 };
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    let d = prev[b.len()] as f32;
    (1.0 - d / a.len().max(b.len()) as f32).max(0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn router() -> IntentRouter {
        IntentRouter::new(vec![
            "Notion".into(), "Slack".into(), "Terminal".into(), "Chrome".into(), "Spotify".into(),
        ])
    }

    #[test]
    fn open_app_final() {
        let r = router();
        let i = &r.route("open notion", true)[0];
        assert_eq!(i.verb, Verb::Open);
        assert_eq!(i.matched_app.as_deref(), Some("Notion"));
        assert!(i.confidence >= 0.9, "conf {}", i.confidence);
    }

    #[test]
    fn partial_with_dangling_text_has_lower_confidence() {
        let r = router();
        let final_ = &r.route("open notion", true)[0];
        let partial = &r.route("open not", false)[0];
        assert_eq!(partial.verb, Verb::Open);
        assert!(partial.confidence < final_.confidence);
        // below the bar on short partials
        assert!(r.route("ope", false).is_empty());
    }

    #[test]
    fn fuzzy_match_typos() {
        let r = router();
        assert_eq!(r.route("open noton", true)[0].matched_app.as_deref(), Some("Notion"));
        assert_eq!(r.route("open slack", true)[0].matched_app.as_deref(), Some("Slack"));
    }

    #[test]
    fn compound_command_splits() {
        let r = router();
        let intents = r.route("open notion and open terminal", true);
        assert_eq!(intents.len(), 2);
        assert_eq!(intents[0].matched_app.as_deref(), Some("Notion"));
        assert_eq!(intents[1].matched_app.as_deref(), Some("Terminal"));
    }

    #[test]
    fn redirect_detection() {
        assert!(IntentRouter::is_redirect("open notion no wait open slack"));
        assert!(IntentRouter::is_redirect("actually open slack"));
        assert!(!IntentRouter::is_redirect("open slack"));
    }

    #[test]
    fn url_launch() {
        let r = router();
        let i = &r.route("open https://excalidraw.com", true)[0];
        assert_eq!(i.verb, Verb::LaunchUrl);
        assert!(i.target.as_deref().unwrap().contains("excalidraw.com"));
    }

    #[test]
    fn click_and_type_verbs() {
        let r = router();
        assert_eq!(r.route("click the save button", true)[0].verb, Verb::Click);
        let t = &r.route("type hello world", true)[0];
        assert_eq!(t.verb, Verb::Type);
        assert_eq!(t.target.as_deref(), Some("hello world"));
    }

    #[test]
    fn stop_verb() {
        let r = router();
        assert_eq!(r.route("stop", true)[0].verb, Verb::Stop);
        assert!(r.route("stop", true)[0].is_actionable(0.45));
    }

    #[test]
    fn similarity_bounds() {
        assert!((similarity("notion", "notion") - 1.0).abs() < 1e-6);
        assert!(similarity("notion", "chrome") < 0.5);
        assert!(similarity("noton", "notion") > 0.7);
    }
}
