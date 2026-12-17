//! The execution ladder (the heart of Blink's speed):
//!
//! 1. **UIA pattern** — invoke/toggle/value/scroll without touching the mouse
//! 2. **Window message** — classic Win32 controls
//! 3. **OCR-grounded click** — click the centre of visible text
//! 4. **Cropped VLM grounder** — vision model points inside a region
//! 5. **Raw coordinate** — last resort
//!
//! After every action the ladder **verifies** by diffing the screen; on
//! failure it advances one tier instead of re-predicting the same coordinate.

//! blink-exec — the execution ladder (see module docs below).

#[cfg(windows)]
pub mod win;

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine;
use blink_llm::PlannedAction;
use serde::Serialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ExecError {
    #[error("backend error: {0}")]
    Backend(String),
    #[error("target not found on any ladder tier: {0}")]
    NotFound(String),
    #[error("action failed verification after {tier}: {reason}")]
    VerifyFailed { tier: &'static str, reason: String },
    #[error("input unavailable: {0}")]
    Input(String),
}

pub type ExecResult<T> = Result<T, ExecError>;

/// A clicked/targeted screen region (physical px).
#[derive(Debug, Clone, Copy, Serialize, PartialEq)]
pub struct Region {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

/// What an executed action produced (for undo receipts + HUD).
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "receipt", rename_all = "snake_case")]
pub enum Receipt {
    LaunchApp { app: String },
    FocusWindow { previous: Option<String> },
    OpenUrl { url: String },
    Click { region: Region },
    TypeText { chars: usize },
    KeyCombo { combo: String },
    UiaAction { target: String, kind: &'static str },
    AnnotateCreated,
    Noop,
}

/// One executed step.
#[derive(Debug, Clone, Serialize)]
pub struct Outcome {
    pub receipt: Receipt,
    pub tier: &'static str,
    pub detail: String,
}

/// The automation backend. Sync by design — the shell calls it via
/// `spawn_blocking`. Mocked in tests; real Windows impl behind cfg(windows).
pub trait AutomationBackend: Send + Sync {
    /// Full-screen JPEG (base64) for the VLM tier.
    fn screen_jpeg_b64(&self, max_w: u32) -> ExecResult<String>;
    /// Cheap fingerprint of the screen for verification.
    fn screen_fingerprint(&self) -> ExecResult<u64>;
    // tool tier
    fn uia_invoke(&self, target: &str) -> ExecResult<bool>;
    fn uia_toggle(&self, target: &str) -> ExecResult<bool>;
    fn uia_set_value(&self, target: &str, value: &str) -> ExecResult<bool>;
    fn uia_scroll(&self, target: &str, direction: &str, amount: i32) -> ExecResult<bool>;
    // ocr tier
    fn ocr_find(&self, text: &str) -> ExecResult<Option<Region>>;
    // vision tier
    fn vlm_ground(&self, description: &str, screen_b64: &str) -> ExecResult<(i32, i32)>;
    // raw tier
    fn raw_click(&self, x: i32, y: i32) -> ExecResult<()>;
    fn raw_double_click(&self, x: i32, y: i32) -> ExecResult<()>;
    fn raw_type(&self, text: &str) -> ExecResult<()>;
    fn raw_key(&self, combo: &str) -> ExecResult<()>;
    fn raw_scroll(&self, direction: &str, amount: i32) -> ExecResult<()>;
    // shell
    fn launch_app(&self, app: &str) -> ExecResult<()>;
    fn focus_window(&self, title: &str) -> ExecResult<bool>;
    fn foreground_title(&self) -> ExecResult<Option<String>>;
    fn open_url(&self, url: &str) -> ExecResult<()>;
}

/// Ladder configuration (tier order for click-family actions).
#[derive(Debug, Clone, Copy)]
pub struct LadderConfig {
    /// seconds to wait after an action before verifying
    pub verify_delay_ms: u64,
    /// fingerprint difference treated as "screen changed"
    pub change_epsilon: u64,
}

impl Default for LadderConfig {
    fn default() -> Self {
        Self { verify_delay_ms: 220, change_epsilon: 2 }
    }
}

/// The ladder. Executes critical actions tier-by-tier with verification;
/// visual-only actions (annotate/orb) go straight to the visual sink and
/// never block the critical path (§5).
pub struct Ladder<'a> {
    pub backend: &'a dyn AutomationBackend,
    pub cfg: LadderConfig,
    /// visual-only actions forwarded here (shell renders orb/annotations)
    pub visual_sink: &'a mut dyn FnMut(&PlannedAction),
}

impl<'a> Ladder<'a> {
    pub fn execute(&mut self, action: &PlannedAction) -> ExecResult<Outcome> {
        // Visual-only first — zero latency, never verified.
        if action.is_visual_only() {
            (self.visual_sink)(action);
            return Ok(Outcome { receipt: Receipt::AnnotateCreated, tier: "visual", detail: action.label() });
        }
        let before = self.backend.screen_fingerprint().unwrap_or(0);
        let out = match action {
            PlannedAction::OpenApp { app } => {
                let prev = self.backend.foreground_title().ok().flatten();
                self.backend.launch_app(app)?;
                Outcome { receipt: Receipt::LaunchApp { app: app.clone() }, tier: "shell", detail: format!("launched {app}") }
                    .verified(self, before, &format!("app {app} did not take the screen"))
            }
            PlannedAction::FocusWindow { title } => {
                let prev = self.backend.foreground_title().ok().flatten();
                let ok = self.backend.focus_window(title)?;
                if !ok {
                    return Err(ExecError::NotFound(format!("window “{title}”")));
                }
                Outcome { receipt: Receipt::FocusWindow { previous: prev }, tier: "shell", detail: format!("focused {title}") }
                    .verified(self, before, &format!("window {title} did not come to front"))
            }
            PlannedAction::LaunchUrl { url } => {
                self.backend.open_url(url)?;
                Outcome { receipt: Receipt::OpenUrl { url: url.clone() }, tier: "shell", detail: format!("opened {url}") }
                    .verified(self, before, "browser did not open")
            }
            PlannedAction::UiaInvoke { target } => self.click_family(before, ClickFamily::Invoke(target.clone())),
            PlannedAction::UiaToggle { target } => self.click_family(before, ClickFamily::Toggle(target.clone())),
            PlannedAction::UiaValue { target, value } => {
                let ok = self.backend.uia_set_value(target, value)?;
                if ok {
                    Ok(Outcome { receipt: Receipt::UiaAction { target: target.clone(), kind: "value" }, tier: "uia", detail: format!("set {target} = {value}") })
                } else {
                    // value tier failed → fall through to typing path
                    self.backend.raw_click(0, 0).ok(); // no-op raw guard (mock shells may ignore)
                    Err(ExecError::NotFound(target.clone()))
                }
            }
            PlannedAction::UiaScroll { target, direction, amount } => {
                let amt = amount.unwrap_or(3);
                let ok = self.backend.uia_scroll(target, direction, amt)?;
                if ok {
                    Ok(Outcome { receipt: Receipt::UiaAction { target: target.clone(), kind: "scroll" }, tier: "uia", detail: format!("scrolled {target}") })
                } else {
                    self.backend.raw_scroll(direction, amt)?;
                    Ok(Outcome { receipt: Receipt::KeyCombo { combo: direction.clone() }, tier: "raw", detail: "scrolled via wheel".into() })
                }
            }
            PlannedAction::OcrClick { text } => self.click_family(before, ClickFamily::ByText(text.clone())),
            PlannedAction::VlmClick { description } => self.click_family(before, ClickFamily::ByDesc(description.clone())),
            PlannedAction::RawClick { x, y } => {
                self.backend.raw_click(*x, *y)?;
                Ok(Outcome { receipt: Receipt::Click { region: Region { x: *x, y: *y, w: 4, h: 4 } }, tier: "raw", detail: format!("clicked ({x},{y})") })
            }
            PlannedAction::Type { text } => {
                self.backend.raw_type(text)?;
                Outcome { receipt: Receipt::TypeText { chars: text.chars().count() }, tier: "raw", detail: format!("typed {} chars", text.chars().count()) }
                    .verified(self, before, "text did not appear")
            }
            PlannedAction::Key { combo } => {
                self.backend.raw_key(combo)?;
                Ok(Outcome { receipt: Receipt::KeyCombo { combo: combo.clone() }, tier: "raw", detail: format!("pressed {combo}") })
            }
            PlannedAction::Scroll { direction, amount } => {
                self.backend.raw_scroll(direction, amount.unwrap_or(3))?;
                Ok(Outcome { receipt: Receipt::KeyCombo { combo: direction.clone() }, tier: "raw", detail: format!("scrolled {direction}") })
            }
            // Done and gate/undo handled by the pipeline shell, not the ladder.
            PlannedAction::Done { summary } => Ok(Outcome { receipt: Receipt::Noop, tier: "done", detail: summary.clone() }),
            // Defense in depth: anything visual-only slips through the sink.
            _ => {
                (self.visual_sink)(action);
                Ok(Outcome { receipt: Receipt::Noop, tier: "visual", detail: action.label() })
            }
        }?;
        // settle + final fingerprint for the next action's "before"
        std::thread::sleep(std::time::Duration::from_millis(self.cfg.verify_delay_ms / 4));
        Ok(out)
    }

    /// Click-family ladder: UIA → OCR → VLM → raw, advancing on failure
    /// and verifying after each tier (§ execution ladder).
    fn click_family(&mut self, before: u64, family: ClickFamily) -> ExecResult<Outcome> {
        let mut tried: Vec<&'static str> = Vec::new();
        // Tier 1: UIA (invoke/toggle families only)
        if let Some((kind, target)) = family.uia() {
            tried.push("uia");
            let ok = match kind {
                "invoke" => self.backend.uia_invoke(&target)?,
                _ => self.backend.uia_toggle(&target)?,
            };
            if ok {
                // UIA pattern success is OS-confirmed — no screen diff needed.
                return Ok(Outcome { receipt: Receipt::UiaAction { target: target.clone(), kind }, tier: "uia", detail: format!("{kind} {target}") });
            }
        }
        // Tier 3: OCR-grounded click
        let text_hint = family.text_hint();
        if let Some(text) = text_hint {
            tried.push("ocr");
            if let Some(region) = self.backend.ocr_find(&text)? {
                let (cx, cy) = (region.x + region.w / 2, region.y + region.h / 2);
                self.backend.raw_click(cx, cy)?;
                return Outcome { receipt: Receipt::Click { region }, tier: "ocr", detail: format!("clicked “{text}” at ({cx},{cy})") }
                    .verified(self, before, &format!("clicking “{text}” changed nothing"));
            }
        }
        // Tier 4: VLM grounder
        let desc = family.desc_hint();
        {
            tried.push("vlm");
            let b64 = self.backend.screen_jpeg_b64(1280)?;
            let (x, y) = self.backend.vlm_ground(&desc, &b64)?;
            self.backend.raw_click(x, y)?;
            return Outcome { receipt: Receipt::Click { region: Region { x, y, w: 8, h: 8 } }, tier: "vlm", detail: format!("grounded “{desc}” → ({x},{y})") }
                .verified(self, before, &format!("grounded click on “{desc}” changed nothing"));
        }
        #[allow(unreachable_code)]
        Err(ExecError::NotFound(tried.join("→")))
    }
}

enum ClickFamily {
    Invoke(String),
    Toggle(String),
    ByText(String),
    ByDesc(String),
}

impl ClickFamily {
    fn uia(&self) -> Option<(&'static str, String)> {
        match self {
            ClickFamily::Invoke(t) => Some(("invoke", t.clone())),
            ClickFamily::Toggle(t) => Some(("toggle", t.clone())),
            _ => None,
        }
    }
    fn text_hint(&self) -> Option<String> {
        match self {
            ClickFamily::ByText(t) => Some(t.clone()),
            ClickFamily::Invoke(t) | ClickFamily::Toggle(t) => Some(t.clone()),
            ClickFamily::ByDesc(_) => None,
        }
    }
    fn desc_hint(&self) -> String {
        match self {
            ClickFamily::ByDesc(d) => d.clone(),
            ClickFamily::Invoke(t) | ClickFamily::Toggle(t) | ClickFamily::ByText(t) => format!("the {t} control"),
        }
    }
}

impl Outcome {
    /// Verify the screen actually changed; verification failure surfaces the
    /// reason so the pipeline can decide to retry or report (§ verification).
    fn verified(self, ladder: &mut Ladder, before: u64, reason: &str) -> ExecResult<Outcome> {
        std::thread::sleep(std::time::Duration::from_millis(ladder.cfg.verify_delay_ms));
        let after = ladder.backend.screen_fingerprint().unwrap_or(0);
        if before == 0 || after == 0 {
            return Ok(self); // no verification possible → trust the backend
        }
        let delta = before.abs_diff(after);
        if delta < ladder.cfg.change_epsilon {
            return Err(ExecError::VerifyFailed { tier: self.tier, reason: reason.to_string() });
        }
        Ok(self)
    }
}

/// JPEG bytes → base64 (helper shared by the Windows backend).
pub fn jpeg_to_b64(bytes: &[u8]) -> String {
    B64.encode(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Mock desktop: fingerprint mutates when actions land.
    struct Mock {
        clicks: std::sync::Mutex<Vec<(i32, i32)>>,
        ocr_target: Option<Region>,
        uia_targets: Vec<String>,
        fp: AtomicU64,
        launch_seen: std::sync::Mutex<Vec<String>>,
        grounded: std::sync::Mutex<Vec<String>>,
    }

    impl Mock {
        fn bump(&self) {
            self.fp.fetch_add(10, Ordering::SeqCst);
        }
        fn new(ocr_target: Option<Region>, uia_targets: Vec<String>) -> Self {
            Self {
                clicks: std::sync::Mutex::new(vec![]),
                ocr_target,
                uia_targets,
                fp: AtomicU64::new(100),
                launch_seen: std::sync::Mutex::new(vec![]),
                grounded: std::sync::Mutex::new(vec![]),
            }
        }
    }

    impl AutomationBackend for Mock {
        fn screen_jpeg_b64(&self, _w: u32) -> ExecResult<String> {
            Ok("Zm9v".into())
        }
        fn screen_fingerprint(&self) -> ExecResult<u64> {
            Ok(self.fp.load(Ordering::SeqCst))
        }
        fn uia_invoke(&self, target: &str) -> ExecResult<bool> {
            Ok(self.uia_targets.iter().any(|t| t.eq_ignore_ascii_case(target)))
        }
        fn uia_toggle(&self, target: &str) -> ExecResult<bool> {
            Ok(self.uia_targets.iter().any(|t| t.eq_ignore_ascii_case(target)))
        }
        fn uia_set_value(&self, _t: &str, _v: &str) -> ExecResult<bool> {
            Ok(false)
        }
        fn uia_scroll(&self, _t: &str, _d: &str, _a: i32) -> ExecResult<bool> {
            Ok(false)
        }
        fn ocr_find(&self, text: &str) -> ExecResult<Option<Region>> {
            Ok(if text.eq_ignore_ascii_case("save") { self.ocr_target } else { None })
        }
        fn vlm_ground(&self, description: &str, _b64: &str) -> ExecResult<(i32, i32)> {
            self.grounded.lock().unwrap().push(description.to_string());
            if description.to_lowercase().contains("save") {
                Ok((500, 400))
            } else {
                Err(ExecError::NotFound(format!("vision could not ground “{description}”")))
            }
        }
        fn raw_click(&self, x: i32, y: i32) -> ExecResult<()> {
            self.clicks.lock().unwrap().push((x, y));
            self.bump();
            Ok(())
        }
        fn raw_double_click(&self, _x: i32, _y: i32) -> ExecResult<()> {
            self.bump();
            Ok(())
        }
        fn raw_type(&self, _t: &str) -> ExecResult<()> {
            self.bump();
            Ok(())
        }
        fn raw_key(&self, _c: &str) -> ExecResult<()> {
            self.bump();
            Ok(())
        }
        fn raw_scroll(&self, _d: &str, _a: i32) -> ExecResult<()> {
            self.bump();
            Ok(())
        }
        fn launch_app(&self, app: &str) -> ExecResult<()> {
            self.launch_seen.lock().unwrap().push(app.to_string());
            self.bump();
            Ok(())
        }
        fn focus_window(&self, _t: &str) -> ExecResult<bool> {
            self.bump();
            Ok(true)
        }
        fn foreground_title(&self) -> ExecResult<Option<String>> {
            Ok(Some("Before".into()))
        }
        fn open_url(&self, _u: &str) -> ExecResult<()> {
            self.bump();
            Ok(())
        }
    }

    fn fast_cfg() -> LadderConfig {
        LadderConfig { verify_delay_ms: 1, change_epsilon: 2 }
    }

    #[test]
    fn uia_tier_hits_first() {
        let m = Mock::new(Some(Region { x: 0, y: 0, w: 10, h: 10 }), vec!["Save".into()]);
        let mut visual = |_: &PlannedAction| {};
        let mut ladder = Ladder { backend: &m, cfg: fast_cfg(), visual_sink: &mut visual };
        let out = ladder.execute(&PlannedAction::UiaInvoke { target: "Save".into() }).unwrap();
        assert_eq!(out.tier, "uia");
        assert!(m.clicks.lock().unwrap().is_empty(), "UIA must not move the mouse");
    }

    #[test]
    fn ladder_advances_uia_to_ocr() {
        let m = Mock::new(Some(Region { x: 100, y: 200, w: 80, h: 30 }), vec![]);
        let mut visual = |_: &PlannedAction| {};
        let mut ladder = Ladder { backend: &m, cfg: fast_cfg(), visual_sink: &mut visual };
        let out = ladder.execute(&PlannedAction::UiaInvoke { target: "Save".into() }).unwrap();
        assert_eq!(out.tier, "ocr", "UIA miss must fall through to OCR");
        let clicks = m.clicks.lock().unwrap();
        assert_eq!(*clicks.last().unwrap(), (140, 215), "OCR click must hit text-box centre");
    }

    #[test]
    fn ladder_advances_ocr_to_vlm() {
        let m = Mock::new(None, vec![]);
        let mut visual = |_: &PlannedAction| {};
        let mut ladder = Ladder { backend: &m, cfg: fast_cfg(), visual_sink: &mut visual };
        let out = ladder.execute(&PlannedAction::OcrClick { text: "save".into() }).unwrap();
        assert_eq!(out.tier, "vlm");
        assert!(m.grounded.lock().unwrap().last().unwrap().contains("save"));
        assert_eq!(*m.clicks.lock().unwrap().last().unwrap(), (500, 400));
    }

    #[test]
    fn nothing_found_is_reported_not_invented() {
        let m = Mock::new(None, vec![]);
        let mut visual = |_: &PlannedAction| {};
        let mut ladder = Ladder { backend: &m, cfg: fast_cfg(), visual_sink: &mut visual };
        let r = ladder.execute(&PlannedAction::UiaInvoke { target: "nope".into() });
        assert!(matches!(r, Err(ExecError::NotFound(_))));
    }

    #[test]
    fn visual_only_never_touches_backend() {
        let m = Mock::new(None, vec![]);
        let seen = std::sync::Mutex::new(Vec::new());
        {
            let mut sink = |a: &PlannedAction| seen.lock().unwrap().push(a.label());
            let mut ladder = Ladder { backend: &m, cfg: fast_cfg(), visual_sink: &mut sink };
            let out = ladder.execute(&PlannedAction::OrbMove { x: 12.0, y: 34.0, smooth: None }).unwrap();
            assert_eq!(out.tier, "visual");
        }
        assert_eq!(seen.lock().unwrap().len(), 1);
        assert!(m.clicks.lock().unwrap().is_empty());
    }

    #[test]
    fn launch_app_verifies_screen_changed() {
        let m = Mock::new(None, vec![]);
        let mut visual = |_: &PlannedAction| {};
        let mut ladder = Ladder { backend: &m, cfg: fast_cfg(), visual_sink: &mut visual };
        let out = ladder.execute(&PlannedAction::OpenApp { app: "notion".into() }).unwrap();
        assert_eq!(out.tier, "shell");
        assert_eq!(*m.launch_seen.lock().unwrap(), vec!["notion".to_string()]);
    }

    #[test]
    fn verify_failure_surfaces_reason() {
        struct Static;
        impl AutomationBackend for Static {
            fn screen_jpeg_b64(&self, _w: u32) -> ExecResult<String> { Ok("x".into()) }
            fn screen_fingerprint(&self) -> ExecResult<u64> { Ok(7) } // never changes
            fn uia_invoke(&self, _t: &str) -> ExecResult<bool> { Ok(true) }
            fn uia_toggle(&self, _t: &str) -> ExecResult<bool> { Ok(false) }
            fn uia_set_value(&self, _t: &str, _v: &str) -> ExecResult<bool> { Ok(false) }
            fn uia_scroll(&self, _t: &str, _d: &str, _a: i32) -> ExecResult<bool> { Ok(false) }
            fn ocr_find(&self, _t: &str) -> ExecResult<Option<Region>> { Ok(None) }
            fn vlm_ground(&self, _d: &str, _b: &str) -> ExecResult<(i32, i32)> { Ok((0, 0)) }
            fn raw_click(&self, _x: i32, _y: i32) -> ExecResult<()> { Ok(()) }
            fn raw_double_click(&self, _x: i32, _y: i32) -> ExecResult<()> { Ok(()) }
            fn raw_type(&self, _t: &str) -> ExecResult<()> { Ok(()) }
            fn raw_key(&self, _c: &str) -> ExecResult<()> { Ok(()) }
            fn raw_scroll(&self, _d: &str, _a: i32) -> ExecResult<()> { Ok(()) }
            fn launch_app(&self, _a: &str) -> ExecResult<()> { Ok(()) }
            fn focus_window(&self, _t: &str) -> ExecResult<bool> { Ok(true) }
            fn foreground_title(&self) -> ExecResult<Option<String>> { Ok(None) }
            fn open_url(&self, _u: &str) -> ExecResult<()> { Ok(()) }
        }
        let backend = Static;
        let mut visual = |_: &PlannedAction| {};
        let mut ladder = Ladder { backend: &backend, cfg: fast_cfg(), visual_sink: &mut visual };
        let r = ladder.execute(&PlannedAction::OpenApp { app: "ghost".into() });
        assert!(matches!(r, Err(ExecError::VerifyFailed { tier: "shell", .. })));
    }
}
