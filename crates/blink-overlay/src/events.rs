//! Overlay-side event contracts.
//!
//! Lives in `blink-overlay` (not `blink-orb`) because the fullscreen hook is
//! overlay-domain state and `blink-orb` already depends on this crate for its
//! physics-backed config defaults — a back-edge here would be a cycle.

use serde::{Deserialize, Serialize};

/// Fullscreen app entered/left on a monitor (§6.6): hide the Orb, pause
/// annotations for that monitor.
pub const EV_OVERLAY_FULLSCREEN: &str = "overlay:fullscreen";

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OverlayFullscreen {
    pub monitor: usize,
    pub active: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_name_is_tauri_safe() {
        assert!(EV_OVERLAY_FULLSCREEN
            .chars()
            .all(|c| c.is_ascii_lowercase()
                || c.is_ascii_digit()
                || c == ':'
                || c == '/'
                || c == '-'
                || c == '_'));
    }

    #[test]
    fn payload_roundtrips() {
        let p = OverlayFullscreen { monitor: 1, active: true };
        let v = serde_json::to_value(&p).unwrap();
        assert_eq!(v["monitor"], serde_json::json!(1));
        let back: OverlayFullscreen = serde_json::from_value(v).unwrap();
        assert_eq!(back, p);
    }
}
