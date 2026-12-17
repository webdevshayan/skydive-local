//! Event contracts between the Rust runtime and the overlay UI (spec §6).
//!
//! Event names use only `[a-z0-9:/_-]`, which Tauri 2's event bus accepts.
//! Payloads are serde structs so Rust and TypeScript stay in lockstep
//! (`ui/src/overlay/types.ts` mirrors this file).

use crate::state::OrbState;
use blink_annotate::Annotation;
use serde::{Deserialize, Serialize};

pub const EV_ORB_ATTACH: &str = "orb:attach";
pub const EV_ORB_DETACH: &str = "orb:detach";
pub const EV_ORB_MOVE: &str = "orb:move";
pub const EV_ORB_MOVED: &str = "orb:moved";
pub const EV_ORB_STATE: &str = "orb:state";
pub const EV_ORB_YIELD: &str = "orb:yield";
pub const EV_ORB_RIPPLE: &str = "orb:ripple";
pub const EV_ORB_OBSTACLES: &str = "orb:obstacles";
pub const EV_ORB_CONFIG: &str = "orb:config";
pub const EV_ANNOTATION_EMIT: &str = "annotation:emit";
pub const EV_ANNOTATION_CLEAR: &str = "annotation:clear";
pub const EV_ANNOTATION_PAUSE: &str = "annotation:pause";

/// An overlay window should mount the Orb here. Coordinates are monitor-local
/// logical px (the runtime converts virtual-desktop physical px per §6.4).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrbAttach {
    pub monitor: usize,
    pub x: f64,
    pub y: f64,
    pub size_px: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrbDetach {
    pub monitor: usize,
}

/// Agent-driven move (spec §3.1: tween 150–250 ms, visual-only).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrbMoveTo {
    pub x: f64,
    pub y: f64,
    pub tween_ms: u32,
}

/// Orb reported its new resting position (persistence, §2.6).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrbMoved {
    pub monitor: usize,
    pub x: f64,
    pub y: f64,
    pub resting: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrbStatePayload {
    pub state: OrbState,
    pub reason: String,
}

/// User grabbed the Orb while the agent was moving it (§3.3).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrbYield {
    pub cancelled_generation: Option<u64>,
    pub reason: String,
}

/// Click feedback: the Orb pulses and emits a ripple ring at the point (§3.1).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrbRipple {
    pub x: f64,
    pub y: f64,
}

/// Window-collision obstacles for advanced mode (§2.4): visible top-level
/// window rects as `[min_x, min_y, max_x, max_y]` in monitor-local logical px.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Obstacles {
    pub monitor: usize,
    pub rects: Vec<[f64; 4]>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AnnotationEmit {
    pub id: u64,
    /// Coordinates already converted to monitor-local logical px.
    pub primitive: Annotation,
    /// Resolved fade duration; `None` = persist until cleared.
    pub duration_ms: Option<u64>,
    pub user_drawn: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnnotationClear {
    pub task_id: Option<String>,
    /// `true` = wipe only user-drawn shapes (hotkey lane); otherwise this is
    /// an agent/task clear. Serde default keeps old payloads valid.
    #[serde(default)]
    pub user_only: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnnotationPause {
    pub paused: bool,
}

/// Fullscreen event moved to `blink-overlay::events` (overlay-domain state;
/// a `blink-orb -> blink-overlay -> blink-orb` edge would be a cycle).

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn event_names_are_tauri_safe() {
        for name in [
            EV_ORB_ATTACH,
            EV_ORB_DETACH,
            EV_ORB_MOVE,
            EV_ORB_MOVED,
            EV_ORB_STATE,
            EV_ORB_YIELD,
            EV_ORB_RIPPLE,
            EV_ORB_OBSTACLES,
            EV_ANNOTATION_EMIT,
            EV_ANNOTATION_CLEAR,
            EV_ANNOTATION_PAUSE,
        ] {
            assert!(
                name.chars().all(|c| c.is_ascii_lowercase()
                    || c.is_ascii_digit()
                    || c == ':'
                    || c == '/'
                    || c == '-'
                    || c == '_'),
                "event name {name} contains unsupported characters"
            );
        }
    }

    #[test]
    fn annotation_payload_roundtrips() {
        let payload = AnnotationEmit {
            id: 7,
            primitive: serde_json::from_value(serde_json::json!({
                "kind": "circle", "x": 400.0, "y": 300.0, "r": 50.0
            }))
            .unwrap(),
            duration_ms: Some(4000),
            user_drawn: false,
        };
        let v = serde_json::to_value(&payload).unwrap();
        assert_eq!(v["primitive"]["kind"], serde_json::json!("circle"));
        let back: AnnotationEmit = serde_json::from_value(v).unwrap();
        assert_eq!(back, payload);
    }
}

/// The live config surface changed (settings toggle / feel override, Phase 4c).
/// Carries the full `[orb]` block so every overlay re-reads its physics params.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrbConfigChanged {
    pub orb: crate::config::OrbConfig,
}
