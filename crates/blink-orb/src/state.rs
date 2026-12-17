//! Orb states (spec §3.2) and the transition machine.

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// The six Orb states, each with a distinct visual treatment (§3.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrbState {
    Idle,
    Listening,
    Thinking,
    Acting,
    Blocked,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrbEffect {
    SoftShadow,
    BreathingPulse,
    OrbitingRing,
    TightBrightRing,
    AmberStatic,
    RedFlash,
}

impl OrbState {
    /// (effect, accent color) per the §3.2 table. The CSS implementation in
    /// `ui/src/overlay/overlay.css` mirrors these treatments.
    pub fn visual(&self) -> (OrbEffect, &'static str) {
        match self {
            OrbState::Idle => (OrbEffect::SoftShadow, "#0ea5e9"),
            OrbState::Listening => (OrbEffect::BreathingPulse, "#0ea5e9"),
            OrbState::Thinking => (OrbEffect::OrbitingRing, "#38bdf8"),
            OrbState::Acting => (OrbEffect::TightBrightRing, "#22d3ee"),
            OrbState::Blocked => (OrbEffect::AmberStatic, "#f59e0b"),
            OrbState::Error => (OrbEffect::RedFlash, "#ef4444"),
        }
    }

    pub fn css_class(&self) -> &'static str {
        match self {
            OrbState::Idle => "orb--idle",
            OrbState::Listening => "orb--listening",
            OrbState::Thinking => "orb--thinking",
            OrbState::Acting => "orb--acting",
            OrbState::Blocked => "orb--blocked",
            OrbState::Error => "orb--error",
        }
    }
}

/// The red flash recovers to idle automatically after this long (§3.2).
pub const ERROR_FLASH_MS: u64 = 900;

#[derive(Debug, Error, PartialEq)]
pub enum TransitionError {
    #[error("illegal transition {from:?} → {to:?}")]
    Illegal { from: OrbState, to: OrbState },
}

fn allowed(from: OrbState, to: OrbState) -> bool {
    use OrbState::*;
    matches!(
        (from, to),
        (Idle, Listening)
            | (Idle, Thinking)
            | (Idle, Acting)
            | (Listening, Thinking)
            | (Listening, Idle)
            | (Listening, Error)
            | (Thinking, Acting)
            | (Thinking, Idle)
            | (Thinking, Blocked)
            | (Thinking, Error)
            | (Acting, Idle)
            | (Acting, Blocked)
            | (Acting, Error)
            | (Blocked, Acting)
            | (Blocked, Idle)
            | (Error, Idle)
    )
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrbStateChanged {
    pub from: OrbState,
    pub to: OrbState,
    pub reason: String,
}

#[derive(Debug, Clone)]
pub struct OrbStateMachine {
    current: OrbState,
    error_ms: f64,
}

impl Default for OrbStateMachine {
    fn default() -> Self {
        Self::new()
    }
}

impl OrbStateMachine {
    pub fn new() -> Self {
        Self { current: OrbState::Idle, error_ms: 0.0 }
    }

    pub fn current(&self) -> OrbState {
        self.current
    }

    /// Same-state transitions are accepted as no-ops (idempotent); everything
    /// else must follow the §3.2 graph.
    pub fn transition(
        &mut self,
        to: OrbState,
        reason: impl Into<String>,
    ) -> Result<OrbStateChanged, TransitionError> {
        let from = self.current;
        if to != from && !allowed(from, to) {
            return Err(TransitionError::Illegal { from, to });
        }
        self.current = to;
        self.error_ms = 0.0;
        Ok(OrbStateChanged { from, to, reason: reason.into() })
    }

    /// Auto-recover from `Error` back to `Idle` after the red flash.
    pub fn tick(&mut self, dt_ms: f64) -> Option<OrbStateChanged> {
        if self.current == OrbState::Error {
            self.error_ms += dt_ms;
            if self.error_ms >= ERROR_FLASH_MS as f64 {
                self.current = OrbState::Idle;
                return Some(OrbStateChanged {
                    from: OrbState::Error,
                    to: OrbState::Idle,
                    reason: "auto-recover".into(),
                });
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn happy_path_walks_the_whole_graph() {
        let mut m = OrbStateMachine::new();
        m.transition(OrbState::Listening, "asr-open").unwrap();
        m.transition(OrbState::Thinking, "llm-running").unwrap();
        m.transition(OrbState::Acting, "uia-invoke").unwrap();
        m.transition(OrbState::Idle, "done").unwrap();
        assert_eq!(m.current(), OrbState::Idle);
    }

    #[test]
    fn safety_gate_blocks_then_resumes() {
        let mut m = OrbStateMachine::new();
        m.transition(OrbState::Thinking, "plan").unwrap();
        m.transition(OrbState::Acting, "act").unwrap();
        m.transition(OrbState::Blocked, "awaiting-user-confirmation").unwrap();
        m.transition(OrbState::Acting, "user-confirmed").unwrap();
        assert_eq!(m.current(), OrbState::Acting);
    }

    #[test]
    fn error_recovers_to_idle_after_the_flash() {
        let mut m = OrbStateMachine::new();
        m.transition(OrbState::Acting, "act").unwrap();
        m.transition(OrbState::Error, "verification-failed").unwrap();
        assert!(m.tick(400.0).is_none());
        assert!(m.tick(400.0).is_none());
        let ev = m.tick(200.0).expect("recovers at 900ms");
        assert_eq!(ev.to, OrbState::Idle);
        assert_eq!(m.current(), OrbState::Idle);
    }

    #[test]
    fn illegal_transitions_are_rejected() {
        let mut m = OrbStateMachine::new();
        assert_eq!(
            m.transition(OrbState::Blocked, "no gate while idle"),
            Err(TransitionError::Illegal { from: OrbState::Idle, to: OrbState::Blocked })
        );
        assert_eq!(
            m.transition(OrbState::Error, "cannot jump to error from idle"),
            Err(TransitionError::Illegal { from: OrbState::Idle, to: OrbState::Error })
        );
        // blocked cannot jump straight to thinking
        m.transition(OrbState::Thinking, "plan").unwrap();
        m.transition(OrbState::Blocked, "gate").unwrap();
        assert!(m.transition(OrbState::Thinking, "blocked must resolve first").is_err());
    }

    #[test]
    fn same_state_transition_is_idempotent() {
        let mut m = OrbStateMachine::new();
        let ev = m.transition(OrbState::Idle, "no-op").unwrap();
        assert_eq!(ev.from, ev.to);
    }

    #[test]
    fn state_payloads_serialize_snake_case() {
        assert_eq!(
            serde_json::to_value(OrbState::Thinking).unwrap(),
            serde_json::json!("thinking")
        );
        let ev = OrbStateChanged { from: OrbState::Idle, to: OrbState::Acting, reason: "t".into() };
        let v = serde_json::to_value(&ev).unwrap();
        assert_eq!(v["to"], serde_json::json!("acting"));
    }
}
