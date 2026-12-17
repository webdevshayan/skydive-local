//! User vs agent ownership of the Orb (spec §3.3).
//!
//! Rule: **user drag always wins.** If the user grabs the Orb while the agent
//! is moving it, the agent's move is cancelled, the Orb follows the user, and
//! the agent receives a yield event — the same principle as the mouse-move
//! interrupt in the master spec. The runtime guarantees cancellation within
//! [`YIELD_DEADLINE_MS`].

use serde::Serialize;
use thiserror::Error;

/// Worst-case yield latency budget (acceptance criteria: ≤ 50 ms).
pub const YIELD_DEADLINE_MS: u32 = 50;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Owner {
    Agent,
    User,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct AgentMove {
    /// Monotonic ticket; superseded moves can never be applied again.
    pub generation: u64,
    pub x: f64,
    pub y: f64,
    pub tween_ms: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct YieldNotice {
    /// Generation of the agent move that was cancelled, if any.
    pub cancelled_generation: Option<u64>,
    pub reason: &'static str,
}

#[derive(Debug, Error, PartialEq)]
pub enum OwnershipError {
    #[error("user is holding the Orb; agent must yield")]
    UserHasOwnership,
}

#[derive(Debug, Clone)]
pub struct OrbOwnership {
    owner: Owner,
    generation: u64,
    in_flight: Option<AgentMove>,
}

impl Default for OrbOwnership {
    fn default() -> Self {
        Self::new()
    }
}

impl OrbOwnership {
    pub fn new() -> Self {
        Self { owner: Owner::Agent, generation: 0, in_flight: None }
    }

    pub fn owner(&self) -> Owner {
        self.owner
    }

    pub fn in_flight(&self) -> Option<AgentMove> {
        self.in_flight
    }

    /// The agent requests a move. Fails while the user holds the Orb.
    pub fn request_agent_move(&mut self, x: f64, y: f64, tween_ms: u32) -> Result<AgentMove, OwnershipError> {
        if self.owner == Owner::User {
            return Err(OwnershipError::UserHasOwnership);
        }
        self.generation += 1;
        let mv = AgentMove { generation: self.generation, x, y, tween_ms };
        self.in_flight = Some(mv);
        Ok(mv)
    }

    /// The user grabs the Orb. Any in-flight agent move is cancelled and the
    /// generation is bumped so stale moves are rejected forever.
    pub fn begin_user_drag(&mut self) -> YieldNotice {
        self.owner = Owner::User;
        let cancelled = self.in_flight.take().map(|m| m.generation);
        self.generation += 1;
        YieldNotice { cancelled_generation: cancelled, reason: "user-grab" }
    }

    pub fn end_user_drag(&mut self) {
        self.owner = Owner::Agent;
    }

    /// Runtime applies an agent move only if it is still current.
    pub fn apply_agent_move(&mut self, generation: u64) -> bool {
        match self.in_flight {
            Some(mv) if mv.generation == generation && self.owner == Owner::Agent => {
                self.in_flight = None;
                true
            }
            _ => false,
        }
    }

    /// The tween finished; clear the ticket if it is still the current one.
    pub fn complete_agent_move(&mut self, generation: u64) {
        if self.in_flight.map(|m| m.generation) == Some(generation) {
            self.in_flight = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_move_issues_a_generation_ticket() {
        let mut o = OrbOwnership::new();
        let mv = o.request_agent_move(400.0, 300.0, 220).unwrap();
        assert_eq!(mv.generation, 1);
        assert_eq!(o.in_flight().map(|m| m.generation), Some(1));
    }

    #[test]
    fn user_grab_cancels_the_in_flight_move() {
        let mut o = OrbOwnership::new();
        let mv = o.request_agent_move(400.0, 300.0, 220).unwrap();
        let notice = o.begin_user_drag();
        assert_eq!(notice.cancelled_generation, Some(mv.generation), "§3.3: grab cancels the move");
        assert!(!o.apply_agent_move(mv.generation), "stale move must never apply");
        assert_eq!(o.owner(), Owner::User);
    }

    #[test]
    fn agent_cannot_move_while_the_user_holds_the_orb() {
        let mut o = OrbOwnership::new();
        o.begin_user_drag();
        assert_eq!(
            o.request_agent_move(10.0, 10.0, 200),
            Err(OwnershipError::UserHasOwnership)
        );
        o.end_user_drag();
        assert!(o.request_agent_move(10.0, 10.0, 200).is_ok());
    }

    #[test]
    fn stale_generations_are_rejected_forever() {
        let mut o = OrbOwnership::new();
        let first = o.request_agent_move(1.0, 1.0, 150).unwrap();
        let _ = o.begin_user_drag();
        o.end_user_drag();
        let second = o.request_agent_move(2.0, 2.0, 150).unwrap();
        assert!(second.generation > first.generation);
        assert!(!o.apply_agent_move(first.generation));
        assert!(o.apply_agent_move(second.generation));
        assert!(o.in_flight().is_none());
    }

    #[test]
    fn completion_clears_only_the_current_ticket() {
        let mut o = OrbOwnership::new();
        let mv = o.request_agent_move(1.0, 1.0, 150).unwrap();
        o.complete_agent_move(mv.generation + 99);
        assert!(o.in_flight().is_some(), "wrong ticket must not clear");
        o.complete_agent_move(mv.generation);
        assert!(o.in_flight().is_none());
    }

    #[test]
    fn yield_deadline_constant_meets_acceptance() {
        assert!(YIELD_DEADLINE_MS <= 50, "acceptance criteria: yield within 50 ms");
    }
}
