//! Orb physics — 2D top-down momentum model (spec §2).
//!
//! No gravity; just momentum, friction and edge bounces. This is what makes
//! the Orb feel like a hockey puck on ice rather than a floating widget.
//!
//! Tuning table (all config-exposed, spec §2.3):
//! | parameter               | value        | effect                                  |
//! |-------------------------|--------------|-----------------------------------------|
//! | friction                | 0.92 / frame | glides ~1–2 s from a medium throw       |
//! | restitution             | 0.55         | one or two soft bounces, then stops     |
//! | rest threshold          | 8 px/s       | clean stop, no micro-jitter             |
//! | throw threshold         | 120 px/s     | slow drags don't trigger physics        |
//! | velocity sample window  | 100 ms       | smooth, accurate flick                  |
//!
//! Keep semantics in sync with `ui/src/overlay/physics.ts`.

use serde::{Deserialize, Serialize};

pub const FRICTION_PER_FRAME: f64 = 0.92;
pub const RESTITUTION: f64 = 0.55;
pub const REST_THRESHOLD_PX_S: f64 = 8.0;
pub const THROW_THRESHOLD_PX_S: f64 = 120.0;
pub const VELOCITY_SAMPLE_WINDOW_MS: f64 = 100.0;
pub const DEFAULT_ORB_SIZE_PX: f64 = 56.0;
/// Stability clamp — no realistic flick should ever exceed this.
pub const MAX_SPEED_PX_S: f64 = 20_000.0;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PhysicsParams {
    pub friction: f64,
    pub restitution: f64,
    pub rest_threshold: f64,
    pub throw_threshold: f64,
}

impl Default for PhysicsParams {
    fn default() -> Self {
        Self {
            friction: FRICTION_PER_FRAME,
            restitution: RESTITUTION,
            rest_threshold: REST_THRESHOLD_PX_S,
            throw_threshold: THROW_THRESHOLD_PX_S,
        }
    }
}

/// Axis-aligned rectangle in a single coordinate space (monitor-local logical
/// px for the UI loop, virtual physical px for persistence).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rect {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

impl Rect {
    pub fn new(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Self {
        Self { min_x, min_y, max_x, max_y }
    }

    pub fn contains(&self, x: f64, y: f64) -> bool {
        x >= self.min_x && x <= self.max_x && y >= self.min_y && y <= self.max_y
    }

    /// Grow the rect by `by` px on every side (used to account for the orb radius).
    pub fn inflate(&self, by: f64) -> Rect {
        Rect::new(self.min_x - by, self.min_y - by, self.max_x + by, self.max_y + by)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Edge {
    Left,
    Right,
    Top,
    Bottom,
}

/// Position + velocity of the thrown orb. Coordinates are monitor-local.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PhysicsState {
    pub x: f64,
    pub y: f64,
    pub vx: f64,
    pub vy: f64,
    pub resting: bool,
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct FrameOutcome {
    pub bounces: Vec<Edge>,
    pub came_to_rest: bool,
}

impl PhysicsState {
    pub fn new(x: f64, y: f64) -> Self {
        Self { x, y, vx: 0.0, vy: 0.0, resting: false }
    }

    pub fn speed(&self) -> f64 {
        self.vx.hypot(self.vy)
    }

    /// Spec §2.2: below `throw_threshold` px/s a release is a drop, not a throw.
    pub fn is_throw(vx: f64, vy: f64, threshold: f64) -> bool {
        vx.hypot(vy) >= threshold
    }

    /// One integration step (spec §2.3):
    /// 1. `pos += vel * dt`
    /// 2. `vel *= friction^(dt * 60)` (frame-rate independent form)
    /// 3. bounce off screen bounds and obstacles with `restitution`
    /// 4. rest when speed drops below `rest_threshold`
    pub fn step(
        &mut self,
        params: &PhysicsParams,
        bounds: &Rect,
        obstacles: &[Rect],
        orb_radius: f64,
        dt: f64,
    ) -> FrameOutcome {
        let mut out = FrameOutcome::default();
        if self.resting || dt <= 0.0 {
            return out;
        }

        // Clamp absurd speeds for numerical stability (tunneling guard).
        let sp = self.speed();
        if sp > MAX_SPEED_PX_S {
            let k = MAX_SPEED_PX_S / sp;
            self.vx *= k;
            self.vy *= k;
        }

        self.x += self.vx * dt;
        self.y += self.vy * dt;

        let f = params.friction.powf(dt * 60.0);
        self.vx *= f;
        self.vy *= f;

        // Screen bounds — the orb cannot leave the desktop (§2.4).
        for _ in 0..4 {
            let mut hit = false;
            if self.x < bounds.min_x {
                self.x = bounds.min_x;
                if self.vx < 0.0 {
                    self.vx = -self.vx * params.restitution;
                    out.bounces.push(Edge::Left);
                    hit = true;
                }
            }
            if self.x > bounds.max_x {
                self.x = bounds.max_x;
                if self.vx > 0.0 {
                    self.vx = -self.vx * params.restitution;
                    out.bounces.push(Edge::Right);
                    hit = true;
                }
            }
            if self.y < bounds.min_y {
                self.y = bounds.min_y;
                if self.vy < 0.0 {
                    self.vy = -self.vy * params.restitution;
                    out.bounces.push(Edge::Top);
                    hit = true;
                }
            }
            if self.y > bounds.max_y {
                self.y = bounds.max_y;
                if self.vy > 0.0 {
                    self.vy = -self.vy * params.restitution;
                    out.bounces.push(Edge::Bottom);
                    hit = true;
                }
            }
            if !hit {
                break;
            }
        }

        // Obstacles — visible top-level window edges in advanced mode (§2.4).
        // The orb can come to rest "in a gap" between two windows.
        for r in obstacles {
            let b = r.inflate(orb_radius);
            if b.contains(self.x, self.y) {
                let pen_left = self.x - b.min_x;
                let pen_right = b.max_x - self.x;
                let pen_top = self.y - b.min_y;
                let pen_bottom = b.max_y - self.y;
                let m = pen_left.min(pen_right).min(pen_top).min(pen_bottom);
                if m == pen_left {
                    self.x = b.min_x;
                    if self.vx > 0.0 {
                        self.vx = -self.vx * params.restitution;
                        out.bounces.push(Edge::Left);
                    }
                } else if m == pen_right {
                    self.x = b.max_x;
                    if self.vx < 0.0 {
                        self.vx = -self.vx * params.restitution;
                        out.bounces.push(Edge::Right);
                    }
                } else if m == pen_top {
                    self.y = b.min_y;
                    if self.vy > 0.0 {
                        self.vy = -self.vy * params.restitution;
                        out.bounces.push(Edge::Top);
                    }
                } else {
                    self.y = b.max_y;
                    if self.vy < 0.0 {
                        self.vy = -self.vy * params.restitution;
                        out.bounces.push(Edge::Bottom);
                    }
                }
            }
        }

        if self.speed() < params.rest_threshold {
            self.vx = 0.0;
            self.vy = 0.0;
            self.resting = true;
            out.came_to_rest = true;
        }
        out
    }
}

/// Ring buffer of the last `window_ms` of pointer samples (§2.1).
///
/// Using a window rather than the very last frame avoids jitter and gives an
/// accurate flick feel: `velocity = (last_pos - sample_from_~100ms_ago) / dt`.
#[derive(Debug, Clone)]
pub struct VelocitySampler {
    window_ms: f64,
    samples: std::collections::VecDeque<(f64, f64, f64)>, // (t_ms, x, y)
}

impl VelocitySampler {
    pub fn new(window_ms: f64) -> Self {
        Self { window_ms, samples: std::collections::VecDeque::with_capacity(16) }
    }

    pub fn push(&mut self, t_ms: f64, x: f64, y: f64) {
        self.samples.push_back((t_ms, x, y));
        while self.samples.len() > 2 && t_ms - self.samples.front().unwrap().0 > self.window_ms {
            self.samples.pop_front();
        }
        if self.samples.len() > 64 {
            self.samples.pop_front();
        }
    }

    pub fn reset(&mut self) {
        self.samples.clear();
    }

    /// (vx, vy) in px/s computed over the sample window.
    pub fn velocity(&self) -> (f64, f64) {
        let (Some(&(t0, x0, y0)), Some(&(t1, x1, y1))) =
            (self.samples.front(), self.samples.back())
        else {
            return (0.0, 0.0);
        };
        let dt_s = (t1 - t0) / 1000.0;
        if dt_s < 0.008 {
            return (0.0, 0.0); // degenerate window — treat as a drop
        }
        ((x1 - x0) / dt_s, (y1 - y0) / dt_s)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DT: f64 = 1.0 / 60.0;
    fn big_bounds() -> Rect {
        Rect::new(0.0, 0.0, 4_000.0, 4_000.0)
    }

    #[test]
    fn throw_threshold_matches_spec() {
        assert!(!PhysicsState::is_throw(100.0, 0.0, THROW_THRESHOLD_PX_S), "100 px/s is a drop");
        assert!(PhysicsState::is_throw(200.0, 0.0, THROW_THRESHOLD_PX_S), "200 px/s is a throw");
        assert!(PhysicsState::is_throw(90.0, 90.0, THROW_THRESHOLD_PX_S), "127 px/s magnitude is a throw");
    }

    #[test]
    fn medium_throw_glides_about_one_to_two_seconds() {
        let mut s = PhysicsState::new(2_000.0, 2_000.0);
        s.vx = 1_500.0; // medium throw
        let params = PhysicsParams::default();
        let mut frames = 0;
        let mut travel = 0.0;
        let mut last_x = s.x;
        while !s.resting && frames < 600 {
            let out = s.step(&params, &big_bounds(), &[], DEFAULT_ORB_SIZE_PX / 2.0, DT);
            assert!(out.bounces.is_empty(), "no walls in the middle of the screen");
            travel += (s.x - last_x).abs();
            last_x = s.x;
            frames += 1;
        }
        let seconds = frames as f64 * DT;
        assert!(s.resting, "must come to rest");
        assert!((0.7..=1.6).contains(&seconds), "glide time {seconds:.2}s not in 0.7..1.6");
        assert!((200.0..=450.0).contains(&travel), "travel {travel:.0}px not in 200..450");
    }

    #[test]
    fn bounce_reflects_with_restitution() {
        // Start close enough to cross the wall within one frame (1000/60 ≈ 16.7 px).
        let mut s = PhysicsState::new(10.0, 500.0);
        s.vx = -1_000.0;
        let params = PhysicsParams::default();
        let out = s.step(&params, &Rect::new(0.0, 0.0, 1_000.0, 1_000.0), &[], 28.0, DT);
        assert!(out.bounces.contains(&Edge::Left), "must bounce off the left wall");
        // friction first: -1000*0.92 = -920, then reflect * 0.55
        assert!((s.vx - 920.0 * RESTITUTION).abs() < 1e-6, "vx = {}", s.vx);
        assert!((s.x - 0.0).abs() < 1e-9, "x clamped to the wall");
    }

    #[test]
    fn corner_bounce_reflects_both_axes() {
        let mut s = PhysicsState::new(2.0, 2.0);
        s.vx = -200.0;
        s.vy = -200.0;
        let params = PhysicsParams::default();
        let out = s.step(&params, &Rect::new(0.0, 0.0, 1_000.0, 1_000.0), &[], 28.0, DT);
        assert_eq!(out.bounces.len(), 2, "left and top in the same frame");
        assert!(s.vx > 0.0 && s.vy > 0.0);
    }

    #[test]
    fn rest_threshold_stops_cleanly() {
        let mut s = PhysicsState::new(100.0, 100.0);
        s.vx = 7.0; // below 8 px/s
        let out = s.step(&PhysicsParams::default(), &big_bounds(), &[], 28.0, DT);
        assert!(out.came_to_rest);
        assert_eq!((s.vx, s.vy), (0.0, 0.0));
        // one frame of drift happened before the stop (7/60 px), then nothing
        assert!((s.x - (100.0 + 7.0 * DT)).abs() < 1e-9);
        assert!((s.y - 100.0).abs() < 1e-9);
        // stays at rest
        let out2 = s.step(&PhysicsParams::default(), &big_bounds(), &[], 28.0, DT);
        assert!(!out2.came_to_rest && out2.bounces.is_empty());
        assert!((s.x - (100.0 + 7.0 * DT)).abs() < 1e-9);
    }

    #[test]
    fn sampler_computes_flick_velocity_from_the_window() {
        let mut sampler = VelocitySampler::new(100.0);
        let mut t = 0.0;
        for _ in 0..8 {
            sampler.push(t, 100.0 * t / 1000.0, 0.0); // 100 px/s to the right
            t += 1000.0 / 60.0;
        }
        let (vx, vy) = sampler.velocity();
        assert!((vx - 100.0).abs() < 2.0, "vx {vx}");
        assert!(vy.abs() < 2.0);
    }

    #[test]
    fn sampler_window_excludes_stale_samples() {
        let mut sampler = VelocitySampler::new(100.0);
        let mut t = 0.0;
        // 200 ms of fast motion...
        while t < 200.0 {
            sampler.push(t, 1.0 * t, 0.0); // 1000 px/s
            t += 16.7;
        }
        // ...then 150 ms dead stop
        while t < 350.0 {
            sampler.push(t, 200.0, 0.0);
            t += 16.7;
        }
        let (vx, _) = sampler.velocity();
        assert!(vx.abs() < 20.0, "stale fast samples must be evicted, got vx {vx}");
    }

    #[test]
    fn obstacle_bounce_rests_in_gaps() {
        let mut s = PhysicsState::new(380.0, 500.0);
        s.vx = 1_000.0;
        let window = Rect::new(400.0, 400.0, 600.0, 600.0);
        let out = s.step(&PhysicsParams::default(), &big_bounds(), &[window], 28.0, DT);
        assert!(out.bounces.contains(&Edge::Left), "bounced off the window's left edge");
        assert!((s.x - 372.0).abs() < 1e-6, "pushed out to window.min_x - radius");
        assert!(s.vx < 0.0, "reflected back to the left");
    }

    #[test]
    fn no_tunneling_through_walls_at_high_speed() {
        let mut s = PhysicsState::new(500.0, 500.0);
        s.vx = 20_000.0;
        let params = PhysicsParams::default();
        let _ = s.step(&params, &Rect::new(0.0, 0.0, 1_000.0, 1_000.0), &[], 28.0, 0.05); // dt spike
        assert!(s.x <= 1_000.0, "must be clamped inside bounds, x = {}", s.x);
        assert!(s.vx < 0.0, "must have bounced back");
    }

    #[test]
    fn speed_is_clamped_for_stability() {
        let mut s = PhysicsState::new(100.0, 100.0);
        s.vx = 100_000.0;
        let _ = s.step(&PhysicsParams::default(), &big_bounds(), &[], 28.0, DT);
        assert!(s.speed() <= MAX_SPEED_PX_S + 1.0);
    }
}
