//! `config.toml` — orb feel + persistence (spec §2.6).
//!
//! ```toml
//! [orb]
//! x = 1240
//! y = 780
//! monitor = "primary"
//! size_px = 56
//! friction = 0.92
//! restitution = 0.55
//! throw_threshold = 120
//! window_collision = false   # advanced mode
//! ```
//!
//! The Orb's last resting position is saved on app exit and restored on
//! launch; an off-screen position (monitor removed) is clamped to the nearest
//! monitor (§2.6 + §2.5).

use serde::{Deserialize, Serialize};
use std::path::Path;
use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OrbConfig {
    /// Resting position in virtual-desktop physical px — can be negative for
    /// monitors left of primary (§2.5). DPI-aware conversions happen at the
    /// window boundary, not here.
    pub x: f64,
    pub y: f64,
    pub monitor: String,
    pub size_px: f64,
    pub friction: f64,
    pub restitution: f64,
    pub throw_threshold: f64,
    pub rest_threshold: f64,
    pub velocity_sample_window_ms: f64,
    /// Phase-2 advanced mode: treat visible top-level window edges as
    /// obstacles so the orb can rest in gaps between windows (§2.4).
    pub window_collision: bool,
    /// Default fade for agent annotations (§4.1).
    pub annotation_duration_ms: u64,
}

impl Default for OrbConfig {
    fn default() -> Self {
        use blink_overlay::orb_physics as phys;
        Self {
            x: 1240.0,
            y: 780.0,
            monitor: "primary".into(),
            size_px: phys::DEFAULT_ORB_SIZE_PX,
            friction: phys::FRICTION_PER_FRAME,
            restitution: phys::RESTITUTION,
            throw_threshold: phys::THROW_THRESHOLD_PX_S,
            rest_threshold: phys::REST_THRESHOLD_PX_S,
            velocity_sample_window_ms: phys::VELOCITY_SAMPLE_WINDOW_MS,
            window_collision: false,
            annotation_duration_ms: blink_annotate::DEFAULT_AGENT_DURATION_MS,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct BlinkConfig {
    pub orb: OrbConfig,
}

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("toml parse: {0}")]
    Parse(#[from] toml::de::Error),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid config: {0}")]
    Invalid(String),
}

impl OrbConfig {
    /// Sanity-check the feel knobs; rejects values that would break physics.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if !(0.5..=0.999).contains(&self.friction) {
            return Err(ConfigError::Invalid(format!("friction {} outside 0.5..=0.999", self.friction)));
        }
        if !(0.0..0.95).contains(&self.restitution) {
            return Err(ConfigError::Invalid(format!("restitution {} outside 0.0..<0.95", self.restitution)));
        }
        if self.throw_threshold <= 0.0 || self.rest_threshold <= 0.0 {
            return Err(ConfigError::Invalid("thresholds must be > 0".into()));
        }
        if self.rest_threshold >= self.throw_threshold {
            return Err(ConfigError::Invalid("rest_threshold must be < throw_threshold".into()));
        }
        if !(24.0..=200.0).contains(&self.size_px) {
            return Err(ConfigError::Invalid(format!("size_px {} outside 24..=200", self.size_px)));
        }
        if !(40.0..=200.0).contains(&self.velocity_sample_window_ms) {
            return Err(ConfigError::Invalid(format!(
                "velocity_sample_window_ms {} outside 40..=200",
                self.velocity_sample_window_ms
            )));
        }
        Ok(())
    }

    /// Clamp the stored position back onto a valid rect (monitor removed, §2.5).
    pub fn clamp_to_rect(&mut self, min_x: f64, min_y: f64, max_x: f64, max_y: f64) {
        self.x = self.x.clamp(min_x, max_x);
        self.y = self.y.clamp(min_y, max_y);
    }
}

/// Runtime-tunable feel knobs (settings surface, Phase 4c). Every provided
/// value is clamped into its validated range before it touches the config,
/// so a live change can never leave the Orb in a state `validate()` rejects.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct OrbFeelOverride {
    pub size_px: Option<f64>,
    pub friction: Option<f64>,
    pub restitution: Option<f64>,
    pub throw_threshold: Option<f64>,
    pub rest_threshold: Option<f64>,
    pub window_collision: Option<bool>,
    /// Default fade for agent annotations (§4.1), ms; 1_000..=60_000.
    pub annotation_duration_ms: Option<u64>,
}

impl Default for OrbFeelOverride {
    fn default() -> Self {
        Self {
            size_px: None,
            friction: None,
            restitution: None,
            throw_threshold: None,
            rest_threshold: None,
            window_collision: None,
            annotation_duration_ms: None,
        }
    }
}

impl OrbFeelOverride {
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// Clamp every provided knob into the range `OrbConfig::validate`
    /// accepts, then apply. Fields left as `None` keep their current value.
    pub fn apply_to(&self, orb: &mut OrbConfig) {
        if let Some(v) = self.size_px {
            orb.size_px = v.clamp(24.0, 200.0);
        }
        if let Some(v) = self.friction {
            orb.friction = v.clamp(0.5, 0.999);
        }
        if let Some(v) = self.restitution {
            orb.restitution = v.clamp(0.0, 0.949);
        }
        if let Some(v) = self.throw_threshold {
            orb.throw_threshold = v.clamp(40.0, 2_000.0);
        }
        if let Some(v) = self.rest_threshold {
            orb.rest_threshold = v.clamp(1.0, 1_999.0);
        }
        // Invariant: rest_threshold must stay strictly below throw_threshold.
        if orb.rest_threshold >= orb.throw_threshold {
            orb.rest_threshold = orb.throw_threshold / 2.0;
        }
        if let Some(v) = self.window_collision {
            orb.window_collision = v;
        }
        if let Some(v) = self.annotation_duration_ms {
            orb.annotation_duration_ms = v.clamp(1_000, blink_annotate::MAX_DURATION_MS);
        }
    }
}

impl BlinkConfig {
    pub fn load(path: &Path) -> Result<Self, ConfigError> {
        let text = std::fs::read_to_string(path)?;
        let cfg: BlinkConfig = toml::from_str(&text)?;
        cfg.orb.validate()?;
        Ok(cfg)
    }

    /// Load or fall back to spec defaults when no config exists yet.
    pub fn load_or_default(path: &Path) -> Self {
        Self::load(path).unwrap_or_default()
    }

    pub fn save(&self, path: &Path) -> Result<(), ConfigError> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let body = toml::to_string_pretty(self)
            .map_err(|e| ConfigError::Invalid(e.to_string()))?;
        std::fs::write(path, body)?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEC_TOML: &str = r#"
[orb]
x = 1240
y = 780
monitor = "primary"
size_px = 56
friction = 0.92
restitution = 0.55
throw_threshold = 120
window_collision = false
"#;

    #[test]
    fn parses_the_spec_config_block() {
        let cfg: BlinkConfig = toml::from_str(SPEC_TOML).unwrap();
        assert_eq!(cfg.orb.x, 1240.0);
        assert_eq!(cfg.orb.y, 780.0);
        assert_eq!(cfg.orb.monitor, "primary");
        assert_eq!(cfg.orb.size_px, 56.0);
        assert!(!cfg.orb.window_collision);
        // Fields absent from the spec block fall back to spec defaults.
        assert_eq!(cfg.orb.rest_threshold, 8.0);
        assert_eq!(cfg.orb.velocity_sample_window_ms, 100.0);
        assert_eq!(cfg.orb.annotation_duration_ms, 4_000);
        cfg.orb.validate().unwrap();
    }

    #[test]
    fn defaults_match_the_tuning_table() {
        let d = OrbConfig::default();
        assert_eq!(d.friction, 0.92);
        assert_eq!(d.restitution, 0.55);
        assert_eq!(d.throw_threshold, 120.0);
        assert_eq!(d.rest_threshold, 8.0);
        assert_eq!(d.velocity_sample_window_ms, 100.0);
        d.validate().unwrap();
    }

    #[test]
    fn roundtrips_through_disk() {
        let dir = std::env::temp_dir().join("blink-config-test");
        let path = dir.join("config.toml");
        let mut cfg = BlinkConfig::default();
        cfg.orb.x = -1920.0; // monitor left of primary (§2.5)
        cfg.orb.window_collision = true;
        cfg.save(&path).unwrap();
        let loaded = BlinkConfig::load(&path).unwrap();
        assert_eq!(loaded, cfg);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn validate_rejects_broken_feel_values() {
        let mut cfg = BlinkConfig::default();
        cfg.orb.friction = 1.5;
        assert!(cfg.orb.validate().is_err());
        cfg.orb = OrbConfig::default();
        cfg.orb.restitution = 1.0;
        assert!(cfg.orb.validate().is_err());
        cfg.orb = OrbConfig::default();
        cfg.orb.rest_threshold = 500.0; // >= throw threshold
        assert!(cfg.orb.validate().is_err());
    }

    #[test]
    fn override_clamps_every_feel_knob() {
        let mut cfg = OrbConfig::default();
        let over = OrbFeelOverride {
            annotation_duration_ms: None,
            size_px: Some(1_000.0),      // -> 200
            friction: Some(0.1),         // -> 0.5
            restitution: Some(5.0),      // -> 0.949
            throw_threshold: Some(0.0),  // -> 40
            rest_threshold: Some(99_999.0), // -> clamped, then kept < throw
            window_collision: Some(true),
        };
        over.apply_to(&mut cfg);
        assert_eq!(cfg.size_px, 200.0);
        assert_eq!(cfg.friction, 0.5);
        assert_eq!(cfg.restitution, 0.949);
        assert_eq!(cfg.throw_threshold, 40.0);
        assert!(cfg.rest_threshold < cfg.throw_threshold);
        assert!(cfg.window_collision);
        cfg.validate().unwrap();
    }

    #[test]
    fn empty_override_is_an_identity() {
        let mut cfg = OrbConfig::default();
        let before = cfg.clone();
        OrbFeelOverride::default().apply_to(&mut cfg);
        assert_eq!(cfg, before);
        assert!(OrbFeelOverride::default().is_empty());
    }

    #[test]
    fn override_rebalances_the_threshold_pair() {
        // A user raising rest_threshold above throw_threshold must keep the
        // physics invariant (rest < throw), not get rejected at the gate.
        let mut cfg = OrbConfig::default();
        OrbFeelOverride { rest_threshold: Some(2_000.0), ..Default::default() }.apply_to(&mut cfg);
        assert!(cfg.rest_threshold < cfg.throw_threshold);
        cfg.validate().unwrap();
    }

    #[test]
    fn clamp_recovers_a_lost_monitor_position() {
        let mut cfg = BlinkConfig::default();
        cfg.orb.x = -5_000.0;
        cfg.orb.y = 20_000.0;
        cfg.orb.clamp_to_rect(0.0, 0.0, 1_920.0, 1_080.0);
        assert_eq!((cfg.orb.x, cfg.orb.y), (0.0, 1_080.0));
    }
}
