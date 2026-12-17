//! blink-annotate — annotation primitives for the Blink visual layer.
//!
//! Spec: "Blink — Visual Layer Addendum" §4.1 (primitives), §4.3 (tool calls),
//! §4.5 (lifecycle). This crate is pure: no windowing, no I/O. It defines the
//! wire schema shared by the agent tool-caller, the Rust overlay runtime and
//! the Canvas renderer in `ui/src/overlay`.
//!
//! Wire shape (tool call → args object, internally tagged on `kind`):
//! `{"tool":"annotate","args":{"kind":"circle","x":400,"y":300,"r":50,"duration_ms":4000}}`

use serde::{Deserialize, Serialize};
use std::time::Duration;
use thiserror::Error;

/// Default fade duration for agent-generated annotations (§4.1).
pub const DEFAULT_AGENT_DURATION_MS: u64 = 4_000;
/// Laser dot fade time (~1 s, §4.1). Applies to agent and user lasers alike.
pub const LASER_FADE_MS: u64 = 1_000;
/// Hard cap on any explicit `duration_ms` (safety guard around the spec).
pub const MAX_DURATION_MS: u64 = 60_000;
pub const DEFAULT_TEXT_SIZE: f64 = 16.0;
pub const DEFAULT_STROKE_WIDTH: f64 = 3.0;
pub const MAX_TEXT_LEN: usize = 200;
pub const MAX_FREEHAND_POINTS: usize = 4_096;

/// Default ink colors (overridable per call via `color`).
pub const DEFAULT_INK: Color = Color::rgb(0x25, 0x63, 0xEB); // blue
pub const DEFAULT_HIGHLIGHT_INK: Color = Color::rgb(0xFA, 0xCC, 0x15); // amber
pub const DEFAULT_LASER_INK: Color = Color::rgb(0xEF, 0x44, 0x44); // red

pub type Point = [f64; 2];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnnotationKind {
    Circle,
    Rect,
    Arrow,
    Line,
    Highlight,
    Text,
    Freehand,
    Laser,
    Clear,
}

/// Validated sRGB color. Wire format `#RGB` / `#RRGGBB`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Color([u8; 3]);

impl Color {
    pub const fn rgb(r: u8, g: u8, b: u8) -> Self {
        Color([r, g, b])
    }

    pub fn parse(s: &str) -> Result<Self, AnnotationError> {
        let s = s.trim();
        let bad = || AnnotationError::BadColor(s.to_string());
        let hex = s.strip_prefix('#').ok_or_else(bad)?;
        let nibble = |c: u8| -> Result<u8, AnnotationError> {
            (c as char)
                .to_digit(16)
                .map(|d| d as u8)
                .ok_or_else(bad)
        };
        let (r, g, b) = match hex.len() {
            3 => {
                let b = hex.as_bytes();
                let v = |i: usize| -> Result<u8, AnnotationError> { nibble(b[i]).map(|d| d * 17) };
                (v(0)?, v(1)?, v(2)?)
            }
            6 => {
                let b = hex.as_bytes();
                let pair = |i: usize| -> Result<u8, AnnotationError> {
                    Ok(nibble(b[i])? * 16 + nibble(b[i + 1])?)
                };
                (pair(0)?, pair(2)?, pair(4)?)
            }
            _ => return Err(bad()),
        };
        Ok(Color([r, g, b]))
    }

    pub const fn channels(&self) -> [u8; 3] {
        self.0
    }

    pub fn to_hex(&self) -> String {
        format!("#{:02x}{:02x}{:02x}", self.0[0], self.0[1], self.0[2])
    }
}

impl std::fmt::Display for Color {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.to_hex())
    }
}

impl Serialize for Color {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&self.to_hex())
    }
}

impl<'de> Deserialize<'de> for Color {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let s = String::deserialize(deserializer)?;
        Color::parse(&s).map_err(serde::de::Error::custom)
    }
}

/// One annotation primitive (§4.1). Coordinates are in the coordinate space of
/// the emitting side (virtual-desktop physical px from the agent; the runtime
/// converts to monitor-local logical px via [`Annotation::map_coords`]).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Annotation {
    Circle {
        x: f64,
        y: f64,
        r: f64,
        #[serde(default)]
        color: Option<Color>,
        #[serde(default)]
        stroke_width: Option<f64>,
        #[serde(default)]
        duration_ms: Option<u64>,
    },
    Rect {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        #[serde(default)]
        color: Option<Color>,
        #[serde(default)]
        fill: Option<bool>,
        #[serde(default)]
        duration_ms: Option<u64>,
    },
    Arrow {
        from: Point,
        to: Point,
        #[serde(default)]
        color: Option<Color>,
        #[serde(default)]
        duration_ms: Option<u64>,
    },
    Line {
        from: Point,
        to: Point,
        #[serde(default)]
        color: Option<Color>,
        #[serde(default)]
        stroke_width: Option<f64>,
        #[serde(default)]
        duration_ms: Option<u64>,
    },
    Highlight {
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        #[serde(default)]
        color: Option<Color>,
        #[serde(default)]
        duration_ms: Option<u64>,
    },
    Text {
        x: f64,
        y: f64,
        text: String,
        #[serde(default)]
        size: Option<f64>,
        #[serde(default)]
        color: Option<Color>,
        #[serde(default)]
        duration_ms: Option<u64>,
    },
    Freehand {
        points: Vec<Point>,
        #[serde(default)]
        color: Option<Color>,
        #[serde(default)]
        stroke_width: Option<f64>,
        #[serde(default)]
        duration_ms: Option<u64>,
    },
    Laser {
        x: f64,
        y: f64,
    },
    Clear,
}

#[derive(Debug, Error, PartialEq)]
pub enum AnnotationError {
    #[error("`{field}` must be a finite number")]
    NonFinite { field: &'static str },
    #[error("`{field}` must be > 0")]
    NotPositive { field: &'static str },
    #[error("text must be 1..={MAX_TEXT_LEN} chars")]
    TextLength,
    #[error("freehand needs 2..={MAX_FREEHAND_POINTS} points")]
    FreehandPoints,
    #[error("duration_ms {0} exceeds the {MAX_DURATION_MS}ms cap")]
    DurationTooLong(u64),
    #[error("invalid color `{0}` (expected #RGB or #RRGGBB)")]
    BadColor(String),
    #[error("bad tool-call payload: {0}")]
    Payload(String),
}

fn fin(field: &'static str, v: f64) -> Result<(), AnnotationError> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(AnnotationError::NonFinite { field })
    }
}

fn pos(field: &'static str, v: f64) -> Result<(), AnnotationError> {
    fin(field, v)?;
    if v > 0.0 {
        Ok(())
    } else {
        Err(AnnotationError::NotPositive { field })
    }
}

fn check_duration(d: Option<u64>) -> Result<(), AnnotationError> {
    match d {
        Some(ms) if ms > MAX_DURATION_MS => Err(AnnotationError::DurationTooLong(ms)),
        _ => Ok(()),
    }
}

impl Annotation {
    pub fn kind(&self) -> AnnotationKind {
        match self {
            Annotation::Circle { .. } => AnnotationKind::Circle,
            Annotation::Rect { .. } => AnnotationKind::Rect,
            Annotation::Arrow { .. } => AnnotationKind::Arrow,
            Annotation::Line { .. } => AnnotationKind::Line,
            Annotation::Highlight { .. } => AnnotationKind::Highlight,
            Annotation::Text { .. } => AnnotationKind::Text,
            Annotation::Freehand { .. } => AnnotationKind::Freehand,
            Annotation::Laser { .. } => AnnotationKind::Laser,
            Annotation::Clear => AnnotationKind::Clear,
        }
    }

    /// Validate geometry, text, point counts and duration caps (§4.1).
    pub fn validate(&self) -> Result<(), AnnotationError> {
        match self {
            Annotation::Circle { x, y, r, duration_ms, .. } => {
                fin("x", *x)?;
                fin("y", *y)?;
                pos("r", *r)?;
                check_duration(*duration_ms)
            }
            Annotation::Rect { x, y, w, h, duration_ms, .. }
            | Annotation::Highlight { x, y, w, h, duration_ms, .. } => {
                fin("x", *x)?;
                fin("y", *y)?;
                pos("w", *w)?;
                pos("h", *h)?;
                check_duration(*duration_ms)
            }
            Annotation::Arrow { from, to, duration_ms, .. }
            | Annotation::Line { from, to, duration_ms, .. } => {
                fin("from[0]", from[0])?;
                fin("from[1]", from[1])?;
                fin("to[0]", to[0])?;
                fin("to[1]", to[1])?;
                check_duration(*duration_ms)
            }
            Annotation::Text { x, y, text, size, duration_ms, .. } => {
                fin("x", *x)?;
                fin("y", *y)?;
                if let Some(s) = size {
                    pos("size", *s)?;
                }
                if text.is_empty() || text.chars().count() > MAX_TEXT_LEN {
                    return Err(AnnotationError::TextLength);
                }
                check_duration(*duration_ms)
            }
            Annotation::Freehand { points, duration_ms, .. } => {
                if points.len() < 2 || points.len() > MAX_FREEHAND_POINTS {
                    return Err(AnnotationError::FreehandPoints);
                }
                for p in points.iter() {
                    fin("points[i][0]", p[0])?;
                    fin("points[i][1]", p[1])?;
                }
                check_duration(*duration_ms)
            }
            Annotation::Laser { x, y } => {
                fin("x", *x)?;
                fin("y", *y)
            }
            Annotation::Clear => Ok(()),
        }
    }

    /// Explicit `duration_ms` from the tool call, if any.
    pub fn requested_duration_ms(&self) -> Option<u64> {
        match self {
            Annotation::Circle { duration_ms, .. }
            | Annotation::Rect { duration_ms, .. }
            | Annotation::Arrow { duration_ms, .. }
            | Annotation::Line { duration_ms, .. }
            | Annotation::Highlight { duration_ms, .. }
            | Annotation::Text { duration_ms, .. }
            | Annotation::Freehand { duration_ms, .. } => *duration_ms,
            Annotation::Laser { .. } => None,
            Annotation::Clear => None,
        }
    }

    /// Effective fade duration (§4.1, §4.5):
    /// - agent-generated: explicit value, else 4000 ms;
    /// - user-drawn: persists until cleared (never auto-fades);
    /// - laser: always ~1000 ms;
    /// - clear: no duration (it is an action, not a shape).
    pub fn effective_duration(&self, user_drawn: bool) -> Option<Duration> {
        match self {
            Annotation::Clear => None,
            Annotation::Laser { .. } => Some(Duration::from_millis(LASER_FADE_MS)),
            _ if user_drawn => None,
            other => Some(Duration::from_millis(
                other
                    .requested_duration_ms()
                    .unwrap_or(DEFAULT_AGENT_DURATION_MS),
            )),
        }
    }

    /// Default ink for this primitive when no `color` was supplied.
    pub fn default_color(&self) -> Color {
        match self {
            Annotation::Highlight { .. } => DEFAULT_HIGHLIGHT_INK,
            Annotation::Laser { .. } => DEFAULT_LASER_INK,
            _ => DEFAULT_INK,
        }
    }

    pub fn resolve_color(&self) -> Color {
        let c = match self {
            Annotation::Circle { color, .. }
            | Annotation::Rect { color, .. }
            | Annotation::Arrow { color, .. }
            | Annotation::Line { color, .. }
            | Annotation::Highlight { color, .. }
            | Annotation::Text { color, .. }
            | Annotation::Freehand { color, .. } => *color,
            Annotation::Laser { .. } | Annotation::Clear => None,
        };
        c.unwrap_or_else(|| self.default_color())
    }

    pub fn resolve_stroke_width(&self) -> f64 {
        match self {
            Annotation::Circle { stroke_width, .. }
            | Annotation::Line { stroke_width, .. }
            | Annotation::Freehand { stroke_width, .. } => stroke_width.unwrap_or(DEFAULT_STROKE_WIDTH),
            _ => DEFAULT_STROKE_WIDTH,
        }
    }

    /// Anchor point used for monitor routing (which screen draws this shape).
    pub fn anchor(&self) -> Option<Point> {
        match self {
            Annotation::Circle { x, y, .. } | Annotation::Rect { x, y, .. }
            | Annotation::Highlight { x, y, .. } | Annotation::Text { x, y, .. }
            | Annotation::Laser { x, y } => Some([*x, *y]),
            Annotation::Arrow { from, .. } | Annotation::Line { from, .. } => Some(*from),
            Annotation::Freehand { points, .. } => points.first().copied(),
            Annotation::Clear => None,
        }
    }

    /// Rewrite every coordinate through `f` and scale metric fields by `scale`.
    /// Used by the runtime to convert virtual-desktop physical px into a
    /// monitor's local logical px (§6.4 DPI rule).
    pub fn map_coords(self, f: &mut dyn FnMut(f64, f64) -> (f64, f64), scale: f64) -> Annotation {
        match self {
            Annotation::Circle { x, y, r, color, stroke_width, duration_ms } => {
                let (x, y) = f(x, y);
                Annotation::Circle { x, y, r: r * scale, color, stroke_width: stroke_width.map(|w| w * scale), duration_ms }
            }
            Annotation::Rect { x, y, w, h, color, fill, duration_ms } => {
                let (x, y) = f(x, y);
                Annotation::Rect { x, y, w: w * scale, h: h * scale, color, fill, duration_ms }
            }
            Annotation::Arrow { from, to, color, duration_ms } => {
                let (fx, fy) = f(from[0], from[1]);
                let (tx, ty) = f(to[0], to[1]);
                Annotation::Arrow { from: [fx, fy], to: [tx, ty], color, duration_ms }
            }
            Annotation::Line { from, to, color, stroke_width, duration_ms } => {
                let (fx, fy) = f(from[0], from[1]);
                let (tx, ty) = f(to[0], to[1]);
                Annotation::Line { from: [fx, fy], to: [tx, ty], color, stroke_width: stroke_width.map(|w| w * scale), duration_ms }
            }
            Annotation::Highlight { x, y, w, h, color, duration_ms } => {
                let (x, y) = f(x, y);
                Annotation::Highlight { x, y, w: w * scale, h: h * scale, color, duration_ms }
            }
            Annotation::Text { x, y, text, size, color, duration_ms } => {
                let (x, y) = f(x, y);
                Annotation::Text { x, y, text, size: size.map(|s| s * scale), color, duration_ms }
            }
            Annotation::Freehand { points, color, stroke_width, duration_ms } => {
                let points = points
                    .into_iter()
                    .map(|p| {
                        let (x, y) = f(p[0], p[1]);
                        [x, y]
                    })
                    .collect();
                Annotation::Freehand { points, color, stroke_width: stroke_width.map(|w| w * scale), duration_ms }
            }
            Annotation::Laser { x, y } => {
                let (x, y) = f(x, y);
                Annotation::Laser { x, y }
            }
            Annotation::Clear => Annotation::Clear,
        }
    }

    /// Serialize as the full tool-call envelope (§4.3).
    pub fn to_tool_call(&self) -> Result<serde_json::Value, AnnotationError> {
        let args = serde_json::to_value(self).map_err(|e| AnnotationError::Payload(e.to_string()))?;
        Ok(serde_json::json!({ "tool": "annotate", "args": args }))
    }

    /// Parse a full tool-call envelope (§4.3) into a primitive.
    pub fn from_tool_call(v: &serde_json::Value) -> Result<Self, AnnotationError> {
        let obj = v
            .as_object()
            .ok_or_else(|| AnnotationError::Payload("expected an object".into()))?;
        if obj.get("tool").and_then(|t| t.as_str()) != Some("annotate") {
            return Err(AnnotationError::Payload("`tool` must be \"annotate\"".into()));
        }
        let args = obj
            .get("args")
            .ok_or_else(|| AnnotationError::Payload("missing `args`".into()))?;
        let annotation: Annotation =
            serde_json::from_value(args.clone()).map_err(|e| AnnotationError::Payload(e.to_string()))?;
        annotation.validate()?;
        Ok(annotation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec_tool_calls() -> Vec<serde_json::Value> {
        vec![
            serde_json::json!({"tool":"annotate","args":{"kind":"circle","x":400,"y":300,"r":50,"duration_ms":4000}}),
            serde_json::json!({"tool":"annotate","args":{"kind":"arrow","from":[180,220],"to":[400,300],"duration_ms":4000}}),
            serde_json::json!({"tool":"annotate","args":{"kind":"text","x":420,"y":260,"text":"Click here","duration_ms":4000}}),
            serde_json::json!({"tool":"annotate","args":{"kind":"highlight","x":200,"y":500,"w":600,"h":34,"duration_ms":3000}}),
            serde_json::json!({"tool":"annotate","args":{"kind":"laser","x":720,"y":410}}),
            serde_json::json!({"tool":"annotate","args":{"kind":"clear"}}),
        ]
    }

    #[test]
    fn parses_every_spec_example() {
        for call in spec_tool_calls() {
            let a = Annotation::from_tool_call(&call).expect("valid spec example");
            // Roundtrip contract: model-level stability (integer vs float JSON
            // formatting of coordinates is not part of the contract — the
            // agent is free to emit either).
            let re = Annotation::from_tool_call(&a.to_tool_call().unwrap())
                .expect("roundtrip must re-parse");
            assert_eq!(a, re, "model-level roundtrip must be stable for {call}");
        }
    }

    #[test]
    fn kinds_are_stable() {
        let a = Annotation::from_tool_call(&serde_json::json!({"tool":"annotate","args":{"kind":"freehand","points":[[0,0],[10,10],[20,0]]}})).unwrap();
        assert_eq!(a.kind(), AnnotationKind::Freehand);
        let c = Annotation::from_tool_call(&serde_json::json!({"tool":"annotate","args":{"kind":"rect","x":1,"y":2,"w":3,"h":4,"fill":true}})).unwrap();
        assert_eq!(c.kind(), AnnotationKind::Rect);
    }

    #[test]
    fn rejects_bad_geometry() {
        let bad = |args: serde_json::Value| {
            Annotation::from_tool_call(&serde_json::json!({"tool":"annotate","args":args})).is_err()
        };
        assert!(bad(serde_json::json!({"kind":"circle","x":0,"y":0,"r":0})), "r must be > 0");
        assert!(bad(serde_json::json!({"kind":"circle","x":0,"y":0,"r":-5})));
        assert!(bad(serde_json::json!({"kind":"rect","x":0,"y":0,"w":0,"h":10})), "w must be > 0");
        assert!(bad(serde_json::json!({"kind":"text","x":0,"y":0,"text":""})), "text must be non-empty");
        assert!(bad(serde_json::json!({"kind":"freehand","points":[[1,1]]})), "freehand needs >= 2 points");
        assert!(bad(serde_json::json!({"kind":"circle","x":0,"y":0,"r":10,"duration_ms":999_999})), "duration cap");
        assert!(bad(serde_json::json!({"kind":"unknown","x":0})), "unknown kind rejected");
    }

    #[test]
    fn rejects_non_finite() {
        let a = Annotation::Circle { x: f64::NAN, y: 0.0, r: 10.0, color: None, stroke_width: None, duration_ms: None };
        assert!(matches!(a.validate(), Err(AnnotationError::NonFinite { field: "x" })));
    }

    #[test]
    fn duration_lifecycle_matches_spec() {
        // agent: explicit override wins, else 4000 ms
        let circle = Annotation::from_tool_call(&serde_json::json!({"tool":"annotate","args":{"kind":"circle","x":0,"y":0,"r":10}})).unwrap();
        assert_eq!(circle.effective_duration(false).unwrap(), Duration::from_millis(4_000));
        let hl = Annotation::from_tool_call(&serde_json::json!({"tool":"annotate","args":{"kind":"highlight","x":0,"y":0,"w":10,"h":5,"duration_ms":3000}})).unwrap();
        assert_eq!(hl.effective_duration(false).unwrap(), Duration::from_millis(3_000));
        // user-drawn: persists until cleared
        assert_eq!(circle.effective_duration(true), None);
        // laser always ~1s
        let laser = Annotation::Laser { x: 5.0, y: 5.0 };
        assert_eq!(laser.effective_duration(false).unwrap(), Duration::from_millis(LASER_FADE_MS));
        assert_eq!(laser.effective_duration(true).unwrap(), Duration::from_millis(LASER_FADE_MS));
    }

    #[test]
    fn colors_roundtrip_and_validate() {
        assert_eq!(Color::parse("#ff004c").unwrap(), Color::rgb(0xff, 0x00, 0x4c));
        assert_eq!(Color::parse("#f0c").unwrap(), Color::rgb(0xff, 0x00, 0xcc));
        assert_eq!(Color::rgb(1, 2, 3).to_hex(), "#010203");
        assert!(Color::parse("ff004c").is_err(), "missing # is rejected");
        assert!(Color::parse("#12").is_err());
        assert!(Color::parse("#zzzzzz").is_err());
        let a = Annotation::from_tool_call(&serde_json::json!({"tool":"annotate","args":{"kind":"circle","x":0,"y":0,"r":9,"color":"#0af"}})).unwrap();
        assert_eq!(a.resolve_color(), Color::rgb(0x00, 0xaa, 0xff));
    }

    #[test]
    fn default_colors_follow_role() {
        let hl = Annotation::Highlight { x: 0.0, y: 0.0, w: 10.0, h: 4.0, color: None, duration_ms: None };
        assert_eq!(hl.resolve_color(), DEFAULT_HIGHLIGHT_INK);
        let line = Annotation::Line { from: [0.0, 0.0], to: [9.0, 9.0], color: None, stroke_width: None, duration_ms: None };
        assert_eq!(line.resolve_color(), DEFAULT_INK);
        assert_eq!(line.resolve_stroke_width(), DEFAULT_STROKE_WIDTH);
    }

    #[test]
    fn map_coords_converts_virtual_to_monitor_local() {
        // virtual (1300, 500), monitor origin (1280, 0), scale 1.25 → local (16, 400)
        let a = Annotation::Circle { x: 1300.0, y: 500.0, r: 50.0, color: None, stroke_width: Some(3.0), duration_ms: None };
        let mapped = a.map_coords(
            &mut |x, y| ((x - 1280.0) / 1.25, (y - 0.0) / 1.25),
            1.0 / 1.25,
        );
        match mapped {
            Annotation::Circle { x, y, r, stroke_width, .. } => {
                assert!((x - 16.0).abs() < 1e-9);
                assert!((y - 400.0).abs() < 1e-9);
                assert!((r - 40.0).abs() < 1e-9);
                assert!((stroke_width.unwrap() - 2.4).abs() < 1e-9);
            }
            other => panic!("wrong variant: {other:?}"),
        }
    }

    #[test]
    fn anchor_routes_to_the_shape_origin() {
        let arrow = Annotation::Arrow { from: [10.0, 20.0], to: [30.0, 40.0], color: None, duration_ms: None };
        assert_eq!(arrow.anchor(), Some([10.0, 20.0]));
        assert_eq!(Annotation::Clear.anchor(), None);
    }
}
