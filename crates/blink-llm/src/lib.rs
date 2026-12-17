//! The tool-call LLM layer (§5 of the master spec).
//!
//! The planner emits **tool calls**, never raw coordinates: `open_app`,
//! `focus_window`, `launch_url`, the UIA family, `ocr_click`, `vlm_click`,
//! the annotate/orb visual family, `confirm`/`undo`/`done`. Two providers:
//! cloud (OpenRouter / any OpenAI-compatible endpoint — BYOK) and local
//! (Ollama at 127.0.0.1:11434). The parser is tolerant: models may answer
//! with the `tool_calls` API, a bare JSON object, or an array.

use async_trait::async_trait;
use blink_annotate::Annotation;
use blink_orb::state::OrbState;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum PlannerError {
    #[error("planner http error ({status}): {body}")]
    Http { status: u16, body: String },
    #[error("planner network error: {0}")]
    Network(String),
    #[error("planner returned no usable tool call: {0}")]
    NoToolCall(String),
    #[error("unknown tool in planner output: {0}")]
    UnknownTool(String),
}

/// Every tool the planner may emit (§5). Args are typed.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "tool", content = "args", rename_all = "snake_case")]
pub enum PlannedAction {
    OpenApp { app: String },
    FocusWindow { title: String },
    LaunchUrl { url: String },
    UiaInvoke { target: String },
    UiaToggle { target: String },
    UiaValue { target: String, value: String },
    UiaScroll { target: String, direction: String, amount: Option<i32> },
    OcrClick { text: String },
    VlmClick { description: String },
    RawClick { x: i32, y: i32 },
    Type { text: String },
    Key { combo: String },
    Scroll { direction: String, amount: Option<i32> },
    Annotate(#[serde(with = "annotation_serde")] Annotation),
    OrbMove { x: f64, y: f64, smooth: Option<bool> },
    OrbClick { x: f64, y: f64 },
    OrbState { state: OrbState },
    OrbPark,
    Done { summary: String },
}

mod annotation_serde {
    use blink_annotate::Annotation;
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<S: Serializer>(a: &Annotation, s: S) -> Result<S::Ok, S::Error> {
        Annotation::serialize(a, s)
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Annotation, D::Error> {
        Annotation::deserialize(d)
    }
}

impl PlannedAction {
    /// Short human label for transcript/HUD.
    pub fn label(&self) -> String {
        match self {
            PlannedAction::OpenApp { app } => format!("open {app}"),
            PlannedAction::FocusWindow { title } => format!("focus {title}"),
            PlannedAction::LaunchUrl { url } => format!("launch {url}"),
            PlannedAction::UiaInvoke { target } => format!("invoke {target}"),
            PlannedAction::UiaToggle { target } => format!("toggle {target}"),
            PlannedAction::UiaValue { target, value } => format!("set {target} = {value}"),
            PlannedAction::UiaScroll { target, direction, .. } => format!("scroll {target} {direction}"),
            PlannedAction::OcrClick { text } => format!("click text “{text}”"),
            PlannedAction::VlmClick { description } => format!("click {description}"),
            PlannedAction::RawClick { x, y } => format!("click ({x},{y})"),
            PlannedAction::Type { text } => format!("type “{text}”"),
            PlannedAction::Key { combo } => format!("press {combo}"),
            PlannedAction::Scroll { direction, .. } => format!("scroll {direction}"),
            PlannedAction::Annotate(a) => format!("annotate {:?}", a.kind()),
            PlannedAction::OrbMove { x, y, .. } => format!("orb → ({x:.0},{y:.0})"),
            PlannedAction::OrbClick { x, y } => format!("orb click ({x:.0},{y:.0})"),
            PlannedAction::OrbState { state } => format!("orb {state:?}"),
            PlannedAction::OrbPark => "park orb".into(),
            PlannedAction::Done { summary } => format!("done: {summary}"),
        }
    }

    pub fn is_visual_only(&self) -> bool {
        matches!(self, PlannedAction::Annotate(_) | PlannedAction::OrbMove { .. } | PlannedAction::OrbState { .. } | PlannedAction::OrbClick { .. } | PlannedAction::OrbPark)
    }
}

/// Context handed to the planner for one planning pass.
#[derive(Debug, Clone, Default)]
pub struct PlanContext {
    pub goal: String,
    /// base64 JPEG of the current screen (None = text-only plan)
    pub screen_b64: Option<String>,
    pub screen_w: u32,
    pub screen_h: u32,
    /// known app inventory for `open_app`
    pub app_inventory: Vec<String>,
    pub history: Vec<Value>,
    pub custom_instructions: Option<String>,
}

/// A planner turns context into an ordered action plan.
#[async_trait]
pub trait Planner: Send + Sync {
    fn name(&self) -> &str;
    async fn plan(&self, ctx: &PlanContext) -> Result<Vec<PlannedAction>, PlannerError>;
}

/// The JSON tool schema exposed to the model (§5 list).
pub fn tools_schema() -> Vec<Value> {
    let point = |props: Value| json!({"type":"object","properties":props,"required":[]});
    vec![
        json!({"type":"function","function":{"name":"open_app","description":"Launch or switch to an application by name","parameters":point(json!({"app":{"type":"string"}}))}}),
        json!({"type":"function","function":{"name":"focus_window","description":"Bring a window with this title to the foreground","parameters":point(json!({"title":{"type":"string"}}))}}),
        json!({"type":"function","function":{"name":"launch_url","description":"Open a URL in the default browser","parameters":point(json!({"url":{"type":"string"}}))}}),
        json!({"type":"function","function":{"name":"uia_invoke","description":"Invoke a UI Automation element by accessible name (no mouse movement)","parameters":point(json!({"target":{"type":"string"}}))}}),
        json!({"type":"function","function":{"name":"uia_toggle","description":"Toggle a UIA element (checkbox/toggle)","parameters":point(json!({"target":{"type":"string"}}))}}),
        json!({"type":"function","function":{"name":"uia_value","description":"Set the value of a UIA element (text field, slider)","parameters":point(json!({"target":{"type":"string"},"value":{"type":"string"}}))}}),
        json!({"type":"function","function":{"name":"uia_scroll","description":"Scroll a UIA container","parameters":point(json!({"target":{"type":"string"},"direction":{"type":"string","enum":["up","down"]},"amount":{"type":"integer"}}))}}),
        json!({"type":"function","function":{"name":"ocr_click","description":"Click the centre of visible text found by OCR","parameters":point(json!({"text":{"type":"string"}}))}}),
        json!({"type":"function","function":{"name":"vlm_click","description":"Ground and click a UI element by description using the vision model (canvas/image-only controls)","parameters":point(json!({"description":{"type":"string"}}))}}),
        json!({"type":"function","function":{"name":"annotate","description":"Draw an annotation over the screen","parameters":point(json!({}))}}),
        json!({"type":"function","function":{"name":"orb_move","description":"Move the Orb (visual only)","parameters":point(json!({"x":{"type":"number"},"y":{"type":"number"}}))}}),
        json!({"type":"function","function":{"name":"orb_state","description":"Set the Orb state","parameters":point(json!({"state":{"type":"string","enum":["idle","listening","thinking","acting","blocked","error"]}}))}}),
        json!({"type":"function","function":{"name":"orb_park","description":"Park the Orb at its home position","parameters":point(json!({}))}}),
        json!({"type":"function","function":{"name":"done","description":"Declare the goal complete with a one-line summary","parameters":point(json!({"summary":{"type":"string"}}))}}),
    ]
}

fn system_prompt(ctx: &PlanContext) -> String {
    let apps = ctx.app_inventory.join(", ");
    format!(
        "You are Blink, a Windows desktop agent. Convert the user's goal into the smallest ordered sequence of tool calls. \
Rules: prefer open_app/focus_window/launch_url/uia_* (tool path) over ocr_click, ocr_click over vlm_click, vlm_click over raw clicks. \
Emit orb_move + orb_state(acting) before the first real action, and annotate(circle/arrow/text) to point at targets when helpful (visual only, never between critical steps). \
End with done(summary). Known apps: {apps}. Coordinates, when unavoidable, are absolute screen pixels.\
{}",
        ctx.custom_instructions.as_ref().map(|c| format!("\nExtra instructions: {c}")).unwrap_or_default()
    )
}

fn user_content(ctx: &PlanContext) -> Value {
    let mut text = format!("GOAL: {}", ctx.goal);
    if ctx.screen_w > 0 {
        text.push_str(&format!("\nScreen: {}x{} px.", ctx.screen_w, ctx.screen_h));
    }
    let mut content = vec![json!({"type":"text","text":text})];
    if let Some(b64) = &ctx.screen_b64 {
        content.push(json!({"type":"image_url","image_url":{"url": format!("data:image/jpeg;base64,{b64}")}}));
    }
    json!(content)
}

/// Extract PlannedActions from a chat-completion response message
/// (tool_calls API, bare JSON object, or JSON array — tolerant).
pub fn parse_actions(message: &Value, vision_ground_fallback: bool) -> Result<Vec<PlannedAction>, PlannerError> {
    let mut out = Vec::new();
    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
        for c in calls {
            let name = c.pointer("/function/name").and_then(Value::as_str).unwrap_or_default().to_string();
            let args = c.pointer("/function/arguments").cloned().unwrap_or_else(|| json!({}));
            out.push(named_action(&name, &args)?);
        }
        if !out.is_empty() {
            return Ok(out);
        }
    }
    let content = message.get("content").and_then(Value::as_str).unwrap_or_default();
    for candidate in extract_json_objects(content) {
        let items: Vec<Value> = if candidate.is_array() {
            candidate.as_array().unwrap().clone()
        } else {
            vec![candidate]
        };
        for item in items {
            let name = item.get("tool").or_else(|| item.get("name")).and_then(Value::as_str).unwrap_or_default().to_string();
            let args = item.get("args").or_else(|| item.get("arguments")).cloned().unwrap_or_else(|| item.clone());
            match named_action(&name, &args) {
                Ok(a) => out.push(a),
                Err(PlannerError::UnknownTool(n)) if n.is_empty() => continue,
                Err(e) => return Err(e),
            }
        }
    }
    if out.is_empty() {
        // Some models just answer in prose — surface it, caller may retry.
        return Err(PlannerError::NoToolCall(
            content.chars().take(160).collect(),
        ));
    }
    let _ = vision_ground_fallback;
    Ok(out)
}

/// Pull balanced JSON objects/arrays out of prose.
fn extract_json_objects(s: &str) -> Vec<Value> {
    let mut out = Vec::new();
    let bytes: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == '{' || bytes[i] == '[' {
            let open = bytes[i];
            let close = if open == '{' { '}' } else { ']' };
            let mut depth = 0usize;
            let mut j = i;
            let mut in_str = false;
            let mut esc = false;
            while j < bytes.len() {
                let c = bytes[j];
                if in_str {
                    if esc { esc = false; }
                    else if c == '\\' { esc = true; }
                    else if c == '"' { in_str = false; }
                } else if c == '"' {
                    in_str = true;
                } else if c == open {
                    depth += 1;
                } else if c == close {
                    depth -= 1;
                    if depth == 0 {
                        if let Ok(v) = serde_json::from_str::<Value>(&bytes[i..=j].iter().collect::<String>()) {
                            out.push(v);
                        }
                        i = j + 1;
                        break;
                    }
                }
                j += 1;
            }
            if depth != 0 { break; }
        } else {
            i += 1;
        }
    }
    out
}

fn named_action(name: &str, args: &Value) -> Result<PlannedAction, PlannerError> {
    let g = |k: &str| args.get(k).cloned().unwrap_or(Value::Null);
    let s = |k: &str| g(k).as_str().map(|v| v.to_string());
    let n = |k: &str| g(k).as_f64();
    let i = |k: &str| g(k).as_i64().map(|v| v as i32);
    let a = match name {
        "open_app" => PlannedAction::OpenApp { app: s("app").ok_or_else(|| PlannerError::NoToolCall("open_app missing app".into()))? },
        "focus_window" => PlannedAction::FocusWindow { title: s("title").ok_or_else(|| PlannerError::NoToolCall("focus_window missing title".into()))? },
        "launch_url" => PlannedAction::LaunchUrl { url: s("url").ok_or_else(|| PlannerError::NoToolCall("launch_url missing url".into()))? },
        "uia_invoke" => PlannedAction::UiaInvoke { target: s("target").ok_or_else(|| PlannerError::NoToolCall("uia_invoke missing target".into()))? },
        "uia_toggle" => PlannedAction::UiaToggle { target: s("target").ok_or_else(|| PlannerError::NoToolCall("uia_toggle missing target".into()))? },
        "uia_value" => PlannedAction::UiaValue { target: s("target").unwrap_or_default(), value: s("value").unwrap_or_default() },
        "uia_scroll" => PlannedAction::UiaScroll { target: s("target").unwrap_or_default(), direction: s("direction").unwrap_or_else(|| "down".into()), amount: i("amount") },
        "ocr_click" => PlannedAction::OcrClick { text: s("text").ok_or_else(|| PlannerError::NoToolCall("ocr_click missing text".into()))? },
        "vlm_click" => PlannedAction::VlmClick { description: s("description").ok_or_else(|| PlannerError::NoToolCall("vlm_click missing description".into()))? },
        "raw_click" | "click" => PlannedAction::RawClick { x: i("x").unwrap_or(0), y: i("y").unwrap_or(0) },
        "type" => PlannedAction::Type { text: s("text").unwrap_or_default() },
        "key" | "press" => PlannedAction::Key { combo: s("combo").unwrap_or_else(|| "enter".into()) },
        "scroll" => PlannedAction::Scroll { direction: s("direction").unwrap_or_else(|| "down".into()), amount: i("amount") },
        "annotate" => {
            // Annotation is internally tagged on `kind` — the tool args parse directly.
            let ann: Annotation = serde_json::from_value(args.clone())
                .map_err(|e| PlannerError::NoToolCall(format!("bad annotate args: {e}")))?;
            PlannedAction::Annotate(ann)
        }
        "orb_move" => PlannedAction::OrbMove { x: n("x").unwrap_or(0.0), y: n("y").unwrap_or(0.0), smooth: g("smooth").as_bool() },
        "orb_click" => PlannedAction::OrbClick { x: n("x").unwrap_or(0.0), y: n("y").unwrap_or(0.0) },
        "orb_state" => {
            let st = s("state").unwrap_or_else(|| "idle".into());
            let state = serde_json::from_value::<OrbState>(json!(st)).unwrap_or(OrbState::Idle);
            PlannedAction::OrbState { state }
        }
        "orb_park" => PlannedAction::OrbPark,
        "done" => PlannedAction::Done { summary: s("summary").unwrap_or_else(|| "Task finished.".into()) },
        other => return Err(PlannerError::UnknownTool(other.to_string())),
    };
    Ok(a)
}

/// Cloud planner: OpenRouter or any OpenAI-compatible endpoint. BYOK.
pub struct CloudPlanner {
    http: reqwest::Client,
    base_url: String,
    api_key: String,
    pub model: String,
}

impl CloudPlanner {
    pub fn openrouter(api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self { http: reqwest::Client::new(), base_url: "https://openrouter.ai/api/v1".into(), api_key: api_key.into(), model: model.into() }
    }
    pub fn compatible(base_url: impl Into<String>, api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self { http: reqwest::Client::new(), base_url: base_url.into().trim_end_matches('/').to_string(), api_key: api_key.into(), model: model.into() }
    }
}

#[async_trait]
impl Planner for CloudPlanner {
    fn name(&self) -> &str {
        "cloud"
    }

    async fn plan(&self, ctx: &PlanContext) -> Result<Vec<PlannedAction>, PlannerError> {
        let body = json!({
            "model": self.model,
            "messages": [
                {"role":"system","content": system_prompt(ctx)},
                {"role":"user","content": user_content(ctx)}
            ],
            "tools": tools_schema(),
            "tool_choice": "auto",
        });
        let url = format!("{}/chat/completions", self.base_url);
        let resp = self.http.post(url)
            .bearer_auth(&self.api_key)
            .json(&body)
            .send().await
            .map_err(|e| PlannerError::Network(e.to_string()))?;
        let status = resp.status().as_u16();
        let text = resp.text().await.map_err(|e| PlannerError::Network(e.to_string()))?;
        if status != 200 {
            return Err(PlannerError::Http { status, body: text });
        }
        let v: Value = serde_json::from_str(&text).map_err(|e| PlannerError::Network(e.to_string()))?;
        let message = v.pointer("/choices/0/message").cloned().unwrap_or(Value::Null);
        parse_actions(&message, false)
    }
}

/// Local planner: Ollama chat API at 127.0.0.1:11434. Models come from the
/// model manager (e.g. `qwen3:0.8b` planner, `tev1:0.8b` judge). Vision
/// models accept images via the `images` field.
pub struct OllamaPlanner {
    http: reqwest::Client,
    pub base_url: String,
    pub model: String,
}

impl OllamaPlanner {
    pub fn new(model: impl Into<String>) -> Self {
        Self { http: reqwest::Client::new(), base_url: "http://127.0.0.1:11434".into(), model: model.into() }
    }
    pub fn with_base_url(mut self, base: impl Into<String>) -> Self {
        self.base_url = base.into().trim_end_matches('/').to_string();
        self
    }
}

#[async_trait]
impl Planner for OllamaPlanner {
    fn name(&self) -> &str {
        "local"
    }

    async fn plan(&self, ctx: &PlanContext) -> Result<Vec<PlannedAction>, PlannerError> {
        let mut user_msg = json!({"role":"user","content": user_content(ctx)});
        if let Some(b64) = &ctx.screen_b64 {
            user_msg["images"] = json!([b64]);
        }
        let body = json!({
            "model": self.model,
            "messages": [
                {"role":"system","content": system_prompt(ctx)},
                user_msg
            ],
            "stream": false,
            "format": "json",
        });
        let url = format!("{}/api/chat", self.base_url);
        let resp = self.http.post(url).json(&body).send().await
            .map_err(|e| PlannerError::Network(format!("{e} (is Ollama running at {}?)", self.base_url)))?;
        let status = resp.status().as_u16();
        let text = resp.text().await.map_err(|e| PlannerError::Network(e.to_string()))?;
        if status != 200 {
            return Err(PlannerError::Http { status, body: text });
        }
        let v: Value = serde_json::from_str(&text).map_err(|e| PlannerError::Network(e.to_string()))?;
        let content = v.pointer("/message/content").and_then(Value::as_str).unwrap_or_default().to_string();
        parse_actions(&json!({"content": content}), false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blink_annotate::Annotation;

    #[test]
    fn parses_tool_calls_api_shape() {
        let msg = json!({
            "tool_calls": [
                {"function": {"name": "open_app", "arguments": {"app": "Notion"}}},
                {"function": {"name": "orb_state", "arguments": {"state": "acting"}}}
            ]
        });
        let acts = parse_actions(&msg, false).unwrap();
        assert_eq!(acts[0], PlannedAction::OpenApp { app: "Notion".into() });
        assert_eq!(acts[1], PlannedAction::OrbState { state: OrbState::Acting });
    }

    #[test]
    fn parses_content_json_object_and_array() {
        let msg = json!({"content": r#"{"tool":"launch_url","args":{"url":"https://excalidraw.com"}}"#});
        let acts = parse_actions(&msg, false).unwrap();
        assert_eq!(acts[0], PlannedAction::LaunchUrl { url: "https://excalidraw.com".into() });

        let msg2 = json!({"content": r#"[{"tool":"orb_move","args":{"x":400,"y":300}},{"tool":"done","args":{"summary":"opened"}}]"#});
        let acts2 = parse_actions(&msg2, false).unwrap();
        assert_eq!(acts2.len(), 2);
        assert!(matches!(acts2[1], PlannedAction::Done { .. }));
    }

    #[test]
    fn parses_json_embedded_in_prose() {
        let msg = json!({"content": "Sure! Here is my plan: {\"tool\":\"ocr_click\",\"args\":{\"text\":\"Save\"}} — that should do it."});
        let acts = parse_actions(&msg, false).unwrap();
        assert_eq!(acts[0], PlannedAction::OcrClick { text: "Save".into() });
    }

    #[test]
    fn annotate_accepts_schema_shape() {
        let msg = json!({"content": r#"{"tool":"annotate","args":{"kind":"circle","x":400,"y":300,"r":50,"duration_ms":4000}}"#});
        let acts = parse_actions(&msg, false).unwrap();
        match &acts[0] {
            PlannedAction::Annotate(Annotation::Circle { x, y, r, .. }) => {
                assert_eq!((*x, *y, *r), (400.0, 300.0, 50.0));
            }
            other => panic!("wrong annotate: {other:?}"),
        }
    }

    #[test]
    fn unknown_tool_is_reported() {
        let msg = json!({"tool_calls": [{"function": {"name": "nuke_everything", "arguments": {}}}]});
        assert!(matches!(parse_actions(&msg, false), Err(PlannerError::UnknownTool(n)) if n == "nuke_everything"));
    }

    #[test]
    fn visual_only_never_blocks() {
        let a = PlannedAction::OrbMove { x: 1.0, y: 1.0, smooth: None };
        let b = PlannedAction::OpenApp { app: "x".into() };
        assert!(a.is_visual_only());
        assert!(!b.is_visual_only());
    }

    #[test]
    fn schema_lists_required_tools() {
        let names: Vec<String> = tools_schema().iter()
            .filter_map(|t| t.pointer("/function/name").and_then(Value::as_str).map(String::from))
            .collect();
        for required in ["open_app", "focus_window", "launch_url", "uia_invoke", "uia_toggle", "uia_value", "uia_scroll", "ocr_click", "vlm_click", "orb_move", "orb_state", "orb_park", "done"] {
            assert!(names.contains(&required.into()), "missing {required} in schema");
        }
    }

    #[test]
    fn labels_are_human() {
        assert_eq!(PlannedAction::OpenApp { app: "Slack".into() }.label(), "open Slack");
        assert_eq!(PlannedAction::OcrClick { text: "Save".into() }.label(), "click text \u{201c}Save\u{201d}");
    }
}
