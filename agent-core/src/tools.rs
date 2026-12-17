use crate::openrouter::ToolCall;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolAction {
    Click { x: i32, y: i32 },
    DoubleClick { x: i32, y: i32 },
    RightClick { x: i32, y: i32 },
    Type { text: String },
    Key { combo: String },
    Scroll { direction: String, amount: Option<i32> },
    Wait { ms: Option<u32> },
    Done { summary: String },
}

impl ToolAction {
    pub fn label(&self) -> String {
        match self {
            ToolAction::Click { x, y } => format!("click ({x},{y})"),
            ToolAction::DoubleClick { x, y } => format!("double-click ({x},{y})"),
            ToolAction::RightClick { x, y } => format!("right-click ({x},{y})"),
            ToolAction::Type { text } => format!("type {:?}", text),
            ToolAction::Key { combo } => format!("press {combo}"),
            ToolAction::Scroll { direction, amount } => {
                format!("scroll {} {}", direction, amount.unwrap_or(5))
            }
            ToolAction::Wait { ms } => format!("wait {}ms", ms.unwrap_or(500)),
            ToolAction::Done { summary } => format!("done — {summary}"),
        }
    }
    pub fn is_done(&self) -> bool {
        matches!(self, ToolAction::Done { .. })
    }
}

pub fn tools_schema() -> Vec<Value> {
    let point = |props| {
        json!({
            "type": "object",
            "properties": {
                "x": {"type": "integer", "description": "normalized x 0..1000 across the image width"},
                "y": {"type": "integer", "description": "normalized y 0..1000 across the image height"},
            },
            "required": ["x", "y"],
        })
    };
    vec![
        json!({"type":"function","function":{"name":"click","description":"Move the mouse and left-click once at the point (center of the target element). Use this for buttons, links, icons, menu items and text fields.","parameters":point(json!({}))}}),
        json!({"type":"function","function":{"name":"double_click","description":"Left-click twice quickly at the point. Use to open desktop icons or files.","parameters":point(json!({}))}}),
        json!({"type":"function","function":{"name":"right_click","description":"Right-click once at the point to open a context menu.","parameters":point(json!({}))}}),
        json!({"type":"function","function":{"name":"type","description":"Type this text on the keyboard (click a text field first if one is involved).","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}}),
        json!({"type":"function","function":{"name":"key","description":"Press a key or key combination, e.g. \"enter\", \"escape\", \"tab\", \"ctrl+s\", \"alt+tab\", \"win\", \"ctrl+shift+t\".","parameters":{"type":"object","properties":{"combo":{"type":"string"}},"required":["combo"]}}}),
        json!({"type":"function","function":{"name":"scroll","description":"Scroll the view under the cursor.","parameters":{"type":"object","properties":{"direction":{"type":"string","enum":["up","down","left","right"]},"amount":{"type":"integer","description":"clicks of the wheel, default 5"}},"required":["direction"]}}}),
        json!({"type":"function","function":{"name":"wait","description":"Wait for something to load, then take the next screenshot.","parameters":{"type":"object","properties":{"ms":{"type":"integer","description":"max 3000"}},"required":[]}}}),
        json!({"type":"function","function":{"name":"done","description":"Call when the goal is fully achieved (or impossible): give a 1-2 sentence summary.","parameters":{"type":"object","properties":{"summary":{"type":"string"}},"required":["summary"]}}}),
    ]
}

fn arg_i32(v: &serde_json::Value, k: &str) -> Result<i32, String> {
    v.get(k)
        .and_then(|x| x.as_i64())
        .map(|x| x as i32)
        .ok_or_else(|| format!("missing/invalid int arg '{k}'"))
}

pub fn parse_tool_call(call: &ToolCall) -> Result<ToolAction, String> {
    let args: serde_json::Value = serde_json::from_str(call.arguments.trim())
        .map_err(|e| format!("bad arguments json for '{}': {e}", call.name))?;
    match call.name.as_str() {
        "click" => Ok(ToolAction::Click { x: arg_i32(&args, "x")?, y: arg_i32(&args, "y")? }),
        "double_click" => Ok(ToolAction::DoubleClick { x: arg_i32(&args, "x")?, y: arg_i32(&args, "y")? }),
        "right_click" => Ok(ToolAction::RightClick { x: arg_i32(&args, "x")?, y: arg_i32(&args, "y")? }),
        "type" => Ok(ToolAction::Type {
            text: args["text"]
                .as_str()
                .ok_or("missing string arg 'text'")?
                .to_string(),
        }),
        "key" => Ok(ToolAction::Key {
            combo: args["combo"]
                .as_str()
                .ok_or("missing string arg 'combo'")?
                .trim()
                .to_lowercase(),
        }),
        "scroll" => Ok(ToolAction::Scroll {
            direction: args["direction"].as_str().unwrap_or("down").to_lowercase(),
            amount: args["amount"].as_i64().map(|a| a as i32),
        }),
        "wait" => Ok(ToolAction::Wait { ms: args["ms"].as_i64().map(|m| m as u32) }),
        "done" => Ok(ToolAction::Done {
            summary: args["summary"].as_str().unwrap_or("").to_string(),
        }),
        other => Err(format!("unknown tool '{other}'")),
    }
}

/// Fallback: some free models answer with JSON prose instead of a tool call.
pub fn try_parse_content_action(content: &str) -> Option<ToolAction> {
    let t = content.trim();
    let t = t
        .strip_prefix("```json")
        .or_else(|| t.strip_prefix("```"))
        .unwrap_or(t)
        .strip_suffix("```")
        .unwrap_or(t)
        .trim();
    let start = t.find('{')?;
    let end = t.rfind('}')?;
    let v: serde_json::Value = serde_json::from_str(&t[start..=end]).ok()?;
    let kind = v
        .get("action")
        .or_else(|| v.get("type"))
        .or_else(|| v.get("tool"))
        .or_else(|| v.get("name"))
        .and_then(|x| x.as_str())
        .map(|s| s.trim().to_lowercase())?;
    let xy = |k: &str| v.get(k).and_then(|x| x.as_i64()).map(|x| x as i32);
    match kind.as_str() {
        "click" => Some(ToolAction::Click { x: xy("x")?, y: xy("y")? }),
        "double_click" | "doubleclick" => Some(ToolAction::DoubleClick { x: xy("x")?, y: xy("y")? }),
        "right_click" | "rightclick" => Some(ToolAction::RightClick { x: xy("x")?, y: xy("y")? }),
        "type" | "write" => Some(ToolAction::Type { text: v.get("text")?.as_str()?.to_string() }),
        "key" | "press" | "hotkey" => Some(ToolAction::Key {
            combo: v.get("combo").or_else(|| v.get("key"))?.as_str()?.to_lowercase(),
        }),
        "scroll" => Some(ToolAction::Scroll {
            direction: v.get("direction").and_then(|d| d.as_str()).unwrap_or("down").to_string(),
            amount: v.get("amount").and_then(|a| a.as_i64()).map(|a| a as i32),
        }),
        "wait" => Some(ToolAction::Wait { ms: v.get("ms").and_then(|m| m.as_i64()).map(|m| m as u32) }),
        "done" | "finish" | "complete" => Some(ToolAction::Done {
            summary: v
                .get("summary")
                .or_else(|| v.get("result"))
                .and_then(|s| s.as_str())
                .unwrap_or("")
                .to_string(),
        }),
        _ => None,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum KeyToken {
    Ctrl,
    Alt,
    Shift,
    Meta,
    Enter,
    Esc,
    Tab,
    Backspace,
    Delete,
    Space,
    Home,
    End,
    PageUp,
    PageDown,
    Up,
    Down,
    Left,
    Right,
    F(u8),
    Char(char),
}

pub fn parse_combo(combo: &str) -> Vec<KeyToken> {
    combo
        .to_lowercase()
        .split('+')
        .filter_map(|p| {
            let p = p.trim();
            Some(match p {
                "ctrl" | "control" | "ctl" => KeyToken::Ctrl,
                "alt" | "option" => KeyToken::Alt,
                "shift" => KeyToken::Shift,
                "meta" | "win" | "windows" | "cmd" | "command" | "super" => KeyToken::Meta,
                "enter" | "return" | "cr" | "newline" => KeyToken::Enter,
                "esc" | "escape" => KeyToken::Esc,
                "tab" => KeyToken::Tab,
                "backspace" | "bs" => KeyToken::Backspace,
                "delete" | "del" => KeyToken::Delete,
                "space" => KeyToken::Space,
                "home" => KeyToken::Home,
                "end" => KeyToken::End,
                "pageup" | "pgup" => KeyToken::PageUp,
                "pagedown" | "pgdn" => KeyToken::PageDown,
                "up" | "arrowup" => KeyToken::Up,
                "down" | "arrowdown" => KeyToken::Down,
                "left" | "arrowleft" => KeyToken::Left,
                "right" | "arrowright" => KeyToken::Right,
                _ => {
                    if let Some(rest) = p.strip_prefix('f') {
                        if let Ok(n) = rest.parse::<u8>() {
                            if (1..=12).contains(&n) {
                                return Some(KeyToken::F(n));
                            }
                        }
                    }
                    let mut chars = p.chars();
                    match (chars.next(), chars.next()) {
                        (Some(c), None) => KeyToken::Char(c),
                        _ => return None,
                    }
                }
            })
        })
        .collect()
}
