use crate::error::{CoreError, CoreResult};
use crate::openrouter::{AssistantTurn, ChatClient, OpenRouter, ToolCall};
use crate::screen::{normalized_to_real, ActionSink, Frame, ScreenSource};
use crate::tools::{parse_tool_call, tools_schema, try_parse_content_action, ToolAction};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tokio::time::{sleep, Duration};

pub const DEFAULT_MAX_STEPS: u32 = 30;

#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub key: String,
    pub model: String,
    pub goal: String,
    pub max_steps: u32,
    /// pause between steps (Normal ~1100ms, Fastest ~350ms)
    pub step_delay_ms: u64,
    pub custom_instructions: Option<String>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct StepEvent {
    pub kind: String,
    pub step: u32,
    pub label: String,
    /// real screen px for overlay highlights (clicks)
    pub x: Option<i32>,
    pub y: Option<i32>,
}

#[derive(Clone, Default)]
pub struct RunHandle {
    pub stop: Arc<AtomicBool>,
    pub paused: Arc<AtomicBool>,
    pub steer: Arc<Mutex<Vec<String>>>,
}

impl RunHandle {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn should_stop(&self) -> bool {
        self.stop.load(Ordering::Relaxed)
    }
    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::Relaxed)
    }
    pub fn pop_steer(&self) -> Option<String> {
        self.steer.lock().ok()?.pop()
    }
}

fn system_message(cfg: &AgentConfig) -> Value {
    let mut s = String::from(
        "You are Blink, an agent that controls the user's computer screen in real time. \
The user is watching live and can interrupt at any moment.\n\n\
Every turn you receive ONE screenshot of the screen. Coordinates in tool calls are \
NORMALIZED 0..1000 across the image: x from left edge to right edge, y from top edge to bottom edge. \
The center of a target element is the correct click point.\n\n\
Rules:\n\
- Take exactly ONE action per turn by calling ONE tool, then stop. A fresh screenshot arrives next turn.\n\
- Prefer clicking real UI. Click a text field before typing into it. To submit, press \"enter\" or click the submit button.\n\
- Open desktop icons with double_click, in-app buttons with click.\n\
- If the screen did not change after your action, try a different approach; never repeat the same failing action more than twice.\n\
- Use scroll to reveal more content, wait to let things load.\n\
- When the goal is fully achieved call done with a short summary. If impossible, call done and explain why.\n\
- NEVER perform destructive actions (deleting files or data, sending money, sending messages) unless the user's goal explicitly requires it.\n\
- Respond ONLY with tool calls, never prose. Final summaries go in the done tool.\n",
    );
    if let Some(ci) = &cfg.custom_instructions {
        if !ci.trim().is_empty() {
            s.push_str("\nCUSTOM INSTRUCTIONS from the user (follow them):\n");
            s.push_str(ci.trim());
            s.push('\n');
        }
    }
    json!({"role": "system", "content": s})
}

fn state_message(frame: &Frame, cfg: &AgentConfig, step: u32, last_action: &str) -> Value {
    let note = if last_action.is_empty() {
        "This is the first screenshot. Start working on the goal.".to_string()
    } else {
        format!("Your last action was: {last_action}. Here is the fresh screenshot.")
    };
    json!({
        "role": "user",
        "content": [
            {"type": "text", "text": format!("GOAL: {}\n\nSTEP {} of up to {}.\n{}. Choose the single next action tool call.", cfg.goal, step, cfg.max_steps, note)},
            {"type": "image_url", "image_url": {"url": format!("data:image/jpeg;base64,{}", frame.jpeg_b64)}}
        ]
    })
}

/// Replace images in older messages so context does not balloon.
fn strip_old_images(messages: &mut Vec<Value>) {
    let len = messages.len();
    for (i, m) in messages.iter_mut().enumerate() {
        if i + 1 >= len {
            break;
        }
        if m["role"] == "user" && m["content"].is_array() {
            let parts = m["content"].as_array().unwrap().clone();
            let has_img = parts.iter().any(|p| p["type"] == "image_url");
            if has_img {
                let text_parts: Vec<Value> = parts
                    .iter()
                    .filter(|p| p["type"] == "text")
                    .cloned()
                    .collect();
                let mut new_parts = text_parts;
                new_parts.push(json!({"type":"text","text":"[older screenshot removed to save context]"}));
                *m = json!({"role": "user", "content": new_parts});
            }
        }
    }
}

/// Keep context bounded.
fn trim_messages(messages: &mut Vec<Value>, cap: usize) {
    if messages.len() <= cap {
        return;
    }
    let system = messages[0].clone();
    let goal = messages.get(1).cloned().unwrap_or(Value::Null);
    let keep_tail: Vec<Value> = messages[2..].to_vec();
    let cut = keep_tail.len().saturating_sub(cap - 2);
    let mut next = vec![system, goal];
    next.extend(keep_tail.into_iter().skip(cut));
    *messages = next;
}

fn assistant_message(turn: &AssistantTurn) -> Value {
    let content = turn.content.clone().unwrap_or_default();
    let mut m = json!({"role": "assistant", "content": if content.is_empty() { Value::Null } else { json!(content) }});
    if !turn.tool_calls.is_empty() {
        m["tool_calls"] = json!(turn
            .tool_calls
            .iter()
            .map(|tc| json!({
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.name, "arguments": tc.arguments}
            }))
            .collect::<Vec<_>>());
        if m["content"].as_str().map(|s| s.is_empty()).unwrap_or(false) {
            m["content"] = Value::Null;
        }
    }
    m
}

fn tool_result_msg(call_id: &str, content: &str) -> Value {
    json!({"role": "tool", "tool_call_id": call_id, "content": content})
}

pub struct RunHooks {
    pub on_event: Arc<dyn Fn(StepEvent) + Send + Sync>,
}

fn emit(hooks: &RunHooks, kind: &str, step: u32, label: &str, x: Option<i32>, y: Option<i32>) {
    (hooks.on_event)(StepEvent {
        kind: kind.to_string(),
        step,
        label: label.to_string(),
        x,
        y,
    });
}

pub async fn run(
    cfg: AgentConfig,
    screen: Arc<dyn ScreenSource>,
    sink: Arc<dyn ActionSink>,
    client: Arc<dyn ChatClient>,
    handle: RunHandle,
    hooks: RunHooks,
) -> CoreResult<String> {
    let or_note = || {};
    let _ = or_note;
    emit(&hooks, "start", 0, &format!("session started — model {}", cfg.model), None, None);
    let mut messages = vec![system_message(&cfg), json!({"role": "user", "content": format!("GOAL: {}", cfg.goal)})];
    let mut last_action = String::new();

    for step in 1..=cfg.max_steps.max(1) {
        if handle.should_stop() {
            emit(&hooks, "stopped", step, "stopped by user", None, None);
            return Ok("Stopped by user.".to_string());
        }
        while handle.is_paused() && !handle.should_stop() {
            emit(&hooks, "paused", step, "user took over — waiting", None, None);
            sleep(Duration::from_millis(400)).await;
            if handle.is_paused() {
                // only emit once per pause cycle is fine (UI dedupes)
            }
        }
        if handle.should_stop() {
            emit(&hooks, "stopped", step, "stopped by user", None, None);
            return Ok("Stopped by user.".to_string());
        }
        if let Some(s) = handle.pop_steer() {
            let s = s.trim();
            if !s.is_empty() {
                if s.eq_ignore_ascii_case("resume") {
                    handle.paused.store(false, Ordering::Relaxed);
                }
                emit(&hooks, "steer", step, s, None, None);
                messages.push(json!({"role":"user","content":format!("USER STEER (interrupt, follow this): {s}")}));
            }
        }

        // fresh screen
        let frame = match screen.screenshot().await {
            Ok(f) => f,
            Err(e) => {
                emit(&hooks, "error", step, &format!("screenshot failed: {e}"), None, None);
                return Err(e);
            }
        };

        strip_old_images(&mut messages);
        messages.push(state_message(&frame, &cfg, step, &last_action));
        trim_messages(&mut messages, 80);
        emit(&hooks, "screen", step, "looking at the screen", None, None);

        let turn = match client
            .complete(&cfg.model, &messages, Some(&tools_schema()), 0.2)
            .await
        {
            Ok(t) => t,
            Err(CoreError::RateLimited(_m)) => {
                emit(&hooks, "error", step, "rate limited — cooling down 8s", None, None);
                sleep(Duration::from_secs(8)).await;
                messages.pop(); // drop state msg, retry next loop
                continue;
            }
            Err(e) => {
                emit(&hooks, "error", step, &format!("model error: {e}"), None, None);
                return Err(e);
            }
        };

        messages.push(assistant_message(&turn));

        let mut actions: Vec<(Option<ToolCall>, ToolAction)> = Vec::new();
        for tc in &turn.tool_calls {
            match parse_tool_call(tc) {
                Ok(a) => actions.push((Some(tc.clone()), a)),
                Err(e) => {
                    messages.push(tool_result_msg(&tc.id, &format!("error: {e}. Use exact tool schemas.")));
                    emit(&hooks, "result", step, &format!("rejected: {e}"), None, None);
                }
            }
        }
        if actions.is_empty() {
            if let Some(c) = &turn.content {
                if let Some(a) = try_parse_content_action(c) {
                    actions.push((None, a));
                } else {
                    emit(&hooks, "answer", step, c, None, None);
                    return Ok(c.clone());
                }
            } else {
                messages.push(json!({"role":"user","content":"Respond with exactly one tool call (click/type/key/scroll/wait/done)."}));
                continue;
            }
        }

        let mut executed_any = false;
        for (tc, action) in actions {
            if handle.should_stop() {
                emit(&hooks, "stopped", step, "stopped by user", None, None);
                return Ok("Stopped by user.".to_string());
            }
            if action.is_done() {
                let summary = match action {
                    ToolAction::Done { summary } => summary,
                    _ => unreachable!(),
                };
                if let Some(tc) = &tc {
                    messages.push(tool_result_msg(&tc.id, "ok"));
                }
                emit(&hooks, "done", step, &summary, None, None);
                return Ok(if summary.is_empty() { "Task finished.".to_string() } else { summary });
            }
            let label = action.label();
            let (ex, ey) = match &action {
                ToolAction::Click { x, y }
                | ToolAction::DoubleClick { x, y }
                | ToolAction::RightClick { x, y } => {
                    let (rx, ry) = normalized_to_real(&frame, *x, *y);
                    (Some(rx), Some(ry))
                }
                _ => (None, None),
            };
            emit(&hooks, "action", step, &label, ex, ey);
            let res: CoreResult<()> = match &action {
                ToolAction::Click { x, y } => {
                    let (rx, ry) = normalized_to_real(&frame, *x, *y);
                    sink.click(rx, ry).await
                }
                ToolAction::DoubleClick { x, y } => {
                    let (rx, ry) = normalized_to_real(&frame, *x, *y);
                    sink.double_click(rx, ry).await
                }
                ToolAction::RightClick { x, y } => {
                    let (rx, ry) = normalized_to_real(&frame, *x, *y);
                    sink.right_click(rx, ry).await
                }
                ToolAction::Type { text } => sink.type_text(text).await,
                ToolAction::Key { combo } => sink.key_combo(combo).await,
                ToolAction::Scroll { direction, amount } => {
                    sink.scroll(direction, amount.unwrap_or(5)).await
                }
                ToolAction::Wait { ms } => sink.wait_ms(ms.unwrap_or(500).min(3000) as u64).await,
                ToolAction::Done { .. } => unreachable!(),
            };
            let msg = match &res {
                Ok(_) => "ok — action dispatched; verify on the next screenshot".to_string(),
                Err(e) => format!("action failed: {e}"),
            };
            if let Some(tc) = &tc {
                messages.push(tool_result_msg(&tc.id, &msg));
            }
            last_action = label.clone();
            executed_any = true;
            if res.is_err() {
                emit(&hooks, "result", step, &format!("{label} failed"), ex, ey);
            } else {
                emit(&hooks, "result", step, &label, ex, ey);
            }
            // inter-action breathing room
            if !matches!(action, ToolAction::Wait { .. }) {
                sleep(Duration::from_millis(120)).await;
            }
        }
        if !executed_any && handle.should_stop() {
            break;
        }
        sleep(Duration::from_millis(cfg.step_delay_ms)).await;
    }

    emit(&hooks, "limit", cfg.max_steps, "stopped: max steps reached", None, None);
    Ok("Stopped: max steps reached without done().".to_string())
}

/// Convenience: run with a real OpenRouter client.
pub async fn run_with_openrouter(
    cfg: AgentConfig,
    screen: Arc<dyn ScreenSource>,
    sink: Arc<dyn ActionSink>,
    handle: RunHandle,
    hooks: RunHooks,
) -> CoreResult<String> {
    let client: Arc<dyn ChatClient> = Arc::new(OpenRouter::new(&cfg.key));
    run(cfg, screen, sink, client, handle, hooks).await
}
