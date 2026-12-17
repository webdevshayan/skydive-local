use agent_core::agent::{run, AgentConfig, RunHandle, RunHooks, StepEvent};
use agent_core::error::CoreResult;
use agent_core::openrouter::{AssistantTurn, ChatClient, ToolCall};
use agent_core::screen::{normalized_to_real, ActionSink, Frame, ScreenSource};
use agent_core::tools::{parse_combo, parse_tool_call, try_parse_content_action, KeyToken, ToolAction};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};

// ---------- mocks ----------

fn dummy_frame() -> Frame {
    Frame {
        jpeg_b64: "Zm9v".into(), // "foo"
        img_w: 1280,
        img_h: 800,
        screen_w: 1280,
        screen_h: 800,
        offset_x: 0,
        offset_y: 0,
        scale: 1.0,
    }
}

struct MockScreen {
    state: Mutex<u32>,
}

impl MockScreen {
    fn new() -> Self {
        Self { state: Mutex::new(0) }
    }
}

#[async_trait]
impl ScreenSource for MockScreen {
    async fn screenshot(&self) -> CoreResult<Frame> {
        Ok(dummy_frame())
    }
    async fn cursor(&self) -> (i32, i32) {
        (0, 0)
    }
}

struct MockSink {
    actions: Mutex<Vec<String>>,
    state: Arc<Mutex<u32>>,
    typed: Mutex<Vec<String>>,
}

fn to_norm(x: i32, y: i32) -> (i32, i32) {
    ((x * 1000) / 1280, (y * 1000) / 800)
}

#[async_trait]
impl ActionSink for MockSink {
    async fn click(&self, x: i32, y: i32) -> CoreResult<()> {
        self.actions.lock().unwrap().push(format!("click {x},{y}"));
        let (nx, ny) = to_norm(x, y);
        let mut st = self.state.lock().unwrap();
        match *st {
            0 if (nx - 156).abs() < 60 && (ny - 375).abs() < 60 => *st = 1,
            1 if (nx - 703).abs() < 80 && (ny - 875).abs() < 40 => *st = 2,
            2 if (nx - 500).abs() < 80 && (ny - 625).abs() < 80 => *st = 3,
            _ => {}
        }
        Ok(())
    }
    async fn double_click(&self, x: i32, y: i32) -> CoreResult<()> {
        self.actions.lock().unwrap().push(format!("double_click {x},{y}"));
        let (nx, ny) = to_norm(x, y);
        let mut st = self.state.lock().unwrap();
        if *st == 0 && (nx - 156).abs() < 60 && (ny - 375).abs() < 60 {
            *st = 1;
        }
        Ok(())
    }
    async fn right_click(&self, _x: i32, _y: i32) -> CoreResult<()> {
        Ok(())
    }
    async fn type_text(&self, text: &str) -> CoreResult<()> {
        self.actions.lock().unwrap().push(format!("type {text:?}"));
        self.typed.lock().unwrap().push(text.to_string());
        Ok(())
    }
    async fn key_combo(&self, combo: &str) -> CoreResult<()> {
        self.actions.lock().unwrap().push(format!("key {combo}"));
        Ok(())
    }
    async fn scroll(&self, direction: &str, _amount: i32) -> CoreResult<()> {
        self.actions.lock().unwrap().push(format!("scroll {direction}"));
        Ok(())
    }
    async fn wait_ms(&self, _ms: u64) -> CoreResult<()> {
        Ok(())
    }
}

struct MockClient {
    script: Mutex<Vec<AssistantTurn>>,
    seen: Mutex<Vec<Vec<Value>>>,
}

impl MockClient {
    fn scripted(seq: Vec<(&str, Value)>) -> Self {
        let turns = seq
            .into_iter()
            .enumerate()
            .map(|(i, (name, args))| AssistantTurn {
                content: None,
                tool_calls: vec![ToolCall {
                    id: format!("call_{i}"),
                    name: name.to_string(),
                    arguments: args.to_string(),
                }],
                finish_reason: Some("tool_calls".into()),
                usage: None,
            })
            .collect();
        Self {
            script: Mutex::new(turns),
            seen: Mutex::new(Vec::new()),
        }
    }
    fn empty() -> Self {
        Self {
            script: Mutex::new(Vec::new()),
            seen: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl ChatClient for MockClient {
    async fn complete(
        &self,
        _model: &str,
        messages: &[Value],
        _tools: Option<&[Value]>,
        _temperature: f32,
    ) -> CoreResult<AssistantTurn> {
        self.seen.lock().unwrap().push(messages.to_vec());
        let mut s = self.script.lock().unwrap();
        if s.is_empty() {
            return Ok(AssistantTurn {
                content: Some("I finished.".into()),
                tool_calls: vec![],
                finish_reason: Some("stop".into()),
                usage: None,
            });
        }
        Ok(s.remove(0))
    }
}

fn test_cfg(goal: &str) -> AgentConfig {
    AgentConfig {
        key: "test-key".into(),
        model: "mock/free-model".into(),
        goal: goal.to_string(),
        max_steps: 12,
        step_delay_ms: 0,
        custom_instructions: None,
    }
}

fn events_buf() -> (Arc<Mutex<Vec<String>>>, RunHooks) {
    let buf: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let b2 = buf.clone();
    let hooks = RunHooks {
        on_event: Arc::new(move |e: StepEvent| {
            b2.lock().unwrap().push(format!("{} s{} {}", e.kind, e.step, e.label));
        }),
    };
    (buf, hooks)
}

// ---------- unit tests: pure helpers ----------

#[test]
fn test_parse_tool_call() {
    let tc = ToolCall { id: "1".into(), name: "click".into(), arguments: r#"{"x":512,"y":333}"#.into() };
    assert_eq!(parse_tool_call(&tc).unwrap(), ToolAction::Click { x: 512, y: 333 });

    let tc = ToolCall { id: "2".into(), name: "type".into(), arguments: r#"{"text":"hello world"}"#.into() };
    assert_eq!(parse_tool_call(&tc).unwrap(), ToolAction::Type { text: "hello world".into() });

    let tc = ToolCall { id: "3".into(), name: "key".into(), arguments: r#"{"combo":"CTRL+S"}"#.into() };
    assert_eq!(parse_tool_call(&tc).unwrap(), ToolAction::Key { combo: "ctrl+s".into() });

    let tc = ToolCall { id: "4".into(), name: "click".into(), arguments: "not json".into() };
    assert!(parse_tool_call(&tc).is_err());

    let tc = ToolCall { id: "5".into(), name: "explode".into(), arguments: "{}".into() };
    assert!(parse_tool_call(&tc).is_err());
}

#[test]
fn test_content_fallback() {
    let a = try_parse_content_action("```json\n{\"action\":\"click\",\"x\":10,\"y\":20}\n```").unwrap();
    assert_eq!(a, ToolAction::Click { x: 10, y: 20 });

    let a = try_parse_content_action("Sure! {\"type\":\"done\",\"summary\":\"all good\"}").unwrap();
    assert_eq!(a, ToolAction::Done { summary: "all good".into() });

    assert!(try_parse_content_action("I will click the button now.").is_none());
}

#[test]
fn test_parse_combo() {
    assert_eq!(
        parse_combo("Ctrl+S"),
        vec![KeyToken::Ctrl, KeyToken::Char('s')]
    );
    assert_eq!(parse_combo("enter"), vec![KeyToken::Enter]);
    assert_eq!(parse_combo("ALT+F4"), vec![KeyToken::Alt, KeyToken::F(4)]);
    assert_eq!(parse_combo("win"), vec![KeyToken::Meta]);
    assert!(parse_combo("ctrl+alt+del").contains(&KeyToken::Delete));
}

#[test]
fn test_normalized_mapping() {
    let f = dummy_frame();
    let (x, y) = normalized_to_real(&f, 500, 500);
    assert_eq!((x, y), (640, 400));
    let (x, y) = normalized_to_real(&f, 1000, 1000);
    assert_eq!((x, y), (1280, 800));
    let (x, y) = normalized_to_real(&f, -5, 2000);
    assert_eq!((x, y), (0, 800));
}

#[test]
fn test_tool_action_labels() {
    assert_eq!(ToolAction::Click { x: 1, y: 2 }.label(), "click (1,2)");
    assert!(ToolAction::Done { summary: "x".into() }.is_done());
    assert!(!ToolAction::Click { x: 1, y: 2 }.is_done());
}

// ---------- unit tests: agent loop against mocks ----------

#[tokio::test]
async fn test_loop_full_flow() {
    let state = Arc::new(Mutex::new(0u32));
    let screen: Arc<dyn ScreenSource> = Arc::new(MockScreen::new());
    let sink: Arc<dyn ActionSink> = Arc::new(MockSink {
        actions: Mutex::new(Vec::new()),
        state: state.clone(),
        typed: Mutex::new(Vec::new()),
    });
    let client: Arc<dyn ChatClient> = Arc::new(MockClient::scripted(vec![
        ("double_click", json!({"x": 156, "y": 375})),
        ("type", json!({"text": "hello blink"})),
        ("click", json!({"x": 703, "y": 875})),
        ("click", json!({"x": 500, "y": 625})),
        ("done", json!({"summary": "Opened the app, typed the text and saved."})),
    ]));
    let (events, hooks) = events_buf();
    let handle = RunHandle::new();
    let summary = run(
        test_cfg("Open the app, type hello and save."),
        screen,
        sink.clone(),
        client,
        handle,
        hooks,
    )
    .await
    .unwrap();
    assert!(summary.contains("saved"), "summary: {summary}");
    assert_eq!(*state.lock().unwrap(), 3, "state machine should reach final state");
    let ev = events.lock().unwrap();
    assert!(ev.iter().any(|e| e.starts_with("done")));
    assert!(ev.iter().any(|e| e.starts_with("action")));
}

#[tokio::test]
async fn test_loop_prose_answer_finishes() {
    let screen: Arc<dyn ScreenSource> = Arc::new(MockScreen::new());
    let sink: Arc<dyn ActionSink> = Arc::new(MockSink {
        actions: Mutex::new(Vec::new()),
        state: Arc::new(Mutex::new(9)),
        typed: Mutex::new(Vec::new()),
    });
    let client: Arc<dyn ChatClient> = Arc::new(MockClient::empty());
    let (_, hooks) = events_buf();
    let out = run(
        test_cfg("Describe the screen"),
        screen,
        sink,
        client,
        RunHandle::new(),
        hooks,
    )
    .await
    .unwrap();
    assert_eq!(out, "I finished.");
}

#[tokio::test]
async fn test_loop_steering_injected() {
    let screen: Arc<dyn ScreenSource> = Arc::new(MockScreen::new());
    let sink: Arc<dyn ActionSink> = Arc::new(MockSink {
        actions: Mutex::new(Vec::new()),
        state: Arc::new(Mutex::new(0)),
        typed: Mutex::new(Vec::new()),
    });
    let client = Arc::new(MockClient::scripted(vec![
        ("wait", json!({"ms": 100})),
        ("done", json!({"summary": "done"})),
    ]));
    let handle = RunHandle::new();
    handle.steer.lock().unwrap().push("Focus the browser window first".into());
    let (_, hooks) = events_buf();
    let out = run(test_cfg("Just wait"), screen, sink, client.clone(), handle, hooks).await.unwrap();
    assert_eq!(out, "done");
    let seen = client.seen.lock().unwrap();
    let steer_seen = seen
        .iter()
        .flatten()
        .any(|m| m["role"] == "user" && m["content"].as_str().map(|c| c.contains("USER STEER")).unwrap_or(false));
    assert!(steer_seen, "steer message must be injected into the conversation");
}

#[tokio::test]
async fn test_loop_pause_and_resume() {
    let screen: Arc<dyn ScreenSource> = Arc::new(MockScreen::new());
    let sink: Arc<dyn ActionSink> = Arc::new(MockSink {
        actions: Mutex::new(Vec::new()),
        state: Arc::new(Mutex::new(0)),
        typed: Mutex::new(Vec::new()),
    });
    let client: Arc<dyn ChatClient> = Arc::new(MockClient::scripted(vec![
        ("wait", json!({"ms": 50})),
        ("done", json!({"summary": "resumed and finished"})),
    ]));
    let handle = RunHandle::new();
    // start paused; unblock after a delay -> loop must emit "paused" then finish
    handle.paused.store(true, std::sync::atomic::Ordering::Relaxed);
    let (events, hooks) = events_buf();
    let cfg = AgentConfig {
        max_steps: 6,
        step_delay_ms: 30,
        ..test_cfg("wait then finish")
    };
    let h2 = handle.clone();
    tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(400)).await;
        h2.paused.store(false, std::sync::atomic::Ordering::Relaxed);
    });
    let out = run(cfg, screen, sink, client, handle, hooks).await.unwrap();
    assert!(out.contains("resumed"), "out: {out}");
    let ev = events.lock().unwrap();
    assert!(ev.iter().any(|e| e.starts_with("paused")), "should have paused: {ev:?}");
}

#[tokio::test]
async fn test_loop_stop_flag() {
    let screen: Arc<dyn ScreenSource> = Arc::new(MockScreen::new());
    let sink: Arc<dyn ActionSink> = Arc::new(MockSink {
        actions: Mutex::new(Vec::new()),
        state: Arc::new(Mutex::new(0)),
        typed: Mutex::new(Vec::new()),
    });
    let client: Arc<dyn ChatClient> = Arc::new(MockClient::scripted(vec![
        ("wait", json!({"ms": 50})),
        ("wait", json!({"ms": 50})),
    ]));
    let handle = RunHandle::new();
    handle.stop.store(true, std::sync::atomic::Ordering::Relaxed);
    let (_, hooks) = events_buf();
    let out = run(test_cfg("do things"), screen, sink, client, handle, hooks).await.unwrap();
    assert!(out.contains("Stopped by user"));
}

#[tokio::test]
async fn test_loop_max_steps_limit() {
    let screen: Arc<dyn ScreenSource> = Arc::new(MockScreen::new());
    let sink: Arc<dyn ActionSink> = Arc::new(MockSink {
        actions: Mutex::new(Vec::new()),
        state: Arc::new(Mutex::new(0)),
        typed: Mutex::new(Vec::new()),
    });
    // endless waits -> hits max steps
    let mut seq = Vec::new();
    for _ in 0..40 {
        seq.push(("wait", json!({"ms": 10})));
    }
    let client: Arc<dyn ChatClient> = Arc::new(MockClient::scripted(seq));
    let cfg = AgentConfig { max_steps: 5, step_delay_ms: 0, ..test_cfg("wait forever") };
    let (_, hooks) = events_buf();
    let out = run(cfg, screen, sink, client, RunHandle::new(), hooks).await.unwrap();
    assert!(out.contains("max steps"));
}

#[tokio::test]
async fn test_loop_rate_limit_retries() {
    let screen: Arc<dyn ScreenSource> = Arc::new(MockScreen::new());
    let sink: Arc<dyn ActionSink> = Arc::new(MockSink {
        actions: Mutex::new(Vec::new()),
        state: Arc::new(Mutex::new(0)),
        typed: Mutex::new(Vec::new()),
    });
    struct Flaky;
    #[async_trait]
    impl ChatClient for Flaky {
        async fn complete(
            &self,
            _m: &str,
            _msgs: &[Value],
            _t: Option<&[Value]>,
            _temp: f32,
        ) -> CoreResult<AssistantTurn> {
            // always rate limited; loop should keep retrying without crashing
            Err(agent_core::CoreError::RateLimited("slow down".into()))
        }
    }
    let cfg = AgentConfig { max_steps: 2, step_delay_ms: 0, ..test_cfg("whatever") };
    let (_, hooks) = events_buf();
    let out = run(cfg, screen, sink, Arc::new(Flaky), RunHandle::new(), hooks).await.unwrap();
    assert!(out.contains("max steps"));
}

// keep unused import warnings away
#[allow(unused)]
fn _touch() {
    let _ = AtomicBool::new(false);
}
