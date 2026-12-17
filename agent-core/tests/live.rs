//! LIVE tests against the real OpenRouter API with the temp key.
//! Run:  OPENROUTER_API_KEY=... cargo test --test live -- --ignored --nocapture
//! The key is NEVER printed.

use agent_core::agent::{run, AgentConfig, RunHandle, RunHooks, StepEvent};
use agent_core::error::CoreResult;
use agent_core::openrouter::{jpeg_data_uri, ChatClient, OpenRouter};
use agent_core::screen::{normalized_to_real, ActionSink, Frame, ScreenSource};
use async_trait::async_trait;
use image::{ImageBuffer, Rgb, RgbImage};
use std::io::Cursor;
use std::sync::{Arc, Mutex};

const W: u32 = 1280;
const H: u32 = 800;

fn key() -> String {
    std::env::var("OPENROUTER_API_KEY").expect("OPENROUTER_API_KEY must be set for live tests")
}

fn draw_screen(rects: &[(Rgb<u8>, u32, u32, u32, u32)]) -> (Vec<u8>, Frame) {
    let mut img: RgbImage = ImageBuffer::from_pixel(W, H, Rgb([28, 30, 38]));
    // taskbar
    for y in H - 48..H {
        for x in 0..W {
            img.put_pixel(x, y, Rgb([16, 18, 24]));
        }
    }
    for (color, rx, ry, rw, rh) in rects {
        for y in *ry..(*ry + *rh).min(H) {
            for x in *rx..(*rx + *rw).min(W) {
                img.put_pixel(x, y, *color);
            }
        }
    }
    let mut jpeg = Vec::new();
    let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(Cursor::new(&mut jpeg), 82);
    img.write_with_encoder(enc).unwrap();
    let frame = Frame {
        jpeg_b64: base64_encode(&jpeg),
        img_w: W,
        img_h: H,
        screen_w: W,
        screen_h: H,
        offset_x: 0,
        offset_y: 0,
        scale: 1.0,
    };
    (jpeg, frame)
}

fn base64_encode(b: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(b)
}

async fn pick_vision_model(or: &OpenRouter) -> (String, usize) {
    let models = or.vision_free_models().await.expect("vision free models");
    let n = models.len();
    let prefs = [
        "qwen/qwen3-vl",
        "qwen/qwen2.5-vl",
        "google/gemini-2.0-flash-exp",
        "meta-llama/llama-4",
        "mistralai/mistral-small",
        "stepfun/step-3",
        "z-ai/glm",
        "google/gemma-3",
        "google/gemini",
        "qwen",
        "gemini",
        "llama",
        "glm",
    ];
    for p in prefs.iter() {
        if let Some(m) = models
            .iter()
            .find(|m| m.id.to_lowercase().contains(&p.to_lowercase()) && m.context_length >= 32768)
        {
            return (m.id.clone(), n);
        }
    }
    let fallback = models
        .iter()
        .find(|m| m.context_length >= 32768)
        .unwrap_or_else(|| models.first().expect("at least one vision model"));
    (fallback.id.clone(), n)
}

fn candidate_models(models: &[agent_core::ModelInfo]) -> Vec<String> {
    let mut sorted = models.to_vec();
    agent_core::sort_models_for_agent(&mut sorted);
    sorted.into_iter().map(|m| m.id).collect()
}

// ---------- mock sink/screen for the live loop ----------

struct LiveMockSink {
    state: Arc<Mutex<u32>>,
    log: Arc<Mutex<Vec<String>>>,
}

fn to_norm(x: i32, y: i32) -> (i32, i32) {
    ((x * 1000) / W as i32, (y * 1000) / H as i32)
}

fn near(nx: i32, ny: i32, cx: i32, cy: i32, tol: i32) -> bool {
    (nx - cx).abs() <= tol && (ny - cy).abs() <= tol
}

#[async_trait]
impl ActionSink for LiveMockSink {
    async fn click(&self, x: i32, y: i32) -> CoreResult<()> {
        let (nx, ny) = to_norm(x, y);
        self.log.lock().unwrap().push(format!("click norm=({nx},{ny})"));
        let mut st = self.state.lock().unwrap();
        match *st {
            // green SAVE button in app: center (1000, 700) -> norm (781, 875)
            1 if near(nx, ny, 781, 875, 90) => *st = 2,
            // green SAVE in dialog: center (640, 520) -> norm (500, 650)
            2 if near(nx, ny, 500, 650, 100) => *st = 3,
            _ => {}
        }
        Ok(())
    }
    async fn double_click(&self, x: i32, y: i32) -> CoreResult<()> {
        let (nx, ny) = to_norm(x, y);
        self.log.lock().unwrap().push(format!("double_click norm=({nx},{ny})"));
        let mut st = self.state.lock().unwrap();
        // blue icon center (260, 360) -> norm (203, 450)
        if *st == 0 && near(nx, ny, 203, 450, 90) {
            *st = 1;
        }
        Ok(())
    }
    async fn right_click(&self, _x: i32, _y: i32) -> CoreResult<()> {
        Ok(())
    }
    async fn type_text(&self, t: &str) -> CoreResult<()> {
        self.log.lock().unwrap().push(format!("type {t:?}"));
        Ok(())
    }
    async fn key_combo(&self, c: &str) -> CoreResult<()> {
        self.log.lock().unwrap().push(format!("key {c}"));
        Ok(())
    }
    async fn scroll(&self, d: &str, _a: i32) -> CoreResult<()> {
        self.log.lock().unwrap().push(format!("scroll {d}"));
        Ok(())
    }
    async fn wait_ms(&self, _m: u64) -> CoreResult<()> {
        Ok(())
    }
}

struct LiveMockScreen {
    state: Arc<Mutex<u32>>,
}

impl LiveMockScreen {
    fn frame_for(state: u32) -> Frame {
        let blue = Rgb([58, 122, 240]);
        let green = Rgb([46, 204, 113]);
        let gray = Rgb([90, 96, 110]);
        let rects: Vec<(Rgb<u8>, u32, u32, u32, u32)> = match state {
            0 => vec![(blue, 200, 300, 120, 120)],
            1 => vec![(green, 880, 660, 240, 80), (gray, 100, 100, 200, 60)],
            2 => vec![(green, 520, 480, 240, 80), (gray, 520, 380, 240, 60)],
            _ => vec![(gray, 100, 100, 200, 60)],
        };
        draw_screen(&rects).1
    }
}

#[async_trait]
impl ScreenSource for LiveMockScreen {
    async fn screenshot(&self) -> CoreResult<Frame> {
        Ok(Self::frame_for(*self.state.lock().unwrap()))
    }
    async fn cursor(&self) -> (i32, i32) {
        (0, 0)
    }
}

fn events_buf() -> (Arc<Mutex<Vec<String>>>, RunHooks) {
    let buf: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let b2 = buf.clone();
    let hooks = RunHooks {
        on_event: Arc::new(move |e: StepEvent| {
            println!("  [{}] s{} {}", e.kind, e.step, e.label);
            b2.lock().unwrap().push(format!("{}: {}", e.kind, e.label));
        }),
    };
    (buf, hooks)
}

fn assert_no_key_leak(s: &str) {
    let k = key();
    assert!(!s.contains(&k), "secret leaked!");
}

// ---------- live tests ----------

#[tokio::test]
#[ignore]
async fn live_validate_and_models() {
    let or = OpenRouter::new(&key());
    let info = or.validate().await.expect("validate");
    println!("key ok — label={:?} usage={} free_tier={}", info.label, info.usage, info.is_free_tier);

    let free = or.free_models().await.expect("free models");
    println!("free models: {}", free.len());
    assert!(free.len() >= 5, "expected a healthy free catalog");

    let vision = or.vision_free_models().await.expect("vision free models");
    println!("vision free models: {}", vision.len());
    for m in vision.iter().take(12) {
        println!("  {} (ctx {})", m.id, m.context_length);
    }
    assert!(!vision.is_empty(), "need at least one free vision model");
    assert_no_key_leak(&format!("{info:?}"));
}

#[tokio::test]
#[ignore]
async fn live_bad_key_is_auth_error() {
    let or = OpenRouter::new("sk-or-v1-definitely-invalid-000");
    let r = or.free_models().await; // models works without key; use complete instead
    let _ = r; // models may succeed regardless of key — that is fine
    let msgs = vec![serde_json::json!({"role":"user","content":"hi"})];
    let r = ChatClient::complete(&or, "openai/gpt-4o-mini", &msgs, None, 0.1).await;
    assert!(r.is_err(), "bad key must fail somewhere");
    let e = r.unwrap_err().to_string();
    println!("bad-key error: {e}");
    assert!(e.contains("401") || e.to_lowercase().contains("auth") || e.to_lowercase().contains("credit") || e.to_lowercase().contains("no auth"));
}

#[tokio::test]
#[ignore]
async fn live_bad_model_errors() {
    let or = OpenRouter::new(&key());
    let msgs = vec![serde_json::json!({"role":"user","content":"hi"})];
    let r = ChatClient::complete(&or, "no-such-model-xyz-999", &msgs, None, 0.1).await;
    assert!(r.is_err());
    println!("bad-model error: {}", r.unwrap_err());
}

#[tokio::test]
#[ignore]
async fn live_vision_click_red_button() {
    let or = OpenRouter::new(&key());
    let models = or.vision_free_models().await.expect("models");
    let cands = candidate_models(&models);
    assert!(!cands.is_empty());
    let red = image::Rgb([231, 76, 60]);
    let blue = image::Rgb([58, 122, 240]);
    let (_, frame) = draw_screen(&[
        (red, 790, 585, 220, 70),   // center (900, 620) -> norm (703, 775)
        (blue, 190, 265, 220, 70),  // center (300, 300) -> norm (234, 375)
    ]);
    let msgs = vec![
        serde_json::json!({"role":"system","content":"You are a computer-use agent. Coordinates are normalized 0..1000 across the image. Respond only with a tool call."}),
        serde_json::json!({"role":"user","content":[
            {"type":"text","text":"GOAL: Click the RED button (there is also a blue one — do not click blue). One click tool call now."},
            {"type":"image_url","image_url":{"url": format!("data:image/jpeg;base64,{}", frame.jpeg_b64)}}
        ]}),
    ];

    let tools = agent_core::tools_schema();
    let mut last_err = String::new();
    for model in cands.iter().take(4) {
        println!("trying vision model: {model}");
        match ChatClient::complete(&or, model, &msgs, Some(&tools), 0.1).await {
            Ok(turn) => {
                let acted: Vec<agent_core::ToolAction> = turn
                    .tool_calls
                    .iter()
                    .filter_map(|tc| agent_core::parse_tool_call(tc).ok())
                    .collect();
                let click = acted.iter().find_map(|a| match a {
                    agent_core::ToolAction::Click { x, y } => Some((*x, *y)),
                    _ => None,
                });
                if let Some((x, y)) = click {
                    let (rx, ry) = normalized_to_real(&frame, x, y);
                    println!("  clicked normalized=({x},{y}) real=({rx},{ry}) — target real=(900,620)");
                    let ok = (rx - 900).abs() <= 90 && (ry - 620).abs() <= 70;
                    if ok {
                        println!("PASS with model {model}");
                        assert_no_key_leak(&format!("{turn:?}"));
                        return;
                    }
                    last_err = format!("{model} clicked ({rx},{ry}), off target");
                } else {
                    // content fallback
                    if let Some(c) = &turn.content {
                        if let Some(a) = agent_core::try_parse_content_action(c) {
                            if let agent_core::ToolAction::Click { x, y } = a {
                                let (rx, ry) = normalized_to_real(&frame, x, y);
                                if (rx - 900).abs() <= 90 && (ry - 620).abs() <= 70 {
                                    println!("PASS (content fallback) with model {model}");
                                    return;
                                }
                                last_err = format!("{model} fallback clicked ({rx},{ry})");
                                continue;
                            }
                        }
                    }
                    last_err = format!("{model} returned no click: {:?}", turn.tool_calls);
                }
            }
            Err(e) => {
                last_err = format!("{model} error: {e}");
                println!("  {last_err}");
            }
        }
    }
    panic!("no free vision model clicked the red button correctly; last error: {last_err}");
}

#[tokio::test]
#[ignore]
async fn live_text_chat() {
    let or = OpenRouter::new(&key());
    let models = or.free_models().await.expect("models");
    let cands = candidate_models(&models);
    let msgs = vec![serde_json::json!({"role":"user","content":"Reply with exactly: OK"})];
    for model in cands.iter().take(3) {
        if let Ok(t) = ChatClient::complete(&or, model, &msgs, None, 0.0).await {
            if let Some(c) = t.content {
                println!("chat via {model}: {c}");
                assert!(c.to_uppercase().contains("OK"));
                return;
            }
        }
    }
    panic!("no free model answered a trivial chat");
}

#[tokio::test]
#[ignore]
async fn live_full_agent_loop_on_mock_desktop() {
    let or = Arc::new(OpenRouter::new(&key()));
    let models = or.vision_free_models().await.expect("models");
    let cands = candidate_models(&models);
    let state = Arc::new(Mutex::new(0u32));
    let log = Arc::new(Mutex::new(Vec::new()));

    let goal = "Open the app by DOUBLE-CLICKING the blue icon. Then, in the app window, CLICK the green SAVE button. When a dialog appears, CLICK its green SAVE button. The goal is done once you clicked the SAVE button inside the dialog.";

    let mut last_err = String::new();
    for model in cands.iter().take(3) {
        println!("=== trying full loop with {model} ===");
        *state.lock().unwrap() = 0;
        log.lock().unwrap().clear();
        let screen: Arc<dyn ScreenSource> = Arc::new(LiveMockScreen { state: state.clone() });
        let sink: Arc<dyn ActionSink> = Arc::new(LiveMockSink { state: state.clone(), log: log.clone() });
        let (events, hooks) = events_buf();
        let cfg = AgentConfig {
            key: key(),
            model: model.clone(),
            goal: goal.to_string(),
            max_steps: 14,
            step_delay_ms: 250,
            custom_instructions: None,
        };
        match run(cfg, screen, sink, or.clone(), RunHandle::new(), hooks).await {
            Ok(summary) => {
                if *state.lock().unwrap() == 3 {
                    println!("PASS full loop with {model}. summary: {summary}");
                    println!("transcript: {:?}", log.lock().unwrap());
                    assert_no_key_leak(&summary);
                    assert_no_key_leak(&format!("{events:?}"));
                    return;
                }
                last_err = format!("{model}: finished early (state {}) — {summary}", *state.lock().unwrap());
            }
            Err(e) => {
                last_err = format!("{model}: {e}");
                println!("  failed: {last_err}");
            }
        }
    }
    panic!("no free vision model completed the mock desktop task; last: {last_err}");
}
