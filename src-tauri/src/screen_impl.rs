use agent_core::screen::{ActionSink, Frame, ScreenSource};
use agent_core::tools::{parse_combo, KeyToken};
use agent_core::CoreResult;
use device_query::DeviceQuery;
use enigo::{Axis, Button, Coordinate, Direction, Enigo, Keyboard, Mouse, Settings};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tauri::Emitter;
use tokio::sync::oneshot;

// ---------------- input actor ----------------

pub enum SinkCmd {
    Click(i32, i32),
    DoubleClick(i32, i32),
    RightClick(i32, i32),
    TypeText(String),
    KeyCombo(String),
    Scroll(String, i32),
}

pub struct SinkActor {
    tx: std_mpsc::Sender<(SinkCmd, oneshot::Sender<CoreResult<()>>)>,
}

impl SinkActor {
    pub fn spawn() -> Self {
        let (tx, rx) = std_mpsc::channel::<(SinkCmd, oneshot::Sender<CoreResult<()>>)>();
        std::thread::spawn(move || {
            let mut enigo: Option<Enigo> = None;
            let mut init_err: Option<String> = None;
            while let Ok((cmd, ack)) = rx.recv() {
                if enigo.is_none() && init_err.is_none() {
                    match Enigo::new(&Settings::default()) {
                        Ok(e) => enigo = Some(e),
                        Err(e) => init_err = Some(format!("input init failed: {e}")),
                    }
                }
                let res: CoreResult<()> = if let Some(e) = &init_err {
                    Err(agent_core::CoreError::Agent(e.clone()))
                } else if let Some(en) = enigo.as_mut() {
                    execute(en, cmd)
                } else {
                    Err(agent_core::CoreError::Agent("input unavailable".into()))
                };
                let _ = ack.send(res);
            }
        });
        Self { tx }
    }

    async fn send(&self, cmd: SinkCmd) -> CoreResult<()> {
        let (otx, orx) = oneshot::channel();
        self.tx
            .send((cmd, otx))
            .map_err(|_| agent_core::CoreError::Agent("input thread dead".into()))?;
        orx.await
            .map_err(|_| agent_core::CoreError::Agent("input ack dropped".into()))?
    }
}

fn key_of(t: &KeyToken) -> enigo::Key {
    match t {
        KeyToken::Ctrl => enigo::Key::Control,
        KeyToken::Alt => enigo::Key::Alt,
        KeyToken::Shift => enigo::Key::Shift,
        KeyToken::Meta => enigo::Key::Meta,
        KeyToken::Enter => enigo::Key::Return,
        KeyToken::Esc => enigo::Key::Escape,
        KeyToken::Tab => enigo::Key::Tab,
        KeyToken::Backspace => enigo::Key::Backspace,
        KeyToken::Delete => enigo::Key::Delete,
        KeyToken::Space => enigo::Key::Unicode(' '),
        KeyToken::Home => enigo::Key::Home,
        KeyToken::End => enigo::Key::End,
        KeyToken::PageUp => enigo::Key::PageUp,
        KeyToken::PageDown => enigo::Key::PageDown,
        KeyToken::Up => enigo::Key::UpArrow,
        KeyToken::Down => enigo::Key::DownArrow,
        KeyToken::Left => enigo::Key::LeftArrow,
        KeyToken::Right => enigo::Key::RightArrow,
        KeyToken::F(n) => match n {
            1 => enigo::Key::F1,
            2 => enigo::Key::F2,
            3 => enigo::Key::F3,
            4 => enigo::Key::F4,
            5 => enigo::Key::F5,
            6 => enigo::Key::F6,
            7 => enigo::Key::F7,
            8 => enigo::Key::F8,
            9 => enigo::Key::F9,
            10 => enigo::Key::F10,
            11 => enigo::Key::F11,
            _ => enigo::Key::F12,
        },
        KeyToken::Char(c) => enigo::Key::Unicode(*c),
    }
}

// enigo is owned exclusively by this actor thread; access is via the channel only.

fn execute(en: &mut Enigo, cmd: SinkCmd) -> CoreResult<()> {
    fn e2s<E: std::fmt::Display>(e: E) -> agent_core::CoreError {
        agent_core::CoreError::Agent(e.to_string())
    }
    match cmd {
        SinkCmd::Click(x, y) => {
            en.move_mouse(x, y, Coordinate::Abs).map_err(e2s)?;
            std::thread::sleep(Duration::from_millis(60));
            en.button(Button::Left, Direction::Click).map_err(e2s)?;
        }
        SinkCmd::DoubleClick(x, y) => {
            en.move_mouse(x, y, Coordinate::Abs).map_err(e2s)?;
            std::thread::sleep(Duration::from_millis(60));
            en.button(Button::Left, Direction::Click).map_err(e2s)?;
            std::thread::sleep(Duration::from_millis(40));
            en.button(Button::Left, Direction::Click).map_err(e2s)?;
        }
        SinkCmd::RightClick(x, y) => {
            en.move_mouse(x, y, Coordinate::Abs).map_err(e2s)?;
            std::thread::sleep(Duration::from_millis(60));
            en.button(Button::Right, Direction::Click).map_err(e2s)?;
        }
        SinkCmd::TypeText(text) => {
            en.text(&text).map_err(e2s)?;
        }
        SinkCmd::KeyCombo(combo) => {
            let tokens = parse_combo(&combo);
            if tokens.is_empty() {
                return Err(agent_core::CoreError::Agent(format!("unrecognized key combo '{combo}'")));
            }
            let mods: Vec<enigo::Key> = tokens
                .iter()
                .filter(|t| matches!(t, KeyToken::Ctrl | KeyToken::Alt | KeyToken::Shift | KeyToken::Meta))
                .map(key_of)
                .collect();
            let mains: Vec<enigo::Key> = tokens
                .iter()
                .filter(|t| !matches!(t, KeyToken::Ctrl | KeyToken::Alt | KeyToken::Shift | KeyToken::Meta))
                .map(key_of)
                .collect();
            for m in &mods {
                en.key(*m, Direction::Press).map_err(e2s)?;
            }
            if mains.is_empty() {
                // modifiers only: tap the last modifier
                if let Some(m) = mods.last().copied() {
                    en.key(m, Direction::Click).map_err(e2s)?;
                }
            }
            for m in &mains {
                en.key(*m, Direction::Click).map_err(e2s)?;
            }
            for m in &mods {
                en.key(*m, Direction::Release).map_err(e2s)?;
            }
        }
        SinkCmd::Scroll(direction, amount) => {
            let clicks = amount.clamp(1, 20) as i32;
            match direction.as_str() {
                "up" => en.scroll(-clicks, Axis::Vertical).map_err(e2s)?,
                "left" => en.scroll(-clicks, Axis::Horizontal).map_err(e2s)?,
                "right" => en.scroll(clicks, Axis::Horizontal).map_err(e2s)?,
                _ => en.scroll(clicks, Axis::Vertical).map_err(e2s)?,
            }
        }
    }
    Ok(())
}

#[async_trait::async_trait]
impl ActionSink for SinkActor {
    async fn click(&self, x: i32, y: i32) -> CoreResult<()> {
        self.send(SinkCmd::Click(x, y)).await
    }
    async fn double_click(&self, x: i32, y: i32) -> CoreResult<()> {
        self.send(SinkCmd::DoubleClick(x, y)).await
    }
    async fn right_click(&self, x: i32, y: i32) -> CoreResult<()> {
        self.send(SinkCmd::RightClick(x, y)).await
    }
    async fn type_text(&self, text: &str) -> CoreResult<()> {
        self.send(SinkCmd::TypeText(text.to_string())).await
    }
    async fn key_combo(&self, combo: &str) -> CoreResult<()> {
        self.send(SinkCmd::KeyCombo(combo.to_string())).await
    }
    async fn scroll(&self, direction: &str, amount: i32) -> CoreResult<()> {
        self.send(SinkCmd::Scroll(direction.to_string(), amount)).await
    }
    async fn wait_ms(&self, ms: u64) -> CoreResult<()> {
        tokio::time::sleep(Duration::from_millis(ms.min(3000))).await;
        Ok(())
    }
}

// ---------------- screen actor ----------------

pub struct ScreenActor {
    tx: std_mpsc::Sender<oneshot::Sender<CoreResult<Frame>>>,
    cache: Arc<Mutex<Option<String>>>,
}

impl ScreenActor {
    pub fn spawn(cache: Arc<Mutex<Option<String>>>) -> Self {
        let (tx, rx) = std_mpsc::channel::<oneshot::Sender<CoreResult<Frame>>>();
        let cache2 = cache.clone();
        std::thread::spawn(move || {
            while let Ok(ack) = rx.recv() {
                let res = capture_screen();
                if let Ok(f) = &res {
                    *cache2.lock().unwrap() = Some(f.jpeg_b64.clone());
                }
                let _ = ack.send(res);
            }
        });
        Self { tx, cache }
    }

    pub fn last_frame_b64(&self) -> Option<String> {
        self.cache.lock().unwrap().clone()
    }
}

/// One-shot capture used on demand (chat with screen): no loop, no cache held.
pub fn capture_now() -> CoreResult<Frame> {
    capture_screen()
}

fn capture_screen() -> CoreResult<Frame> {
    fn e2s<E: std::fmt::Display>(e: E) -> agent_core::CoreError {
        agent_core::CoreError::Agent(format!("screen capture failed: {e}"))
    }
    let monitors = xcap::Monitor::all().map_err(e2s)?;
    let mon = monitors
        .into_iter()
        .next()
        .ok_or_else(|| agent_core::CoreError::Agent("no monitor found".into()))?;
    let img = mon.capture_image().map_err(e2s)?;
    let screen_w = mon.width().unwrap_or(1280);
    let screen_h = mon.height().unwrap_or(800);
    let offset_x = mon.x().unwrap_or(0);
    let offset_y = mon.y().unwrap_or(0);
    let scale = {
        let s = mon.scale_factor().unwrap_or(1.0) as f64;
        if s <= 0.0 { 1.0 } else { s }
    };
    let target_w = 1280u32.min(img.width()).max(320);
    let target_h = ((img.height() as f64) * (target_w as f64 / img.width() as f64)).round() as u32;
    let resized = image::imageops::resize(&img, target_w, target_h, image::imageops::FilterType::Triangle);
    let rgb = image::DynamicImage::ImageRgba8(resized).into_rgb8();
    let mut jpeg = Vec::new();
    let enc = image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 80);
    rgb.write_with_encoder(enc)
        .map_err(|e| agent_core::CoreError::Agent(format!("jpeg encode failed: {e}")))?;
    let b64 = {
        use base64::Engine;
        base64::engine::general_purpose::STANDARD.encode(&jpeg)
    };
    Ok(Frame {
        jpeg_b64: b64,
        img_w: target_w,
        img_h: target_h,
        screen_w,
        screen_h,
        offset_x,
        offset_y,
        scale,
    })
}

#[async_trait::async_trait]
impl ScreenSource for ScreenActor {
    async fn screenshot(&self) -> CoreResult<Frame> {
        let (otx, orx) = oneshot::channel();
        self.tx
            .send(otx)
            .map_err(|_| agent_core::CoreError::Agent("screen thread dead".into()))?;
        orx.await
            .map_err(|_| agent_core::CoreError::Agent("screen ack dropped".into()))?
    }
    async fn cursor(&self) -> (i32, i32) {
        let device = device_query::DeviceState::new();
        device.get_mouse().coords
    }
}

pub fn current_cursor() -> (i32, i32) {
    let device = device_query::DeviceState::new();
    device.get_mouse().coords
}

// ---------------- watcher: Esc x2 = stop, mouse move = takeover ----------------

pub fn spawn_watcher(
    app: tauri::AppHandle,
    stop: Arc<std::sync::atomic::AtomicBool>,
    paused: Arc<std::sync::atomic::AtomicBool>,
    expected: Arc<Mutex<(i32, i32)>>,
) {
    std::thread::spawn(move || {
        let device = device_query::DeviceState::new();
        let mut esc_times: Vec<Instant> = Vec::new();
        let mut drift: u32 = 0;
        loop {
            if stop.load(std::sync::atomic::Ordering::Relaxed) {
                break;
            }
            let keys = device.get_keys();
            if keys.contains(&device_query::Keycode::Escape) {
                let now = Instant::now();
                esc_times.push(now);
                esc_times.retain(|t| now.duration_since(*t) < Duration::from_millis(900));
                if esc_times.len() >= 2 {
                    stop.store(true, std::sync::atomic::Ordering::Relaxed);
                    let _ = app.emit(
                        "skydive://event",
                        serde_json::json!({"kind":"stopped","step":0,"label":"stopped — Esc pressed twice","x":null,"y":null,"scale":1.0}),
                    );
                    break;
                }
            }
            if !paused.load(std::sync::atomic::Ordering::Relaxed) {
                let loc = device.get_mouse().coords;
                let exp = *expected.lock().unwrap();
                let d = (loc.0 - exp.0).abs() + (loc.1 - exp.1).abs();
                if d > 70 {
                    drift += 1;
                    if drift >= 3 {
                        paused.store(true, std::sync::atomic::Ordering::Relaxed);
                        let _ = app.emit(
                            "skydive://event",
                            serde_json::json!({"kind":"paused","step":0,"label":"you took over — mouse moved. Resume in the Skydive bar.","x":null,"y":null,"scale":1.0}),
                        );
                    }
                } else {
                    drift = 0;
                }
            }
            std::thread::sleep(Duration::from_millis(70));
        }
    });
}
