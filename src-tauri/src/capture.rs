//! The live video lane (SkyDive architecture): the screen is captured
//! CONTINUOUSLY into a small in-memory ring while the bar is visible, and
//! every decision step reads the freshest frame — the model acts against a
//! live view of the machine, not a screenshot taken one round trip ago.
//!
//! Memory: the ring holds at most RING_FRAMES JPEG frames (~150 KB each
//! resized) — a fixed ~2 MB, never grows.

use base64::Engine as _;
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const RING_FRAMES: usize = 12;

pub struct Frame {
    pub jpeg_b64: String,
    pub at: Instant,
}

#[derive(Default)]
pub struct CaptureRing {
    frames: Mutex<VecDeque<Frame>>,
}

impl CaptureRing {
    pub fn latest(&self) -> Option<Frame> {
        let guard = self.frames.lock().unwrap();
        guard.back().map(|f| Frame { jpeg_b64: f.jpeg_b64.clone(), at: f.at })
    }

    /// Newest frame if it is at most `max_age` old — the decision steps read
    /// the live stream here; only when the ring is stale do they capture.
    pub fn fresh(&self, max_age_ms: u64) -> Option<Frame> {
        let f = self.latest()?;
        if f.at.elapsed() <= Duration::from_millis(max_age_ms) {
            Some(f)
        } else {
            None
        }
    }
}

/// One blocking capture (used per decision step — always fresh).
pub fn capture_fresh() -> Result<Frame, String> {
    let started = Instant::now();
    let jpeg = capture_jpeg()?;
    boot_log(&format!("capture_fresh {} ms", started.elapsed().as_millis()));
    Ok(Frame { jpeg_b64: jpeg, at: Instant::now() })
}

fn capture_jpeg() -> Result<String, String> {
    let monitors = xcap::Monitor::all().map_err(|e| e.to_string())?;
    let mon = monitors.into_iter().next().ok_or("no monitor")?;
    let img = mon.capture_image().map_err(|e| e.to_string())?;
    let resized = image::imageops::resize(
        &img,
        ((img.width() as f32 * 0.8) as u32).min(1280),
        ((img.height() as f32 * 0.8) as u32).min(720),
        image::imageops::FilterType::Triangle,
    );
    let mut buf = std::io::Cursor::new(Vec::new());
    let _ = image::DynamicImage::ImageRgba8(resized).write_to(&mut buf, image::ImageFormat::Jpeg);
    Ok(base64::engine::general_purpose::STANDARD.encode(buf.into_inner()))
}

fn boot_log(msg: &str) {
    crate::boot::log(&format!("capture: {msg}"));
}

/// Spawn the continuous capture loop. Runs forever at ~2 fps — the whole
/// cost is one small JPEG per 500 ms into a fixed-size ring (the "live
/// video" strip; cheap compared to the old full-screen overlay webview).
pub fn spawn_live_video(ring: Arc<CaptureRing>) -> Result<(), String> {
    std::thread::Builder::new()
        .name("skydive-live-video".into())
        .spawn(move || loop {
            std::thread::sleep(Duration::from_millis(500));
            match capture_jpeg() {
                Ok(jpeg) => {
                    let mut guard = ring.frames.lock().unwrap();
                    guard.push_back(Frame { jpeg_b64: jpeg, at: Instant::now() });
                    while guard.len() > RING_FRAMES {
                        guard.pop_front();
                    }
                }
                Err(_) => {
                    // monitor briefly unavailable (lock screen, sleep) — keep looping
                }
            }
        })
        .map_err(|e| e.to_string())?;
    boot_log("live video loop started");
    Ok(())
}
