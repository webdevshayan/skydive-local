//! The live audio lane (SkyDive architecture): the mic streams continuously
//! while the bar is open, a VAD segments utterances, and every utterance is
//! transcribed by the BUNDLED whisper.cpp (bin/whisper-cli + models/whisper
//! GGML model) — fully local, no cloud, no key. A finished utterance is the
//! command: it auto-submits to the pipeline, exactly like typing it.
//!
//! While speech is ongoing, a partial transcript of the rolling window is
//! transcribed every ~2 s and streamed into the bar so the user sees the
//! machine "listening live".

use blink_asr::{AsrEvent, Segmenter};
use blink_audio::{AudioFrame, PcmRing, Vad, VadConfig};
use serde_json::json;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager};

pub struct VoiceState {
    /// mono 16 kHz capture ring (fed by the realtime callback)
    pub ring: Arc<Mutex<PcmRing>>,
    pub listening: Arc<AtomicBool>,
    /// capture stream owns its own stop flag (dropping the stream stops it)
    pub active: AtomicBool,
}

impl Default for VoiceState {
    fn default() -> Self {
        Self {
            ring: Arc::new(Mutex::new(PcmRing::new(16000 * 60))), // 60 s @16k
            listening: Arc::new(AtomicBool::new(false)),
            active: AtomicBool::new(false),
        }
    }
}

/// whisper.cpp binary: env override → bundled resource `bin/whisper-cli(.exe)`.
fn resolve_whisper_bin(resource_dir: Option<PathBuf>) -> Option<PathBuf> {
    let exe = if cfg!(windows) { "whisper-cli.exe" } else { "whisper-cli" };
    if let Ok(p) = std::env::var("SKYDIVE_WHISPER_BIN") {
        if !p.is_empty() && PathBuf::from(&p).exists() {
            return Some(PathBuf::from(p));
        }
    }
    let rd = resource_dir.or_else(|| std::env::var("SKYDIVE_RESOURCE_DIR").ok().map(PathBuf::from))?;
    let p = rd.join("bin").join(exe);
    p.exists().then_some(p)
}

/// whisper GGML model: env override → bundled resource `models/ggml-*.bin`
/// (flat next to the fleet GGUFs).
fn resolve_whisper_model(resource_dir: Option<PathBuf>) -> Option<PathBuf> {
    if let Ok(p) = std::env::var("SKYDIVE_WHISPER_MODEL") {
        if !p.is_empty() && PathBuf::from(&p).exists() {
            return Some(PathBuf::from(p));
        }
    }
    let rd = resource_dir.or_else(|| std::env::var("SKYDIVE_RESOURCE_DIR").ok().map(PathBuf::from))?;
    let dir = rd.join("models");
    let mut best: Option<(u64, PathBuf)> = None;
    if let Ok(rd2) = std::fs::read_dir(&dir) {
        for e in rd2.flatten() {
            let p = e.path();
            let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
            if name.starts_with("ggml-") && name.ends_with(".bin") {
                let len = e.metadata().map(|m| m.len()).unwrap_or(0);
                if best.as_ref().map(|(l, _)| len > *l).unwrap_or(true) {
                    best = Some((len, p));
                }
            }
        }
    }
    best.map(|(_, p)| p)
}

/// Transcribe PCM (16 kHz mono) with the local whisper.cpp CLI.
/// Blocking; call from a worker thread.
pub fn transcribe_pcm(pcm: &[i16], resource_dir: Option<PathBuf>) -> Result<String, String> {
    let bin = resolve_whisper_bin(resource_dir.clone())
        .ok_or("voice pack missing (bin/whisper-cli) — reinstall Skydive")?;
    let model = resolve_whisper_model(resource_dir)
        .ok_or("voice model missing (models/whisper/*.bin) — reinstall Skydive")?;
    let wav = blink_asr::pcm_to_wav(pcm, 16000);
    let dir = std::env::temp_dir().join("skydive-asr");
    let _ = std::fs::create_dir_all(&dir);
    let path = dir.join(format!(
        "seg-{}.wav",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    ));
    std::fs::write(&path, &wav).map_err(|e| e.to_string())?;
    let out = std::process::Command::new(&bin)
        .args(["-m", model.to_string_lossy().as_ref(), "-f", path.to_string_lossy().as_ref(), "-nt", "-np", "-l", "en"])
        .output()
        .map_err(|e| format!("whisper-cli spawn: {e}"))?;
    let _ = std::fs::remove_file(&path);
    if !out.status.success() {
        return Err(format!(
            "whisper-cli failed: {}",
            String::from_utf8_lossy(&out.stderr).chars().take(160).collect::<String>()
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

/// Toggle live listening (mic icon / hotkey). Returns the new state.
pub fn toggle_listening(app: &AppHandle) -> Result<bool, String> {
    let state = app.state::<VoiceState>();
    if state.listening.load(Ordering::SeqCst) {
        state.listening.store(false, Ordering::SeqCst);
        state.active.store(false, Ordering::SeqCst);
        let _ = app.emit("skydive://event", json!({"kind": "mic", "state": "off"}));
        return Ok(false);
    }

    state.listening.store(true, Ordering::SeqCst);
    state.active.store(true, Ordering::SeqCst);
    let _ = app.emit("skydive://event", json!({"kind": "mic", "state": "on"}));

    #[cfg(windows)]
    {
        // realtime capture thread: mic → 16 kHz mono → ring
        let app_cap = app.clone();
        std::thread::spawn(move || -> Result<(), String> {
            use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
            let host = cpal::default_host();
            let device = host.default_input_device().ok_or("no microphone found")?;
            let cfg = device.default_input_config().map_err(|e| e.to_string())?;
            let in_rate = cfg.sample_rate().0;
            let channels = cfg.channels() as usize;
            let ring = Arc::clone(&app_cap.state::<VoiceState>().ring);
            let down = move |samples: &[f32]| -> Vec<i16> {
                let step = (in_rate as f32 / 16000.0).max(1.0);
                let mut out = Vec::with_capacity(samples.len() / channels);
                let mut i = 0.0f32;
                while (i as usize) < samples.len() {
                    let s = samples[i as usize * channels..].first().copied().unwrap_or(0.0);
                    out.push((s.clamp(-1.0, 1.0) * 32767.0) as i16);
                    i += step;
                }
                out
            };
            let err_fn = |e| eprintln!("cpal: {e}");
            let stream = device
                .build_input_stream(
                    &cfg.into(),
                    move |data: &[f32], _: &_| ring.lock().unwrap().push(&down(data)),
                    err_fn,
                    None,
                )
                .map_err(|e| e.to_string())?;
            stream.play().map_err(|e| e.to_string())?;
            loop {
                std::thread::sleep(std::time::Duration::from_millis(200));
                if !app_cap.state::<VoiceState>().active.load(Ordering::SeqCst) {
                    break;
                }
            }
            drop(stream);
            Ok(())
        });

        // worker thread: ring → VAD → segmenter → whisper → events
        let app_work = app.clone();
        let resource_dir = app_work.path().resource_dir().ok().map(|p| p.to_path_buf());
        std::thread::spawn(move || {
            let vad = Mutex::new(Vad::new(VadConfig::default()));
            let seg = Mutex::new(Segmenter::new(16000));
            let mut last_partial = std::time::Instant::now();
            loop {
                std::thread::sleep(std::time::Duration::from_millis(16));
                if !app_work.state::<VoiceState>().active.load(Ordering::SeqCst) {
                    break;
                }
                let chunk = app_work.state::<VoiceState>().ring.lock().unwrap().drain();
                if chunk.is_empty() {
                    continue;
                }
                // live partials: every ~2 s transcribe the rolling window
                let now = std::time::Instant::now();
                if now.duration_since(last_partial).as_millis() >= 2000 {
                    last_partial = now;
                    let rd = resource_dir.clone();
                    let app_snap = app_work.clone();
                    std::thread::spawn(move || {
                        // a snapshot of the ring's last ~6 s (96k samples)
                        let snapshot_len = 16000 * 6;
                        let ring = ring_for(&app_snap);
                        let pcm = ring_snapshot(&ring, snapshot_len);
                        if pcm.len() < 16000 {
                            return;
                        }
                        match transcribe_pcm(&pcm, rd) {
                            Ok(text) if !text.trim().is_empty() => {
                                let _ = app_work.emit("skydive://event", json!({"kind": "asr-partial", "label": text.trim()}));
                            }
                            _ => {}
                        }
                    });
                }
                process_chunk(&app_work, &vad, &seg, &chunk, resource_dir.clone());
            }
        });
    }

    #[cfg(not(windows))]
    {
        let _ = &state;
        state.listening.store(false, Ordering::SeqCst);
        state.active.store(false, Ordering::SeqCst);
        let _ = app.emit("skydive://event", json!({"kind": "mic", "state": "off"}));
        return Err("Live voice is Windows-only; type the command instead.".into());
    }

    Ok(true)
}

fn ring_for(app: &AppHandle) -> Arc<Mutex<PcmRing>> {
    Arc::clone(&app.state::<VoiceState>().ring)
}

/// Snapshot of the last `max_len` samples without disturbing ring order
/// (drain → copy → push back, all under one lock).
fn ring_snapshot(ring: &Arc<Mutex<PcmRing>>, max_len: usize) -> Vec<i16> {
    let mut guard = ring.lock().unwrap();
    let data = guard.drain();
    guard.push(&data);
    if data.len() > max_len {
        data[data.len() - max_len..].to_vec()
    } else {
        data
    }
}

fn process_chunk(
    app: &AppHandle,
    vad: &Mutex<Vad>,
    seg: &Mutex<Segmenter>,
    chunk: &[i16],
    resource_dir: Option<PathBuf>,
) {
    let mut vad = vad.lock().unwrap();
    let mut seg = seg.lock().unwrap();
    for frame_start in (0..chunk.len()).step_by(512) {
        let slice = &chunk[frame_start..(frame_start + 512).min(chunk.len())];
        let frame = AudioFrame { samples: slice.to_vec(), sample_rate: 16000 };
        let ev = vad.process(&frame);
        let is_boundary = matches!(
            ev,
            blink_audio::VadEvent::UtterancePause { .. } | blink_audio::VadEvent::SpeechEnd { .. }
        );
        if !is_boundary {
            // speech frames just buffer inside the segmenter
            let _ = seg.on_vad(ev, slice, |_, _| Ok(String::new()));
            continue;
        }
        // boundary: transcribe the whole utterance buffer locally
        let out = seg.on_vad(ev, slice, |pcm, _rate| {
            transcribe_pcm(&pcm, resource_dir.clone()).map_err(|e| blink_asr::AsrError::Config(e))
        });
        for a_ev in out {
            emit_asr(app, a_ev);
        }
    }
}

fn emit_asr(app: &AppHandle, ev: AsrEvent) {
    match ev {
        AsrEvent::Partial { text } => {
            let _ = app.emit("skydive://event", json!({"kind": "asr-partial", "label": text}));
        }
        AsrEvent::Final { text } => {
            let t = text.trim().to_string();
            let _ = app.emit("skydive://event", json!({"kind": "asr-final", "label": t}));
            if !t.is_empty() {
                // spoken command == typed command: run it
                let app2 = app.clone();
                tauri::async_runtime::spawn(async move {
                    let _ = crate::pipeline::run_goal(app2, t).await;
                });
            }
        }
        AsrEvent::Error { message } => {
            let _ = app.emit("skydive://event", json!({"kind": "asr-error", "label": message}));
        }
    }
}
