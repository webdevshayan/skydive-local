//! Skydive-local — ONE window (the bar), ONE shortcut (Alt+Space), zero
//! settings, fully local. The bar toggles instantly: type, or click the mic
//! and speak live (bundled whisper.cpp), and the bundled llama.cpp fleet
//! plans against the LIVE screen and acts in a continuous loop (SkyDive
//! architecture: live video + live audio streams while the model acts).
//!
//! Memory discipline (the v0.4 blink lesson, applied from day one): no
//! full-screen overlay, no RAF loops, fixed-size capture ring (~2 MB), no
//! frame-mirror loops. Idle cost = one ~150 KB JPEG per 500 ms into a ring.

mod boot;
mod capture;
mod offline;
mod pipeline;
mod screen_impl;
mod settings;
mod voice;

use pipeline::PipelineState;
use serde_json::json;
use tauri::{AppHandle, Manager, WebviewUrl, WebviewWindowBuilder};
use tauri_plugin_global_shortcut::{GlobalShortcutExt, Shortcut, ShortcutState};

type AppResult<T> = Result<T, String>;

/// The bar: a small frameless pill at the top-center of the primary monitor.
/// Hidden by default; Alt+Space toggles it instantly. There is no other UI.
fn ensure_bar(app: &AppHandle) -> AppResult<()> {
    if let Some(w) = app.get_webview_window("bar") {
        let _ = w.show();
        let _ = w.set_focus();
        return Ok(());
    }
    let (mw, _mh, _mx, _my, _msc) = primary_monitor();
    let bar_w = 680.0_f64;
    let x = ((mw as f64 - bar_w) / 2.0).max(0.0);
    WebviewWindowBuilder::new(app, "bar", WebviewUrl::App("bar/index.html".into()))
        .title("Skydive")
        .decorations(false)
        .transparent(true)
        .always_on_top(true)
        .skip_taskbar(true)
        .resizable(false)
        .focused(false)
        .shadow(false)
        .position(x, 28.0)
        .inner_size(bar_w, 92.0)
        .build()
        .map_err(|e| e.to_string())?;
    Ok(())
}

fn bar_hide(app: &AppHandle) {
    if let Some(w) = app.get_webview_window("bar") {
        let _ = w.hide();
    }
}

/// xcap::Monitor::all() can hang on machines with broken / remote display
/// sessions — never let that wedge the main thread. 2s timeout, sane fallback.
fn primary_monitor() -> (u32, u32, i32, i32, f64) {
    let (tx, rx) = std::sync::mpsc::channel::<(u32, u32, i32, i32, f64)>();
    std::thread::spawn(move || {
        let def = (1280u32, 800u32, 0i32, 0i32, 1.0f64);
        let got = match xcap::Monitor::all() {
            Ok(mons) => match mons.into_iter().next() {
                Some(m) => {
                    let s = m.scale_factor().unwrap_or(1.0) as f64;
                    (
                        m.width().unwrap_or(1280),
                        m.height().unwrap_or(800),
                        m.x().unwrap_or(0),
                        m.y().unwrap_or(0),
                        if s <= 0.0 { 1.0 } else { s },
                    )
                }
                None => def,
            },
            Err(_) => def,
        };
        let _ = tx.send(got);
    });
    rx.recv_timeout(std::time::Duration::from_secs(2))
        .unwrap_or((1280, 800, 0, 0, 1.0))
}

/// Register the ONE global shortcut: Alt+Space toggles the bar.
fn register_hotkeys(app: &AppHandle) {
    let gm = app.global_shortcut();
    let _ = gm.unregister_all();
    match "alt+space".parse::<Shortcut>() {
        Ok(sc) => {
            let res = gm.on_shortcut(sc, |app, _sc, event| {
                if event.state != ShortcutState::Pressed {
                    return;
                }
                match app.get_webview_window("bar") {
                    Some(w) if w.is_visible().unwrap_or(false) => {
                        // visible → hide (instant dismiss)
                        let _ = w.hide();
                    }
                    _ => {
                        if let Err(e) = ensure_bar(app) {
                            boot::log(&format!("bar open failed: {e}"));
                        }
                    }
                }
            });
            if let Err(e) = res {
                boot::log(&format!("hotkey alt+space failed: {e}"));
            }
        }
        Err(e) => boot::log(&format!("bad shortcut: {e}")),
    }
}

// ---------------- commands ----------------

#[tauri::command]
async fn bar_submit(app: AppHandle, goal: String) -> Result<String, String> {
    if goal.trim().is_empty() {
        return Err("Type a command first (or hold the mic and speak).".into());
    }
    pipeline::run_goal(app, goal.trim().to_string()).await
}

#[tauri::command]
async fn bar_cancel(app: AppHandle) -> Result<(), String> {
    let state = app.state::<PipelineState>();
    state.cancel.store(true, std::sync::atomic::Ordering::SeqCst);
    state.gates.lock().unwrap().interrupt();
    Ok(())
}

#[tauri::command]
async fn gate_resolve(
    app: AppHandle,
    state: tauri::State<'_, PipelineState>,
    gate_id: u64,
    approve: bool,
) -> Result<(), String> {
    state.gate_resolutions.lock().unwrap().insert(gate_id, approve);
    let _ = app;
    Ok(())
}

#[tauri::command]
async fn mic_toggle(app: AppHandle) -> Result<bool, String> {
    voice::toggle_listening(&app)
}

/// Bar startup check: engine + models bundled? Used for the status line.
#[tauri::command]
async fn health(app: AppHandle) -> Result<serde_json::Value, String> {
    let status = crate::offline::offline_status(app.clone()).await?;
    Ok(json!({
        "engine": status["engine"],
        "models": status["models"],
        "running": app.state::<PipelineState>().running.load(std::sync::atomic::Ordering::SeqCst),
    }))
}

#[tauri::command]
async fn bar_hide_cmd(app: AppHandle) -> Result<(), String> {
    bar_hide(&app);
    Ok(())
}

#[tauri::command]
async fn open_log_dir() -> Result<(), String> {
    let path = boot::log_path();
    let dir = path.parent().map(|p| p.to_path_buf()).unwrap_or(path);
    #[cfg(target_os = "windows")]
    let opener = "explorer";
    #[cfg(not(target_os = "windows"))]
    let opener = "xdg-open";
    std::process::Command::new(opener)
        .arg(&dir)
        .spawn()
        .map_err(|e| e.to_string())?;
    Ok(())
}

pub fn run() {
    boot::init();
    boot::log("run: building Skydive app");
    let app = match tauri::Builder::default()
        .manage(PipelineState::default())
        .manage(offline::OfflineState::default())
        .manage(voice::VoiceState::default())
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .invoke_handler(tauri::generate_handler![
            bar_submit,
            bar_cancel,
            bar_hide_cmd,
            gate_resolve,
            mic_toggle,
            health,
            open_log_dir,
            offline::offline_status,
            offline::offline_stop_all
        ])
        .setup(|app| {
            boot::log("setup: resolving local fleet");
            let resource_dir = app.path().resource_dir().ok().map(|p| p.to_path_buf());
            {
                let state = app.state::<offline::OfflineState>();
                *state.engine.lock().unwrap() = offline::OfflineState::resolve_engine(resource_dir.clone());
                *state.models_dir.lock().unwrap() = offline::OfflineState::resolve_models_dir(resource_dir.clone());
                let engine_ok = state.engine.lock().unwrap().is_some();
                let models_ok = state.models_dir.lock().unwrap().is_some();
                boot::log(&format!("setup: engine={engine_ok} models={models_ok}"));
            }

            boot::log("setup: starting live video lane");
            let ring = std::sync::Arc::new(capture::CaptureRing::default());
            app.manage(ring.clone());
            let _ = capture::spawn_live_video(ring);

            boot::log("setup: registering hotkey");
            register_hotkeys(app.handle());

            boot::log("setup: spawning interrupt watcher");
            pipeline::spawn_interrupt_watcher(app.handle().clone());
            // Windows deadlock lesson (v0.1.0 launch smoke): creating the bar
            // webview inside setup hangs forever — the event loop is not
            // pumping yet and WebView2 env creation needs the pump. Defer the
            // first show to RunEvent::Ready; Alt+Space toggles forever after.
            boot::log("setup: bar deferred to ready (first launch discovery; Alt+Space toggles forever after)");
            boot::log("setup: complete");
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                // closing the bar window hides it (Alt+Space brings it back)
                api.prevent_close();
                let _ = window.hide();
            }
        })
        .build(tauri::generate_context!())
    {
        Ok(app) => app,
        Err(e) => {
            // fatal startup failure (missing WebView2, bad install, …) —
            // surface it natively instead of dying silently
            let msg = format!(
                "Skydive failed to start: {e}\n\nIf this repeats, reinstall Skydive (the installer repairs WebView2) and check the log:\n{}",
                boot::log_path().display()
            );
            boot::log(&format!("run: FATAL: {e}"));
            boot::alert("Skydive failed to start", &msg);
            return;
        }
    };
    boot::log("run: event loop starting");
    app.run(|app_handle, event| {
        match event {
            // fleet servers must never outlive the app
            tauri::RunEvent::ExitRequested { .. } => offline::kill_all(app_handle),
            // event loop is pumping now — safe to create the bar webview
            tauri::RunEvent::Ready => {
                boot::log("ready: showing bar (first launch discovery; Alt+Space toggles forever after)");
                if let Err(e) = ensure_bar(app_handle) {
                    boot::log(&format!("ready: bar failed: {e}"));
                } else {
                    boot::log("ready: bar shown");
                }
            }
            _ => {}
        }
    });
    boot::log("run: event loop ended");
}
