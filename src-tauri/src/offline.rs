//! Local fleet (fully local, zero downloads): the engine is the bundled
//! `llama-server` (resource `bin/`), the models are the bundled `blink_local`
//! core GGUFs in the installer's `models/` resource dir. Nothing is fetched
//! at runtime — install once, everything runs on 127.0.0.1.

use blink_local::{Fleet, FleetRole, ModelStore};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Manager};

pub struct OfflineState {
    /// resolved bundled engine (or SKYDIVE_LLAMA_SERVER env fallback)
    pub engine: Mutex<Option<PathBuf>>,
    pub fleet: Mutex<Option<Arc<Fleet>>>,
    pub models_dir: Mutex<Option<PathBuf>>,
}

impl Default for OfflineState {
    fn default() -> Self {
        Self { engine: Mutex::new(None), fleet: Mutex::new(None), models_dir: Mutex::new(None) }
    }
}

impl OfflineState {
    /// env var → Tauri resource dir (`bin/llama-server(.exe)`).
    pub fn resolve_engine(resource_dir: Option<PathBuf>) -> Option<PathBuf> {
        let exe = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
        let mut candidates = Vec::new();
        if let Ok(p) = std::env::var("SKYDIVE_LLAMA_SERVER") {
            if !p.is_empty() {
                candidates.push(PathBuf::from(p));
            }
        }
        if let Some(rd) = resource_dir {
            candidates.push(rd.join("bin").join(exe));
        }
        blink_local::find_engine(&candidates)
    }

    /// models dir: bundled resource `models/` (read-only, complete at install).
    pub fn resolve_models_dir(resource_dir: Option<PathBuf>) -> Option<PathBuf> {
        let rd = resource_dir
            .or_else(|| std::env::var("SKYDIVE_RESOURCE_DIR").ok().map(PathBuf::from))?;
        let dir = rd.join("models");
        dir.exists().then_some(dir)
    }

    fn fleet(&self) -> Result<Arc<Fleet>, String> {
        let engine = self
            .engine
            .lock()
            .unwrap()
            .clone()
            .ok_or("local engine not found — reinstall Skydive (bin/llama-server is bundled)")?;
        let models_dir = self
            .models_dir
            .lock()
            .unwrap()
            .clone()
            .ok_or("local models not found — reinstall Skydive (models/ are bundled)")?;
        let mut guard = self.fleet.lock().unwrap();
        if let Some(f) = guard.as_ref() {
            return Ok(f.clone());
        }
        let f = Arc::new(Fleet::new(engine, ModelStore::new(models_dir)));
        *guard = Some(f.clone());
        Ok(f)
    }
}

/// Ensure a role's server is running; returns its OpenAI-compatible `/v1`
/// base URL.
pub async fn ensure_role(app: &AppHandle, role: FleetRole) -> Result<String, String> {
    let state = app.state::<OfflineState>();
    let fleet = state.fleet()?;
    fleet.ensure(role).await.map_err(|e| e.to_string())
}

/// The fleet's per-session auth token: every fleet client must send it as
/// `Authorization: Bearer <key>` (loopback hardening).
pub fn fleet_api_key(app: &AppHandle) -> Result<String, String> {
    let state = app.state::<OfflineState>();
    let fleet = state.fleet()?;
    Ok(fleet.api_key().to_string())
}

/// Fleet readiness for the bar (idle status line).
#[tauri::command]
pub async fn offline_status(app: AppHandle) -> Result<serde_json::Value, String> {
    let state = app.state::<OfflineState>();
    Ok(serde_json::json!({
        "engine": state.engine.lock().unwrap().is_some(),
        "models": state.models_dir.lock().unwrap().is_some(),
    }))
}

/// Kill every fleet server (also run on app exit).
#[tauri::command]
pub async fn offline_stop_all(app: AppHandle) -> Result<(), String> {
    let state = app.state::<OfflineState>();
    if let Some(f) = state.fleet.lock().unwrap().as_ref() {
        f.stop_all();
    }
    Ok(())
}

/// Called from the Tauri exit handler (sync — start_kill only).
pub fn kill_all(app: &AppHandle) {
    if let Some(state) = app.try_state::<OfflineState>() {
        if let Some(f) = state.fleet.lock().unwrap().as_ref() {
            f.stop_all();
        }
    }
}
