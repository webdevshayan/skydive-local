//! The offline fleet (§ offline mode): Blink's built-in engine needs no
//! Ollama and no network at runtime. A curated set of open-source, sub-1B
//! GGUF specialists is downloaded once from Hugging Face (resumable +
//! SHA-256 verified) into the app's model store and served on 127.0.0.1 by
//! the bundled llama.cpp `llama-server`. One small expert per job keeps
//! latency low: a decision model, a tool-calling expert, a vision grounder,
//! a safety judge and a single-task expert (code/summarize).
//!
//! Roles are served on fixed loopback ports so any OpenAI-compatible client
//! (e.g. `blink_llm::CloudPlanner::compatible`) can talk to them unchanged:
//!
//! | role     | default model            | params | port |
//! |----------|--------------------------|--------|------|
//! | decision | Qwen3-0.6B Q4_K_M        | 0.6B   | 8751 |
//! | tools    | Qwen2.5-0.5B Q4_K_M      | 0.5B   | 8752 |
//! | vision   | SmolVLM-500M Q8_0        | 0.5B   | 8753 |
//! | judge    | SmolLM2-360M Q8_0        | 0.36B  | 8754 |
//! | expert   | Qwen2.5-Coder-0.5B Q4_K_M| 0.5B   | 8755 |
//!
//! Every file is Apache-2.0. `BLINK_FLEET_NGL` overrides the GPU layer
//! count (default 0 = CPU, which is fast enough for sub-1B quants).

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::sync::OnceLock;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum FleetError {
    #[error("offline engine not found — reinstall Blink or set BLINK_LLAMA_SERVER to your llama-server binary")]
    NoEngine,
    #[error("{model} is not downloaded — open the Models tab → Offline fleet")]
    MissingModel { model: String },
    #[error("fleet http error ({status}): {body}")]
    Http { status: u16, body: String },
    #[error("chat body too large ({bytes} bytes > {max} cap)")]
    BodyTooLarge { bytes: usize, max: usize },
    #[error("fleet network error: {0}")]
    Network(String),
    #[error("engine start failed: {0}")]
    Spawn(String),
    #[error("checksum mismatch for {model}")]
    Checksum { model: String },
    #[error("io error: {0}")]
    Io(String),
}

pub type FleetResult<T> = Result<T, FleetError>;

/// What each fleet model is for. `vision` has a fast variant (SmolVLM-256M).
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
pub enum FleetRole {
    /// decide what to do next, route to specialists, answer chat
    Decision,
    /// emit the §5 tool-call JSON (`open_app`, `uia_invoke`, …)
    Tools,
    /// ground descriptions to screen pixels, read screenshots
    Vision,
    /// safety judging + short-text rewriting/summarizing
    Judge,
    /// the single-task expert: code snippets, transcript summarization
    Expert,
}

/// Fixed loopback ports — stable so planner clients can be built without
/// holding a lock. All bound to 127.0.0.1 only.
pub const BASE_PORT: u16 = 8751;

pub fn port_for(role: FleetRole) -> u16 {
    match role {
        FleetRole::Decision => BASE_PORT,
        FleetRole::Tools => BASE_PORT + 1,
        FleetRole::Vision => BASE_PORT + 2,
        FleetRole::Judge => BASE_PORT + 3,
        FleetRole::Expert => BASE_PORT + 4,
    }
}

pub fn base_url_for(role: FleetRole) -> String {
    format!("http://127.0.0.1:{}/v1", port_for(role))
}

/// Per-session auth token for the fleet servers (security: loopback
/// hardening, issue #5): 32 OS-random bytes, hex-encoded. Generated once
/// per `Fleet` (per app session) and handed to every role's `llama-server`
/// via `--api-key`; every in-app client sends it as
/// `Authorization: Bearer <key>`. Another local process that only knows
/// the fixed ports now gets 401 instead of free model access.
pub fn generate_api_key() -> String {
    let mut buf = [0u8; 32];
    getrandom::fill(&mut buf).expect("OS entropy unavailable");
    buf.iter().map(|b| format!("{b:02x}")).collect()
}

/// Request-body cap for fleet chat calls (issue #7 size cap). A base64
/// inflated full-screen JPEG stays under ~1 MB; 2 MB is the ceiling.
pub const MAX_CHAT_BODY_BYTES: usize = 2_000_000;

/// Reject oversized bodies BEFORE they hit the wire. Pure, so tests can
/// cover it without an engine.
fn check_body_size(bytes: usize) -> FleetResult<()> {
    if bytes > MAX_CHAT_BODY_BYTES {
        return Err(FleetError::BodyTooLarge { bytes, max: MAX_CHAT_BODY_BYTES });
    }
    Ok(())
}

/// Client-side rate limit (issue #7): one process-wide token bucket
/// (capacity 30, refill 30 tokens/s) shared by every fleet chat call.
/// The per-session `--api-key` is the boundary against OTHER local
/// processes; this bucket stops OUR loops from hammering the engines.
async fn rate_limit() {
    const CAP: f64 = 30.0;
    const RATE: f64 = 30.0; // tokens per second
    static BUCKET: OnceLock<std::sync::Mutex<(f64, std::time::Instant)>> = OnceLock::new();
    let bucket = BUCKET.get_or_init(|| std::sync::Mutex::new((CAP, std::time::Instant::now())));
    loop {
        let wait;
        {
            let mut g = bucket.lock().unwrap();
            let now = std::time::Instant::now();
            let elapsed = now.duration_since(g.1).as_secs_f64();
            g.1 = now;
            g.0 = (g.0 + elapsed * RATE).min(CAP);
            if g.0 >= 1.0 {
                g.0 -= 1.0;
                return;
            }
            wait = ((1.0 - g.0) / RATE).max(0.005);
        }
        tokio::time::sleep(std::time::Duration::from_secs_f64(wait)).await;
    }
}

/// One downloadable fleet entry (GGUF + optional mmproj twin for vision).
#[derive(Debug, Clone, Serialize)]
pub struct FleetModel {
    pub id: &'static str,
    pub role: FleetRole,
    /// human label shown in the Models tab
    pub label: &'static str,
    /// e.g. "0.6B" — the whole fleet stays under 1B for speed
    pub params: &'static str,
    pub file: &'static str,
    pub url: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
    /// vision projector sibling (`--mmproj`), vision models only
    pub mmproj: Option<MmProj>,
    pub license: &'static str,
    /// part of the core trio (decision + tools + vision)
    pub core: bool,
    /// the variant picked when its role is requested
    pub default: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct MmProj {
    pub file: &'static str,
    pub url: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
}

impl FleetModel {
    /// Download size including the mmproj twin.
    pub fn total_bytes(&self) -> u64 {
        self.bytes + self.mmproj.as_ref().map(|m| m.bytes).unwrap_or(0)
    }

    pub fn total_mb(&self) -> u64 {
        (self.total_bytes() + 1_048_575) / 1_048_576
    }
}

/// The curated fleet (§ offline mode). Sizes + SHA-256 digests verified
/// against the Hugging Face API at the time of pinning; downloads are
/// re-verified locally before a model is marked ready.
pub const FLEET: &[FleetModel] = &[
    FleetModel {
        id: "qwen3-0.6b-q4_k_m",
        role: FleetRole::Decision,
        label: "Qwen3 0.6B — decision & chat",
        params: "0.6B",
        file: "Qwen3-0.6B-Q4_K_M.gguf",
        url: "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
        bytes: 396_705_472,
        sha256: "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
        mmproj: None,
        license: "Apache-2.0",
        core: true,
        default: true,
    },
    FleetModel {
        id: "qwen2.5-0.5b-instruct-q4_k_m",
        role: FleetRole::Tools,
        label: "Qwen2.5 0.5B — tool-calling expert",
        params: "0.5B",
        file: "qwen2.5-0.5b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        bytes: 491_400_032,
        sha256: "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db",
        mmproj: None,
        license: "Apache-2.0",
        core: true,
        default: true,
    },
    FleetModel {
        id: "smolvlm-500m-instruct-q8_0",
        role: FleetRole::Vision,
        label: "SmolVLM 500M — vision grounder",
        params: "0.5B",
        file: "SmolVLM-500M-Instruct-Q8_0.gguf",
        url: "https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/SmolVLM-500M-Instruct-Q8_0.gguf",
        bytes: 436_806_912,
        sha256: "9d4612de6a42214499e301494a3ecc2be0abdd9de44e663bda63f1152fad1bf4",
        mmproj: Some(MmProj {
            file: "mmproj-SmolVLM-500M-Instruct-Q8_0.gguf",
            url: "https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/mmproj-SmolVLM-500M-Instruct-Q8_0.gguf",
            bytes: 108_783_360,
            sha256: "d1eb8b6b23979205fdf63703ed10f788131a3f812c7b1f72e0119d5d81295150",
        }),
        license: "Apache-2.0",
        core: true,
        default: true,
    },
    FleetModel {
        id: "smolvlm-256m-instruct-q8_0",
        role: FleetRole::Vision,
        label: "SmolVLM 256M — vision (fast variant)",
        params: "0.27B",
        file: "SmolVLM-256M-Instruct-Q8_0.gguf",
        url: "https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/main/SmolVLM-256M-Instruct-Q8_0.gguf",
        bytes: 175_054_528,
        sha256: "2a31195d3769c0b0fd0a4906201666108834848db768af11de1d2cef7cd35e65",
        mmproj: Some(MmProj {
            file: "mmproj-SmolVLM-256M-Instruct-Q8_0.gguf",
            url: "https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/main/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf",
            bytes: 103_769_856,
            sha256: "7e943f7c53f0382a6fc41b6ee0c2def63ba4fded9ab8ed039cc9e2ab905e0edd",
        }),
        license: "Apache-2.0",
        core: false,
        default: false,
    },
    FleetModel {
        id: "smollm2-360m-instruct-q8_0",
        role: FleetRole::Judge,
        label: "SmolLM2 360M — safety judge & text expert",
        params: "0.36B",
        file: "smollm2-360m-instruct-q8_0.gguf",
        url: "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct-GGUF/resolve/main/smollm2-360m-instruct-q8_0.gguf",
        bytes: 386_404_992,
        sha256: "48ab3034d0dd401fbc721eb1df3217902fee7dab9078992d66431f09b7750201",
        mmproj: None,
        license: "Apache-2.0",
        core: false,
        default: true,
    },
    FleetModel {
        id: "qwen2.5-coder-0.5b-instruct-q4_k_m",
        role: FleetRole::Expert,
        label: "Qwen2.5-Coder 0.5B — code & summarize expert",
        params: "0.5B",
        file: "qwen2.5-coder-0.5b-instruct-q4_k_m.gguf",
        url: "https://huggingface.co/Qwen/Qwen2.5-Coder-0.5B-Instruct-GGUF/resolve/main/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf",
        bytes: 491_400_064,
        sha256: "1d9614638d18024d0fbb36575a15f1302a3adf044df10345688ec4f6e1c4ff32",
        mmproj: None,
        license: "Apache-2.0",
        core: false,
        default: true,
    },
];

/// The role's default entry (used for download listing and for the
/// "which file is missing" error even when another variant is present).
pub fn default_for(role: FleetRole) -> &'static FleetModel {
    FLEET
        .iter()
        .find(|m| m.role == role && m.default)
        .unwrap_or_else(|| FLEET.iter().find(|m| m.role == role).expect("role has entries"))
}

// ---------------- model store ----------------

/// Where GGUF files live and whether they are complete.
#[derive(Debug, Clone)]
pub struct ModelStore {
    pub dir: std::path::PathBuf,
}

impl ModelStore {
    pub fn new(dir: impl Into<std::path::PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// `%APPDATA%/blink/models` on Windows, `~/.local/share/blink/models`
    /// elsewhere (XDG data home), matching settings.rs's APPDATA-first logic.
    pub fn default_dir() -> std::path::PathBuf {
        let base = match std::env::var("BLINK_DATA_DIR") {
            Ok(d) if !d.is_empty() => std::path::PathBuf::from(d),
            _ => match std::env::var("APPDATA") {
                Ok(d) if !d.is_empty() => std::path::PathBuf::from(d).join("blink"),
                _ => {
                    let home = std::env::var("HOME").unwrap_or_else(|_| std::env::temp_dir().to_string_lossy().to_string());
                    std::path::PathBuf::from(home).join(".local/share/blink")
                }
            },
        };
        base.join("models")
    }

    pub fn gguf_path(&self, m: &FleetModel) -> std::path::PathBuf {
        self.dir.join(m.file)
    }

    pub fn mmproj_path(&self, m: &FleetModel) -> Option<std::path::PathBuf> {
        m.mmproj.as_ref().map(|p| self.dir.join(p.file))
    }

    /// Complete = file exists with exactly the expected byte size.
    /// SHA-256 is re-checked by the downloader; size equality is the fast
    /// readiness probe used by the UI and by `pick`.
    pub fn is_downloaded(&self, m: &FleetModel) -> bool {
        self.file_complete(&self.dir.join(m.file), m.bytes)
            && m.mmproj.as_ref().map(|p| self.file_complete(&self.dir.join(p.file), p.bytes)).unwrap_or(true)
    }

    fn file_complete(&self, path: &std::path::Path, bytes: u64) -> bool {
        std::fs::metadata(path).map(|meta| meta.len() == bytes).unwrap_or(false)
    }

    /// Pick a ready model for `role`: the default variant if downloaded,
    /// else any other downloaded variant of the role, else `Err(Missing)`
    /// naming the default file the user should download.
    pub fn pick<'a>(&self, role: FleetRole, fleet: &'a [FleetModel]) -> FleetResult<&'a FleetModel> {
        let wanted: Vec<&FleetModel> = fleet.iter().filter(|m| m.role == role).collect();
        if let Some(m) = wanted.iter().find(|m| m.default && self.is_downloaded(m)) {
            return Ok(*m);
        }
        if let Some(m) = wanted.iter().find(|m| self.is_downloaded(m)) {
            return Ok(*m);
        }
        let fallback: &FleetModel =
            *wanted.iter().find(|m| m.default).unwrap_or(&wanted.first().expect("role has entries"));
        Err(FleetError::MissingModel { model: fallback.file.to_string() })
    }
}

/// Stream a file through SHA-256 (no whole-file read; models are ~0.5 GB)
/// and compare against the pinned digest.
pub fn verify_file(path: &std::path::Path, sha256_hex: &str, model: &str) -> FleetResult<()> {
    if sha256_hex.is_empty() {
        return Ok(());
    }
    let mut file = std::fs::File::open(path).map_err(|e| FleetError::Io(format!("{}: {e}", path.display())))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        use std::io::Read;
        let n = file.read(&mut buf).map_err(|e| FleetError::Io(e.to_string()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let got: String = hasher.finalize().iter().map(|b| format!("{b:02x}")).collect();
    if !got.eq_ignore_ascii_case(sha256_hex) {
        let _ = std::fs::remove_file(path); // corrupt → redownload next time
        return Err(FleetError::Checksum { model: model.to_string() });
    }
    Ok(())
}

/// Download one fleet entry (main GGUF + mmproj twin) into the store with
/// resumable HTTP, then SHA-256 verify both files. `progress(done, total)`
/// accumulates across the two files.
pub async fn download_model<F>(
    store: &ModelStore,
    m: &FleetModel,
    progress: F,
) -> FleetResult<std::path::PathBuf>
where
    F: Fn(u64, u64) + Send + Sync,
{
    std::fs::create_dir_all(&store.dir).map_err(|e| FleetError::Io(e.to_string()))?;
    let total = m.total_bytes();
    let downloader = blink_models::Downloader::new();
    let gguf = store.gguf_path(m);
    let mut verify_after: Vec<(std::path::PathBuf, &'static str)> = vec![(gguf.clone(), m.sha256)];
    downloader
        .download(m.url, &gguf, |d, _t| progress(d, total))
        .await
        .map_err(fleet_err)?;
    let done = std::fs::metadata(&gguf).map(|x| x.len()).unwrap_or(0);
    if let (Some(mp), Some(mp_path)) = (m.mmproj.as_ref(), store.mmproj_path(m)) {
        let base = done;
        downloader
            .download(mp.url, &mp_path, |d, _t| progress(base + d, total))
            .await
            .map_err(fleet_err)?;
        verify_after.push((mp_path, mp.sha256));
    }
    for (path, sha) in verify_after {
        verify_file(&path, sha, m.id)?;
    }
    Ok(gguf)
}

fn fleet_err(e: blink_models::ModelError) -> FleetError {
    match e {
        blink_models::ModelError::Network(m) => FleetError::Network(m),
        blink_models::ModelError::Io(m) => FleetError::Io(m),
        other => FleetError::Network(other.to_string()),
    }
}

// ---------------- engine + servers ----------------

/// Resolve the bundled `llama-server`: explicit candidate paths first
/// (env var, then the Tauri resource dir), then `llama-server` on PATH.
pub fn find_engine(candidates: &[std::path::PathBuf]) -> Option<std::path::PathBuf> {
    for c in candidates {
        if c.is_file() {
            return Some(c.clone());
        }
    }
    let exe = if cfg!(windows) { "llama-server.exe" } else { "llama-server" };
    for dir in std::env::var("PATH").unwrap_or_default().split(std::path::MAIN_SEPARATOR) {
        if dir.is_empty() {
            continue;
        }
        let p = std::path::Path::new(dir).join(exe);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

/// `llama-server` argv for one fleet role. Pure — unit-tested without an
/// engine. CPU-only by default (`-ngl 0`), overridden by `BLINK_FLEET_NGL`.
/// Always loopback (`--host 127.0.0.1`, never 0.0.0.0) and always
/// `--api-key <session key>` so the port is useless without the token.
pub fn server_args(
    gguf: &std::path::Path,
    mmproj: Option<&std::path::Path>,
    port: u16,
    api_key: &str,
) -> Vec<String> {
    let ngl = std::env::var("BLINK_FLEET_NGL").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| "0".into());
    let mut args = vec![
        "-m".into(),
        gguf.display().to_string(),
        "--host".into(),
        "127.0.0.1".into(),
        "--port".into(),
        port.to_string(),
        "--api-key".into(),
        api_key.to_string(),
        "-c".into(),
        "4096".into(),
        "-ngl".into(),
        ngl,
        "--jinja".into(),
        "--no-webui".into(),
    ];
    if let Some(mp) = mmproj {
        args.push("--mmproj".into());
        args.push(mp.display().to_string());
    }
    args
}

/// The fleet manager: spawns one `llama-server` per role on demand, waits
/// for `/health`, and stops everything on app exit.
pub struct Fleet {
    pub engine: std::path::PathBuf,
    pub store: ModelStore,
    /// per-session token shared by every role server (issue #5)
    pub api_key: String,
    children: std::sync::Mutex<std::collections::HashMap<FleetRole, tokio::process::Child>>,
    http: reqwest::Client,
}

impl Fleet {
    pub fn new(engine: std::path::PathBuf, store: ModelStore) -> Self {
        Self {
            engine,
            store,
            api_key: generate_api_key(),
            children: std::sync::Mutex::new(std::collections::HashMap::new()),
            http: reqwest::Client::new(),
        }
    }

    /// The session token every fleet client must send as a Bearer header.
    pub fn api_key(&self) -> &str {
        &self.api_key
    }

    /// Ensure the role's server is up; returns its `/v1` base URL.
    /// Errors with `MissingModel` when the role's GGUF is not downloaded.
    pub async fn ensure(&self, role: FleetRole) -> FleetResult<String> {
        if self.child_alive(role).await {
            return Ok(base_url_for(role));
        }
        let model = self.store.pick(role, FLEET)?;
        let gguf = self.store.gguf_path(model);
        let mmproj = self.store.mmproj_path(model);
        let args = server_args(&gguf, mmproj.as_deref(), port_for(role), &self.api_key);
        let mut cmd = tokio::process::Command::new(&self.engine);
        cmd.args(&args)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW — no console flash
        }
        let child = cmd
            .spawn()
            .map_err(|e| FleetError::Spawn(format!("{}: {e}", self.engine.display())))?;
        {
            let mut kids = self.children.lock().unwrap();
            kids.insert(role, child);
        }
        wait_healthy(&self.http, &base_url_for(role), std::time::Duration::from_secs(60), Some(&self.api_key)).await?;
        Ok(base_url_for(role))
    }

    async fn child_alive(&self, role: FleetRole) -> bool {
        let mut kids = self.children.lock().unwrap();
        match kids.get_mut(&role) {
            Some(child) => matches!(child.try_wait(), Ok(None)),
            None => false,
        }
    }

    /// Kill every fleet server (called on app exit and from the UI).
    /// Sync — `start_kill()` signals SIGKILL without awaiting; the
    /// kill_on_drop flag reaps the handle.
    pub fn stop_all(&self) {
        let mut kids = self.children.lock().unwrap();
        for (_role, mut child) in kids.drain() {
            let _ = child.start_kill();
        }
    }
}

/// Poll `/health` until the server reports ready (503 while loading).
/// Sends the session key too — harmless where `/health` is auth-exempt,
/// required if a llama.cpp build ever gates it behind `--api-key`.
pub async fn wait_healthy(
    http: &reqwest::Client,
    base_url: &str,
    timeout: std::time::Duration,
    api_key: Option<&str>,
) -> FleetResult<()> {
    let health = base_url.trim_end_matches("/v1").to_string() + "/health";
    let started = std::time::Instant::now();
    loop {
        if started.elapsed() > timeout {
            return Err(FleetError::Network(format!("engine did not become healthy within {timeout:?} at {health}")));
        }
        let mut req = http.get(&health);
        if let Some(k) = api_key {
            req = req.bearer_auth(k);
        }
        if let Ok(resp) = req.send().await {
            if resp.status().as_u16() == 200 {
                return Ok(());
            }
        }
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
    }
}

// ---------------- chat helper ----------------

/// Build an OpenAI-compatible chat body for a fleet server. Thinking mode
/// is disabled for Qwen3 templates (speed — decision latency is the budget).
pub fn build_chat_body(
    messages: serde_json::Value,
    tools: Option<&[serde_json::Value]>,
    max_tokens: u32,
) -> serde_json::Value {
    let mut body = serde_json::json!({
        "model": "local",
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": false},
    });
    if let Some(t) = tools {
        if !t.is_empty() {
            body["tools"] = serde_json::json!(t);
            body["tool_choice"] = serde_json::json!("auto");
        }
    }
    body
}

/// One chat round-trip against a fleet server; returns `choices[0].message`
/// so `blink_llm::parse_actions` can consume it unchanged. Sends the
/// session key (issue #5), throttles through the shared token bucket and
/// refuses oversized bodies before the wire (issue #7).
pub async fn chat_once(
    http: &reqwest::Client,
    base_url: &str,
    api_key: Option<&str>,
    messages: serde_json::Value,
    tools: Option<&[serde_json::Value]>,
    max_tokens: u32,
) -> FleetResult<serde_json::Value> {
    rate_limit().await;
    let body = build_chat_body(messages, tools, max_tokens);
    let serialized = serde_json::to_vec(&body).map_err(|e| FleetError::Network(e.to_string()))?;
    check_body_size(serialized.len())?;
    let mut req = http
        .post(format!("{base_url}/chat/completions"))
        .body(serialized)
        .header("content-type", "application/json");
    if let Some(k) = api_key {
        req = req.bearer_auth(k);
    }
    let resp = req
        .send()
        .await
        .map_err(|e| FleetError::Network(e.to_string()))?;
    let status = resp.status().as_u16();
    let text = resp.text().await.map_err(|e| FleetError::Network(e.to_string()))?;
    if status != 200 {
        return Err(FleetError::Http { status, body: text });
    }
    let v: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| FleetError::Network(e.to_string()))?;
    Ok(v.pointer("/choices/0/message").cloned().unwrap_or(serde_json::Value::Null))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn store_in(tmp: &std::path::Path) -> ModelStore {
        ModelStore::new(tmp)
    }

    fn fake_entry(role: FleetRole, file: &str, bytes: u64, default: bool) -> FleetModel {
        FleetModel {
            id: Box::leak(file.to_string().into_boxed_str()),
            role,
            label: "fake",
            params: "0.1B",
            file: Box::leak(format!("{file}.gguf").into_boxed_str()),
            url: "https://example.invalid/x.gguf",
            bytes,
            sha256: "",
            mmproj: None,
            license: "Apache-2.0",
            core: false,
            default,
        }
    }

    #[test]
    fn catalog_is_all_sub_1b_apache_with_hashes() {
        assert_eq!(FLEET.len(), 6);
        for m in FLEET {
            assert!(m.bytes > 100_000_000 && m.bytes < 700_000_000, "{} size", m.id);
            assert!(m.url.starts_with("https://huggingface.co/"), "{} url", m.id);
            assert_eq!(m.sha256.len(), 64, "{} sha", m.id);
            assert_eq!(m.license, "Apache-2.0", "{} license", m.id);
            assert!(m.total_mb() > 90 && m.total_mb() < 700, "{} mb = {}", m.id, m.total_mb());
            // vision carries a projector twin, text models don't
            assert_eq!(m.mmproj.is_some(), m.role == FleetRole::Vision, "{} mmproj", m.id);
        }
        // exactly one default per role; core trio = decision + tools + vision
        for role in [FleetRole::Decision, FleetRole::Tools, FleetRole::Vision, FleetRole::Judge, FleetRole::Expert] {
            let defaults = FLEET.iter().filter(|m| m.role == role && m.default).count();
            assert_eq!(defaults, 1, "role {role:?} defaults");
        }
        let core: Vec<_> = FLEET.iter().filter(|m| m.core).collect();
        assert_eq!(core.len(), 3);
        assert!(core.iter().all(|m| matches!(m.role, FleetRole::Decision | FleetRole::Tools | FleetRole::Vision)));
        let fleet_gb = FLEET.iter().map(|m| m.total_bytes()).sum::<u64>() as f64 / (1024.0 * 1024.0 * 1024.0);
        assert!(fleet_gb < 2.5, "fleet too big: {fleet_gb:.2} GiB");
    }

    #[test]
    fn ports_are_distinct_and_stable() {
        let roles = [FleetRole::Decision, FleetRole::Tools, FleetRole::Vision, FleetRole::Judge, FleetRole::Expert];
        let mut ports: Vec<u16> = roles.iter().map(|r| port_for(*r)).collect();
        ports.sort();
        ports.dedup();
        assert_eq!(ports.len(), 5);
        assert_eq!(port_for(FleetRole::Decision), 8751);
        assert_eq!(base_url_for(FleetRole::Tools), "http://127.0.0.1:8752/v1");
    }

    #[test]
    fn server_args_shape_text_vs_vision() {
        let key = "sess-abc123";
        let args = server_args(&PathBuf::from("/m/a.gguf"), None, 8752, key);
        let joined = args.join(" ");
        assert!(joined.contains("-m /m/a.gguf"));
        assert!(joined.contains("--port 8752"));
        assert!(joined.contains("--host 127.0.0.1"));
        assert!(joined.contains("--api-key sess-abc123"));
        assert!(joined.contains("--jinja"));
        assert!(joined.contains("--no-webui"));
        assert!(joined.contains("-ngl 0"));
        assert!(!joined.contains("--mmproj"));
        assert!(!joined.contains("0.0.0.0"), "never bind to all interfaces");

        let vargs = server_args(&PathBuf::from("/m/v.gguf"), Some(&PathBuf::from("/m/mm.gguf")), 8753, key);
        let vjoined = vargs.join(" ");
        assert!(vjoined.contains("--mmproj /m/mm.gguf"));
        assert!(vjoined.contains("--api-key sess-abc123"));
    }

    #[test]
    fn api_key_is_64_hex_chars_and_unique_per_call() {
        let a = generate_api_key();
        let b = generate_api_key();
        assert_eq!(a.len(), 64);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b, "two sessions must never share a token");
    }

    #[test]
    fn body_size_cap_rejects_oversized_and_allows_normal() {
        assert!(check_body_size(0).is_ok());
        assert!(check_body_size(MAX_CHAT_BODY_BYTES).is_ok());
        match check_body_size(MAX_CHAT_BODY_BYTES + 1) {
            Err(FleetError::BodyTooLarge { bytes, max }) => {
                assert_eq!(bytes, MAX_CHAT_BODY_BYTES + 1);
                assert_eq!(max, MAX_CHAT_BODY_BYTES);
            }
            other => panic!("expected BodyTooLarge, got {other:?}"),
        }
        // a realistic max_tokens body with a large message is well under
        let big = build_chat_body(serde_json::json!([{"role":"user","content":"x".repeat(500_000)}]), None, 16);
        let n = serde_json::to_vec(&big).unwrap().len();
        assert!(check_body_size(n).is_ok(), "500 KB message = {n} bytes must pass");
    }

    #[tokio::test]
    async fn rate_limit_admits_first_request_without_deadlock() {
        let started = std::time::Instant::now();
        rate_limit().await;
        rate_limit().await;
        rate_limit().await;
        assert!(started.elapsed() < std::time::Duration::from_secs(2), "bucket must not stall");
    }

    #[test]
    fn pick_prefers_default_then_any_variant() {
        let tmp = std::env::temp_dir().join(format!("blink-local-test-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let store = store_in(&tmp);
        let def = fake_entry(FleetRole::Vision, "v-def", 10, true);
        let fast = fake_entry(FleetRole::Vision, "v-fast", 5, false);
        let fleet = vec![def.clone(), fast.clone()];

        // nothing downloaded → missing, names the default file
        match store.pick(FleetRole::Vision, &fleet) {
            Err(FleetError::MissingModel { model }) => assert_eq!(model, "v-def.gguf"),
            other => panic!("expected missing, got {other:?}"),
        }
        // fast variant only → picked (default not present)
        std::fs::write(tmp.join("v-fast.gguf"), vec![0u8; 5]).unwrap();
        assert_eq!(store.pick(FleetRole::Vision, &fleet).unwrap().id, "v-fast");
        // default present → wins over fast
        std::fs::write(tmp.join("v-def.gguf"), vec![0u8; 10]).unwrap();
        assert_eq!(store.pick(FleetRole::Vision, &fleet).unwrap().id, "v-def");
        // wrong size ≠ downloaded
        std::fs::write(tmp.join("v-def.gguf"), vec![0u8; 9]).unwrap();
        assert_eq!(store.pick(FleetRole::Vision, &fleet).unwrap().id, "v-fast");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn default_for_each_role_exists() {
        for role in [FleetRole::Decision, FleetRole::Tools, FleetRole::Vision, FleetRole::Judge, FleetRole::Expert] {
            let m = default_for(role);
            assert_eq!(m.role, role);
            assert!(m.default);
        }
        assert_eq!(default_for(FleetRole::Decision).id, "qwen3-0.6b-q4_k_m");
        assert_eq!(default_for(FleetRole::Tools).id, "qwen2.5-0.5b-instruct-q4_k_m");
        assert_eq!(default_for(FleetRole::Vision).id, "smolvlm-500m-instruct-q8_0");
    }

    #[test]
    fn chat_body_carries_tools_and_thinking_off() {
        let tools = vec![serde_json::json!({"type":"function","function":{"name":"done"}})];
        let body = build_chat_body(serde_json::json!([{"role":"user","content":"hi"}]), Some(&tools), 512);
        assert_eq!(body["max_tokens"], 512);
        assert_eq!(body["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(body["tool_choice"], "auto");
        assert_eq!(body["tools"].as_array().unwrap().len(), 1);
        // no tools → no tool_choice
        let body2 = build_chat_body(serde_json::json!([]), None, 64);
        assert!(body2.get("tools").is_none());
        assert!(body2.get("tool_choice").is_none());
    }

    #[test]
    fn verify_file_checks_hash_streaming() {
        let tmp = std::env::temp_dir().join(format!("blink-local-verify-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let p = tmp.join("blob.bin");
        std::fs::write(&p, vec![7u8; 3_000_000]).unwrap();
        let mut h = Sha256::new();
        h.update(std::fs::read(&p).unwrap());
        let want: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
        verify_file(&p, &want, "blob").unwrap();
        let r = verify_file(&p, "00dead00", "blob");
        assert!(matches!(r, Err(FleetError::Checksum { .. })));
        assert!(!p.exists(), "corrupt file is removed for redownload");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn engine_finder_uses_candidates_then_path() {
        // candidate hit
        let tmp = std::env::temp_dir().join(format!("blink-local-eng-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        let exe = tmp.join(if cfg!(windows) { "llama-server.exe" } else { "llama-server" });
        std::fs::write(&exe, b"binary").unwrap();
        assert_eq!(find_engine(&[tmp.join("nope"), exe.clone()]), Some(exe));
        // miss everywhere (PATH cannot contain our fresh temp dir)
        assert_eq!(find_engine(&[tmp.join("absent")]), None);
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[tokio::test]
    async fn health_times_out_cleanly_on_closed_port() {
        let http = reqwest::Client::new();
        let r = wait_healthy(&http, "http://127.0.0.1:1/v1", std::time::Duration::from_millis(700), None).await;
        assert!(r.is_err(), "nothing listens on :1");
    }
}
