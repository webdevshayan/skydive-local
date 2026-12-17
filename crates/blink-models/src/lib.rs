//! Model manager (§ model strategy): tiered tiny-model packs downloaded by
//! the user via the first-run wizard — nothing bundled in the installer.
//!
//! - Minimal (~600 MB): ASR + router/judge
//! - Standard (~1.2 GB): + tool-call planner + grounding VLM
//! - Power (~4 GB): + Dexter VLA grounder + 4B planner
//!
//! Providers: (a) local Ollama (127.0.0.1:11434) — detected via /api/tags,
//! models pulled with `ollama pull` from the manifest; (b) direct GGUF
//! download (Hugging Face / GitHub Releases) with resumable HTTP + SHA-256
//! verification; (c) BYOK cloud keys stored in the OS key store (Windows
//! Credential Manager), never on disk.

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum ModelError {
    #[error("model http error ({status}): {body}")]
    Http { status: u16, body: String },
    #[error("network error: {0}")]
    Network(String),
    #[error("checksum mismatch for {model}: expected {expected}, got {got}")]
    Checksum { model: String, expected: String, got: String },
    #[error("manifest error: {0}")]
    Manifest(String),
    #[error("key store error: {0}")]
    KeyStore(String),
    #[error("io error: {0}")]
    Io(String),
}

pub type ModelResult<T> = Result<T, ModelError>;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    Asr,
    Router,
    Planner,
    Grounder,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
#[serde(rename_all = "snake_case")]
pub enum Pack {
    Minimal,
    Standard,
    Power,
}

impl Pack {
    pub fn includes(self, other: Pack) -> bool {
        self >= other
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelEntry {
    pub id: String,
    pub role: Role,
    pub pack: Pack,
    pub size_mb: u64,
    pub license: String,
    /// Ollama tag (`ollama pull <id>`) when `kind = "ollama"`
    pub kind: String,
    /// direct GGUF url when `kind = "gguf"`
    pub url: Option<String>,
    pub sha256: Option<String>,
    /// GGUF sibling (mmproj) for multimodal models
    pub extra_url: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Manifest {
    pub version: u32,
    pub models: Vec<ModelEntry>,
}

impl Manifest {
    pub fn parse(json: &str) -> ModelResult<Self> {
        serde_json::from_str(json).map_err(|e| ModelError::Manifest(e.to_string()))
    }

    /// The default catalog shipped with the app (§ model strategy).
    pub fn default_manifest() -> Self {
        Self::parse(DEFAULT_MANIFEST).expect("built-in manifest must parse")
    }

    pub fn pack_models(&self, pack: Pack) -> Vec<&ModelEntry> {
        self.models.iter().filter(|m| m.pack <= pack).collect()
    }

    pub fn find(&self, id: &str) -> Option<&ModelEntry> {
        self.models.iter().find(|m| m.id == id)
    }
}

/// SHA-256 of a byte slice, hex.
pub fn sha256_hex(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    let out = h.finalize();
    out.iter().map(|b| format!("{b:02x}")).collect()
}

/// Verify downloaded bytes against the manifest checksum.
pub fn verify(entry: &ModelEntry, data: &[u8]) -> ModelResult<()> {
    if let Some(expected) = &entry.sha256 {
        let got = sha256_hex(data);
        if !expected.is_empty() && !got.eq_ignore_ascii_case(expected) {
            return Err(ModelError::Checksum { model: entry.id.clone(), expected: expected.clone(), got });
        }
    }
    Ok(())
}

/// Resumable downloader: sends `Range: bytes=<have>-`, appends to the file,
/// verifies SHA-256, reports progress via callback (0..1).
pub struct Downloader {
    http: reqwest::Client,
}

pub struct DownloadStats {
    pub bytes_total: u64,
    pub bytes_had: u64,
    pub resumed: bool,
}

impl Downloader {
    pub fn new() -> Self {
        Self { http: reqwest::Client::new() }
    }

    /// Download `url` to `dest`, resuming from an existing partial file.
    /// `progress(done, total)` is called as chunks land.
    pub async fn download<F>(&self, url: &str, dest: &std::path::Path, progress: F) -> ModelResult<DownloadStats>
    where
        F: Fn(u64, u64) + Send + Sync,
    {
        let mut bytes_had: u64 = 0;
        if let Ok(meta) = std::fs::metadata(dest) {
            bytes_had = meta.len();
        }
        let mut resumed = bytes_had > 0;
        let resp = self
            .http
            .get(url)
            .header("Range", format!("bytes={bytes_had}-"))
            .send()
            .await
            .map_err(|e| ModelError::Network(e.to_string()))?;
        let status = resp.status().as_u16();
        if !(200..300).contains(&status) {
            return Err(ModelError::Http { status, body: format!("GET {url}") });
        }
        // 200 without range support → start over
        if status == 200 && resumed {
            resumed = false;
            bytes_had = 0;
        }
        let bytes_total = resp
            .content_length()
            .map(|len| len + bytes_had)
            .unwrap_or(bytes_had);
        use tokio::io::AsyncWriteExt;
        let mut file = tokio::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dest)
            .await
            .map_err(|e| ModelError::Io(e.to_string()))?;
        let mut stream = resp;
        while let Some(chunk) = stream.chunk().await.map_err(|e| ModelError::Network(e.to_string()))? {
            file.write_all(&chunk).await.map_err(|e| ModelError::Io(e.to_string()))?;
            bytes_had += chunk.len() as u64;
            progress(bytes_had, bytes_total.max(bytes_had));
        }
        file.flush().await.map_err(|e| ModelError::Io(e.to_string()))?;
        Ok(DownloadStats { bytes_total, bytes_had, resumed })
    }

    /// Download + verify against the manifest entry.
    pub async fn download_model(&self, entry: &ModelEntry, dir: &std::path::Path, progress: impl Fn(u64, u64) + Send + Sync) -> ModelResult<std::path::PathBuf> {
        let url = entry.url.as_ref().ok_or_else(|| ModelError::Manifest(format!("{} has no direct url (use ollama pull)", entry.id)))?;
        let fname = url.rsplit('/').next().unwrap_or("model.gguf");
        let dest = dir.join(fname);
        let stats = self.download(url, &dest, &progress).await?;
        let data = std::fs::read(&dest).map_err(|e| ModelError::Io(e.to_string()))?;
        verify(entry, &data)?;
        let _ = stats;
        Ok(dest)
    }
}

// ---------------- local Ollama ----------------

#[derive(Debug, Clone, Serialize)]
pub struct LocalModel {
    pub name: String,
    pub size_bytes: u64,
    pub role: Option<Role>,
}

/// Query Ollama's local catalog; map model names to pipeline roles.
pub async fn ollama_models(base_url: &str) -> ModelResult<Vec<LocalModel>> {
    #[derive(Deserialize)]
    struct Tags {
        models: Vec<TagModel>,
    }
    #[derive(Deserialize)]
    struct TagModel {
        name: String,
        size: u64,
    }
    let http = reqwest::Client::builder().timeout(std::time::Duration::from_secs(2)).build().unwrap_or_default();
    let resp = http
        .get(format!("{base_url}/api/tags"))
        .send()
        .await
        .map_err(|e| ModelError::Network(format!("{e} (is Ollama running?)")))?;
    let status = resp.status().as_u16();
    let body = resp.text().await.map_err(|e| ModelError::Network(e.to_string()))?;
    if status != 200 {
        return Err(ModelError::Http { status, body });
    }
    let tags: Tags = serde_json::from_str(&body).map_err(|e| ModelError::Manifest(e.to_string()))?;
    Ok(tags.models.into_iter().map(|m| LocalModel { role: classify_ollama(&m.name), name: m.name, size_bytes: m.size }).collect())
}

/// `tev1:0.8b` → Router; `qwen*/llama*` → Planner; vision tags → Grounder.
pub fn classify_ollama(name: &str) -> Option<Role> {
    let n = name.to_lowercase();
    if n.contains("tev") {
        Some(Role::Router)
    } else if n.contains("vl") || n.contains("vision") || n.contains("vlm") || n.contains("smolvlm") || n.contains("dexter") || n.contains("llava") {
        Some(Role::Grounder)
    } else if n.contains("qwen") || n.contains("llama") || n.contains("gemma") || n.contains("phi") || n.contains("mistral") {
        Some(Role::Planner)
    } else if n.contains("whisper") || n.contains("moonshine") {
        Some(Role::Asr)
    } else {
        None
    }
}

// ---------------- BYOK key store (OS key store, never on disk) ----------------

pub const KEY_SERVICE: &str = "blink-desktop";

/// Stable, UI-safe service names per provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum KeySlot {
    OpenRouter,
    OpenAi,
    Anthropic,
    Gemini,
    Asr,
}

impl KeySlot {
    pub fn account(self) -> &'static str {
        match self {
            KeySlot::OpenRouter => "openrouter",
            KeySlot::OpenAi => "openai",
            KeySlot::Anthropic => "anthropic",
            KeySlot::Gemini => "gemini",
            KeySlot::Asr => "asr",
        }
    }
}

pub fn save_key(slot: KeySlot, value: &str) -> ModelResult<()> {
    let entry = keyring::Entry::new(KEY_SERVICE, slot.account()).map_err(|e| ModelError::KeyStore(e.to_string()))?;
    entry.set_password(value).map_err(|e| ModelError::KeyStore(e.to_string()))
}

pub fn load_key(slot: KeySlot) -> ModelResult<Option<String>> {
    let entry = keyring::Entry::new(KEY_SERVICE, slot.account()).map_err(|e| ModelError::KeyStore(e.to_string()))?;
    match entry.get_password() {
        Ok(v) => Ok(Some(v)),
        Err(keyring::Error::NoEntry) => Ok(None),
        Err(e) => Err(ModelError::KeyStore(e.to_string())),
    }
}

pub fn delete_key(slot: KeySlot) -> ModelResult<()> {
    let entry = keyring::Entry::new(KEY_SERVICE, slot.account()).map_err(|e| ModelError::KeyStore(e.to_string()))?;
    match entry.delete_credential() {
        Ok(()) => Ok(()),
        Err(keyring::Error::NoEntry) => Ok(()),
        Err(e) => Err(ModelError::KeyStore(e.to_string())),
    }
}

/// The built-in catalog (§ model strategy; sizes are download sizes, Q4).
pub const DEFAULT_MANIFEST: &str = r#"
{
  "version": 1,
  "models": [
    { "id": "tev1:0.8b", "role": "router", "pack": "minimal", "size_mb": 450,
      "license": "Apache-2.0", "kind": "ollama", "url": null, "sha256": null, "extra_url": null },
    { "id": "moonshine-base", "role": "asr", "pack": "minimal", "size_mb": 150,
      "license": "MIT", "kind": "ollama", "url": null, "sha256": null, "extra_url": null },
    { "id": "qwen3:0.8b", "role": "planner", "pack": "standard", "size_mb": 450,
      "license": "Apache-2.0", "kind": "ollama", "url": null, "sha256": null, "extra_url": null },
    { "id": "smolvlm-256m-gui", "role": "grounder", "pack": "standard", "size_mb": 300,
      "license": "Apache-2.0", "kind": "ollama", "url": null, "sha256": null, "extra_url": null },
    { "id": "dexter-1:0.8b", "role": "grounder", "pack": "power", "size_mb": 800,
      "license": "Apache-2.0", "kind": "ollama", "url": null, "sha256": null, "extra_url": null },
    { "id": "qwen3:4b", "role": "planner", "pack": "power", "size_mb": 2400,
      "license": "Apache-2.0", "kind": "ollama", "url": null, "sha256": null, "extra_url": null }
  ]
}
"#;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_parses_and_pack_selects() {
        let m = Manifest::default_manifest();
        assert_eq!(m.models.len(), 6);
        let minimal = m.pack_models(Pack::Minimal);
        assert_eq!(minimal.len(), 2, "minimal = asr + router");
        assert!(minimal.iter().all(|e| e.pack == Pack::Minimal));
        let standard = m.pack_models(Pack::Standard);
        assert_eq!(standard.len(), 4, "standard adds planner + grounder");
        let power = m.pack_models(Pack::Power);
        assert_eq!(power.len(), 6);
    }

    #[test]
    fn pack_inclusion_ordering() {
        assert!(Pack::Standard.includes(Pack::Minimal));
        assert!(Pack::Power.includes(Pack::Standard));
        assert!(!Pack::Minimal.includes(Pack::Standard));
    }

    #[test]
    fn checksum_verification() {
        let e = ModelEntry {
            id: "t".into(), role: Role::Planner, pack: Pack::Minimal, size_mb: 1,
            license: "MIT".into(), kind: "gguf".into(),
            url: Some("http://x/t.gguf".into()),
            sha256: Some(sha256_hex(b"hello blink")),
            extra_url: None,
        };
        verify(&e, b"hello blink").unwrap();
        assert!(verify(&e, b"tampered").is_err());
        // empty checksum = skip
        let e2 = ModelEntry { sha256: Some(String::new()), ..e };
        verify(&e2, b"anything").unwrap();
    }

    #[test]
    fn ollama_role_classification() {
        assert_eq!(classify_ollama("tev1:0.8b"), Some(Role::Router));
        assert_eq!(classify_ollama("tev1:4b"), Some(Role::Router));
        assert_eq!(classify_ollama("qwen3:0.8b"), Some(Role::Planner));
        assert_eq!(classify_ollama("smolvlm-256m:latest"), Some(Role::Grounder));
        assert_eq!(classify_ollama("whisper-small"), Some(Role::Asr));
        assert_eq!(classify_ollama("some-random:7b"), None);
    }

    #[tokio::test]
    async fn ollama_detection_fails_cleanly_when_down() {
        let r = ollama_models("http://127.0.0.1:1").await;
        assert!(r.is_err(), "no Ollama in CI → clean error, no panic");
    }

    #[test]
    fn key_slots_stable_names() {
        assert_eq!(KeySlot::OpenRouter.account(), "openrouter");
        assert_eq!(KeySlot::Asr.account(), "asr");
    }
}
