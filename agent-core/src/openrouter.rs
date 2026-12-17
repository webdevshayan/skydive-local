use crate::error::{CoreError, CoreResult};
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::time::Duration;

const BASE: &str = "https://openrouter.ai/api/v1";

#[derive(Debug, Clone)]
pub struct OpenRouter {
    http: reqwest::Client,
    pub key: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub name: String,
    pub context_length: i64,
    pub prompt_price: f64,
    pub completion_price: f64,
    pub input_modalities: Vec<String>,
}

impl ModelInfo {
    pub fn is_free(&self) -> bool {
        self.prompt_price == 0.0 && self.completion_price == 0.0
    }
    pub fn is_vision(&self) -> bool {
        self.input_modalities.iter().any(|m| m == "image")
            || self.input_modalities.iter().any(|m| m == "any")
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct KeyInfo {
    pub label: Option<String>,
    pub usage: f64,
    pub limit: Option<f64>,
    pub is_free_tier: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Usage {
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub total_tokens: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct AssistantTurn {
    pub content: Option<String>,
    pub tool_calls: Vec<ToolCall>,
    pub finish_reason: Option<String>,
    pub usage: Option<Usage>,
}

#[async_trait::async_trait]
pub trait ChatClient: Send + Sync {
    async fn complete(
        &self,
        model: &str,
        messages: &[Value],
        tools: Option<&[Value]>,
        temperature: f32,
    ) -> CoreResult<AssistantTurn>;
}

impl OpenRouter {
    pub fn new(key: &str) -> Self {
        let http = reqwest::Client::builder()
            .timeout(Duration::from_secs(180))
            .build()
            .unwrap_or_default();
        Self {
            http,
            key: key.to_string(),
        }
    }

    fn req(&self, path: &str) -> reqwest::RequestBuilder {
        self.http
            .get(format!("{BASE}{path}"))
            .header("Authorization", format!("Bearer {}", self.key))
            .header("HTTP-Referer", "https://github.com/webdevshayan/blink")
            .header("X-Title", "Blink")
    }

    pub async fn validate(&self) -> CoreResult<KeyInfo> {
        let resp = self
            .req("/key")
            .send()
            .await
            .map_err(|e| CoreError::Network(e.to_string()))?;
        let status = resp.status().as_u16();
        if status == 401 {
            return Err(CoreError::Auth("key rejected".into()));
        }
        if status == 429 {
            return Err(CoreError::RateLimited("too many requests".into()));
        }
        if status != 200 {
            let body = resp.text().await.unwrap_or_default();
            return Err(CoreError::Http { status, body });
        }
        let v: Value = resp.json().await.map_err(|e| CoreError::Network(e.to_string()))?;
        let d = &v["data"];
        Ok(KeyInfo {
            label: d["label"].as_str().map(|s| s.to_string()),
            usage: d["usage"].as_f64().unwrap_or(0.0),
            limit: d["limit"].as_f64(),
            is_free_tier: d["is_free_tier"].as_bool().unwrap_or(false),
        })
    }

    pub async fn models(&self) -> CoreResult<Vec<ModelInfo>> {
        let resp = self
            .req("/models")
            .send()
            .await
            .map_err(|e| CoreError::Network(e.to_string()))?;
        let status = resp.status().as_u16();
        if status != 200 {
            let body = resp.text().await.unwrap_or_default();
            if status == 429 {
                return Err(CoreError::RateLimited(body));
            }
            if status == 401 {
                return Err(CoreError::Auth(body));
            }
            return Err(CoreError::Http { status, body });
        }
        let v: Value = resp.json().await.map_err(|e| CoreError::Network(e.to_string()))?;
        let mut out = Vec::new();
        if let Some(arr) = v["data"].as_array() {
            for m in arr {
                let id = m["id"].as_str().unwrap_or("").to_string();
                if id.is_empty() {
                    continue;
                }
                let price = |k: &str| m["pricing"][k].as_str().and_then(|s| s.parse::<f64>().ok());
                out.push(ModelInfo {
                    id,
                    name: m["name"].as_str().unwrap_or("").to_string(),
                    context_length: m["context_length"].as_i64().unwrap_or(0),
                    prompt_price: price("prompt").unwrap_or(f64::MAX),
                    completion_price: price("completion").unwrap_or(f64::MAX),
                    input_modalities: m["architecture"]["input_modalities"]
                        .as_array()
                        .map(|a| {
                            a.iter()
                                .filter_map(|x| x.as_str().map(|s| s.to_string()))
                                .collect()
                        })
                        .unwrap_or_default(),
                });
            }
        }
        Ok(out)
    }

    pub async fn free_models(&self) -> CoreResult<Vec<ModelInfo>> {
        let mut all: Vec<ModelInfo> = self
            .models()
            .await?
            .into_iter()
            .filter(|m| m.is_free())
            .collect();
        all.sort_by(|a, b| b.context_length.cmp(&a.context_length));
        Ok(all)
    }

    pub async fn vision_free_models(&self) -> CoreResult<Vec<ModelInfo>> {
        let mut vis: Vec<ModelInfo> = self
            .free_models()
            .await?
            .into_iter()
            .filter(|m| m.is_vision())
            .collect();
        sort_models_for_agent(&mut vis);
        Ok(vis)
    }
}

/// Order vision-capable free models best-for-computer-use first.
pub fn sort_models_for_agent(models: &mut [ModelInfo]) {
    const PREFS: [&str; 12] = [
        "nemotron-3.5-super-vl",
        "gemma-4-31b",
        "gemma-4-26b",
        "nemotron",
        "qwen3-vl",
        "qwen2.5-vl",
        "gemini",
        "llama-4",
        "mistral",
        "glm",
        "gpt-oss",
        "gemma",
    ];
    models.sort_by_key(|m| {
        let id = m.id.to_lowercase();
        let rank = PREFS
            .iter()
            .position(|p| id.contains(p))
            .unwrap_or(PREFS.len());
        (rank, std::cmp::Reverse(m.context_length))
    });
}

fn map_status_error(status: u16, body: String) -> CoreError {
    match status {
        401 => CoreError::Auth(body),
        429 => CoreError::RateLimited(body),
        402 => CoreError::Credits(body),
        _ => CoreError::Http { status, body },
    }
}

fn extract_text(v: &Value) -> Option<String> {
    match v {
        Value::String(s) => Some(s.clone()),
        Value::Array(parts) => {
            let mut s = String::new();
            for p in parts {
                if p["type"].as_str() == Some("text") {
                    if let Some(t) = p["text"].as_str() {
                        s.push_str(t);
                    }
                }
            }
            if s.is_empty() { None } else { Some(s) }
        }
        _ => None,
    }
}

#[async_trait::async_trait]
impl ChatClient for OpenRouter {
    async fn complete(
        &self,
        model: &str,
        messages: &[Value],
        tools: Option<&[Value]>,
        temperature: f32,
    ) -> CoreResult<AssistantTurn> {
        let mut body = json!({
            "model": model,
            "messages": messages,
            "temperature": temperature,
        });
        if let Some(t) = tools {
            body["tools"] = json!(t);
            body["tool_choice"] = json!("auto");
        }
        let resp = self
            .http
            .post(format!("{BASE}/chat/completions"))
            .header("Authorization", format!("Bearer {}", self.key))
            .header("HTTP-Referer", "https://github.com/webdevshayan/blink")
            .header("X-Title", "Blink")
            .json(&body)
            .send()
            .await
            .map_err(|e| CoreError::Network(e.to_string()))?;
        let status = resp.status().as_u16();
        let text = resp.text().await.unwrap_or_default();
        if status != 200 {
            return Err(map_status_error(status, text));
        }
        let v: Value = serde_json::from_str(&text)
            .map_err(|e| CoreError::Network(format!("bad json: {e}")))?;
        if let Some(err) = v.get("error") {
            let code = err["code"].as_i64().unwrap_or(0) as u16;
            let msg = err["message"].as_str().unwrap_or("unknown").to_string();
            return Err(match code {
                401 => CoreError::Auth(msg),
                429 => CoreError::RateLimited(msg),
                402 => CoreError::Credits(msg),
                404 => CoreError::Model { model: model.to_string(), message: msg },
                _ => CoreError::Model { model: model.to_string(), message: msg },
            });
        }
        let msg = &v["choices"][0]["message"];
        let content = extract_text(&msg["content"]);
        let mut tool_calls = Vec::new();
        if let Some(arr) = msg["tool_calls"].as_array() {
            for tc in arr {
                let id = tc["id"].as_str().unwrap_or("").to_string();
                let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
                let mut arguments = tc["function"]["arguments"]
                    .as_str()
                    .unwrap_or("")
                    .to_string();
                if arguments.trim().is_empty() {
                    arguments = "{}".to_string();
                }
                if !name.is_empty() {
                    tool_calls.push(ToolCall { id, name, arguments });
                }
            }
        }
        let usage = v["usage"].as_object().map(|u| Usage {
            prompt_tokens: u.get("prompt_tokens").and_then(|x| x.as_i64()).unwrap_or(0),
            completion_tokens: u.get("completion_tokens").and_then(|x| x.as_i64()).unwrap_or(0),
            total_tokens: u.get("total_tokens").and_then(|x| x.as_i64()).unwrap_or(0),
        });
        Ok(AssistantTurn {
            content,
            tool_calls,
            finish_reason: v["choices"][0]["finish_reason"]
                .as_str()
                .map(|s| s.to_string()),
            usage,
        })
    }
}

/// Encode a JPEG (raw bytes) as a data-URI usable as an OpenRouter image part.
pub fn jpeg_data_uri(jpeg_bytes: &[u8]) -> String {
    format!("data:image/jpeg;base64,{}", STANDARD.encode(jpeg_bytes))
}
