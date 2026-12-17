//! Streaming ASR abstraction.
//!
//! v0.2 design (honest): VAD-segmented utterances from [`blink_audio`] are
//! fed to a [`StreamingAsr`] provider. Interim **partials** are produced by
//! transcribing the buffer at `UtterancePause` boundaries; the **final**
//! transcript arrives at `SpeechEnd`. Cloud provider = any OpenAI-compatible
//! `/v1/audio/transcriptions` endpoint (OpenAI, Groq — both work with BYOK).
//! A local whisper provider plugs in behind the same trait.

use async_trait::async_trait;
use blink_audio::VadEvent;
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum AsrError {
    #[error("asr http error ({status}): {body}")]
    Http { status: u16, body: String },
    #[error("asr network error: {0}")]
    Network(String),
    #[error("asr config error: {0}")]
    Config(String),
}

/// One ASR emission.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum AsrEvent {
    /// interim transcript (may be revised by the final)
    Partial { text: String },
    /// final transcript for the utterance
    Final { text: String },
    Error { message: String },
}

/// A streaming speech-to-text provider.
#[async_trait]
pub trait StreamingAsr: Send + Sync {
    /// Human-readable provider name for the UI.
    fn name(&self) -> &str;
    /// Transcribe one PCM utterance (16-bit mono, `sample_rate` Hz).
    async fn transcribe(&self, pcm: &[i16], sample_rate: u32) -> Result<String, AsrError>;
}

/// Encode 16-bit mono PCM as a WAV container (pure, in-memory).
pub fn pcm_to_wav(pcm: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_len = pcm.len() * 2;
    let mut out = Vec::with_capacity(44 + data_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());
    for s in pcm {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

/// OpenAI-compatible transcription endpoint (OpenAI `whisper-1`,
/// Groq `whisper-large-v3`, any compatible gateway). BYOK only — the key
/// lives in the OS key store, never on disk.
pub struct CloudAsr {
    http: reqwest::Client,
    base_url: String,
    api_key: String,
    model: String,
    /// prompt hint to bias recognition (e.g. app names)
    pub hint: String,
}

#[derive(Deserialize)]
struct TranscriptionResponse {
    text: String,
}

impl CloudAsr {
    pub fn new(base_url: impl Into<String>, api_key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            http: reqwest::Client::new(),
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key: api_key.into(),
            model: model.into(),
            hint: String::new(),
        }
    }

    pub fn openai(api_key: impl Into<String>) -> Self {
        Self::new("https://api.openai.com/v1", api_key, "whisper-1")
    }

    pub fn groq(api_key: impl Into<String>) -> Self {
        Self::new("https://api.groq.com/openai/v1", api_key, "whisper-large-v3")
    }
}

#[async_trait]
impl StreamingAsr for CloudAsr {
    fn name(&self) -> &str {
        "cloud"
    }

    async fn transcribe(&self, pcm: &[i16], sample_rate: u32) -> Result<String, AsrError> {
        if pcm.is_empty() {
            return Ok(String::new());
        }
        let wav = pcm_to_wav(pcm, sample_rate);
        let part = reqwest::multipart::Part::bytes(wav)
            .file_name("audio.wav")
            .mime_str("audio/wav")
            .map_err(|e| AsrError::Network(e.to_string()))?;
        let mut form = reqwest::multipart::Form::new()
            .part("file", part)
            .text("model", self.model.clone())
            .text("response_format", "json");
        if !self.hint.is_empty() {
            form = form.text("prompt", self.hint.clone());
        }
        let url = format!("{}/audio/transcriptions", self.base_url);
        let resp = self
            .http
            .post(url)
            .bearer_auth(&self.api_key)
            .multipart(form)
            .send()
            .await
            .map_err(|e| AsrError::Network(e.to_string()))?;
        let status = resp.status().as_u16();
        let body = resp.text().await.map_err(|e| AsrError::Network(e.to_string()))?;
        if status == 200 {
            let parsed: TranscriptionResponse = serde_json::from_str(&body)
                .map_err(|e| AsrError::Config(format!("bad transcription payload: {e}")))?;
            Ok(parsed.text.trim().to_string())
        } else {
            Err(AsrError::Http { status, body })
        }
    }
}

/// The segmentation driver: consumes VAD events + keeps the utterance
/// buffer, emits partial/final ASR events. Pure logic, provider-agnostic.
pub struct Segmenter {
    pub buffer: Vec<i16>,
    sample_rate: u32,
    partials_emitted: usize,
}

impl Segmenter {
    pub fn new(sample_rate: u32) -> Self {
        Self { buffer: Vec::new(), sample_rate, partials_emitted: 0 }
    }

    pub fn on_vad<F>(&mut self, ev: VadEvent, frame: &[i16], transcribe: F) -> Vec<AsrEvent>
    where
        F: FnOnce(&[i16], u32) -> Result<String, AsrError>,
    {
        let mut out = Vec::new();
        match ev {
            VadEvent::SpeechStart => {
                self.buffer.clear();
                self.partials_emitted = 0;
                self.buffer.extend_from_slice(frame);
            }
            VadEvent::Speech => self.buffer.extend_from_slice(frame),
            VadEvent::UtterancePause { .. } => {
                self.buffer.extend_from_slice(frame);
                // interim partial: transcribe what we have so far
                if self.buffer.len() > self.sample_rate as usize / 4 {
                    match transcribe(&self.buffer, self.sample_rate) {
                        Ok(text) if !text.trim().is_empty() => {
                            self.partials_emitted += 1;
                            out.push(AsrEvent::Partial { text });
                        }
                        Ok(_) => {}
                        Err(e) => out.push(AsrEvent::Error { message: e.to_string() }),
                    }
                }
            }
            VadEvent::SpeechEnd { .. } => {
                self.buffer.extend_from_slice(frame);
                let pcm = std::mem::take(&mut self.buffer);
                if pcm.len() > self.sample_rate as usize / 8 {
                    match transcribe(&pcm, self.sample_rate) {
                        Ok(text) if !text.trim().is_empty() => {
                            out.push(AsrEvent::Final { text });
                        }
                        // pause-partials already carried the words; don't duplicate
                        Ok(_) if self.partials_emitted > 0 => {}
                        Ok(_) => {}
                        Err(e) => out.push(AsrEvent::Error { message: e.to_string() }),
                    }
                }
                self.partials_emitted = 0;
            }
            VadEvent::StillSilent => {}
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use blink_audio::{Vad, VadConfig};

    fn mock_transcribe(pcm: &[i16], _rate: u32) -> Result<String, AsrError> {
        // deterministic "recognition" for tests: one word per 3200 samples
        let words = ["open", "notion"];
        let n = (pcm.len() / 3200).min(words.len());
        if n == 0 {
            return Ok(String::new());
        }
        Ok(words[..n].join(" "))
    }

    #[test]
    fn wav_header_is_valid() {
        let pcm: Vec<i16> = vec![100, -100, 200, -200];
        let wav = pcm_to_wav(&pcm, 16000);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 8);
        assert_eq!(wav.len(), 44 + 8);
    }

    #[test]
    fn segmenter_partial_then_final() {
        let mut vad = Vad::new(VadConfig::default());
        let mut seg = Segmenter::new(16000);
        let loud: Vec<i16> = vec![3000; 1600]; // 100 ms @ 16k
        let silence: Vec<i16> = vec![0; 1600];
        let mut events = Vec::new();
        // speak ~1.5 s
        for _ in 0..15 {
            let f = blink_audio::AudioFrame { samples: loud.clone(), sample_rate: 16000 };
            let ev = vad.process(&f);
            events.extend(seg.on_vad(ev, &f.samples, mock_transcribe));
        }
        // pause > 450 ms → partial expected
        let mut got_partial = false;
        for _ in 0..40 {
            let f = blink_audio::AudioFrame { samples: silence.clone(), sample_rate: 16000 };
            let ev = vad.process(&f);
            let out = seg.on_vad(ev, &f.samples, mock_transcribe);
            got_partial |= out.iter().any(|e| matches!(e, AsrEvent::Partial { .. }));
            events.extend(out);
            if got_partial {
                break;
            }
        }
        assert!(got_partial, "no partial emitted at utterance pause");
        // speak again then stop
        for _ in 0..15 {
            let f = blink_audio::AudioFrame { samples: loud.clone(), sample_rate: 16000 };
            let ev = vad.process(&f);
            events.extend(seg.on_vad(ev, &f.samples, mock_transcribe));
        }
        for _ in 0..60 {
            let f = blink_audio::AudioFrame { samples: silence.clone(), sample_rate: 16000 };
            let ev = vad.process(&f);
            let out = seg.on_vad(ev, &f.samples, mock_transcribe);
            let fin = out.iter().any(|e| matches!(e, AsrEvent::Final { .. }));
            events.extend(out);
            if fin {
                return;
            }
        }
        panic!("no final emitted at speech end");
    }

    #[test]
    fn empty_audio_is_empty_transcript() {
        let asr = CloudAsr::openai("sk-test");
        // no network call: empty pcm short-circuits
        let rt = tokio::runtime::Builder::new_current_thread().build().unwrap();
        let out = rt.block_on(asr.transcribe(&[], 16000)).unwrap();
        assert!(out.is_empty());
    }
}
