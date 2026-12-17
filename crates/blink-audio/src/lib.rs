//! Audio pipeline core (platform-agnostic): the 16 ms VAD frame machine and
//! the push-to-talk state machine. Mic capture (cpal) lives in the Windows
//! shell; this crate is the pure, fully-tested brain that consumes PCM
//! frames and emits speech events.

use serde::Serialize;

/// One 16 ms mic frame (e.g. 512 samples @ 32 kHz mono i16).
#[derive(Debug, Clone)]
pub struct AudioFrame {
    pub samples: Vec<i16>,
    pub sample_rate: u32,
}

impl AudioFrame {
    pub fn rms(&self) -> f32 {
        if self.samples.is_empty() {
            return 0.0;
        }
        let sum: f64 = self.samples.iter().map(|s| (*s as f64) * (*s as f64)).sum();
        (sum / self.samples.len() as f64).sqrt() as f32
    }
}

#[derive(Debug, Clone, Serialize, PartialEq)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum VadEvent {
    SpeechStart,
    /// mid-utterance pause long enough to attempt an interim transcription
    UtterancePause { ms: u64 },
    SpeechEnd { ms: u64 },
    StillSilent,
    Speech,
}

#[derive(Debug, Clone)]
pub struct VadConfig {
    /// frame length in ms (spec: 16)
    pub frame_ms: u32,
    /// RMS above this (0..1) = speech; adapted to noise floor
    pub speech_threshold: f32,
    /// consecutive speech frames before SpeechStart fires (~120 ms)
    pub attack_frames: u32,
    /// silence frames after which the utterance ends (~600 ms)
    pub release_frames: u32,
    /// silence frames that mark an utterance-internal pause (~450 ms)
    pub pause_frames: u32,
}

impl Default for VadConfig {
    fn default() -> Self {
        Self {
            frame_ms: 16,
            speech_threshold: 0.02,
            attack_frames: 8,
            release_frames: 38,
            pause_frames: 28,
        }
    }
}

/// Energy VAD with noise-floor adaptation + attack/release smoothing.
pub struct Vad {
    cfg: VadConfig,
    noise_floor: f32,
    speech_run: u32,
    silence_run: u32,
    in_speech: bool,
}

impl Vad {
    pub fn new(cfg: VadConfig) -> Self {
        let noise_floor = cfg.speech_threshold * 0.5;
        Self { cfg, noise_floor, speech_run: 0, silence_run: 0, in_speech: false }
    }

    pub fn in_speech(&self) -> bool {
        self.in_speech
    }

    pub fn process(&mut self, frame: &AudioFrame) -> VadEvent {
        let rms = frame.rms();
        // adapt the noise floor only while silent
        if rms < self.noise_floor {
            self.noise_floor = self.noise_floor * 0.95 + rms * 0.05;
        }
        let threshold = (self.noise_floor * 2.5).max(self.cfg.speech_threshold);
        let is_speech = rms > threshold;

        if is_speech {
            self.speech_run += 1;
            self.silence_run = 0;
            if !self.in_speech && self.speech_run >= self.cfg.attack_frames {
                self.in_speech = true;
                return VadEvent::SpeechStart;
            }
            if self.in_speech {
                VadEvent::Speech
            } else {
                VadEvent::StillSilent
            }
        } else {
            self.speech_run = self.speech_run.saturating_sub(1);
            if self.in_speech {
                self.silence_run += 1;
                if self.silence_run >= self.cfg.release_frames {
                    self.in_speech = false;
                    let ms = (self.silence_run * self.cfg.frame_ms) as u64;
                    self.silence_run = 0;
                    VadEvent::SpeechEnd { ms }
                } else if self.silence_run >= self.cfg.pause_frames {
                    let ms = (self.silence_run * self.cfg.frame_ms) as u64;
                    VadEvent::UtterancePause { ms }
                } else {
                    VadEvent::Speech
                }
            } else {
                VadEvent::StillSilent
            }
        }
    }
}

/// Push-to-talk lifecycle: armed while held, emits capture windows.
#[derive(Debug, Clone, Serialize, PartialEq, Default)]
#[serde(tag = "ptt", rename_all = "snake_case")]
pub enum PttState {
    #[default]
    Idle,
    Capturing,
    Transcribing,
}

#[derive(Debug, Default)]
pub struct PushToTalk {
    pub state: PttState,
}

impl PushToTalk {
    pub fn press(&mut self) -> bool {
        if self.state == PttState::Idle {
            self.state = PttState::Capturing;
            true
        } else {
            false
        }
    }

    /// Release returns the buffered sample count to hand to ASR.
    pub fn release(&mut self, buffered: usize) -> Option<usize> {
        if self.state == PttState::Capturing && buffered > 0 {
            self.state = PttState::Transcribing;
            Some(buffered)
        } else {
            self.state = PttState::Idle;
            None
        }
    }

    pub fn transcribed(&mut self) {
        self.state = PttState::Idle;
    }
}

/// Ring buffer for PCM while capturing (fixed capacity, drops oldest).
pub struct PcmRing {
    buf: Vec<i16>,
    head: usize,
    len: usize,
}

impl PcmRing {
    pub fn new(capacity: usize) -> Self {
        Self { buf: vec![0; capacity], head: 0, len: 0 }
    }

    pub fn push(&mut self, samples: &[i16]) {
        for s in samples {
            self.buf[self.head] = *s;
            self.head = (self.head + 1) % self.buf.len();
            self.len = (self.len + 1).min(self.buf.len());
        }
    }

    pub fn drain(&mut self) -> Vec<i16> {
        let mut out = Vec::with_capacity(self.len);
        let start = (self.head + self.buf.len() - self.len) % self.buf.len();
        for i in 0..self.len {
            out.push(self.buf[(start + i) % self.buf.len()]);
        }
        self.len = 0;
        out
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(rms_level: i16, n: usize) -> AudioFrame {
        AudioFrame { samples: vec![rms_level; n], sample_rate: 32000 }
    }

    #[test]
    fn vad_speech_start_and_end() {
        let mut vad = Vad::new(VadConfig::default());
        // silence
        for _ in 0..50 {
            assert!(matches!(vad.process(&frame(0, 512)), VadEvent::StillSilent));
        }
        // speech attack (~8 frames)
        let mut started = false;
        for _ in 0..20 {
            if matches!(vad.process(&frame(2000, 512)), VadEvent::SpeechStart) {
                started = true;
                break;
            }
        }
        assert!(started, "SpeechStart never fired");
        // hold
        assert!(matches!(vad.process(&frame(2000, 512)), VadEvent::Speech));
        // release (~38 frames of silence)
        let mut ended = None;
        for _ in 0..60 {
            match vad.process(&frame(0, 512)) {
                VadEvent::SpeechEnd { ms } => {
                    ended = Some(ms);
                    break;
                }
                _ => {}
            }
        }
        assert!(ended.is_some(), "SpeechEnd never fired");
        assert!(ended.unwrap() >= 500, "utterance too short: {:?}", ended);
    }

    fn pause_frames_iterations() -> usize {
        // pause_frames..release_frames window of silence frames
        (28..38).count() + 20
    }

    #[test]
    fn vad_emits_utterance_pause_mid_speech() {
        let mut vad = Vad::new(VadConfig::default());
        for _ in 0..20 {
            let _ = vad.process(&frame(2000, 512));
        }
        assert!(vad.in_speech());
        // pause between words: silence shorter than release
        let mut pause_seen = false;
        for _ in 0..pause_frames_iterations() {
            if matches!(vad.process(&frame(0, 512)), VadEvent::UtterancePause { .. }) {
                pause_seen = true;
                break;
            }
        }
        assert!(pause_seen, "no UtterancePause during mid-speech silence");
    }

    #[test]
    fn noise_floor_adapts() {
        let mut vad = Vad::new(VadConfig::default());
        // steady loud noise should NOT become speech forever
        for _ in 0..500 {
            let _ = vad.process(&frame(300, 512));
        }
        let mut speech_after_adapt = false;
        for _ in 0..50 {
            if matches!(vad.process(&frame(300, 512)), VadEvent::SpeechStart) {
                speech_after_adapt = true;
            }
        }
        // after adaptation, same-level noise reads as (near-)silence
        assert!(!speech_after_adapt, "noise floor failed to adapt");
    }

    #[test]
    fn push_to_talk_lifecycle() {
        let mut ptt = PushToTalk::default();
        assert!(ptt.press());
        assert_eq!(ptt.state, PttState::Capturing);
        let mut ring = PcmRing::new(32000);
        ring.push(&vec![100i16; 512]);
        assert_eq!(ptt.release(ring.len()), Some(512));
        assert_eq!(ptt.state, PttState::Transcribing);
        ptt.transcribed();
        assert_eq!(ptt.state, PttState::Idle);
        // release with empty buffer → idle, None
        assert!(ptt.press());
        assert_eq!(ptt.release(0), None);
    }

    #[test]
    fn pcm_ring_wraps_and_drains_in_order() {
        let mut ring = PcmRing::new(8);
        ring.push(&[1, 2, 3, 4, 5, 6]);
        ring.push(&[7, 8, 9, 10]); // wraps, evicts 1,2
        let out = ring.drain();
        assert_eq!(out, vec![3, 4, 5, 6, 7, 8, 9, 10]);
        assert!(ring.is_empty());
        ring.push(&[42]);
        assert_eq!(ring.drain(), vec![42]);
    }

    #[test]
    fn rms_math() {
        let f = AudioFrame { samples: vec![100, -100, 100, -100], sample_rate: 16000 };
        assert!((f.rms() - 100.0).abs() < 1e-3);
        assert_eq!(AudioFrame { samples: vec![], sample_rate: 16000 }.rms(), 0.0);
    }
}
