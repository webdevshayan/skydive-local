//! Skydive-local has NO settings: zero windows, zero config files, zero keys.
//! Everything is local with sensible defaults; the only tunable is what you
//! type into the bar. This struct only carries the pipeline's fixed knobs.

#[derive(Debug, Clone)]
pub struct Settings {
    pub allow_dangerous: bool,
    pub custom_instructions: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            allow_dangerous: false,
            custom_instructions: String::new(),
        }
    }
}

impl Settings {
    pub fn load() -> Self {
        Self::default()
    }
}
