use crate::error::CoreResult;

/// One screenshot frame handed to the model.
#[derive(Debug, Clone)]
pub struct Frame {
    /// base64 JPEG of the (possibly downscaled) screenshot
    pub jpeg_b64: String,
    /// width/height of the downscaled image the model sees
    pub img_w: u32,
    pub img_h: u32,
    /// real screen resolution (physical pixels) the actions map onto
    pub screen_w: u32,
    pub screen_h: u32,
    /// monitor offset on the virtual desktop (physical px)
    pub offset_x: i32,
    pub offset_y: i32,
    /// DPI scale factor (real_css = real_px / scale)
    pub scale: f64,
}

/// Map normalized model coords (0..1000) to real screen pixels.
pub fn normalized_to_real(frame: &Frame, x: i32, y: i32) -> (i32, i32) {
    let nx = (x.clamp(0, 1000) as f64) / 1000.0;
    let ny = (y.clamp(0, 1000) as f64) / 1000.0;
    let rx = frame.offset_x + (nx * frame.screen_w as f64).round() as i32;
    let ry = frame.offset_y + (ny * frame.screen_h as f64).round() as i32;
    (rx, ry)
}

#[async_trait::async_trait]
pub trait ScreenSource: Send + Sync {
    async fn screenshot(&self) -> CoreResult<Frame>;
    async fn cursor(&self) -> (i32, i32);
}

#[async_trait::async_trait]
pub trait ActionSink: Send + Sync {
    async fn click(&self, x: i32, y: i32) -> CoreResult<()>;
    async fn double_click(&self, x: i32, y: i32) -> CoreResult<()>;
    async fn right_click(&self, x: i32, y: i32) -> CoreResult<()>;
    async fn type_text(&self, text: &str) -> CoreResult<()>;
    async fn key_combo(&self, combo: &str) -> CoreResult<()>;
    async fn scroll(&self, direction: &str, amount: i32) -> CoreResult<()>;
    async fn wait_ms(&self, ms: u64) -> CoreResult<()>;
}
