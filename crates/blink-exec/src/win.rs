//! Real Windows automation backend: xcap capture, enigo raw input,
//! UI Automation (COM) for the tool tier, Windows.Media.Ocr for the OCR
//! tier. Compiled only on Windows; the ladder logic above is exercised by
//! mocks everywhere so behaviour is identical on every OS.

use crate::{AutomationBackend, ExecError, ExecResult, Region};
use std::sync::Mutex;

/// Injected VLM grounding (shell wires this to the planner's vision path).
pub type GroundFn = dyn Fn(&str, &str) -> ExecResult<(i32, i32)> + Send + Sync;

pub struct WinBackend {
    pub ground: Box<GroundFn>,
    /// lazily initialized UIA COM object (MTA thread unsafe to cache across
    /// threads → keep per-call init cheap instead)
    ocr: Mutex<Option<()>>,
}

impl WinBackend {
    pub fn new(ground: Box<GroundFn>) -> Self {
        Self { ground, ocr: Mutex::new(None) }
    }
}

// ---------------- capture helpers ----------------

fn capture_rgba() -> ExecResult<image::RgbaImage> {
    let monitors = xcap::Monitor::all().map_err(|e| ExecError::Backend(e.to_string()))?;
    let mon = monitors.into_iter().next().ok_or_else(|| ExecError::Backend("no monitor".into()))?;
    let img = mon.capture_image().map_err(|e| ExecError::Backend(e.to_string()))?;
    Ok(img)
}

fn fingerprint_of(img: &image::RgbaImage) -> u64 {
    // 32x18 grayscale downsample + FNV-1a
    let (w, h) = (32usize, 18usize);
    let (iw, ih) = (img.width() as usize, img.height() as usize);
    let mut hash: u64 = 0xcbf29ce484222325;
    for y in 0..h {
        for x in 0..w {
            let sx = x * iw / w;
            let sy = y * ih / h;
            let p = img.get_pixel(sx as u32, sy as u32);
            let gray = ((p[0] as u32 + p[1] as u32 + p[2] as u32) / 3) as u8;
            hash ^= gray as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
    }
    hash
}

fn to_jpeg_b64(img: &image::RgbaImage, max_w: u32) -> ExecResult<String> {
    let scale = if img.width() > max_w { max_w as f32 / img.width() as f32 } else { 1.0 };
    let resized = if scale < 1.0 {
        image::imageops::resize(img, (img.width() as f32 * scale) as u32, (img.height() as f32 * scale) as u32, image::imageops::FilterType::Triangle)
    } else {
        img.clone()
    };
    let mut out = std::io::Cursor::new(Vec::new());
    let _ = image::DynamicImage::ImageRgba8(resized).write_to(&mut out, image::ImageFormat::Jpeg);
    Ok(crate::jpeg_to_b64(&out.into_inner()))
}

fn start_command(arg: &str) -> ExecResult<()> {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    std::process::Command::new("cmd")
        .args(["/C", "start", "", arg])
        .creation_flags(CREATE_NO_WINDOW)
        .spawn()
        .map_err(|e| ExecError::Backend(format!("start {arg}: {e}")))?;
    Ok(())
}

// ---------------- UIA (COM) ----------------

mod uia {
    use std::mem::ManuallyDrop;
    use windows::core::{BSTR, ComInterface};
    use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_MULTITHREADED};
    use windows::Win32::System::Variant::{VARIANT, VARIANT_0, VARIANT_0_0, VARIANT_0_0_0, VT_BSTR};
    use windows::Win32::UI::Accessibility::{
        CUIAutomation, IUIAutomation, IUIAutomationElement, PropertyConditionFlags,
        PropertyConditionFlags_IgnoreCase, ScrollAmount_NoAmount, ScrollAmount_SmallDecrement,
        ScrollAmount_SmallIncrement, TreeScope_Descendants, UIA_InvokePatternId, UIA_NamePropertyId,
        UIA_ScrollPatternId, UIA_TogglePatternId, UIA_ValuePatternId, IUIAutomationInvokePattern,
        IUIAutomationScrollPattern, IUIAutomationTogglePattern, IUIAutomationValuePattern,
    };

    pub struct UiaSession {
        auto: IUIAutomation,
    }

    /// A VT_BSTR VARIANT. Ownership note: VARIANT is not Copy-safe to drop
    /// here (ManuallyDrop BSTR) — each call leaks one small BSTR, acceptable
    /// for per-action frequency.
    fn bstr_variant(name: &str) -> VARIANT {
        let mut v = VARIANT::default();
        v.Anonymous.Anonymous = ManuallyDrop::new(VARIANT_0_0 {
            vt: VT_BSTR,
            wReserved1: 0,
            wReserved2: 0,
            wReserved3: 0,
            Anonymous: VARIANT_0_0_0 { bstrVal: ManuallyDrop::new(BSTR::from(name)) },
        });
        v
    }

    impl UiaSession {
        pub fn new() -> Result<Self, String> {
            unsafe {
                CoInitializeEx(None, COINIT_MULTITHREADED).map_err(|e| format!("CoInitializeEx: {e}"))?;
                let auto: IUIAutomation = CoCreateInstance(&CUIAutomation, None, CLSCTX_INPROC_SERVER)
                    .map_err(|e| format!("CUIAutomation: {e}"))?;
                Ok(Self { auto })
            }
        }

        /// Case-insensitive name search over the whole UIA tree.
        fn find_by_name(&self, name: &str) -> Result<IUIAutomationElement, String> {
            unsafe {
                let cond = self
                    .auto
                    .CreatePropertyConditionEx(
                        UIA_NamePropertyId,
                        bstr_variant(name),
                        PropertyConditionFlags_IgnoreCase,
                    )
                    .map_err(|e| format!("condition: {e}"))?;
                let root = self.auto.GetRootElement().map_err(|e| format!("root: {e}"))?;
                root.FindFirst(TreeScope_Descendants, &cond)
                    .map_err(|_| format!("element \u{201c}{name}\u{201d} not found"))
            }
        }

        pub fn invoke(&self, name: &str) -> Result<(), String> {
            unsafe {
                let el = self.find_by_name(name)?;
                let unk = el.GetCurrentPattern(UIA_InvokePatternId).map_err(|e| e.to_string())?;
                let pattern: IUIAutomationInvokePattern = unk.cast().map_err(|_| "no invoke pattern".to_string())?;
                pattern.Invoke().map_err(|e| e.to_string())
            }
        }

        pub fn toggle(&self, name: &str) -> Result<(), String> {
            unsafe {
                let el = self.find_by_name(name)?;
                let unk = el.GetCurrentPattern(UIA_TogglePatternId).map_err(|e| e.to_string())?;
                let pattern: IUIAutomationTogglePattern = unk.cast().map_err(|_| "no toggle pattern".to_string())?;
                pattern.Toggle().map_err(|e| e.to_string())
            }
        }

        pub fn set_value(&self, name: &str, value: &str) -> Result<(), String> {
            unsafe {
                let el = self.find_by_name(name)?;
                let unk = el.GetCurrentPattern(UIA_ValuePatternId).map_err(|e| e.to_string())?;
                let pattern: IUIAutomationValuePattern = unk.cast().map_err(|_| "no value pattern".to_string())?;
                pattern.SetValue(&BSTR::from(value)).map_err(|e| e.to_string())
            }
        }

        pub fn scroll(&self, name: &str, direction: &str, amount: i32) -> Result<(), String> {
            unsafe {
                let el = if name.is_empty() {
                    self.auto.GetFocusedElement().map_err(|e| e.to_string())?
                } else {
                    self.find_by_name(name)?
                };
                let unk = el.GetCurrentPattern(UIA_ScrollPatternId).map_err(|e| e.to_string())?;
                let pattern: IUIAutomationScrollPattern = unk.cast().map_err(|_| "no scroll pattern".to_string())?;
                let step = if direction.eq_ignore_ascii_case("up") {
                    ScrollAmount_SmallDecrement
                } else {
                    ScrollAmount_SmallIncrement
                };
                for _ in 0..amount.max(1) {
                    pattern.Scroll(ScrollAmount_NoAmount, step).map_err(|e| e.to_string())?;
                }
                Ok(())
            }
        }
    }
}

// ---------------- OCR (WinRT) ----------------

mod ocr_engine {
    use crate::Region;
    use windows::Graphics::Imaging::BitmapDecoder;
    use windows::Media::Ocr::OcrEngine;
    use windows::Storage::Streams::{DataWriter, InMemoryRandomAccessStream};

    /// Find `query` on screen. Returns the matched line's rect in bitmap px.
    pub fn find_text(bgra: &[u8], width: i32, height: i32, query: &str) -> Result<Option<Region>, String> {
        unsafe {
            let engine = OcrEngine::TryCreateFromUserProfileLanguages()
                .map_err(|_| "OCR engine unavailable (install a Windows language pack)")?;
            let stream = InMemoryRandomAccessStream::new().map_err(|e| e.to_string())?;
            let writer = DataWriter::CreateDataWriter(&stream).map_err(|e| e.to_string())?;
            writer.WriteBytes(bgra).map_err(|e| e.to_string())?;
            writer.StoreAsync().map_err(|e| e.to_string())?.get().map_err(|e| e.to_string())?;
            writer.FlushAsync().map_err(|e| e.to_string())?.get().map_err(|e| e.to_string())?;
            let decoder = BitmapDecoder::CreateAsync(&stream).map_err(|e| e.to_string())?.get().map_err(|e| e.to_string())?;
            let bitmap = decoder.GetSoftwareBitmapAsync().map_err(|e| e.to_string())?.get().map_err(|e| e.to_string())?;
            let result = engine.RecognizeAsync(&bitmap).map_err(|e| e.to_string())?.get().map_err(|e| e.to_string())?;
            let q = query.to_lowercase();
            let lines = result.Lines().map_err(|e| e.to_string())?;
            for i in 0..lines.Size().map_err(|e| e.to_string())? {
                let line = lines.GetAt(i).map_err(|e| e.to_string())?;
                let text = line.Text().map_err(|e| e.to_string())?.to_string();
                if text.to_lowercase().contains(&q) {
                    let words = line.Words().map_err(|e| e.to_string())?;
                    let mut min_x = f32::MAX;
                    let mut min_y = f32::MAX;
                    let mut max_x = f32::MIN;
                    let mut max_y = f32::MIN;
                    for w in 0..words.Size().map_err(|e| e.to_string())? {
                        let word = words.GetAt(w).map_err(|e| e.to_string())?;
                        let r = word.BoundingRect().map_err(|e| e.to_string())?;
                        min_x = min_x.min(r.X);
                        min_y = min_y.min(r.Y);
                        max_x = max_x.max(r.X + r.Width);
                        max_y = max_y.max(r.Y + r.Height);
                    }
                    if min_x != f32::MAX {
                        return Ok(Some(Region { x: min_x as i32, y: min_y as i32, w: (max_x - min_x) as i32, h: (max_y - min_y) as i32 }));
                    }
                }
            }
            let _ = (width, height);
            Ok(None)
        }
    }
}

impl AutomationBackend for WinBackend {
    fn screen_jpeg_b64(&self, max_w: u32) -> ExecResult<String> {
        let img = capture_rgba()?;
        to_jpeg_b64(&img, max_w)
    }

    fn screen_fingerprint(&self) -> ExecResult<u64> {
        let img = capture_rgba()?;
        Ok(fingerprint_of(&img))
    }

    fn uia_invoke(&self, target: &str) -> ExecResult<bool> {
        Ok(uia::UiaSession::new().and_then(|s| s.invoke(target)).is_ok())
    }

    fn uia_toggle(&self, target: &str) -> ExecResult<bool> {
        Ok(uia::UiaSession::new().and_then(|s| s.toggle(target)).is_ok())
    }

    fn uia_set_value(&self, target: &str, value: &str) -> ExecResult<bool> {
        Ok(uia::UiaSession::new().and_then(|s| s.set_value(target, value)).is_ok())
    }

    fn uia_scroll(&self, target: &str, direction: &str, amount: i32) -> ExecResult<bool> {
        Ok(uia::UiaSession::new().and_then(|s| s.scroll(target, direction, amount)).is_ok())
    }

    fn ocr_find(&self, text: &str) -> ExecResult<Option<Region>> {
        let img = capture_rgba()?;
        let (w, h) = (img.width() as i32, img.height() as i32);
        // RgbaImage → BGRA bytes for Windows Imaging
        let mut bgra = img.into_raw();
        for px in bgra.chunks_exact_mut(4) {
            px.swap(0, 2);
        }
        ocr_engine::find_text(&bgra, w, h, text).map_err(ExecError::Backend)
    }

    fn vlm_ground(&self, description: &str, screen_b64: &str) -> ExecResult<(i32, i32)> {
        (self.ground)(description, screen_b64)
    }

    fn raw_click(&self, x: i32, y: i32) -> ExecResult<()> {
        use enigo::{Coordinate, Direction, Enigo, Mouse, Settings};
        let mut en = Enigo::new(&Settings::default()).map_err(|e| ExecError::Input(e.to_string()))?;
        en.move_mouse(x, y, Coordinate::Abs).map_err(|e| ExecError::Input(e.to_string()))?;
        en.button(enigo::Button::Left, Direction::Click).map_err(|e| ExecError::Input(e.to_string()))
    }

    fn raw_double_click(&self, x: i32, y: i32) -> ExecResult<()> {
        use enigo::{Coordinate, Direction, Enigo, Mouse, Settings};
        let mut en = Enigo::new(&Settings::default()).map_err(|e| ExecError::Input(e.to_string()))?;
        en.move_mouse(x, y, Coordinate::Abs).map_err(|e| ExecError::Input(e.to_string()))?;
        for _ in 0..2 {
            en.button(enigo::Button::Left, Direction::Click).map_err(|e| ExecError::Input(e.to_string()))?;
        }
        Ok(())
    }

    fn raw_type(&self, text: &str) -> ExecResult<()> {
        use enigo::{Enigo, Keyboard, Settings};
        let mut en = Enigo::new(&Settings::default()).map_err(|e| ExecError::Input(e.to_string()))?;
        en.text(text).map_err(|e| ExecError::Input(e.to_string()))
    }

    fn raw_key(&self, combo: &str) -> ExecResult<()> {
        use enigo::{Enigo, Keyboard, Settings};
        let mut en = Enigo::new(&Settings::default()).map_err(|e| ExecError::Input(e.to_string()))?;
        for token in combo.split('+') {
            let key = agent_core_style_key(token);
            en.key(key, enigo::Direction::Press).map_err(|e| ExecError::Input(e.to_string()))?;
        }
        for token in combo.split('+').rev() {
            let key = agent_core_style_key(token);
            en.key(key, enigo::Direction::Release).map_err(|e| ExecError::Input(e.to_string()))?;
        }
        Ok(())
    }

    fn raw_scroll(&self, direction: &str, amount: i32) -> ExecResult<()> {
        use enigo::{Axis, Enigo, Mouse, Settings};
        let mut en = Enigo::new(&Settings::default()).map_err(|e| ExecError::Input(e.to_string()))?;
        let clicks = amount.max(1);
        if direction.eq_ignore_ascii_case("up") {
            en.scroll(-clicks, Axis::Vertical).map_err(|e| ExecError::Input(e.to_string()))?;
        } else {
            en.scroll(clicks, Axis::Vertical).map_err(|e| ExecError::Input(e.to_string()))?;
        }
        Ok(())
    }

    fn launch_app(&self, app: &str) -> ExecResult<()> {
        start_command(app)
    }

    fn focus_window(&self, title: &str) -> ExecResult<bool> {
        use windows::Win32::Foundation::{BOOL, HWND, LPARAM};
        use windows::Win32::UI::WindowsAndMessaging::{
            EnumWindows, GetForegroundWindow, GetWindowTextW, IsIconic, IsWindowVisible,
            SetForegroundWindow, ShowWindow, SW_RESTORE,
        };
        let want = title.to_lowercase();
        let mut found: Option<isize> = None;
        unsafe extern "system" fn cb(hwnd: HWND, lparam: LPARAM) -> BOOL {
            let (want, found) = unsafe { &mut (*(lparam.0 as *mut (*const String, *mut Option<isize>))) };
            let mut buf = [0u16; 512];
            let n = unsafe { GetWindowTextW(hwnd, &mut buf) };
            let text = String::from_utf16_lossy(&buf[..n as usize]).to_lowercase();
            if unsafe { IsWindowVisible(hwnd) }.as_bool() && text.contains(unsafe { &*(*want) }) {
                unsafe { **found = Some(hwnd.0 as isize) };
                BOOL(0)
            } else {
                BOOL(1)
            }
        }
        let payload = (&want as *const String, &mut found as *mut Option<isize>);
        unsafe {
            let _ = EnumWindows(Some(cb), LPARAM(&payload as *const _ as isize));
            if let Some(h) = found {
                let hwnd = HWND(h);
                if IsIconic(hwnd).as_bool() {
                    let _ = ShowWindow(hwnd, SW_RESTORE);
                }
                let _ = SetForegroundWindow(hwnd);
                let now = GetForegroundWindow();
                return Ok(now.0 as isize == h);
            }
        }
        Ok(false)
    }

    fn foreground_title(&self) -> ExecResult<Option<String>> {
        use windows::Win32::UI::WindowsAndMessaging::{GetForegroundWindow, GetWindowTextW};
        unsafe {
            let hwnd = GetForegroundWindow();
            if hwnd.0 == 0 {
                return Ok(None);
            }
            let mut buf = [0u16; 512];
            let n = GetWindowTextW(hwnd, &mut buf);
            if n == 0 {
                return Ok(None);
            }
            Ok(Some(String::from_utf16_lossy(&buf[..n as usize])))
        }
    }

    fn open_url(&self, url: &str) -> ExecResult<()> {
        start_command(url)
    }
}

fn agent_core_style_key(token: &str) -> enigo::Key {
    use enigo::Key;
    match token.to_lowercase().as_str() {
        "ctrl" | "control" => Key::Control,
        "alt" => Key::Alt,
        "shift" => Key::Shift,
        "win" | "meta" | "cmd" => Key::Meta,
        "enter" | "return" => Key::Return,
        "tab" => Key::Tab,
        "esc" | "escape" => Key::Escape,
        "space" => Key::Space,
        "backspace" => Key::Backspace,
        "delete" | "del" => Key::Delete,
        "home" => Key::Home,
        "end" => Key::End,
        "pageup" => Key::PageUp,
        "pagedown" => Key::PageDown,
        "up" => Key::UpArrow,
        "down" => Key::DownArrow,
        "left" => Key::LeftArrow,
        "right" => Key::RightArrow,
        t if t.len() == 1 => Key::Unicode(t.chars().next().unwrap()),
        _ => Key::Unicode(token.chars().next().unwrap_or(' ')),
    }
}
