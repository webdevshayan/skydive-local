//! Boot diagnostics: startup log + crash surfacing.
//!
//! The shipped exes used to die silently (a blocking watcher in `setup`,
//! missing WebView2, any panic — all invisible with `windows_subsystem =
//! "windows"`). This module makes every startup stage append to
//! `%APPDATA%\skydive\skydive-log.txt` and turns panics / fatal errors into a
//! native Windows message box, so a broken launch is always visible and
//! always diagnosable — locally and in CI.

use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::OnceLock;

static LOG_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

/// Log file lives next to settings.json: `%APPDATA%\skydive\skydive-log.txt`.
pub fn log_path() -> PathBuf {
    let dir = std::env::var("APPDATA")
        .map(|d| PathBuf::from(d).join("skydive"))
        .unwrap_or_else(|_| std::env::temp_dir().join("skydive"));
    let _ = std::fs::create_dir_all(&dir);
    dir.join("skydive-log.txt")
}

/// Append one timestamped line. Never panics — logging must not kill the app.
pub fn log(msg: &str) {
    let lock = LOG_LOCK.get_or_init(|| Mutex::new(()));
    let _guard = lock.lock().unwrap();
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let line = format!("[{ts}] {msg}\n");
    let _ = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_path())
        .and_then(|mut f| std::io::Write::write_all(&mut f, line.as_bytes()));
}

/// Native error dialog on Windows (blocking, so the user actually sees it);
/// stderr elsewhere.
#[cfg(windows)]
pub fn alert(title: &str, text: &str) {
    use windows_sys::Win32::UI::WindowsAndMessaging::{MessageBoxW, MB_ICONERROR, MB_SETFOREGROUND, MB_TOPMOST};
    let wide = |s: &str| -> Vec<u16> { s.encode_utf16().chain(std::iter::once(0)).collect() };
    let t = wide(title);
    let b = wide(text);
    unsafe {
        MessageBoxW(
            std::ptr::null_mut(),
            b.as_ptr(),
            t.as_ptr(),
            MB_ICONERROR | MB_SETFOREGROUND | MB_TOPMOST,
        );
    }
}

#[cfg(not(windows))]
pub fn alert(title: &str, text: &str) {
    eprintln!("{title}: {text}");
}

/// Install the panic hook and write the first boot line. Every panic from
/// now on is logged AND shown in a native dialog instead of vanishing.
pub fn init() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        let msg = format!("panic: {info}");
        log(&msg);
        alert(
            "Skydive error",
            &format!(
                "Skydive hit an error and must close.\n\n{msg}\n\nFull log:\n{}",
                log_path().display()
            ),
        );
        default_hook(info);
    }));
    log("boot: starting");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_writes_and_survives_bad_paths() {
        log("test line"); // must not panic even if the dir is odd
        let path = log_path();
        if path.exists() {
            let content = std::fs::read_to_string(&path).unwrap_or_default();
            assert!(content.contains("] test line"), "timestamped line appended");
        }
    }

    #[test]
    fn alert_never_panics_off_windows() {
        alert("t", "b"); // eprintln on linux — trivially must not panic
    }
}
