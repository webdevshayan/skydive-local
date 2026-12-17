//! blink-overlay — visual-layer runtime logic (fully pure).
//!
//! - [`orb_physics`]: momentum / friction / bounce model (spec §2)
//! - [`annotation_store`]: primitive lifecycle, fades, task-scoped clears (§4.5)
//! - [`events`]: overlay-domain event contracts (fullscreen pause, §6.6)
//!
//! The native Win32 shell lives in `blink-app/src/shell.rs`; nothing here
//! touches the OS any more, so this crate builds and tests everywhere.

pub mod annotation_store;
pub mod events;
pub mod orb_physics;
