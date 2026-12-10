//! Shared implementation modules for the GPU Watcher executable.

#[cfg(not(target_os = "linux"))]
compile_error!("GPU Watcher currently supports Linux only");

pub mod cli;
pub mod config;
pub mod gpu;
pub mod logging;
pub mod notifications;
pub mod outcome;
pub mod process;
pub mod wait;
pub mod warm;
