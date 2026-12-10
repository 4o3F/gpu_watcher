//! Warm mode: the controller side of the protocol spoken with `gpu_watcher_boot`
//! (see docs/warm-mode.md). Messages are newline-delimited JSON objects tagged by `type`.

use serde::{Deserialize, Serialize};

/// The training-side module, written to a private directory placed first on the
/// child's `PYTHONPATH`, so training environments need nothing installed.
pub const BOOT_MODULE_SOURCE: &str = include_str!("../python/gpu_watcher_boot.py");
/// File name under which `BOOT_MODULE_SOURCE` must be written to be importable.
pub const BOOT_MODULE_FILE: &str = "gpu_watcher_boot.py";

/// Environment shared with the training-side module.
pub const ENV_SOCKET: &str = "GPU_WATCHER_SOCKET";
pub const ENV_GENERATION: &str = "GPU_WATCHER_GENERATION";
pub const ENV_PREWARM: &str = "GPU_WATCHER_PREWARM";

/// Sent by a worker process.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum WorkerMessage {
    /// Prewarm finished; the worker is blocked waiting for `Go`.
    Hello {
        generation: String,
        rank: u32,
        local_rank: u32,
        local_world_size: u32,
        pid: u32,
        ready_secs: f64,
    },
    /// Memory is held on every device assigned to this worker.
    Reserved { secs: f64, reserved_bytes: u64 },
    /// The worker is exiting; `kind` decides whether a new generation may help.
    Failed { kind: FailureKind, message: String },
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureKind {
    /// Allocation failed: the GPUs were taken in the meantime. Retry with a new generation.
    Oom,
    /// Other CUDA/driver error during reservation. Retry with a new generation.
    CudaError,
    /// Retrying cannot help (CUDA initialised during prewarm, no torch, bad rank layout).
    Fatal,
}

impl FailureKind {
    pub fn retryable(self) -> bool {
        !matches!(self, Self::Fatal)
    }
}

/// Sent by the watcher.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ControllerMessage {
    /// GPUs selected: make them visible (same list for every worker) and reserve memory.
    Go {
        uuids: Vec<String>,
        reserve_mib: u64,
        small_pool_mib: u64,
        hold_timeout_secs: f64,
    },
    /// Every worker holds its memory: continue into training.
    Run,
    /// This generation is being discarded: exit immediately.
    Abort,
}

impl ControllerMessage {
    /// One protocol line, newline included. The caller must write it in full and flush.
    pub fn to_line(&self) -> String {
        let mut line =
            serde_json::to_string(self).expect("protocol messages always serialize to JSON");
        line.push('\n');
        line
    }
}

impl WorkerMessage {
    /// Parse one received line (with or without its trailing newline).
    pub fn from_line(line: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(line.trim_end_matches(['\n', '\r']))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FIXTURE: &str = include_str!("../tests/fixtures/warm_protocol.jsonl");

    #[test]
    fn shared_fixture_round_trips_through_both_message_directions() {
        let mut worker = 0;
        let mut controller = 0;
        for line in FIXTURE.lines() {
            let value: serde_json::Value = serde_json::from_str(line).unwrap();
            match value["type"].as_str().unwrap() {
                "hello" | "reserved" | "failed" => {
                    let message = WorkerMessage::from_line(line).unwrap();
                    assert_eq!(serde_json::to_value(&message).unwrap(), value);
                    worker += 1;
                }
                _ => {
                    let message: ControllerMessage = serde_json::from_str(line).unwrap();
                    let encoded = message.to_line();
                    assert!(
                        encoded.ends_with('\n') && !encoded[..encoded.len() - 1].contains('\n')
                    );
                    assert_eq!(
                        serde_json::from_str::<serde_json::Value>(&encoded).unwrap(),
                        value
                    );
                    controller += 1;
                }
            }
        }
        assert_eq!((worker, controller), (5, 3));
    }

    #[test]
    fn only_fatal_failures_stop_regeneration() {
        assert!(FailureKind::Oom.retryable());
        assert!(FailureKind::CudaError.retryable());
        assert!(!FailureKind::Fatal.retryable());
    }

    #[test]
    fn rejects_unknown_types_fields_and_failure_kinds() {
        for line in [
            r#"{"type":"bogus"}"#,
            r#"{"type":"reserved","secs":1.0,"reserved_bytes":1,"extra":1}"#,
            r#"{"type":"failed","kind":"maybe","message":""}"#,
            r#"{"type":"hello","generation":"g","rank":-1,"local_rank":0,"local_world_size":1,"pid":1,"ready_secs":0}"#,
            "not json",
        ] {
            assert!(WorkerMessage::from_line(line).is_err(), "accepted: {line}");
        }
        assert!(WorkerMessage::from_line("{\"type\":\"run\"}").is_err());
    }

    #[test]
    fn embedded_module_exposes_the_documented_entry_points_and_environment() {
        for needle in [
            "def acquire(",
            "def main(",
            &format!("\"{ENV_SOCKET}\""),
            &format!("\"{ENV_GENERATION}\""),
            &format!("\"{ENV_PREWARM}\""),
        ] {
            assert!(BOOT_MODULE_SOURCE.contains(needle), "missing {needle}");
        }
    }
}
