//! Warm mode: the controller side of the protocol spoken with `gpu_watcher_boot`
//! (see docs/warm-mode.md). Messages are newline-delimited JSON objects tagged by `type`.

use std::{
    collections::HashSet,
    ffi::OsString,
    fs, io,
    os::unix::fs::DirBuilderExt,
    path::{Path, PathBuf},
    sync::Arc,
    time::Duration,
};

use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::{UnixListener, UnixStream},
    sync::mpsc,
    time::{Instant, timeout_at},
};

use crate::{
    config::{GpuConfig, WarmConfig, WatchConfig},
    gpu::{GpuError, GpuSnapshot, GpuSource},
    outcome::RunOutcome,
    wait::{WaitResult, wait_for_gpus},
};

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

/// Longest protocol line accepted from a worker; anything longer is a protocol error.
const MAX_LINE: u64 = 64 * 1024;
/// Linux `sun_path` holds 108 bytes including the terminating NUL.
const MAX_SOCKET_PATH: usize = 107;

/// What one generation's coordinator reports to the process supervisor. Exactly
/// one event is sent per generation.
#[derive(Debug)]
pub enum ControlEvent {
    /// Every worker holds its memory and has been told to run.
    Granted { gpus: Vec<GpuSnapshot> },
    /// This generation cannot proceed, but a fresh one may (GPUs taken meanwhile).
    Retry { reason: String },
    /// Stop with this outcome. `notice` is a static, notification-safe reason for faults.
    Stop {
        outcome: RunOutcome,
        notice: Option<&'static str>,
        detail: String,
    },
}

impl ControlEvent {
    fn tool_error(notice: &'static str, detail: impl Into<String>) -> Self {
        Self::Stop {
            outcome: RunOutcome::ToolError,
            notice: Some(notice),
            detail: detail.into(),
        }
    }
}

/// Private 0700 directory holding the control socket and the boot module. Removed on drop.
struct PrivateDir(PathBuf);

impl PrivateDir {
    fn create() -> io::Result<Self> {
        let path =
            std::env::temp_dir().join(format!("gpu-watcher-{}", uuid::Uuid::new_v4().simple()));
        fs::DirBuilder::new().mode(0o700).create(&path)?;
        Ok(Self(path))
    }
}

impl Drop for PrivateDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Coordinates warm-mode generations: check-in, GPU selection, reservation and release.
pub struct Coordinator<Init> {
    dir: PrivateDir,
    socket: PathBuf,
    listener: UnixListener,
    warm: WarmSettings,
    gpu: GpuConfig,
    poll_interval: Duration,
    /// End of the whole pre-run phase (`watch.timeout_secs`), across all generations.
    deadline: Option<Instant>,
    source: Init,
}

#[derive(Clone, Debug)]
struct WarmSettings {
    reserve_mib: u64,
    small_pool_mib: u64,
    prewarm: String,
    checkin_timeout: Duration,
    hold_timeout: Duration,
}

struct Worker {
    stream: BufReader<UnixStream>,
    rank: u32,
    local_rank: u32,
    pid: u32,
}

enum Received {
    Message(WorkerMessage),
    Closed,
    TimedOut,
    Invalid(String),
}

impl<S, Init> Coordinator<Init>
where
    S: GpuSource,
    Init: Fn() -> Result<S, GpuError> + Clone + Send + Sync + 'static,
{
    /// Must be called inside a Tokio runtime. `watch.timeout` starts counting now.
    pub fn new(
        warm: &WarmConfig,
        gpu: GpuConfig,
        watch: &WatchConfig,
        source: Init,
    ) -> io::Result<Self> {
        let deadline = watch
            .timeout
            .map(|timeout| Instant::now().checked_add(timeout))
            .map(|deadline| deadline.ok_or_else(|| io::Error::other("wait timeout overflows")))
            .transpose()?;
        let dir = PrivateDir::create()?;
        let socket = dir.0.join("control.sock");
        if socket.as_os_str().len() > MAX_SOCKET_PATH {
            return Err(io::Error::other(
                "temporary directory path is too long for a Unix socket; set a shorter TMPDIR",
            ));
        }
        fs::write(dir.0.join(BOOT_MODULE_FILE), BOOT_MODULE_SOURCE)?;
        let listener = UnixListener::bind(&socket)?;
        Ok(Self {
            dir,
            socket,
            listener,
            warm: WarmSettings {
                reserve_mib: warm.reserve_memory_mib,
                small_pool_mib: warm.small_pool_mib,
                prewarm: warm.prewarm_modules.join(","),
                checkin_timeout: warm.checkin_timeout,
                hold_timeout: warm.hold_timeout,
            },
            gpu,
            poll_interval: watch.poll_interval,
            deadline,
            source,
        })
    }

    /// Directory to prepend to the child's `PYTHONPATH`.
    pub fn module_dir(&self) -> &Path {
        &self.dir.0
    }

    /// Delay between an aborted generation and the next one.
    pub fn backoff(&self) -> Duration {
        self.poll_interval
    }

    /// Environment for a generation's process tree. GPUs stay hidden until `Go`.
    pub fn environment(&self, generation: &str) -> Vec<(&'static str, OsString)> {
        let inherited = std::env::var_os("PYTHONPATH").filter(|value| !value.is_empty());
        let python_path = std::env::join_paths(
            std::iter::once(self.module_dir().as_os_str().to_owned()).chain(
                inherited
                    .iter()
                    .flat_map(|value| std::env::split_paths(value).map(PathBuf::into_os_string)),
            ),
        )
        .unwrap_or_else(|_| self.module_dir().as_os_str().to_owned());
        vec![
            ("CUDA_VISIBLE_DEVICES", OsString::new()),
            ("PYTHONPATH", python_path),
            (ENV_SOCKET, self.socket.clone().into_os_string()),
            (ENV_GENERATION, generation.into()),
            (ENV_PREWARM, self.warm.prewarm.clone().into()),
        ]
    }

    /// Drive one generation and report its single `ControlEvent`. After a grant the
    /// task keeps answering late check-ins (elastic restarts) until it is aborted.
    pub async fn run_generation(
        self: Arc<Self>,
        generation: String,
        events: mpsc::Sender<ControlEvent>,
    ) {
        match self.negotiate(&generation).await {
            Ok(gpus) => {
                let uuids = gpus
                    .iter()
                    .map(|gpu| gpu.device.uuid.clone())
                    .collect::<Vec<_>>();
                if events.send(ControlEvent::Granted { gpus }).await.is_ok() {
                    self.serve_late(&generation, &uuids).await;
                }
            }
            Err(event) => {
                let _ = events.send(event).await;
            }
        }
    }

    async fn negotiate(&self, generation: &str) -> Result<Vec<GpuSnapshot>, ControlEvent> {
        let mut workers = self.check_in(generation).await?;
        tracing::info!(
            event = "warm_checked_in",
            workers = workers.len(),
            "all {} warm worker(s) checked in; waiting for GPUs",
            workers.len()
        );
        let gpus = self.wait_for_selection().await?;
        let uuids = gpus
            .iter()
            .map(|gpu| gpu.device.uuid.clone())
            .collect::<Vec<_>>();
        for gpu in &gpus {
            tracing::info!(event = "gpu_selected", gpu_index = gpu.device.index, gpu_uuid = %gpu.device.uuid,
                free_memory_bytes = gpu.metrics.free_memory_bytes, utilization_percent = gpu.metrics.utilization_percent,
                "selected GPU {} ({}) for warm reservation", gpu.device.index, gpu.device.uuid);
        }
        let go = ControllerMessage::Go {
            uuids,
            reserve_mib: self.warm.reserve_mib,
            small_pool_mib: self.warm.small_pool_mib,
            hold_timeout_secs: self.warm.hold_timeout.as_secs_f64(),
        };
        let deadline = Instant::now() + self.warm.hold_timeout;
        let mut problem = None;
        let mut fatal = None;
        for worker in &mut workers {
            if !send(&mut worker.stream, &go, deadline).await {
                problem = Some(format!(
                    "cannot send GPU assignment to rank {}",
                    worker.rank
                ));
                break;
            }
        }
        if problem.is_none() {
            for worker in &mut workers {
                match receive(&mut worker.stream, deadline).await {
                    Received::Message(WorkerMessage::Reserved {
                        secs,
                        reserved_bytes,
                    }) => {
                        tracing::info!(
                            event = "warm_reserved",
                            rank = worker.rank,
                            local_rank = worker.local_rank,
                            pid = worker.pid,
                            secs,
                            reserved_bytes,
                            "rank {} reserved {reserved_bytes} bytes in {secs:.3}s",
                            worker.rank
                        );
                    }
                    Received::Message(WorkerMessage::Failed { kind, message })
                        if !kind.retryable() =>
                    {
                        fatal = Some(format!(
                            "rank {} cannot reserve GPU memory: {message}",
                            worker.rank
                        ));
                        break;
                    }
                    Received::Message(WorkerMessage::Failed { kind, message }) => {
                        problem = Some(format!(
                            "rank {} reservation failed ({kind:?}): {message}",
                            worker.rank
                        ));
                        break;
                    }
                    Received::Message(other) => {
                        problem = Some(format!(
                            "rank {} sent {other:?} instead of a reservation result",
                            worker.rank
                        ));
                        break;
                    }
                    Received::Closed => {
                        problem = Some(format!(
                            "rank {} disconnected during reservation",
                            worker.rank
                        ));
                        break;
                    }
                    Received::TimedOut => {
                        problem = Some(format!(
                            "rank {} did not reserve within the hold timeout",
                            worker.rank
                        ));
                        break;
                    }
                    Received::Invalid(error) => {
                        problem = Some(format!(
                            "rank {} sent an invalid message: {error}",
                            worker.rank
                        ));
                        break;
                    }
                }
            }
        }
        if let Some(detail) = fatal {
            abort_all(&mut workers, deadline).await;
            return Err(ControlEvent::tool_error(
                "warm-mode worker reported an unrecoverable error",
                detail,
            ));
        }
        if let Some(reason) = problem {
            abort_all(&mut workers, deadline).await;
            return Err(ControlEvent::Retry { reason });
        }
        for worker in &mut workers {
            // A worker that vanished now fails its own training; the grant stands.
            send(&mut worker.stream, &ControllerMessage::Run, deadline).await;
            let _ = worker.stream.get_mut().shutdown().await;
        }
        Ok(gpus)
    }

    async fn check_in(&self, generation: &str) -> Result<Vec<Worker>, ControlEvent> {
        let checkin_deadline = Instant::now() + self.warm.checkin_timeout;
        let deadline = self
            .deadline
            .map_or(checkin_deadline, |end| end.min(checkin_deadline));
        let required = u64::from(self.gpu.count.get());
        let mut workers: Vec<Worker> = Vec::new();
        let mut expected = None;
        let mut ranks = HashSet::new();
        loop {
            if expected.is_some_and(|expected| workers.len() as u64 == expected) {
                return Ok(workers);
            }
            let accepted = timeout_at(deadline, self.listener.accept()).await;
            let stream = match accepted {
                Ok(Ok((stream, _))) => stream,
                Ok(Err(error)) => {
                    return Err(ControlEvent::tool_error(
                        "warm-mode control channel failed",
                        format!("cannot accept warm worker connection: {error}"),
                    ));
                }
                Err(_) => return Err(self.check_in_expired(workers.len(), expected)),
            };
            let mut stream = BufReader::new(stream);
            let hello = match receive(&mut stream, deadline).await {
                Received::Message(WorkerMessage::Hello {
                    generation: received,
                    rank,
                    local_rank,
                    local_world_size,
                    pid,
                    ready_secs,
                }) => {
                    if received != generation {
                        // A straggler from an aborted generation: make it exit.
                        let _ = stream.get_mut().shutdown().await;
                        continue;
                    }
                    (rank, local_rank, local_world_size, pid, ready_secs)
                }
                Received::Message(WorkerMessage::Failed { message, .. }) => {
                    return Err(ControlEvent::tool_error(
                        "warm-mode worker reported an unrecoverable error",
                        format!("warm worker failed before checking in: {message}"),
                    ));
                }
                Received::TimedOut => return Err(self.check_in_expired(workers.len(), expected)),
                Received::Closed => continue,
                Received::Message(other) => {
                    return Err(ControlEvent::tool_error(
                        "warm-mode protocol error",
                        format!("expected a check-in, received {other:?}"),
                    ));
                }
                Received::Invalid(error) => {
                    return Err(ControlEvent::tool_error(
                        "warm-mode protocol error",
                        format!("invalid check-in message: {error}"),
                    ));
                }
            };
            let (rank, local_rank, local_world_size, pid, ready_secs) = hello;
            let size = u64::from(local_world_size);
            if size != 1 && size != required {
                return Err(ControlEvent::Stop {
                    outcome: RunOutcome::ConfigurationError,
                    notice: Some("warm-mode process count does not match gpu.count"),
                    detail: format!(
                        "LOCAL_WORLD_SIZE={local_world_size}: warm mode needs one process for all GPUs or one per GPU (gpu.count={required})"
                    ),
                });
            }
            if *expected.get_or_insert(size) != size
                || local_rank >= local_world_size
                || !ranks.insert(local_rank)
            {
                return Err(ControlEvent::Stop {
                    outcome: RunOutcome::ConfigurationError,
                    notice: Some("inconsistent warm-mode worker layout"),
                    detail: format!(
                        "inconsistent check-in: rank {rank} LOCAL_RANK={local_rank} LOCAL_WORLD_SIZE={local_world_size}"
                    ),
                });
            }
            tracing::info!(
                event = "warm_check_in",
                rank,
                local_rank,
                local_world_size,
                pid,
                ready_secs,
                "warm worker rank {rank} checked in after {ready_secs:.1}s"
            );
            workers.push(Worker {
                stream,
                rank,
                local_rank,
                pid,
            });
        }
    }

    fn check_in_expired(&self, arrived: usize, expected: Option<u64>) -> ControlEvent {
        if self.deadline.is_some_and(|end| Instant::now() >= end) {
            return ControlEvent::Stop {
                outcome: RunOutcome::WaitTimedOut,
                notice: None,
                detail: "wait timeout expired before warm workers checked in".into(),
            };
        }
        ControlEvent::tool_error(
            "warm-mode workers did not check in",
            format!(
                "{arrived} of {} warm worker(s) checked in within warm.checkin_timeout_secs; does the command call gpu_watcher_boot.acquire() or use `-m gpu_watcher_boot`?",
                expected.map_or_else(|| "the".to_owned(), |expected| expected.to_string())
            ),
        )
    }

    async fn wait_for_selection(&self) -> Result<Vec<GpuSnapshot>, ControlEvent> {
        let now = Instant::now();
        let watch = WatchConfig {
            poll_interval: self.poll_interval,
            timeout: self.deadline.map(|end| end.saturating_duration_since(now)),
        };
        let required = self.gpu.count.get();
        let mut previous = None;
        let result = wait_for_gpus(
            self.source.clone(),
            self.gpu.clone(),
            &watch,
            std::future::pending(),
            |status| {
                if previous != Some(status) {
                    tracing::info!(
                        event = "waiting",
                        eligible = status.eligible,
                        candidates = status.candidates,
                        required,
                        "waiting for GPUs ({}/{} candidates meet thresholds; need {})",
                        status.eligible,
                        status.candidates,
                        required
                    );
                    previous = Some(status);
                }
            },
        )
        .await;
        match result {
            Ok(WaitResult::Ready(gpus)) => Ok(gpus),
            Ok(WaitResult::TimedOut) => Err(ControlEvent::Stop {
                outcome: RunOutcome::WaitTimedOut,
                notice: None,
                detail: "timed out waiting for GPUs".into(),
            }),
            Ok(WaitResult::Cancelled(_)) => unreachable!("the supervisor owns cancellation"),
            Err(error) if error.is_configuration_error() => Err(ControlEvent::Stop {
                outcome: RunOutcome::ConfigurationError,
                notice: Some("invalid GPU candidates or insufficient candidate count"),
                detail: error.to_string(),
            }),
            Err(error) => Err(ControlEvent::tool_error(
                "cannot read required GPU state",
                error.to_string(),
            )),
        }
    }

    /// Best effort for elastic restarts after the grant: same GPUs, no group coordination.
    async fn serve_late(&self, generation: &str, uuids: &[String]) {
        loop {
            let Ok((stream, _)) = self.listener.accept().await else {
                return;
            };
            let mut stream = BufReader::new(stream);
            let deadline = Instant::now() + self.warm.hold_timeout;
            let rank = match receive(&mut stream, deadline).await {
                Received::Message(WorkerMessage::Hello {
                    generation: received,
                    rank,
                    ..
                }) if received == generation => rank,
                _ => {
                    let _ = stream.get_mut().shutdown().await;
                    continue;
                }
            };
            let go = ControllerMessage::Go {
                uuids: uuids.to_vec(),
                reserve_mib: self.warm.reserve_mib,
                small_pool_mib: self.warm.small_pool_mib,
                hold_timeout_secs: self.warm.hold_timeout.as_secs_f64(),
            };
            let granted = send(&mut stream, &go, deadline).await
                && matches!(
                    receive(&mut stream, deadline).await,
                    Received::Message(WorkerMessage::Reserved { .. })
                );
            let verdict = if granted {
                ControllerMessage::Run
            } else {
                ControllerMessage::Abort
            };
            send(&mut stream, &verdict, deadline).await;
            let _ = stream.get_mut().shutdown().await;
            tracing::info!(
                event = "warm_late_check_in",
                rank,
                granted,
                "late warm worker rank {rank} (elastic restart) granted={granted}"
            );
        }
    }
}

async fn send(
    stream: &mut BufReader<UnixStream>,
    message: &ControllerMessage,
    deadline: Instant,
) -> bool {
    matches!(
        timeout_at(
            deadline,
            stream.get_mut().write_all(message.to_line().as_bytes())
        )
        .await,
        Ok(Ok(()))
    )
}

async fn receive(stream: &mut BufReader<UnixStream>, deadline: Instant) -> Received {
    let mut line = String::new();
    match timeout_at(deadline, (&mut *stream).take(MAX_LINE).read_line(&mut line)).await {
        Err(_) => Received::TimedOut,
        Ok(Err(error)) => Received::Invalid(error.to_string()),
        Ok(Ok(0)) => Received::Closed,
        Ok(Ok(_)) if !line.ends_with('\n') => {
            Received::Invalid("unterminated or oversized line".into())
        }
        Ok(Ok(_)) => match WorkerMessage::from_line(&line) {
            Ok(message) => Received::Message(message),
            Err(error) => Received::Invalid(error.to_string()),
        },
    }
}

async fn abort_all(workers: &mut [Worker], deadline: Instant) {
    for worker in workers {
        send(&mut worker.stream, &ControllerMessage::Abort, deadline).await;
        let _ = worker.stream.get_mut().shutdown().await;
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
