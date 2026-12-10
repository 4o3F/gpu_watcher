//! Lossless tracing routing with bounded backpressure and explicit writer errors.

mod files;
mod formatting;
mod output;

pub use output::OutputStream;

use std::{
    fmt,
    io::{self, Write},
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    sync::{Arc, Mutex, mpsc},
    thread::{self, JoinHandle},
    time::Duration,
};

use base64::{Engine, engine::general_purpose::STANDARD};
use serde::Deserialize;
use thiserror::Error;
use time::{OffsetDateTime, format_description::well_known::Rfc3339};
use tokio::sync::watch;
use tracing::{Dispatch, Span};
use uuid::Uuid;

use crate::{config::LoggingConfig, gpu::GpuSnapshot, outcome::RunOutcome};
use files::{RecordSink, RollingFile, TrainingFile};

const TRAINING_TARGET: &str = "gpu_watcher::training";
const TRAINING_OUTPUT_TARGET: &str = "gpu_watcher::training::output";
const QUEUE_CAPACITY: usize = 128;

/// Bootstrap and failed-logger diagnostics must not panic on a broken stderr.
pub fn stderr_fallback(message: impl fmt::Display) {
    let _ = writeln!(io::stderr(), "gpu-watcher: {message}");
}

#[derive(Clone, Debug, Error)]
#[error("{operation}: {message}")]
pub struct LogFailure {
    pub operation: &'static str,
    pub message: String,
}

impl LogFailure {
    fn new(operation: &'static str, error: impl fmt::Display) -> Self {
        Self {
            operation,
            message: error.to_string(),
        }
    }
}

#[derive(Clone)]
struct Failures(watch::Sender<Option<LogFailure>>);

impl Failures {
    fn new() -> Self {
        Self(watch::channel(None).0)
    }

    fn set(&self, error: LogFailure) -> LogFailure {
        self.0.send_if_modified(|current| {
            if current.is_some() {
                return false;
            }
            *current = Some(error.clone());
            true
        });
        self.0.borrow().as_ref().unwrap().clone()
    }

    fn check(&self) -> Result<(), LogFailure> {
        match self.0.borrow().as_ref() {
            Some(error) => Err(error.clone()),
            None => Ok(()),
        }
    }

    async fn wait(&self) -> LogFailure {
        let mut receiver = self.0.subscribe();
        loop {
            if let Some(error) = receiver.borrow().clone() {
                return error;
            }
            if receiver.changed().await.is_err() {
                return LogFailure::new("logging worker", "error channel closed");
            }
        }
    }
}

struct Record {
    training: bool,
    line: Vec<u8>,
}

enum Message {
    Event(Record),
    Console(Vec<u8>),
    Prepare {
        name: String,
        reply: mpsc::Sender<Result<PathBuf, LogFailure>>,
    },
    Flush(mpsc::Sender<Result<(), LogFailure>>),
    Shutdown(mpsc::Sender<Result<(), LogFailure>>),
}

#[derive(Clone)]
struct Producer {
    sender: mpsc::SyncSender<Message>,
    failures: Failures,
}

impl Producer {
    fn send(&self, message: Message) -> Result<(), LogFailure> {
        self.failures.check()?;
        self.sender.send(message).map_err(|_| {
            self.failures
                .set(LogFailure::new("logging worker", "writer stopped"))
        })
    }

    fn request<T>(
        &self,
        message: impl FnOnce(mpsc::Sender<Result<T, LogFailure>>) -> Message,
    ) -> Result<T, LogFailure> {
        let (sender, receiver) = mpsc::channel();
        self.send(message(sender))?;
        receiver.recv().map_err(|_| {
            self.failures.set(LogFailure::new(
                "logging worker",
                "writer stopped before acknowledgement",
            ))
        })?
    }

    fn flush(&self) -> Result<(), LogFailure> {
        self.request(Message::Flush)
    }
}

struct RunContext {
    task_name: String,
    run_id: String,
}

/// Owns the logging worker. Explicit shutdown reports final sync failures.
pub struct Logging {
    handle: LoggingHandle,
    worker: Option<JoinHandle<()>>,
}

/// Cloneable frontend; worker shutdown remains owned by `Logging`.
#[derive(Clone)]
pub struct LoggingHandle {
    producer: Producer,
    dispatch: Dispatch,
    run: Arc<RunContext>,
    span: Span,
}

impl Logging {
    pub fn start(settings: &LoggingConfig, task_name: &str) -> Result<Self, LogFailure> {
        let tool = RollingFile::new(settings.directory.join("tool"), &settings.tool)
            .map_err(|error| LogFailure::new("initialize tool log", error))?;
        let backend = Backend {
            tool: Box::new(tool),
            training: None,
            root: settings.directory.clone(),
            stdout: Box::new(io::stdout()),
            stderr: Box::new(io::stderr()),
        };
        Self::spawn(task_name, backend, QUEUE_CAPACITY)
    }

    fn spawn(task_name: &str, mut backend: Backend, capacity: usize) -> Result<Self, LogFailure> {
        let run = Arc::new(RunContext {
            task_name: task_name.to_owned(),
            run_id: Uuid::new_v4().to_string(),
        });
        let (sender, receiver) = mpsc::sync_channel(capacity);
        let failures = Failures::new();
        let producer = Producer {
            sender,
            failures: failures.clone(),
        };
        let dispatch = formatting::dispatch(producer.clone());
        let span = tracing::dispatcher::with_default(
            &dispatch,
            || tracing::info_span!(target: "gpu_watcher", "run", schema_version = 1, task_name = %run.task_name, run_id = %run.run_id),
        );
        let worker = thread::Builder::new()
            .name("gpu-watcher-logs".into())
            .spawn(move || {
                match catch_unwind(AssertUnwindSafe(|| backend.run(&receiver))) {
                    Ok(Ok(())) => {}
                    Ok(Err(error)) => {
                        failures.set(error);
                    }
                    Err(_) => {
                        failures.set(LogFailure::new("logging worker", "writer panicked"));
                    }
                }
                // Publish the original IO failure before disconnecting blocked producers.
                drop(receiver);
            })
            .map_err(|error| LogFailure::new("start logging worker", error))?;
        Ok(Self {
            handle: LoggingHandle {
                producer,
                dispatch,
                run,
                span,
            },
            worker: Some(worker),
        })
    }

    pub fn handle(&self) -> LoggingHandle {
        self.handle.clone()
    }
    pub fn dispatch(&self) -> &Dispatch {
        self.handle.dispatch()
    }
    pub fn span(&self) -> &Span {
        self.handle.span()
    }
    pub fn in_scope<T>(&self, action: impl FnOnce() -> T) -> T {
        self.handle.in_scope(action)
    }
    pub async fn failed(&self) -> LogFailure {
        self.handle.failed().await
    }
    pub fn flush(&self) -> Result<(), LogFailure> {
        self.handle.flush()
    }
    pub fn prepare_training(
        &self,
        gpus: &[GpuSnapshot],
        cwd: &Path,
    ) -> Result<TrainingLog, LogFailure> {
        self.handle.prepare_training(gpus, cwd)
    }

    pub fn shutdown(mut self) -> Result<(), LogFailure> {
        self.close()
    }

    fn close(&mut self) -> Result<(), LogFailure> {
        let Some(worker) = self.worker.take() else {
            return self.handle.producer.failures.check();
        };
        // A reader/formatter can report a failure while the writer is still alive.
        // Shutdown must bypass the failed-producer check so that worker can still exit.
        let (reply, response) = mpsc::channel();
        let result = self
            .handle
            .producer
            .sender
            .send(Message::Shutdown(reply))
            .map_err(|_| {
                self.handle
                    .producer
                    .failures
                    .set(LogFailure::new("logging worker", "writer stopped"))
            })
            .and_then(|()| {
                response.recv().map_err(|_| {
                    self.handle.producer.failures.set(LogFailure::new(
                        "logging worker",
                        "shutdown was not acknowledged",
                    ))
                })
            })
            .and_then(|result| result);
        if worker.join().is_err() {
            return Err(self
                .handle
                .producer
                .failures
                .set(LogFailure::new("join logging worker", "writer panicked")));
        }
        self.handle.producer.failures.check().and(result)
    }
}

impl Drop for Logging {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

impl LoggingHandle {
    pub fn dispatch(&self) -> &Dispatch {
        &self.dispatch
    }

    pub fn span(&self) -> &Span {
        &self.span
    }

    pub fn in_scope<T>(&self, action: impl FnOnce() -> T) -> T {
        tracing::dispatcher::with_default(&self.dispatch, || {
            let _entered = self.span.enter();
            action()
        })
    }

    pub async fn failed(&self) -> LogFailure {
        self.producer.failures.wait().await
    }

    pub fn flush(&self) -> Result<(), LogFailure> {
        self.producer.flush()
    }

    pub fn prepare_training(
        &self,
        gpus: &[GpuSnapshot],
        cwd: &Path,
    ) -> Result<TrainingLog, LogFailure> {
        let safe_name: String = self
            .run
            .task_name
            .chars()
            .take(32)
            .map(|c| {
                if c.is_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let timestamp = OffsetDateTime::now_utc()
            .format(&Rfc3339)
            .map_err(|error| LogFailure::new("name training directory", error))?
            .replace(':', "-");
        let name = format!("{timestamp}-{safe_name}-{}", self.run.run_id);
        let directory = self
            .producer
            .request(|reply| Message::Prepare { name, reply })?;
        let log = TrainingLog {
            producer: self.producer.clone(),
            dispatch: self.dispatch.clone(),
            span: self.span.clone(),
            sequence: Arc::new(Mutex::new(0)),
            directory,
        };
        log.record_event(|sequence| {
            tracing::info!(target: TRAINING_TARGET, event = "run_prepared", sequence, cwd = %cwd.display(), "training log prepared");
        })?;
        log.record_selected(gpus)?;
        log.producer.flush()?;
        Ok(log)
    }

    pub async fn prepare_training_async(
        &self,
        gpus: Vec<GpuSnapshot>,
        cwd: PathBuf,
    ) -> Result<TrainingLog, LogFailure> {
        let handle = self.clone();
        tokio::task::spawn_blocking(move || handle.prepare_training(&gpus, &cwd))
            .await
            .map_err(|error| {
                self.producer
                    .failures
                    .set(LogFailure::new("join log preparation", error))
            })?
    }

    pub async fn event(&self, event: impl FnOnce() + Send + 'static) -> Result<(), LogFailure> {
        let handle = self.clone();
        tokio::task::spawn_blocking(move || {
            handle.producer.failures.check()?;
            handle.in_scope(event);
            handle.producer.failures.check()
        })
        .await
        .map_err(|error| {
            self.producer
                .failures
                .set(LogFailure::new("join log event", error))
        })?
    }
}

#[derive(Clone)]
pub struct TrainingLog {
    producer: Producer,
    dispatch: Dispatch,
    span: Span,
    sequence: Arc<Mutex<u64>>,
    directory: PathBuf,
}

impl TrainingLog {
    fn record_event(&self, event: impl FnOnce(u64)) -> Result<(), LogFailure> {
        self.producer.failures.check()?;
        // Order emissions from both streams so sequence order equals writer queue order.
        let mut sequence = self.sequence.lock().map_err(|_| {
            self.producer.failures.set(LogFailure::new(
                "sequence training output",
                "event emission panicked",
            ))
        })?;
        *sequence = sequence.checked_add(1).ok_or_else(|| {
            self.producer.failures.set(LogFailure::new(
                "sequence training output",
                "sequence overflow",
            ))
        })?;
        tracing::dispatcher::with_default(&self.dispatch, || {
            let _entered = self.span.enter();
            event(*sequence);
        });
        self.producer.failures.check()
    }

    pub fn directory(&self) -> &Path {
        &self.directory
    }

    pub fn started(&self, pid: u32) -> Result<(), LogFailure> {
        self.record_started(pid)?;
        self.producer.flush()
    }

    pub(crate) fn record_selected(&self, gpus: &[GpuSnapshot]) -> Result<(), LogFailure> {
        for gpu in gpus {
            self.record_event(|sequence| {
                tracing::info!(target: TRAINING_TARGET, event = "gpu_selected", sequence, gpu_index = gpu.device.index,
                    gpu_uuid = %gpu.device.uuid, free_memory_bytes = gpu.metrics.free_memory_bytes,
                    utilization_percent = gpu.metrics.utilization_percent, "selected training GPU");
            })?;
        }
        Ok(())
    }

    pub(crate) fn record_generation(
        &self,
        generation: &str,
        number: u32,
        pid: u32,
    ) -> Result<(), LogFailure> {
        self.record_event(|sequence| {
            tracing::info!(target: TRAINING_TARGET, event = "warm_generation_started", sequence, generation, number, pid, "warm generation started");
        })
    }

    // Preparation has already synced an empty queue. Enqueue start before either
    // reader can publish output, without waiting for a second fsync after spawn.
    pub(crate) fn record_started(&self, pid: u32) -> Result<(), LogFailure> {
        self.record_event(|sequence| {
            tracing::info!(target: TRAINING_TARGET, event = "run_started", sequence, pid, "training started");
        })
    }

    pub async fn finish_async(
        &self,
        outcome: RunOutcome,
        elapsed: Duration,
    ) -> Result<(), LogFailure> {
        let log = self.clone();
        tokio::task::spawn_blocking(move || log.finish(outcome, elapsed))
            .await
            .map_err(|error| {
                self.producer
                    .failures
                    .set(LogFailure::new("join log finalization", error))
            })?
    }

    /// Call only after both output streams have reached EOF and their capture tasks joined.
    pub fn finish(&self, outcome: RunOutcome, elapsed: Duration) -> Result<(), LogFailure> {
        self.record_event(|sequence| {
            tracing::info!(target: TRAINING_TARGET, event = "run_finished", sequence, outcome = outcome.kind(),
                exit_code = outcome.exit_code(), elapsed_secs = elapsed.as_secs_f64(), "training finished");
        })?;
        self.producer.flush()
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum TrainingPhase {
    New,
    Prepared,
    Warming,
    Running,
    Finished,
}

#[derive(Deserialize)]
struct TrainingMetadata {
    event: String,
    sequence: u64,
    stream: Option<String>,
    encoding: Option<String>,
    message: Option<String>,
    bytes_base64: Option<String>,
}

struct ActiveTraining {
    sink: Box<dyn RecordSink>,
    phase: TrainingPhase,
    sequence: u64,
}

struct Backend {
    tool: Box<dyn RecordSink>,
    training: Option<ActiveTraining>,
    root: PathBuf,
    stdout: Box<dyn Write + Send>,
    stderr: Box<dyn Write + Send>,
}

impl Backend {
    fn run(&mut self, receiver: &mpsc::Receiver<Message>) -> Result<(), LogFailure> {
        while let Ok(message) = receiver.recv() {
            match message {
                Message::Event(record) => self.record(record)?,
                Message::Console(bytes) => self
                    .stderr
                    .write_all(&bytes)
                    .and_then(|()| self.stderr.flush())
                    .map_err(|error| LogFailure::new("write tool console", error))?,
                Message::Prepare { name, reply } => {
                    let result = self.prepare(&name);
                    let _ = reply.send(result.clone());
                    result?;
                }
                Message::Flush(reply) => {
                    let result = self.sync();
                    let _ = reply.send(result.clone());
                    result?;
                }
                Message::Shutdown(reply) => {
                    let result = self.sync();
                    let _ = reply.send(result.clone());
                    return result;
                }
            }
        }
        Err(LogFailure::new(
            "logging worker",
            "all producers disconnected without shutdown",
        ))
    }

    fn prepare(&mut self, name: &str) -> Result<PathBuf, LogFailure> {
        if self.training.is_some() {
            return Err(LogFailure::new(
                "prepare training log",
                "only one training run per invocation is supported",
            ));
        }
        let (directory, file) = TrainingFile::create(&self.root, name)
            .map_err(|error| LogFailure::new("create training log", error))?;
        self.training = Some(ActiveTraining {
            sink: Box::new(file),
            phase: TrainingPhase::New,
            sequence: 0,
        });
        Ok(directory)
    }

    fn record(&mut self, record: Record) -> Result<(), LogFailure> {
        if !record.training {
            return self
                .tool
                .append(&record.line)
                .map_err(|error| LogFailure::new("append or rotate tool log", error));
        }
        // Inspect only the training-control fields; persist the formatter's bytes unchanged.
        let metadata: TrainingMetadata = serde_json::from_slice(&record.line)
            .map_err(|error| LogFailure::new("read formatted training metadata", error))?;
        let training = self.training.as_mut().ok_or_else(|| {
            LogFailure::new("write training log", "training log was not prepared")
        })?;
        training.phase = match (training.phase, metadata.event.as_str()) {
            (TrainingPhase::New, "run_prepared") => TrainingPhase::Prepared,
            (TrainingPhase::Prepared | TrainingPhase::Warming, "warm_generation_started") => {
                TrainingPhase::Warming
            }
            (TrainingPhase::Prepared | TrainingPhase::Warming, "gpu_selected") => training.phase,
            (TrainingPhase::Warming, "output") => TrainingPhase::Warming,
            (TrainingPhase::Prepared | TrainingPhase::Warming, "run_started") => {
                TrainingPhase::Running
            }
            (TrainingPhase::Running, "output") => TrainingPhase::Running,
            (
                TrainingPhase::Prepared | TrainingPhase::Warming | TrainingPhase::Running,
                "run_finished",
            ) => TrainingPhase::Finished,
            _ => {
                return Err(LogFailure::new(
                    "write training log",
                    "invalid training log lifecycle transition",
                ));
            }
        };
        let expected = training
            .sequence
            .checked_add(1)
            .ok_or_else(|| LogFailure::new("write training log", "record sequence overflow"))?;
        if metadata.sequence != expected {
            return Err(LogFailure::new(
                "write training log",
                "training records arrived out of sequence",
            ));
        }
        training.sequence = metadata.sequence;
        training
            .sink
            .append(&record.line)
            .map_err(|error| LogFailure::new("write training log", error))?;
        if metadata.event != "output" {
            return self
                .tool
                .append(&record.line)
                .map_err(|error| LogFailure::new("append or rotate tool log", error));
        }
        self.training_console(metadata)
    }

    fn training_console(&mut self, metadata: TrainingMetadata) -> Result<(), LogFailure> {
        let bytes =
            match metadata.encoding.as_deref() {
                Some("base64") => STANDARD
                    .decode(metadata.bytes_base64.as_deref().ok_or_else(|| {
                        LogFailure::new("decode console output", "missing raw bytes")
                    })?)
                    .map_err(|error| LogFailure::new("decode console output", error))?,
                Some("utf-8") => metadata
                    .message
                    .ok_or_else(|| LogFailure::new("decode console output", "missing text"))?
                    .into_bytes(),
                _ => return Err(LogFailure::new("decode console output", "unknown encoding")),
            };
        let writer = match metadata.stream.as_deref() {
            Some("stdout") => &mut self.stdout,
            Some("stderr") => &mut self.stderr,
            _ => {
                return Err(LogFailure::new(
                    "route training output",
                    "unknown output stream",
                ));
            }
        };
        writer
            .write_all(&bytes)
            .and_then(|()| writer.flush())
            .map_err(|error| LogFailure::new("write training console", error))
    }

    fn sync(&mut self) -> Result<(), LogFailure> {
        let mut result = self
            .tool
            .sync()
            .map_err(|error| LogFailure::new("sync tool log", error));
        if let Some(training) = &mut self.training {
            result = result.and(
                training
                    .sink
                    .sync()
                    .map_err(|error| LogFailure::new("sync training log", error)),
            );
        }
        result = result.and(
            self.stdout
                .flush()
                .map_err(|error| LogFailure::new("flush stdout", error)),
        );
        result.and(
            self.stderr
                .flush()
                .map_err(|error| LogFailure::new("flush stderr", error)),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::ToolLogConfig,
        gpu::{GpuIdentity, GpuMetrics},
    };
    use serde_json::Value;
    use std::{
        fs, num::NonZeroUsize, os::unix::process::ExitStatusExt, process::ExitStatus, sync::Mutex,
    };
    use tokio::io::AsyncWriteExt;

    #[derive(Clone, Default)]
    struct Buffer(Arc<Mutex<Vec<u8>>>);
    impl Write for Buffer {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    struct MemorySink {
        buffer: Buffer,
        fail_append: bool,
        fail_sync: bool,
    }
    impl RecordSink for MemorySink {
        fn append(&mut self, bytes: &[u8]) -> io::Result<()> {
            if self.fail_append {
                return Err(io::Error::other("injected disk full"));
            }
            self.buffer.write_all(bytes)
        }
        fn sync(&mut self) -> io::Result<()> {
            if self.fail_sync {
                Err(io::Error::other("injected sync failure"))
            } else {
                Ok(())
            }
        }
    }

    fn backend(root: &Path) -> (Backend, Buffer, Buffer, Buffer) {
        let tool = Buffer::default();
        let stdout = Buffer::default();
        let stderr = Buffer::default();
        (
            Backend {
                tool: Box::new(MemorySink {
                    buffer: tool.clone(),
                    fail_append: false,
                    fail_sync: false,
                }),
                training: None,
                root: root.to_path_buf(),
                stdout: Box::new(stdout.clone()),
                stderr: Box::new(stderr.clone()),
            },
            tool,
            stdout,
            stderr,
        )
    }

    fn records(bytes: &[u8]) -> Vec<Value> {
        std::str::from_utf8(bytes)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn original(records: &[Value], stream: &str) -> Vec<u8> {
        records
            .iter()
            .filter(|record| record["event"] == "output" && record["stream"] == stream)
            .flat_map(|record| {
                if record["encoding"] == "base64" {
                    STANDARD
                        .decode(record["bytes_base64"].as_str().unwrap())
                        .unwrap()
                } else {
                    record["message"].as_str().unwrap().as_bytes().to_vec()
                }
            })
            .collect()
    }

    fn success() -> RunOutcome {
        RunOutcome::Training(ExitStatus::from_raw(0))
    }

    #[tokio::test]
    async fn routes_complete_training_output_and_lifecycle_through_tracing() {
        let temp = tempfile::tempdir().unwrap();
        let (backend, tool, stdout, stderr) = backend(temp.path());
        let logging = Logging::spawn("实验 A", backend, 2).unwrap();
        let gpus = [GpuSnapshot {
            device: GpuIdentity {
                index: 3,
                uuid: "GPU-selected".into(),
            },
            metrics: GpuMetrics {
                free_memory_bytes: 100,
                total_memory_bytes: 200,
                utilization_percent: 5,
            },
        }];
        let training = logging
            .prepare_training(&gpus, Path::new("/training/workdir"))
            .unwrap();
        logging.in_scope(|| {
            tracing::info!(target: "gpu_watcher::tests", event = "waiting", "tool message");
            tracing::info!(target: "foreign_http_client", "must-not-log-sensitive-url");
        });
        training.started(123).unwrap();
        stderr.0.lock().unwrap().clear();
        let out = "epoch=1\rprogress=2\r\n中文🙂without newline"
            .repeat(2000)
            .into_bytes();
        let err = b"ordinary stderr, not a training error\n\xff\0\xe2\x82".repeat(100);
        let (out_result, err_result) = tokio::join!(
            training.capture(out.as_slice(), OutputStream::Stdout),
            training.capture(err.as_slice(), OutputStream::Stderr)
        );
        assert_eq!(out_result.unwrap(), out.len() as u64);
        assert_eq!(err_result.unwrap(), err.len() as u64);
        assert_eq!(*stderr.0.lock().unwrap(), err);
        training.finish(success(), Duration::from_secs(3)).unwrap();
        logging.shutdown().unwrap();
        let saved = records(&fs::read(training.directory().join("training.jsonl")).unwrap());
        assert_eq!(original(&saved, "stdout"), out);
        assert_eq!(original(&saved, "stderr"), err);
        assert_eq!(saved.first().unwrap()["event"], "run_prepared");
        assert_eq!(saved.last().unwrap()["outcome"], "training_succeeded");
        assert!(saved.iter().any(|record| record["gpu_index"] == 3));
        for (index, record) in saved.iter().enumerate() {
            assert_eq!(record["sequence"], index + 1);
            assert_eq!(record["span"]["task_name"], "实验 A");
            assert_eq!(record["span"]["schema_version"], 1);
            assert!(record["timestamp"].as_str().unwrap().ends_with('Z'));
            assert_eq!(record["level"], "INFO");
        }
        assert_eq!(*stdout.0.lock().unwrap(), out);
        let tool_bytes = tool.0.lock().unwrap();
        let tool_records = records(&tool_bytes);
        assert!(
            !tool_records
                .iter()
                .any(|record| record["event"] == "output")
        );
        assert!(!String::from_utf8_lossy(&tool_bytes).contains("must-not-log-sensitive-url"));
        assert!(String::from_utf8_lossy(&stderr.0.lock().unwrap()).contains("ordinary stderr"));
    }

    #[tokio::test]
    async fn partial_output_is_visible_before_eof_without_a_newline() {
        let temp = tempfile::tempdir().unwrap();
        let (backend, _, stdout, _) = backend(temp.path());
        let logging = Logging::spawn("live", backend, 2).unwrap();
        let training = logging.prepare_training(&[], temp.path()).unwrap();
        training.started(123).unwrap();
        let (mut writer, reader) = tokio::io::duplex(64);
        let capture = training.clone();
        let task = tokio::spawn(async move { capture.capture(reader, OutputStream::Stdout).await });
        writer.write_all(b"no newline").await.unwrap();
        tokio::time::timeout(Duration::from_secs(2), async {
            while stdout.0.lock().unwrap().len() < 10 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();
        assert!(!task.is_finished());
        assert_eq!(
            original(
                &records(&fs::read(training.directory().join("training.jsonl")).unwrap()),
                "stdout"
            ),
            b"no newline"
        );
        writer.shutdown().await.unwrap();
        assert_eq!(task.await.unwrap().unwrap(), 10);
        training.finish(success(), Duration::ZERO).unwrap();
        logging.shutdown().unwrap();
    }

    #[tokio::test]
    async fn large_training_logs_are_never_rotated_or_deleted_and_names_cannot_escape() {
        let temp = tempfile::tempdir().unwrap();
        let settings = LoggingConfig {
            directory: temp.path().to_path_buf(),
            tool: ToolLogConfig {
                max_file_size_bytes: 1024,
                max_files: NonZeroUsize::new(2).unwrap(),
            },
        };
        let mut paths = Vec::new();
        for _ in 0..2 {
            let mut backend = backend(temp.path()).0;
            backend.tool =
                Box::new(RollingFile::new(temp.path().join("tool"), &settings.tool).unwrap());
            let logging = Logging::spawn("../../同名任务", backend, 4).unwrap();
            let training = logging.prepare_training(&[], temp.path()).unwrap();
            training.started(1).unwrap();
            let data = vec![b'x'; 128 * 1024];
            training
                .capture(data.as_slice(), OutputStream::Stdout)
                .await
                .unwrap();
            training.finish(success(), Duration::ZERO).unwrap();
            paths.push(training.directory().to_path_buf());
            logging.shutdown().unwrap();
        }
        assert_ne!(paths[0], paths[1]);
        for path in paths {
            assert_eq!(path.parent().unwrap(), temp.path().join("training"));
            let file = path.join("training.jsonl");
            assert!(fs::metadata(&file).unwrap().len() > 128 * 1024);
            assert_eq!(
                original(&records(&fs::read(file).unwrap()), "stdout"),
                vec![b'x'; 128 * 1024]
            );
        }
    }

    #[tokio::test]
    async fn bounded_queue_applies_backpressure_without_blocking_the_async_executor_or_losing_output()
     {
        struct Gate {
            entered: Option<tokio::sync::oneshot::Sender<()>>,
            release: mpsc::Receiver<()>,
            buffer: Buffer,
        }
        impl Write for Gate {
            fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
                if let Some(entered) = self.entered.take() {
                    let _ = entered.send(());
                    self.release.recv_timeout(Duration::from_secs(5)).unwrap();
                }
                self.buffer.write(bytes)
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let temp = tempfile::tempdir().unwrap();
        let (mut backend, _, stdout, _) = backend(temp.path());
        let (entered, started) = tokio::sync::oneshot::channel();
        let (release, blocked) = mpsc::channel();
        backend.stdout = Box::new(Gate {
            entered: Some(entered),
            release: blocked,
            buffer: stdout.clone(),
        });
        let logging = Logging::spawn("slow disk", backend, 1).unwrap();
        let training = logging.prepare_training(&[], temp.path()).unwrap();
        training.started(1).unwrap();
        let capture = training.clone();
        let data = vec![b'x'; 256 * 1024];
        let expected = data.clone();
        let task =
            tokio::spawn(
                async move { capture.capture(data.as_slice(), OutputStream::Stdout).await },
            );
        started.await.unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert!(
            !task.is_finished(),
            "capture must backpressure while the writer is blocked"
        );
        release.send(()).unwrap();
        assert_eq!(task.await.unwrap().unwrap(), expected.len() as u64);
        training.finish(success(), Duration::ZERO).unwrap();
        logging.shutdown().unwrap();
        assert_eq!(*stdout.0.lock().unwrap(), expected);
        assert_eq!(
            original(
                &records(&fs::read(training.directory().join("training.jsonl")).unwrap()),
                "stdout"
            ),
            expected
        );
    }

    #[tokio::test]
    async fn tool_append_failure_reaches_the_supervisor_and_flush_caller() {
        let temp = tempfile::tempdir().unwrap();
        let mut backend = backend(temp.path()).0;
        backend.tool = Box::new(MemorySink {
            buffer: Buffer::default(),
            fail_append: true,
            fail_sync: false,
        });
        let logging = Logging::spawn("fault", backend, 1).unwrap();
        tracing::dispatcher::with_default(
            logging.dispatch(),
            || tracing::info!(target: "gpu_watcher::tests", "fail this write"),
        );
        let error = tokio::time::timeout(Duration::from_secs(2), logging.failed())
            .await
            .unwrap();
        assert_eq!(error.operation, "append or rotate tool log");
        assert!(error.message.contains("disk full"));
        assert!(logging.flush().is_err());
        assert!(logging.shutdown().is_err());
    }

    #[tokio::test]
    async fn training_append_failure_is_not_silently_swallowed_by_tracing() {
        let temp = tempfile::tempdir().unwrap();
        let mut backend = backend(temp.path()).0;
        backend.training = Some(ActiveTraining {
            sink: Box::new(MemorySink {
                buffer: Buffer::default(),
                fail_append: true,
                fail_sync: false,
            }),
            phase: TrainingPhase::Running,
            sequence: 0,
        });
        let logging = Logging::spawn("fault", backend, 1).unwrap();
        let training = TrainingLog {
            producer: logging.handle.producer.clone(),
            dispatch: logging.handle.dispatch.clone(),
            span: logging.handle.span.clone(),
            sequence: Arc::new(Mutex::new(0)),
            directory: temp.path().to_path_buf(),
        };
        let error = training
            .capture(&b"cannot save this"[..], OutputStream::Stdout)
            .await
            .unwrap_err();
        assert_eq!(error.operation, "write training log");
        assert!(logging.shutdown().is_err());
    }

    #[test]
    fn final_sync_failure_is_returned_instead_of_reporting_success() {
        let temp = tempfile::tempdir().unwrap();
        let mut backend = backend(temp.path()).0;
        backend.tool = Box::new(MemorySink {
            buffer: Buffer::default(),
            fail_append: false,
            fail_sync: true,
        });
        let logging = Logging::spawn("fault", backend, 1).unwrap();
        let error = logging.shutdown().unwrap_err();
        assert_eq!(error.operation, "sync tool log");
    }

    #[test]
    fn successful_training_exit_does_not_hide_training_file_sync_failure() {
        let temp = tempfile::tempdir().unwrap();
        let mut backend = backend(temp.path()).0;
        backend.training = Some(ActiveTraining {
            sink: Box::new(MemorySink {
                buffer: Buffer::default(),
                fail_append: false,
                fail_sync: true,
            }),
            phase: TrainingPhase::Running,
            sequence: 0,
        });
        let logging = Logging::spawn("sync-fault", backend, 1).unwrap();
        let training = TrainingLog {
            producer: logging.handle.producer.clone(),
            dispatch: logging.handle.dispatch.clone(),
            span: logging.handle.span.clone(),
            sequence: Arc::new(Mutex::new(0)),
            directory: temp.path().to_path_buf(),
        };
        let error = training.finish(success(), Duration::ZERO).unwrap_err();
        assert_eq!(error.operation, "sync training log");
        assert!(logging.shutdown().is_err());
    }

    #[test]
    fn a_failure_reported_outside_the_writer_does_not_deadlock_shutdown() {
        let temp = tempfile::tempdir().unwrap();
        let logging = Logging::spawn("fault", backend(temp.path()).0, 1).unwrap();
        logging.handle.producer.failures.set(LogFailure::new(
            "read training output",
            "injected read failure",
        ));
        let (done, result) = mpsc::channel();
        let task = thread::spawn(move || {
            let _ = done.send(logging.shutdown());
        });
        let error = result
            .recv_timeout(Duration::from_secs(2))
            .unwrap()
            .unwrap_err();
        assert_eq!(error.operation, "read training output");
        task.join().unwrap();
    }

    #[test]
    fn training_directory_creation_failure_is_reported_without_overwriting_files() {
        let temp = tempfile::tempdir().unwrap();
        fs::write(temp.path().join("training"), "preserve").unwrap();
        let logging = Logging::spawn("fault", backend(temp.path()).0, 1).unwrap();
        assert!(logging.prepare_training(&[], temp.path()).is_err());
        assert!(logging.shutdown().is_err());
        assert_eq!(
            fs::read_to_string(temp.path().join("training")).unwrap(),
            "preserve"
        );
    }

    #[tokio::test]
    async fn output_after_finish_is_rejected_and_never_appended() {
        let temp = tempfile::tempdir().unwrap();
        let logging = Logging::spawn("closed", backend(temp.path()).0, 1).unwrap();
        let training = logging.prepare_training(&[], temp.path()).unwrap();
        training.started(1).unwrap();
        training.finish(success(), Duration::ZERO).unwrap();
        let before = fs::read(training.directory().join("training.jsonl")).unwrap();
        assert!(
            training
                .capture(&b"too late"[..], OutputStream::Stdout)
                .await
                .is_err()
        );
        assert!(logging.shutdown().is_err());
        assert_eq!(
            fs::read(training.directory().join("training.jsonl")).unwrap(),
            before
        );
    }

    #[tokio::test]
    async fn interrupted_reads_retry_but_other_read_failures_reach_supervision() {
        struct Reader {
            error: Option<io::ErrorKind>,
            bytes: &'static [u8],
        }
        impl tokio::io::AsyncRead for Reader {
            fn poll_read(
                mut self: std::pin::Pin<&mut Self>,
                _: &mut std::task::Context<'_>,
                buffer: &mut tokio::io::ReadBuf<'_>,
            ) -> std::task::Poll<io::Result<()>> {
                if let Some(error) = self.error.take() {
                    return std::task::Poll::Ready(Err(io::Error::from(error)));
                }
                let read = buffer.remaining().min(self.bytes.len());
                buffer.put_slice(&self.bytes[..read]);
                self.bytes = &self.bytes[read..];
                std::task::Poll::Ready(Ok(()))
            }
        }
        for kind in [io::ErrorKind::Interrupted, io::ErrorKind::Other] {
            let temp = tempfile::tempdir().unwrap();
            let logging = Logging::spawn("read", backend(temp.path()).0, 2).unwrap();
            let training = logging.prepare_training(&[], temp.path()).unwrap();
            training.started(1).unwrap();
            let result = training
                .capture(
                    Reader {
                        error: Some(kind),
                        bytes: b"after interruption",
                    },
                    OutputStream::Stdout,
                )
                .await;
            if kind == io::ErrorKind::Interrupted {
                assert_eq!(result.unwrap(), 18);
                training.finish(success(), Duration::ZERO).unwrap();
                logging.shutdown().unwrap();
                assert_eq!(
                    original(
                        &records(&fs::read(training.directory().join("training.jsonl")).unwrap()),
                        "stdout"
                    ),
                    b"after interruption"
                );
            } else {
                assert_eq!(result.unwrap_err().operation, "read training output");
                assert_eq!(logging.failed().await.operation, "read training output");
                assert!(logging.shutdown().is_err());
            }
        }
    }
}
