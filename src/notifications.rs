//! One run's finite lifecycle, with independent FIFO delivery to each Bark endpoint.

use std::{fmt, os::unix::process::ExitStatusExt, sync::Arc, time::Duration};

use reqwest::{Client, StatusCode};
use serde::{Deserialize, Serialize};
use time::{OffsetDateTime, format_description::well_known::Rfc3339};
use tokio::{
    sync::{mpsc, oneshot},
    task::JoinSet,
    time::{Instant, sleep, timeout, timeout_at},
};
use url::Url;

use crate::{
    config::{GpuConfig, NotificationConfig},
    gpu::GpuSnapshot,
    outcome::{CancelSignal, RunOutcome},
};

const REQUEST_TIMEOUT: Duration = Duration::from_secs(2);
const RETRY_DELAY: Duration = Duration::from_millis(250);
const MAX_RESPONSE_BYTES: usize = 16 * 1024;

#[derive(Serialize)]
struct Notice {
    title: String,
    body: String,
    level: &'static str,
}

enum Command {
    Push(Arc<Notice>),
    Barrier(oneshot::Sender<()>),
}

/// Only safe categories cross the HTTP boundary. Never retain/display a URL,
/// reqwest error chain, response text or redirect Location in diagnostics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Failure {
    Client,
    Timeout,
    Transport,
    Http(u16),
    Response,
    Rejected,
}

impl Failure {
    fn retryable(self) -> bool {
        matches!(
            self,
            Self::Timeout | Self::Transport | Self::Http(429 | 500..=599)
        )
    }
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Client => f.write_str("HTTP client initialization failed"),
            Self::Timeout => f.write_str("request timed out"),
            Self::Transport => f.write_str("connection, TLS or response transfer failed"),
            Self::Http(status) => write!(f, "HTTP status {status}"),
            Self::Response => f.write_str("invalid or oversized Bark response"),
            Self::Rejected => f.write_str("Bark rejected the notification"),
        }
    }
}

#[derive(Debug)]
pub struct DeliveryFailure {
    endpoint: usize,
    attempts: u8,
    reason: Failure,
}

impl fmt::Display for DeliveryFailure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "Bark endpoint {} failed after {} attempt(s): {}",
            self.endpoint, self.attempts, self.reason
        )
    }
}

/// Does not depend on the logger. The supervisor enqueues at most one start,
/// one terminal event and one fault correction. Queues cannot grow with run time.
pub struct Notifications {
    task: String,
    requirements: String,
    selected: String,
    phase: &'static str,
    began: Instant,
    began_at: String,
    training: Option<(Instant, String)>,
    fault_sent: bool,
    completed: bool,
    senders: Vec<mpsc::UnboundedSender<Command>>,
    workers: JoinSet<()>,
    reports: mpsc::UnboundedReceiver<DeliveryFailure>,
    grace: Duration,
    deadline: Option<Instant>,
    expired: bool,
}

impl Notifications {
    /// Must be called inside a Tokio runtime. No request is made before an event.
    pub fn new(settings: &NotificationConfig, task: &str, gpu: &GpuConfig) -> Self {
        let (reports_tx, reports) = mpsc::unbounded_channel();
        let mut workers = JoinSet::new();
        let senders = settings
            .bark_urls
            .iter()
            .enumerate()
            .map(|(index, endpoint)| {
                let (tx, rx) = mpsc::unbounded_channel();
                workers.spawn(deliver(
                    endpoint.url().clone(),
                    index + 1,
                    rx,
                    reports_tx.clone(),
                ));
                tx
            })
            .collect();
        Self {
            task: task.into(),
            requirements: format!(
                "{} GPU(s), free memory >= {} bytes each, utilization <= {}%",
                gpu.count, gpu.min_free_memory_bytes, gpu.max_utilization_percent
            ),
            selected: "none".into(),
            phase: "initialization",
            began: Instant::now(),
            began_at: timestamp(),
            training: None,
            fault_sent: false,
            completed: false,
            senders,
            workers,
            reports,
            grace: settings.shutdown_grace,
            deadline: None,
            expired: false,
        }
    }

    pub fn phase(&mut self, phase: &'static str) {
        self.phase = phase;
    }

    pub fn selected(&mut self, gpus: &[GpuSnapshot]) {
        self.selected = gpus
            .iter()
            .map(|gpu| format!("{} ({})", gpu.device.index, gpu.device.uuid))
            .collect::<Vec<_>>()
            .join(", ");
        self.phase = "preparing training";
    }

    /// Call only after successful spawn. This is an in-memory enqueue, never IO.
    pub fn started(&mut self) {
        if self.training.is_none() && !self.completed && !self.fault_sent {
            self.phase = "training";
            self.training = Some((Instant::now(), timestamp()));
            self.emit(
                "training_started",
                "Training started",
                "child process created",
            );
        }
    }

    /// A static reason prevents errors containing argv, paths or credentials
    /// from becoming notification content. Detailed local diagnostics stay local.
    pub fn fault(&mut self, reason: &'static str) {
        if !self.fault_sent {
            self.fault_sent = true;
            self.emit("tool_error", "Tool failure", reason);
        }
    }

    /// Called after process/output cleanup. Repeated fault paths are deduplicated.
    pub fn complete(&mut self, outcome: RunOutcome) {
        if self.completed {
            return;
        }
        self.completed = true;
        self.deadline
            .get_or_insert_with(|| Instant::now() + self.grace);
        match outcome {
            RunOutcome::ToolError => self.fault("GPU watcher failed; consult local tool logs"),
            RunOutcome::ConfigurationError => {
                self.fault("invalid GPU candidate selection or resource scope")
            }
            RunOutcome::Training(status) => self.emit(
                outcome.kind(),
                if status.success() {
                    "Training succeeded"
                } else {
                    "Training failed"
                },
                &format!(
                    "exit code: {}{}",
                    outcome.exit_code(),
                    status
                        .signal()
                        .map(|signal| format!("; signal: {signal}"))
                        .unwrap_or_default()
                ),
            ),
            RunOutcome::Cancelled(signal) => self.emit(
                outcome.kind(),
                "Cancelled",
                &format!(
                    "user cancellation: {}; exit code: {}",
                    match signal {
                        CancelSignal::Interrupt => "SIGINT",
                        CancelSignal::Terminate => "SIGTERM",
                    },
                    outcome.exit_code()
                ),
            ),
            RunOutcome::WaitTimedOut => self.emit(
                outcome.kind(),
                "GPU wait timed out",
                "GPU requirements were not met before the wait deadline",
            ),
        }
    }

    fn emit(&self, event: &str, title: &str, reason: &str) {
        let training = self
            .training
            .as_ref()
            .map(|(start, at)| {
                format!(
                    "\ntraining started: {at}\ntraining elapsed seconds: {:.3}",
                    start.elapsed().as_secs_f64()
                )
            })
            .unwrap_or_default();
        let notice = Arc::new(Notice {
            title: format!("{}: {title}", self.task),
            level: "timeSensitive",
            body: format!(
                "event: {event}\ntask: {}\nphase: {}\nGPUs: {}\nrequirements: {}\nwatcher started: {}\ntime: {}\nelapsed seconds: {:.3}{training}\nreason: {reason}",
                self.task,
                self.phase,
                self.selected,
                self.requirements,
                self.began_at,
                timestamp(),
                self.began.elapsed().as_secs_f64()
            ),
        });
        for sender in &self.senders {
            let _ = sender.send(Command::Push(notice.clone()));
        }
    }

    /// One shared budget across endpoints AND repeated flushes (including a late
    /// logger-shutdown fault correction). Workers remain usable after a barrier.
    pub async fn settle(&mut self) {
        if self.expired {
            return;
        }
        let deadline = *self
            .deadline
            .get_or_insert_with(|| Instant::now() + self.grace);
        let barriers = self
            .senders
            .iter()
            .filter_map(|sender| {
                let (tx, rx) = oneshot::channel();
                sender.send(Command::Barrier(tx)).ok().map(|()| rx)
            })
            .collect::<Vec<_>>();
        let result = timeout_at(deadline, async {
            for barrier in barriers {
                let _ = barrier.await;
            }
        })
        .await;
        if result.is_err() {
            self.expired = true;
            self.close().await;
        }
    }

    pub fn expired(&self) -> bool {
        self.expired
    }

    pub fn take_failures(&mut self) -> Vec<DeliveryFailure> {
        let mut reports = Vec::new();
        while let Ok(report) = self.reports.try_recv() {
            reports.push(report);
        }
        reports
    }

    pub async fn close(&mut self) {
        self.senders.clear();
        self.workers.abort_all();
        while self.workers.join_next().await.is_some() {}
    }
}

fn timestamp() -> String {
    OffsetDateTime::now_utc()
        .format(&Rfc3339)
        .unwrap_or_else(|_| "unavailable".into())
}

async fn deliver(
    url: Url,
    endpoint: usize,
    mut commands: mpsc::UnboundedReceiver<Command>,
    reports: mpsc::UnboundedSender<DeliveryFailure>,
) {
    // Lazy initialization means even TLS setup is outside the spawn path.
    let mut client = None;
    while let Some(command) = commands.recv().await {
        let notice = match command {
            Command::Push(notice) => notice,
            Command::Barrier(ack) => {
                let _ = ack.send(());
                continue;
            }
        };
        let client = client.get_or_insert_with(|| {
            Client::builder()
                .redirect(reqwest::redirect::Policy::none())
                .retry(reqwest::retry::never())
                .timeout(REQUEST_TIMEOUT)
                .build()
                .map_err(|_| Failure::Client)
        });
        let mut attempts = 0;
        loop {
            attempts += 1;
            let result = match client {
                Ok(client) => timeout(REQUEST_TIMEOUT, post(client, &url, &notice))
                    .await
                    .unwrap_or(Err(Failure::Timeout)),
                Err(failure) => Err(*failure),
            };
            match result {
                Ok(()) => break,
                Err(reason) if attempts == 1 && reason.retryable() => sleep(RETRY_DELAY).await,
                Err(reason) => {
                    let _ = reports.send(DeliveryFailure {
                        endpoint,
                        attempts,
                        reason,
                    });
                    break;
                }
            }
        }
    }
}

async fn post(client: &Client, url: &Url, notice: &Notice) -> Result<(), Failure> {
    let mut response = client
        .post(url.clone())
        .json(notice)
        .send()
        .await
        .map_err(transport_failure)?;
    if response.status() != StatusCode::OK {
        return Err(Failure::Http(response.status().as_u16()));
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(transport_failure)? {
        if bytes.len().saturating_add(chunk.len()) > MAX_RESPONSE_BYTES {
            return Err(Failure::Response);
        }
        bytes.extend_from_slice(&chunk);
    }
    #[derive(Deserialize)]
    struct Reply {
        code: u16,
    }
    let reply: Reply = serde_json::from_slice(&bytes).map_err(|_| Failure::Response)?;
    if reply.code == 200 {
        Ok(())
    } else {
        Err(Failure::Rejected)
    }
}

fn transport_failure(error: reqwest::Error) -> Failure {
    if error.is_timeout() {
        Failure::Timeout
    } else {
        Failure::Transport
    }
}
