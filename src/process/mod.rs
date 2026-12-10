//! Single-command supervision. Call from a dedicated process with no other children.

mod linux;

use std::{
    collections::HashSet,
    ffi::{OsStr, OsString},
    future::{Future, pending, ready},
    io,
    path::Path,
    process::Stdio,
    sync::Arc,
    time::Duration,
};

use tokio::{
    process::{Child, Command},
    sync::mpsc,
    task::JoinSet,
    time::{Instant, MissedTickBehavior},
};
use tracing::Instrument;

use crate::{
    config::{GpuConfig, ProcessConfig, WarmConfig, WatchConfig},
    gpu::{GpuError, GpuSnapshot, GpuSource},
    logging::{LogFailure, LoggingHandle, OutputStream, TrainingLog, stderr_fallback},
    notifications::Notifications,
    outcome::{CancelSignal, RunOutcome},
    warm::{self, Coordinator},
};

const REAP_INTERVAL: Duration = Duration::from_millis(50);
const WARM_EXIT_WAIT: Duration = Duration::from_secs(2);

struct OwnedChild {
    child: Child,
    pid: libc::pid_t,
    armed: bool,
}

impl Drop for OwnedChild {
    fn drop(&mut self) {
        if self.armed {
            let _ = linux::signal_group(self.pid, libc::SIGKILL);
            if let Ok(children) = linux::child_pids() {
                for pid in children {
                    let _ = linux::signal_pid(pid, libc::SIGKILL);
                }
            }
        }
    }
}

struct Stop {
    reason: StopReason,
    signal: libc::c_int,
    deadline: Instant,
    forced: bool,
    signalled: HashSet<libc::pid_t>,
}

enum StopReason {
    Outcome(RunOutcome),
    Regenerate,
}

struct Supervised {
    outcome: RunOutcome,
    regenerate: bool,
    granted_at: Option<Instant>,
}

fn signal_number(signal: CancelSignal) -> libc::c_int {
    match signal {
        CancelSignal::Interrupt => libc::SIGINT,
        CancelSignal::Terminate => libc::SIGTERM,
    }
}

fn begin_stop(
    child: &OwnedChild,
    stop: &mut Option<Stop>,
    reason: StopReason,
    signal: libc::c_int,
    grace: Duration,
) -> io::Result<()> {
    if let Some(current) = stop {
        if matches!(reason, StopReason::Outcome(RunOutcome::ToolError))
            || matches!(current.reason, StopReason::Regenerate)
                && matches!(reason, StopReason::Outcome(_))
        {
            current.reason = reason;
        }
        return Ok(());
    }
    let deadline = Instant::now()
        .checked_add(grace)
        .unwrap_or_else(Instant::now);
    *stop = Some(Stop {
        reason,
        signal,
        deadline,
        forced: false,
        signalled: HashSet::new(),
    });
    if child.armed {
        linux::signal_group(child.pid, signal)?;
    }
    Ok(())
}

fn force_stop(child: &OwnedChild, stop: &mut Stop) -> io::Result<()> {
    stop.forced = true;
    stop.signalled.clear();
    if child.armed {
        linux::signal_group(child.pid, libc::SIGKILL)?;
    }
    Ok(())
}

fn command(
    args: &[OsString],
    visible: &OsStr,
    cwd: &Path,
    python_unbuffered: Option<&OsStr>,
    extra_env: &[(&str, OsString)],
) -> io::Result<Command> {
    let Some((program, args)) = args.split_first() else {
        return Err(io::Error::other("missing training command"));
    };
    if program.is_empty() {
        return Err(io::Error::other(
            "training needs a command and selected GPUs",
        ));
    }
    let mut command = Command::new(program);
    command
        .args(args)
        .current_dir(cwd)
        .env("CUDA_VISIBLE_DEVICES", visible)
        .env(
            "PYTHONUNBUFFERED",
            python_unbuffered.unwrap_or_else(|| OsStr::new("1")),
        )
        .envs(extra_env.iter().map(|(key, value)| (*key, value)))
        .stdin(Stdio::inherit())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .process_group(0);
    Ok(command)
}

async fn report(logging: &LoggingHandle, message: String) {
    let fallback = message.clone();
    if logging.event(move || tracing::error!(target: "gpu_watcher::process", event = "process_failed", error = %message, "{message}")).await.is_err() {
        stderr_fallback(fallback);
    }
}

async fn finish(
    log: &TrainingLog,
    logging: &LoggingHandle,
    outcome: RunOutcome,
    elapsed: Duration,
    notifications: &mut Notifications,
) -> RunOutcome {
    match log.finish_async(outcome, elapsed).await {
        Ok(()) => outcome,
        Err(error) => {
            notifications.fault("cannot finalize training logs");
            report(logging, error.to_string()).await;
            RunOutcome::ToolError
        }
    }
}

async fn deadline_at(deadline: Option<Instant>) {
    match deadline {
        Some(deadline) => tokio::time::sleep_until(deadline).await,
        None => pending().await,
    }
}

/// Launch once, isolate the process group, and reap the entire owned tree before
/// finalizing logs. The caller must not spawn unrelated children concurrently.
pub async fn run_training(
    args: &[OsString],
    gpus: Vec<GpuSnapshot>,
    cwd: &Path,
    settings: &ProcessConfig,
    logging: LoggingHandle,
    cancelled: impl Future<Output = CancelSignal>,
    notifications: &mut Notifications,
) -> RunOutcome {
    notifications.selected(&gpus);
    let outcome = supervise(args, gpus, cwd, settings, logging, cancelled, notifications).await;
    notifications.complete(outcome);
    outcome
}

#[expect(
    clippy::too_many_arguments,
    reason = "warm launch needs configuration and an injectable GPU source"
)]
pub async fn run_warm_training<S, Init>(
    args: &[OsString],
    warm: &WarmConfig,
    gpu: GpuConfig,
    watch: &WatchConfig,
    cwd: &Path,
    settings: &ProcessConfig,
    logging: LoggingHandle,
    cancelled: impl Future<Output = CancelSignal>,
    notifications: &mut Notifications,
    source: Init,
) -> RunOutcome
where
    S: GpuSource,
    Init: Fn() -> Result<S, GpuError> + Clone + Send + Sync + 'static,
{
    tokio::pin!(cancelled);
    let outcome = async {
        tokio::select! {
            biased;
            error = logging.failed() => { notifications.fault("logging failed before training launch"); stderr_fallback(error); return RunOutcome::ToolError; }
            signal = &mut cancelled => return RunOutcome::Cancelled(signal),
            () = ready(()) => {}
        }
        notifications.phase("warming up");
        let coordinator = match Coordinator::new(warm, gpu, watch, source) {
            Ok(coordinator) => Arc::new(coordinator),
            Err(error) => {
                notifications.fault("cannot prepare warm-mode control channel");
                report(&logging, error.to_string()).await;
                return RunOutcome::ToolError;
            }
        };
        let log = match logging
            .prepare_training_async(Vec::new(), cwd.to_path_buf())
            .await
        {
            Ok(log) => log,
            Err(error) => {
                notifications.fault("cannot prepare training log directory");
                stderr_fallback(error);
                return RunOutcome::ToolError;
            }
        };
        let _scope = match linux::ChildScope::enter() {
            Ok(scope) => scope,
            Err(error) => {
                notifications.fault("cannot establish training process ownership");
                report(&logging, format!("cannot own training process tree: {error}")).await;
                return finish(&log, &logging, RunOutcome::ToolError, Duration::ZERO, notifications).await;
            }
        };
        let python_unbuffered = std::env::var_os("PYTHONUNBUFFERED");
        let mut number = 1;
        loop {
            tokio::select! {
                biased;
                error = logging.failed() => { notifications.fault("logging failed before training launch"); stderr_fallback(error); return RunOutcome::ToolError; }
                signal = &mut cancelled => return finish(&log, &logging, RunOutcome::Cancelled(signal), Duration::ZERO, notifications).await,
                () = ready(()) => {}
            }
            let generation = uuid::Uuid::new_v4().simple().to_string();
            let mut command = match command(
                args,
                OsStr::new(""),
                cwd,
                python_unbuffered.as_deref(),
                &coordinator.environment(&generation),
            ) {
                Ok(command) => command,
                Err(error) => {
                    notifications.fault("cannot construct training command");
                    report(&logging, error.to_string()).await;
                    return finish(&log, &logging, RunOutcome::ToolError, Duration::ZERO, notifications).await;
                }
            };
            let child = match command.spawn() {
                Ok(child) => child,
                Err(error) => {
                    notifications.fault("cannot start training command");
                    report(&logging, format!("cannot start training: {error}")).await;
                    return finish(&log, &logging, RunOutcome::ToolError, Duration::ZERO, notifications).await;
                }
            };
            let pid = child.id().expect("new child has not been reaped");
            let child = OwnedChild {
                child,
                pid: pid as libc::pid_t,
                armed: true,
            };
            let recorded = log.record_generation(&generation, number, pid);
            let event_generation = generation.clone();
            let recorded = recorded.and(
                logging
                    .event(move || {
                        tracing::info!(target: "gpu_watcher::process", event = "warm_generation_started",
                            generation = %event_generation, number, pid, "warm generation {number} started");
                    })
                    .await,
            );
            let (tx, rx) = mpsc::channel(1);
            let task = tokio::spawn(
                coordinator
                    .clone()
                    .run_generation(generation, tx)
                    .instrument(logging.span().clone()),
            );
            let supervised = monitor(
                child,
                settings,
                &logging,
                &log,
                cancelled.as_mut(),
                notifications,
                Some(rx),
                recorded,
            )
            .await;
            task.abort();
            let _ = task.await;
            if !supervised.regenerate {
                return finish(
                    &log,
                    &logging,
                    supervised.outcome,
                    supervised.granted_at.map_or(Duration::ZERO, |started| started.elapsed()),
                    notifications,
                )
                .await;
            }
            tokio::select! {
                biased;
                error = logging.failed() => {
                    notifications.fault("logging failed between warm generations");
                    stderr_fallback(error);
                    return finish(&log, &logging, RunOutcome::ToolError, Duration::ZERO, notifications).await;
                }
                signal = &mut cancelled => return finish(&log, &logging, RunOutcome::Cancelled(signal), Duration::ZERO, notifications).await,
                () = tokio::time::sleep(coordinator.backoff()) => {}
            }
            number += 1;
        }
    }
    .await;
    notifications.complete(outcome);
    outcome
}

async fn supervise(
    args: &[OsString],
    gpus: Vec<GpuSnapshot>,
    cwd: &Path,
    settings: &ProcessConfig,
    logging: LoggingHandle,
    cancelled: impl Future<Output = CancelSignal>,
    notifications: &mut Notifications,
) -> RunOutcome {
    tokio::pin!(cancelled);
    tokio::select! {
        biased;
        error = logging.failed() => { notifications.fault("logging failed before training launch"); stderr_fallback(error); return RunOutcome::ToolError; }
        signal = &mut cancelled => return RunOutcome::Cancelled(signal),
        () = ready(()) => {}
    }
    let python_unbuffered = std::env::var_os("PYTHONUNBUFFERED");
    let visible = gpus
        .iter()
        .map(|gpu| gpu.device.uuid.as_str())
        .collect::<Vec<_>>()
        .join(",");
    let constructed = if gpus.is_empty() && !args.is_empty() {
        Err(io::Error::other(
            "training needs a command and selected GPUs",
        ))
    } else {
        command(
            args,
            OsStr::new(&visible),
            cwd,
            python_unbuffered.as_deref(),
            &[],
        )
    };
    let mut command = match constructed {
        Ok(command) => command,
        Err(error) => {
            notifications.fault("cannot construct training command");
            report(&logging, error.to_string()).await;
            return RunOutcome::ToolError;
        }
    };
    if std::env::var_os("CUDA_VISIBLE_DEVICES").is_some()
        && let Err(error) = logging.event(|| tracing::info!(target: "gpu_watcher::process", event = "cuda_override", "using selected GPUs instead of inherited CUDA_VISIBLE_DEVICES")).await
    {
        notifications.fault("cannot log training environment setup");
        stderr_fallback(error);
        return RunOutcome::ToolError;
    }
    let log = match logging
        .prepare_training_async(gpus, cwd.to_path_buf())
        .await
    {
        Ok(log) => log,
        Err(error) => {
            notifications.fault("cannot prepare training log directory");
            stderr_fallback(error);
            return RunOutcome::ToolError;
        }
    };
    tokio::select! {
        biased;
        error = logging.failed() => { notifications.fault("logging failed before training launch"); stderr_fallback(error); return RunOutcome::ToolError; }
        signal = &mut cancelled => return finish(&log, &logging, RunOutcome::Cancelled(signal), Duration::ZERO, notifications).await,
        () = ready(()) => {}
    }
    let _scope = match linux::ChildScope::enter() {
        Ok(scope) => scope,
        Err(error) => {
            notifications.fault("cannot establish training process ownership");
            report(
                &logging,
                format!("cannot own training process tree: {error}"),
            )
            .await;
            return finish(
                &log,
                &logging,
                RunOutcome::ToolError,
                Duration::ZERO,
                notifications,
            )
            .await;
        }
    };
    let child = match command.spawn() {
        Ok(child) => child,
        Err(error) => {
            notifications.fault("cannot start training command");
            report(&logging, format!("cannot start training: {error}")).await;
            return finish(
                &log,
                &logging,
                RunOutcome::ToolError,
                Duration::ZERO,
                notifications,
            )
            .await;
        }
    };
    notifications.started();
    let pid = child.id().expect("new child has not been reaped") as libc::pid_t;
    let child = OwnedChild {
        child,
        pid,
        armed: true,
    };
    let started = Instant::now();
    let recorded = log.record_started(pid as u32);
    let supervised = monitor(
        child,
        settings,
        &logging,
        &log,
        cancelled.as_mut(),
        notifications,
        None,
        recorded,
    )
    .await;
    finish(
        &log,
        &logging,
        supervised.outcome,
        started.elapsed(),
        notifications,
    )
    .await
}

#[expect(
    clippy::too_many_arguments,
    reason = "shares process supervision between default and warm launches"
)]
async fn monitor(
    mut child: OwnedChild,
    settings: &ProcessConfig,
    logging: &LoggingHandle,
    log: &TrainingLog,
    cancelled: impl Future<Output = CancelSignal>,
    notifications: &mut Notifications,
    mut warm: Option<mpsc::Receiver<warm::ControlEvent>>,
    recorded: Result<(), LogFailure>,
) -> Supervised {
    tokio::pin!(cancelled);
    let pid = child.pid;
    let mut granted_at = None;
    let mut diagnostic = None;
    let mut stop = None;
    if let Err(error) = recorded {
        notifications.fault("cannot record training start in the log");
        stderr_fallback(&error);
        diagnostic = Some(error.to_string());
        if let Err(error) = begin_stop(
            &child,
            &mut stop,
            StopReason::Outcome(RunOutcome::ToolError),
            libc::SIGTERM,
            settings.termination_grace,
        ) {
            stderr_fallback(error);
        }
    }
    let stdout = child
        .child
        .stdout
        .take()
        .expect("stdout was configured as piped");
    let stderr = child
        .child
        .stderr
        .take()
        .expect("stderr was configured as piped");
    let mut readers = JoinSet::<Result<u64, LogFailure>>::new();
    let output_log = log.clone();
    readers.spawn(async move { output_log.capture(stdout, OutputStream::Stdout).await });
    let output_log = log.clone();
    readers.spawn(async move { output_log.capture(stderr, OutputStream::Stderr).await });
    let mut tick = tokio::time::interval(REAP_INTERVAL);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut root_exited = false;
    let mut processes_done = false;
    let mut logging_failed = false;

    let mut exited_deadline = None;
    loop {
        let done = processes_done && readers.is_empty();
        if done {
            if warm.is_none() || granted_at.is_some() || stop.is_some() {
                break;
            }
            exited_deadline.get_or_insert_with(|| Instant::now() + WARM_EXIT_WAIT);
        }
        let deadline = stop
            .as_ref()
            .filter(|stop| !stop.forced)
            .map(|stop| stop.deadline);
        let mut fault = None;
        tokio::select! {
            biased;
            error = logging.failed(), if !logging_failed => {
                logging_failed = true;
                fault = Some(error.to_string());
            }
            signal = &mut cancelled, if stop.as_ref().is_none_or(|stop| matches!(stop.reason, StopReason::Regenerate)) => {
                if let Err(error) = begin_stop(&child, &mut stop, StopReason::Outcome(RunOutcome::Cancelled(signal)), signal_number(signal), settings.termination_grace) {
                    fault = Some(format!("cannot signal training group: {error}"));
                }
            }
            event = async { warm.as_mut().expect("warm receiver is present").recv().await }, if warm.is_some() && stop.is_none() && granted_at.is_none() => {
                match event {
                    Some(warm::ControlEvent::Granted { gpus }) => {
                        let recorded = log.record_selected(&gpus).and_then(|()| log.record_started(pid as u32));
                        if let Err(error) = recorded {
                            notifications.fault("cannot record training start in the log");
                            fault = Some(error.to_string());
                        } else {
                            notifications.selected(&gpus);
                            notifications.started();
                            if let Err(error) = logging.event(|| tracing::info!(target: "gpu_watcher::process", event = "warm_granted", "warm workers granted; training started")).await {
                                fault = Some(error.to_string());
                            }
                            granted_at = Some(Instant::now());
                        }
                    }
                    Some(warm::ControlEvent::Retry { reason }) => {
                        if let Err(error) = logging.event(move || tracing::warn!(target: "gpu_watcher::process", event = "warm_regenerate", reason = %reason, "{reason}")).await {
                            fault = Some(error.to_string());
                        }
                        if let Err(error) = begin_stop(&child, &mut stop, StopReason::Regenerate, libc::SIGTERM, settings.termination_grace) {
                            fault = Some(format!("cannot signal training group: {error}"));
                        }
                    }
                    Some(warm::ControlEvent::Stop { outcome, notice, detail }) => {
                        if let Some(notice) = notice {
                            notifications.fault(notice);
                            diagnostic = Some(detail);
                        } else if let Err(error) = logging.event(move || tracing::warn!(target: "gpu_watcher::process", event = "warm_stopped", "{detail}")).await {
                            fault = Some(error.to_string());
                        }
                        if let Err(error) = begin_stop(&child, &mut stop, StopReason::Outcome(outcome), libc::SIGTERM, settings.termination_grace) {
                            fault = Some(format!("cannot signal training group: {error}"));
                        }
                    }
                    None if done => break,
                    None => {
                        notifications.fault("warm-mode coordinator stopped unexpectedly");
                        fault = Some("warm-mode coordinator stopped unexpectedly".into());
                    }
                }
            }
            () = deadline_at(exited_deadline) => break,
            () = deadline_at(deadline) => {
                if let Some(stop) = &mut stop
                    && let Err(error) = force_stop(&child, stop) { fault = Some(format!("cannot kill training group: {error}")); }
            }
            result = readers.join_next(), if !readers.is_empty() => {
                match result.expect("nonempty reader set") {
                    Ok(Ok(_)) => {},
                    Ok(Err(error)) => fault = Some(error.to_string()),
                    Err(error) => fault = Some(format!("output reader failed: {error}")),
                }
            }
            _ = tick.tick(), if !processes_done => {
                match linux::exited(pid) {
                    Ok(exited) => root_exited = exited,
                    Err(error) => {
                        // Lost ownership must never turn a reused numeric PID into a signal target.
                        if error.raw_os_error() == Some(libc::ECHILD) { child.armed = false; root_exited = true; }
                        fault = Some(format!("cannot observe training exit: {error}"));
                    }
                }
                if root_exited || stop.is_some() {
                    match collect_children(pid) {
                        Ok((live, reaped)) => {
                            if root_exited && !live.is_empty() && stop.is_none() {
                                fault = Some("training launcher exited before its worker processes finished".into());
                            }
                            if let Some(stop) = &mut stop {
                                stop.signalled.retain(|pid| live.contains(pid));
                                for &descendant in &live {
                                    if stop.signalled.insert(descendant) {
                                        let signal = if stop.forced { libc::SIGKILL } else { stop.signal };
                                        // Group members already received the initial group signal.
                                        let needs_signal = stop.forced || linux::process_group(descendant).map_or(true, |group| group != pid);
                                        if needs_signal
                                            && let Err(error) = linux::signal_pid(descendant, signal) { fault = Some(format!("cannot stop adopted worker: {error}")); }
                                    }
                                }
                            }
                            // A rescan after reaping catches children newly adopted in that pass.
                            processes_done = root_exited && live.is_empty() && !reaped;
                        }
                        Err(error) => fault = Some(format!("cannot inspect owned children: {error}")),
                    }
                }
            }
        }
        if let Some(message) = fault {
            notifications
                .fault("training supervision or output logging failed; stopping owned processes");
            if diagnostic.is_none() {
                stderr_fallback(&message);
                diagnostic = Some(message);
            }
            if let Err(error) = begin_stop(
                &child,
                &mut stop,
                StopReason::Outcome(RunOutcome::ToolError),
                libc::SIGTERM,
                settings.termination_grace,
            ) {
                stderr_fallback(error);
            }
        }
    }

    // All signaling is over. Only now reap the group leader and permit PID reuse.
    child.armed = false;
    let mut regenerate = false;
    let outcome = match child.child.wait().await {
        Ok(status) => match stop.map(|stop| stop.reason) {
            Some(StopReason::Outcome(outcome)) => outcome,
            Some(StopReason::Regenerate) => {
                regenerate = true;
                RunOutcome::Training(status)
            }
            None if warm.is_some() && granted_at.is_none() => {
                notifications.fault("training command exited during warm-up");
                diagnostic = Some(format!(
                    "training command exited during warm-up before GPUs were granted ({status})"
                ));
                RunOutcome::ToolError
            }
            None => RunOutcome::Training(status),
        },
        Err(error) => {
            notifications.fault("cannot reap training process");
            diagnostic.get_or_insert_with(|| format!("cannot reap training: {error}"));
            RunOutcome::ToolError
        }
    };
    drop(child);
    if let Some(message) = diagnostic {
        report(logging, message).await;
    }
    Supervised {
        outcome,
        regenerate,
        granted_at,
    }
}

fn collect_children(root: libc::pid_t) -> io::Result<(Vec<libc::pid_t>, bool)> {
    let mut live = Vec::new();
    let mut reaped = false;
    for pid in linux::child_pids()? {
        if pid == root {
            continue;
        }
        if linux::exited(pid)? {
            linux::reap(pid)?;
            reaped = true;
        } else {
            live.push(pid);
        }
    }
    Ok((live, reaped))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::ffi::OsStringExt;

    #[test]
    fn launch_configuration_preserves_args_cwd_and_explicit_python_settings() {
        let visible = OsStr::new("GPU-3,GPU-1");
        let args = vec![
            OsString::from("python3"),
            OsString::from(""),
            OsString::from("a b;$HOME"),
            OsString::from_vec(vec![0xff]),
        ];
        for value in [None, Some(OsStr::new("0")), Some(OsStr::new(""))] {
            let command = command(&args, visible, Path::new("/work"), value, &[]).unwrap();
            assert_eq!(command.as_std().get_args().collect::<Vec<_>>(), args[1..]);
            assert_eq!(command.as_std().get_current_dir(), Some(Path::new("/work")));
            let env = command
                .as_std()
                .get_envs()
                .collect::<std::collections::BTreeMap<_, _>>();
            assert_eq!(
                env[OsStr::new("CUDA_VISIBLE_DEVICES")],
                Some(OsStr::new("GPU-3,GPU-1"))
            );
            assert_eq!(
                env[OsStr::new("PYTHONUNBUFFERED")],
                value.or(Some(OsStr::new("1")))
            );
            assert_eq!(env.len(), 2);
        }
        assert!(command(&[], visible, Path::new("/work"), None, &[]).is_err());
        assert!(command(&[OsString::new()], visible, Path::new("/work"), None, &[]).is_err());
    }
}
