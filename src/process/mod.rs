//! Single-command supervision. Call from a dedicated process with no other children.

mod linux;

use std::{
    collections::HashSet,
    ffi::{OsStr, OsString},
    future::{Future, pending, ready},
    io,
    path::Path,
    process::Stdio,
    time::Duration,
};

use tokio::{
    process::{Child, Command},
    task::JoinSet,
    time::{Instant, MissedTickBehavior},
};

use crate::{
    config::ProcessConfig,
    gpu::GpuSnapshot,
    logging::{LogFailure, LoggingHandle, OutputStream, TrainingLog, stderr_fallback},
    notifications::Notifications,
    outcome::{CancelSignal, RunOutcome},
};

const REAP_INTERVAL: Duration = Duration::from_millis(50);

struct OwnedChild {
    child: Child,
    pid: libc::pid_t,
    armed: bool,
    _scope: linux::ChildScope,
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
    outcome: RunOutcome,
    signal: libc::c_int,
    deadline: Instant,
    forced: bool,
    signalled: HashSet<libc::pid_t>,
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
    outcome: RunOutcome,
    signal: libc::c_int,
    grace: Duration,
) -> io::Result<()> {
    if let Some(current) = stop {
        if matches!(outcome, RunOutcome::ToolError) {
            current.outcome = outcome;
        }
        return Ok(());
    }
    let deadline = Instant::now()
        .checked_add(grace)
        .unwrap_or_else(Instant::now);
    *stop = Some(Stop {
        outcome,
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
    gpus: &[GpuSnapshot],
    cwd: &Path,
    python_unbuffered: Option<&OsStr>,
) -> io::Result<Command> {
    let Some((program, args)) = args.split_first() else {
        return Err(io::Error::other("missing training command"));
    };
    if program.is_empty() || gpus.is_empty() {
        return Err(io::Error::other(
            "training needs a command and selected GPUs",
        ));
    }
    let visible = gpus
        .iter()
        .map(|gpu| gpu.device.uuid.as_str())
        .collect::<Vec<_>>()
        .join(",");
    let mut command = Command::new(program);
    command
        .args(args)
        .current_dir(cwd)
        .env("CUDA_VISIBLE_DEVICES", visible)
        .env(
            "PYTHONUNBUFFERED",
            python_unbuffered.unwrap_or_else(|| OsStr::new("1")),
        )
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
    let mut command = match command(args, &gpus, cwd, python_unbuffered.as_deref()) {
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
    let scope = match linux::ChildScope::enter() {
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
    let mut child = OwnedChild {
        child,
        pid,
        armed: true,
        _scope: scope,
    };
    let started = Instant::now();
    let mut diagnostic = None;
    let mut stop = None;
    if let Err(error) = log.record_started(pid as u32) {
        notifications.fault("cannot record training start in the log");
        stderr_fallback(&error);
        diagnostic = Some(error.to_string());
        if let Err(error) = begin_stop(
            &child,
            &mut stop,
            RunOutcome::ToolError,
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

    while !processes_done || !readers.is_empty() {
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
            signal = &mut cancelled, if stop.is_none() => {
                if let Err(error) = begin_stop(&child, &mut stop, RunOutcome::Cancelled(signal), signal_number(signal), settings.termination_grace) {
                    fault = Some(format!("cannot signal training group: {error}"));
                }
            }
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
                RunOutcome::ToolError,
                libc::SIGTERM,
                settings.termination_grace,
            ) {
                stderr_fallback(error);
            }
        }
    }

    // All signaling is over. Only now reap the group leader and permit PID reuse.
    child.armed = false;
    let outcome = match child.child.wait().await {
        Ok(status) => stop.map_or(RunOutcome::Training(status), |stop| stop.outcome),
        Err(error) => {
            notifications.fault("cannot reap training process");
            diagnostic.get_or_insert_with(|| format!("cannot reap training: {error}"));
            RunOutcome::ToolError
        }
    };
    drop(child);
    if let Some(message) = diagnostic {
        report(&logging, message).await;
    }
    finish(&log, &logging, outcome, started.elapsed(), notifications).await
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
    use crate::gpu::{GpuIdentity, GpuMetrics};
    use std::os::unix::ffi::OsStringExt;

    #[test]
    fn launch_configuration_preserves_args_cwd_and_explicit_python_settings() {
        let gpus = vec![3, 1]
            .into_iter()
            .map(|index| GpuSnapshot {
                device: GpuIdentity {
                    index,
                    uuid: format!("GPU-{index}"),
                },
                metrics: GpuMetrics {
                    free_memory_bytes: 1,
                    total_memory_bytes: 1,
                    utilization_percent: 0,
                },
            })
            .collect::<Vec<_>>();
        let args = vec![
            OsString::from("python3"),
            OsString::from(""),
            OsString::from("a b;$HOME"),
            OsString::from_vec(vec![0xff]),
        ];
        for value in [None, Some(OsStr::new("0")), Some(OsStr::new(""))] {
            let command = command(&args, &gpus, Path::new("/work"), value).unwrap();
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
        assert!(command(&[], &gpus, Path::new("/work"), None).is_err());
        assert!(command(&args, &[], Path::new("/work"), None).is_err());
    }
}
