use clap::Parser;
use gpu_watcher::{
    cli::Cli,
    config::Config,
    gpu::{NvmlSource, PollStatus},
    logging::{Logging, stderr_fallback},
    notifications::Notifications,
    outcome::{CancelSignal, RunOutcome},
    process::{run_training, run_warm_training},
    wait::{WaitResult, wait_for_gpus},
};
use std::{ffi::OsString, path::PathBuf, process::ExitCode, time::Duration};
use tokio::signal::unix::{SignalKind, signal};

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Err(error) = cli.validate() {
        error.exit();
    }

    let config = match Config::load(&cli.config) {
        Ok(config) => config,
        Err(error) => {
            stderr_fallback(error);
            return RunOutcome::ConfigurationError.exit_code().into();
        }
    };
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            stderr_fallback(format_args!("cannot initialize runtime: {error}"));
            return RunOutcome::ToolError.exit_code().into();
        }
    };
    let outcome = runtime.block_on(run(config, cli));
    // A blocked NVML C call must not delay cancellation or notification shutdown.
    runtime.shutdown_timeout(Duration::ZERO);
    outcome.exit_code().into()
}

async fn run(config: Config, cli: Cli) -> RunOutcome {
    let mut notifications =
        Notifications::new(&config.notifications, &cli.task_name(), &config.gpu);
    let cwd = match std::env::current_dir() {
        Ok(cwd) => cwd,
        Err(error) => {
            stderr_fallback(format_args!(
                "cannot resolve training working directory: {error}"
            ));
            notifications.fault("cannot resolve training working directory");
            return finalize(None, &mut notifications, RunOutcome::ToolError).await;
        }
    };
    let logging = match Logging::start(&config.logging, &cli.task_name()) {
        Ok(logging) => logging,
        Err(error) => {
            stderr_fallback(error);
            notifications.fault("cannot initialize tool logging");
            return finalize(None, &mut notifications, RunOutcome::ToolError).await;
        }
    };
    if let Err(error) = tracing::dispatcher::set_global_default(logging.dispatch().clone()) {
        stderr_fallback(format_args!("cannot install tracing: {error}"));
        notifications.fault("cannot initialize tracing");
        return finalize(Some(logging), &mut notifications, RunOutcome::ToolError).await;
    }
    let run_span = logging.span().clone();
    let _entered = run_span.enter();
    let outcome = monitor(config, cli.command, cwd, &logging, &mut notifications).await;
    tracing::info!(
        event = "watcher_finished",
        outcome = outcome.kind(),
        exit_code = outcome.exit_code(),
        "GPU watcher finished"
    );
    finalize(Some(logging), &mut notifications, outcome).await
}

async fn finalize(
    logging: Option<Logging>,
    notifications: &mut Notifications,
    mut outcome: RunOutcome,
) -> RunOutcome {
    notifications.complete(outcome);
    if let Some(logging) = &logging {
        tokio::select! {
            biased;
            error = logging.failed() => {
                stderr_fallback(error);
                outcome = RunOutcome::ToolError;
                notifications.fault("tool logging failed during notification cleanup");
                notifications.settle().await;
            }
            () = notifications.settle() => {}
        }
    } else {
        notifications.settle().await;
    }
    // Delivery diagnostics cannot block process supervision. They are collected
    // until cleanup and then written through the normal tracing formatter.
    for failure in notifications.take_failures() {
        notification_warning(logging.as_ref(), "notification_failed", failure.to_string()).await;
    }
    if notifications.expired() {
        notification_warning(
            logging.as_ref(),
            "notification_deadline",
            "Bark shutdown budget exhausted; pending requests cancelled".into(),
        )
        .await;
    }
    if let Some(logging) = logging {
        let closed = tokio::task::spawn_blocking(move || logging.shutdown()).await;
        if !matches!(closed, Ok(Ok(()))) {
            stderr_fallback(format_args!("logging shutdown failed: {closed:?}"));
            outcome = RunOutcome::ToolError;
            notifications.phase("logging shutdown");
            notifications
                .fault("tool log finalization failed; overrides any earlier training result");
            // A late fault gets only the remainder of the original budget.
            notifications.settle().await;
        }
    }
    for failure in notifications.take_failures() {
        stderr_fallback(failure);
    }
    notifications.close().await;
    outcome
}

async fn notification_warning(logging: Option<&Logging>, event: &'static str, message: String) {
    if let Some(logging) = logging {
        let fallback = message.clone();
        if logging
            .handle()
            .event(move || tracing::warn!(event, "{message}"))
            .await
            .is_err()
        {
            stderr_fallback(fallback);
        }
    } else {
        stderr_fallback(message);
    }
}

async fn monitor(
    config: Config,
    command: Vec<OsString>,
    cwd: PathBuf,
    logging: &Logging,
    notifications: &mut Notifications,
) -> RunOutcome {
    notifications.phase("waiting for GPUs");
    let (mut interrupt, mut terminate) = match (
        signal(SignalKind::interrupt()),
        signal(SignalKind::terminate()),
    ) {
        (Ok(interrupt), Ok(terminate)) => (interrupt, terminate),
        (Err(error), _) | (_, Err(error)) => {
            notifications.fault("cannot install cancellation signal handlers");
            tracing::error!(event = "signal_setup_failed", error = %error, "cannot install signal handlers");
            return RunOutcome::ToolError;
        }
    };
    let cancelled = async {
        tokio::select! {
            biased;
            _ = interrupt.recv() => CancelSignal::Interrupt,
            _ = terminate.recv() => CancelSignal::Terminate,
        }
    };
    tokio::pin!(cancelled);
    if let Some(warm) = &config.warm {
        tracing::info!(
            event = "watcher_started",
            "configuration validated; starting warm-mode training workers"
        );
        return run_warm_training(
            &command,
            warm,
            config.gpu,
            &config.watch,
            &cwd,
            &config.process,
            logging.handle(),
            cancelled.as_mut(),
            notifications,
            NvmlSource::new,
        )
        .await;
    }
    tracing::info!(
        event = "watcher_started",
        "configuration validated; waiting for training GPUs"
    );
    let mut previous: Option<PollStatus> = None;
    let required = config.gpu.count.get();
    let waiting = wait_for_gpus(
        NvmlSource::new,
        config.gpu,
        &config.watch,
        &mut cancelled,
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
    );
    let result = tokio::select! {
        biased;
        error = logging.failed() => {
            notifications.fault("logging failed while waiting for GPUs");
            stderr_fallback(format_args!("logging failed while waiting: {error}"));
            return RunOutcome::ToolError;
        }
        result = waiting => result,
    };
    match result {
        Ok(WaitResult::Ready(selected)) => {
            for gpu in &selected {
                tracing::info!(event = "gpu_selected", gpu_index = gpu.device.index, gpu_uuid = %gpu.device.uuid,
                    free_memory_bytes = gpu.metrics.free_memory_bytes, utilization_percent = gpu.metrics.utilization_percent,
                    "selected GPU {} ({}) free_memory_bytes={} utilization={}%",
                    gpu.device.index,
                    gpu.device.uuid,
                    gpu.metrics.free_memory_bytes,
                    gpu.metrics.utilization_percent
                );
            }
            run_training(
                &command,
                selected,
                &cwd,
                &config.process,
                logging.handle(),
                cancelled.as_mut(),
                notifications,
            )
            .await
        }
        Ok(WaitResult::Cancelled(signal)) => {
            tracing::info!(event = "cancelled", signal = ?signal, "cancelled while waiting for GPUs");
            RunOutcome::Cancelled(signal)
        }
        Ok(WaitResult::TimedOut) => {
            tracing::warn!(event = "wait_timed_out", "timed out waiting for GPUs");
            RunOutcome::WaitTimedOut
        }
        Err(error) => {
            notifications.fault(if error.is_configuration_error() {
                "invalid GPU candidates or insufficient candidate count"
            } else {
                "cannot read required GPU state"
            });
            tracing::error!(event = "gpu_failed", error = %error, "{error}");
            if error.is_configuration_error() {
                RunOutcome::ConfigurationError
            } else {
                RunOutcome::ToolError
            }
        }
    }
}
