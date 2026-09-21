use clap::Parser;
use gpu_watcher::{
    cli::Cli,
    config::Config,
    gpu::{NvmlSource, PollStatus},
    logging::{Logging, stderr_fallback},
    outcome::{CancelSignal, RunOutcome},
    process::run_training,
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
    let cwd = match std::env::current_dir() {
        Ok(cwd) => cwd,
        Err(error) => {
            stderr_fallback(format_args!(
                "cannot resolve training working directory: {error}"
            ));
            return RunOutcome::ToolError.exit_code().into();
        }
    };
    let logging = match Logging::start(&config.logging, &cli.task_name()) {
        Ok(logging) => logging,
        Err(error) => {
            stderr_fallback(error);
            return RunOutcome::ToolError.exit_code().into();
        }
    };
    if let Err(error) = tracing::dispatcher::set_global_default(logging.dispatch().clone()) {
        stderr_fallback(format_args!("cannot install tracing: {error}"));
        return finish_logging(logging, RunOutcome::ToolError);
    }
    let run_span = logging.span().clone();
    let _entered = run_span.enter();
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            tracing::error!(event = "runtime_failed", error = %error, "cannot initialize runtime");
            return finish_logging(logging, RunOutcome::ToolError);
        }
    };
    let outcome = runtime.block_on(monitor(config, cli.command, cwd, &logging));
    // NVML C calls cannot be interrupted. A timed-out/cancelled read must not make
    // runtime shutdown wait indefinitely for a detached blocking driver job.
    runtime.shutdown_timeout(Duration::ZERO);
    tracing::info!(
        event = "watcher_finished",
        outcome = outcome.kind(),
        exit_code = outcome.exit_code(),
        "GPU watcher finished"
    );
    finish_logging(logging, outcome)
}

fn finish_logging(logging: Logging, outcome: RunOutcome) -> ExitCode {
    if let Err(error) = logging.shutdown() {
        // The failed logger cannot report its own IO failure reliably.
        stderr_fallback(format_args!("logging failed: {error}"));
        return RunOutcome::ToolError.exit_code().into();
    }
    outcome.exit_code().into()
}

async fn monitor(
    config: Config,
    command: Vec<OsString>,
    cwd: PathBuf,
    logging: &Logging,
) -> RunOutcome {
    let (mut interrupt, mut terminate) = match (
        signal(SignalKind::interrupt()),
        signal(SignalKind::terminate()),
    ) {
        (Ok(interrupt), Ok(terminate)) => (interrupt, terminate),
        (Err(error), _) | (_, Err(error)) => {
            tracing::error!(event = "signal_setup_failed", error = %error, "cannot install signal handlers");
            return RunOutcome::ToolError;
        }
    };
    tracing::info!(
        event = "watcher_started",
        "configuration validated; waiting for training GPUs (Bark notifications pending P5)"
    );
    let cancelled = async {
        tokio::select! {
            biased;
            _ = interrupt.recv() => CancelSignal::Interrupt,
            _ = terminate.recv() => CancelSignal::Terminate,
        }
    };
    tokio::pin!(cancelled);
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
            // TODO(P5): send asynchronous start, completion and failure notifications.
            run_training(
                &command,
                selected,
                &cwd,
                &config.process,
                logging.handle(),
                cancelled.as_mut(),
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
            tracing::error!(event = "gpu_failed", error = %error, "{error}");
            if error.is_configuration_error() {
                RunOutcome::ConfigurationError
            } else {
                RunOutcome::ToolError
            }
        }
    }
}
