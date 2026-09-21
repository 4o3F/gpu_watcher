use clap::Parser;
use gpu_watcher::{
    cli::Cli,
    config::Config,
    gpu::{NvmlSource, PollStatus},
    outcome::{CancelSignal, RunOutcome},
    wait::{WaitResult, wait_for_gpus},
};
use std::{process::ExitCode, time::Duration};
use tokio::signal::unix::{SignalKind, signal};

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Err(error) = cli.validate() {
        error.exit();
    }

    let config = match Config::load(&cli.config) {
        Ok(config) => config,
        Err(error) => {
            eprintln!("gpu-watcher: {error}");
            return RunOutcome::ConfigurationError.exit_code().into();
        }
    };
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            eprintln!("gpu-watcher: cannot initialize runtime: {error}");
            return RunOutcome::ToolError.exit_code().into();
        }
    };
    let outcome = runtime.block_on(monitor(config));
    // NVML C calls cannot be interrupted. A timed-out/cancelled read must not make
    // runtime shutdown wait indefinitely for a detached blocking driver job.
    runtime.shutdown_timeout(Duration::ZERO);
    outcome.exit_code().into()
}

async fn monitor(config: Config) -> RunOutcome {
    let (mut interrupt, mut terminate) = match (
        signal(SignalKind::interrupt()),
        signal(SignalKind::terminate()),
    ) {
        (Ok(interrupt), Ok(terminate)) => (interrupt, terminate),
        (Err(error), _) | (_, Err(error)) => {
            eprintln!("gpu-watcher: cannot install signal handlers: {error}");
            return RunOutcome::ToolError;
        }
    };
    eprintln!(
        "gpu-watcher: configuration validated; P2 monitors GPUs only; \
         training, persistent logs and Bark are not implemented yet"
    );
    let cancelled = async {
        tokio::select! {
            biased;
            _ = interrupt.recv() => CancelSignal::Interrupt,
            _ = terminate.recv() => CancelSignal::Terminate,
        }
    };
    let mut previous: Option<PollStatus> = None;
    let required = config.gpu.count.get();
    let result = wait_for_gpus(
        NvmlSource::new,
        config.gpu,
        &config.watch,
        cancelled,
        |status| {
            if previous != Some(status) {
                eprintln!(
                    "gpu-watcher: waiting for GPUs ({}/{} candidates meet thresholds; need {})",
                    status.eligible, status.candidates, required
                );
                previous = Some(status);
            }
        },
    )
    .await;
    match result {
        Ok(WaitResult::Ready(selected)) => {
            for gpu in &selected {
                eprintln!(
                    "gpu-watcher: selected GPU {} ({}) free_memory_bytes={} utilization={}%",
                    gpu.device.index,
                    gpu.device.uuid,
                    gpu.metrics.free_memory_bytes,
                    gpu.metrics.utilization_percent
                );
            }
            // TODO(P3-P5): create reliable logs, launch the command and send notifications.
            eprintln!(
                "gpu-watcher: GPU requirements met; training execution is not implemented in this P2 build"
            );
            RunOutcome::ToolError
        }
        Ok(WaitResult::Cancelled(signal)) => {
            eprintln!("gpu-watcher: cancelled while waiting for GPUs");
            RunOutcome::Cancelled(signal)
        }
        Ok(WaitResult::TimedOut) => {
            eprintln!("gpu-watcher: timed out waiting for GPUs");
            RunOutcome::WaitTimedOut
        }
        Err(error) => {
            eprintln!("gpu-watcher: {error}");
            if error.is_configuration_error() {
                RunOutcome::ConfigurationError
            } else {
                RunOutcome::ToolError
            }
        }
    }
}
