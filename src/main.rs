use clap::Parser;
use gpu_watcher::{cli::Cli, config::Config, outcome::RunOutcome};
use std::process::ExitCode;

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Err(error) = cli.validate() {
        error.exit();
    }

    if let Err(error) = Config::load(&cli.config) {
        eprintln!("gpu-watcher: {error}");
        return RunOutcome::ConfigurationError.exit_code().into();
    }

    // TODO(P2-P5): connect GPU waiting, logging, process supervision and notifications.
    // A phase-one build must never launch an unmonitored command or report success.
    eprintln!(
        "gpu-watcher: configuration validated; training execution is not implemented \
         in this P1 build (pending P2-P5)"
    );
    RunOutcome::ToolError.exit_code().into()
}
