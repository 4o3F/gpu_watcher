use std::{os::unix::process::ExitStatusExt, process::ExitStatus};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CancelSignal {
    Interrupt,
    Terminate,
}

/// The result category is kept independently of the numeric process exit code.
/// A training program can itself return any of the tool's reserved exit numbers.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RunOutcome {
    Training(ExitStatus),
    Cancelled(CancelSignal),
    WaitTimedOut,
    ConfigurationError,
    ToolError,
}

impl RunOutcome {
    pub fn exit_code(self) -> u8 {
        match self {
            Self::Training(status) => status
                .code()
                .or_else(|| status.signal().map(|signal| 128 + signal))
                .and_then(|code| u8::try_from(code).ok())
                .unwrap_or(1),
            Self::Cancelled(CancelSignal::Interrupt) => 130,
            Self::Cancelled(CancelSignal::Terminate) => 143,
            Self::WaitTimedOut => 124,
            Self::ConfigurationError => 2,
            Self::ToolError => 1,
        }
    }

    pub fn kind(self) -> &'static str {
        match self {
            Self::Training(status) if status.success() => "training_succeeded",
            Self::Training(_) => "training_failed",
            Self::Cancelled(_) => "cancelled",
            Self::WaitTimedOut => "wait_timed_out",
            Self::ConfigurationError => "configuration_error",
            Self::ToolError => "tool_error",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserves_training_exit_codes_and_signal_results() {
        for (raw_status, code, kind) in [
            (0, 0, "training_succeeded"),
            (42 << 8, 42, "training_failed"),
            (255 << 8, 255, "training_failed"),
            (9, 137, "training_failed"),
            (15, 143, "training_failed"),
        ] {
            let outcome = RunOutcome::Training(ExitStatus::from_raw(raw_status));
            assert_eq!(outcome.exit_code(), code);
            assert_eq!(outcome.kind(), kind);
        }
    }

    #[test]
    fn distinguishes_cancel_timeout_configuration_and_tool_errors() {
        for (outcome, code, kind) in [
            (
                RunOutcome::Cancelled(CancelSignal::Interrupt),
                130,
                "cancelled",
            ),
            (
                RunOutcome::Cancelled(CancelSignal::Terminate),
                143,
                "cancelled",
            ),
            (RunOutcome::WaitTimedOut, 124, "wait_timed_out"),
            (RunOutcome::ConfigurationError, 2, "configuration_error"),
            (RunOutcome::ToolError, 1, "tool_error"),
        ] {
            assert_eq!(outcome.exit_code(), code);
            assert_eq!(outcome.kind(), kind);
        }
        let training = RunOutcome::Training(ExitStatus::from_raw(1 << 8));
        assert_eq!(training.exit_code(), RunOutcome::ToolError.exit_code());
        assert_ne!(training.kind(), RunOutcome::ToolError.kind());
    }
}
