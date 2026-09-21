use std::{ffi::OsString, path::PathBuf};

use clap::{CommandFactory, Parser, error::ErrorKind};

/// Wait for suitable NVIDIA GPUs and supervise a training command.
#[derive(Parser)]
#[command(name = "gpu-watcher", version)]
pub struct Cli {
    /// TOML configuration file; resource requirements are configured here.
    #[arg(long, value_name = "PATH", default_value = "./gpu-watcher.toml")]
    pub config: PathBuf,

    /// Task name for logs and notifications; defaults to the command's file name.
    #[arg(long, value_name = "NAME", value_parser = parse_task_name)]
    pub name: Option<String>,

    /// Training command and arguments, passed unchanged without an implicit shell.
    #[arg(last = true, required = true, num_args = 1.., value_name = "COMMAND")]
    pub command: Vec<OsString>,
}

impl Cli {
    /// Validate the executable without forbidding empty arguments after it.
    pub fn validate(&self) -> Result<(), clap::Error> {
        if self
            .command
            .first()
            .is_none_or(|program| program.is_empty())
        {
            return Err(Self::command().error(
                ErrorKind::ValueValidation,
                "the training executable after -- must not be empty",
            ));
        }
        Ok(())
    }

    pub fn task_name(&self) -> String {
        self.name.clone().unwrap_or_else(|| {
            self.command
                .first()
                .and_then(|program| std::path::Path::new(program).file_name())
                .map(|name| name.to_string_lossy().into_owned())
                .filter(|name| !name.is_empty())
                .unwrap_or_else(|| "training".into())
        })
    }
}

fn parse_task_name(value: &str) -> Result<String, &'static str> {
    if value.trim().is_empty() || value.chars().any(char::is_control) {
        return Err("task name must be nonblank and contain no control characters");
    }
    Ok(value.to_owned())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::ffi::OsStringExt;

    #[test]
    fn preserves_the_command_boundary_and_arguments() {
        let cli = Cli::try_parse_from([
            "gpu-watcher",
            "--name",
            "实验 A",
            "--config",
            "/tmp/project/config.toml",
            "--",
            "python",
            "train.py",
            "--name",
            "child name",
            "--config",
            "child.toml",
            "--help",
            "",
            "a b",
            "$HOME; echo untouched",
            "--",
        ])
        .unwrap();
        cli.validate().unwrap();
        assert_eq!(cli.task_name(), "实验 A");
        assert_eq!(cli.config, PathBuf::from("/tmp/project/config.toml"));
        assert_eq!(
            cli.command,
            [
                "python",
                "train.py",
                "--name",
                "child name",
                "--config",
                "child.toml",
                "--help",
                "",
                "a b",
                "$HOME; echo untouched",
                "--",
            ]
            .map(OsString::from)
        );
    }

    #[test]
    fn requires_separator_and_command() {
        for args in [
            vec!["gpu-watcher"],
            vec!["gpu-watcher", "--"],
            vec!["gpu-watcher", "python", "train.py"],
            vec!["gpu-watcher", "--gpus", "2", "--", "python"],
        ] {
            assert!(Cli::try_parse_from(args).is_err());
        }
        let cli = Cli::try_parse_from(["gpu-watcher", "--", ""]).unwrap();
        assert!(cli.validate().is_err());
    }

    #[test]
    fn keeps_non_utf8_command_arguments() {
        let argument = OsString::from_vec(vec![b'a', 0xff, b'b']);
        let cli = Cli::try_parse_from([
            OsString::from("gpu-watcher"),
            OsString::from("--"),
            OsString::from("python"),
            argument.clone(),
        ])
        .unwrap();
        assert_eq!(cli.command[1], argument);
    }

    #[test]
    fn defaults_to_local_config_and_command_file_name() {
        let cli = Cli::try_parse_from(["gpu-watcher", "--", "/opt/env/bin/python"]).unwrap();
        assert_eq!(cli.config, PathBuf::from("./gpu-watcher.toml"));
        assert_eq!(cli.task_name(), "python");
    }

    #[test]
    fn rejects_blank_and_control_character_names() {
        for name in ["", "  ", "line\nbreak", "escape\u{1b}"] {
            assert!(Cli::try_parse_from(["gpu-watcher", "--name", name, "--", "python"]).is_err());
        }
    }

    #[test]
    fn help_and_version_do_not_require_a_command() {
        for (arg, kind) in [
            ("--help", ErrorKind::DisplayHelp),
            ("--version", ErrorKind::DisplayVersion),
        ] {
            let error = Cli::try_parse_from(["gpu-watcher", arg]).err().unwrap();
            assert_eq!(error.kind(), kind);
            assert_eq!(error.exit_code(), 0);
        }
    }
}
