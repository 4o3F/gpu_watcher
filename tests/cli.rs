#[cfg(test)]
mod tests {
    use std::{fs, process::Command};

    const MINIMAL: &str = r#"
[gpu]
count = 1
min_free_memory_mib = 1000000000
[watch]
timeout_secs = 0.03
[notifications]
bark_urls = ["https://bark.example.invalid/secret-device-key"]
"#;

    fn binary() -> Command {
        Command::new(env!("CARGO_BIN_EXE_gpu-watcher"))
    }

    #[test]
    fn help_and_version_succeed_without_a_configuration_file() {
        let temp = tempfile::tempdir().unwrap();
        for flag in ["--help", "--version"] {
            let output = binary()
                .current_dir(temp.path())
                .args(["--config", "does-not-exist.toml", flag])
                .output()
                .unwrap();
            assert!(output.status.success());
            assert!(output.stderr.is_empty());
            assert!(String::from_utf8_lossy(&output.stdout).contains("gpu-watcher"));
        }
        assert_eq!(fs::read_dir(temp.path()).unwrap().count(), 0);
    }

    #[test]
    fn monitoring_phase_does_not_run_training_or_create_logs() {
        let temp = tempfile::tempdir().unwrap();
        fs::write(temp.path().join("gpu-watcher.toml"), MINIMAL).unwrap();
        let output = binary()
            .current_dir(temp.path())
            .args([
                "--name",
                "experiment-a",
                "--",
                "sh",
                "-c",
                "touch training-started",
            ])
            .output()
            .unwrap();
        // This test needs no GPU: initialization can fail, no GPUs can exist, or the wait can time out.
        assert!(matches!(output.status.code(), Some(1 | 2 | 124)));
        assert!(output.stdout.is_empty());
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("configuration validated"));
        assert!(stderr.contains("P2"));
        assert!(!stderr.contains("secret-device-key"));
        assert!(!temp.path().join("training-started").exists());
        assert!(!temp.path().join("logs").exists());
    }

    #[test]
    fn explicit_config_path_overrides_the_default_file() {
        let work = tempfile::tempdir().unwrap();
        let settings = tempfile::tempdir().unwrap();
        fs::write(work.path().join("gpu-watcher.toml"), "not valid TOML").unwrap();
        let config = settings.path().join("custom.toml");
        fs::write(&config, MINIMAL).unwrap();
        let output = binary()
            .current_dir(work.path())
            .arg("--config")
            .arg(config)
            .args(["--", "python", "train.py"])
            .output()
            .unwrap();
        assert!(matches!(output.status.code(), Some(1 | 2 | 124)));
        assert!(String::from_utf8_lossy(&output.stderr).contains("configuration validated"));
        assert!(!work.path().join("logs").exists());
        assert!(!settings.path().join("logs").exists());
    }

    #[test]
    fn invalid_configuration_and_missing_files_exit_two_without_leaking_secrets() {
        let temp = tempfile::tempdir().unwrap();
        let config = temp.path().join("gpu-watcher.toml");
        for input in [
            None,
            Some(MINIMAL.replace("count = 1", "count = 'secret-device-key'")),
            Some(MINIMAL.replace(
                "[notifications]",
                "[notifications]\nsecret-device-key = true",
            )),
            Some(MINIMAL.replace("https://bark.example.invalid", "ftp://bark.example.invalid")),
        ] {
            if let Some(input) = input {
                fs::write(&config, input).unwrap();
            }
            let output = binary()
                .current_dir(temp.path())
                .args(["--", "python"])
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(2));
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert!(!stderr.contains("secret-device-key"));
            assert!(!stderr.contains("configuration validated"));
        }
    }

    #[test]
    fn invalid_command_boundaries_fail_before_loading_configuration() {
        let temp = tempfile::tempdir().unwrap();
        for args in [
            vec!["python", "train.py"],
            vec!["--"],
            vec!["--", ""],
            vec!["--gpus", "2", "--", "python"],
        ] {
            let output = binary()
                .current_dir(temp.path())
                .args(args)
                .output()
                .unwrap();
            assert_eq!(output.status.code(), Some(2));
            assert!(!String::from_utf8_lossy(&output.stderr).contains("cannot read configuration"));
        }
    }
}
