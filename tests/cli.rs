#[path = "support/mod.rs"]
mod support;

#[cfg(test)]
mod tests {
    use super::support::{self, Reply, Server};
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
    fn monitoring_phase_persists_tool_logs_without_starting_training() {
        let temp = tempfile::tempdir().unwrap();
        let receiver = Server::new(vec![]);
        fs::write(
            temp.path().join("gpu-watcher.toml"),
            MINIMAL.replace(
                "https://bark.example.invalid/secret-device-key",
                &receiver.url,
            ),
        )
        .unwrap();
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
        let expected = if output.status.code() == Some(124) {
            "wait_timed_out"
        } else {
            "tool_error"
        };
        assert_eq!(support::events(&receiver), [expected]);
        assert!(!stderr.contains("secret-device-key"));
        assert!(!temp.path().join("training-started").exists());
        let log = fs::read_to_string(temp.path().join("logs/tool/watcher.jsonl")).unwrap();
        let records: Vec<serde_json::Value> = log
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert!(!records.is_empty());
        assert!(
            records
                .iter()
                .all(|record| record["span"]["task_name"] == "experiment-a")
        );
        assert_eq!(records.last().unwrap()["event"], "watcher_finished");
        assert!(!log.contains("secret-device-key"));
        assert!(!log.contains("touch training-started"));
        assert!(!temp.path().join("logs/training").exists());
    }

    #[test]
    fn explicit_config_path_overrides_the_default_file() {
        let work = tempfile::tempdir().unwrap();
        let settings = tempfile::tempdir().unwrap();
        fs::write(work.path().join("gpu-watcher.toml"), "not valid TOML").unwrap();
        let config = settings.path().join("custom.toml");
        let receiver = Server::new(vec![]);
        fs::write(
            &config,
            MINIMAL.replace(
                "https://bark.example.invalid/secret-device-key",
                &receiver.url,
            ),
        )
        .unwrap();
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
        assert!(settings.path().join("logs/tool/watcher.jsonl").is_file());
        assert!(!settings.path().join("logs/training").exists());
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

    #[test]
    fn logging_initialization_failure_stops_before_gpu_wait_or_training() {
        let temp = tempfile::tempdir().unwrap();
        let receiver = Server::new(vec![]);
        fs::write(
            temp.path().join("gpu-watcher.toml"),
            MINIMAL.replace(
                "https://bark.example.invalid/secret-device-key",
                &receiver.url,
            ),
        )
        .unwrap();
        fs::write(temp.path().join("logs"), "preserve this file").unwrap();
        let output = binary()
            .current_dir(temp.path())
            .args(["--", "sh", "-c", "touch must-not-run"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("initialize tool log"));
        assert_eq!(support::events(&receiver), ["tool_error"]);
        assert!(
            receiver.requests()[0].body["body"]
                .as_str()
                .unwrap()
                .contains("cannot initialize tool logging")
        );
        assert!(!stderr.contains("configuration validated"));
        assert!(!stderr.contains("secret-device-key"));
        assert!(!temp.path().join("must-not-run").exists());
        assert_eq!(
            fs::read_to_string(temp.path().join("logs")).unwrap(),
            "preserve this file"
        );
    }

    #[test]
    fn http_failure_diagnostics_are_logged_without_endpoint_or_response_secrets() {
        let receiver = Server::new(vec![
            Reply {
                status: 503,
                body: "secret-device-key".into(),
                ..Reply::default()
            };
            2
        ]);
        let temp = tempfile::tempdir().unwrap();
        fs::write(
            temp.path().join("gpu-watcher.toml"),
            MINIMAL.replace(
                "https://bark.example.invalid/secret-device-key",
                &receiver.url,
            ),
        )
        .unwrap();
        let output = binary()
            .current_dir(temp.path())
            .args(["--", "sh", "-c", "touch must-not-run"])
            .output()
            .unwrap();
        assert!(matches!(output.status.code(), Some(1 | 2 | 124)));
        assert_eq!(receiver.requests().len(), 2);
        let log = fs::read_to_string(temp.path().join("logs/tool/watcher.jsonl")).unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        for diagnostic in [log.as_str(), stderr.as_ref()] {
            assert!(
                diagnostic.contains("Bark endpoint 1 failed after 2 attempt(s): HTTP status 503")
            );
            assert!(!diagnostic.contains("secret-device-key"));
            assert!(!diagnostic.contains(&receiver.url));
        }
        assert!(!temp.path().join("must-not-run").exists());
    }
}
