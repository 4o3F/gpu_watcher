#[path = "support/mod.rs"]
mod support;

#[cfg(test)]
mod tests {
    use std::{
        fs,
        io::{BufRead, BufReader, Read},
        process::{Command, Stdio},
    };

    use super::support::{self, Server};

    use gpu_watcher::{
        config::DeviceSelector,
        gpu::{GpuSource, NvmlSource},
    };

    fn first_gpu_uuid() -> String {
        let mut source = NvmlSource::new().expect("a working NVIDIA driver is required");
        let device = source.resolve(&DeviceSelector::Index(0)).unwrap();
        let metrics = source.sample(&device).unwrap();
        assert!(metrics.total_memory_bytes > 0);
        assert!(metrics.free_memory_bytes <= metrics.total_memory_bytes);
        assert!(metrics.utilization_percent <= 100);
        println!(
            "NVML read-only sample: GPU {}, free={} bytes, utilization={}%",
            device.index, metrics.free_memory_bytes, metrics.utilization_percent
        );
        device.uuid
    }

    fn config(selectors: &str, min_free_mib: u64, endpoint: &str) -> String {
        format!(
            r#"
[gpu]
count = 1
min_free_memory_mib = {min_free_mib}
max_utilization_percent = 100
{selectors}
[watch]
poll_interval_secs = 0.1
timeout_secs = 5
[notifications]
bark_urls = ["{endpoint}"]
"#
        )
    }

    fn binary() -> Command {
        Command::new(env!("CARGO_BIN_EXE_gpu-watcher"))
    }

    #[test]
    #[ignore = "read-only NVML plus a CPU-only command; requires a GPU with at least 1 MiB free"]
    fn real_nvml_selection_launches_once_with_selected_cuda_devices() {
        let uuid = first_gpu_uuid();
        let receiver = Server::new(vec![]);
        for selectors in [String::new(), format!("devices = [\"{uuid}\"]")] {
            let temp = tempfile::tempdir().unwrap();
            let work = temp.path().join("work");
            let settings = temp.path().join("settings");
            fs::create_dir(&work).unwrap();
            fs::create_dir(&settings).unwrap();
            let config_path = settings.join("gpu-watcher.toml");
            fs::write(&config_path, config(&selectors, 1, &receiver.url)).unwrap();
            let script = "import json,os,pathlib; pathlib.Path('started').open('a').write('x'); print(json.dumps({'cuda':os.environ['CUDA_VISIBLE_DEVICES'],'cwd':os.getcwd()}))";
            let output = binary()
                .current_dir(&work)
                .env("CUDA_VISIBLE_DEVICES", "")
                .arg("--config")
                .arg(&config_path)
                .args(["--", "python3", "-c", script])
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(0), "{stderr}");
            assert!(stderr.contains("selected GPU"), "{stderr}");
            if !selectors.is_empty() {
                assert!(stderr.contains(&uuid), "{stderr}");
            }
            let environment: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(environment["cwd"], work.to_string_lossy().as_ref());
            assert_ne!(environment["cuda"], "");
            if !selectors.is_empty() {
                assert_eq!(environment["cuda"], uuid);
            }
            assert!(!stderr.contains("secret-device-key"));
            assert_eq!(fs::read(work.join("started")).unwrap(), b"x");
            assert!(!work.join("logs").exists());
            assert!(settings.join("logs/tool/watcher.jsonl").is_file());
            let directories = fs::read_dir(settings.join("logs/training"))
                .unwrap()
                .map(Result::unwrap)
                .collect::<Vec<_>>();
            assert_eq!(directories.len(), 1);
            let records: Vec<serde_json::Value> =
                fs::read_to_string(directories[0].path().join("training.jsonl"))
                    .unwrap()
                    .lines()
                    .map(|line| serde_json::from_str(line).unwrap())
                    .collect();
            assert_eq!(records.last().unwrap()["outcome"], "training_succeeded");
            assert_eq!(
                records
                    .iter()
                    .find(|record| record["event"] == "gpu_selected")
                    .unwrap()["gpu_uuid"],
                environment["cuda"]
            );
        }
        assert_eq!(
            support::events(&receiver),
            [
                "training_started",
                "training_succeeded",
                "training_started",
                "training_succeeded"
            ]
        );
    }

    #[test]
    #[ignore = "read-only live NVML verification; requires a working NVIDIA GPU"]
    fn real_nvml_read_only_rejects_physical_index_uuid_aliases() {
        let uuid = first_gpu_uuid();
        let receiver = Server::new(vec![]);
        let temp = tempfile::tempdir().unwrap();
        fs::write(
            temp.path().join("gpu-watcher.toml"),
            config(&format!("devices = [0, \"{uuid}\"]"), 1, &receiver.url),
        )
        .unwrap();
        let output = binary()
            .current_dir(temp.path())
            .args(["--", "true"])
            .output()
            .unwrap();
        assert_eq!(support::events(&receiver), ["tool_error"]);
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains("same physical GPU"));
    }

    #[test]
    #[ignore = "read-only live NVML verification with signals sent only to the test's own child"]
    fn real_nvml_read_only_wait_can_be_cancelled_by_sigint_or_sigterm() {
        let uuid = first_gpu_uuid();
        let receiver = Server::new(vec![]);
        for (signal, code) in [("-INT", 130), ("-TERM", 143)] {
            let temp = tempfile::tempdir().unwrap();
            fs::write(
                temp.path().join("gpu-watcher.toml"),
                config(
                    &format!("devices = [\"{uuid}\"]"),
                    1000000000,
                    &receiver.url,
                ),
            )
            .unwrap();
            let mut child = binary()
                .current_dir(temp.path())
                .args(["--", "true"])
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let mut reader = BufReader::new(child.stderr.take().unwrap());
            let mut startup = String::new();
            loop {
                let mut line = String::new();
                if reader.read_line(&mut line).unwrap() == 0 {
                    break;
                }
                let waiting = line.contains("waiting for GPUs (");
                startup.push_str(&line);
                if waiting {
                    break;
                }
            }
            if !startup.contains("waiting for GPUs (") {
                let _ = child.wait();
                panic!("GPU wait did not start: {startup}");
            }
            assert!(
                Command::new("kill")
                    .arg(signal)
                    .arg(child.id().to_string())
                    .status()
                    .unwrap()
                    .success()
            );
            let mut remaining = String::new();
            reader.read_to_string(&mut remaining).unwrap();
            assert_eq!(child.wait().unwrap().code(), Some(code));
            assert!(remaining.contains("cancelled while waiting"), "{remaining}");
            assert!(temp.path().join("logs/tool/watcher.jsonl").is_file());
            assert!(!temp.path().join("logs/training").exists());
        }
        assert_eq!(support::events(&receiver), ["cancelled", "cancelled"]);
    }

    #[test]
    #[ignore = "read-only GPU selection and signal forwarding to a CPU-only script"]
    fn real_nvml_running_command_receives_cancellation_after_gpu_wait() {
        let uuid = first_gpu_uuid();
        let receiver = Server::new(vec![]);
        for (signal, code, expected) in [
            ("-INT", 130, b"2".as_slice()),
            ("-TERM", 143, b"15".as_slice()),
        ] {
            let temp = tempfile::tempdir().unwrap();
            fs::write(
                temp.path().join("gpu-watcher.toml"),
                config(&format!("devices = [\"{uuid}\"]"), 1, &receiver.url),
            )
            .unwrap();
            let script = "import os,pathlib,signal,sys,time\ndef stop(n,f):\n os.write(1,str(n).encode()); sys.exit(0)\nsignal.signal(signal.SIGINT,stop)\nsignal.signal(signal.SIGTERM,stop)\npathlib.Path('ready').write_text('ready')\nwhile True: time.sleep(1)";
            let mut child = binary()
                .current_dir(temp.path())
                .args(["--", "python3", "-c", script])
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap();
            let start = std::time::Instant::now();
            while !temp.path().join("ready").exists()
                && start.elapsed() < std::time::Duration::from_secs(5)
            {
                if child.try_wait().unwrap().is_some() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            if !temp.path().join("ready").exists() {
                let _ = child.kill();
                let output = child.wait_with_output().unwrap();
                panic!(
                    "command did not start: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
            }
            assert!(
                Command::new("kill")
                    .arg(signal)
                    .arg(child.id().to_string())
                    .status()
                    .unwrap()
                    .success()
            );
            let output = child.wait_with_output().unwrap();
            assert_eq!(
                output.status.code(),
                Some(code),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert_eq!(output.stdout, expected);
            let directory = fs::read_dir(temp.path().join("logs/training"))
                .unwrap()
                .next()
                .unwrap()
                .unwrap();
            let records: Vec<serde_json::Value> =
                fs::read_to_string(directory.path().join("training.jsonl"))
                    .unwrap()
                    .lines()
                    .map(|line| serde_json::from_str(line).unwrap())
                    .collect();
            assert_eq!(records.last().unwrap()["outcome"], "cancelled");
            assert_eq!(records.last().unwrap()["exit_code"], code);
        }
        assert_eq!(
            support::events(&receiver),
            [
                "training_started",
                "cancelled",
                "training_started",
                "cancelled"
            ]
        );
    }
}
