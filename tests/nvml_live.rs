#[cfg(test)]
mod tests {
    use std::{
        fs,
        io::{BufRead, BufReader, Read},
        process::{Command, Stdio},
    };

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

    fn config(selectors: &str, min_free_mib: u64) -> String {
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
bark_urls = ["https://bark.example.invalid/do-not-send"]
"#
        )
    }

    fn binary() -> Command {
        Command::new(env!("CARGO_BIN_EXE_gpu-watcher"))
    }

    #[test]
    #[ignore = "read-only live NVML verification; requires a GPU with at least 1 MiB free"]
    fn real_nvml_read_only_selection_ignores_parent_cuda_mask() {
        let uuid = first_gpu_uuid();
        for selectors in [String::new(), format!("devices = [\"{uuid}\"]")] {
            let temp = tempfile::tempdir().unwrap();
            fs::write(temp.path().join("gpu-watcher.toml"), config(&selectors, 1)).unwrap();
            let output = binary()
                .current_dir(temp.path())
                .env("CUDA_VISIBLE_DEVICES", "")
                .args(["--", "sh", "-c", "touch must-not-start-training"])
                .output()
                .unwrap();
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(1), "{stderr}");
            assert!(stderr.contains("selected GPU"), "{stderr}");
            if !selectors.is_empty() {
                assert!(stderr.contains(&uuid), "{stderr}");
            }
            assert!(stderr.contains("training execution is not implemented"));
            assert!(!stderr.contains("do-not-send"));
            assert!(!temp.path().join("must-not-start-training").exists());
            assert!(temp.path().join("logs/tool/watcher.jsonl").is_file());
            assert!(!temp.path().join("logs/training").exists());
        }
    }

    #[test]
    #[ignore = "read-only live NVML verification; requires a working NVIDIA GPU"]
    fn real_nvml_read_only_rejects_physical_index_uuid_aliases() {
        let uuid = first_gpu_uuid();
        let temp = tempfile::tempdir().unwrap();
        fs::write(
            temp.path().join("gpu-watcher.toml"),
            config(&format!("devices = [0, \"{uuid}\"]"), 1),
        )
        .unwrap();
        let output = binary()
            .current_dir(temp.path())
            .args(["--", "true"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(String::from_utf8_lossy(&output.stderr).contains("same physical GPU"));
    }

    #[test]
    #[ignore = "read-only live NVML verification with signals sent only to the test's own child"]
    fn real_nvml_read_only_wait_can_be_cancelled_by_sigint_or_sigterm() {
        let uuid = first_gpu_uuid();
        for (signal, code) in [("-INT", 130), ("-TERM", 143)] {
            let temp = tempfile::tempdir().unwrap();
            fs::write(
                temp.path().join("gpu-watcher.toml"),
                config(&format!("devices = [\"{uuid}\"]"), 1000000000),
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
    }
}
