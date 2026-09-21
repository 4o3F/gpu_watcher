#[cfg(test)]
mod tests {
    use std::{
        collections::HashSet,
        fs,
        num::NonZeroUsize,
        path::PathBuf,
        process::{Command, Stdio},
    };

    use gpu_watcher::{
        config::{LoggingConfig, ToolLogConfig},
        logging::Logging,
    };

    #[test]
    fn independent_processes_share_rotation_without_corrupting_or_losing_retained_records() {
        if let Some(root) = std::env::var_os("GPU_WATCHER_LOG_TEST_CHILD") {
            let count = std::env::var("GPU_WATCHER_LOG_TEST_FILES")
                .unwrap()
                .parse::<usize>()
                .unwrap();
            let config = LoggingConfig {
                directory: PathBuf::from(root),
                tool: ToolLogConfig {
                    max_file_size_bytes: 4096,
                    max_files: NonZeroUsize::new(count).unwrap(),
                },
            };
            let logging = Logging::start(&config, "concurrent-writer").unwrap();
            logging.in_scope(|| {
                for index in 0..50 {
                    tracing::info!(target: "gpu_watcher::process_test", writer = std::process::id(), index, message = %"x".repeat(300));
                }
            });
            logging.shutdown().unwrap();
            return;
        }

        for max_files in [3, 128] {
            let temp = tempfile::tempdir().unwrap();
            let mut children = (0..4).map(|_| {
                Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", "tests::independent_processes_share_rotation_without_corrupting_or_losing_retained_records", "--nocapture"])
                    .env("GPU_WATCHER_LOG_TEST_CHILD", temp.path())
                    .env("GPU_WATCHER_LOG_TEST_FILES", max_files.to_string())
                    .stdout(Stdio::null()).stderr(Stdio::null()).spawn().unwrap()
            }).collect::<Vec<_>>();
            for child in &mut children {
                assert!(child.wait().unwrap().success());
            }
            let paths = fs::read_dir(temp.path().join("tool"))
                .unwrap()
                .map(Result::unwrap)
                .filter(|entry| {
                    entry
                        .path()
                        .extension()
                        .is_some_and(|extension| extension == "jsonl")
                })
                .collect::<Vec<_>>();
            assert!(paths.len() <= max_files);
            let mut records = HashSet::new();
            for entry in paths {
                assert!(entry.metadata().unwrap().len() <= 4096);
                for line in fs::read_to_string(entry.path()).unwrap().lines() {
                    let record: serde_json::Value = serde_json::from_str(line).unwrap();
                    assert_eq!(record["span"]["schema_version"], 1);
                    assert_eq!(record["message"], "x".repeat(300));
                    assert!(records.insert((
                        record["writer"].as_u64().unwrap(),
                        record["index"].as_u64().unwrap()
                    )));
                }
            }
            if max_files == 128 {
                assert_eq!(
                    records.len(),
                    200,
                    "no records should expire within this retention budget"
                );
            } else {
                assert!(!records.is_empty());
                assert!(records.len() < 200);
            }
        }
    }
}
