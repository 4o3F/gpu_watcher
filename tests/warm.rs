#[path = "support/mod.rs"]
mod support;

#[cfg(test)]
mod tests {
    use std::{
        ffi::OsString,
        fs,
        num::{NonZeroU32, NonZeroUsize},
        path::{Path, PathBuf},
        process::{Command, Stdio},
        sync::{Arc, Mutex},
        thread,
        time::{Duration, Instant},
    };

    use super::support::{self, Server};
    use base64::{Engine, engine::general_purpose::STANDARD};
    use gpu_watcher::{
        config::{
            DeviceSelector, GpuConfig, LoggingConfig, ProcessConfig, ToolLogConfig, WarmConfig,
            WatchConfig,
        },
        gpu::{GpuError, GpuIdentity, GpuMetrics, GpuSource},
        logging::Logging,
        notifications::Notifications,
        outcome::CancelSignal,
        process::run_warm_training,
    };
    use serde_json::{Value, json};

    const UUIDS: [&str; 2] = [
        "GPU-00000000-0000-0000-0000-000000000000",
        "GPU-00000001-0000-0000-0000-000000000000",
    ];
    const MIB: u64 = 1 << 20;
    const CASE_LIMIT: Duration = Duration::from_secs(25);

    const WORKER: &str = r#"
import json, os, pathlib, signal, subprocess, sys, time

case = sys.argv[1]
role = sys.argv[2] if len(sys.argv) > 2 else 'worker'
rank = int(os.environ.get('LOCAL_RANK', '0'))
generation = os.environ['GPU_WATCHER_GENERATION']
stat = pathlib.Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
record = {'pid': os.getpid(), 'start': stat[19], 'role': role, 'rank': rank,
          'generation': generation, 'pythonpath': os.environ['PYTHONPATH']}
pathlib.Path('pid-%s.json' % os.getpid()).write_text(json.dumps(record))

def emit(label, value):
    os.write(1, (label + ' ' + json.dumps(value) + '\n').encode())

if role == 'sleeper':
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    pathlib.Path('sleeper-ready').touch()
    time.sleep(60)
    sys.exit(0)

emit('BEFORE', dict(record, cuda=os.environ.get('CUDA_VISIBLE_DEVICES')))
if case == 'early_exit':
    sys.exit(3)
if case in ('never_checks_in', 'cancel_while_waiting', 'wait_timeout'):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    subprocess.Popen([sys.executable, 'worker.py', case, 'sleeper'], start_new_session=True)
    deadline = time.monotonic() + 3
    while not pathlib.Path('sleeper-ready').exists():
        if time.monotonic() >= deadline:
            raise RuntimeError('descendant did not start')
        time.sleep(0.005)
if case == 'never_checks_in':
    time.sleep(60)
    sys.exit(0)

os.environ['FAKE_TORCH_LOG'] = 'torch-%s-%s.jsonl' % (generation, rank)
if case == 'retry_then_ok' or (case == 'torchrun_like_retry' and rank == 1):
    os.environ['FAKE_TORCH_OOM_ONCE'] = str(pathlib.Path('oom-once').resolve())
if case == 'fatal_cuda_initialized':
    os.environ['FAKE_TORCH_CUDA_INITIALIZED'] = '1'
if case == 'torchrun_like_retry' and rank == 0:
    import torch
    original_empty = torch.empty
    def slow_empty(*args, **kwargs):
        time.sleep(0.2)
        return original_empty(*args, **kwargs)
    torch.empty = slow_empty

import gpu_watcher_boot
if case == 'torchrun_like_retry' and rank == 0:
    original_send = gpu_watcher_boot._Channel.send
    def marked_send(channel, message):
        original_send(channel, message)
        if message['type'] == 'hello':
            pathlib.Path('hello-' + generation).touch()
    gpu_watcher_boot._Channel.send = marked_send
pathlib.Path('acquire-ready').touch()
lease = gpu_watcher_boot.acquire()
emit('AFTER', dict(record, cuda=os.environ.get('CUDA_VISIBLE_DEVICES'),
                   devices=lease.devices, uuids=lease.uuids,
                   module=gpu_watcher_boot.__file__))
os.write(1, b'TRAIN\n')
"#;

    const LAUNCHER: &str = r#"
import json, os, pathlib, signal, subprocess, sys, time

case = sys.argv[1]
signal.signal(signal.SIGTERM, signal.SIG_IGN)
generation = os.environ['GPU_WATCHER_GENERATION']
stat = pathlib.Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
pathlib.Path('pid-%s.json' % os.getpid()).write_text(json.dumps({
    'pid': os.getpid(), 'start': stat[19], 'role': 'launcher', 'generation': generation,
    'pythonpath': os.environ['PYTHONPATH']}))
workers = []
try:
    for rank in range(2):
        if case == 'torchrun_like_retry' and rank == 1:
            deadline = time.monotonic() + 3
            while not pathlib.Path('hello-' + generation).exists():
                if time.monotonic() >= deadline:
                    raise RuntimeError('rank 0 did not check in')
                time.sleep(0.005)
        env = dict(os.environ, RANK=str(rank), LOCAL_RANK=str(rank), LOCAL_WORLD_SIZE='2')
        workers.append(subprocess.Popen([sys.executable, 'worker.py', case], env=env))
    deadline = time.monotonic() + 15
    killed = []
    while any(worker.poll() is None for worker in workers):
        failed = any(worker.poll() not in (None, 0) for worker in workers)
        if failed or time.monotonic() >= deadline:
            for rank, worker in enumerate(workers):
                if worker.poll() is None:
                    worker.kill()
                    killed.append(rank)
        time.sleep(0.001)
    codes = [worker.wait(timeout=2) for worker in workers]
    pathlib.Path('launcher-%s.json' % generation).write_text(json.dumps({
        'codes': codes, 'killed': killed}))
    sys.exit(max(codes))
finally:
    for worker in workers:
        if worker.poll() is None:
            worker.kill()
        worker.wait(timeout=2)
"#;

    struct FakeSource {
        ready_after: Option<usize>,
        polls: usize,
        samples: Arc<Mutex<Vec<Value>>>,
        work: PathBuf,
    }

    impl GpuSource for FakeSource {
        fn device_count(&mut self) -> Result<u32, GpuError> {
            Ok(2)
        }

        fn resolve(&mut self, selector: &DeviceSelector) -> Result<GpuIdentity, GpuError> {
            let index = match selector {
                DeviceSelector::Index(index) if *index < 2 => *index,
                DeviceSelector::Uuid(uuid) => UUIDS
                    .iter()
                    .position(|candidate| candidate == uuid)
                    .ok_or_else(|| {
                    GpuError::MissingDevice(selector.clone())
                })? as u32,
                _ => return Err(GpuError::MissingDevice(selector.clone())),
            };
            Ok(GpuIdentity {
                index,
                uuid: UUIDS[index as usize].into(),
            })
        }

        fn sample(&mut self, device: &GpuIdentity) -> Result<GpuMetrics, GpuError> {
            if device.index == 0 {
                self.polls += 1;
            }
            let qualified = self.ready_after.is_some_and(|ready| self.polls >= ready);
            self.samples.lock().unwrap().push(json!({
                "poll": self.polls,
                "index": device.index,
                "qualified": qualified,
                "acquire_ready": self.work.join("acquire-ready").exists(),
            }));
            Ok(GpuMetrics {
                free_memory_bytes: if qualified { 8 * MIB } else { 0 },
                total_memory_bytes: 16 * MIB,
                utilization_percent: 0,
            })
        }
    }

    fn child_case(case: &str, root: &Path) {
        let work = root.join("work");
        fs::create_dir_all(&work).unwrap();
        fs::write(work.join("worker.py"), WORKER).unwrap();
        fs::write(work.join("launcher.py"), LAUNCHER).unwrap();
        let multi_rank = matches!(case, "torchrun_like_ok" | "torchrun_like_retry");
        let count = if multi_rank || matches!(case, "single_process_multi_gpu" | "layout_mismatch")
        {
            2
        } else {
            1
        };
        let gpu = GpuConfig {
            count: NonZeroU32::new(count).unwrap(),
            min_free_memory_bytes: 4 * MIB,
            max_utilization_percent: 10,
            devices: None,
        };
        let warm = WarmConfig {
            reserve_memory_mib: 2,
            small_pool_mib: 0,
            prewarm_modules: vec![],
            checkin_timeout: Duration::from_secs(if case == "never_checks_in" { 1 } else { 5 }),
            hold_timeout: Duration::from_secs(5),
        };
        let watch = WatchConfig {
            poll_interval: Duration::from_millis(50),
            timeout: Some(if case == "wait_timeout" {
                Duration::from_millis(1500)
            } else {
                Duration::from_secs(10)
            }),
        };
        let logging = Logging::start(
            &LoggingConfig {
                directory: root.join("logs"),
                tool: ToolLogConfig {
                    max_file_size_bytes: 1024 * 1024,
                    max_files: NonZeroUsize::new(3).unwrap(),
                },
            },
            case,
        )
        .unwrap();
        tracing::dispatcher::set_global_default(logging.dispatch().clone()).unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let server = Server::new(vec![]);
        let config = support::config(&[&server.url], 2.0);
        let ready_after = match case {
            "cancel_while_waiting" | "wait_timeout" => None,
            "gpus_ready_late" => Some(5),
            _ => Some(1),
        };
        let samples = Arc::new(Mutex::new(Vec::new()));
        let probe_samples = samples.clone();
        let probe_work = work.clone();
        let args: Vec<OsString> = vec![
            "python3".into(),
            if multi_rank {
                "launcher.py"
            } else {
                "worker.py"
            }
            .into(),
            case.into(),
        ];
        let started = Instant::now();
        let (outcome, events, elapsed) = runtime.block_on(async {
            let mut notifications = Notifications::new(&config.notifications, case, &gpu);
            let cancelled = async {
                if case == "cancel_while_waiting" {
                    tokio::time::timeout(Duration::from_secs(5), async {
                        while !work.join("acquire-ready").exists() {
                            tokio::time::sleep(Duration::from_millis(5)).await;
                        }
                    })
                    .await
                    .expect("worker must reach acquire before cancellation");
                    tokio::time::sleep(Duration::from_millis(500)).await;
                    CancelSignal::Terminate
                } else {
                    std::future::pending().await
                }
            };
            let outcome = run_warm_training(
                &args,
                &warm,
                gpu,
                &watch,
                &work,
                &ProcessConfig {
                    termination_grace: Duration::from_millis(150),
                },
                logging.handle(),
                cancelled,
                &mut notifications,
                move || {
                    Ok(FakeSource {
                        ready_after,
                        polls: 0,
                        samples: probe_samples.clone(),
                        work: probe_work.clone(),
                    })
                },
            )
            .await;
            let elapsed = started.elapsed();
            assert_cleanup(&work);
            notifications.settle().await;
            assert!(
                notifications.take_failures().is_empty(),
                "{case}: Bark delivery failed"
            );
            let events = support::events(&server);
            notifications.close().await;
            (outcome, events, elapsed)
        });
        logging.shutdown().unwrap();
        fs::write(
            root.join("result.json"),
            serde_json::to_vec(&json!({
                "kind": outcome.kind(), "exit": outcome.exit_code(),
                "elapsed": elapsed.as_secs_f64(), "events": events,
                "samples": *samples.lock().unwrap(),
            }))
            .unwrap(),
        )
        .unwrap();
    }

    fn json_file(path: &Path) -> Value {
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    }

    fn json_lines(path: &Path) -> Vec<Value> {
        fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn pid_records(work: &Path) -> Vec<Value> {
        fs::read_dir(work)
            .unwrap()
            .map(Result::unwrap)
            .filter(|entry| entry.file_name().to_string_lossy().starts_with("pid-"))
            .map(|entry| json_file(&entry.path()))
            .collect()
    }

    fn same_process(record: &Value) -> bool {
        let pid = record["pid"].as_u64().unwrap();
        fs::read_to_string(format!("/proc/{pid}/stat")).is_ok_and(|stat| {
            stat.rsplit_once(')').unwrap().1.split_whitespace().nth(19) == record["start"].as_str()
        })
    }

    fn assert_cleanup(work: &Path) {
        let records = pid_records(work);
        assert!(!records.is_empty(), "workers did not record their PIDs");
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fake_torch");
        for record in records {
            assert!(
                !same_process(&record),
                "owned process was not reaped: {record}"
            );
            let paths: Vec<_> =
                std::env::split_paths(record["pythonpath"].as_str().unwrap()).collect();
            assert_eq!(paths.len(), 2, "unexpected PYTHONPATH: {record}");
            assert_eq!(paths[1], fixture, "inherited fake torch path was lost");
            assert!(
                !paths[0].exists(),
                "private module directory leaked: {record}"
            );
        }
    }

    fn training_records(root: &Path) -> Vec<Value> {
        let dirs: Vec<_> = fs::read_dir(root.join("logs/training"))
            .unwrap()
            .map(Result::unwrap)
            .collect();
        assert_eq!(dirs.len(), 1, "generations must share one training log");
        json_lines(&dirs[0].path().join("training.jsonl"))
    }

    fn output(records: &[Value], stream: &str) -> String {
        let bytes: Vec<_> = records
            .iter()
            .filter(|record| record["event"] == "output" && record["stream"] == stream)
            .flat_map(|record| {
                if record["encoding"] == "base64" {
                    STANDARD
                        .decode(record["bytes_base64"].as_str().unwrap())
                        .unwrap()
                } else {
                    record["message"].as_str().unwrap().as_bytes().to_vec()
                }
            })
            .collect();
        String::from_utf8(bytes).unwrap()
    }

    fn labelled_output(stdout: &str, label: &str) -> Vec<Value> {
        stdout
            .lines()
            .filter_map(|line| line.strip_prefix(label))
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn event_position(records: &[Value], event: &str) -> usize {
        records
            .iter()
            .position(|record| record["event"] == event)
            .unwrap_or_else(|| panic!("missing {event} in {records:?}"))
    }

    fn assert_case(case: &str, root: &Path) {
        let result = json_file(&root.join("result.json"));
        let records = training_records(root);
        let work = root.join("work");
        assert_cleanup(&work);
        let (kind, code) = match case {
            "early_exit" | "fatal_cuda_initialized" | "never_checks_in" => ("tool_error", 1),
            "layout_mismatch" => ("configuration_error", 2),
            "cancel_while_waiting" => ("cancelled", 143),
            "wait_timeout" => ("wait_timed_out", 124),
            _ => ("training_succeeded", 0),
        };
        assert_eq!(result["kind"], kind, "{case}: {result}");
        assert_eq!(result["exit"], code, "{case}: {result}");
        assert!(
            result["elapsed"].as_f64().unwrap() < 10.0,
            "{case}: {result}"
        );
        let success = code == 0;
        let expected_events = if success {
            json!(["training_started", "training_succeeded"])
        } else if kind == "configuration_error" {
            json!(["tool_error"])
        } else {
            json!([kind])
        };
        assert_eq!(result["events"], expected_events, "{case}: Bark lifecycle");
        assert_eq!(records.first().unwrap()["event"], "run_prepared", "{case}");
        assert_eq!(records.last().unwrap()["event"], "run_finished", "{case}");
        assert_eq!(records.last().unwrap()["outcome"], kind, "{case}");
        for (index, record) in records.iter().enumerate() {
            assert_eq!(record["sequence"], index + 1, "{case}: log sequence");
        }
        let generations: Vec<_> = records
            .iter()
            .filter(|record| record["event"] == "warm_generation_started")
            .collect();
        let retry = matches!(case, "retry_then_ok" | "torchrun_like_retry");
        assert_eq!(generations.len(), if retry { 2 } else { 1 }, "{case}");
        for (index, record) in generations.iter().enumerate() {
            assert_eq!(record["number"], index + 1, "{case}: generation number");
        }
        if retry {
            assert_ne!(generations[0]["generation"], generations[1]["generation"]);
            assert!(work.join("oom-once").exists());
        }
        let stdout = output(&records, "stdout");
        let before = labelled_output(&stdout, "BEFORE ");
        let after = labelled_output(&stdout, "AFTER ");
        let multi_rank = matches!(case, "torchrun_like_ok" | "torchrun_like_retry");
        let workers = if multi_rank { 2 } else { 1 };
        assert_eq!(
            before.len(),
            generations.len() * workers,
            "{case}: {stdout}"
        );
        for record in &before {
            assert_eq!(record["cuda"], "", "{case}: GPUs visible before acquire");
        }
        assert_eq!(
            after.len(),
            if success { workers } else { 0 },
            "{case}: {stdout}"
        );
        assert_eq!(
            stdout.lines().filter(|line| *line == "TRAIN").count(),
            after.len(),
            "{case}: training ran before a successful grant"
        );
        let starts = records
            .iter()
            .filter(|record| record["event"] == "run_started")
            .count();
        let selected: Vec<_> = records
            .iter()
            .filter(|record| record["event"] == "gpu_selected")
            .collect();
        let count = if multi_rank || matches!(case, "single_process_multi_gpu" | "layout_mismatch")
        {
            2
        } else {
            1
        };
        assert_eq!(starts, usize::from(success), "{case}");
        assert_eq!(selected.len(), if success { count } else { 0 }, "{case}");
        for (index, record) in selected.iter().enumerate() {
            assert_eq!(record["gpu_uuid"], UUIDS[index]);
        }
        for record in &after {
            let rank = record["rank"].as_u64().unwrap() as usize;
            assert_eq!(
                record["generation"],
                generations.last().unwrap()["generation"]
            );
            assert_eq!(record["cuda"], UUIDS[..count].join(","), "{case}");
            assert_eq!(record["uuids"], json!(UUIDS[..count]), "{case}");
            let paths: Vec<_> =
                std::env::split_paths(record["pythonpath"].as_str().unwrap()).collect();
            assert_eq!(
                Path::new(record["module"].as_str().unwrap()).parent(),
                Some(paths[0].as_path())
            );
            let devices: Vec<_> = if multi_rank {
                vec![rank]
            } else {
                (0..count).collect()
            };
            assert_eq!(record["devices"], json!(devices), "{case}");
            let generation = record["generation"].as_str().unwrap();
            let torch = json_lines(&work.join(format!("torch-{generation}-{rank}.jsonl")));
            assert_eq!(
                torch[0],
                json!(["set_device", devices[0], UUIDS[..count].join(",")])
            );
            let allocations: Vec<_> = torch.iter().filter(|event| event[0] == "empty").collect();
            assert_eq!(allocations.len(), devices.len(), "{case}: {torch:?}");
            for (allocation, device) in allocations.iter().zip(devices) {
                assert_eq!(**allocation, json!(["empty", 2 * MIB, device]), "{case}");
                assert!(torch.contains(&json!(["synchronize", device])), "{case}");
            }
        }
        if success {
            let tool = json_lines(&root.join("logs/tool/watcher.jsonl"));
            assert!(event_position(&tool, "warm_check_in") < event_position(&tool, "gpu_selected"));
            assert!(
                event_position(&records, "warm_generation_started")
                    < event_position(&records, "output")
            );
            assert!(event_position(&records, "output") < event_position(&records, "gpu_selected"));
            assert!(
                event_position(&records, "gpu_selected") < event_position(&records, "run_started")
            );
            let start = event_position(&records, "run_started");
            assert!(
                records[start + 1..]
                    .iter()
                    .any(|record| record["event"] == "output")
            );
            let pre_start = output(&records[..start], "stdout");
            assert!(
                labelled_output(&pre_start, "AFTER ").is_empty(),
                "{case}: training output preceded run_started"
            );
            assert!(!pre_start.lines().any(|line| line == "TRAIN"), "{case}");
        }
        if case == "torchrun_like_retry" {
            let generation = generations[0]["generation"].as_str().unwrap();
            let launcher = json_file(&work.join(format!("launcher-{generation}.json")));
            assert_eq!(launcher["codes"][1], 75, "rank 1 must exit after OOM");
            assert_eq!(
                launcher["killed"],
                json!([0]),
                "launcher must tear down rank 0"
            );
        }
        if matches!(
            case,
            "never_checks_in" | "cancel_while_waiting" | "wait_timeout"
        ) {
            let pids = pid_records(&work);
            assert_eq!(
                pids.len(),
                2,
                "{case}: worker and separate-session descendant"
            );
        }
        let samples = result["samples"].as_array().unwrap();
        if matches!(
            case,
            "early_exit" | "fatal_cuda_initialized" | "never_checks_in" | "layout_mismatch"
        ) {
            assert!(samples.is_empty(), "{case}: GPUs sampled before check-in");
        } else {
            assert!(!samples.is_empty(), "{case}: GPUs were never polled");
            assert!(samples.iter().all(|sample| sample["acquire_ready"] == true));
        }
        if matches!(case, "cancel_while_waiting" | "wait_timeout") {
            assert!(samples.iter().all(|sample| sample["qualified"] == false));
        }
        if case == "gpus_ready_late" {
            assert_eq!(samples.len(), 10, "five polls must sample both GPUs");
            for (index, sample) in samples.iter().enumerate() {
                assert_eq!(sample["poll"], index / 2 + 1);
                assert_eq!(sample["qualified"], index >= 8);
            }
        }
    }

    #[test]
    fn warm_lifecycle() {
        if let Ok(case) = std::env::var("GPU_WATCHER_WARM_CASE") {
            child_case(
                &case,
                &PathBuf::from(std::env::var_os("GPU_WATCHER_WARM_ROOT").unwrap()),
            );
            return;
        }
        for case in [
            "single_ok",
            "torchrun_like_ok",
            "single_process_multi_gpu",
            "retry_then_ok",
            "torchrun_like_retry",
            "early_exit",
            "fatal_cuda_initialized",
            "never_checks_in",
            "layout_mismatch",
            "cancel_while_waiting",
            "wait_timeout",
            "gpus_ready_late",
        ] {
            let temp = tempfile::tempdir().unwrap();
            let stdout_path = temp.path().join("stdout");
            let stderr_path = temp.path().join("stderr");
            let mut command = Command::new(std::env::current_exe().unwrap());
            command
                .args(["--exact", "tests::warm_lifecycle", "--nocapture"])
                .env("GPU_WATCHER_WARM_CASE", case)
                .env("GPU_WATCHER_WARM_ROOT", temp.path())
                .env(
                    "PYTHONPATH",
                    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/fake_torch"),
                )
                .env("PYTHONUNBUFFERED", "1")
                .env("CUDA_VISIBLE_DEVICES", "parent-mask")
                .env("PYTHONDONTWRITEBYTECODE", "1")
                .stdin(Stdio::null())
                .stdout(Stdio::from(fs::File::create(&stdout_path).unwrap()))
                .stderr(Stdio::from(fs::File::create(&stderr_path).unwrap()));
            for key in [
                "RANK",
                "LOCAL_RANK",
                "LOCAL_WORLD_SIZE",
                "FAKE_TORCH_OOM",
                "FAKE_TORCH_OOM_ONCE",
                "FAKE_TORCH_CUDA_INITIALIZED",
                "FAKE_TORCH_LOG",
            ] {
                command.env_remove(key);
            }
            if case == "layout_mismatch" {
                command.env("LOCAL_WORLD_SIZE", "3");
            }
            let mut child = command.spawn().unwrap();
            let deadline = Instant::now() + CASE_LIMIT;
            let status = loop {
                if let Some(status) = child.try_wait().unwrap() {
                    break status;
                }
                if Instant::now() >= deadline {
                    let work = temp.path().join("work");
                    if work.is_dir() {
                        for record in pid_records(&work) {
                            if same_process(&record) {
                                let _ = Command::new("kill")
                                    .args(["-KILL", &record["pid"].to_string()])
                                    .status();
                            }
                        }
                    }
                    child.kill().unwrap();
                    child.wait().unwrap();
                    panic!("scenario {case} exceeded {CASE_LIMIT:?}");
                }
                thread::sleep(Duration::from_millis(10));
            };
            assert!(
                status.success(),
                "scenario {case}: {}\n{}",
                fs::read_to_string(&stdout_path).unwrap(),
                fs::read_to_string(&stderr_path).unwrap()
            );
            assert_case(case, temp.path());
            eprintln!("P8.2 warm scenario passed: {case}");
        }
    }
}
