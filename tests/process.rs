#[path = "support/mod.rs"]
mod support;

#[cfg(test)]
mod tests {
    use std::{
        ffi::OsString,
        fs, io,
        num::NonZeroUsize,
        os::fd::{FromRawFd, OwnedFd},
        os::unix::ffi::OsStringExt,
        path::{Path, PathBuf},
        process::{Command, Stdio},
        time::{Duration, Instant},
    };

    use super::support::{self, Reply, Server};
    use base64::{Engine, engine::general_purpose::STANDARD};
    use gpu_watcher::{
        config::{LoggingConfig, ProcessConfig, ToolLogConfig},
        gpu::{GpuIdentity, GpuMetrics, GpuSnapshot},
        logging::Logging,
        notifications::Notifications,
        outcome::{CancelSignal, RunOutcome},
        process::run_training,
    };
    use serde_json::{Value, json};

    const TREE: &str = r#"
import json, os, pathlib, signal, subprocess, sys, time
kind = sys.argv[1]
role = sys.argv[2]
signal.signal(signal.SIGINT, signal.SIG_IGN)
signal.signal(signal.SIGTERM, signal.SIG_IGN)
stat = pathlib.Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
pathlib.Path(role + '.json').write_text(json.dumps({'pid': os.getpid(), 'start': stat[19]}))
if role == 'root':
    child = subprocess.Popen([sys.executable, 'tree.py', kind, 'worker'], start_new_session=(kind != 'force_tree'))
    while not pathlib.Path('worker-ready').exists(): time.sleep(0.005)
    pathlib.Path('ready').write_text('ready')
    if kind == 'orphan_tree': sys.exit(0)
elif role == 'worker':
    if kind == 'force_session_tree':
        child = subprocess.Popen([sys.executable, 'tree.py', kind, 'grandchild'], start_new_session=True)
        while not pathlib.Path('grandchild-ready').exists(): time.sleep(0.005)
    pathlib.Path('worker-ready').write_text('ready')
else:
    pathlib.Path('grandchild-ready').write_text('ready')
while True: time.sleep(1)
"#;

    const ENVIRONMENT: &str = r#"
import json, os, sys
print(json.dumps({'cwd': os.getcwd(), 'cuda': os.environ.get('CUDA_VISIBLE_DEVICES'), 'python': os.environ.get('PYTHONUNBUFFERED'), 'extra': os.environ.get('P4_PRESERVE'), 'argv': [os.fsencode(a).hex() for a in sys.argv[1:]], 'stdin': sys.stdin.read()}))
"#;

    const OUTPUT: &str = r#"
import os, threading
def emit(fd, prefix):
    data = (prefix + '\r\n中文'.encode() + b'\xff\x00') * 16384
    while data:
        count = os.write(fd, data)
        data = data[count:]
threads = [threading.Thread(target=emit, args=(1, b'stdout')), threading.Thread(target=emit, args=(2, b'stderr'))]
for thread in threads: thread.start()
for thread in threads: thread.join()
os.write(1, b'tail-out')
os.write(2, b'tail-err')
"#;

    const CANCEL: &str = r#"
import os, pathlib, signal, sys, time
def stopped(signum, frame):
    os.write(2, ('handled-' + str(signum)).encode())
    sys.exit(0)
signal.signal(signal.SIGINT, stopped)
signal.signal(signal.SIGTERM, stopped)
pathlib.Path('ready').write_text('ready')
while True: time.sleep(1)
"#;

    const LOG_FAULT: &str = r#"
import json, os, pathlib, signal, time
signal.signal(signal.SIGTERM, signal.SIG_IGN)
stat = pathlib.Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
pathlib.Path('root.json').write_text(json.dumps({'pid': os.getpid(), 'start': stat[19]}))
while True:
    os.write(1, b'trigger console failure\n')
    time.sleep(0.01)
"#;

    struct BrokenStdout {
        saved: OwnedFd,
    }
    impl BrokenStdout {
        fn install() -> io::Result<Self> {
            let mut pipe = [0; 2];
            // SAFETY: valid two-fd output buffer; all descriptors are uniquely owned below.
            if unsafe { libc::pipe2(pipe.as_mut_ptr(), libc::O_CLOEXEC) } != 0 {
                return Err(io::Error::last_os_error());
            }
            let read = unsafe { OwnedFd::from_raw_fd(pipe[0]) };
            let write = unsafe { OwnedFd::from_raw_fd(pipe[1]) };
            // SAFETY: duplicate this fixture's stdout, then replace it with a pipe whose reader is closed.
            let saved = unsafe { libc::fcntl(libc::STDOUT_FILENO, libc::F_DUPFD_CLOEXEC, 0) };
            if saved == -1 {
                return Err(io::Error::last_os_error());
            }
            let saved = unsafe { OwnedFd::from_raw_fd(saved) };
            drop(read);
            use std::os::fd::AsRawFd;
            if unsafe { libc::dup2(write.as_raw_fd(), libc::STDOUT_FILENO) } == -1 {
                return Err(io::Error::last_os_error());
            }
            Ok(Self { saved })
        }
    }
    impl Drop for BrokenStdout {
        fn drop(&mut self) {
            use std::os::fd::AsRawFd;
            // SAFETY: restore this isolated fixture's saved stdout before its test harness resumes.
            let _ = unsafe { libc::dup2(self.saved.as_raw_fd(), libc::STDOUT_FILENO) };
        }
    }

    fn gpus() -> Vec<GpuSnapshot> {
        [3, 1]
            .into_iter()
            .map(|index| GpuSnapshot {
                device: GpuIdentity {
                    index,
                    uuid: format!("GPU-{index:08x}-0000-0000-0000-000000000000"),
                },
                metrics: GpuMetrics {
                    free_memory_bytes: 1,
                    total_memory_bytes: 1,
                    utilization_percent: 0,
                },
            })
            .collect()
    }

    fn command(case: &str, work: &Path) -> Vec<OsString> {
        let mut args = vec![OsString::from("python3"), OsString::from("-c")];
        match case {
            "environment_missing" | "environment_zero" | "environment_empty" => {
                args.push(ENVIRONMENT.into());
                args.extend([OsString::from(""), "a b;$HOME".into(), "--name".into(), OsString::from_vec(vec![0xff, b'A'])]);
            }
            "output" => args.push(OUTPUT.into()),
            "notification_failure" => args.push("import pathlib; pathlib.Path('runs').open('a').write('x')".into()),
            "failure" => args.push("import os,pathlib,sys; pathlib.Path('runs').open('a').write('x'); os.write(1,b'before-failure'); sys.exit(42)".into()),
            "signal_exit" => args.push("import os,signal; os.kill(os.getpid(),signal.SIGTERM)".into()),
            "cancel_int" | "cancel_term" => args.push(CANCEL.into()),
            "force_tree" | "force_session_tree" | "orphan_tree" => {
                fs::write(work.join("tree.py"), TREE).unwrap();
                args = vec!["python3".into(), "tree.py".into(), case.into(), "root".into()];
            }
            "logging_fault" => args.push(LOG_FAULT.into()),
            "force_closed_pipes" => args.push("import os,pathlib,signal,time; signal.signal(signal.SIGINT,signal.SIG_IGN); signal.signal(signal.SIGTERM,signal.SIG_IGN); os.close(1); os.close(2); pathlib.Path('ready').write_text('ready'); time.sleep(60)".into()),
            "spawn_error" => args = vec![work.join("missing-executable").into_os_string()],
            "prior_cancel" | "prepare_error" | "unrelated_child" => args.push("import pathlib; pathlib.Path('must-not-start').write_text('bad')".into()),
            _ => panic!("unknown scenario"),
        }
        args
    }

    fn child_case(case: &str, root: &Path) {
        let work = root.join("work");
        let logs = root.join("configured-logs");
        fs::create_dir_all(&work).unwrap();
        fs::create_dir_all(&logs).unwrap();
        if case == "prepare_error" {
            fs::write(logs.join("training"), "preserve").unwrap();
        }
        let args = command(case, &work);
        let logging = Logging::start(
            &LoggingConfig {
                directory: logs,
                tool: ToolLogConfig {
                    max_file_size_bytes: 1024 * 1024,
                    max_files: NonZeroUsize::new(3).unwrap(),
                },
            },
            case,
        )
        .unwrap();
        let broken_stdout = (case == "logging_fault").then(|| BrokenStdout::install().unwrap());
        let mut unrelated = (case == "unrelated_child").then(|| {
            Command::new("python3")
                .args(["-c", "import time; time.sleep(60)"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap()
        });
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let receiver = Server::new(if matches!(case, "failure" | "notification_failure") {
            vec![Reply {
                delay: Duration::from_secs(60),
                ..Reply::default()
            }]
        } else {
            vec![]
        });
        let notification_config = support::config(&[&receiver.url], 0.2);
        let started = Instant::now();
        let result = runtime.block_on(async {
            let mut notifications = Notifications::new(
                &notification_config.notifications,
                case,
                &notification_config.gpu,
            );
            let cancelled = async {
                if case == "prior_cancel" {
                    return CancelSignal::Interrupt;
                }
                if matches!(
                    case,
                    "cancel_int"
                        | "cancel_term"
                        | "force_tree"
                        | "force_session_tree"
                        | "force_closed_pipes"
                ) {
                    while !work.join("ready").exists() {
                        tokio::time::sleep(Duration::from_millis(5)).await;
                    }
                    if case == "cancel_int" {
                        CancelSignal::Interrupt
                    } else {
                        CancelSignal::Terminate
                    }
                } else {
                    std::future::pending().await
                }
            };
            let outcome = run_training(
                &args,
                gpus(),
                &work,
                &ProcessConfig {
                    termination_grace: Duration::from_millis(150),
                },
                logging.handle(),
                cancelled,
                &mut notifications,
            )
            .await;
            let process_elapsed = started.elapsed();
            notifications.settle().await;
            let events = support::events(&receiver);
            if matches!(case, "failure" | "notification_failure") {
                assert!(
                    process_elapsed < Duration::from_secs(1),
                    "slow endpoint delayed real command"
                );
                assert_eq!(outcome.exit_code(), if case == "failure" { 42 } else { 0 });
                assert!(notifications.expired());
            } else {
                assert!(notifications.take_failures().is_empty());
                let expected = if matches!(
                    case,
                    "spawn_error" | "prepare_error" | "prior_cancel" | "unrelated_child"
                ) {
                    vec![outcome.kind().to_string()]
                } else {
                    vec!["training_started".into(), outcome.kind().into()]
                };
                assert_eq!(events, expected, "wrong Bark lifecycle for {case}");
            }
            if case == "logging_fault" {
                let received = receiver.requests()[1].at;
                assert!(
                    received.duration_since(started) < process_elapsed,
                    "fault was delayed until process cleanup"
                );
            }
            for request in receiver.requests() {
                assert!(!request.body.to_string().contains("trigger console failure"));
                assert!(!request.body.to_string().contains("secret-device-key"));
            }
            notifications.close().await;
            outcome
        });
        let elapsed = started.elapsed();
        let unrelated_preserved = unrelated.as_mut().map(|child| {
            let alive = child.try_wait().unwrap().is_none();
            if alive {
                child.kill().unwrap();
            }
            child.wait().unwrap();
            alive
        });
        let shutdown = logging.shutdown();
        let result = if shutdown.is_err() {
            RunOutcome::ToolError
        } else {
            result
        };
        drop(broken_stdout);
        fs::write(root.join("result.json"), serde_json::to_vec(&json!({"kind": result.kind(), "exit": result.exit_code(), "elapsed": elapsed.as_secs_f64(), "unrelated_preserved": unrelated_preserved})).unwrap()).unwrap();
    }

    fn training_records(root: &Path) -> Vec<Value> {
        let training = root.join("configured-logs/training");
        if !training.is_dir() {
            return Vec::new();
        }
        let dirs = fs::read_dir(training)
            .unwrap()
            .map(Result::unwrap)
            .collect::<Vec<_>>();
        assert_eq!(dirs.len(), 1);
        fs::read_to_string(dirs[0].path().join("training.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    fn output(records: &[Value], stream: &str) -> Vec<u8> {
        records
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
            .collect()
    }

    fn assert_reaped(work: &Path) {
        for name in ["root", "worker", "grandchild"] {
            let record = work.join(format!("{name}.json"));
            if !record.exists() {
                continue;
            }
            let record: Value = serde_json::from_slice(&fs::read(record).unwrap()).unwrap();
            if let Ok(stat) =
                fs::read_to_string(format!("/proc/{}/stat", record["pid"].as_u64().unwrap()))
            {
                let start = stat
                    .rsplit_once(')')
                    .unwrap()
                    .1
                    .split_whitespace()
                    .nth(19)
                    .unwrap();
                assert_ne!(
                    Some(start),
                    record["start"].as_str(),
                    "owned {name} process was not reaped"
                );
            }
        }
    }

    #[test]
    fn process_lifecycle() {
        if let Ok(case) = std::env::var("GPU_WATCHER_PROCESS_CASE") {
            child_case(
                &case,
                &PathBuf::from(std::env::var_os("GPU_WATCHER_PROCESS_ROOT").unwrap()),
            );
            return;
        }
        for case in [
            "environment_missing",
            "environment_zero",
            "environment_empty",
            "output",
            "failure",
            "notification_failure",
            "signal_exit",
            "spawn_error",
            "prepare_error",
            "prior_cancel",
            "cancel_int",
            "cancel_term",
            "force_tree",
            "force_session_tree",
            "orphan_tree",
            "logging_fault",
            "force_closed_pipes",
            "unrelated_child",
        ] {
            let temp = tempfile::tempdir().unwrap();
            let input = temp.path().join("stdin.txt");
            fs::write(&input, "inherited input\n").unwrap();
            let mut child = Command::new(std::env::current_exe().unwrap());
            child
                .args(["--exact", "tests::process_lifecycle", "--nocapture"])
                .env("GPU_WATCHER_PROCESS_CASE", case)
                .env("GPU_WATCHER_PROCESS_ROOT", temp.path())
                .env("CUDA_VISIBLE_DEVICES", "parent-mask")
                .env("P4_PRESERVE", "inherited-value")
                .stdin(Stdio::from(fs::File::open(input).unwrap()));
            match case {
                "environment_zero" => {
                    child.env("PYTHONUNBUFFERED", "0");
                }
                "environment_empty" => {
                    child.env("PYTHONUNBUFFERED", "");
                }
                _ => {
                    child.env_remove("PYTHONUNBUFFERED");
                }
            }
            let captured = child.output().unwrap();
            assert!(
                captured.status.success(),
                "scenario {case}: {}",
                String::from_utf8_lossy(&captured.stderr)
            );
            let result: Value =
                serde_json::from_slice(&fs::read(temp.path().join("result.json")).unwrap())
                    .unwrap();
            let records = training_records(temp.path());
            let work = temp.path().join("work");
            assert_reaped(&work);
            match case {
                "environment_missing" | "environment_zero" | "environment_empty" => {
                    assert_eq!(result["exit"], 0, "{case}: {result}");
                    let env: Value = serde_json::from_slice(&output(&records, "stdout")).unwrap();
                    assert_eq!(env["cwd"], work.to_string_lossy().as_ref());
                    assert_eq!(
                        env["cuda"],
                        gpus()
                            .iter()
                            .map(|gpu| gpu.device.uuid.as_str())
                            .collect::<Vec<_>>()
                            .join(",")
                    );
                    assert_eq!(
                        env["python"],
                        match case {
                            "environment_zero" => "0",
                            "environment_empty" => "",
                            _ => "1",
                        }
                    );
                    assert_eq!(env["extra"], "inherited-value");
                    assert_eq!(env["stdin"], "inherited input\n");
                    assert_eq!(
                        env["argv"],
                        json!(["", "6120623b24484f4d45", "2d2d6e616d65", "ff41"])
                    );
                }
                "output" => {
                    assert_eq!(result["exit"], 0, "{result}");
                    for (stream, tail) in [("stdout", "tail-out"), ("stderr", "tail-err")] {
                        let mut pattern = format!("{stream}\r\n中文").into_bytes();
                        pattern.extend([0xff, 0]);
                        let mut expected = pattern.repeat(16384);
                        expected.extend(tail.as_bytes());
                        assert_eq!(output(&records, stream), expected);
                    }
                }
                "failure" => {
                    assert_eq!(result["exit"], 42);
                    assert_eq!(result["kind"], "training_failed");
                    assert_eq!(fs::read(work.join("runs")).unwrap(), b"x");
                    assert_eq!(output(&records, "stdout"), b"before-failure");
                }
                "notification_failure" => {
                    assert_eq!(result["exit"], 0);
                    assert_eq!(result["kind"], "training_succeeded");
                    assert_eq!(fs::read(work.join("runs")).unwrap(), b"x");
                }
                "signal_exit" => {
                    assert_eq!(result["exit"], 143);
                    assert_eq!(result["kind"], "training_failed");
                }
                "prior_cancel" => {
                    assert_eq!(result["exit"], 130);
                    assert!(records.is_empty());
                    assert!(!work.join("must-not-start").exists());
                }
                "spawn_error" | "prepare_error" | "orphan_tree" | "logging_fault"
                | "unrelated_child" => {
                    assert_eq!(result["kind"], "tool_error", "{case}: {result}");
                    assert_eq!(result["exit"], 1);
                    assert!(!work.join("must-not-start").exists());
                    if case == "unrelated_child" {
                        assert_eq!(result["unrelated_preserved"], true);
                    }
                    if case == "spawn_error" {
                        assert!(
                            !records
                                .iter()
                                .any(|record| record["event"] == "run_started")
                        );
                    }
                    if case == "prepare_error" {
                        assert!(records.is_empty());
                        assert_eq!(
                            fs::read_to_string(temp.path().join("configured-logs/training"))
                                .unwrap(),
                            "preserve"
                        );
                    }
                }
                _ => {
                    assert_eq!(result["kind"], "cancelled", "{case}: {result}");
                    assert_eq!(result["exit"], if case == "cancel_int" { 130 } else { 143 });
                    if case == "cancel_int" {
                        assert_eq!(output(&records, "stderr"), b"handled-2");
                    }
                    if case == "cancel_term" {
                        assert_eq!(output(&records, "stderr"), b"handled-15");
                    }
                    if case.starts_with("force_") {
                        assert!(result["elapsed"].as_f64().unwrap() >= 0.15);
                    }
                }
            }
            if !records.is_empty() && case != "logging_fault" {
                assert_eq!(records.last().unwrap()["event"], "run_finished", "{case}");
                assert_eq!(records.last().unwrap()["outcome"], result["kind"], "{case}");
            }
            eprintln!("P4/P5 scenario passed: {case}");
        }
    }
}
