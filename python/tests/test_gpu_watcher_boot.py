"""Protocol and lifecycle tests for gpu_watcher_boot, without GPUs or a real torch.

Each scenario runs the module in a subprocess (it calls os._exit on failure) with a
fake ``torch`` package, while the test process plays the watcher. Every read on the
controller side is bounded, so an unflushed protocol write fails the test instead
of hanging it.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import textwrap
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
MODULE_DIR = os.path.dirname(HERE)
FIXTURE = os.path.join(os.path.dirname(MODULE_DIR), "tests", "fixtures", "warm_protocol.jsonl")
STEP_TIMEOUT = 10.0
EXIT_RECYCLE = 75
UUIDS = ["GPU-5d068116-5349-ca98-33bd-1410c5688c38", "GPU-41bbcd14-45e9-1445-c40f-18cddf1f11f9"]

FAKE_TORCH = textwrap.dedent('''
    import json, os
    uint8 = "uint8"

    class OutOfMemoryError(RuntimeError):
        pass

    def _log(*event):
        with open(os.environ["FAKE_TORCH_LOG"], "a") as log:
            log.write(json.dumps(event) + "\\n")

    class device(object):
        def __init__(self, kind, index):
            self.type, self.index = kind, index

    def empty(size, dtype=None, device=None):
        if os.environ.get("FAKE_TORCH_OOM"):
            raise OutOfMemoryError("CUDA out of memory (fake)")
        _log("empty", size, device.index)
        return object()

    class _Cuda(object):
        OutOfMemoryError = OutOfMemoryError
        def is_initialized(self):
            return bool(os.environ.get("FAKE_TORCH_CUDA_INITIALIZED"))
        def set_device(self, index):
            _log("set_device", index, os.environ.get("CUDA_VISIBLE_DEVICES"))
        def synchronize(self, target=None):
            _log("synchronize", target.index)
        def memory_reserved(self, index):
            return 3 << 20

    cuda = _Cuda()
''')

ACQUIRE_ONCE = "import gpu_watcher_boot as b; print('LEASE', b.acquire(), flush=True)"


def fixture_keys():
    keys = {}
    with open(FIXTURE) as fixture:
        for line in fixture:
            message = json.loads(line)
            keys.setdefault(message["type"], set(message))
    return keys


class Harness(object):
    def __init__(self, case):
        self.case = case
        self.dir = tempfile.mkdtemp(prefix="gw-boot-test-")
        os.makedirs(os.path.join(self.dir, "torch"))
        with open(os.path.join(self.dir, "torch", "__init__.py"), "w") as fake:
            fake.write(FAKE_TORCH)
        self.log = os.path.join(self.dir, "torch.log")
        self.path = os.path.join(self.dir, "gw.sock")
        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(self.path)
        self.server.listen(4)
        self.server.settimeout(STEP_TIMEOUT)
        self.conn = None
        self.proc = None

    def start(self, args, env=None, socket_env=True):
        environment = {k: v for k, v in os.environ.items()
                       if k not in ("RANK", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "CUDA_VISIBLE_DEVICES")}
        environment["PYTHONPATH"] = os.pathsep.join([self.dir, MODULE_DIR])
        environment["FAKE_TORCH_LOG"] = self.log
        if socket_env:
            environment["GPU_WATCHER_SOCKET"] = self.path
            environment["GPU_WATCHER_GENERATION"] = "gen-1"
        environment.update(env or {})
        self.proc = subprocess.Popen([sys.executable] + args, env=environment, cwd=self.dir,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        return self

    def accept(self):
        self.conn, _ = self.server.accept()
        self.conn.settimeout(STEP_TIMEOUT)
        self.reader = self.conn.makefile("rb")
        return self

    def receive(self):
        line = self.reader.readline()
        self.case.assertTrue(line, "worker closed the connection unexpectedly")
        message = json.loads(line.decode())
        self.case.assertEqual(set(message), fixture_keys()[message["type"]],
                              "message fields drifted from tests/fixtures/warm_protocol.jsonl")
        return message

    def send(self, message):
        self.conn.sendall((json.dumps(message) + "\n").encode())

    def go(self, uuids=UUIDS, reserve=2048, small=4, hold=STEP_TIMEOUT):
        self.send({"type": "go", "uuids": uuids, "reserve_mib": reserve,
                   "small_pool_mib": small, "hold_timeout_secs": hold})

    def finish(self):
        stdout, stderr = self.proc.communicate(timeout=STEP_TIMEOUT)
        return self.proc.returncode, stdout.decode(), stderr.decode()

    def torch_log(self):
        if not os.path.exists(self.log):
            return []
        with open(self.log) as log:
            return [json.loads(line) for line in log]

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.communicate()
        if self.conn:
            self.conn.close()
        self.server.close()


class BootTests(unittest.TestCase):
    def harness(self):
        harness = Harness(self)
        self.addCleanup(harness.close)
        return harness

    def test_acquire_is_a_no_op_outside_gpu_watcher(self):
        h = self.harness().start(["-c", ACQUIRE_ONCE], socket_env=False)
        code, out, err = h.finish()
        self.assertEqual(code, 0, err)
        self.assertIn("LEASE None", out)
        self.assertEqual(h.torch_log(), [], "must not even touch torch")

    def test_single_process_reserves_every_selected_gpu_then_runs(self):
        h = self.harness().start(["-c", ACQUIRE_ONCE]).accept()
        hello = h.receive()
        self.assertEqual((hello["type"], hello["generation"], hello["rank"],
                          hello["local_rank"], hello["local_world_size"]),
                         ("hello", "gen-1", 0, 0, 1))
        self.assertEqual(hello["pid"], h.proc.pid)
        h.go(small=4)
        reserved = h.receive()
        self.assertEqual(reserved["type"], "reserved")
        self.assertEqual(reserved["reserved_bytes"], 2 * (3 << 20))
        h.send({"type": "run"})
        code, out, err = h.finish()
        self.assertEqual(code, 0, err)
        self.assertIn("devices=[0, 1]", out)
        log = h.torch_log()
        self.assertEqual(log[0], ["set_device", 0, ",".join(UUIDS)])
        for device in (0, 1):
            empties = [event for event in log if event[0] == "empty" and event[2] == device]
            self.assertEqual(empties[0][1], 2048 << 20)
            self.assertEqual([event[1] for event in empties[1:]], [1 << 20] * 4)
            self.assertIn(["synchronize", device], log)

    def test_torchrun_rank_reserves_only_its_local_device(self):
        env = {"RANK": "3", "LOCAL_RANK": "1", "LOCAL_WORLD_SIZE": "2"}
        h = self.harness().start(["-c", ACQUIRE_ONCE], env).accept()
        hello = h.receive()
        self.assertEqual((hello["rank"], hello["local_rank"], hello["local_world_size"]), (3, 1, 2))
        h.go(small=0)
        h.receive()
        h.send({"type": "run"})
        code, out, err = h.finish()
        self.assertEqual(code, 0, err)
        self.assertIn("devices=[1]", out)
        self.assertEqual({event[2] for event in h.torch_log() if event[0] == "empty"}, {1})

    def assert_recycled_after(self, h, kind):
        failed = h.receive()
        self.assertEqual((failed["type"], failed["kind"]), ("failed", kind))
        code, out, err = h.finish()
        self.assertEqual(code, EXIT_RECYCLE, err)
        self.assertNotIn("LEASE", out)
        return failed

    def test_cuda_initialised_before_acquire_is_fatal(self):
        h = self.harness().start(["-c", ACQUIRE_ONCE], {"FAKE_TORCH_CUDA_INITIALIZED": "1"}).accept()
        self.assertIn("initialised", self.assert_recycled_after(h, "fatal")["message"])

    def test_missing_torch_is_fatal(self):
        h = self.harness()
        os.rename(os.path.join(h.dir, "torch"), os.path.join(h.dir, "not_torch"))
        h.start(["-c", ACQUIRE_ONCE], {"PYTHONNOUSERSITE": "1"})
        h.accept()
        failed = h.receive()
        if failed["kind"] != "fatal":  # a real torch on this machine would be found instead
            self.skipTest("a real torch is importable here")
        self.assertIn("torch", failed["message"])
        self.assertEqual(h.finish()[0], EXIT_RECYCLE)

    def test_bad_rank_layout_is_fatal(self):
        env = {"LOCAL_RANK": "2", "LOCAL_WORLD_SIZE": "4"}
        h = self.harness().start(["-c", ACQUIRE_ONCE], env).accept()
        h.receive()
        h.go()
        self.assertIn("LOCAL_RANK 2", self.assert_recycled_after(h, "fatal")["message"])

    def test_non_integer_rank_is_fatal(self):
        h = self.harness().start(["-c", ACQUIRE_ONCE], {"LOCAL_RANK": "x"}).accept()
        self.assert_recycled_after(h, "fatal")

    def test_malformed_go_is_fatal(self):
        h = self.harness().start(["-c", ACQUIRE_ONCE]).accept()
        h.receive()
        h.send({"type": "go", "uuids": UUIDS})
        self.assert_recycled_after(h, "fatal")

    def test_out_of_memory_is_reported_as_retryable_oom(self):
        h = self.harness().start(["-c", ACQUIRE_ONCE], {"FAKE_TORCH_OOM": "1"}).accept()
        h.receive()
        h.go()
        self.assertIn("out of memory", self.assert_recycled_after(h, "oom")["message"])

    def assert_exits_without_running(self, h):
        code, out, err = h.finish()
        self.assertEqual(code, EXIT_RECYCLE, err)
        self.assertNotIn("LEASE", out)

    def test_abort_while_waiting_for_gpus_exits(self):
        h = self.harness().start(["-c", ACQUIRE_ONCE]).accept()
        h.receive()
        h.send({"type": "abort"})
        self.assert_exits_without_running(h)

    def test_watcher_disappearing_before_go_exits(self):
        h = self.harness().start(["-c", ACQUIRE_ONCE]).accept()
        h.receive()
        h.conn.shutdown(socket.SHUT_RDWR)  # close() alone leaves the makefile() reader holding it open
        self.assert_exits_without_running(h)

    def test_abort_while_holding_memory_exits(self):
        h = self.harness().start(["-c", ACQUIRE_ONCE]).accept()
        h.receive()
        h.go()
        h.receive()
        h.send({"type": "abort"})
        self.assert_exits_without_running(h)

    def test_silent_watcher_never_keeps_memory_beyond_hold_timeout(self):
        h = self.harness().start(["-c", ACQUIRE_ONCE]).accept()
        h.receive()
        h.go(hold=0.3)
        h.receive()  # reserved; now say nothing at all
        self.assert_exits_without_running(h)

    def test_acquire_may_be_called_only_once(self):
        script = ACQUIRE_ONCE + "\ntry:\n    b.acquire()\nexcept RuntimeError as e:\n    print('SECOND', e, flush=True)"
        h = self.harness().start(["-c", script]).accept()
        h.receive()
        h.go()
        h.receive()
        h.send({"type": "run"})
        code, out, err = h.finish()
        self.assertEqual(code, 0, err)
        self.assertIn("SECOND", out)


class LauncherTests(unittest.TestCase):
    def harness(self):
        harness = Harness(self)
        self.addCleanup(harness.close)
        with open(os.path.join(harness.dir, "train.py"), "w") as script:
            script.write(textwrap.dedent('''
                import os, sys
                import gpu_watcher_boot
                print("TRAIN", __name__, sys.argv, os.environ.get("CUDA_VISIBLE_DEVICES"),
                      os.path.dirname(os.path.abspath(__file__)) == sys.path[0], flush=True)
            '''))
        os.makedirs(os.path.join(harness.dir, "pkg"))
        open(os.path.join(harness.dir, "pkg", "__init__.py"), "w").close()
        with open(os.path.join(harness.dir, "pkg", "cli.py"), "w") as module:
            module.write("import os, sys\nprint('MODULE', __name__, sys.argv[1:], "
                         "os.environ.get('CUDA_VISIBLE_DEVICES'), flush=True)\n")
        with open(os.path.join(harness.dir, "warmmark.py"), "w") as module:
            module.write("import os\nopen(os.environ['WARM_MARK'], 'w').close()\n")
        return harness

    def grant(self, h):
        h.accept()
        h.receive()
        h.go(small=0)
        h.receive()
        h.send({"type": "run"})

    def test_script_runs_unchanged_outside_gpu_watcher(self):
        h = self.harness().start(["-m", "gpu_watcher_boot", "train.py", "--lr", "1"], socket_env=False)
        code, out, err = h.finish()
        self.assertEqual(code, 0, err)
        self.assertIn("TRAIN __main__ ['train.py', '--lr', '1'] None True", out)

    def test_script_runs_after_prewarm_and_reservation(self):
        h = self.harness()
        mark = os.path.join(h.dir, "prewarmed")
        h.start(["-m", "gpu_watcher_boot", "--", "train.py", "a"],
                {"GPU_WATCHER_PREWARM": "warmmark, ", "WARM_MARK": mark})
        h.accept()
        self.assertTrue(os.path.exists(mark), "prewarm modules must load before checking in")
        h.receive()
        h.go(small=0)
        h.receive()
        h.send({"type": "run"})
        code, out, err = h.finish()
        self.assertEqual(code, 0, err)
        self.assertIn("TRAIN __main__ ['train.py', 'a'] %s True" % ",".join(UUIDS), out)

    def test_module_target_runs_after_reservation(self):
        h = self.harness().start(["-m", "gpu_watcher_boot", "-m", "pkg.cli", "train", "cfg.yaml"])
        self.grant(h)
        code, out, err = h.finish()
        self.assertEqual(code, 0, err)
        self.assertIn("MODULE __main__ ['train', 'cfg.yaml'] %s" % ",".join(UUIDS), out)

    def test_target_never_runs_when_the_generation_is_aborted(self):
        h = self.harness().start(["-m", "gpu_watcher_boot", "train.py"]).accept()
        h.receive()
        h.send({"type": "abort"})
        code, out, err = h.finish()
        self.assertEqual(code, EXIT_RECYCLE, err)
        self.assertNotIn("TRAIN", out)

    def test_usage_errors(self):
        for args in ([], ["-m"], ["--"]):
            h = self.harness().start(["-m", "gpu_watcher_boot"] + args, socket_env=False)
            code, _, err = h.finish()
            self.assertNotEqual(code, 0)
            self.assertIn("usage", err)


if __name__ == "__main__":
    unittest.main()
