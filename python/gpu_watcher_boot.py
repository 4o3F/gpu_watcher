"""Training-side half of gpu-watcher's warm mode (see docs/warm-mode.md).

Two entry points share one protocol:

* ``gpu_watcher_boot.acquire()`` inside the training script: blocks until the
  watcher has selected GPUs and this process has reserved memory on them.
* ``python -m gpu_watcher_boot [-m module | script] [args...]``: prewarm,
  ``acquire()``, then run the original entry point in this interpreter.

Outside gpu-watcher (no ``GPU_WATCHER_SOCKET``) ``acquire()`` does nothing and
the ``-m`` form simply runs the target. Only the standard library and torch
are used; this file is embedded in the gpu-watcher binary and placed on
``PYTHONPATH`` at run time, so it never needs to be installed.

Protocol: one JSON object per line over a Unix stream socket; every write is
flushed immediately. Once GPU memory is held, every wait is bounded, so a
silent or dead watcher can never leave a reservation behind.
"""

import json
import os
import runpy
import socket
import sys
import time

__all__ = ["acquire", "Lease"]

ENV_SOCKET = "GPU_WATCHER_SOCKET"
ENV_GENERATION = "GPU_WATCHER_GENERATION"
ENV_PREWARM = "GPU_WATCHER_PREWARM"

# Exit status used whenever this generation must disappear (abort, failure, timeout).
# The watcher recycles the whole process group, so the specific value is informational.
EXIT_RECYCLE = 75

MIB = 1 << 20

_acquired = False


class Lease(object):
    """What ``acquire()`` obtained. ``uuids`` is the visible-device list (logical
    order), ``devices`` the logical CUDA indices this process reserved."""

    def __init__(self, uuids, devices, reserve_mib, small_pool_mib):
        self.uuids = list(uuids)
        self.devices = list(devices)
        self.reserve_mib = reserve_mib
        self.small_pool_mib = small_pool_mib

    def __repr__(self):
        return "Lease(uuids=%r, devices=%r, reserve_mib=%r, small_pool_mib=%r)" % (
            self.uuids, self.devices, self.reserve_mib, self.small_pool_mib)


class _Fatal(Exception):
    """A failure that retrying with another GPU set cannot fix."""


class _Channel(object):
    def __init__(self, path):
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.connect(path)
        self._reader = self._sock.makefile("rb")

    def send(self, message):
        data = (json.dumps(message, separators=(",", ":")) + "\n").encode("utf-8")
        self._sock.sendall(data)  # unbuffered: nothing can linger in a userspace buffer

    def receive(self, timeout):
        """Next message, or None on EOF/timeout/garbage (all mean: give up)."""
        self._sock.settimeout(timeout)
        try:
            line = self._reader.readline()
        except (socket.timeout, OSError):
            return None
        if not line:
            return None
        try:
            message = json.loads(line.decode("utf-8"))
        except ValueError:
            return None
        return message if isinstance(message, dict) else None

    def close(self):
        try:
            self._reader.close()
        finally:
            self._sock.close()


def _int_env(name, default):
    value = os.environ.get(name)
    if value is None or value == "":
        return default
    try:
        return int(value)
    except ValueError:
        raise _Fatal("%s=%r is not an integer" % (name, value))


def _process_age():
    """Seconds since this process started (prewarm time reported to the watcher)."""
    try:
        with open("/proc/self/stat") as stat:
            start_ticks = int(stat.read().rsplit(")", 1)[1].split()[19])
        with open("/proc/uptime") as uptime:
            now = float(uptime.read().split()[0])
        return max(0.0, now - start_ticks / float(os.sysconf("SC_CLK_TCK")))
    except (OSError, ValueError, IndexError):
        return 0.0


def _leave(channel, kind, message):
    """Report a failure and vanish; CUDA memory is released by process exit."""
    try:
        channel.send({"type": "failed", "kind": kind, "message": str(message)[:500]})
    except OSError:
        pass
    _exit(EXIT_RECYCLE)


def _exit(code):
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)  # skip user cleanup/atexit: this generation is being discarded


def _reserve(torch, devices, reserve_mib, small_pool_mib):
    """Allocate then free, leaving the blocks cached in PyTorch's allocator."""
    started = time.monotonic()
    for device in devices:
        target = torch.device("cuda", device)
        held = [torch.empty(reserve_mib * MIB, dtype=torch.uint8, device=target)]
        # Requests <= 1 MiB use separate 2 MiB small-pool segments (two 1 MiB blocks each).
        held.extend(torch.empty(MIB, dtype=torch.uint8, device=target)
                    for _ in range(small_pool_mib))
        torch.cuda.synchronize(target)
        del held
    reserved = sum(torch.cuda.memory_reserved(device) for device in devices)
    return time.monotonic() - started, reserved


def acquire():
    """Block until gpu-watcher has granted GPUs and memory is reserved on them.

    Returns a ``Lease``, or ``None`` when not running under gpu-watcher. Code
    executed before this call is re-run if a reservation fails and the watcher
    restarts the process group, so it must be repeatable and must not use CUDA.
    """
    global _acquired
    path = os.environ.get(ENV_SOCKET)
    if not path:
        return None
    if _acquired:
        raise RuntimeError("gpu_watcher_boot.acquire() may be called only once per process")
    _acquired = True

    channel = _Channel(path)
    try:
        rank = _int_env("RANK", 0)
        local_rank = _int_env("LOCAL_RANK", 0)
        local_world_size = _int_env("LOCAL_WORLD_SIZE", 1)
        import torch  # noqa: E402 - the caller's prewarm normally imported it already
        if torch.cuda.is_initialized():
            raise _Fatal("CUDA was initialised before acquire(); GPUs can no longer be assigned")
    except _Fatal as error:
        _leave(channel, "fatal", error)
    except ImportError as error:
        _leave(channel, "fatal", "cannot import torch: %s" % error)

    channel.send({
        "type": "hello",
        "generation": os.environ.get(ENV_GENERATION, ""),
        "rank": rank,
        "local_rank": local_rank,
        "local_world_size": local_world_size,
        "pid": os.getpid(),
        "ready_secs": round(_process_age(), 3),
    })

    go = channel.receive(timeout=None)  # waiting for GPUs may legitimately take hours
    if go is None or go.get("type") != "go":
        _exit(EXIT_RECYCLE)  # abort, EOF or a broken watcher: this generation is over
    try:
        uuids = [str(uuid) for uuid in go["uuids"]]
        reserve_mib = int(go["reserve_mib"])
        small_pool_mib = int(go["small_pool_mib"])
        hold_timeout = float(go["hold_timeout_secs"])
    except (KeyError, TypeError, ValueError) as error:
        _leave(channel, "fatal", "malformed go message: %r" % (error,))

    if local_world_size == 1:
        devices = list(range(len(uuids)))
    elif 0 <= local_rank < len(uuids):
        devices = [local_rank]
    else:
        _leave(channel, "fatal", "LOCAL_RANK %d has no GPU among %d selected"
               % (local_rank, len(uuids)))

    os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
    try:
        torch.cuda.set_device(devices[0])
        secs, reserved = _reserve(torch, devices, reserve_mib, small_pool_mib)
    except torch.cuda.OutOfMemoryError as error:
        _leave(channel, "oom", error)
    except Exception as error:  # driver/runtime errors: another GPU set may work
        _leave(channel, "cuda_error", "%s: %s" % (type(error).__name__, error))

    channel.send({"type": "reserved", "secs": round(secs, 3), "reserved_bytes": reserved})
    verdict = channel.receive(timeout=hold_timeout)  # holding GPUs: never wait unbounded
    channel.close()
    if verdict is None or verdict.get("type") != "run":
        _exit(EXIT_RECYCLE)
    return Lease(uuids, devices, reserve_mib, small_pool_mib)


def _prewarm():
    for name in os.environ.get(ENV_PREWARM, "").split(","):
        name = name.strip()
        if name:
            __import__(name)


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    usage = "usage: python -m gpu_watcher_boot [-m module | script] [args...]"
    if args[:1] == ["--"]:
        args = args[1:]
    if not args:
        sys.exit(usage)
    if args[0] == "-m":
        if len(args) < 2:
            sys.exit(usage)
        module, rest = args[1], args[2:]
        if os.environ.get(ENV_SOCKET):
            _prewarm()
            acquire()
        sys.argv = [module] + rest
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    else:
        script, rest = args[0], args[1:]
        if os.environ.get(ENV_SOCKET):
            _prewarm()
            acquire()
        # Mirror `python script.py`: the script's directory comes first on sys.path.
        sys.path[0] = os.path.dirname(os.path.abspath(script))
        sys.argv = [script] + rest
        runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
