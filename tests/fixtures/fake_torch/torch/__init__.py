import json
import os

uint8 = "uint8"


class OutOfMemoryError(RuntimeError):
    pass


def _log(*event):
    path = os.environ.get("FAKE_TORCH_LOG")
    if path:
        with open(path, "a") as log:
            log.write(json.dumps(event) + "\n")


class device(object):
    def __init__(self, kind, index):
        self.type, self.index = kind, index


def empty(size, dtype=None, device=None):
    if os.environ.get("FAKE_TORCH_OOM"):
        raise OutOfMemoryError("CUDA out of memory (fake)")
    once = os.environ.get("FAKE_TORCH_OOM_ONCE")
    if once:
        try:
            with open(once, "x"):
                pass
        except FileExistsError:
            pass
        else:
            raise OutOfMemoryError("CUDA out of memory once (fake)")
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
