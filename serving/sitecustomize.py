"""sitecustomize.py — let vLLM be pinned to a MIG slice.

Imported by CPython's site module at interpreter startup, before any user code,
in every process started with this directory on PYTHONPATH.

Why it has to be here
---------------------
vLLM picks its GPU only through CUDA_VISIBLE_DEVICES, and a MIG instance can be
named only by its UUID: a numeric index resolves to instance 0 and nothing else
(CUDA_VISIBLE_DEVICES=1 on a MIG GPU is "Invalid device id", so every server
given an index lands on the same slice and they OOM one by one). But vLLM does
int() on that value --

    vllm/platforms/interface.py   Platform.device_id_to_physical_device_id
        device_ids = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
        return int(device_ids[device_id])          # ValueError on a UUID

-- so naming the slice raises during model-architecture inspection, long before
the engine is built.

Patching the server process is not enough, because that value is parsed in
three processes:

  1. the server itself;
  2. vLLM's model-inspection subprocess, "python -m
     vllm.model_executor.models.registry", spawned from
     EngineArgs.create_model_config() -- before any worker machinery exists, so
     worker_extension_cls (how device/vllm_v1_ext.py reaches the worker for TPC
     masking) is not yet known and cannot reach it;
  3. V1's EngineCore subprocess, whose CUDA_VISIBLE_DEVICES the *parent*
     rebuilds at vllm/v1/engine/utils.py from this same function -- so its
     device is already chosen by the time any in-process hook runs in the child.

TPC masking can be installed late, from inside the worker, because libsmctrl
reconfigures a stream that already exists. Device selection cannot: CUDA reads
CUDA_VISIBLE_DEVICES once, when the context is created, and it is immutable
afterwards. sitecustomize is the one hook early enough for all three processes,
and both subprocesses inherit PYTHONPATH.

What it does
------------
Splits the single return value two ways, which is the whole difficulty:

  * the UUID, unchanged, for everyone else -- above all case 3, where the child
    must bind the same slice we did;
  * 0, an int, while one of the four pynvml.nvmlDeviceGetHandleByIndex readers
    in vllm/platforms/cuda.py is running. NVML indexes *physical* GPUs and MIG
    instances are not in that namespace (they need
    nvmlDeviceGetMigDeviceHandleByIndex), so the parent GPU is the right handle
    for what vLLM asks of it -- compute capability and device name.

The KV-cache budget does not go through NVML: it comes from
torch.cuda.mem_get_info() via vllm.utils.MemorySnapshot, which is slice-aware
and reports the slice's own total. get_device_total_memory() does go through
NVML and so reports the parent's full memory; it is read at
vllm/engine/arg_utils.py for an auto-configuration decision, not for the
budget.

Inert unless CUDA_VISIBLE_DEVICES names something non-numeric, so ordinary runs
-- and any other process that happens to have this directory on PYTHONPATH --
behave exactly as before. FMAAS_MIG_COMPAT=0 disables it outright.
"""
from __future__ import annotations

import os
import sys
import threading

#: True once the patches are installed; run.sh preflights MIG against this.
MIG_COMPAT_ACTIVE = False

_ENV = "CUDA_VISIBLE_DEVICES"


def _uuid_entry() -> str | None:
    """The first CUDA_VISIBLE_DEVICES entry, if it names a device by UUID."""
    raw = os.environ.get(_ENV, "")
    if not raw:
        return None
    first = raw.split(",")[0].strip()
    if not first or first.lstrip("+-").isdigit():
        return None
    return first


def _install() -> None:
    global MIG_COMPAT_ACTIVE

    # Which NVML reader, if any, is running on this thread. The parse below
    # answers with an int only for these; everybody else keeps the UUID.
    scope = threading.local()

    def patch_interface(mod) -> None:
        platform = mod.Platform
        original = platform.device_id_to_physical_device_id.__func__

        def device_id_to_physical_device_id(cls, device_id: int):
            raw = os.environ.get(cls.device_control_env_var, "")
            if raw:
                entry = raw.split(",")[device_id].strip()
                if entry and not entry.lstrip("+-").isdigit():
                    return 0 if getattr(scope, "in_nvml", False) else entry
            return original(cls, device_id)

        platform.device_id_to_physical_device_id = classmethod(
            device_id_to_physical_device_id)

    def patch_cuda(mod) -> None:
        platform = getattr(mod, "CudaPlatform", None)
        if platform is None:
            raise RuntimeError("vllm.platforms.cuda has no CudaPlatform")

        def wrap(bound):
            def reader(cls, *args, **kwargs):
                previous = getattr(scope, "in_nvml", False)
                scope.in_nvml = True
                try:
                    return bound(*args, **kwargs)
                finally:
                    scope.in_nvml = previous
            return reader

        wrapped = []
        for name in ("get_device_capability", "get_device_name",
                     "get_device_uuid", "get_device_total_memory"):
            bound = getattr(platform, name, None)
            if bound is None:          # NonNvmlCudaPlatform lacks get_device_uuid
                continue
            setattr(platform, name, classmethod(wrap(bound)))
            wrapped.append(name)
        if not wrapped:
            raise RuntimeError(
                f"{platform.__name__} exposes none of the NVML readers; "
                "vLLM internals moved and this shim needs updating")

    targets = {
        "vllm.platforms.interface": patch_interface,
        "vllm.platforms.cuda": patch_cuda,
    }

    import importlib.abc
    import importlib.util

    class Loader(importlib.abc.Loader):
        """Runs the real loader, then the patch for that module."""

        def __init__(self, inner, apply):
            self._inner = inner
            self._apply = apply

        def create_module(self, spec):
            return self._inner.create_module(spec)

        def exec_module(self, module):
            self._inner.exec_module(module)
            # A silent miss here would mean a server pinned to the wrong slice,
            # which reads as a plain out-of-memory error much later. Fail loudly.
            self._apply(module)

    class Finder(importlib.abc.MetaPathFinder):
        def __init__(self):
            self._busy = set()

        def find_spec(self, fullname, path=None, target=None):
            apply = targets.get(fullname)
            if apply is None or fullname in self._busy:
                return None
            # find_spec walks sys.meta_path again for the same name; the guard
            # lets that second pass through to the normal finders.
            self._busy.add(fullname)
            try:
                spec = importlib.util.find_spec(fullname)
            except (ImportError, AttributeError, ValueError):
                return None
            finally:
                self._busy.discard(fullname)
            if spec is None or spec.loader is None:
                return None
            spec.loader = Loader(spec.loader, apply)
            return spec

    sys.meta_path.insert(0, Finder())
    MIG_COMPAT_ACTIVE = True


if os.environ.get("FMAAS_MIG_COMPAT", "1") != "0":
    _entry = _uuid_entry()
    if _entry is not None:
        _install()
        if os.environ.get("FMAAS_MIG_COMPAT_QUIET", "0") != "1":
            print(f"[mig_compat] pid {os.getpid()}: vLLM will accept "
                  f"{_ENV}={_entry[:22]}…", file=sys.stderr)
