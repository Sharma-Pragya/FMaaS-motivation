"""vllm_v1_ext.py — our code inside vLLM V1's model worker.

Under V1 the model does not run in the process that builds the engine: with
VLLM_ENABLE_V1_MULTIPROCESSING=1 (the default, how vLLM ships) it runs in a
separate EngineCore process, spawned, so monkeypatches made in the serving
process never reach it. vLLM's own hook into that process is
``worker_extension_cls``: the class's module is imported in the worker before
the worker is built (vllm/worker/worker_base.py, WorkerWrapperBase.init_worker),
and its methods become callable through ``LLMEngine.collective_rpc``.
runtime.VLLMRuntime.load() passes ``device.vllm_v1_ext.FMaaSWorkerExtension``
on every V1 engine, so this module is imported in the worker in both V1 modes
(separate EngineCore process, or in-process).

Two jobs:

1. TPC pinning (only when FMAAS_TPC_DISABLE_MASK is set; server._setup_tpc
   sets it from --tpc-partition / --tpc-share). The V0 hooks in runtime.py
   (_mask_graph_capture, _mask_execute_model) patch V0 modules and do not apply
   here. The V1 equivalents, applied at import time below:

     eager kernels   gpu_worker.Worker.execute_model runs under
                     torch.cuda.stream(masked). It is wrapped at the method, so
                     it holds whichever thread vLLM steps from (EngineCore's
                     busy loop, or our step-loop thread in-process).
     CUDA graphs     libsmctrl bakes the mask in at capture. V1 captures with
                     torch.cuda.graph(g, pool=...) and no stream
                     (vllm/compilation/cuda_graph.py), i.e. on
                     torch.cuda.graph.default_capture_stream, and wraps the
                     capture in parallel_state.graph_capture(), which makes a
                     fresh unmasked stream. Both are pointed at the masked
                     stream before capture_model() runs.

   A silent fallback would mean no isolation, so a failure to patch raises.

2. Memory and status readers for runtime.py. Under V1 the engine's model
   runner lives in the worker, so model_weights_bytes / kv_cache_bytes /
   whether the pin took are read through collective_rpc.
"""
from __future__ import annotations

import ctypes
import os
from contextlib import contextmanager

_MASK_ENV = "FMAAS_TPC_DISABLE_MASK"     # hex, 128-bit libsmctrl disable mask
_LIB_ENV = "FMAAS_TPC_LIB"               # absolute path to libsmctrl.so
_TPCS_ENV = "FMAAS_TPC_PARTITION"        # the enabled TPC ids, for logs

_state = {"patched": False, "stream": None, "captures": 0, "eager_calls": 0}


def _disable_mask() -> int | None:
    raw = os.environ.get(_MASK_ENV)
    return int(raw, 16) if raw else None


def _masked_stream():
    """The TPC-masked stream of this worker, made on first use (the worker's
    CUDA device has to be set first: Worker.init_device runs before any of the
    patched calls)."""
    if _state["stream"] is None:
        import torch
        mask = _disable_mask()
        lib = ctypes.CDLL(os.environ[_LIB_ENV])
        lib.libsmctrl_set_stream_mask_ext.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
        lib.libsmctrl_set_stream_mask_ext.restype = None
        stream = torch.cuda.Stream(device=torch.cuda.current_device())
        lib.libsmctrl_set_stream_mask_ext(
            ctypes.c_void_p(stream.cuda_stream),
            ctypes.c_uint64(mask & 0xFFFFFFFFFFFFFFFF),
            ctypes.c_uint64((mask >> 64) & 0xFFFFFFFFFFFFFFFF))
        _state["stream"] = stream
        print(f"[TPC] V1 worker (pid {os.getpid()}): masked stream made, "
              f"TPCs {os.environ.get(_TPCS_ENV, '?')}", flush=True)
    return _state["stream"]


def _patch_for_tpc() -> None:
    import torch
    import vllm.v1.worker.gpu_model_runner as gmr
    import vllm.v1.worker.gpu_worker as gw
    from vllm.distributed.parallel_state import (
        GraphCaptureContext, get_pp_group, get_tp_group)

    if not hasattr(gw.Worker, "execute_model") or not hasattr(gmr, "graph_capture"):
        raise RuntimeError("vllm_v1_ext: vLLM V1 internals moved "
                           "(Worker.execute_model / gpu_model_runner.graph_capture); "
                           "refusing to run unpinned")

    inner_execute = gw.Worker.execute_model

    def execute_model_masked(self, *args, **kwargs):
        _state["eager_calls"] += 1
        with torch.cuda.stream(_masked_stream()):
            return inner_execute(self, *args, **kwargs)

    gw.Worker.execute_model = execute_model_masked

    @contextmanager
    def graph_capture_masked(device=None):
        stream = _masked_stream()
        # Piecewise capture (cuda_graph.CUDAGraphWrapper) passes no stream to
        # torch.cuda.graph, so it captures on this class attribute.
        torch.cuda.graph.default_capture_stream = stream
        _state["captures"] += 1
        context = GraphCaptureContext(stream)
        with get_tp_group().graph_capture(context), \
                get_pp_group().graph_capture(context):
            yield context

    gmr.graph_capture = graph_capture_masked
    _state["patched"] = True
    print(f"[TPC] V1 worker (pid {os.getpid()}): execute_model and graph capture "
          f"pinned to TPCs {os.environ.get(_TPCS_ENV, '?')}", flush=True)


if _disable_mask() is not None:
    _patch_for_tpc()


class FMaaSWorkerExtension:
    """Mixed into vLLM's V1 Worker (worker_extension_cls). Method names are
    prefixed: vLLM refuses an extension that shadows a Worker attribute."""

    def fmaas_weights_bytes(self) -> int:
        return int(getattr(self.model_runner, "model_memory_usage", 0) or 0)

    def fmaas_kv_cache_bytes(self) -> int:
        # Per-layer KV tensors can be views of one buffer: count each storage once.
        seen, total = set(), 0
        caches = getattr(self.model_runner, "kv_caches", []) or []
        flat = []
        for c in caches:
            flat.extend(c if isinstance(c, (list, tuple)) else [c])
        for t in flat:
            st = t.untyped_storage()
            if st.data_ptr() in seen:
                continue
            seen.add(st.data_ptr())
            total += st.nbytes()
        return total

    def fmaas_tpc_status(self) -> dict:
        mask = _disable_mask()
        return {"requested": mask is not None, "patched": _state["patched"],
                "stream_made": _state["stream"] is not None,
                "graph_captures": _state["captures"],
                "eager_calls": _state["eager_calls"],
                "tpcs": os.environ.get(_TPCS_ENV), "pid": os.getpid()}
