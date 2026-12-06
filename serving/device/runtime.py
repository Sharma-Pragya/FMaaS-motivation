import inspect
import os
import threading
import time
from abc import ABC, abstractmethod
from contextlib import nullcontext
from dataclasses import dataclass

import numpy as np

from fmtk.logger import Logger
from device.model_loader import ModelLoader


# ---------------------------------------------------------------------------
# Backbone capability detection
# ---------------------------------------------------------------------------

_FORWARD_ADAPTERS_CACHE: dict[int, bool] = {}


def _backbone_supports_adapters(forward_callable) -> bool:
    """True iff `forward(...)` accepts an `adapters` kwarg (or **kwargs).

    Used to decide between the multi-LoRA path (one batched forward with
    `adapters=[...]`) and the fallback path (per-adapter set_adapter +
    sub-batched forward). Inspecting once per backbone class is cheap;
    we cache by id() of the bound method.
    """
    key = id(forward_callable)
    cached = _FORWARD_ADAPTERS_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        sig = inspect.signature(forward_callable)
    except (TypeError, ValueError):
        _FORWARD_ADAPTERS_CACHE[key] = False
        return False
    params = sig.parameters
    has_adapters = "adapters" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )
    _FORWARD_ADAPTERS_CACHE[key] = has_adapters
    return has_adapters


# ---------------------------------------------------------------------------
# Result types
# ---------------------------------------------------------------------------

@dataclass
class BatchRunResult:
    outputs: list             # list[np.ndarray] per sample, each flattened
    start_time_ns: int
    end_time_ns: int
    proc_time_ns: int         # backbone forward time (ns)
    swap_time_ns: list[int]   # per-task decoder lookup time (ns)
    decoder_time_ns: list[int]# per-task decoder forward time (ns)
    gpu_alloc_peak_mb: float  # peak GPU memory allocated during this batch (MB)


@dataclass
class BackboneResult:
    feats_by_idx: dict        # {orig_idx: feature tensor slice}
    task_names: list[str]
    start_time_ns: int
    backbone_end_time_ns: int
    proc_time_ns: int
    peak_bytes: int
    backbone_event: object | None = None  # CUDA event recorded after backbone forward,
                                          # for decoder streams to wait on


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------

class BaseRuntime(ABC):
    """Shared lifecycle interface for all runtime backends.

    Concrete subclasses implement load / swap_backbone / add_decoders using
    whatever backend they own (PyTorch pipeline, vLLM engine, …).
    Inference is intentionally NOT on this base class — PyTorchRuntime exposes
    run_batch() (numpy in, numpy out) while VLLMRuntime exposes async infer()
    (prompt string in, text out). Forcing a common signature would lie about
    the contract.
    """

    @abstractmethod
    def load(self, backbone: str, decoders: list, **kwargs) -> Logger:
        """Load backbone + decoders. Returns op Logger with timing."""

    @abstractmethod
    def swap_backbone(self, backbone: str, decoders: list) -> Logger:
        """Release current backbone, load new one."""

    @abstractmethod
    def add_decoders(self, decoders: list) -> Logger:
        """Hot-add decoder heads to the loaded backbone."""

    @abstractmethod
    def add_adapters(self, adapters: list) -> Logger:
        """Hot-add LoRA adapters to the loaded backbone."""

    def remove_decoders(self, task_names: list) -> Logger:
        """Remove decoders for the given tasks and free GPU memory.
        Default no-op; override in concrete runtimes that support it."""
        from fmtk.logger import Logger
        return Logger(None, "noop")


# ---------------------------------------------------------------------------
# PyTorch runtime (TSFM backbones + MLP decoders)
# ---------------------------------------------------------------------------

class PyTorchRuntime(BaseRuntime):
    """Owns a ModelLoader and a single Logger. All operations — load, swap,
    add_decoder, run_batch — record into the same Logger automatically via
    the Pipeline (which holds the same Logger reference).

    Call self.logger.summary() for per-section averages, or .save() to persist.
    """

    def __init__(self, loader: ModelLoader | None = None, cuda_stream=None):
        self._lock   = threading.RLock()
        self._loader = loader if loader is not None else ModelLoader()
        self.logger  = Logger(self._loader.device, "runtime")
        self._loader.logger = self.logger
        self.pipeline = None
        self.decoders = None
        self.adapters = None
        # Always use a dedicated (non-default) CUDA stream to avoid implicit
        # synchronisation overhead of the default stream under concurrent load.
        if cuda_stream is None:
            import torch
            device = self._loader.device
            if str(device).startswith("cuda"):
                cuda_stream = torch.cuda.Stream(device=device)
        self._cuda_stream = cuda_stream

    def _sync(self):
        self.pipeline = self._loader.pipeline
        self.decoders = self._loader.decoders
        self.adapters = self._loader.adapters

    def load(self, backbone: str, decoders: list, **kwargs) -> Logger:
        with self._lock:
            op_log = self._loader.load_models(
                backbone, decoders,
                model_config=kwargs.get("model_config"),
            )
            self._sync()
            return op_log

    def swap_backbone(self, backbone: str, decoders: list) -> Logger:
        with self._lock:
            op_log = self._loader.swap_backbone(backbone, decoders)
            self._sync()
            return op_log

    def add_decoders(self, decoders: list) -> Logger:
        with self._lock:
            op_log = self._loader.add_decoder(decoders)
            self._sync()
            return op_log

    def add_adapters(self, adapters: list) -> Logger:
        with self._lock:
            op_log = self._loader.add_adapter(adapters)
            self._sync()
            return op_log

    def remove_decoders(self, task_names: list) -> Logger:
        with self._lock:
            op_log = self._loader.remove_decoder(task_names)
            self._sync()
            return op_log

    def run_backbone(
        self,
        x: np.ndarray,
        task_names: list[str],
        mask: np.ndarray | None = None,
        questions: list[str | None] | None = None,
    ) -> BackboneResult:
        """Run encoder+backbone forward(s) only; return features per request.

        Adapter-grouping preserved from the original run_batch path.
        """
        import torch
        with self._lock:
            if self.pipeline is None:
                raise RuntimeError("pipeline_not_loaded: backbone has not been loaded yet")
            device   = self._loader.device
            is_cuda  = str(device).startswith("cuda")
            start_ns = time.time_ns()

            if x is None:
                bx     = None
                b_mask = None
            elif isinstance(x, list):
                # staging=gpu: per-request GPU tensors; join them on this
                # runtime's stream (stays inside a TPC partition if pinned).
                with (torch.cuda.stream(self._cuda_stream) if self._cuda_stream else nullcontext()):
                    bx = torch.cat(x, dim=0)
                    b_mask = torch.cat(mask, dim=0) if mask is not None else None
            else:
                bx = torch.from_numpy(x)
                b_mask = torch.from_numpy(mask) if mask is not None else None

            adapters_map = self.adapters or {}
            # Per-sample adapter list: one entry per request in the batch
            # (in task_names order). The backbone forward routes each sample
            # through its own LoRA in a single batched pass — no per-adapter
            # set_adapter / forward splitting.
            adapters_list = [adapters_map.get(task) for task in task_names]
            indices = list(range(len(task_names)))
            has_any_adapter = any(a is not None for a in adapters_list)
            # Backbones that declare an `adapters=` kwarg (e.g. moment.py)
            # take the multi-LoRA fused path. Backbones without it (e.g.
            # Qwen-VLM) fall back to per-adapter set_adapter + sub-batched
            # forwards. Backbones without LoRA at all just get plain forward.
            backbone_accepts_adapters = _backbone_supports_adapters(
                self.pipeline.model_instance.forward
            )
            use_fallback_split = has_any_adapter and not backbone_accepts_adapters
            # Only pass `adapters=` when at least one sample actually maps to
            # an adapter slot AND the backbone accepts the kwarg.
            forward_kwargs = (
                {"adapters": adapters_list}
                if (has_any_adapter and backbone_accepts_adapters)
                else {}
            )

            feats_by_idx: dict[int, object] = {}
            proc_time_ns = 0
            peak_bytes   = 0

            stream_ctx = torch.cuda.stream(self._cuda_stream) if self._cuda_stream else nullcontext()
            with stream_ctx, torch.no_grad():
                if use_fallback_split:
                    # Fallback path for backbones without `adapters=` support:
                    # split the batch by adapter, set_adapter / unload_adapter
                    # between groups, and run one sub-batched forward per
                    # group. Same semantics as before the multi-LoRA change.
                    groups: list[tuple[str | None, list[int]]] = []
                    for idx, a in enumerate(adapters_list):
                        if groups and groups[-1][0] == a:
                            groups[-1][1].append(idx)
                        else:
                            groups.append((a, [idx]))

                    for adapter_name, group_indices in groups:
                        if adapter_name is not None:
                            self.pipeline.set_adapter(adapter_name)
                        else:
                            self.pipeline.unload_adapter()

                        sub_mask = b_mask[group_indices] if b_mask is not None else None

                        bb_start = time.time_ns()
                        if questions is not None:
                            sub_q = [questions[i] for i in group_indices]
                            if bx is not None:
                                sub_x = bx[group_indices]
                                sub_feats = self.pipeline.model_instance.forward(
                                    (sub_x, sub_q), sub_mask
                                )
                            else:
                                sub_feats = self.pipeline.model_instance.forward(
                                    (None, sub_q), sub_mask
                                )
                        else:
                            sub_x = bx[group_indices]
                            sub_feats = self.pipeline.model_instance.forward(
                                sub_x, sub_mask
                            )
                        if is_cuda:
                            self._cuda_stream.synchronize() if self._cuda_stream else torch.cuda.synchronize(device)
                        proc_time_ns += time.time_ns() - bb_start

                        if is_cuda:
                            cur_bytes = torch.cuda.memory_allocated(device)
                            if cur_bytes > peak_bytes:
                                peak_bytes = cur_bytes

                        for out_pos, orig_idx in enumerate(group_indices):
                            feats_by_idx[orig_idx] = sub_feats[out_pos : out_pos + 1]
                else:
                    sub_mask = b_mask if b_mask is not None else None

                    bb_start = time.time_ns()
                    if questions is not None:
                        if bx is not None:
                            sub_feats = self.pipeline.model_instance.forward(
                                (bx, questions), sub_mask, **forward_kwargs,
                            )
                        else:
                            sub_feats = self.pipeline.model_instance.forward(
                                (None, questions), sub_mask, **forward_kwargs,
                            )
                    else:
                        sub_feats = self.pipeline.model_instance.forward(
                            bx, sub_mask, **forward_kwargs,
                        )
                    if is_cuda:
                        # Stream-local sync, not device-wide — lets decoder
                        # threads on OTHER streams keep running.
                        self._cuda_stream.synchronize() if self._cuda_stream else torch.cuda.synchronize(device)
                    proc_time_ns += time.time_ns() - bb_start

                    if is_cuda:
                        cur_bytes = torch.cuda.memory_allocated(device)
                        if cur_bytes > peak_bytes:
                            peak_bytes = cur_bytes

                    for out_pos, orig_idx in enumerate(indices):
                        feats_by_idx[orig_idx] = sub_feats[out_pos : out_pos + 1]

            # Record an event on the backbone stream so decoder streams can
            # wait on it without a CPU-side barrier.
            backbone_event = None
            if is_cuda and self._cuda_stream is not None:
                backbone_event = torch.cuda.Event()
                backbone_event.record(self._cuda_stream)

            return BackboneResult(
                feats_by_idx=feats_by_idx,
                task_names=list(task_names),
                start_time_ns=start_ns,
                backbone_end_time_ns=time.time_ns(),
                proc_time_ns=proc_time_ns,
                peak_bytes=peak_bytes,
                backbone_event=backbone_event,
            )

    def run_decoders(
        self,
        task_name: str,
        indices: list[int],
        feats: list,
        n_total: int,
        decoder_stream=None,
        backbone_event=None,
    ) -> tuple[list, list[int], list[int], int]:
        """Run the decoder for one task across the given feature slices.

        Returns (outputs_sparse, swap_times_sparse, decoder_times_sparse, peak_bytes)
        where *_sparse are length-n_total lists with entries only at `indices`.
        Intended to be called on a per-task worker thread.

        If `decoder_stream` is provided, the decoder runs on that stream
        (instead of the backbone stream). `backbone_event` is an event recorded
        on the backbone stream; the decoder stream will wait on it so backbone
        feature writes are visible before the decoder reads them.
        """
        import torch
        import torch.nn as nn

        device  = self._loader.device
        is_cuda = str(device).startswith("cuda")
        outputs       = [None] * n_total
        swap_times    = [0] * n_total
        decoder_times = [0] * n_total
        peak_bytes    = 0

        # Prefer the per-decoder stream when provided; fall back to the shared one.
        stream = decoder_stream if decoder_stream is not None else self._cuda_stream
        stream_ctx = torch.cuda.stream(stream) if stream else nullcontext()

        # Cross-stream dependency: decoder must not read features before the
        # backbone has finished writing them. wait_event is async (CPU-side
        # it just enqueues a wait on this stream).
        if is_cuda and stream is not None and backbone_event is not None:
            stream.wait_event(backbone_event)

        swap_start = time.time_ns()
        decoder_name = self.decoders.get(task_name)
        active_decoder = self.pipeline.decoders[decoder_name] if decoder_name else None
        swap_elapsed = time.time_ns() - swap_start
        for index in indices:
            swap_times[index] = swap_elapsed

        dec_start = time.time_ns()
        if active_decoder is not None:
            feat_input = torch.cat(feats, dim=0)
            with stream_ctx, torch.no_grad():
                logits = active_decoder.forward(feat_input)
                if isinstance(active_decoder.criterion, nn.CrossEntropyLoss):
                    logits = torch.argmax(logits, dim=1)
            # Stream-local sync — waits only for THIS decoder's kernels on its
            # own stream, not the whole device. Other decoder threads on their
            # own streams are unaffected.
            if is_cuda and stream is not None:
                stream.synchronize()
            result_batch = logits.detach().cpu().numpy()
            if result_batch.ndim == 0:
                result_batch = result_batch.reshape(1)
            batched_results = [np.asarray(result_batch[i:i + 1]) for i in range(len(indices))]
        else:
            batched_results = []
            for feat_i in feats:
                if isinstance(feat_i, (list, str)):
                    text = feat_i[0] if isinstance(feat_i, list) else feat_i
                    batched_results.append(np.array([text], dtype=object))
                else:
                    batched_results.append(feat_i.detach().cpu().float().numpy())

        dec_elapsed = time.time_ns() - dec_start
        per_item_dec_elapsed = dec_elapsed // max(len(indices), 1)
        for index, result_i in zip(indices, batched_results):
            decoder_times[index] = per_item_dec_elapsed
            outputs[index] = result_i.reshape(-1)

        return outputs, swap_times, decoder_times, peak_bytes

    def run_batch(
        self,
        x: np.ndarray,
        task_names: list[str],
        mask: np.ndarray | None = None,
        questions: list[str | None] | None = None,
    ) -> BatchRunResult:
        """Backbone + decoder on one thread (used by isolation_mode=none).

        The batcher path uses run_backbone + per-task run_decoders directly
        so the decoder stage can run on a task-owned thread.
        """
        bb = self.run_backbone(x, task_names, mask, questions)

        outputs       = [None] * len(task_names)
        swap_times    = [0] * len(task_names)
        decoder_times = [0] * len(task_names)
        peak_bytes    = bb.peak_bytes

        task_groups: dict[str, list[int]] = {}
        for index, task_name in enumerate(task_names):
            task_groups.setdefault(task_name, []).append(index)

        with self._lock:
            for task_name, indices in task_groups.items():
                feats = [bb.feats_by_idx[i] for i in indices]
                outs, swaps, decs, pb = self.run_decoders(task_name, indices, feats, len(task_names))
                for i in indices:
                    outputs[i] = outs[i]
                    swap_times[i] = swaps[i]
                    decoder_times[i] = decs[i]
                if pb > peak_bytes:
                    peak_bytes = pb

        end_ns = time.time_ns()
        return BatchRunResult(
            outputs=outputs,
            start_time_ns=bb.start_time_ns,
            end_time_ns=end_ns,
            proc_time_ns=bb.proc_time_ns,
            swap_time_ns=swap_times,
            decoder_time_ns=decoder_times,
            gpu_alloc_peak_mb=peak_bytes / (1024 ** 2),
        )


# ---------------------------------------------------------------------------
# vLLM runtime (LLM backbones, continuous batching via AsyncLLMEngine)
# ---------------------------------------------------------------------------

def _vllm_v1_requested() -> bool:
    """device/main.py sets VLLM_USE_V1 explicitly from --vllm-engine."""
    return os.environ.get("VLLM_USE_V1") == "1"


class VLLMRuntime(BaseRuntime):
    """Uses ModelLoader + Pipeline for lifecycle (load, swap, metrics) and
    delegates inference to pipeline.model_instance.async_forward() for true
    continuous batching via vLLM's AsyncLLMEngine.

    decoders is always [] for LLMs — accepted for interface compatibility.
    """

    def __init__(self, cuda_stream=None, driver: str = "async", staging: str = "host",
                 worker_mode: str = "threaded"):
        # driver "async": AsyncLLMEngine runs the step loop (infer awaits
        # async_forward). "step": a plain LLMEngine that we step ourselves
        # (device/llm_loop.py) — in a thread here in shared mode
        # (start_step_loop), or from the backbone process in process mode.
        self.driver = driver
        # staging "gpu" (shared mode, step driver): a request's tokens take the
        # same path as in process mode's GPU slots (backbone_proc.py), so every
        # arm pays the same copies:
        #   arrival  prompt ids -> GPU (copy stream, synchronized)   ~ task_proc stage
        #   admit    GPU -> CPU list for vLLM, in the step loop      ~ backbone prompt_of
        #   finish   generated ids -> GPU, synchronized, in the loop ~ backbone on_done
        #   reply    GPU -> CPU, then detokenize                     ~ task_proc head_loop
        # "host": ids stay CPU lists throughout.
        self.staging = staging
        self._copy_stream = None
        # worker_mode (shared mode, step driver), as for vision heads: where a
        # finished request's per-task output work (ids back from the GPU,
        # detokenize) runs. The LoRA itself runs inside vLLM's forward, so this
        # is the only per-task step after the backbone.
        #   inline    on the step-loop thread, before the next step
        #   threaded  on the task's own thread (_TaskOutputWorker)
        self.worker_mode = worker_mode
        self._step_sp = None
        self._step = None             # shared mode: {"loop", "inbox", "thread", "stop"}
        self._tok_lock = threading.Lock()   # HF tokenizers are not safe across threads
        self._loader  = ModelLoader()
        self.logger   = Logger(self._loader.device, "runtime")
        self._loader.logger = self.logger
        self.pipeline = None
        self.backbone: str | None = None
        self.model_weights_bytes: int = 0  # set by load(), weights only (no KV cache)
        # TPC-masked stream (EdgeRuntimeApplication._setup_tpc). vLLM launches
        # kernels from two places, and load() hooks both — see
        # _mask_graph_capture() and _mask_execute_model(). Nothing about the
        # mask is visible to the backbone (fmtk's qwen_vllm.py): it is applied
        # entirely from here, against vLLM's own internals.
        self._cuda_stream = cuda_stream

    def _llm_engine(self):
        """The LLMEngine underneath: built directly (engine="step") or inside
        the AsyncLLMEngine."""
        model = self.pipeline.model_instance
        if getattr(model, "_engine", None) is not None:
            return model._engine
        return model._async_engine.engine

    # -- vLLM V1 (device/main.py --vllm-engine v1) ------------------------------

    def _is_v1_engine(self) -> bool:
        return type(self._llm_engine()).__module__.startswith("vllm.v1.")

    def _check_engine_generation(self, v1_requested: bool) -> None:
        """The engine that was built is the one asked for. vLLM can fall back
        from V1 to V0 on its own; a silent fallback is how the arms ended up on
        different engines before, so it is an error here."""
        got = "v1" if self._is_v1_engine() else "v0"
        want = "v1" if v1_requested else "v0"
        print(f"[VLLMRuntime] engine={got} ({type(self._llm_engine()).__module__})")
        if got != want:
            raise RuntimeError(f"vLLM built a {got} engine but {want} was requested")

    def _v1_rpc(self, method: str):
        """Call a device/vllm_v1_ext.FMaaSWorkerExtension method in the
        engine's (single) worker."""
        return self._llm_engine().collective_rpc(method)[0]

    def _check_v1_tpc_pin(self) -> None:
        """V1 + TPC: the worker has to report that its execute_model and graph
        capture ran on the masked stream; otherwise refuse to serve unpinned."""
        st = self._v1_rpc("fmaas_tpc_status")
        print(f"[TPC] V1 worker status: {st}")
        if not (st.get("requested") and st.get("patched") and st.get("stream_made")):
            raise RuntimeError(f"V1 TPC pin did not take in the worker: {st}")
        if not st.get("graph_captures"):
            # enforce_eager: no graphs to pin, eager path is still covered.
            print("[TPC] V1 worker: no CUDA graph capture ran (eager mode?)")

    def _mask_graph_capture(self) -> None:
        """Capture CUDA graphs on the TPC-masked stream.

        libsmctrl bakes the SM mask into a graph at *capture* time; replaying an
        unmasked graph on a masked stream does nothing. vLLM ignores the current
        stream and unconditionally allocates a fresh, unmasked one for capture
        (vllm/distributed/parallel_state.py:291-293), so the capture context has
        to be handed in explicitly.

        Must run *before* the engine is constructed — capture_model() runs during
        engine init, right after the KV cache is allocated. Raises if vLLM's
        internals have moved; a silent fallback here would mean no isolation.
        """
        from contextlib import contextmanager
        import vllm.worker.model_runner as _model_runner
        from vllm.distributed.parallel_state import (
            GraphCaptureContext, get_pp_group, get_tp_group,
        )

        stream = self._cuda_stream

        @contextmanager
        def masked_graph_capture(device=None):
            # vLLM 0.10+ passes device as a positional arg; we ignore it and
            # use the pinned TPC-masked stream instead.
            context = GraphCaptureContext(stream)
            with get_tp_group().graph_capture(context), \
                    get_pp_group().graph_capture(context):
                yield context

        _model_runner.graph_capture = masked_graph_capture
        print(f"[TPC] vLLM graph capture pinned to stream "
              f"{hex(stream.cuda_stream)}", flush=True)

    def _mask_execute_model(self) -> None:
        """Run vLLM's eager forward passes on the TPC-masked stream.

        AsyncLLMEngine.generate() only queues a request — it launches no kernels.
        The forward runs on a ThreadPoolExecutor thread, via
        GPUExecutorAsync.execute_model_async -> make_async (vllm/executor/
        gpu_executor.py:139-145). PyTorch's current stream is thread-local, so
        wrapping the *call site* has no effect; the wrap has to travel with the
        callable vLLM hands to that thread.

        Covers every batch that is not a captured-graph replay: all prefills,
        plus decodes outside the captured sizes (vllm/worker/model_runner.py:
        759-762). Raises if vLLM's internals have moved.
        """
        import torch

        worker = self._llm_engine().model_executor.driver_worker
        inner = worker.execute_model
        stream = self._cuda_stream

        def execute_model_on_masked_stream(*args, **kwargs):
            with torch.cuda.stream(stream):
                return inner(*args, **kwargs)

        worker.execute_model = execute_model_on_masked_stream
        print(f"[TPC] vLLM eager execute_model pinned to stream "
              f"{hex(stream.cuda_stream)}", flush=True)

    def _read_vllm_weights_bytes(self) -> int:
        """Read model weights memory from vLLM's internal model_runner.
        Path: async_engine → engine → model_executor → driver_worker → model_runner.model_memory_usage
        Returns bytes, or 0 if the path doesn't exist (vLLM version mismatch)."""
        try:
            if self._is_v1_engine():
                return int(self._v1_rpc("fmaas_weights_bytes"))
            engine = self._llm_engine()
            return int(engine.model_executor.driver_worker.model_runner.model_memory_usage)
        except Exception:
            return 0

    def _read_vllm_kv_cache_bytes(self) -> int:
        """Bytes vLLM preallocated for the KV cache: num_gpu_blocks x block bytes.

        This is a deployment cost, not a model cost — it is governed by
        gpu_memory_utilization, and it is what actually caps how many engines
        fit on a card, since it dwarfs the weights. Reported separately from
        model_weights_bytes for that reason. Returns 0 on a vLLM version
        whose internals have moved.
        """
        try:
            if self._is_v1_engine():
                return int(self._v1_rpc("fmaas_kv_cache_bytes"))
            # Imported lazily: runtime.py is imported by torch-only callers too.
            from vllm.worker.cache_engine import CacheEngine

            engine = self._llm_engine()
            cache_config = engine.cache_config
            num_blocks = int(cache_config.num_gpu_blocks or 0)
            if not num_blocks:
                return 0
            model_config = engine.model_config
            parallel_config = engine.parallel_config
            block_bytes = CacheEngine.get_cache_block_size(
                cache_config, model_config, parallel_config,
            )
            return num_blocks * int(block_bytes)
        except Exception:
            return 0

    @property
    def kv_cache_bytes(self) -> int:
        # Read once, at load: on V1 it is an RPC to the engine's worker, and
        # the step-loop thread owns the engine's sockets once serving starts.
        if getattr(self, "_kv_cache_bytes", None) is None:
            self._kv_cache_bytes = self._read_vllm_kv_cache_bytes()
        return self._kv_cache_bytes

    def _read_kv_layout(self) -> tuple:
        """(KV bytes per token, block size in tokens) of the loaded engine, from
        its configs (no RPC, so V1 with the EngineCore in its own process
        too): 2 (K and V) x layers x KV heads x head size x bytes per value
        (the cache dtype; the model's when "auto"). (0, 0) if this vLLM's
        configs have moved."""
        try:
            import torch
            engine = self._llm_engine()
            vc = getattr(engine, "vllm_config", None)
            mc = getattr(engine, "model_config", None) or vc.model_config
            pc = getattr(engine, "parallel_config", None) or vc.parallel_config
            cc = getattr(engine, "cache_config", None) or vc.cache_config
            if str(getattr(cc, "cache_dtype", "auto")).startswith("fp8"):
                elem = 1
            else:
                elem = torch.tensor([], dtype=mc.dtype).element_size()
            per_token = (2 * mc.get_num_layers(pc) * mc.get_num_kv_heads(pc)
                         * mc.get_head_size() * elem)
            return int(per_token), int(getattr(cc, "block_size", None) or 16)
        except Exception:
            return 0, 0

    @property
    def kv_layout(self) -> tuple:
        """(KV bytes per token, block size in tokens), read at load; (0, 0)
        before load or if unknown. Read by device/llm_loop.py's per-app KV
        budgets (--task-mem-mb) and by Control("stats")."""
        return getattr(self, "_kv_layout", None) or (0, 0)

    def llm_kv_held_tokens(self):
        """({request id: tokens it has KV for}, source) for the requests vLLM
        is running now, read from vLLM's scheduler: a preempted request is
        not running and holds no KV. source "v1" (V1 with its EngineCore in
        this process, VLLM_ENABLE_V1_MULTIPROCESSING=0: Request.
        num_computed_tokens) or "v0" (the sequences' lengths). (None, "") if
        the scheduler is not in this process (V1 with multiprocessing) or
        its internals have moved. Call from the thread that steps the engine."""
        engine = self._llm_engine()
        try:
            sched = engine.engine_core.engine_core.scheduler      # V1, in process
            return {r.request_id: int(r.num_computed_tokens) for r in list(sched.running)}, "v1"
        except AttributeError:
            pass
        except Exception:
            return None, ""
        try:
            scheds = engine.scheduler if isinstance(engine.scheduler, list) else [engine.scheduler]
            out = {}
            for s in scheds:                                       # V0
                for sg in list(s.running):
                    out[sg.request_id] = sum(seq.get_len() for seq in sg.get_seqs())
            return out, "v0"
        except Exception:
            return None, ""

    def load(self, backbone: str, decoders: list, device: str = None,
             model_config: dict | None = None) -> Logger:
        import os as _os
        if device is not None:
            self._loader.device = device
        physical_device = str(self._loader.device)  # e.g. "cuda:1"
        # Set CUDA_VISIBLE_DEVICES so vLLM uses the right physical GPU.
        # After this, the logical device within this process is always cuda:0.
        gpu_index = int(physical_device.split(':')[1]) if ':' in physical_device else 0
        # Only if nobody else has: the launcher may have pinned this process to
        # a specific device, and clobbering that selection sends every server
        # to the same GPU. device/main.py already sets this from --cuda before
        # torch is imported, so in the unpinned case the value already here is
        # the one this line would have written.
        #
        # NB a MIG slice cannot be selected this way under vLLM 0.10. CUDA
        # addresses MIG instances *only* by UUID (a numeric index resolves to
        # instance 0 and nothing else), but vLLM does
        # int(CUDA_VISIBLE_DEVICES.split(",")[i]) in
        # platforms/interface.py:device_id_to_physical_device_id, so a UUID
        # raises ValueError before the model is inspected. Supporting MIG
        # needs that split both ways at once -- an int for the four
        # pynvml.nvmlDeviceGetHandleByIndex sites in platforms/cuda.py, and the
        # UUID for the CUDA_VISIBLE_DEVICES that v1/engine/utils.py rebuilds
        # for the EngineCore subprocess. Until then SP uses TPC masking on the
        # whole GPU (SP_MODE=tpc), not MIG.
        if 'CUDA_VISIBLE_DEVICES' not in _os.environ:
            _os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_index)
        # Use cuda:0 for the loader and logger — after CUDA_VISIBLE_DEVICES
        # remapping, cuda:1 is no longer a valid device in this process.
        self._loader.device = "cuda:0"
        self.logger = Logger("cuda:0", "runtime")
        self._loader.logger = self.logger
        # Multi-LoRA: if any task spec requests an adapter, flip enable_lora on
        # the vLLM engine so per-request LoRARequest routing works downstream.
        if any((spec or {}).get("adapter") for spec in (decoders or [])):
            mc = dict(model_config or {})
            mc.setdefault("enable_lora", True)
            mc.setdefault("max_loras", max(4, len(decoders)))
            mc.setdefault("max_lora_rank", 64)
            model_config = mc
        # TPC isolation hooks. vLLM launches kernels from two sites and both
        # must be on the masked stream; this one has to precede engine
        # construction, the other needs the built engine. V0 only: on V1 the
        # model runs in vLLM's own worker, where device/vllm_v1_ext.py (passed
        # as worker_extension_cls, server._vllm_model_config) applies the mask.
        v1 = _vllm_v1_requested()
        if self._cuda_stream is not None and not v1:
            self._mask_graph_capture()
        if self.driver == "step":
            model_config = dict(model_config or {}, engine="step")
        op_log = self._loader.load_models(backbone, decoders, model_config=model_config)
        self.pipeline = self._loader.pipeline
        if self.driver == "step":
            model = self.pipeline.model_instance
            if getattr(model, "_engine", None) is None:
                raise RuntimeError(f"vllm driver 'step' is not supported by backbone "
                                   f"{backbone} ({type(model).__name__}); use --vllm-driver async")
            from vllm import SamplingParams
            sp = model.sampling_params
            # Same generation settings; the engine does not detokenize — the
            # caller does, outside the step loop (both isolation modes alike).
            self._step_sp = SamplingParams(temperature=sp.temperature, max_tokens=sp.max_tokens,
                                           ignore_eos=sp.ignore_eos, detokenize=False)
            if self.staging == "gpu":
                import torch
                self._copy_stream = torch.cuda.Stream(device=self._loader.device)
                print(f"[VLLMRuntime] staging=gpu: request tokens staged on "
                      f"{self._loader.device} (as process mode's slots)")
        if self.driver == "step":
            self._check_engine_generation(v1)
        if self._cuda_stream is not None:
            if v1:
                self._check_v1_tpc_pin()
            else:
                self._mask_execute_model()
        self.backbone = backbone
        self.model_weights_bytes = self._read_vllm_weights_bytes()
        self._kv_cache_bytes = None
        _ = self.kv_cache_bytes
        self._kv_layout = self._read_kv_layout()
        print(f"[VLLMRuntime] memory: weights {self.model_weights_bytes / 2**20:.0f} MB, "
              f"KV pool {self._kv_cache_bytes / 2**20:.0f} MB, KV {self._kv_layout[0]} B/token, "
              f"block {self._kv_layout[1]} tokens")
        return op_log

    def swap_backbone(self, backbone: str, decoders: list) -> Logger:
        op_log = self._loader.swap_backbone(backbone, decoders)
        self.pipeline = self._loader.pipeline
        self.backbone = backbone
        return op_log

    def add_decoders(self, decoders: list) -> Logger:
        # LLMs have no task-specific decoder heads — no-op
        return Logger(self._loader.device, "noop")

    def add_adapters(self, adapters: list) -> Logger:
        """Hot-add LoRA adapters to a loaded vLLM backbone. The engine must
        have been built with enable_lora=True (set automatically when adapter
        specs were present at load time). Each spec:
            {"task": "...", "adapter": "lora", "path": "<adapter-dir-name>"}
        """
        return self._loader.add_adapter(adapters)

    # ------------------------------------------------------------------
    # Step driver (driver="step"): primitives used by device/llm_loop.py
    # ------------------------------------------------------------------

    @property
    def max_new_tokens(self) -> int:
        return int(self.pipeline.model_instance.sampling_params.max_tokens)

    def tokenizer_name(self) -> str:
        return self.pipeline.model_instance.tokenizer.name_or_path

    def tokenizer_cache_dir(self):
        """Where the backbone's tokenizer/processor is cached (None: the HF
        default), so task processes load the same files."""
        return getattr(self.pipeline.model_instance, "cache_dir", None)

    @property
    def is_vlm(self) -> bool:
        return getattr(self.pipeline.model_instance, "model_category", "llm") == "vlm"

    def prompt_token_ids(self, prompt: str) -> list:
        """LLM: the prompt. VLM: the question; the ids carry one image
        placeholder, which vLLM expands when the request is added."""
        with self._tok_lock:
            return self.pipeline.model_instance.prompt_token_ids(prompt)

    def decode_tokens(self, token_ids) -> str:
        with self._tok_lock:
            return self.pipeline.model_instance.decode_tokens(token_ids)

    # -- staging=gpu copies (shared mode; see __init__) -------------------------

    def _stage_in(self, ids: list):
        """Prompt ids -> GPU on the copy stream, landed before queueing."""
        if self._copy_stream is None:
            return ids
        import torch
        with torch.cuda.stream(self._copy_stream):
            t = torch.tensor(ids, dtype=torch.int32).to(self._loader.device, non_blocking=False)
        self._copy_stream.synchronize()
        return t

    @staticmethod
    def _as_list(ids) -> list:
        """A staged tensor (GPU -> CPU) or a list, as a list of ints."""
        return ids.tolist() if hasattr(ids, "tolist") else list(ids)

    def _stage_in_image(self, image):
        """VLM image (numpy) -> GPU on the copy stream, landed before
        queueing: the same copy process mode makes into a slot's x[j]."""
        import torch
        # A copy: the gRPC payload's buffer is read-only (np.frombuffer).
        t = torch.from_numpy(np.array(image, copy=True))
        if self._copy_stream is None:
            return t
        with torch.cuda.stream(self._copy_stream):
            t = t.to(self._loader.device, non_blocking=False)
        self._copy_stream.synchronize()
        return t

    def _stage_out(self, ids: list):
        """Generated ids -> GPU, synchronized (called in the step loop)."""
        if self._copy_stream is None:
            return ids
        import torch
        t = torch.tensor(ids, dtype=torch.int32).to(self._loader.device)
        torch.cuda.current_stream(self._loader.device).synchronize()
        return t

    def llm_add(self, request_id: str, token_ids, task: str | None, image=None,
                max_new_tokens: int | None = None) -> None:
        """Add one request. image (VLM): the request's image, a tensor on any
        device; read back to the CPU and handed to vLLM as multi_modal_data,
        whose processor expands the prompt's image placeholder.
        max_new_tokens: this request's output length, capped at the server's
        --max-new-tokens (process mode sizes its output slots by that); None
        = the server's setting."""
        from vllm.inputs import TokensPrompt
        model = self.pipeline.model_instance
        adapter_name = self._loader.adapters.get(task) if task and self._loader.adapters else None
        prompt = TokensPrompt(prompt_token_ids=list(token_ids))
        if image is not None:
            if hasattr(image, "cpu"):
                image = image.cpu()
            prompt["multi_modal_data"] = model.multi_modal_data(image)
        elif self.is_vlm:
            raise RuntimeError("vlm_request_missing_image")
        self._llm_engine().add_request(
            request_id, prompt, self._sampling_for(max_new_tokens),
            lora_request=model.lora_request(adapter_name))

    def _sampling_for(self, max_new_tokens: int | None):
        """The server's SamplingParams, or a copy with this request's output
        length (cached per length)."""
        cap = self._step_sp.max_tokens
        if not max_new_tokens or max_new_tokens <= 0 or max_new_tokens >= cap:
            return self._step_sp
        cache = self.__dict__.setdefault("_sp_by_len", {})
        sp = cache.get(max_new_tokens)
        if sp is None:
            from vllm import SamplingParams
            base = self._step_sp
            sp = SamplingParams(temperature=base.temperature, max_tokens=int(max_new_tokens),
                                ignore_eos=base.ignore_eos, detokenize=False)
            cache[max_new_tokens] = sp
        return sp

    def llm_step(self) -> list:
        return self._llm_engine().step()

    def llm_abort(self, request_ids: list) -> None:
        self._llm_engine().abort_request(request_ids)

    def llm_num_unfinished(self) -> int:
        return self._llm_engine().get_num_unfinished_requests()

    def start_step_loop(self, policy, max_running: int, queue_k: int) -> None:
        """Shared mode: run the step loop in its own thread (off the gRPC
        event loop). infer() hands requests over through a thread-safe inbox."""
        import queue as _queue
        from device.llm_loop import LLMStepLoop
        from device.scheduler import STFQPolicy, TenantQueues
        self.stop_step_loop()
        inbox: _queue.Queue = _queue.Queue()
        stop = threading.Event()
        queues = TenantQueues()

        workers: dict = {}            # threaded: task -> _TaskOutputWorker

        def finish(env, ids, admit_ns, end_ns, decode):
            """Read the generated ids back (staging=gpu) and detokenize; hand
            the text to the waiting infer()."""
            aloop, fut = env.future
            try:
                t0 = time.time_ns()
                text = decode(self._as_list(ids))
                dec_ns = time.time_ns() - t0
            except Exception as exc:
                aloop.call_soon_threadsafe(_set_future_exception, fut, exc)
                return
            aloop.call_soon_threadsafe(_set_future_result, fut,
                                       (text, admit_ns, end_ns, dec_ns))

        def on_done(env, ids, admit_ns, end_ns):
            # In the loop, as process mode's backbone writes the slot.
            ids = self._stage_out(ids)
            if self.worker_mode == "inline":
                # Per-task output work on the loop thread, one request after
                # another, before the next step (vLLM's own LLMEngine
                # detokenizes inside step(); Nexus runs suffixes sequentially).
                finish(env, ids, admit_ns, end_ns, self.decode_tokens)
                return
            # threaded: the task's own thread, tokenizer and CUDA stream.
            w = workers.get(env.task)
            if w is None:
                w = workers[env.task] = _TaskOutputWorker(
                    env.task, self.pipeline.model_instance.tokenizer,
                    self._loader.device if self._copy_stream is not None else None, finish)
            w.submit(env, ids, admit_ns, end_ns)

        def on_error(envs, why):
            for env in envs:
                aloop, fut = env.future
                aloop.call_soon_threadsafe(_set_future_exception, fut, RuntimeError(why))

        loop = LLMStepLoop(self, policy, queues, max_running, queue_k,
                           prompt_of=lambda env: self._as_list(env.prompt_ids),
                           on_done=on_done, on_error=on_error, name="VLLMStepLoop",
                           image_of=lambda env: getattr(env, "image", None))

        def run():
            import torch
            stream_ctx = (torch.cuda.stream(self._cuda_stream) if self._cuda_stream is not None
                          else nullcontext())
            with stream_ctx:
                while not stop.is_set():
                    try:
                        env = (inbox.get_nowait() if loop.has_work()
                               else inbox.get(timeout=0.05))
                    except _queue.Empty:
                        env = None
                    while env is not None:
                        queues.push(env)
                        if isinstance(policy, STFQPolicy):
                            policy.assign_start_time(env)
                        try:
                            env = inbox.get_nowait()
                        except _queue.Empty:
                            env = None
                    loop.run_once()
            loop.fail_all("server_stopping")

        th = threading.Thread(target=run, name="vllm_step_loop", daemon=True)
        th.start()
        print(f"[VLLMRuntime] step loop: worker_mode={self.worker_mode} staging={self.staging}")
        self._step = {"loop": loop, "inbox": inbox, "thread": th, "stop": stop,
                      "workers": workers}

    def stop_step_loop(self) -> None:
        if self._step is not None:
            self._step["stop"].set()
            self._step["thread"].join(timeout=10)
            for w in self._step["workers"].values():
                w.stop()
            self._step = None

    async def _infer_step(self, req_id: int, prompt: str, task: str | None,
                          x=None, max_new_tokens: int | None = None) -> dict:
        import asyncio
        from device.scheduler import RequestEnvelope
        if self._step is None:
            raise RuntimeError("vllm_step_loop_not_running")
        if self.is_vlm and x is None:
            raise RuntimeError("vlm_request_missing_image")
        ids = await asyncio.to_thread(self.prompt_token_ids, prompt)
        n_prompt = len(ids)
        if self._copy_stream is not None:
            ids = await asyncio.to_thread(self._stage_in, ids)
        # VLM: the image takes the path process mode's slot x[j] does (to the
        # GPU on arrival, back to the CPU at admission, in llm_add).
        image = (await asyncio.to_thread(self._stage_in_image, x)) if self.is_vlm else None
        aloop = asyncio.get_running_loop()
        fut = aloop.create_future()
        env = RequestEnvelope(req_id=req_id, task=task, x=None, mask=None, question=None,
                              enqueued_at=time.time(), future=(aloop, fut))
        env.prompt_ids = ids
        env.n_prompt = n_prompt
        env.image = image
        env.max_new_tokens = max_new_tokens
        self._step["inbox"].put(env)
        text, admit_ns, end_ns, dec_ns = await fut
        return {
            "output": [],
            "text_output": text,
            "start_time_ns": admit_ns,
            "end_time_ns": end_ns,
            "proc_time_ns": end_ns - admit_ns,
            "swap_time_ns": 0,
            "decoder_time_ns": dec_ns,
        }

    async def infer(self, req_id: int, prompt: str, task: str | None = None,
                    x=None, max_new_tokens: int | None = None) -> dict:
        """Single prompt → generated text. Multiple concurrent calls are
        batched at the iteration level by vLLM's AsyncLLMEngine — true
        continuous batching with no extra logic needed here. If `task` maps
        to a registered LoRA adapter, the request is routed through it.

        `x` is the optional image for VLM backbones. LLM backbones take a bare
        prompt string; VLM backbones take an (image, question) pair, so the
        call shape is chosen from the backbone's own model_category rather
        than from whether x happens to be present."""
        if self.pipeline is None:
            raise RuntimeError("vllm_model_not_loaded")
        if self.driver == "step":
            return await self._infer_step(req_id, prompt, task, x=x,
                                          max_new_tokens=max_new_tokens)
        adapter_name = None
        if task and self._loader.adapters:
            adapter_name = self._loader.adapters.get(task)
        model = self.pipeline.model_instance
        is_vlm = getattr(model, "model_category", "llm") == "vlm"
        if is_vlm and x is None:
            raise RuntimeError("vlm_request_missing_image")
        payload = (x, prompt) if is_vlm else prompt
        start_ns = time.time_ns()
        text = await model.async_forward(payload, adapter_name=adapter_name)
        end_ns = time.time_ns()
        return {
            "output": [],
            "text_output": text,
            "start_time_ns": start_ns,
            "end_time_ns": end_ns,
            "proc_time_ns": end_ns - start_ns,
            "swap_time_ns": 0,
            "decoder_time_ns": 0,
        }


class _TaskOutputWorker:
    """worker_mode=threaded for the vLLM step loop: one task's output work
    (read its generated ids back from the GPU, detokenize) on the task's own
    thread, with its own tokenizer copy and CUDA stream, so tasks overlap each
    other and the engine's next step: the LLM counterpart of
    task_worker.ThreadedTaskWorker (vision heads), and of process mode's task
    process (task_proc.head_loop)."""

    def __init__(self, task, tokenizer, device, finish):
        import copy
        import queue as _queue
        self._tok = copy.deepcopy(tokenizer)     # HF tokenizers are not thread-safe
        self._device = device                    # None: ids are CPU lists (staging=host)
        self._finish = finish
        self._q: _queue.Queue = _queue.Queue()
        self._th = threading.Thread(target=self._run, name=f"llm_out_{task}", daemon=True)
        self._th.start()

    def _decode(self, ids) -> str:
        # Same as qwen_vllm.QwenVLLMModel.decode_tokens (postprocess is identity).
        return self._tok.decode(list(ids), skip_special_tokens=True).strip()

    def submit(self, env, ids, admit_ns, end_ns) -> None:
        self._q.put((env, ids, admit_ns, end_ns))

    def stop(self) -> None:
        self._q.put(None)
        self._th.join(timeout=5)

    def _run(self) -> None:
        stream_ctx = nullcontext()
        if self._device is not None:
            import torch
            stream_ctx = torch.cuda.stream(torch.cuda.Stream(device=self._device))
        with stream_ctx:
            while True:
                item = self._q.get()
                if item is None:
                    return
                env, ids, admit_ns, end_ns = item
                self._finish(env, ids, admit_ns, end_ns, self._decode)


def _set_future_result(fut, value) -> None:
    if not fut.done():
        fut.set_result(value)


def _set_future_exception(fut, exc) -> None:
    if not fut.done():
        fut.set_exception(exc)


# ---------------------------------------------------------------------------
# Backwards-compat alias (server.py imports SharedModelRuntime by name)
# ---------------------------------------------------------------------------
SharedModelRuntime = PyTorchRuntime
