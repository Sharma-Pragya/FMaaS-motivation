import argparse
import asyncio
import base64
import ctypes
import os

try:
    import uvloop
    asyncio.set_event_loop_policy(uvloop.EventLoopPolicy())
    print("[Device] Using uvloop event loop")
except ImportError:
    print("[Device] uvloop not available, using default asyncio event loop")


_pre_parser = argparse.ArgumentParser(add_help=False)
_pre_parser.add_argument("--cuda", type=str, default=None)
_pre_parser.add_argument("--mps-thread-pct", type=int, default=None)
_pre_parser.add_argument("--runtime-type", type=str, default="pytorch")
_pre_parser.add_argument("--vllm-engine", type=str, default="v0")
_pre_parser.add_argument("--vllm-v1-mp", type=int, default=1)
_pre_args, _ = _pre_parser.parse_known_args()
if _pre_args.runtime_type == "vllm":
    # The vLLM engine generation, explicitly, before anything imports vllm
    # (vllm.engine.llm_engine picks its LLMEngine class at import). Set here, in
    # the server process, so process mode's backbone process inherits the same
    # value and both isolation modes run one engine. Explicit matters on V1:
    # with VLLM_USE_V1 unset, vLLM quietly falls back to V0 for an engine built
    # off the main thread (vllm/engine/arg_utils.py, "Engine in background
    # thread"), which is where shared mode builds it (server.py, load via
    # asyncio.to_thread); with VLLM_USE_V1=1 it stays on V1.
    os.environ["VLLM_USE_V1"] = "1" if _pre_args.vllm_engine == "v1" else "0"
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "1" if _pre_args.vllm_v1_mp else "0"
    print(f"[Device] vLLM engine={_pre_args.vllm_engine}"
          + (f" multiprocessing={_pre_args.vllm_v1_mp}" if _pre_args.vllm_engine == "v1" else ""))
if _pre_args.cuda:
    os.environ["CUDA_DEVICE"] = _pre_args.cuda
    # vLLM 0.6.x only selects its GPU via CUDA_VISIBLE_DEVICES, read once at
    # first CUDA init — set it here, before anything (including _setup_tpc's
    # torch.cuda calls) touches CUDA, so device selection can't race with it.
    # PyTorch path is untouched: device/config.py's DEVICE uses CUDA_DEVICE
    # directly, unrestricted (e.g. "cuda:1" on a multi-GPU box), so applying
    # this there would make that device index invalid inside the restricted
    # process. Skipped if CUDA_VISIBLE_DEVICES is already set externally
    # (e.g. by an SSH launcher).
    if _pre_args.runtime_type == "vllm" and "CUDA_VISIBLE_DEVICES" not in os.environ:
        _gpu_index = int(_pre_args.cuda.split(":")[-1]) if ":" in _pre_args.cuda else 0
        os.environ["CUDA_VISIBLE_DEVICES"] = str(_gpu_index)
        # Re-point CUDA_DEVICE at the now-restricted logical index (always
        # cuda:0 after this) so shared code reading it downstream — device/
        # config.py's DEVICE, _setup_tpc() — stays valid in this process.
        os.environ["CUDA_DEVICE"] = "cuda:0"
if _pre_args.mps_thread_pct is not None:
    os.environ["CUDA_MPS_ACTIVE_THREAD_PERCENTAGE"] = str(_pre_args.mps_thread_pct)
    print(f"[Device] MPS thread percentage set to {_pre_args.mps_thread_pct}%")
    import torch
    dev_id = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev_id)

    print(f"GPU: {props.name}")
    print(f"SM count from torch device properties: {props.multi_processor_count}")

from device.server import RuntimeServerConfig, serve


def _resolve_bootstrap_json(args) -> str | None:
    if args.bootstrap_json:
        return args.bootstrap_json
    if args.bootstrap_json_b64:
        return base64.b64decode(args.bootstrap_json_b64.encode("utf-8")).decode("utf-8")
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True, help="Reserved service port for the future gRPC server.")
    parser.add_argument("--cuda", type=str, default=None, help="CUDA device override (e.g. cuda:0).")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address for the gRPC runtime server.")
    parser.add_argument("--output-dir", type=str, default=None, help="Reserved for future metrics output.")
    parser.add_argument("--bootstrap-json", type=str, default=None, help="Optional deployment payload used for initial model load.")
    parser.add_argument("--bootstrap-json-b64", type=str, default=None, help="Base64-encoded deployment payload used for initial model load.")
    parser.add_argument("--max-batch-size", type=int, default=5, help="Maximum cross-task batch size.")
    parser.add_argument("--max-batch-wait-ms", type=float, default=0, help="Maximum batch formation wait.")
    parser.add_argument("--queue-capacity", type=int, default=102400, help="Maximum total queued inference requests.")
    parser.add_argument("--runtime-type", choices=["pytorch", "vllm"], default="pytorch", help="Inference runtime: pytorch (TSFM) or vllm (LLM).")
    parser.add_argument("--scheduler-policy", choices=["fifo", "round_robin", "wfq", "token_bucket", "saba", "deadline_split","stfq","token_stfq","bfq","vtc"], default="stfq", help="Batch scheduling policy: fifo, round_robin, wfq, token_bucket, saba, deadline_split (deadline-driven batch splitting), stfq (request-level), token_stfq (token-level STFQ; vllm with --vllm-driver step only), bfq (batch-aware fair queueing charged with the profiled cost; pytorch: needs --bfq-profile CSV and --bfq-backbone; vllm step driver: token BFQ, needs --bfq-profile lora_cost_attribution raw.jsonl), or vtc (Virtual Token Counter; vllm with --vllm-driver step only).")
    parser.add_argument("--bfq-profile", type=str, default=None, help="bfq: pytorch: planner/profiler CSV (combined_metrics_*.csv) with backbone_mean_ms per inference_batch_size; vllm: a fitted costs.json (fair_share/llm_real fit_server_profile.py) or lora_cost_attribution raw.jsonl file(s).")
    parser.add_argument("--bfq-backbone", type=str, default=None, help="bfq: backbone name as it appears in the profile CSV (e.g. momentlarge).")
    parser.add_argument("--bfq-adapter-ms", type=str, default=None, help="bfq with vllm: per-task adapter cost over the profiled backbone, \"task=ms,...\" (ms per token) or \"task=a_p:a_d:a_s,...\" (ms per prompt token : per output token : per pass); default 0.")
    parser.add_argument("--bfq-lora-config", type=str, default="C", help="bfq with vllm: lora_cost_attribution config whose step time is base(b) (default C: rank-8 adapter on every request).")
    parser.add_argument("--bfq-adapter-pass", choices=["tenant", "own", "proportional"], default="tenant", help="bfq with vllm: who pays an adapter's fixed cost per pass (a_s): tenant = the adapter's tasks in the pass, all of it; own = each its own tokens' share of it (what it pays per token alone); proportional = spread across all tokens in the pass (adapter and plain alike).")
    parser.add_argument("--bfq-ckv-ms", type=float, default=None, help="bfq with vllm: c_kv, ms per context token of a decoding sequence per step (KV-cache read). Default: fitted from --bfq-profile if it has a context sweep (>= 2 prompt lengths), else 0.")
    parser.add_argument("--bfq-tpc-count", type=int, default=None, help="bfq: profile rows with this tpc_count (default: the most TPCs profiled, i.e. the full GPU).")
    parser.add_argument("--task-rates", type=str, default=None, help="Comma-separated task:rps pairs e.g. ecgclass:10,gestureclass:100 — used by WFQ/TokenBucket policies.")
    parser.add_argument("--isolation-mode", choices=["shared", "process", "none"], default="shared", help="Isolation mode: shared (default, all tasks in one process) or process (one process per task).")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.9, help="Fraction of GPU memory vLLM may use for KV cache (0.0–1.0). Lower values allow multiple engines on one GPU.")
    parser.add_argument("--max-model-len", type=int, default=None, help="vLLM max sequence length. Set to a small value (e.g. 256) to reduce KV cache size and allow multiple engines on one GPU.")
    parser.add_argument("--max-new-tokens", type=int, default=None, help="vLLM SamplingParams.max_tokens (per-request output length cap). None = backbone default (qwen_vllm.py uses 64).")
    parser.add_argument("--max-num-seqs", type=int, default=None, help="vLLM max concurrent sequences in the running batch (engine batch-size cap). None = vLLM default (256). Raise it so KV memory/compute, not this policy cap, is the binding constraint — a per-engine cap silently hands N-server deployments an Nx concurrency budget.")
    parser.add_argument("--max-lora-rank", type=int, default=None, help="vLLM multi-LoRA: the engine's max_lora_rank (default 64). Set it to the adapters' rank (e.g. 8) so the engine does not pad them to 64.")
    parser.add_argument("--ignore-eos", action="store_true", help="Force every request to emit exactly --max-new-tokens (vLLM ignore_eos). Makes output length an experimental constant; use for timing runs, not accuracy.")
    parser.add_argument("--vllm-driver", choices=["step", "async"], default="step", help="vLLM: step = an LLMEngine stepped by device/llm_loop.py, which does admission and scheduling (both isolation modes); async = AsyncLLMEngine (shared mode only, the old path).")
    parser.add_argument("--llm-queue-k", type=int, default=1, help="Step driver: requests kept waiting inside vLLM beyond --max-num-seqs; the loop admits more only as these drain, so vLLM's FCFS never overrides the scheduler.")
    parser.add_argument("--llm-max-prompt-len", type=int, default=512, help="isolation_mode=process with vllm: prompt tokens a slot holds; longer prompts fail.")
    parser.add_argument("--vllm-engine", choices=["v0", "v1"], default="v0", help="vLLM engine generation, the same in both isolation modes. v1 needs vLLM >= 0.8; TPC pinning on v1 goes through device/vllm_v1_ext.py.")
    parser.add_argument("--vllm-v1-mp", type=int, choices=[0, 1], default=1, help="v1: 1 = EngineCore in its own process (vLLM's default), 0 = in-process.")
    parser.add_argument("--vllm-prefix-caching", choices=["default", "on", "off"], default="default", help="vLLM automatic prefix caching. default = the engine's own (off on V0, on on V1).")
    parser.add_argument("--tpc-mode", choices=["none", "libsmctrl", "green"], default="none", help="TPC isolation: none, libsmctrl (driver<=528), or green (CUDA 12.4+).")
    parser.add_argument("--tpc-partition", type=int, nargs="+", default=None, help="TPC IDs to pin this server to (e.g. --tpc-partition 0 1 2 3).")
    parser.add_argument("--tpc-share", type=str, default=None, help="libsmctrl: 'i/k' pins this server to the i-th of k equal TPC ranges of the device it sees (e.g. one of k servers on a MIG slice). Overrides --tpc-partition.")
    parser.add_argument("--mps-thread-pct", type=int, default=None, help="CUDA MPS active thread percentage (0-100). Requires MPS daemon running. Set via pre-parser so it takes effect before CUDA init.")
    parser.add_argument("--worker-mode", choices=["threaded", "inline"], default="threaded", help="Shared mode, per-task work after the backbone. pytorch: the task heads (decoders). vllm (step driver): reading the generated ids back and detokenizing. threaded: each task gets its own thread + CUDA stream. inline: one after another on the backbone/step-loop thread, no per-task thread/stream (Nexus, Mainstream, vLLM/S-LoRA). Process mode ignores it (each task has its own process).")
    parser.add_argument("--verbose-batch-logs", action="store_true", help="Enable high-frequency per-batch request logs. Disabled by default for benchmark stability.")
    parser.add_argument("--max-tasks", type=int, default=16, help="isolation_mode=process: task lanes created at start; each task process ever started (restarts included) uses one.")
    parser.add_argument("--slots-per-task", type=int, default=None, help="isolation_mode=process: GPU slots in each vFM's pool (backbone-owned, lent to the task). Default: 2 x --max-batch-size.")
    parser.add_argument("--task-mem-mb", type=str, default=None, help="isolation_mode=process: each vFM's GPU memory budget in MB, \"MB\" or \"task=MB,...,*=MB\". Vision backbones: its pool gets as many slots as fit (overrides --slots-per-task). LLM backbones: it covers the pool (--slots-per-task slots) and the KV cache: the rest is the vFM's KV allowance, enforced when its requests enter vLLM (device/llm_loop.py); the allowances must fit in vLLM's KV pool.")
    parser.add_argument("--task-backlog-cap", type=int, default=10000, help="isolation_mode=process: requests a vFM may hold waiting on the CPU beyond its GPU slots; more fail with queue_full.")
    parser.add_argument("--staging", choices=["host", "gpu"], default="host", help="Shared mode: where queued inputs wait. host: CPU, copied at batch time. gpu: copied to the GPU on arrival (matches process mode, which always stages). vllm: token ids staged on the GPU in and out, as process mode's slots (needs --vllm-driver step).")
    args = parser.parse_args()
    # Parse task rates: "ecgclass:10,gestureclass:100" -> {"ecgclass": 10.0, ...}
    task_rates: dict[str, float] = {}
    if args.task_rates:
        for pair in args.task_rates.split(","):
            task, rate = pair.strip().split(":")
            task_rates[task.strip()] = float(rate.strip())

    asyncio.run(
        serve(
            RuntimeServerConfig(
                host=args.host,
                port=args.port,
                max_batch_size=args.max_batch_size,
                max_batch_wait_ms=args.max_batch_wait_ms,
                queue_capacity=args.queue_capacity,
                runtime_type=args.runtime_type,
                scheduler_policy=args.scheduler_policy,
                isolation_mode=args.isolation_mode,
                task_rates=task_rates,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                max_new_tokens=args.max_new_tokens,
                max_num_seqs=args.max_num_seqs,
                ignore_eos=args.ignore_eos,
                max_lora_rank=args.max_lora_rank,
                vllm_driver=args.vllm_driver,
                llm_queue_k=args.llm_queue_k,
                llm_max_prompt_len=args.llm_max_prompt_len,
                vllm_engine=args.vllm_engine,
                vllm_v1_mp=bool(args.vllm_v1_mp),
                vllm_prefix_caching=args.vllm_prefix_caching,
                tpc_mode=args.tpc_mode,
                tpc_partition=args.tpc_partition,
                tpc_share=args.tpc_share,
                worker_mode=args.worker_mode,
                verbose_batch_logs=args.verbose_batch_logs,
                max_tasks=args.max_tasks,
                slots_per_task=args.slots_per_task,
                task_mem_mb=args.task_mem_mb,
                task_backlog_cap=args.task_backlog_cap,
                staging=args.staging,
                bfq_profile=args.bfq_profile,
                bfq_backbone=args.bfq_backbone,
                bfq_tpc_count=args.bfq_tpc_count,
                bfq_lora_config=args.bfq_lora_config,
                bfq_adapter_ms=args.bfq_adapter_ms,
                bfq_ckv_ms=args.bfq_ckv_ms,
                bfq_adapter_pass=args.bfq_adapter_pass,
            ),
            bootstrap_json=_resolve_bootstrap_json(args),
        )
    )


if __name__ == "__main__":
    main()
