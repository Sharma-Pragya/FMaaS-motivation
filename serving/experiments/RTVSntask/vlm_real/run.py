#!/usr/bin/env python3
"""RTVSntask/vlm_real/run.py — response time vs. number of tasks, on vLLM multi-LoRA,
VLM with real request sizes. A copy of RTVSntask/llm_real/run.py with an image
in every request, as RTVSntask/vlm/run.py sends; both are left unchanged.

Each "task" is a LoRA adapter (language side only) over a shared Qwen2-VL
backbone. Conditions, trace machinery and result files are llm_real's:

  single_{task}    — 1 vLLM server, that LoRA only, driven at the *aggregate*
                     rate (rps * ntasks) so total arrivals match the other arms
  no_sharing       — N vLLM servers, each a full backbone copy + 1 LoRA,
                     gpu_memory_utilization split N ways
  no_sharing_tpc   — same, each server spatially partitioned (MIG / TPCs)
  sharing          — 1 vLLM server, all N LoRAs (Punica multi-LoRA)
  fmvisor          — 1 server in process-isolation mode

Workload: request sizes from the Azure LMM inference trace (one week,
Oct 15-22 2024; data/azure2024_lmm, from github.com/Azure/AzurePublicDataset,
CC-BY; Qiu et al., "ModServe", SoCC 2025). Its columns are TIMESTAMP,
NumImages, ContextTokens (text + image tokens) and GeneratedTokens. Only the
requests with exactly one image are used (330k of the 1M):

  - Multi-image requests are not N full images: their NumImages values are
    almost all perfect squares (4, 9, ..., 529, up to 9409), and their tokens
    per image fall from ~1,070 at one image to ~68 at 529. The engine also
    takes one image per prompt (qwen2_vl_vllm, max_images_per_prompt=1).
  - Text-only requests are exactly half the trace, so the trace was sampled
    and its text/image mix is not production's; text-only serving is what
    RTVSntask/llm_real measures.

Every request carries one IMAGE_SIZE x IMAGE_SIZE photo (PASCAL VOC, the
dataset RTVSntask/vision uses; 16 photos cycled, each request's copy made
unique so vLLM's content-keyed image caches never hit) and a filler question
sized so that the
templated prompt, once vLLM expands the image placeholder, has exactly the
trace's ContextTokens. The trace gives one number for text and image together
and does not name its tokenizer, so the image size is a choice: one size for
every request, because the server caps an image at 448x448 (qwen2_vl_vllm
max_pixels; larger breaks the LoRA engine build, see RTVSntask/vlm/README.md)
and fmvisor shapes a task's slot pool by its first image. 448x448 is 256
vision tokens in Qwen2-VL. A request too short to hold the image, the template
and one text token is dropped (~5% of one-image requests at 448), as are
requests past --max-prompt / --max-output. The output length is sent per
request and forced (the server runs with --ignore-eos).

The sizes drawn are saved next to the trace (sizes.json), so every condition
replays the same requests, and requests.csv records each request's sizes
(prompt_tokens = the trace's ContextTokens, image included) and latency.

When ntasks exceeds the adapter pool, run.sh repeats base adapters with a
``__appN`` suffix so every slot is a distinct task ID served by its own LoRA
slot. ``base_task()`` strips that suffix to resolve the on-disk adapter dir.

Driven by run.sh, which sets up the device servers and passes URLs in.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import gzip
import itertools
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple

EXP_DIR = Path(__file__).resolve().parent
SERVING_DIR = EXP_DIR.parents[2]
if str(SERVING_DIR) not in sys.path:
    sys.path.insert(0, str(SERVING_DIR))

import numpy as np

from site_manager.grpc_client import EdgeRuntimeClient, encode_infer_request


TRACE = EXP_DIR / "data" / "azure2024_lmm" / "AzureLMMInferenceTrace_multimodal.csv.gz"

# Photos the requests cycle through, as RTVSntask/vlm's N_SAMPLES (each
# request's copy is made unique, see Workload.image). What a photo shows does
# not change its cost; its size does.
N_IMAGES = 16

# Qwen2-VL: a vision token is a 2x2 merge of 14x14 patches, i.e. 28x28 pixels.
_PIXELS_PER_TOKEN_SIDE = 28

# Filler for questions: plain English, cut to length.
_FILLER = (
    "Describe the main objects in this photo and where they are. "
    "What is the person in the image doing, and what are they holding? "
    "Count the animals you can see and name their species. "
    "Is this scene indoors or outdoors, and what tells you so? "
    "List the colours of the vehicles in the picture. "
    "Write a short caption for this image for a news article. "
    "What time of day does the lighting suggest? "
    "Which object is closest to the camera, and which is farthest away? "
)


def base_task(t: str) -> str:
    """Strip the __appN suffix used when the same base adapter is repeated
    across multiple task slots (e.g. 'qwenvlA__app2' -> 'qwenvlA'). Task IDs
    stay unique for results keying; only the on-disk adapter path is stripped."""
    return t.split("__app", 1)[0]


# ---------------------------------------------------------------------------
# Workload: real sizes, one photo per request
# ---------------------------------------------------------------------------

def _qwen2_vl():
    """FMTK's Qwen2-VL backbone module, for what the server uses: the model
    ids, the processor cache, and the pixel cap."""
    from fmtk.components.backbones import qwen2_vl_vllm
    return qwen2_vl_vllm


def vision_tokens(size: int, min_pixels: int, max_pixels: int) -> int:
    """Vision tokens of a size x size image in Qwen2-VL, which the server
    must see unresized: size a multiple of 28 within [min_pixels, max_pixels].
    Otherwise Qwen2-VL's smart_resize changes the image, and the token count
    (and the image the slots hold) would not be what was sent."""
    f = _PIXELS_PER_TOKEN_SIDE
    if size % f or not min_pixels <= size * size <= max_pixels:
        raise SystemExit(
            f"[Error] --image-size {size}: must be a multiple of {f} with "
            f"{min_pixels} <= size^2 <= {max_pixels} (the server's min/max_pixels, "
            f"i.e. {math.isqrt(min_pixels)}..{math.isqrt(max_pixels)} for a square)")
    return (size // f) ** 2


def load_one_image_sizes(max_prompt: int, max_output: int,
                         min_prompt: int) -> np.ndarray:
    """[(prompt_tokens, output_tokens)] of the trace's one-image requests,
    with min_prompt <= prompt <= max_prompt and 0 < output <= max_output."""
    rows, n_one = [], 0
    with gzip.open(TRACE, "rt", newline="") as f:
        for r in csv.DictReader(f):
            if r["NumImages"] != "1":
                continue
            n_one += 1
            p, o = int(r["ContextTokens"]), int(r["GeneratedTokens"])
            if min_prompt <= p <= max_prompt and 0 < o <= max_output:
                rows.append((p, o))
    if not rows:
        raise SystemExit(f"[Error] no one-image requests with {min_prompt} <= prompt "
                         f"<= {max_prompt} and output <= {max_output}")
    print(f"[Workload] {TRACE.name}: {n_one} one-image requests, {len(rows)} kept "
          f"({100 * len(rows) / n_one:.1f}%: {min_prompt} <= prompt <= {max_prompt}, "
          f"output <= {max_output})")
    return np.array(rows, dtype=np.int64)


def draw_sizes(pool: np.ndarray, n: int, seed: int) -> List[List[int]]:
    """As fair_share/llm_real/run.py's draw_sizes."""
    rng = np.random.default_rng(seed)
    return pool[rng.integers(0, len(pool), size=n)].tolist()


def load_photos(size: int, n: int = N_IMAGES) -> List[np.ndarray]:
    """n PASCAL VOC photos (the val split, which vision's "test" loads), resized
    to size x size as vision's Resize((s, s)) does, as float32 CHW in [0, 1]:
    what qwen2_vl_vllm._to_pil (ToPILImage) turns back into the image."""
    from PIL import Image
    env = os.environ.get("PASCALVOC_PATH")
    if env:
        root = Path(env)
        if not root.is_absolute():
            root = (SERVING_DIR / root).resolve()
    else:
        root = Path(_qwen2_vl().__file__).resolve().parents[4] / "dataset" / "PASCAL-VOC"
    img_dir = root / "val" / "img"
    files = (sorted(p for p in img_dir.iterdir()
                    if p.suffix.lower() in (".jpg", ".jpeg", ".png"))[:n]
             if img_dir.is_dir() else [])
    if not files:
        raise SystemExit(f"[Error] no PASCAL VOC photos in {img_dir} "
                         f"(set PASCALVOC_PATH to the PASCAL-VOC dataset dir)")
    photos = []
    for p in files:
        im = Image.open(p).convert("RGB").resize((size, size), Image.BICUBIC)
        photos.append(np.ascontiguousarray(
            np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0))
    print(f"[Data] {len(photos)} PASCAL VOC photo(s) from {img_dir}, "
          f"shape={photos[0].shape} ({photos[0].nbytes / 2**20:.1f} MB each on the wire)")
    return photos


class PromptBuilder:
    """Questions whose templated prompt, after the image placeholder is
    expanded, has exactly the target token count. Templated and tokenized as
    the server does it (qwen2_vl_vllm.prompt_token_ids, task_proc.vlm_encode):
    the backbone's processor chat template with one image, then encode()."""

    def __init__(self, backbone: str, image_tokens: int, max_tokens: int):
        from transformers import AutoProcessor
        q = _qwen2_vl()
        model_id = q.QWEN_VL_MODELS.get(backbone, backbone)
        self.proc = AutoProcessor.from_pretrained(model_id, cache_dir=q._MODEL_CACHE,
                                                  trust_remote_code=True)
        self.tok = self.proc.tokenizer
        self.image_tokens = image_tokens
        # Template tokens around the question, the one image placeholder
        # included; vLLM replaces that placeholder with image_tokens tokens.
        self.overhead = (len(self._ids("x"))
                         - len(self.tok("x", add_special_tokens=False)["input_ids"]))
        self.fixed = self.overhead - 1 + image_tokens   # all but the question
        corpus = _FILLER
        ids = self.tok(corpus, add_special_tokens=False)["input_ids"]
        while len(ids) < max_tokens + 64:
            corpus += _FILLER
            ids = self.tok(corpus, add_special_tokens=False)["input_ids"]
        self.ids = ids
        self._cache: Dict[int, str] = {}

    def _ids(self, question: str) -> list:
        messages = [{"role": "user", "content": [
            {"type": "image"}, {"type": "text", "text": question}]}]
        text = self.proc.apply_chat_template(messages, tokenize=False,
                                             add_generation_prompt=True)
        return self.tok.encode(text)

    def total_tokens(self, question: str) -> int:
        """Prompt tokens the engine sees: the template + question, with the
        image placeholder expanded."""
        return len(self._ids(question)) - 1 + self.image_tokens

    def text(self, prompt_tokens: int) -> str:
        """A question for a prompt_tokens-token request (image included).
        Tokens can merge across the question's edges, so the length is
        corrected until the count is exact (or as close as it gets)."""
        if prompt_tokens not in self._cache:
            body = max(1, prompt_tokens - self.fixed)
            best = None
            for _ in range(4):
                q = self.tok.decode(self.ids[:body])
                err = self.total_tokens(q) - prompt_tokens
                if best is None or abs(err) < abs(best[1]):
                    best = (q, err)
                if err == 0 or body - err < 1:
                    break
                body -= err
            self._cache[prompt_tokens] = best[0]
        return self._cache[prompt_tokens]


class Workload:
    """Each request: one photo, a question sized from the trace, and the
    trace's output length."""

    def __init__(self, tasks: List[str], backbone: str, image_size: int,
                 max_prompt: int, max_output: int, seed: int, sizes_path: Path,
                 send_times: Dict[str, List[float]]):
        q = _qwen2_vl()
        self.image_tokens = vision_tokens(image_size, q._DEFAULT_MIN_PIXELS,
                                          q._DEFAULT_MAX_PIXELS)
        self.pb = PromptBuilder(backbone, self.image_tokens, max_prompt)
        pool = load_one_image_sizes(max_prompt, max_output, min_prompt=self.pb.fixed + 1)
        self.photos = load_photos(image_size)
        self._uid = itertools.count()
        self.sizes: Dict[str, List[List[int]]] = {}
        self.side: Dict[str, List[List[int]]] = {}
        saved = json.loads(sizes_path.read_text()) if sizes_path.exists() else {}
        changed = False
        for t in tasks:
            # Seeded by the task's name, so adding tasks leaves the others alone.
            tseed = seed + zlib.crc32(t.encode()) % 100_000
            n = len(send_times[t])
            if len(saved.get(t, [])) < n:
                saved[t] = draw_sizes(pool, n, tseed)
                changed = True
            self.sizes[t] = saved[t]
            self.side[t] = draw_sizes(pool, 4096, tseed + 1)
        if changed:
            sizes_path.parent.mkdir(parents=True, exist_ok=True)
            sizes_path.write_text(json.dumps(saved))
            print(f"[Sizes] saved {sizes_path}")
        # Build every measured request's question now (cached), off the send
        # path, and report how exact the sizes came out.
        targets = sorted({p for t in tasks for p, _ in self.sizes[t]})
        errs = [self.pb.total_tokens(self.pb.text(p)) - p for p in targets]
        off = sum(e != 0 for e in errs)
        print(f"[Workload] image {image_size}x{image_size} = {self.image_tokens} vision tokens; "
              f"template adds {self.pb.overhead - 1}; {len(targets)} distinct prompt sizes, "
              f"{off} not exact (max |error| {max(map(abs, errs), default=0)} tokens)")

    def image(self, idx: int) -> np.ndarray:
        """The idx-th photo, made unique: a counter over every request this
        client builds is written into 4 pixels. vLLM keys its multimodal
        caches (preprocessed inputs; in newer versions, vision-encoder
        outputs) by image content, and cycling 16 photos would let repeats
        skip that work, which production requests do not. (b + 0.5) / 255
        survives ToPILImage's mul(255).byte() as exactly b."""
        img = self.photos[idx % len(self.photos)].copy()
        uid = next(self._uid).to_bytes(4, "little")
        img[0, 0, :4] = (np.frombuffer(uid, dtype=np.uint8) + 0.5) / 255.0
        return img

    def request(self, task: str, idx: int, req_id: int, warmup: bool = False):
        """(proto, prompt_tokens, output_tokens) for the task's idx-th request."""
        src = self.side[task] if warmup else self.sizes[task]
        p, o = src[idx % len(src)]
        proto = encode_infer_request(task=task, x=self.image(idx),
                                     question=self.pb.text(p), max_new_tokens=o)
        proto.req_id = req_id
        return proto, p, o


# ---------------------------------------------------------------------------
# Trace generation (open-loop Poisson, per task)
# ---------------------------------------------------------------------------

def generate_traces(tasks: List[str], rps: float, duration: float,
                    seed_base: int = 42) -> Dict[str, List[float]]:
    out: Dict[str, List[float]] = {}
    for i, task in enumerate(tasks):
        rng = np.random.default_rng(seed_base + i)
        times, t = [], 0.0
        while t < duration:
            times.append(t)
            t += rng.exponential(1.0 / rps)
        out[task] = times
    return out


def save_trace(trace: Dict[str, List[float]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(trace, f)
    print(f"[Trace] Saved {sum(len(v) for v in trace.values())} send times -> {path}")


def load_trace(path: Path) -> Dict[str, List[float]]:
    with path.open() as f:
        trace = json.load(f)
    print(f"[Trace] Loaded {sum(len(v) for v in trace.values())} send times <- {path}")
    return trace


# ---------------------------------------------------------------------------
# Deploy
# ---------------------------------------------------------------------------

async def deploy(device_url: str, backbone: str, tasks: List[str],
                 adapter_paths: Dict[str, str],
                 timeout_s: float = 1800.0) -> None:
    """Load the backbone + LoRAs on one device server.

    The default gRPC control deadline (120s) is far too short here: building
    the vLLM engine reads the backbone weights off disk, which on a slow or
    networked filesystem takes many minutes. Pass a deadline sized to the
    load, not to a normal control call.
    """
    # 'lora_vlm' is the r=16 / q_proj,v_proj entry in device/config.py ADAPTERS,
    # matching what RTVSntask/vlm/make_loras.py wrote (as RTVSntask/vlm/run.py).
    decoders = [
        {"task": t, "adapter": "lora_vlm", "path": adapter_paths.get(t, base_task(t))}
        for t in tasks
    ]
    client = EdgeRuntimeClient(device_url)
    try:
        await client.wait_ready()
        payload = json.dumps({"backbone": backbone, "decoders": decoders})
        print(f"[Deploy] {device_url}  backbone={backbone}  tasks={tasks}")
        t0 = time.time()
        resp = await client.control("load", payload, timeout_s=timeout_s)
        status = str(resp.get("status", ""))
        print(f"[Deploy] {device_url}  status={status}  "
              f"({time.time() - t0:.1f}s)")
        # The load is where the vLLM engine is actually built, and the server
        # reports a failure in the status rather than as an RPC error.
        # Unchecked, the run goes on against a server that fails every request.
        if not status.startswith("loaded"):
            raise RuntimeError(f"{device_url} did not load: status={status}")
    finally:
        await client.close()


# ---------------------------------------------------------------------------
# Warmup burst
# ---------------------------------------------------------------------------


async def run_warmup_burst(
    task_urls: Dict[str, str],
    workload: "Workload",
    duration_s: float = 10.0,
    req_timeout: float = 60.0,
) -> Dict[str, "EdgeRuntimeClient"]:
    """Send closed-loop requests for duration_s seconds to heat up the GPU,
    as RTVSntask/llm_real/run.py (see there): each task's next request fires
    as soon as its previous one returns. The requests are drawn as the
    measured ones are, from a separate stream of sizes.

    Returns the warm clients (keyed by URL) so run_open_loop can reuse the same
    gRPC connections.
    """
    unique_urls = list(set(task_urls.values()))
    clients: Dict[str, EdgeRuntimeClient] = {}
    for url in unique_urls:
        c = EdgeRuntimeClient(url)
        await c.wait_ready()
        clients[url] = c
    task_stub = {task: clients[url]._stub for task, url in task_urls.items()}

    print(f"[Warmup] Closed-loop burst for {duration_s}s to heat up GPU ...")
    t_end = time.time() + duration_s
    total = 0
    sent: Dict[str, int] = {t: 0 for t in task_urls}
    last_err: Dict[str, str] = {}

    async def _task_loop(task: str) -> None:
        nonlocal total
        req_id = 0
        while time.time() < t_end:
            proto, _, _ = workload.request(task, req_id, req_id, warmup=True)
            try:
                await asyncio.wait_for(task_stub[task].Infer(proto),
                                       timeout=req_timeout)
                total += 1
                sent[task] += 1
            except Exception as exc:
                last_err[task] = f"{type(exc).__name__}: {exc}"
            req_id += 1

    await asyncio.gather(*[_task_loop(t) for t in task_urls])
    print(f"[Warmup] Done ({total} requests sent): "
          + ", ".join(f"{t}={n}" for t, n in sorted(sent.items())))

    # A task that completed nothing at all in the whole burst is broken, not
    # slow; the open-loop phase would then write a CSV that silently misses it.
    dead = sorted(t for t, n in sent.items() if n == 0)
    if dead:
        detail = "; ".join(f"{t}: {last_err.get(t, 'no requests completed')}"
                           for t in dead)
        raise RuntimeError(f"warmup: task(s) served nothing -- {detail}")
    return clients


# ---------------------------------------------------------------------------
# Open-loop sender
# ---------------------------------------------------------------------------

Record = Tuple[float, float, float, float, float, float, float, float, int]


async def run_open_loop(
    task_urls: Dict[str, str],
    send_times: Dict[str, List[float]],
    workload: "Workload",
    req_timeout: float = 120.0,
    warm_clients: Optional[Dict[str, "EdgeRuntimeClient"]] = None,
    per_request: Optional[List[dict]] = None,
) -> Dict[str, List[Record]]:
    unique_urls = list(set(task_urls.values()))
    clients: Dict[str, EdgeRuntimeClient] = dict(warm_clients or {})
    for url in unique_urls:
        if url in clients:          # already warm, keep the open connection
            continue
        c = EdgeRuntimeClient(url)
        await c.wait_ready()
        clients[url] = c

    task_stub = {task: clients[url]._stub for task, url in task_urls.items()}
    records: Dict[str, List[Record]] = {t: [] for t in task_urls}
    # Requests can fail en masse when the engine dies on its background loop
    # (OOM, bad adapter). Count them so an all-failed run is loud, not silent.
    errors: Dict[str, int] = {}

    async def _fire(task: str, idx: int, req_id: int, t_start: float) -> None:
        # Encoded per request: with N in-flight requests per task a shared
        # proto would alias across them and race on req_id.
        proto, p_tok, o_tok = workload.request(task, idx, req_id)
        row = {"task": task, "idx": idx, "prompt_tokens": p_tok, "output_tokens": o_tok,
               "send_s": "", "latency_ms": "", "status": "error"}
        if per_request is not None:
            per_request.append(row)
        try:
            t_send_abs = time.time()
            response = await asyncio.wait_for(task_stub[task].Infer(proto), timeout=req_timeout)
            t_done_abs = time.time()
            row["send_s"] = round(t_send_abs - t_start, 4)
            if response.status and response.status != "ok":
                errors[f"status:{response.status}"] = \
                    errors.get(f"status:{response.status}", 0) + 1
                row["status"] = response.status
                return
            client_lat_ms     = (t_done_abs - t_send_abs) * 1000
            row["latency_ms"] = round(client_lat_ms, 3)
            row["status"] = "ok"
            server_exec_ms    = (response.end_time_ns - response.start_time_ns) / 1e6 \
                                if response.end_time_ns else 0.0
            server_proc_ms    = response.proc_time_ns / 1e6
            server_swap_ms    = response.swap_time_ns / 1e6
            server_decoder_ms = response.decoder_time_ns / 1e6
            queue_wait_plus_rpc_ms = max(0.0, (response.start_time_ns / 1e9 - t_send_abs) * 1000) \
                                     if response.start_time_ns else 0.0
            records[task].append((
                t_send_abs - t_start,
                client_lat_ms,
                server_exec_ms,
                server_proc_ms,
                server_swap_ms,
                server_decoder_ms,
                queue_wait_plus_rpc_ms,
                0.0,
                response.start_time_ns,
            ))
        except Exception as exc:
            key = type(exc).__name__
            msg = str(exc).split("\n", 1)[0][:120]
            errors[f"{key}: {msg}"] = errors.get(f"{key}: {msg}", 0) + 1

    async def _sender(task: str, times: List[float], req_id_offset: int, t_start: float) -> None:
        in_flight = []
        for req_id, rel_t in enumerate(times):
            target = t_start + rel_t
            wait = target - time.time()
            if wait > 0:
                await asyncio.sleep(wait)
            in_flight.append(asyncio.create_task(
                _fire(task, req_id, req_id_offset + req_id, t_start)
            ))
        if in_flight:
            await asyncio.gather(*in_flight, return_exceptions=True)

    t_start = time.time()
    senders = [
        _sender(t, send_times[t], i * 1_000_000, t_start)
        for i, t in enumerate(task_urls)
    ]
    await asyncio.gather(*senders, return_exceptions=True)

    for c in clients.values():
        await c.close()
    if errors:
        total = sum(errors.values())
        print(f"\n[Run] {total} request(s) failed:")
        for k, v in sorted(errors.items(), key=lambda kv: -kv[1])[:5]:
            print(f"        {v:6d} x  {k}")
    return records


# ---------------------------------------------------------------------------
# Save results (schema matches RTVSntask/llm_real/run.py)
# ---------------------------------------------------------------------------

def save_results(records: Dict[str, List[Record]], out_dir: Path, condition: str,
                 duration: float, warmup_secs: float = 10.0) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "latencies.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "task", "condition", "elapsed_sec", "latency_ms",
            "server_exec_ms", "server_proc_ms", "server_swap_ms",
            "server_decoder_ms", "queue_wait_plus_rpc_ms",
            "client_pre_rpc_ms", "non_server_exec_overhead_ms", "server_start_ns",
        ])
        for task, recs in records.items():
            for rel_t, lat, exec_ms, proc_ms, swap_ms, dec_ms, queue_ms, pre_rpc_ms, start_ns in recs:
                w.writerow([
                    task, condition,
                    round(rel_t, 4), round(lat, 4),
                    round(exec_ms, 4), round(proc_ms, 4), round(swap_ms, 4),
                    round(dec_ms, 4), round(queue_ms, 4), round(pre_rpc_ms, 4),
                    round(max(0.0, lat - exec_ms), 4),
                    start_ns,
                ])

    with (out_dir / "task_results.csv").open("w", newline="") as f:
        fields = [
            "task", "condition", "n_requests", "throughput_rps",
            "avg_latency_ms", "p50_latency_ms", "p95_latency_ms", "p99_latency_ms",
            "avg_server_exec_ms", "avg_server_proc_ms", "avg_server_swap_ms",
            "avg_server_decoder_ms", "avg_queue_wait_plus_rpc_ms",
            "avg_client_pre_rpc_ms", "avg_non_server_exec_overhead_ms",
        ]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for task, recs in records.items():
            trimmed = [rec for rec in recs if rec[0] > warmup_secs]
            lats = [rec[1] for rec in trimmed]
            n = len(lats)
            if n == 0:
                continue
            w.writerow({
                "task":           task,
                "condition":      condition,
                "n_requests":     n,
                "throughput_rps": round(n / max(duration - warmup_secs, 1.0), 4),
                "avg_latency_ms": round(float(np.mean(lats)), 3),
                "p50_latency_ms": round(float(np.percentile(lats, 50)), 3),
                "p95_latency_ms": round(float(np.percentile(lats, 95)), 3),
                "p99_latency_ms": round(float(np.percentile(lats, 99)), 3),
                "avg_server_exec_ms":    round(float(np.mean([r[2] for r in trimmed])), 3),
                "avg_server_proc_ms":    round(float(np.mean([r[3] for r in trimmed])), 3),
                "avg_server_swap_ms":    round(float(np.mean([r[4] for r in trimmed])), 3),
                "avg_server_decoder_ms": round(float(np.mean([r[5] for r in trimmed])), 3),
                "avg_queue_wait_plus_rpc_ms": round(float(np.mean([r[6] for r in trimmed])), 3),
                "avg_client_pre_rpc_ms": round(float(np.mean([r[7] for r in trimmed])), 3),
                "avg_non_server_exec_overhead_ms": round(
                    float(np.mean([max(0.0, r[1] - r[2]) for r in trimmed])), 3),
            })

    for task, recs in records.items():
        print(f"[Save] {task}: {len(recs)} total requests -> {out_dir}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True,
                        help="Comma-separated task slots (e.g. qwenvlA,qwenvlB,qwenvlA__app2)")
    parser.add_argument("--condition", required=True,
                        help="single_{task} | no_sharing | no_sharing_mps | no_sharing_tpc | sharing | sharing_inline | fmvisor")
    parser.add_argument("--device-urls", required=True,
                        help="Comma-separated device URLs (one per task for no_sharing*, "
                             "one for single/sharing)")
    parser.add_argument("--backbone",      default=os.environ.get("BACKBONE", "qwen2-vl-2b"))
    parser.add_argument("--rps",           type=float, default=2.0,
                        help="Per-task arrival rate (Poisson).")
    parser.add_argument("--duration",      type=float, default=120.0)
    parser.add_argument("--warmup-secs",   type=float, default=10.0,
                        help="seconds of records discarded from task_results.csv")
    parser.add_argument("--warmup-burst-secs", type=float, default=10.0,
                        help="closed-loop GPU warmup before the open-loop run "
                             "(0 disables); as vision's --warmup-burst-secs")
    parser.add_argument("--exp-dir",       required=True)
    parser.add_argument("--trace-file",    default=None,
                        help="Shared trace path (so all conditions see identical arrivals).")
    parser.add_argument("--deploy-timeout", type=float,
                        default=float(os.environ.get("DEPLOY_TIMEOUT", 1800)),
                        help="gRPC deadline for the 'load' control call. vLLM engine "
                             "build + weight read can take many minutes on slow disks.")
    parser.add_argument("--image-size", type=int, default=448,
                        help="side of every request's (square) image; a multiple of 28 "
                             "within the server's pixel cap (56..448). 448 = 256 vision tokens")
    parser.add_argument("--max-prompt", type=int, default=4096,
                        help="drop trace requests with longer prompts (image tokens included)")
    parser.add_argument("--max-output", type=int, default=1024,
                        help="drop trace requests with longer outputs")
    parser.add_argument("--size-seed", type=int, default=7)
    parser.add_argument("--adapter-paths", default=None,
                        help="Optional 'task1=dir1,task2=dir2' override; defaults to the task name with any __appN suffix stripped.")
    args = parser.parse_args()

    all_tasks   = [t.strip() for t in args.tasks.split(",") if t.strip()]
    device_urls = [u.strip() for u in args.device_urls.split(",") if u.strip()]

    adapter_paths: Dict[str, str] = {t: base_task(t) for t in all_tasks}
    if args.adapter_paths:
        for pair in args.adapter_paths.split(","):
            k, v = pair.split("=", 1)
            adapter_paths[k.strip()] = v.strip()

    # Resolve active tasks + url mapping
    if args.condition.startswith("single_"):
        task = args.condition[len("single_"):]
        if task not in all_tasks:
            print(f"ERROR: task '{task}' not in tasks list {all_tasks}", file=sys.stderr)
            return 1
        tasks = [task]
        task_urls = {task: device_urls[0]}
    elif args.condition in ("no_sharing", "no_sharing_mps", "no_sharing_tpc"):
        if len(device_urls) < len(all_tasks):
            print(f"ERROR: need {len(all_tasks)} URLs for {args.condition}, got {len(device_urls)}",
                  file=sys.stderr)
            return 1
        tasks = all_tasks
        task_urls = {t: device_urls[i] for i, t in enumerate(all_tasks)}
    elif args.condition in ("sharing", "sharing_inline", "fmvisor"):
        tasks = all_tasks
        task_urls = {t: device_urls[0] for t in all_tasks}
    else:
        print(f"ERROR: unknown condition '{args.condition}'", file=sys.stderr)
        return 1

    out_dir = (SERVING_DIR / args.exp_dir).resolve()

    print("=" * 65)
    print(f"  RTVSntask/vlm_real — condition={args.condition}")
    print(f"  Backbone   : {args.backbone}")
    print(f"  Tasks      : {tasks}")
    rate_label = "Aggregate" if args.condition.startswith("single_") else "Per-task"
    print(f"  {rate_label:<10} : {args.rps} rps  ({args.duration}s, warmup={args.warmup_secs}s)")
    print(f"  Image      : {args.image_size}x{args.image_size}")
    print(f"  Results    : {out_dir}")
    print("=" * 65)

    # Trace: per-task Poisson arrivals at args.rps; shared across conditions
    if args.trace_file:
        trace_path = Path(args.trace_file)
        if not trace_path.is_absolute():
            trace_path = (SERVING_DIR / trace_path).resolve()
    else:
        trace_path = out_dir.parent / "trace.json"

    if trace_path.exists():
        send_times = load_trace(trace_path)
        missing = [t for t in tasks if t not in send_times]
        if missing:
            print(f"[Trace] Generating missing tasks: {missing}")
            extra = generate_traces(missing, args.rps, args.duration)
            send_times.update(extra)
            save_trace(send_times, trace_path)
    else:
        print(f"[Trace] Generating -> {trace_path}")
        send_times = generate_traces(tasks, args.rps, args.duration)
        save_trace(send_times, trace_path)

    send_times = {t: send_times[t] for t in tasks}
    workload = Workload(tasks, args.backbone, args.image_size, args.max_prompt,
                        args.max_output, args.size_seed,
                        trace_path.with_name("sizes.json"), send_times)

    # Deploy: per-server for no_sharing*, single shared backbone for sharing/single
    try:
        if args.condition in ("no_sharing", "no_sharing_mps", "no_sharing_tpc"):
            for t, url in task_urls.items():
                asyncio.run(deploy(url, args.backbone, [t], adapter_paths,
                                   timeout_s=args.deploy_timeout))
        else:
            asyncio.run(deploy(device_urls[0], args.backbone, tasks, adapter_paths,
                               timeout_s=args.deploy_timeout))
    except Exception as exc:
        print(f"ERROR: deploy failed after {args.deploy_timeout}s: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr)
        print("       If this is DEADLINE_EXCEEDED the server was probably still "
              "loading weights — raise DEPLOY_TIMEOUT and retry.", file=sys.stderr)
        return 1

    asyncio.run(asyncio.sleep(1))

    req_timeout = max(120.0, args.duration * 2)

    async def _warmup_then_run() -> Dict[str, List[Record]]:
        # One event loop for both, so the warm gRPC connections stay usable.
        warm_clients = None
        if args.warmup_burst_secs > 0:
            warm_clients = await run_warmup_burst(
                task_urls=task_urls,
                workload=workload,
                duration_s=args.warmup_burst_secs,
            )
        print(f"\n[Run] Open-loop send for {args.duration}s ...")
        return await run_open_loop(task_urls, send_times, workload,
                                   req_timeout=req_timeout,
                                   warm_clients=warm_clients,
                                   per_request=per_request)

    per_request: List[dict] = []

    try:
        records = asyncio.run(_warmup_then_run())
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    save_results(records, out_dir, args.condition, args.duration, args.warmup_secs)
    # Each request's sizes and latency. prompt_tokens is the trace's
    # ContextTokens: the image's vision tokens included.
    with (out_dir / "requests.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task", "idx", "send_s", "prompt_tokens",
                                          "output_tokens", "latency_ms", "status"])
        w.writeheader()
        w.writerows(sorted(per_request, key=lambda r: (r["task"], r["idx"])))
    for task, recs in records.items():
        print(f"  [{task}] {len(recs)} requests recorded")

    # Zero successful requests means the condition did not actually run —
    # typically the vLLM engine died on its background loop (OOM / bad adapter)
    # after the server had already started. Report it as a failure so run.sh
    # records a failure.json instead of leaving an empty, silently-dropped point.
    total_records = sum(len(r) for r in records.values())
    if total_records == 0:
        print(f"ERROR: {args.condition} recorded 0 requests across {len(tasks)} task(s) "
              f"in {args.duration}s — treating as a failed condition. Check the device "
              f"log for the engine error.", file=sys.stderr)
        return 2
    empty = [t for t, r in records.items() if not r]
    if empty:
        print(f"WARNING: {len(empty)} of {len(tasks)} task(s) recorded no requests: "
              f"{empty}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
