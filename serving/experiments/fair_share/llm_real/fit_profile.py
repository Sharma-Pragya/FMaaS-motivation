#!/usr/bin/env python3
"""fair_share/llm_real — Step 2 fit: token costs per config from profile.sh's raw.jsonl.

Per config (B plain, C rank-8, D rank-64, E half plain / half rank-64), with
device.scheduler.LLMTokenCostModel (the fit BFQ itself uses):
    c0    ms per pass          c_p   ms per prompt token
    c_d   ms per output token  c_kv  ms per context token per decode step
Then, at the mean request of each Azure service (length caps as run.sh):
    request cost   p*c_p + o*(c_d + c_kv*(p + o/2)); c0 left out (shared by
                   every token in a pass, whoever it belongs to)
    a_i            adapter cost per token over B, (cost_C - cost_B)/(p+o) for
                   rank 8 and (cost_D - cost_B)/(p+o) for rank 64: the
                   --bfq-adapter-ms run.sh passes (conversation mix)
    mixed batch    E's decode cost over B as a fraction of D's: 0.5 = each
                   request pays its own adapter (plain ones pay nothing),
                   1.0 = plain requests in the batch pay as much as LoRA ones

Writes <profile>/costs.json. Step 3 (alone runs) checks the request-cost
ratio B vs D against the measured throughputs.

    python experiments/fair_share/llm_real/fit_profile.py --profile experiments/fair_share/llm_real/l40s/profile
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
SERVING_DIR = EXP_DIR.parents[2]
sys.path.insert(0, str(SERVING_DIR))
from device.scheduler import LLMTokenCostModel  # noqa: E402

SERVICES = {"conversation": "AzureLLMInferenceTrace_conv.csv",
            "code": "AzureLLMInferenceTrace_code.csv"}


def service_mean(service: str, max_prompt: int, max_output: int) -> tuple[float, float]:
    ps, os_ = [], []
    with (EXP_DIR / "data" / "azure2023" / SERVICES[service]).open() as f:
        for r in csv.DictReader(f):
            p, o = int(r["ContextTokens"]), int(r["GeneratedTokens"])
            if 0 < p <= max_prompt and 0 < o <= max_output:
                ps.append(p)
                os_.append(o)
    return sum(ps) / len(ps), sum(os_) / len(os_)


def request_ms(m: LLMTokenCostModel, p: float, o: float) -> float:
    return p * m.c_p + o * (m.c_d + m.c_kv * (p + o / 2.0))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", type=Path, required=True, help="dir with raw.jsonl")
    ap.add_argument("--max-prompt", type=int, default=4096)
    ap.add_argument("--max-output", type=int, default=1024)
    args = ap.parse_args()
    raw = args.profile / "raw.jsonl"

    models = {}
    print(f"[fit] {raw}")
    print(f"  {'cfg':3s} {'c0 ms':>7s} {'c_p ms':>8s} {'c_d ms':>8s} {'c_kv ms':>9s}")
    for cfg in ("B", "C", "D", "E"):
        try:
            m = LLMTokenCostModel.from_jsonl(str(raw), cfg)
        except ValueError as exc:
            print(f"  {cfg:3s} (none: {exc})")
            continue
        models[cfg] = m
        warn = "" if m.c_kv > 0 else "   <- no context sweep fitted"
        print(f"  {cfg:3s} {m.c0:7.2f} {m.c_p:8.4f} {m.c_d:8.4f} {m.c_kv:9.2e}{warn}")

    out = {"configs": {c: {"c0": m.c0, "c_p": m.c_p, "c_d": m.c_d, "c_kv": m.c_kv}
                       for c, m in models.items()},
           "caps": {"max_prompt": args.max_prompt, "max_output": args.max_output},
           "workload": {}, "request_ms": {}, "adapter_ms": {}}

    for svc in SERVICES:
        p, o = service_mean(svc, args.max_prompt, args.max_output)
        out["workload"][svc] = {"prompt_mean": p, "output_mean": o}
        costs = {c: request_ms(m, p, o) for c, m in models.items() if c in "BCD"}
        out["request_ms"][svc] = costs
        line = "  ".join(f"{c}={v:.1f}" for c, v in costs.items())
        rel = ("  ratio C/B={:.2f}".format(costs["C"] / costs["B"]) if "C" in costs and "B" in costs else "") + \
              ("  D/B={:.2f}".format(costs["D"] / costs["B"]) if "D" in costs and "B" in costs else "")
        print(f"[fit] {svc}: mean request {p:.0f} prompt + {o:.0f} output tokens: "
              f"cost ms {line}{rel}")
        if svc == "conversation" and "B" in costs:
            for cfg, rank in (("C", "r8"), ("D", "r64")):
                if cfg in costs:
                    out["adapter_ms"][rank] = (costs[cfg] - costs["B"]) / (p + o)
    if out["adapter_ms"]:
        print("[fit] adapter cost a_i per token (conversation mix, over B): " +
              "  ".join(f"{k}={v:.4f} ms" for k, v in out["adapter_ms"].items()))

    if all(c in models for c in "BDE"):
        # Compare the measured step times point by point (same b, L): the
        # fitted slopes would miss an adapter cost that is fixed per step.
        import statistics
        pts = {}
        for line in raw.open():
            if line.strip():
                r = json.loads(line)
                if r.get("config") in ("B", "D", "E") and not r.get("k"):
                    pts[(r["config"], r["batch_size"], r["prompt_len"])] = r
        dec, pre = [], []
        for (c, b, L), rd in pts.items():
            if c != "D" or ("B", b, L) not in pts or ("E", b, L) not in pts:
                continue
            rb, re_ = pts[("B", b, L)], pts[("E", b, L)]
            d = rd["tpot_ms_median"] - rb["tpot_ms_median"]
            e = re_["tpot_ms_median"] - rb["tpot_ms_median"]
            if d > 0.3:
                dec.append(e / d)
            if b * L >= 8192:
                pd = rd["ttft_ms_median"] - rb["ttft_ms_median"]
                pe = re_["ttft_ms_median"] - rb["ttft_ms_median"]
                if pd > 0:
                    pre.append(pe / pd)
        fd = statistics.median(dec) if dec else float("nan")
        fp = statistics.median(pre) if pre else float("nan")
        out["mixed_batch_fraction"] = {"decode": fd, "prefill": fp}
        print(f"[fit] mixed batch (E: half plain, half rank-64) vs all rank-64, extra time over B "
              f"(0.5 = each request pays its own adapter, 1.0 = the cost is per step, paid in full "
              f"if any request has the adapter):")
        print(f"        decode step {fd:.2f} (median of {len(dec)} points)   "
              f"prefill {fp:.2f} (median of {len(pre)} points)")

    path = args.profile / "costs.json"
    path.write_text(json.dumps(out, indent=2))
    print(f"[fit] wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
