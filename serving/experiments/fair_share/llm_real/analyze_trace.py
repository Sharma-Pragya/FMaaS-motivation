#!/usr/bin/env python3
"""fair_share/llm_real — summarise the Azure LLM inference traces (2023).

Data: data/azure2023/AzureLLMInferenceTrace_{code,conv}.csv from
https://github.com/Azure/AzurePublicDataset (columns TIMESTAMP, ContextTokens,
GeneratedTokens; no prompt text). Prints, per service: duration and arrival
rate, burstiness of arrivals, prompt/output length percentiles, and the share
of requests that fit under candidate length caps.

    python experiments/fair_share/llm_real/analyze_trace.py
"""
from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data" / "azure2023"
SERVICES = {"code": "AzureLLMInferenceTrace_code.csv",
            "conversation": "AzureLLMInferenceTrace_conv.csv"}


def load(path: Path):
    t, p, o = [], [], []
    with path.open() as f:
        for r in csv.DictReader(f):
            ts = r["TIMESTAMP"].strip()
            ts = ts[:26] if "." in ts else ts      # 7-digit fraction -> microseconds
            t.append(datetime.fromisoformat(ts).timestamp())
            p.append(int(r["ContextTokens"]))
            o.append(int(r["GeneratedTokens"]))
    t = np.array(t)
    return t - t.min(), np.array(p), np.array(o)


def pct(a, qs=(10, 50, 90, 99)):
    return "  ".join(f"p{q}={np.percentile(a, q):.0f}" for q in qs) + f"  mean={a.mean():.0f}  max={a.max()}"


def main() -> int:
    for name, fn in SERVICES.items():
        t, p, o = load(DATA / fn)
        dur = t.max()
        per_s = np.bincount(t.astype(int))
        print(f"=== {name}: {len(t)} requests over {dur / 60:.1f} min "
              f"({len(t) / dur:.2f} rps mean)")
        print(f"  arrivals per second: mean={per_s.mean():.2f} p99={np.percentile(per_s, 99):.0f} "
              f"max={per_s.max()}  CV={per_s.std() / per_s.mean():.2f} (Poisson ~ {1 / np.sqrt(per_s.mean()):.2f})")
        print(f"  prompt tokens : {pct(p)}")
        print(f"  output tokens : {pct(o)}")
        print(f"  output/prompt : median={np.median(o / np.maximum(p, 1)):.3f}")
        for cap_p, cap_o in ((1024, 512), (2048, 512), (4096, 1024)):
            ok = (p <= cap_p) & (o <= cap_o)
            print(f"  fits prompt<={cap_p}, output<={cap_o}: {ok.mean() * 100:.1f}%  "
                  f"(prompt p50 {np.median(p[ok]):.0f}, output p50 {np.median(o[ok]):.0f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
