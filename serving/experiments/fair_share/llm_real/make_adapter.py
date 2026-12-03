#!/usr/bin/env python3
"""fair_share/llm_real — write a synthetic LoRA adapter of a given rank where
the server loads adapters from (<FMTK>/models/llm/finetuned/<name>).

Same shape as qwenA_r64: all 7 linear layers of every block, alpha = 2r,
random weights (compute cost does not depend on the values; outputs are
forced to their length with --ignore-eos). Uses
lora_cost_attribution/make_adapters.py's writer.

Usage (from serving/; run_all.sh calls it):
    python experiments/fair_share/llm_real/make_adapter.py --rank 256 --name qwenA_r256 \\
        --fmtk-dir ../../FMTK
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
SERVING_DIR = EXP_DIR.parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, required=True)
    ap.add_argument("--name", required=True, help="adapter dir name, e.g. qwenA_r256")
    ap.add_argument("--fmtk-dir", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct", help="for the layer shapes")
    ap.add_argument("--seed", type=int, default=25600)
    args = ap.parse_args()

    out = Path(args.fmtk_dir).resolve() / "models" / "llm" / "finetuned" / args.name
    if (out / "adapter_model.safetensors").exists():
        print(f"[make_adapter] {out} exists, keeping it")
        return 0
    spec = importlib.util.spec_from_file_location(
        "_lca_make_adapters", SERVING_DIR / "experiments/lora_cost_attribution/make_adapters.py")
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    from transformers import AutoConfig
    mk.write_adapter(out, args.model, AutoConfig.from_pretrained(args.model), args.rank, args.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
