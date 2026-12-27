#!/usr/bin/env python3
"""
Stage 1 of the matched-FPR robustness experiment (reviewer comment 2).

Generates, once, the token corpora that every robustness cell is scored on:
  uw        unwatermarked text (shared null for all methods)
  gumbel    Gumbel-max watermark with the sampler defaults of generate() (as in the paper's runs)
  cdmark / dmark / lrdwm / gloaguen   baselines at their selected hyperparameters (BEST_CONFIGS)

Each method's corpus is written to <out_dir>/corpus_<method>.json as soon as it is done
(prompt_len, tokens trimmed at the first end token), so the script resumes by skipping finished methods.
Run two processes in parallel on one GPU by splitting --methods.

  python gen_robustness_corpora.py --device cuda:3 --methods uw gumbel cdmark
  python gen_robustness_corpora.py --device cuda:3 --methods dmark lrdwm gloaguen
"""
import os
import sys
import json
import argparse
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModel

from generate import generate, get_special_token_ids
from run_mixed_comparison import load_jsonl, format_prompt, trim_eos
from run_baseline_robustness_ablation import BEST_CONFIGS

for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):  # imported modules force offline mode
    os.environ.pop(_k, None)

_DLM_WM_SRC = Path(__file__).resolve().parent.parent / "diffusion-lm-watermark" / "src"
if _DLM_WM_SRC.is_dir() and str(_DLM_WM_SRC) not in sys.path:
    sys.path.insert(0, str(_DLM_WM_SRC))

ALL_METHODS = ["uw", "gumbel", "cdmark", "dmark", "lrdwm", "gloaguen"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl_file", default="water-bench-sampled_2000_seed43.jsonl")
    ap.add_argument("--n_samples", type=int, default=200)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--model_path", default="GSAI-ML/LLaDA-8B-Instruct")
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--gen_length", type=int, default=300)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--block_length", type=int, default=25)
    ap.add_argument("--vocab_size", type=int, default=126464)
    ap.add_argument("--mask_id", type=int, default=126336)
    ap.add_argument("--methods", nargs="+", default=ALL_METHODS, choices=ALL_METHODS)
    a = ap.parse_args()
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    model = AutoModel.from_pretrained(a.model_path, trust_remote_code=True,
                                      torch_dtype=torch.bfloat16).to(a.device).eval()
    tok = AutoTokenizer.from_pretrained(a.model_path, trust_remote_code=True)
    special_ids = get_special_token_ids(tok)
    entries = load_jsonl(a.jsonl_file, a.n_samples)
    prompts = []
    for e in entries:
        t = format_prompt(e.get("context", ""), e.get("input", ""), tok)
        prompts.append(tok(t)["input_ids"] if t else None)

    gloaguen_wm = None
    if "gloaguen" in a.methods:
        from dlm_watermark.watermarks.diffusion_watermark import OurWatermark
        gloaguen_wm = OurWatermark(delta=BEST_CONFIGS["gloaguen"]["delta"], enforce_kl=True, topk=100,
                                   n_iter=1, seeding_scheme="sumhash", tokenizer=tok, device=a.device)

    for method in a.methods:
        path = out_dir / f"corpus_{method}.json"
        if path.exists():
            print(f"[skip] {path.name}"); continue
        cfg = BEST_CONFIGS.get(method, {})
        samples = []
        for idx, ptoks in enumerate(prompts):
            if ptoks is None:
                continue
            kw = dict(model=model, prompt=torch.tensor([ptoks]).to(a.device), steps=a.steps,
                      gen_length=a.gen_length, block_length=a.block_length, temperature=a.temperature,
                      remasking="low_confidence", mask_id=a.mask_id, vocab_size=a.vocab_size,
                      special_token_ids=special_ids)
            if method == "uw":
                kw.update(watermark_type=None)
            elif method == "gumbel":   # generate() defaults reproduce the paper's sampler
                kw.update(watermark_type="aaronson", aaronson_seed=a.seed, watermark_steps=a.steps)
            elif method == "cdmark":
                kw.update(watermark_type="cdmark", amplification=cfg["delta"], cdmark_seed=a.seed,
                          cdmark_m=1, watermark_steps=cfg["tend"])
            elif method == "dmark":
                kw.update(watermark_type="dmark", gamma=cfg["gamma"], amplification=cfg["delta"],
                          dmark_variant="predictive_bidirectional", dmark_seed=a.seed, watermark_steps=cfg["tend"])
            elif method == "lrdwm":
                kw.update(watermark_type="lrdwm", gamma=cfg["gamma"], amplification=cfg["delta"],
                          lrdwm_seed=a.seed, watermark_steps=cfg["tend"])
            elif method == "gloaguen":
                kw.update(watermark_type="gloaguen", watermark_steps=cfg["tend"], gloaguen_watermark=gloaguen_wm)
            with torch.no_grad():
                out = generate(**kw)
            samples.append({"prompt_idx": idx, "prompt_len": len(ptoks),
                            "tokens": trim_eos(out[0, len(ptoks):].tolist())})
            if (idx + 1) % 10 == 0:
                print(f"{method}: {idx + 1}/{len(prompts)}", flush=True)
        json.dump({"method": method, "config": cfg, "args": vars(a), "samples": samples}, open(path, "w"))
        print(f"wrote {path}", flush=True)


if __name__ == "__main__":
    main()
