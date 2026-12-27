#!/usr/bin/env python3
"""
Gumbel-max watermark evaluation with the corrected sampler (see generate.apply_aaronson_gumbel_watermark).

Defaults reproduce the original runs (special tokens excluded, watermark sampled at T=1). Fixes, opt-in:
  1. special tokens (<|endoftext|> ...) are no longer removed from the Gumbel-max candidate set, so
     answers can end where the model ends them (previously every answer was forced to fill all 300 tokens);
  2. p is the model's actual sampling distribution softmax(logits / temperature) (previously T=1 was used
     for the watermarked sampler while the unwatermarked sampler used T=0.5).
Detection stops at the first end token and does not score it.

Generates, for the same prompts as the baselines (first N of water-bench-sampled_2000_seed42.jsonl),
a watermarked and an unwatermarked output per prompt, with token ids saved, so that scores can be
recomputed under any key / threshold afterwards.

  python run_gumbel_final.py --device cuda:3 --n 1000 --resume
  python run_gumbel_final.py --device cuda:3 --n 100 --tend 40 --tag tend40 --mode wm      # t_end ablation
  python run_gumbel_final.py --device cuda:3 --n 1000 --allow_special --use_temperature      # exact sampler (T=0.5)
  python run_gumbel_final.py --device cuda:3 --n 1000 --allow_special                        # EOS allowed, T=1 (ablation B)
"""
import os
import sys
import json
import time
import argparse
import datetime
from pathlib import Path

import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, AutoModelForCausalLM

from generate import generate, calculate_aaronson_watermark_score, get_special_token_ids
from run_final_baselines_1000 import format_prompt, load_jsonl, calc_perplexity

# run_final_baselines_1000 forces offline mode on import; this machine needs to be able to fetch weights
for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ.pop(_k, None)


def score_tokens(gen_tokens, prompt_len, seed, vocab_size, special_ids):
    score, length, _ = calculate_aaronson_watermark_score(
        gen_tokens.unsqueeze(0), vocab_size=vocab_size, seed=seed,
        special_token_ids=special_ids, position_offset=prompt_len)
    return {"aaronson_score": float(score), "length": int(length),
            "normalized_score": float(score / length) if length > 0 else 0.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl_file", default="water-bench-sampled_2000_seed42.jsonl")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--out_dir", default="water-bench-results/json-outputs")
    ap.add_argument("--tag", default="gumbelfix")
    ap.add_argument("--mode", choices=["both", "wm", "null"], default="both")
    ap.add_argument("--model_path", default="GSAI-ML/LLaDA-8B-Instruct")
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tend", type=int, default=300, help="watermark steps 1..tend")
    ap.add_argument("--step_list", default=None,
                    help="comma-separated 1-indexed within-block diffusion steps to watermark, e.g. '25' (last step only); overrides --tend")
    ap.add_argument("--global_range", default=None,
                    help="'a,b': watermark GLOBAL diffusion steps a..b (1..300, counted across all blocks); overrides --step_list/--tend")
    ap.add_argument("--gen_length", type=int, default=300)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=0.5)
    ap.add_argument("--block_length", type=int, default=25)
    ap.add_argument("--mask_id", type=int, default=126336)
    ap.add_argument("--vocab_size", type=int, default=126464)
    ap.add_argument("--allow_special", action="store_true",
                    help="fix: let special tokens (<|endoftext|>) be sampled by the watermark (default: excluded, as in the paper's runs)")
    ap.add_argument("--use_temperature", action="store_true",
                    help="fix: watermark samples from softmax(logits/T) (default: softmax(logits) at T=1, as in the paper's runs)")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--save_every", type=int, default=20)
    a = ap.parse_args()

    wm_steps = [int(x) for x in a.step_list.split(",")] if a.step_list else a.tend
    if a.global_range:
        lo, hi = (int(x) for x in a.global_range.split(","))
        wm_steps = list(range(lo, hi + 1))
    out_dir = Path(a.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    paths = {m: out_dir / f"{m}_{a.tag}_{a.n}.json" for m in ("wm", "null")}
    parts = {m: Path(str(p) + ".partial") for m, p in paths.items()}
    modes = ["wm", "null"] if a.mode == "both" else [a.mode]

    print(f"Loading LLaDA on {a.device} ...", flush=True)
    model = AutoModel.from_pretrained(a.model_path, trust_remote_code=True,
                                      torch_dtype=torch.bfloat16).to(a.device).eval()
    tok = AutoTokenizer.from_pretrained(a.model_path, trust_remote_code=True)
    special_ids = get_special_token_ids(tok)
    eval_model = AutoModelForCausalLM.from_pretrained("gpt2").cpu().eval()
    eval_tok = AutoTokenizer.from_pretrained("gpt2"); eval_tok.pad_token = eval_tok.eos_token

    entries = load_jsonl(a.jsonl_file, max_prompts=a.n)
    results = {m: [] for m in modes}
    done = 0
    if a.resume:
        for m in modes:
            if parts[m].exists():
                results[m] = json.load(open(parts[m]))
        done = min(len(results[m]) for m in modes)
        for m in modes:
            results[m] = results[m][:done]
        print(f"Resuming from prompt {done}", flush=True)

    t0 = time.time()
    for idx in tqdm(range(done, len(entries)), initial=done, total=len(entries)):
        entry = entries[idx]
        text = format_prompt(entry.get("context", ""), entry.get("input", ""), tok)
        if text is None:
            for m in modes: results[m].append(None)
            continue
        prompt_ids = tok(text)["input_ids"]
        prompt = torch.tensor([prompt_ids], device=a.device)
        for m in modes:
            kw = dict(model=model, prompt=prompt, steps=a.steps, gen_length=a.gen_length,
                      block_length=a.block_length, temperature=a.temperature, remasking="low_confidence",
                      mask_id=a.mask_id, vocab_size=a.vocab_size, special_token_ids=special_ids)
            if m == "wm":
                kw.update(watermark_type="aaronson", aaronson_seed=a.seed, watermark_steps=wm_steps,
                          aaronson_exclude_special=not a.allow_special,
                          aaronson_use_temperature=a.use_temperature,
                          aaronson_global_steps=bool(a.global_range))
            else:
                kw.update(watermark_type="none")
            with torch.no_grad():
                out = generate(**kw)
            gen = out[0, len(prompt_ids):]
            gen_text = tok.decode(gen, skip_special_tokens=True)
            results[m].append({
                "prompt_id": idx + 1, "context": entry.get("context", ""), "input": entry.get("input", ""),
                "prompt": text, "generated_text": gen_text, "generated_token_ids": gen.tolist(),
                "prompt_length": len(prompt_ids),
                "expected_outputs": entry.get("outputs", []),
                "perplexity": calc_perplexity(eval_model, eval_tok, gen_text),
                "watermark_type": "aaronson" if m == "wm" else "none",
                "watermark_metrics": score_tokens(gen, len(prompt_ids), a.seed, a.vocab_size, special_ids),
                "generation_length": int(gen.numel()),
                "dataset": entry.get("dataset", ""), "_id": entry.get("_id", ""),
            })
        if (idx + 1) % a.save_every == 0:
            for m in modes:
                json.dump(results[m], open(parts[m], "w"))

    cfg = {"model_path": a.model_path, "gen_length": a.gen_length, "steps": a.steps,
           "temperature": a.temperature, "block_length": a.block_length, "aaronson_seed": a.seed,
           "watermark_steps": wm_steps, "exclude_special": not a.allow_special,
           "use_temperature": a.use_temperature, "jsonl_file": a.jsonl_file}
    for m in modes:
        res = [r for r in results[m] if r is not None]
        ppl = [r["perplexity"] for r in res if r["perplexity"] is not None]
        json.dump({"timestamp": datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
                   "watermark_type": "aaronson" if m == "wm" else "none", "config": cfg,
                   "total_prompts": len(res), "average_perplexity": sum(ppl) / len(ppl) if ppl else None,
                   "results": res}, open(paths[m], "w"), ensure_ascii=False)
        print(f"wrote {paths[m]}  ({len(res)} prompts, {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
