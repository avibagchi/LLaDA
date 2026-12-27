#!/usr/bin/env python3
"""
Stage 2 of the matched-FPR robustness experiment (reviewer comment 2).

For every (edit type, eps) cell and every method, scores the edited watermarked texts and the SAME
edited unwatermarked texts, and stores raw scores so that completeness can be reported at matched
false-positive rates and as ROC/AUC (stage 3, plot_robustness_matched.py).

Methods / detectors
  cdmark, dmark, lrdwm, gloaguen   z-score of each method's own detector (no alignment), as in their papers
  gumbel_naive    Gumbel-max score, no alignment, permutation p-value
  gumbel_oracle   Gumbel-max + k-edit DP alignment, L' = true pre-edit length, k = true #ins + #del
                  (what the paper's Table III did; needs information a deployer does not have)
  gumbel_blind    Gumbel-max + k-edit DP alignment with NO knowledge of the attack:
                  L' = max generation length (300), k = fixed budget (--blind_k, default 90 = 30% of 300)
DP detectors report T_k and the permutation p-value (B null draws; null drawn for the same L', L, k).

  python run_robustness_matched.py --corpus_dir <dir> --out <file.json> --workers 32 --n_perms 100
"""
import os
import sys
import json
import math
import random
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from run_mixed_comparison import (apply_mixed_edits, dp_score, permutation_pvalue_dp,
                                  permutation_pvalue_naive)
from run_baseline_robustness_ablation import BEST_CONFIGS, compute_score, eps_for_edit_type

for _k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ.pop(_k, None)

_DLM_WM_SRC = Path(__file__).resolve().parent.parent / "diffusion-lm-watermark" / "src"
if _DLM_WM_SRC.is_dir() and str(_DLM_WM_SRC) not in sys.path:
    sys.path.insert(0, str(_DLM_WM_SRC))

EDIT_TYPES = ["del", "ins", "sub", "mixed"]
EPS_VALUES = [0.05, 0.10, 0.20, 0.30]
BASELINES = ["cdmark", "dmark", "lrdwm", "gloaguen"]


def _init_worker():
    torch.set_num_threads(1)


def _dp_task(args):
    mat, Lk, Lt, k, B, seed = args
    torch.manual_seed(seed)
    m = torch.from_numpy(mat)
    T = dp_score(m, Lk, Lt, k).get(k, float("-inf"))
    p = permutation_pvalue_dp(T, Lk, Lt, k, n_perms=B)
    return float(T), float(p)


class KeyRows:
    """-ln(1-r) rows for the position-seeded key, cached on the GPU (generation used CUDA RNG)."""

    def __init__(self, seed, vocab_size, device):
        self.seed, self.V, self.dev, self.cache = seed, vocab_size, device, {}

    def row(self, pos):
        v = self.cache.get(pos)
        if v is None:
            g = torch.Generator(device=self.dev)
            g.manual_seed(int(self.seed + pos))
            r = torch.rand(self.V, generator=g, device=self.dev).clamp_(1e-8, 1 - 1e-8)
            v = -torch.log1p(-r)
            self.cache[pos] = v
        return v

    def matrix(self, tokens, L_key, offset):
        rows = torch.stack([self.row(offset + i) for i in range(L_key)])
        t = torch.tensor(tokens, dtype=torch.long, device=self.dev)
        return rows[:, t].cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vocab_size", type=int, default=126464)
    ap.add_argument("--mask_id", type=int, default=126336)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--n_perms", type=int, default=100)
    ap.add_argument("--blind_L", type=int, default=300)
    ap.add_argument("--blind_k", type=int, default=90)
    ap.add_argument("--edit_types", default=",".join(EDIT_TYPES))
    ap.add_argument("--eps_values", default=",".join(str(e) for e in EPS_VALUES))
    ap.add_argument("--skip_baselines", action="store_true")
    ap.add_argument("--only_blind", action="store_true",
                    help="k-sweep mode: score only the blind-DP Gumbel-max detector (skips baselines, naive, oracle)")
    a = ap.parse_args()

    cdir = Path(a.corpus_dir)
    corp = {m: json.load(open(cdir / f"corpus_{m}.json"))["samples"]
            for m in ["uw", "gumbel"] + BASELINES if (cdir / f"corpus_{m}.json").exists()}
    n = min(len(v) for v in corp.values())
    print({m: len(v) for m, v in corp.items()}, "-> using", n, flush=True)

    gloaguen_wm = None
    if a.only_blind:
        a.skip_baselines = True
    if "gloaguen" in corp and not a.skip_baselines:
        from transformers import AutoTokenizer
        from dlm_watermark.watermarks.diffusion_watermark import OurWatermark
        tok = AutoTokenizer.from_pretrained("GSAI-ML/LLaDA-8B-Instruct", trust_remote_code=True)
        gloaguen_wm = OurWatermark(delta=BEST_CONFIGS["gloaguen"]["delta"], enforce_kl=True, topk=100,
                                   n_iter=1, seeding_scheme="sumhash", tokenizer=tok, device=a.device)

    keys = KeyRows(a.seed, a.vocab_size, a.device)
    results = json.load(open(a.out)) if os.path.exists(a.out) else {}
    pool = ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker)

    def edit(tokens, eps3, tag):
        rng = random.Random(tag)
        return apply_mixed_edits(tokens, *eps3, rng, a.vocab_size, a.mask_id)  # (tokens, n_del, n_ins, n_sub)

    for et in a.edit_types.split(","):
        for eps in [float(x) for x in a.eps_values.split(",")]:
            cell = f"{et}|{eps}"
            if cell in results:
                continue
            e3 = eps_for_edit_type(et, eps)
            uw_e = [edit(corp["uw"][i]["tokens"], e3, f"{cell}|{i}|uw") for i in range(n)]
            wm_e = {m: [edit(corp[m][i]["tokens"], e3, f"{cell}|{i}|{m}") for i in range(n)]
                    for m in corp if m != "uw"}
            out = {}

            # ---- baselines: own z-score, no alignment
            if not a.skip_baselines:
                for m in BASELINES:
                    if m not in wm_e:
                        continue
                    g = BEST_CONFIGS[m]["gamma"]
                    out[m] = {
                        "wm": [compute_score(m, g, wm_e[m][i][0], a.seed, a.vocab_size, a.mask_id, a.device,
                                             gloaguen_wm=gloaguen_wm)[0] for i in range(n)],
                        "uw": [compute_score(m, g, uw_e[i][0], a.seed, a.vocab_size, a.mask_id, a.device,
                                             gloaguen_wm=gloaguen_wm)[0] for i in range(n)]}

            # ---- gumbel-max: naive, oracle-DP, blind-DP
            if "gumbel" in wm_e:
                specs = {"wm": [(corp["gumbel"][i], wm_e["gumbel"][i]) for i in range(n)],
                         "uw": [(corp["uw"][i], uw_e[i]) for i in range(n)]}
                naive = {"wm_p": [], "uw_p": []}
                futs = {"oracle": {"wm": [], "uw": []}, "blind": {"wm": [], "uw": []}}
                for kind, items in specs.items():
                    for i, (orig, (etoks, nd, ni, _)) in enumerate(items):
                        off, L = orig["prompt_len"], len(etoks)
                        if L == 0:
                            naive[f"{kind}_p"].append(1.0)
                            for pr in futs:
                                if pr == "blind" or not a.only_blind:
                                    futs[pr][kind].append(None)
                            continue
                        # naive: aligned positions 0..L-1, permutation p-value
                        if not a.only_blind:
                            sc = float(np.mean([keys.row(off + j)[t].item() for j, t in enumerate(etoks)]))
                            naive[f"{kind}_p"].append(permutation_pvalue_naive(sc, L, n_perms=1000))
                            Lk_o = len(orig["tokens"])
                            k_o = nd + ni
                            futs["oracle"][kind].append(pool.submit(
                                _dp_task, (keys.matrix(etoks, Lk_o, off), Lk_o, L, k_o, a.n_perms, hash((cell, i, kind, 1)) % 2**31)))
                        futs["blind"][kind].append(pool.submit(
                            _dp_task, (keys.matrix(etoks, a.blind_L, off), a.blind_L, L, a.blind_k, a.n_perms,
                                       hash((cell, i, kind, 2)) % 2**31)))
                if not a.only_blind:
                    out["gumbel_naive"] = naive
                for pr in (("blind",) if a.only_blind else ("oracle", "blind")):
                    res = {}
                    for kind in ("wm", "uw"):
                        got = [f.result() if f is not None else (float("nan"), 1.0) for f in futs[pr][kind]]
                        res[f"{kind}_T"] = [g[0] for g in got]
                        res[f"{kind}_p"] = [g[1] for g in got]
                    out[f"gumbel_{pr}"] = res
                out["gumbel_lengths"] = {"wm": [len(x[0]) for x in wm_e["gumbel"]],
                                         "uw": [len(x[0]) for x in uw_e]}
            results[cell] = out
            json.dump(results, open(a.out, "w"))
            print(f"cell {cell} done", flush=True)
    pool.shutdown()


if __name__ == "__main__":
    main()
