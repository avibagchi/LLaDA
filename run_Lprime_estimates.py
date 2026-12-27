#!/usr/bin/env python3
"""
Estimated-L' detector for the Gumbel-max watermark (reviewer comment 1, appendix robustness check).

The detector does not know the pre-edit length L'. It knows the observed length L and the edit budget k, so
L' lies in [L-k, L+k]. For each text we run the k-edit DP alignment with m candidate values
L'_j = L + off_j (off_j evenly spaced in [-k, k]) and compute a permutation p-value for each.

Null reuse: the null statistic depends only on (L', L, k), not on the text or key, so one null of B draws per
(L_bin, L'_bin) pair is shared by every text with that length (L binned to --grid tokens; L' = L_bin + off_j).

Reports per (edit, eps): completeness / FPR at p<=alpha for each candidate, the Bonferroni combination
(m * min p <= alpha), and completeness at a matched 5% FPR for the min-p statistic.

  python run_Lprime_estimates.py --corpus_dir <dir> --out <file.json> --workers 48
"""
import json
import random
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from run_mixed_comparison import apply_mixed_edits, dp_score
from run_baseline_robustness_ablation import eps_for_edit_type
from run_robustness_matched import KeyRows, EDIT_TYPES, EPS_VALUES


def _init_worker():
    torch.set_num_threads(1)


def _stat_task(args):
    mat, Lk, Lt, k = args
    return float(dp_score(torch.from_numpy(mat), Lk, Lt, k).get(k, float("-inf")))


def _null_task(args):
    Lk, Lt, k, B, seed = args
    torch.manual_seed(seed)
    out = []
    for _ in range(B):
        m = -torch.log1p(-torch.rand(Lk, Lt).clamp(1e-8, 1 - 1e-8))
        out.append(float(dp_score(m, Lk, Lt, k).get(k, float("-inf"))))
    return np.array(sorted(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vocab_size", type=int, default=126464)
    ap.add_argument("--mask_id", type=int, default=126336)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--k", type=int, default=90)
    ap.add_argument("--m", type=int, default=5, help="number of L' candidates in [L-k, L+k]")
    ap.add_argument("--n_null", type=int, default=200)
    ap.add_argument("--grid", type=int, default=10)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--edit_types", default=",".join(EDIT_TYPES))
    ap.add_argument("--eps_values", default=",".join(str(e) for e in EPS_VALUES))
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()

    cdir = Path(a.corpus_dir)
    uw = json.load(open(cdir / "corpus_uw.json"))["samples"]
    gm = json.load(open(cdir / "corpus_gumbel.json"))["samples"]
    n = min(a.n, len(uw), len(gm))
    offs = [int(round(x)) for x in np.linspace(-a.k, a.k, a.m)]
    print("n", n, "offsets", offs, flush=True)

    keys = KeyRows(a.seed, a.vocab_size, a.device)
    pool = ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker)
    nulls = {}
    results = json.load(open(a.out)) if Path(a.out).exists() else {}

    def edit(tokens, eps3, tag):
        return apply_mixed_edits(tokens, *eps3, random.Random(tag), a.vocab_size, a.mask_id)

    def lbin(L):
        return max(a.grid, int(round(L / a.grid)) * a.grid)

    for et in a.edit_types.split(","):
        for eps in [float(x) for x in a.eps_values.split(",")]:
            cell = f"{et}|{eps}"
            if cell in results:
                continue
            e3 = eps_for_edit_type(et, eps)
            items = {"wm": [(gm[i], edit(gm[i]["tokens"], e3, f"{cell}|{i}|gumbel")) for i in range(n)],
                     "uw": [(uw[i], edit(uw[i]["tokens"], e3, f"{cell}|{i}|uw")) for i in range(n)]}
            futs, lens = {}, {}
            for kind, lst in items.items():
                lens[kind] = [len(x[1][0]) for x in lst]
                for i, (orig, (etoks, _, _, _)) in enumerate(lst):
                    L = len(etoks)
                    for j, off in enumerate(offs):
                        Lp = L + off
                        if L > 0 and Lp > 0 and lbin(L) + off > 0:
                            futs[(kind, i, j)] = pool.submit(
                                _stat_task, (keys.matrix(etoks, Lp, orig["prompt_len"]), Lp, L, a.k))
            need = {}
            for kind in items:
                for L in lens[kind]:
                    if L == 0:
                        continue
                    for off in offs:
                        key = (lbin(L) + off, lbin(L))
                        if key[0] > 0 and key not in nulls and key not in need:
                            need[key] = pool.submit(_null_task, (key[0], key[1], a.k, a.n_null, hash(key) % 2**31))
            for key, f in need.items():
                nulls[key] = f.result()

            P = {"wm": np.ones((n, a.m)), "uw": np.ones((n, a.m))}
            for (kind, i, j), f in futs.items():
                L = lens[kind][i]
                null = nulls[(lbin(L) + offs[j], lbin(L))]
                T = f.result()
                P[kind][i, j] = (np.sum(null >= T) + 1) / (len(null) + 1)
            minp = {kd: P[kd].min(1) for kd in P}
            thr = np.quantile(minp["uw"], a.alpha)
            res = {"offsets": offs, "lengths": lens,
                   "per_candidate": {kd: P[kd].tolist() for kd in P},
                   "comp_each": (P["wm"] <= a.alpha).mean(0).tolist(),
                   "fpr_each": (P["uw"] <= a.alpha).mean(0).tolist(),
                   "comp_bonf": float((a.m * minp["wm"] <= a.alpha).mean()),
                   "fpr_bonf": float((a.m * minp["uw"] <= a.alpha).mean()),
                   "comp_minp_matched": float((minp["wm"] <= thr).mean()),
                   "fpr_minp_matched": float((minp["uw"] <= thr).mean())}
            results[cell] = res
            json.dump(results, open(a.out, "w"))
            print(cell, "each", np.round(res["comp_each"], 2), "fpr", np.round(res["fpr_each"], 3),
                  "bonf %.2f/%.3f matched %.2f/%.3f" % (res["comp_bonf"], res["fpr_bonf"],
                                                         res["comp_minp_matched"], res["fpr_minp_matched"]), flush=True)
    pool.shutdown()


if __name__ == "__main__":
    main()
