#!/usr/bin/env python3
"""
Detection cost of the k-edit DP detector (reviewer comment 4: runtime, memory, calibration, null reuse).

Part A  Cost: wall-clock and peak memory of (i) building the key score matrix, (ii) one DP alignment,
        (iii) a full permutation test with B null alignments, for several (L', L, k). Each configuration is
        measured in a fresh subprocess so peak RSS is not polluted by earlier ones.
Part B  Null reuse: the null distribution of T_k depends only on (L', L, k), not on the text or the key.
        We build a table on a grid of L and check that using the nearest grid point's null instead of a fresh
        exact-L null keeps the false-positive rate at its nominal level.

  python bench_detection_cost.py --out_dir <dir> --workers 16
"""
import os
import sys
import json
import time
import math
import argparse
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CONFIGS = [(300, 300, 0), (300, 300, 30), (300, 300, 90), (300, 300, 150), (150, 150, 30), (500, 500, 90)]


def _child(Lp, L, k, B):
    """Run inside a subprocess: returns timings + peak RSS delta (MB)."""
    import resource
    import torch
    torch.set_num_threads(1)
    from run_mixed_comparison import dp_score, permutation_pvalue_dp
    V = 126464
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    tokens = torch.randint(0, V, (L,))
    # (i) key score matrix on CPU: one pseudo-random row of V values per key position
    t0 = time.perf_counter()
    rows = []
    for i in range(Lp):
        g = torch.Generator().manual_seed(1000 + i)
        r = torch.rand(V, generator=g).clamp_(1e-8, 1 - 1e-8)
        rows.append((-torch.log1p(-r))[tokens])
    mat = torch.stack(rows)
    t_matrix = time.perf_counter() - t0
    # (ii) one DP alignment
    ts = []
    for _ in range(3):
        t0 = time.perf_counter()
        T = dp_score(mat, Lp, L, k)[k]
        ts.append(time.perf_counter() - t0)
    after_dp = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    # (iii) permutation test
    t0 = time.perf_counter()
    permutation_pvalue_dp(T, Lp, L, k, n_perms=B)
    t_perm = time.perf_counter() - t0
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    return {"L_key": Lp, "L_text": L, "k": k, "B": B,
            "t_key_matrix_s": t_matrix, "t_dp_s": float(np.median(ts)), "t_perm_test_s": t_perm,
            "peak_rss_delta_MB": peak - base, "dp_table_MB": (Lp + 1) * (L + 1) * (k + 1) * 4 / 2**20,
            "key_matrix_MB": Lp * L * 4 / 2**20}


def _null_draw(args):
    import torch
    torch.set_num_threads(1)
    from run_mixed_comparison import dp_score
    Lp, L, k, seed = args
    torch.manual_seed(seed)
    m = -torch.log1p(-torch.rand(Lp, L).clamp(1e-8, 1 - 1e-8))
    return dp_score(m, Lp, L, k)[k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--B", type=int, default=50)
    ap.add_argument("--Lp", type=int, default=300)
    ap.add_argument("--k", type=int, default=90)
    ap.add_argument("--grid_step", type=int, default=10)
    ap.add_argument("--n_null", type=int, default=300)
    ap.add_argument("--n_test", type=int, default=400)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--child", nargs=4, type=int, default=None)
    a = ap.parse_args()
    if a.child:
        print(json.dumps(_child(*a.child))); return
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    # ---------------- Part A: cost (sequential, one fresh process per config)
    cost = []
    for Lp, L, k in CONFIGS:
        r = subprocess.run([sys.executable, __file__, "--out_dir", a.out_dir, "--child", str(Lp), str(L), str(k), str(a.B)],
                           capture_output=True, text=True)
        row = json.loads(r.stdout.strip().splitlines()[-1])
        cost.append(row); print(row, flush=True)
    json.dump(cost, open(out / "detection_cost.json", "w"), indent=1)

    # ---------------- Part B: null reuse
    Lp, k = a.Lp, a.k
    grid = list(range(Lp - k, Lp + k + 1, a.grid_step))   # |L - L'| <= k, else no alignment exists
    test_L = [217, 233, 261, 288, 317, 347, 381]
    seed = [10**6]
    def jobs(L, n):
        seed[0] += n
        return [(Lp, L, k, seed[0] + j) for j in range(n)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        grid_null = {L: np.array(list(pool.map(_null_draw, jobs(L, a.n_null)))) for L in grid}
        test_null = {L: np.array(list(pool.map(_null_draw, jobs(L, a.n_test)))) for L in test_L}
        exact_null = {L: np.array(list(pool.map(_null_draw, jobs(L, a.n_null)))) for L in test_L}
    rows = []
    for L in test_L:
        near = min(grid, key=lambda g: abs(g - L))
        stats = test_null[L]                       # fresh null statistics = what a true unwatermarked text yields

        def p(stat, ref):                          # permutation-style p-value against a stored null sample
            return (np.sum(ref >= stat) + 1) / (len(ref) + 1)
        fpr_exact = float(np.mean([p(s, exact_null[L]) < a.alpha for s in stats]))
        fpr_grid = float(np.mean([p(s, grid_null[near]) < a.alpha for s in stats]))
        rows.append({"L": L, "nearest_grid_L": near, "null_mean": float(stats.mean()),
                     "null_mean_at_grid": float(grid_null[near].mean()),
                     "fpr_exact_null": fpr_exact, "fpr_cached_grid_null": fpr_grid})
        print(rows[-1], flush=True)
    json.dump({"L_key": Lp, "k": k, "alpha": a.alpha, "grid_step": a.grid_step, "n_null": a.n_null, "n_test": a.n_test,
               "null_mean_vs_L": {str(L): float(v.mean()) for L, v in grid_null.items()},
               "null_sd_vs_L": {str(L): float(v.std()) for L, v in grid_null.items()},
               "reuse_check": rows}, open(out / "null_reuse.json", "w"), indent=1)

    # ---------------- LaTeX table for Part A
    lines = ["\\begin{table}[t]", "\\centering",
             f"\\caption{{Cost of the $k$-edit DP detector (single CPU thread). One alignment costs $O(kLL')$ time and "
             f"$O(kLL')$ memory; the permutation test multiplies the time by $B+1$ (here $B={a.B}$).}}",
             "\\label{tab:detection_cost}", "\\begin{tabular}{rrrrrr}", "\\toprule",
             "$L'$ & $L$ & $k$ & One alignment (s) & Test, $B=%d$ (s) & Peak mem. (MB) \\\\" % a.B, "\\midrule"]
    for r in cost:
        lines.append(f"{r['L_key']} & {r['L_text']} & {r['k']} & {r['t_dp_s']:.2f} & {r['t_perm_test_s']:.1f} & {r['peak_rss_delta_MB']:.0f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (out / "table_detection_cost.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
