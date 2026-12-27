#!/usr/bin/env python3
"""
End-to-end cost of the estimated-L' Gumbel-max detector (reviewer: report actual runtime and memory,
including calibration, vs. the O() cost).

Pipeline per text (m candidates L'_j = L + off_j, off_j evenly spaced in [-k, k]):
  (1) key matrix : generate the key rows once (L+k rows of |V| uniforms), gather the L observed tokens
  (2) detection  : m k-edit DP alignments  (one per candidate)
  (3) calibration: m null distributions of B DP alignments each on random L'_j x L matrices
                   (depends only on (L'_j, L, k); shareable across texts of the same length)
Every configuration runs in a fresh subprocess (single CPU thread) so peak RSS is not polluted.
We report wall time, CPU time and peak-RSS growth.

Model:  T_detect = c * m (k+1) L L'      T_calib = c * m B (k+1) L L'      Mem = 4 bytes * (L'+1)(L+1)(k+1)
(c fitted on the reference configuration; the other rows test the scaling.)

  python bench_estLprime_cost.py --out_dir <dir> --parallel 4
"""
import sys
import json
import time
import argparse
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

V = 126464
REF = dict(m=5, k=90, L=300, B=20)
SWEEPS = (
    [("grid coarseness", dict(REF, m=m)) for m in (1, 3, 5, 10, 19, 37)]
    + [("edit budget k", dict(REF, k=k)) for k in (30, 60, 150)]
    + [("length L", dict(REF, L=L)) for L in (150, 500)]
    + [("null draws B", dict(REF, B=B)) for B in (10, 40)]
)

ACTUAL = [("actual settings", dict(REF, m=m, B=B)) for m in (5, 19) for B in (200, 1000)]


def child(m, k, L, B):
    import resource
    import torch
    torch.set_num_threads(1)
    from run_mixed_comparison import dp_score
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    offs = [int(round(x)) for x in np.linspace(-k, k, m)] if m > 1 else [0]
    cands = [L + o for o in offs if L + o > 0]
    Lmax = max(cands)
    tokens = torch.randint(0, V, (L,))

    w0, c0 = time.perf_counter(), time.process_time()
    rows = []
    for i in range(Lmax):                      # key rows are shared by all candidates (prefixes of one matrix)
        g = torch.Generator().manual_seed(1000 + i)
        r = torch.rand(V, generator=g).clamp_(1e-8, 1 - 1e-8)
        rows.append((-torch.log1p(-r))[tokens])
    full = torch.stack(rows)
    t_key = (time.perf_counter() - w0, time.process_time() - c0)

    w0, c0 = time.perf_counter(), time.process_time()
    for Lp in cands:
        dp_score(full[:Lp], Lp, L, k)
    t_det = (time.perf_counter() - w0, time.process_time() - c0)
    after_det = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    w0, c0 = time.perf_counter(), time.process_time()
    for Lp in cands:
        for b in range(B):
            mm = -torch.log1p(-torch.rand(Lp, L).clamp(1e-8, 1 - 1e-8))
            dp_score(mm, Lp, L, k)
    t_cal = (time.perf_counter() - w0, time.process_time() - c0)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    work = sum((k + 1) * L * Lp for Lp in cands)          # sum over candidates of (k+1) L L'
    return dict(m=m, k=k, L=L, B=B, n_cand=len(cands), offsets=offs,
                t_key_wall=t_key[0], t_key_cpu=t_key[1], t_det_wall=t_det[0], t_det_cpu=t_det[1],
                t_cal_wall=t_cal[0], t_cal_cpu=t_cal[1], work_det=work, work_cal=work * B,
                peak_rss_MB=peak - base, mem_model_MB=(max(cands) + 1) * (L + 1) * (k + 1) * 4 / 2**20)


def run(cfg):
    r = subprocess.run([sys.executable, __file__, "--child", str(cfg["m"]), str(cfg["k"]), str(cfg["L"]), str(cfg["B"])],
                       capture_output=True, text=True)
    return json.loads(r.stdout.strip().splitlines()[-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir")
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--child", nargs=4, type=int)
    ap.add_argument("--actual", action="store_true", help="run only the experiment-scale (B=200/1000) configurations")
    a = ap.parse_args()
    if a.child:
        print(json.dumps(child(*a.child)))
        return
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    sweeps = ACTUAL if a.actual else SWEEPS
    with ThreadPoolExecutor(a.parallel) as ex:
        res = list(ex.map(lambda s: run(s[1]), sweeps))
    rows = [dict(sweep=s[0], **r) for s, r in zip(sweeps, res)]
    if a.actual:
        json.dump(dict(rows=rows), open(out / "estLprime_cost_actual.json", "w"), indent=1)
        return
    ref = next(r for r in rows if all(r[x] == REF[x] for x in REF))
    c_dp = (ref["t_det_cpu"]) / ref["work_det"]                    # seconds per (k+1)LL' cell
    for r in rows:
        r["pred_det_s"] = c_dp * r["work_det"]
        r["pred_cal_s"] = c_dp * r["work_cal"]
    json.dump(dict(c_dp_s_per_cell=c_dp, rows=rows), open(out / "estLprime_cost.json", "w"), indent=1)
    for r in rows:
        print({x: (round(v, 3) if isinstance(v, float) else v) for x, v in r.items() if x != "offsets"})


if __name__ == "__main__":
    main()
