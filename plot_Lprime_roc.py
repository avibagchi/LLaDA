#!/usr/bin/env python3
"""
ROC / matched-FPR analysis for the *estimated-L'* Gumbel-max detector (reviewer comment 2).

The estimated-L' detector does not know the pre-edit length L': it runs the k-edit alignment with m candidate
values L' = L + off (off in [-k, k]) and uses the min permutation p-value over candidates (see
run_Lprime_estimates.py). Here we compare it, on the SAME edited texts, with the blind (fixed L'=300, k=90),
the known (true L', k) Gumbel-max detectors and the baselines, at a matched FPR and as ROC curves.

  python plot_Lprime_roc.py --scores <robust/scores.json> --lprime <lprime.json> --out_dir <dir>
"""
import json
import math
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_robustness_matched import (EDIT_LABEL, EDIT_ORDER, METHODS, INK, INK2, scores, matched_threshold,
                                     wilson, auc, roc_points)

EST = ("gumbel_est", "Gumbel-max (estimated $L'$, $k$)", "#2a78d6", ":", "x")
ALL = [METHODS[0], METHODS[1], EST] + METHODS[2:]


def est_scores(lp_cell):
    """min-p over candidates; larger = more watermark-like."""
    wm = -np.min(np.array(lp_cell["per_candidate"]["wm"], float), axis=1)
    uw = -np.min(np.array(lp_cell["per_candidate"]["uw"], float), axis=1)
    return wm, uw


def get(data, lp, cell, key):
    if key == "gumbel_est":
        return est_scores(lp[cell])
    return scores(data[cell][key], key)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--lprime", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--roc_eps", type=float, default=0.1)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    data, lp = json.load(open(a.scores)), json.load(open(a.lprime))
    cells = sorted([c for c in lp if c in data], key=lambda c: (EDIT_ORDER.index(c.split("|")[0]), float(c.split("|")[1])))
    eps_vals = sorted({float(c.split("|")[1]) for c in cells})
    n_est = len(lp[cells[0]]["offsets"])
    summ = {}
    for cell in cells:
        for key, *_ in ALL:
            if key != "gumbel_est" and key not in data[cell]:
                continue
            wm, uw = get(data, lp, cell, key)
            t = matched_threshold(uw, a.alpha)
            k = int(np.sum(wm > t)); lo, hi = wilson(k, len(wm))
            summ.setdefault(cell, {})[key] = {"completeness_matched": k / len(wm), "ci": [lo, hi],
                                              "fpr_matched": float(np.mean(uw > t)), "auc": auc(wm, uw), "n": len(wm)}
    json.dump({"alpha": a.alpha, "n_candidates": n_est, "offsets": lp[cells[0]]["offsets"], "cells": summ},
              open(out / "lprime_matched_summary.json", "w"), indent=1)

    # ---- completeness @ matched FPR and AUC vs edit rate (2x2)
    for metric, ylabel, fname in [("completeness_matched", f"Completeness @ FPR $\\leq$ {int(a.alpha * 100)}\\%", "fig_robust_completeness_matched_with_estL.pdf"),
                                  ("auc", "AUC", "fig_robust_auc_with_estL.pdf")]:
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.6), sharey=True)
        for ax, et in zip(axes.ravel(), EDIT_ORDER):
            for key, label, col, ls, mk in ALL:
                ys = [summ.get(f"{et}|{e}", {}).get(key, {}).get(metric) for e in eps_vals]
                if any(y is None for y in ys):
                    continue
                ax.plot(eps_vals, ys, color=col, ls=ls, marker=mk, ms=3.5, lw=1.3 if key == "gumbel_est" else 1.1, label=label)
            ax.set_title(EDIT_LABEL[et]); ax.set_xticks(eps_vals); ax.set_ylim(-0.02, 1.02)
        for ax in axes[1]:
            ax.set_xlabel("Edit rate $\\epsilon$")
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.12, 1, 1)); fig.savefig(out / fname); plt.close(fig)

    # ---- ROC curves: one panel per edit type at --roc_eps
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 5.4))
    for ax, et in zip(axes.ravel(), EDIT_ORDER):
        cell = f"{et}|{a.roc_eps}"
        if cell not in lp:
            continue
        for key, label, col, ls, mk in ALL:
            if key != "gumbel_est" and key not in data[cell]:
                continue
            wm, uw = get(data, lp, cell, key)
            pts = roc_points(wm, uw)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, lw=1.4 if key == "gumbel_est" else 1.0,
                    label=f"{label} (AUC {auc(wm, uw):.2f})")
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls=":")
        ax.axvline(a.alpha, color=INK2, lw=0.8, ls=(0, (4, 3)))
        ax.set_title(f"{EDIT_LABEL[et]}, $\\epsilon={a.roc_eps}$"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
        ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
        ax.legend(loc="lower right", fontsize=4.8)
    fig.tight_layout(pad=0.5); fig.savefig(out / "fig_robust_roc_with_estL_all_edits.pdf"); plt.close(fig)

    # ---- single-cell ROC (mixed edits, same cell as fig_robust_roc.pdf)
    cell = f"mixed|{a.roc_eps}"
    fig, ax = plt.subplots(figsize=(3.5, 3.1))
    for key, label, col, ls, mk in ALL:
        if key != "gumbel_est" and key not in data[cell]:
            continue
        wm, uw = get(data, lp, cell, key)
        pts = roc_points(wm, uw)
        ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, lw=1.4 if key == "gumbel_est" else 1.0,
                label=f"{label} (AUC {auc(wm, uw):.2f})")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls=":"); ax.axvline(a.alpha, color=INK2, lw=0.8, ls=(0, (4, 3)))
    ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    ax.set_title(f"{EDIT_LABEL['mixed']}, $\\epsilon={a.roc_eps}$"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
    ax.legend(loc="lower right", fontsize=5.0)
    fig.tight_layout(pad=0.4); fig.savefig(out / "fig_robust_roc_with_estL.pdf"); plt.close(fig)

    # ---- LaTeX table: completeness at matched FPR including the estimated-L' detector
    cols = [k for k, *_ in ALL]
    head = {k: lab for k, lab, *_ in ALL}
    lines = ["\\begin{table*}[t]", "\\centering",
             f"\\caption{{Completeness (\\%) at a matched false-positive rate of {int(a.alpha * 100)}\\% (threshold set on each "
             "method's own edited unwatermarked text). The estimated-$L'$ detector does not know the original length: it uses "
             f"{n_est} candidate values $L'\\in[L-k,L+k]$ and the minimum permutation $p$-value, with $k=90$.}}",
             "\\label{tab:robust_matched_estL}", "\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
             "Edit & $\\epsilon$ & " + " & ".join(head[c] for c in cols) + " \\\\", "\\midrule"]
    for et in EDIT_ORDER:
        for e in eps_vals:
            c = f"{et}|{e}"
            vals = [summ[c][k]["completeness_matched"] * 100 if k in summ.get(c, {}) else float("nan") for k in cols]
            best = max(v for v in vals if not math.isnan(v))
            cells_tex = [("\\textbf{%.0f}" if v == best else "%.0f") % v for v in vals]
            lines.append(f"{EDIT_LABEL[et] if e == eps_vals[0] else ''} & {e:.2f} & " + " & ".join(cells_tex) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}", "\\end{table*}"]
    (out / "table_robust_matched_with_estL.tex").write_text("\n".join(lines) + "\n")

    # console summary for the three Gumbel-max settings
    print("cell | known | blind | estimated (completeness@5%FPR, AUC)")
    for c in cells:
        r = summ[c]
        f = lambda k: f"{100*r[k]['completeness_matched']:3.0f}/{r[k]['auc']:.3f}"
        print(f"{c:10s} {f('gumbel_oracle')}  {f('gumbel_blind')}  {f('gumbel_est')}")


if __name__ == "__main__":
    main()
