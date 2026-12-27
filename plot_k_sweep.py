#!/usr/bin/env python3
"""
k-sweep for the blind Gumbel-max DP detector (reviewer comment 2: "how are k and L' chosen?").

Inputs: the main scores file (contains gumbel_blind at --main_k and gumbel_oracle) plus one scores file per
extra k written with `run_robustness_matched.py --only_blind --blind_k K`.
Outputs: completeness at a matched FPR vs edit rate for each k (PDF), an AUC version, a LaTeX table, a JSON.

  python plot_k_sweep.py --main scores.json --main_k 90 --sweep 30=sweep30.json 60=sweep60.json 150=sweep150.json --out_dir figs_k
"""
import json
import math
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plot_robustness_matched import (matched_threshold, wilson, auc, EDIT_ORDER, EDIT_LABEL, INK, INK2)


def get(entry):
    return -np.array(entry["wm_p"], float), -np.array(entry["uw_p"], float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--main_k", type=int, default=90)
    ap.add_argument("--sweep", nargs="+", required=True, help="K=path pairs")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)

    main_data = json.load(open(a.main))
    runs = {a.main_k: {c: v["gumbel_blind"] for c, v in main_data.items() if "gumbel_blind" in v}}
    for pair in a.sweep:
        k, path = pair.split("=")
        d = json.load(open(path))
        runs[int(k)] = {c: v["gumbel_blind"] for c, v in d.items() if "gumbel_blind" in v}
    oracle = {c: v["gumbel_oracle"] for c, v in main_data.items() if "gumbel_oracle" in v}
    ks = sorted(runs)
    cells = sorted(main_data, key=lambda c: (EDIT_ORDER.index(c.split("|")[0]), float(c.split("|")[1])))
    eps_vals = sorted({float(c.split("|")[1]) for c in cells})

    def stat(entry):
        wm, uw = get(entry)
        t = matched_threshold(uw, a.alpha)
        k_hit = int(np.sum(wm > t))
        return {"completeness": k_hit / len(wm), "ci": wilson(k_hit, len(wm)), "fpr": float(np.mean(uw > t)),
                "auc": auc(wm, uw)}

    summary = {c: {**{f"k={k}": stat(runs[k][c]) for k in ks if c in runs[k]},
                   **({"oracle": stat(oracle[c])} if c in oracle else {})} for c in cells}
    json.dump({"alpha": a.alpha, "ks": ks, "cells": summary}, open(out / "k_sweep_summary.json", "w"), indent=1)

    cmap = plt.get_cmap("Blues")
    shades = {k: cmap(0.35 + 0.6 * i / max(1, len(ks) - 1)) for i, k in enumerate(ks)}
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "serif", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df", "grid.linewidth": 0.5,
                         "legend.frameon": False})
    for metric, ylabel, fname in [("completeness", f"Completeness @ FPR $\\leq$ {int(a.alpha * 100)}\\%", "fig_k_sweep_completeness.pdf"),
                                  ("auc", "AUC", "fig_k_sweep_auc.pdf")]:
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), sharey=True)
        for ax, et in zip(axes.ravel(), EDIT_ORDER):
            for k in ks:
                ys = [summary.get(f"{et}|{e}", {}).get(f"k={k}", {}).get(metric) for e in eps_vals]
                if any(y is None for y in ys):
                    continue
                ax.plot(eps_vals, ys, color=shades[k], marker="o", ms=3.2, lw=1.3, label=f"blind, $k={k}$")
            ys = [summary.get(f"{et}|{e}", {}).get("oracle", {}).get(metric) for e in eps_vals]
            if not any(y is None for y in ys):
                ax.plot(eps_vals, ys, color=INK, ls="--", marker="s", ms=3, lw=1.0, label="known $L'$, $k$")
            ax.set_title(EDIT_LABEL[et]); ax.set_xticks(eps_vals); ax.set_ylim(-0.02, 1.02)
        for ax in axes[1]:
            ax.set_xlabel("Edit rate $\\epsilon$")
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=len(ks) + 1, bbox_to_anchor=(0.5, -0.01), fontsize=7)
        fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(out / fname); plt.close(fig)

    cols = [f"k={k}" for k in ks] + ["oracle"]
    lines = ["\\begin{table}[t]", "\\centering",
             f"\\caption{{Completeness (\\%) of the Gumbel-max DP detector at a matched {int(a.alpha * 100)}\\% false-positive rate "
             "for different fixed edit budgets $k$ (with $L'=300$), versus knowing the true $L'$ and $k$.}",
             "\\label{tab:k_sweep}", "\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
             "Edit & $\\epsilon$ & " + " & ".join([f"$k={k}$" for k in ks] + ["known"]) + " \\\\", "\\midrule"]
    for et in EDIT_ORDER:
        for e in eps_vals:
            c = f"{et}|{e}"
            if c not in summary:
                continue
            vals = [summary[c][col]["completeness"] * 100 if col in summary[c] else float("nan") for col in cols]
            lines.append(f"{EDIT_LABEL[et] if e == eps_vals[0] else ''} & {e:.2f} & " + " & ".join("%.0f" % v for v in vals) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}", "\\end{table}"]
    (out / "table_k_sweep.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
