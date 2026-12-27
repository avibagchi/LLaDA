#!/usr/bin/env python3
"""
Stage 3: matched-FPR robustness analysis and paper-ready figures (reviewer comment 2).

Reads the scores written by run_robustness_matched.py and reports, per edit type / edit rate / method:
  * completeness at a MATCHED false-positive rate (threshold chosen on each method's own edited-null
    scores so that FPR <= alpha), with Wilson 95% CIs
  * AUC (threshold-free, ties count 1/2)
  * completeness / empirical FPR at each method's ORIGINAL operating point (z>4; Gumbel p<0.05)
Writes PDFs + a LaTeX table + a JSON summary into --out_dir.
"""
import json
import math
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

EDIT_LABEL = {"del": "Deletion", "ins": "Insertion", "sub": "Substitution", "mixed": "Mixed"}
EDIT_ORDER = ["del", "ins", "sub", "mixed"]
# (key, label, colour, linestyle, marker)
METHODS = [
    ("gumbel_blind", "Gumbel-max (blind $L'$, $k$)", "#2a78d6", "--", "o"),
    ("gumbel_oracle", "Gumbel-max (known $L'$, $k$)", "#2a78d6", "-", "o"),
    ("cdmark", "CDMArk", "#eb6834", "-", "s"),
    ("dmark", "DMark", "#1baf7a", "-", "^"),
    ("lrdwm", "LR-DWM", "#e87ba4", "-", "D"),
    ("gloaguen", "Gloaguen", "#6250d6", "-", "v"),
]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.family": "serif", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.5, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False,
})


def scores(entry, key):
    """Return (wm, uw) arrays where larger = more watermark-like."""
    if key.startswith("gumbel"):
        return -np.array(entry["wm_p"], float), -np.array(entry["uw_p"], float)
    return np.array(entry["wm"], float), np.array(entry["uw"], float)


def matched_threshold(null, alpha):
    """Smallest t such that frac(null > t) <= alpha (strict '>' so ties never exceed alpha)."""
    cand = np.concatenate([[-np.inf], np.sort(np.unique(null))])
    for t in cand:
        if np.mean(null > t) <= alpha:
            return t
    return np.inf


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def auc(wm, uw):
    wm, uw = np.nan_to_num(wm, nan=-np.inf), np.nan_to_num(uw, nan=-np.inf)
    gt = (wm[:, None] > uw[None, :]).mean()
    eq = (wm[:, None] == uw[None, :]).mean()
    return float(gt + 0.5 * eq)


def roc_points(wm, uw):
    ts = np.concatenate([[np.inf], np.sort(np.unique(np.concatenate([wm, uw])))[::-1], [-np.inf]])
    return [(np.mean(uw > t), np.mean(wm > t)) for t in ts]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--roc_cell", default="mixed|0.1")
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    data = json.load(open(a.scores))
    cells = sorted(data.keys(), key=lambda c: (EDIT_ORDER.index(c.split("|")[0]), float(c.split("|")[1])))
    eps_vals = sorted({float(c.split("|")[1]) for c in cells})
    summary = {}
    for cell in cells:
        for key, *_ in METHODS:
            if key not in data[cell]:
                continue
            wm, uw = scores(data[cell][key], key)
            n_wm, n_uw = len(wm), len(uw)
            t = matched_threshold(uw, a.alpha)
            k = int(np.sum(wm > t))
            lo, hi = wilson(k, n_wm)
            if key.startswith("gumbel"):
                orig_t = -0.05  # p < 0.05  <=>  -p > -0.05
                orig_c, orig_f = float(np.mean(wm > orig_t)), float(np.mean(uw > orig_t))
            else:
                orig_c, orig_f = float(np.mean(wm > 4.0)), float(np.mean(uw > 4.0))
            summary.setdefault(cell, {})[key] = {
                "completeness_matched": k / n_wm, "ci": [lo, hi], "fpr_matched": float(np.mean(uw > t)),
                "auc": auc(wm, uw), "completeness_orig": orig_c, "fpr_orig": orig_f, "n": n_wm}
    json.dump({"alpha": a.alpha, "cells": summary}, open(out / "robustness_matched_summary.json", "w"), indent=1)

    # ---------- Fig: completeness at matched FPR and AUC vs edit rate (2x2 panels)
    for metric, ylabel, fname in [("completeness_matched", f"Completeness @ FPR $\\leq$ {int(a.alpha * 100)}\\%", "fig_robust_completeness_matched.pdf"),
                                  ("auc", "AUC", "fig_robust_auc.pdf")]:
        fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), sharey=True)
        for ax, et in zip(axes.ravel(), EDIT_ORDER):
            for key, label, col, ls, mk in METHODS:
                ys = [summary.get(f"{et}|{e}", {}).get(key, {}).get(metric) for e in eps_vals]
                if any(y is None for y in ys):
                    continue
                ax.plot(eps_vals, ys, color=col, ls=ls, marker=mk, ms=3.5, lw=1.2, label=label)
            ax.set_title(EDIT_LABEL[et]); ax.set_xticks(eps_vals)
            ax.set_ylim(-0.02, 1.02)
        for ax in axes[1]:
            ax.set_xlabel("Edit rate $\\epsilon$")
        for ax in axes[:, 0]:
            ax.set_ylabel(ylabel)
        h, l = axes[0, 0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(out / fname); plt.close(fig)

    # ---------- Fig: ROC curves in one cell
    et, ep = a.roc_cell.split("|")
    if a.roc_cell in data:
        fig, ax = plt.subplots(figsize=(3.5, 3.0))
        for key, label, col, ls, mk in METHODS:
            if key not in data[a.roc_cell]:
                continue
            wm, uw = scores(data[a.roc_cell][key], key)
            pts = roc_points(wm, uw)
            ax.plot([p[0] for p in pts], [p[1] for p in pts], color=col, ls=ls, lw=1.2,
                    label=f"{label} (AUC {auc(wm, uw):.2f})")
        ax.plot([0, 1], [0, 1], color=INK2, lw=0.7, ls=":")
        ax.axvline(a.alpha, color=INK2, lw=0.8, ls=(0, (4, 3)))
        ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
        ax.set_title(f"{EDIT_LABEL[et]}, $\\epsilon={ep}$"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
        ax.legend(loc="lower right", fontsize=5.5)
        fig.tight_layout(pad=0.4); fig.savefig(out / "fig_robust_roc.pdf"); plt.close(fig)

    # ---------- LaTeX table: completeness at matched FPR (+ original operating point FPR in a note)
    cols = [k for k, *_ in METHODS if any(k in summary[c] for c in summary)]
    head = {k: lab for k, lab, *_ in METHODS}
    lines = ["\\begin{table*}[t]", "\\centering",
             f"\\caption{{Completeness (\\%) at a matched false-positive rate of {int(a.alpha * 100)}\\%: each method's threshold is "
             "set on its own edited unwatermarked text, so all methods are compared at the same operating point. "
             "Wilson 95\\% intervals are in the supplementary JSON.}",
             "\\label{tab:robust_matched}", "\\begin{tabular}{ll" + "c" * len(cols) + "}", "\\toprule",
             "Edit & $\\epsilon$ & " + " & ".join(head[c] for c in cols) + " \\\\", "\\midrule"]
    for et in EDIT_ORDER:
        for e in eps_vals:
            c = f"{et}|{e}"
            if c not in summary:
                continue
            vals = [summary[c][k]["completeness_matched"] * 100 if k in summary[c] else float("nan") for k in cols]
            best = max(v for v in vals if not math.isnan(v))
            cells_tex = [("\\textbf{%.0f}" if v == best else "%.0f") % v for v in vals]
            lines.append(f"{EDIT_LABEL[et] if e == eps_vals[0] else ''} & {e:.2f} & " + " & ".join(cells_tex) + " \\\\")
        lines.append("\\midrule")
    lines[-1] = "\\bottomrule"
    lines += ["\\end{tabular}", "\\end{table*}"]
    (out / "table_robust_matched.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
