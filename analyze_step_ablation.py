#!/usr/bin/env python3
"""
Final step vs subset of steps vs all steps (reviewer comment 4): detection and generation quality.
Every block has 25 diffusion steps and exactly one token is committed per step, so the fraction of tokens
committed under an active watermark is |S_W| / 25. Reads wm_<tag>_<n>.json (one per step set) and the
unwatermarked reference null_<null_tag>_<n>.json written by run_gumbel_final.py.
  python analyze_step_ablation.py --dir <steps dir> --n 200 --out_dir <figs>
"""
import json, math, argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONFIGS = [("last1", "last step only", 1), ("last5", "last 5 steps", 5), ("first5", "first 5 steps", 5),
           ("first12", "first 12 steps", 12), ("first20", "first 20 steps", 20), ("all25", "all 25 steps", 25)]
BLOCK_STEPS = 25
INK, INK2, BLUE, ORANGE = "#0b0b0b", "#52514e", "#2a78d6", "#eb6834"


def tau_star(L, alpha=0.01):
    c = math.log(1 / alpha) / L
    lo, hi = 1.0, 60.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if mid - 1 - math.log(mid) < c: lo = mid
        else: hi = mid
    return hi


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load(path):
    res = [r for r in json.load(open(path))["results"] if r["watermark_metrics"]["length"] > 0]
    return (np.array([r["watermark_metrics"]["length"] for r in res]),
            np.array([r["watermark_metrics"]["normalized_score"] for r in res]),
            np.array([r["perplexity"] for r in res if r["perplexity"] is not None]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--null_tag", default="steps_null"); ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()
    d, out = Path(a.dir), Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    nL, nS, nP = load(d / f"null_{a.null_tag}_{a.n}.json")
    rules = {"fixed 1.19": lambda L: 1.19, "adaptive a=.01": lambda L: tau_star(L, .01),
             "adaptive a=.05": lambda L: tau_star(L, .05)}
    null_fpr = {k: float(np.mean([s > f(l) for l, s in zip(nL, nS)])) for k, f in rules.items()}
    summary = {"n_null": len(nL), "null_fpr": null_fpr, "null_ppl_median": float(np.median(nP)),
               "null_ppl_mean": float(nP.mean()), "configs": {}}
    rows = []
    for tag, label, n_steps in CONFIGS:
        p = d / f"wm_{tag}_{a.n}.json"
        if not p.exists(): continue
        L, S, P = load(p)
        e = {"label": label, "steps_watermarked": n_steps, "frac_tokens_watermarked": n_steps / BLOCK_STEPS,
             "n": len(L), "mean_len": float(L.mean()), "mean_norm_score": float(S.mean()),
             "ppl_median": float(np.median(P)), "ppl_mean": float(P.mean())}
        for rk, f in rules.items():
            k = int(sum(s > f(l) for l, s in zip(L, S)))
            e[f"completeness[{rk}]"] = k / len(L); e[f"ci[{rk}]"] = wilson(k, len(L))
        summary["configs"][tag] = e; rows.append(e)
    json.dump(summary, open(out / "step_ablation_summary.json", "w"), indent=1)

    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "serif", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.grid": True, "grid.color": "#e4e3df",
                         "grid.linewidth": 0.5, "legend.frameon": False})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    xs = [r["frac_tokens_watermarked"] for r in rows]; key = "adaptive a=.01"
    ys = [100 * r[f"completeness[{key}]"] for r in rows]
    err = np.array([[100 * (r[f"completeness[{key}]"] - r[f"ci[{key}]"][0]),
                     100 * (r[f"ci[{key}]"][1] - r[f"completeness[{key}]"])] for r in rows]).T
    ax = axes[0]
    ax.errorbar(xs, ys, yerr=err, fmt="o", color=BLUE, ecolor=INK2, elinewidth=0.8, capsize=2, ms=4)
    for r, x, y in zip(rows, xs, ys):
        ax.annotate(r["label"].replace(" steps", "").replace(" step only", ""), (x, y), textcoords="offset points",
                    xytext=(4, -9), fontsize=6.5, color=INK2)
    ax.set_xlabel("Fraction of tokens committed under the watermark"); ax.set_ylabel("Completeness (%)")
    ax.set_ylim(-3, 103); ax.set_xlim(-0.03, 1.05)
    ax = axes[1]
    ax.plot(xs, [r["ppl_median"] for r in rows], "o", color=ORANGE, ms=4)
    ax.axhline(summary["null_ppl_median"], color=INK, ls="--", lw=0.9)
    ax.text(0.02, summary["null_ppl_median"], " unwatermarked", va="bottom", fontsize=6.5)
    ax.set_xlabel("Fraction of tokens committed under the watermark"); ax.set_ylabel("Median GPT-2 perplexity")
    ax.set_xlim(-0.03, 1.05)
    fig.tight_layout(); fig.savefig(out / "fig_step_ablation.pdf"); plt.close(fig)

    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Watermarking only the last diffusion step of each block, a subset of steps, or all steps. "
             "Each block has 25 steps and commits one token per step, so the watermarked fraction is $|S_W|/25$. "
             "Completeness uses the length-adaptive threshold ($\\alpha=0.01$); the false-positive rate on "
             f"unwatermarked text is {100 * null_fpr['adaptive a=.01']:.1f}\\%.}}",
             "\\label{tab:step_ablation}", "\\begin{tabular}{lcccc}", "\\toprule",
             "Steps watermarked & Frac. tokens & Completeness [95\\% CI] & Mean score & Median PPL \\\\", "\\midrule"]
    for r in rows:
        c, (lo, hi) = r[f"completeness[{key}]"], r[f"ci[{key}]"]
        lines.append(f"{r['label']} & {r['frac_tokens_watermarked']:.2f} & {100*c:.1f}\\% [{100*lo:.1f}, {100*hi:.1f}] & "
                     f"{r['mean_norm_score']:.3f} & {r['ppl_median']:.1f} \\\\")
    lines += ["\\midrule", f"Unwatermarked & -- & {100*null_fpr['adaptive a=.01']:.1f}\\% (FPR) & {nS.mean():.3f} & {summary['null_ppl_median']:.1f} \\\\",
              "\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (out / "table_step_ablation.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
