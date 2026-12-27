"""
Length-adaptive threshold analysis for the Gumbel-max watermark (reviewer comment 1).

Produces (in --out_dir):
  fig_score_vs_length.pdf   null/watermarked normalized score vs detection length L,
                            with the fixed tau=1.19 line and the tau*(L) curve (Corollary 1)
  fig_fpr_by_length.pdf     FPR per length bucket (Wilson 95% CI): fixed vs adaptive threshold
  fig_key_resampling.pdf    null FPR over independent keys (re-scored unwatermarked text)
  threshold_fpr_summary.json / .tex   numbers + LaTeX table rows for the paper

Stored scores (watermark_metrics.length / normalized_score) are used for everything except
the key-resampling experiment: token ids are not saved, so unwatermarked text is re-tokenized
and re-scored under other keys. Unwatermarked text is a valid null under any key, so exact
token ids do not matter for that experiment.

Run (llada env, GPU only needed for the key-resampling RNG):
  python analyze_threshold_fpr.py --device cuda:3
"""
import argparse
import json
import math
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, INK, INK2, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#e4e3df"
TAU_FIXED = 1.19
BUCKETS = [(1, 49), (50, 99), (100, 199), (200, 298), (299, 300)]

plt.rcParams.update({
    "pdf.fonttype": 42, "ps.fonttype": 42,  # embedded TrueType (IEEE-safe, no Type 3)
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "legend.frameon": False,
})


def tau_star(L, alpha=0.01):
    """Corollary 1: root tau>1 of tau - 1 - ln(tau) = ln(1/alpha)/L (== -W_{-1}(...))."""
    c = math.log(1.0 / alpha) / L
    lo, hi = 1.0, 60.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if mid - 1 - math.log(mid) < c:
            lo = mid
        else:
            hi = mid
    return hi


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load_stored(path):
    res = json.load(open(path))["results"]
    out = [(r["watermark_metrics"]["length"], r["watermark_metrics"]["normalized_score"], r)
           for r in res if r["watermark_metrics"]["length"] > 0]
    return out


def rate(flags):
    k, n = int(np.sum(flags)), len(flags)
    lo, hi = wilson(k, n)
    return {"k": k, "n": n, "rate": k / n if n else float("nan"), "lo": lo, "hi": hi}


def key_resampling(null_rows, device, n_keys, key_stride):
    """Re-score unwatermarked text under n_keys independent keys. Returns per-key (L, score)."""
    import torch
    from transformers import AutoTokenizer
    from generate import get_special_token_ids

    tok = AutoTokenizer.from_pretrained("GSAI-ML/LLaDA-8B-Instruct", trust_remote_code=True)
    special = set(get_special_token_ids(tok))
    pos_l, tok_l, idx_l, lens = [], [], [], []
    for i, (_, _, r) in enumerate(null_rows):
        p = tok(r["prompt"], add_special_tokens=False)["input_ids"]
        g = tok(r["generated_text"], add_special_tokens=False)["input_ids"]
        n_ok = 0
        for j, t in enumerate(g):
            if t in special:
                continue
            pos_l.append(len(p) + j); tok_l.append(t); idx_l.append(i); n_ok += 1
        lens.append(n_ok)
    pos = np.array(pos_l); tk = np.array(tok_l); ix = np.array(idx_l); lens = np.array(lens)
    order = np.argsort(pos, kind="stable")
    pos, tk, ix = pos[order], tk[order], ix[order]
    uniq, starts = np.unique(pos, return_index=True)
    ends = list(starts[1:]) + [len(pos)]
    tk_t = torch.tensor(tk, device=device)
    V = 126464
    all_scores = []
    for k in range(n_keys):
        seed = 42 + key_stride * k
        vals = torch.empty(len(pos), device=device)
        for u, s, e in zip(uniq, starts, ends):
            g = torch.Generator(device=device)
            g.manual_seed(int(seed + u))
            r = torch.clamp(torch.rand(V, generator=g, device=device), 1e-8, 1 - 1e-8)
            vals[s:e] = -torch.log(1.0 - r[tk_t[s:e]])
        sums = np.bincount(ix, weights=vals.cpu().numpy(), minlength=len(null_rows))
        all_scores.append(sums / np.maximum(lens, 1))
        print(f"  key {k + 1}/{n_keys} done", flush=True)
    return lens, np.array(all_scores)


def main():
    ap = argparse.ArgumentParser()
    d = "water-bench-results/json-outputs/"
    ap.add_argument("--null_file", default=d + "2000_no_seed43.json")
    ap.add_argument("--wm_file", default=d + "2000_tau_abl_seed43.json")
    ap.add_argument("--out_dir", default="water-bench-results/graphs/threshold_fpr")
    ap.add_argument("--alpha", type=float, default=0.01)
    ap.add_argument("--n_keys", type=int, default=50)
    ap.add_argument("--key_stride", type=int, default=10000,
                    help="seeds are 42+stride*k so per-position seed ranges never overlap")
    ap.add_argument("--device", default="cuda:3")
    ap.add_argument("--skip_keys", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    null_rows, wm_rows = load_stored(a.null_file), load_stored(a.wm_file)
    NL = np.array([r[0] for r in null_rows]); NS = np.array([r[1] for r in null_rows])
    WL = np.array([r[0] for r in wm_rows]); WS = np.array([r[1] for r in wm_rows])
    thr = lambda L: np.array([tau_star(int(x), a.alpha) for x in L])
    summary = {"alpha": a.alpha, "null_file": a.null_file, "wm_file": a.wm_file,
               "n_null": len(NL), "n_wm": len(WL),
               "null_len_mean": float(NL.mean()), "wm_len_mean": float(WL.mean())}

    # ---- overall + per-bucket, fixed vs adaptive
    ov = {"fixed": {"fpr": rate(NS > TAU_FIXED), "completeness": rate(WS > TAU_FIXED)},
          "adaptive": {"fpr": rate(NS > thr(NL)), "completeness": rate(WS > thr(WL))}}
    summary["overall"] = ov
    bk = []
    for lo, hi in BUCKETS:
        m = (NL >= lo) & (NL <= hi)
        mw = (WL >= lo) & (WL <= hi)
        bk.append({"bucket": f"{lo}" if lo == hi else f"{lo}-{hi}", "n_null": int(m.sum()),
                   "fixed": rate(NS[m] > TAU_FIXED) if m.any() else None,
                   "adaptive": rate(NS[m] > thr(NL[m])) if m.any() else None,
                   "n_wm": int(mw.sum()),
                   "wm_fixed": rate(WS[mw] > TAU_FIXED) if mw.any() else None,
                   "wm_adaptive": rate(WS[mw] > thr(WL[mw])) if mw.any() else None})
    summary["buckets"] = bk

    # ---- Fig A: score vs length
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    Lg = np.arange(10, 301)
    ax.scatter(NL, NS, s=3, color=BLUE, alpha=0.35, linewidths=0, rasterized=True)
    ax.scatter(WL, WS, s=3, color=ORANGE, alpha=0.35, linewidths=0, rasterized=True)
    ax.plot(Lg, [tau_star(int(x), a.alpha) for x in Lg], color=INK, lw=1.4)
    ax.axhline(TAU_FIXED, color=INK2, lw=1.0, ls=(0, (4, 3)))
    ax.set_xlim(0, 305); ax.set_ylim(0.3, 3.2)
    ax.set_xlabel("Detection length $L$ (tokens)"); ax.set_ylabel("Normalized score $\\Gamma/L$")
    ax.text(150, 0.62, "Unwatermarked", color=INK, ha="center", fontsize=7)
    ax.text(150, 2.45, "Watermarked", color=INK, ha="center", fontsize=7)
    ax.plot([], [], color=INK, lw=1.4, label=f"$\\tau^*(L)$, $\\alpha={a.alpha}$")
    ax.plot([], [], color=INK2, lw=1.0, ls=(0, (4, 3)), label=f"fixed $\\tau={TAU_FIXED}$")
    ax.scatter([], [], s=10, color=BLUE, label="Unwatermarked"); ax.scatter([], [], s=10, color=ORANGE, label="Watermarked")
    ax.legend(loc="upper right", ncol=2, handletextpad=0.4, columnspacing=1.0, fontsize=6.5)
    fig.tight_layout(pad=0.4); fig.savefig(f"{a.out_dir}/fig_score_vs_length.pdf", dpi=300); plt.close(fig)

    # ---- Fig B: FPR by length bucket
    fig, ax = plt.subplots(figsize=(3.5, 2.4))
    xs = np.arange(len(bk)); w = 0.38
    for off, key, col, lab in [(-w / 2, "fixed", BLUE, f"fixed $\\tau={TAU_FIXED}$"),
                               (w / 2, "adaptive", ORANGE, "adaptive $\\tau^*(L)$")]:
        vals = [100 * b[key]["rate"] if b[key] else 0 for b in bk]
        err = [[100 * (b[key]["rate"] - b[key]["lo"]) if b[key] else 0 for b in bk],
               [100 * (b[key]["hi"] - b[key]["rate"]) if b[key] else 0 for b in bk]]
        ax.bar(xs + off, vals, w, color=col, label=lab, linewidth=0)
        ax.errorbar(xs + off, vals, yerr=err, fmt="none", ecolor=INK2, elinewidth=0.7, capsize=1.5)
    ax.axhline(100 * a.alpha, color=INK, lw=0.9, ls=(0, (4, 3)))
    ax.text(len(bk) - 0.55, 100 * a.alpha + 0.4, f"target $\\alpha={100 * a.alpha:.0f}\\%$", ha="right", fontsize=6.5)
    ax.set_xticks(xs); ax.set_xticklabels([f"{b['bucket']}\n($n$={b['n_null']})" for b in bk])
    ax.set_xlabel("Detection length $L$ (tokens)"); ax.set_ylabel("False-positive rate (%)")
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.92)); ax.grid(axis="x", visible=False)
    fig.tight_layout(pad=0.4); fig.savefig(f"{a.out_dir}/fig_fpr_by_length.pdf"); plt.close(fig)

    # ---- Fig C: key resampling
    if not a.skip_keys:
        lens, S = key_resampling(null_rows, a.device, a.n_keys, a.key_stride)
        thr_k = thr(lens)
        fx = 100 * (S > TAU_FIXED).mean(axis=1)
        ad = 100 * (S > thr_k[None, :]).mean(axis=1)
        pooled_ad = rate((S > thr_k[None, :]).ravel()); pooled_fx = rate((S > TAU_FIXED).ravel())
        summary["key_resampling"] = {
            "n_keys": a.n_keys, "key_stride": a.key_stride, "n_prompts": int(len(lens)),
            "fixed_fpr_pct_per_key": fx.tolist(), "adaptive_fpr_pct_per_key": ad.tolist(),
            "fixed_mean": float(fx.mean()), "fixed_sd": float(fx.std(ddof=1)), "fixed_max": float(fx.max()),
            "adaptive_mean": float(ad.mean()), "adaptive_sd": float(ad.std(ddof=1)), "adaptive_max": float(ad.max()),
            "pooled_fixed": pooled_fx, "pooled_adaptive": pooled_ad,
            "stored_key42_fixed_pct": 100 * ov["fixed"]["fpr"]["rate"],
            "stored_key42_adaptive_pct": 100 * ov["adaptive"]["fpr"]["rate"]}
        fig, ax = plt.subplots(figsize=(3.5, 2.2))
        rng = np.random.default_rng(0)
        for xc, vals, col in [(0, fx, BLUE), (1, ad, ORANGE)]:
            ax.scatter(xc + rng.uniform(-0.12, 0.12, len(vals)), vals, s=9, color=col, alpha=0.8,
                       edgecolors="white", linewidths=0.4, zorder=3)
            ax.hlines(vals.mean(), xc - 0.25, xc + 0.25, color=INK, lw=1.4, zorder=4)
        ax.axhline(100 * a.alpha, color=INK, lw=0.9, ls=(0, (4, 3)))
        ax.text(1.42, 100 * a.alpha + 0.1, f"$\\alpha={100 * a.alpha:.0f}\\%$", ha="right", fontsize=6.5)
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"fixed $\\tau={TAU_FIXED}$", "adaptive $\\tau^*(L)$"])
        ax.set_xlim(-0.5, 1.5); ax.set_ylim(bottom=0)
        ax.set_ylabel("FPR (%)"); ax.grid(axis="x", visible=False)
        fig.tight_layout(pad=0.4); fig.subplots_adjust(left=0.17); fig.savefig(f"{a.out_dir}/fig_key_resampling.pdf"); plt.close(fig)

    # ---- numbers + LaTeX rows
    json.dump(summary, open(f"{a.out_dir}/threshold_fpr_summary.json", "w"), indent=1)
    pc = lambda r: f"{100 * r['rate']:.1f}\\% [{100 * r['lo']:.1f}, {100 * r['hi']:.1f}]"
    tex = ["% Method & Soundness (1-FPR) [95% CI] & Completeness [95% CI]"]
    for name, k in [(f"Gumbel-max, fixed $\\tau={TAU_FIXED}$", "fixed"), ("Gumbel-max, adaptive $\\tau^*(L)$", "adaptive")]:
        s = ov[k]["fpr"]; c = ov[k]["completeness"]
        sr = {"rate": 1 - s["rate"], "lo": 1 - s["hi"], "hi": 1 - s["lo"]}
        tex.append(f"{name} & {pc(sr)} & {pc(c)} \\\\")
    open(f"{a.out_dir}/threshold_fpr_table_rows.tex", "w").write("\n".join(tex) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "buckets"}, indent=1, default=str)[:3500])
    for b in bk:
        print(b["bucket"], b["n_null"], "fixed", b["fixed"] and round(100 * b["fixed"]["rate"], 2),
              "adaptive", b["adaptive"] and round(100 * b["adaptive"]["rate"], 2), "| wm n", b["n_wm"])


if __name__ == "__main__":
    main()
