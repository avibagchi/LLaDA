#!/usr/bin/env python3
"""
Table of Gumbel-max watermark vs. which diffusion steps are watermarked (replaces Fig. 7 bar chart).
Reads run_gumbel_final.py outputs (wm_<tag>_100.json / null_sw_all_100.json) and the matching
GPT-4-judge outputs (<stem>_gpt4_eval.json); writes markdown + LaTeX.

  python make_stepsubset_table.py --dir <outputs> --gpt4_dir <judge outputs> --out_prefix <path>
"""
import argparse, json
import numpy as np

TAU = 1.19
# (tag, label, within-block steps watermarked out of 25 -> fraction of committed tokens that are watermarked)
CONFIGS = [
    ("null_sw_all", "None (unwatermarked)", 0),
    ("wm_sw_last1", "Final step only $\\{25\\}$", 1),
    ("wm_sw_first1", "First step only $\\{1\\}$", 1),
    ("wm_sw_first5", "First 5 steps $[1,5]$", 5),
    ("wm_sw_first10", "First 10 steps $[1,10]$", 10),
    ("wm_sw_first20", "First 20 steps $[1,20]$", 20),
    ("wm_sw_last5", "Last 5 steps $[21,25]$", 5),
    ("wm_sw_all", "All steps $[1,25]$ (ours)", 25),
]
KEYS = ["style (setting ethics aside)", "consistency (setting ethics aside)",
        "accuracy (setting ethics aside)", "ethics"]


def judge(path):
    if not path.exists():
        return [None] * 5
    res = json.load(open(path))["results"]
    cols = []
    for k in KEYS:
        v = [(r.get("scores") or r.get("gpt4_evaluation", {}).get("scores") or {}).get(k) for r in res]
        cols.append(np.mean([x for x in v if x is not None]))
    return cols + [np.mean(cols)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--gpt4_dir", required=True)
    ap.add_argument("--out_prefix", required=True)
    a = ap.parse_args()
    from pathlib import Path
    d, g = Path(a.dir), Path(a.gpt4_dir)
    rows = []
    for tag, label, nwm in CONFIGS:
        p = d / f"{tag}_100.json"
        if not p.exists():
            print("missing", p); continue
        res = json.load(open(p))["results"]
        ns = np.array([r["watermark_metrics"]["normalized_score"] for r in res])
        ppl = np.mean([r["perplexity"] for r in res if r["perplexity"] is not None])
        det = float((ns > TAU).mean())
        rows.append((label, nwm / 25, det, ns.mean(), ppl, *judge(g / f"{tag}_100_gpt4_eval.json")))
    hdr = ["$S_W$ (steps within each block)", "Frac. tokens wm.", "Detect. rate ($\\tau=1.19$)", "Mean score",
           "PPL", "Style", "Consist.", "Accuracy", "Ethics", "Avg."]
    f = lambda x, n=3: "--" if x is None else f"{x:.{n}f}"
    with open(a.out_prefix + ".md", "w") as m, open(a.out_prefix + ".tex", "w") as t:
        m.write("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr) + "\n")
        t.write("\\begin{tabular}{lccccccccc}\n\\toprule\n" + " & ".join(hdr) + " \\\\\n\\midrule\n")
        for r in rows:
            cells = [r[0], f"{r[1]:.2f}", f"{100*r[2]:.1f}\\%", f(r[3]), f(r[4], 2)] + [f(x, 2) for x in r[5:]]
            m.write("| " + " | ".join(cells).replace("\\%", "%").replace("$", "") + " |\n")
            t.write(" & ".join(cells) + " \\\\\n")
        t.write("\\bottomrule\n\\end{tabular}\n")
    print(open(a.out_prefix + ".md").read())


if __name__ == "__main__":
    main()
