# Review-response materials (generated 2026-11)

All figures are PDF (IEEE-safe fonts); tables are LaTeX; `*_summary.json` hold the numbers (incl. Wilson CIs).

## comment1_false_positive_rate
- fig_score_vs_length.pdf   null / watermarked normalized score vs detection length L, with fixed tau and tau*(L)
- fig_fpr_by_length.pdf     FPR per length bucket (Wilson 95% CI): fixed tau=1.19 vs tau*(L)
- fig_key_resampling.pdf    null FPR over 50 independent keys (fixed vs adaptive threshold)  -> "random vs fixed key / repeated evaluations"
- threshold_fpr_summary.json, threshold_fpr_table_rows.tex
- NOTE: this analysis was run on the 1409-text seed43 files (2000_tau_abl_seed43 / 2000_no_seed43), not the first 1000 prompts;
  the Table IV numbers in the paper use the first 1000 prompts.

## comment2_robustness
- table_robust_matched.tex / fig_robust_completeness_matched.pdf / fig_robust_auc.pdf / fig_robust_roc.pdf
    matched-FPR (5%) comparison of Gumbel-max (known L',k and blind L'=300,k=90) vs the baselines
- *_with_estL.* (NEW)  same plus the estimated-L' detector (5 candidates L'=L+off, off in [-k,k], min-p; k=90):
    table_robust_matched_with_estL.tex, fig_robust_completeness_matched_with_estL.pdf, fig_robust_auc_with_estL.pdf,
    fig_robust_roc_with_estL.pdf (mixed, eps=0.1), fig_robust_roc_with_estL_all_edits.pdf (all four edit types, eps=0.1)
- lprime_matched_summary.json, lprime_estimated_L_raw_pvalues.json
- table_k_sweep.tex / fig_k_sweep_*.pdf / k_sweep_summary.json   edit-budget sweep k in {30,60,90,150}
- CAVEAT: in this corpus the Gumbel-max sampler blocks the end token, so every watermarked text is 300 tokens before editing;
  the "blind" detector's L'=300 is therefore the true L' for every text.

## comment4_cost_and_step_subsets
- table_detection_cost.tex, detection_cost.json   runtime/memory (incl. calibration), single-thread CPU
- null_reuse.json                                 cached-null reuse check (FPR 4.0% vs 4.7% exact)
- table_step_ablation.tex, fig_step_ablation.pdf, step_ablation_summary.json   watermarked-step subsets (200 prompts)

## Scripts (repo root)
analyze_threshold_fpr.py, gen_robustness_corpora.py, run_robustness_matched.py, plot_robustness_matched.py, plot_k_sweep.py,
run_Lprime_estimates.py, plot_Lprime_roc.py, bench_detection_cost.py, analyze_step_ablation.py, run_gumbel_final.py
