# Stage 49 Protocol: higher learning rates for P3-best on Burgers (prespecified 2026-12-24, before any Stage 49 run)

## Purpose
Reviewer/supervisor request: "Test higher learning rates for the best P3 variant on Burgers."
In Stage 47A, P3-best on Burgers was variant **F1** (source's SOAP+MoQ reconstruction with inverse roots recomputed every
step). It selected the **largest** lr of its grid, 1e-2, while the tuning error was still falling (median rel-L2 0.372,
0.337, 0.291, 0.127 at 3e-4, 1e-3, 3e-3, 1e-2). On confirmation seeds 610-619 it had median 0.231 vs Adam 0.240
(5/10 wins, n.s.) and vs standard SOAP 0.017. The question: does the 47A conclusion change if the grid is extended upward?

## Fixed settings (identical to 47A Burgers)
- Code: `stage47_core.py` **unchanged** (copied from stage47/, read-only). Run keys are built exactly as in 47A.
- tanh MLP width 128, depth 4; 1024 collocation + 256 boundary points; K = 20; 5000 steps; w_c = 20.
- P3 = `P3_paper_soap_moq`, variant F1: damping λ = 0.3, β₂ = 0.95, `precondition_frequency = 1`, full Kronecker factors,
  μ = 0.85 (base), all other settings at the 47A base.
- Outcome: log10 rel-L2 on Burgers; failed / non-finite / exception runs count as rel-L2 = 10.

## Phases
1. **S_smoke**: one 30-step F1 run (seed 7, default lr). Must not raise an exception.
2. **T_tune** (seeds 600, 601, 602): F1 at lr ∈ {2e-2, 3e-2, 5e-2, 1e-1}. 12 runs.
3. **R_replay** (same seeds): F1 at lr 1e-2, identical configuration to the archived 47A tuning runs. 3 runs.
   This is a reproducibility check only: report IDENTICAL / DIFFERENT and the relative difference per seed. It does
   **not** enter the selection.
4. **Selection** (the Stage 40 rule used in 47A, `stage47_analysis.select_lr`): over the union of the **archived** 47A F1
   tuning runs (lr 3e-4, 1e-3, 3e-3, 1e-2) and the new T_tune runs: (i) maximise the number of finite runs; (ii) then
   minimise the median log10 error; (iii) remaining ties go to the smaller lr.
   - If the selected lr is 1e-2 → **decision D0**: "Higher learning rates do not improve P3-best on Burgers; the 47A
     confirmation result stands." No confirmation phase.
   - Otherwise → phase 5 runs automatically at the selected lr.
5. **V_confirm** (seeds 610-619, only if a new lr is selected): F1 at the selected lr. 10 runs. Paired by seed against
   the **archived** 47A Burgers V_confirm runs of Adam (lr 3e-4) and standard SOAP (lr 3e-3). Archived data are used
   read-only (`archived_47a_burgers.jsonl` = exact subset of `stage47/kaggle_results_47a/results.jsonl`).

## Statistics and decision rules (V_confirm)
Exact two-sided Wilcoxon signed-rank on paired log10 rel-L2 (n = 10), Holm over the **two** comparisons below.
Geometric-mean ratio < 1 means P3-best at the new lr has lower error.
- **Comparison 1: P3-best@new lr vs Adam.**
  - D1: Holm p < 0.05 and ratio < 1 → "P3-best at a higher lr is significantly better than Adam on Burgers" (the
    source claim is then reproduced on Burgers; paper text on RA2 must be updated).
  - D2: Holm p ≥ 0.05 → "not significantly different from Adam" (47A conclusion unchanged).
  - D3: Holm p < 0.05 and ratio > 1 → "significantly worse than Adam".
- **Comparison 2: P3-best@new lr vs standard SOAP.**
  - E1: Holm p < 0.05 and ratio > 1 → "still significantly worse than standard SOAP" (RA1 on Burgers holds).
  - E2: otherwise → RA1 on Burgers no longer holds; the paper's P3-vs-SOAP claim must be restricted for Burgers.
- Descriptive only (not in Holm): new lr vs archived 47A F1 at 1e-2 on the same seeds; tuning table per lr; list of every
  failed / diverged run (status NON_FINITE, LOSS_BLOWUP, EXCEPTION) per lr. Divergences at higher lr are reported, not removed.
- Note on selection bias: as in 47A, tuning on seeds 600-602 favours P3 (now best of 8 lrs); conservative for RA1,
  generous for the source claim.

## Dry run and code notes
- Local CPU dry run (30 steps, `local_dry_run.py`) passed for the whole pipeline before any GPU run. 30-step runs never beat
  the archived 5000-step 1e-2 runs, so the dry run exercises D0; `--force-confirm` (dry run only, not present in the
  notebook) replaces the plan with lr 5e-2 to exercise V_confirm and the paired analysis.
- The only deviation from the brief: the replay uses phase name `R_replay` (key differs from the archived key only in
  the phase prefix; the training seed depends on the seed only), so replays and new tuning runs never collide.

## Do not
Change seeds, learning rates, the variant, or rerun to "get better numbers". The notebook runs once.
