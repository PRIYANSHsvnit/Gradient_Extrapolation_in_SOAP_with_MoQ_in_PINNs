# Stage 50 | 2026-12-25 | Prespecified follow-up

Selected from known Stage 42 outcomes. These seeds are reused, so this diagnoses selected effects and provides no independent replication. Freeze before building or running. Two sessions each keep all arms together. Each tuple gives PDE, extrapolation coefficient, learning rate.

A. Helmholtz (.25,.01), Helmholtz (.5,.003), Kovasznay (.25,.001)
B. Allen-Cahn (.85,.01), Allen-Cahn (.85,.001), Poisson (.25,.0003)

Each uses seeds 400 through 409, 5000 steps, K=20, width 128 MLP, constraint weight 20, betas .95 and refresh 10. Use Stage 49's archived Stage 47 core and its warm start. Let x=(1+mu)g_t-mu g_previous. Inputs to first moment, second moment before squaring, and both Kronecker factors respectively are

|arm|m|v|factors|
|---|---|---|---|
|plain|g|g|g|
|full|x|x|x|
|Ext-m|x|g|x|
|Ext-v|g|x|x|
|factors|g|g|x|

The added fifth arm permits comparisons against the same factor rule. Actual trajectories and bases may differ. Check zero-mu identity with plain and full identity with independently supplied extrapolated gradients across refreshes. Report exact final error replay vs Stage 42 for plain and full, per seed.

For each cell report paired geometric mean ratios, wins and exact two-sided signed-rank tests of log10 ratios. Drop zero differences, average tied ranks and enumerate signs. Apply Holm at .05 across six cells separately per ordered comparison and outcome. Primary contrasts for error and late normalized step are each nonplain arm vs plain, each partial moment vs full and vs factors, and full vs each omitted-moment control by reversing the corresponding partial/full ratio. Failed or nonfinite final errors score 10. Report exceptions separately. Step is median update_norm / lr over logged steps >1000 off batch boundaries, successful complete pairs only. No available pairs gives p=1. No mechanistic designation with missing pairs.

H1. In at least four cells full must shorten steps significantly, Ext-v must retain at least half the full log reduction vs plain and Ext-m less than half. Also require Ext-v shorter than factors significantly in each qualifying cell. This tests step shortening, without identifying a coordinate-level cause.

H2. For each A cell require significant improvements in error for full and Ext-m over plain, Ext-m over factors and full over Ext-v, plus no detected difference between Ext-m and full. Require at least one Helmholtz and the Kovasznay cell for cross-PDE support. Nonsignificance does not establish equivalence. Neither test isolates direction from scale completely. Report individual decisions even if the aggregate fails. No cross-family adjustment. Analyze both halves together before interpreting.

## Amendment on 2026-12-25 after a 30-step CPU plumbing check

Before GPU data collection add a secondary Kovasznay (.25,.0003) setting in B. Stage 43 resolved the step-matched contrast here, whereas .001 was inconclusive against the matched control. Use the same five arms and ten seeds. Report the 16 secondary tests with Holm across all 16, separately from the primary families. This setting cannot change the six-cell H1 or H2 verdicts.

## Retrospective archive analysis

For each PDE pool available fixed-setting cohorts at lr .001, mu .85 vs plain, 5000 steps and default architecture, weight and K. Include matching sweep and tuning rows, one pair per seed, excluding switches, replays and diagnostic duplicates. Show cohort breakdown and sensitivity excluding tuning. Use exact signed-rank via subset sums, Holm over five PDEs per analysis. Separately summarize independently tuned confirmation comparisons and the full Stage 42 surface. Do not treat repeated rates on one seed as independent.
