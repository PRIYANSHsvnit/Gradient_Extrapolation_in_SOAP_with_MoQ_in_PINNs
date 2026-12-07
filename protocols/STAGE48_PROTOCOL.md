# Stage 48 Protocol: ten seeds everywhere, and new settings for the stability law (registered 2026-12-06, before any Stage 48 run)

## Purpose

This stage responds to the supervisor's review of the final draft (2026-12-05). The review raised four points:
- **Comment 4.** The mechanism evidence rests partly on three-seed subsets.
- **Section 10.** The seed counts are uneven: some parts use three seeds and some ten. *Everything should use ten.*
- **Section 10.** The law is supported by only seven optimizer settings, with five distinct thresholds between 14.1 and 52.
- **Comment 6.** The experiments are small in scale and use short budgets.

After Stage 47, the following results still rest on fewer than 10 seeds. Each is a row of the paper:

| Result in the paper | Seeds now | Stage 48 part |
|---|---|---|
| Curvature checks for the Fourier-feature network and w_c = 1, 100 (slope 1.19; Burgers R = 0.22; band counts) | 3 (500–502) | **48A**: seeds 503–509 |
| P0 / P3 curvature cells (operating points 1.77 and 1.16; P3 R = 0.34–0.77 on Allen–Cahn / Helmholtz) | 3 (500–502) | **48B**: seeds 503–509 |
| Causal switch tests (fold changes 2.27 / 2.26 / 2.54 / 2.02; registered direction rule) | 5 (500–504) | **48B**: seeds 505–509 |
| 20,000-step learning curves (Fig. C2; SOAP 0.043 on Allen–Cahn; P3 Kovasznay 0.064 → 0.82) | 3 (100–102) | **48D**: seeds 103–109 |
| Law supported by 7 settings / 5 thresholds (14.1–52) | 10 | **48C**: 5 new settings, 10 seeds |

Reconstruction *tuning* (Stage 47A) stays at 3 seeds. It only selects a learning rate, and every reported 47A comparison uses 10 fresh confirmation seeds. Fig. 6 (R trajectories, captioned "3 seeds") will be redrawn from the existing 10-seed Stage 44 + 47B data. That is a re-plot, not a new experiment.

## Common settings

Unchanged from Stages 44–47:
- tanh MLP of width 128 and depth 4;
- 1024 collocation and 256 boundary points per batch;
- K = 20 and w_c = 20 unless stated;
- learning rate 1e-3;
- SOAP β = (0.95, 0.95) and f = 10; Adam β = (0.9, 0.999); μ = 0.85 unless stated;
- P0 damping 0.1, P3 damping 0.3;
- curvature diagnostics at the Stage 44 checkpoints (50, 100, 150, 200, 250, …, 5000), with 15 power iterations;
- operating point = median over diagnostic steps ≥ 1000 of η·λ_max(P^{-1/2} H P^{-1/2}), and R = operating point / c*.

**Code.** `stage48_core.py` is `stage47_core.py` plus two arms with a run-level β1:
- `adam_moq_b1x`: Adam+MoQ with β = (β1, 0.999);
- `vyas_soap_moq_b1x`: SOAP+MoQ with β = (β1, 0.95).

Nothing else changes. `selftest_stage48()` checks that both arms reproduce `adam_moq` and `vyas_soap_moq` bit for bit at their default β1, and that a different β1 changes the trajectory. It passed locally on CPU before registration.

**Statistics.** As in Stages 44–47:
- exact Wilcoxon on paired seeds with Holm correction within a family;
- non-finite runs count as rel-L2 = 10;
- cluster bootstrap with 20,000 resamples and seed 20261202.

## 48A: Ten seeds for the 47C curvature checks (`stage48a_curvature_47c.ipynb`)

**Runs.** The 12 Stage 47C configurations, with curvature diagnostics:
- Fourier-feature network: Adam, Adam+MoQ, SOAP, SOAP+MoQ;
- w_c ∈ {1, 100}: Adam, SOAP, SOAP+MoQ, P3.

5 PDEs × seeds 503–509 = **420 runs**.

**Built-in check.** Stage 47C already ran these configurations and seeds without diagnostics, and the run keys are identical. If the diagnostics are read-only, every 48A run must reproduce the archived 47C final rel-L2 exactly. The number of identical pairs (out of 420) is reported.

**Analysis.** The registered 47C rules (RC1) are re-applied with all 10 seeds (500–509), per condition (FF, w_c = 1, w_c = 100):
- MoQ cells must lie in [0.8, 1.25]: supported if at least 4/5 per arm;
- plain cells must lie in R ∈ [0.5, 2];
- the law slope is reported with OLS, two-way bootstrap, cell-averaged and setting-averaged intervals.

The Burgers standard-SOAP value at w_c = 1 (R = 0.22 on 3 seeds) is re-reported with 10 seeds. As before, the FF and w_c conditions contain only two thresholds, so their slopes are not tests of the factor 1 + 2μ.

## 48B: Ten seeds for the P0/P3 curvature cells and the switch tests (`stage48b_p03_switches.ipynb`)

**B1: P0/P3 curvature.**
- Runs: P0 (λ 0.1) and P3 (λ 0.3), 5 PDEs, seeds 503–509, with the Stage 44 diagnostics. **70 runs.**
- Analysis: pooled with Stage 44 seeds 500–502 (10 seeds per cell). The Stage 44 rule is re-applied: cell median R ∈ [0.5, 2]. The pooled operating points (Stage 44: P0 1.77, threshold 2; P3 1.16, threshold 1.37) and the P3 cell R on Allen–Cahn and Helmholtz are re-reported.

**B2: causal switches.**
- Runs: the four Stage 47D switches (SOAP μ on, SOAP μ off, SOAP lr × 2, Adam μ on) after step 2500, with dense diagnostics at steps 2000–3500. 5 PDEs, seeds 505–509. **100 runs.**
- Analysis: pooled with 47D seeds 500–504 (10 seeds, 50 runs per switch). The registered 47D rule is re-applied unchanged:
  - *quantitatively supported* if the direction is correct in at least 90% of runs and the median fold is within [0.7, 1.3] × prediction;
  - *qualitatively supported* if the direction holds but the median fold does not.
- Predictions: 2.7, 2.7, 2.7, 2.

## 48C: Five new settings for the stability law (`stage48c_law_settings.ipynb`)

**Why.** Stages 46–47B support the law with 7 settings and only 5 distinct thresholds (14.1–52). The new settings change β1 for both optimizer families. They extend the range below and above it, to 6.67–99 (15×), and give 10 distinct thresholds over 12 settings. Every c* below is computed from Eq. (law) **before any run**. None of these settings has been run before, in any stage.

| Setting | Arm | β1 | μ | c* = 2(1+β1)/((1−β1)(1+2μ)) |
|---|---|---|---|---|
| N1 | `adam_moq_b1x` | 0.8 | 0.85 | 6.667 |
| N2 | `vyas_soap_moq_b1x` | 0.8 | 0.5 | 9.000 |
| N3 | `adam_moq` | 0.9 | 0.25 | 25.333 |
| N4 | `vyas_soap_moq_b1x` | 0.98 | 0.85 | 73.333 |
| N5 | `vyas_soap_moq_b1x` | 0.98 | 0.5 | 99.000 |

**Runs.** 5 settings × 5 PDEs × seeds 500–509 (paired with all earlier mechanism cells), with diagnostics. **250 runs.**

**Hypotheses.**
- **H48C-1 (per setting).** The cell median R lies in [0.8, 1.25] in at least 4/5 PDEs. Reported per setting, as k/5 settings supported.
- **H48C-2 (out-of-sample slope).** On the 250 new runs alone, the OLS slope of log operating point on log c* must lie in [0.85, 1.15]. It is reported with the two-way (PDE × seed) cluster bootstrap and the setting-averaged slope (n = 5).
- **H48C-3 (pooled law, 12 settings, 600 runs).** Reported:
  - the pooled slope with OLS;
  - the two-way bootstrap;
  - the cell-averaged slope (60 cells);
  - the setting-averaged slope (n = 12) with its OLS interval;
  - leave-one-PDE-out and leave-one-setting-out ranges.

  *Supported* if the setting-averaged slope lies in [0.85, 1.15]. Whether its interval includes 1 is reported either way.

**Possible failure, stated in advance.** At β1 = 0.98 the edge may not be reached within 5000 steps, or the EMA approximation may degrade. Plain SOAP already operates at 0.89 of its threshold of 78. Any such shortfall is reported as a deviation and is not removed from the pooled analysis.

**Accuracy.** Descriptive only: the median rel-L2 per cell. The threshold law makes no accuracy prediction.

## 48D: Ten seeds for the 20,000-step experiment (`stage48d_long_horizon.ipynb`)

**Runs.**
- The Stage 41 long-horizon design: Adam, SOAP, SOAP+MoQ and P3 (λ 0.3); 5 PDEs; 20,000 steps; lr 1e-3; checkpoints up to step 20,000.
- Seeds 103–109, added to the archived 100–102. **140 runs.**
- Plus **1 replay** of the archived Stage 41 run `L_long|poisson|adam|s100` (rel-L2 0.0006884729955345392 on T4). Stage 41 used `stage40_core.py`, so the replay tests whether the long-horizon training path is unchanged across cores. If it differs, the 10-seed curves are still reported, with the replay result stated.

**Analysis (10 seeds).**
- Median learning curves (Fig. C2 redrawn).
- Paired tests at step 20,000, Holm over 5 PDEs, for:
  - SOAP vs Adam;
  - P3 vs SOAP;
  - P3 vs Adam.
- Re-reported: SOAP on Allen–Cahn at 20k; Adam on Allen–Cahn; the P3 Kovasznay medians at 4000 and 15,000.

## Priority and budget (Kaggle 2× T4, 4 workers)

| Notebook | Runs | Est. time |
|---|---|---|
| 48C (new law settings) | 250 + smoke | ~3.7 h |
| 48B (P0/P3 + switches) | 170 + smoke | ~3 h |
| 48A (47C curvature) | 420 + smoke | ~6 h |
| 48D (20k steps) | 141 + smoke | ~5.5 h |

Priority if the quota is tight: 48C, then 48B, 48A and 48D. Parts that are not run are reported as not run. The paper then keeps the corresponding three- or five-seed statement.

## Rules

- Each notebook runs once. Seeds, settings and rules are fixed here.
- Failures count as in earlier stages.
- All results are reported, whether supporting or not.
- Deviations are recorded in `STAGE48_FINDINGS.md`.
