# Stage 48 findings (runs 2026-12-06 on Kaggle 2× Tesla T4, torch 2.11.0+cu130; analysed 2026-12-07)

All four notebooks ran once, as registered in `STAGE48_PROTOCOL.md`. There were 981 main runs, all finished. The only failure is one P3 run on Burgers (seed 503), which stopped with LOSS_BLOWUP at step 900. It counts as a failure under the registered rule. Reference-data checksums matched in every notebook.

Auto-generated outputs:
- `analysis_48a/`, `analysis_48b/`, `analysis_48c/`, `analysis_48d/`, each containing `STAGE48X_RESULTS.md` and its CSV files;
- `analysis_48b/stage44_rerun_10seed/`, the Stage 44 analysis re-run on the pooled 10-seed design.

## 48C: five new settings for the stability law (the strongest result of this stage)

The thresholds were fixed before any run. None of these settings had been run before.

| Setting | β1 | μ | c* | measured (median) | cell median R per PDE | in [0.8, 1.25] |
|---|---|---|---|---|---|---|
| N1 Adam+MoQ | 0.8 | 0.85 | 6.67 | 6.58 | 0.98–1.00 | 5/5 |
| N2 SOAP+MoQ | 0.8 | 0.5 | 9.00 | 9.44 | 1.03–1.08 | 5/5 |
| N3 Adam+MoQ | 0.9 | 0.25 | 25.3 | 24.5 | 0.92–0.98 | 5/5 |
| N4 SOAP+MoQ | 0.98 | 0.85 | 73.3 | 76.3 | 0.98–1.07 | 5/5 |
| N5 SOAP+MoQ | 0.98 | 0.5 | 99.0 | 100.1 | 0.94–1.06 | 5/5 |

- **H48C-1: SUPPORTED** (5/5 settings, 25/25 cells). Per-run ratios lie between 0.77 and 1.14; the lowest is one Burgers run at N5.
- **H48C-2: SUPPORTED.** Out-of-sample slope on the 250 new runs alone:
  - OLS 1.000 [0.994, 1.006], r² 0.998;
  - two-way bootstrap [0.984, 1.013];
  - setting-averaged 1.004 [0.952, 1.056];
  - median measured/predicted 1.000.
- **H48C-3: SUPPORTED.** Pooled law over 600 runs, 12 settings and 10 distinct thresholds (6.67–99, a 15× range):
  - OLS 1.002 [0.997, 1.007], r² 0.996;
  - two-way bootstrap [0.987, 1.015];
  - cell-averaged (60) 1.005 [0.991, 1.018];
  - setting-averaged (12) 1.007 [0.977, 1.036], which includes 1;
  - leave-one-PDE-out 0.999–1.009; leave-one-setting-out 0.996–1.009.
- The reference (Stages 44–47B, 7 settings) is reproduced exactly: 350 runs, slope 1.012.
- The risk registered for β1 = 0.98 did not materialise.
- Accuracy is descriptive only. SOAP+MoQ at β1 = 0.98 gives the lowest Kovasznay and Poisson medians of these cells. Adam+MoQ at β1 = 0.8 is poor. Neither result is tested.

## 48A: ten seeds for the 47C curvature checks

- **Read-only check.** 417 of 420 diagnostic runs reproduce the archived 47C (no-diagnostic) final rel-L2 exactly. Three do not:
  - Allen–Cahn SOAP, w_c 100, seed 503: 0.455 vs 0.469;
  - Helmholtz SOAP+MoQ, w_c 1, seed 509: 0.0164 vs 0.0188;
  - Burgers Adam FF, seed 503: 0.053 vs 0.021.

  The torch version is the same as in 47C, and the cause was not identified. Diagnostics are read-only in all CPU self-tests, so occasional GPU non-determinism is the likely explanation, but it is not proven. The accuracy analyses keep using the archived 47C runs, so these differences affect only the curvature values of 3 runs.
- **RC1 with 10 seeds** reproduces every 3-seed decision:
  - FF: MoQ 10/10, plain 10/10.
  - w_c = 1: MoQ 5/5, plain 9/10. The exception is SOAP on Burgers, with R = 0.23 (3 seeds: 0.22).
  - w_c = 100: MoQ 5/5, plain 10/10.
  - Median MoQ ratios: FF Adam+MoQ 0.970, FF SOAP+MoQ 1.085; SOAP+MoQ at w_c = 1 is 1.032 and at w_c = 100 is 1.050.
- **FF slope (two thresholds only):** 1.197, bootstrap [1.152, 1.265] (3 seeds: 1.19 [1.14, 1.24]).
- **Pooled 47C conditions + w_c = 20 reference:** 250 runs, slope 1.148, bootstrap [1.096, 1.214] (3 seeds: 110 runs, 1.135). This pooling still has only two thresholds.

## 48B: P0/P3 curvature cells and switches, with ten seeds

**B1: P0/P3, pooled with Stage 44 seeds 500–502.** Stage 44 definition: late checkpoints pooled.

| | Allen–Cahn | Burgers | Helmholtz | Kovasznay | Poisson | pooled operating point (c*) |
|---|---|---|---|---|---|---|
| P0 R | 0.63 | 0.99 | 0.43 | 0.64 | 1.00 | 1.69 (2) |
| P3 R | 0.63 | 0.95 (9 runs) | 0.92 | 0.46 | 1.02 | 1.25 (1.37) |

- With 3 seeds the pooled values were P0 1.77 and P3 1.16. P3's R on Allen–Cahn / Helmholtz was 0.34 / 0.77 and is now 0.63 / 0.92.
- P0/P3 cells within R ∈ [0.5, 2]: 8/10. The exceptions are P0 Helmholtz (0.43) and P3 Kovasznay (0.46).
- The qualitative statement survives: P0/P3 fail on Allen–Cahn and Helmholtz while operating at or below, never above, their thresholds.

**Stage 44 analysis re-run on the pooled 10-seed design** (262 runs, 6,271 checkpoints):
- H1: 18/19 adaptive cells, unchanged. The exception is still SOAP on Burgers, R = 0.44.
- H2: ρ = −0.528 (3 seeds: −0.52). Within runs, the correlation is negative in 130/162 runs (sign test p = 3×10⁻¹⁵; 3 seeds: 47/57).
- Pooled operating points: Adam 34.3 (38), SOAP 66.6 (78), SOAP+MoQ 30.3 (28.9).
- Paired plain/MoQ ratio, geometric mean 2.01 over 56 pairs including the Allen–Cahn learning-rate cells.
- The four Allen–Cahn learning-rate cells (η = 3×10⁻³ and 10⁻²) remain at 3 seeds. They are not part of Stage 48.

**B2: switches, pooled with 47D seeds 500–504** (50 runs per switch).

| Switch | median fold (pred.) | right direction | verdict (registered rule) |
|---|---|---|---|
| SOAP μ on | 2.27 (2.7) | 84% | not supported |
| SOAP μ off | 2.26 (2.7) | 96% | quantitatively supported |
| SOAP lr × 2 | 2.01 (2) | 94% | quantitatively supported |
| Adam μ on | 2.51 (2.7) | 100% | quantitatively supported |

- The verdicts are unchanged from 5 seeds.
- Without Burgers (post hoc), all 40 runs of every switch move in the predicted direction. The folds are 2.33, 2.29, 2.03 and 2.51.
- The Burgers median folds are 0.92–1.14 for the SOAP switches and 2.49 for Adam.
- Median re-settling takes 50–100 steps.

## 48D: 20,000 steps with ten seeds

**Replay check.** The replay of the archived Stage 41 run (Poisson / Adam / seed 100) is **IDENTICAL**: 0.0006884729955345392.

**Medians at step 20,000:**

| | Poisson | Burgers | Kovasznay | Allen–Cahn | Helmholtz |
|---|---|---|---|---|---|
| Adam | 7.7e-4 | 0.078 | 7.9e-4 | 0.949 | 0.023 |
| SOAP | 9.2e-4 | 0.0075 | 5.2e-4 | 0.051 | 0.0046 |
| SOAP+MoQ | 1.1e-3 | 0.0031 | 5.7e-4 | 0.072 | 0.0023 |
| P3 | 9.1e-3 | 0.395 | 0.328 | 0.952 | 1.55 |

**Paired tests (Holm over 5 PDEs):**
- **SOAP vs Adam:** better on Burgers, Kovasznay, Allen–Cahn and Helmholtz (10/10 wins each, ratios 0.055–0.39). **Not significant on Poisson** (1.13, 4/10 wins): with 20,000 steps Adam catches up on Poisson.
- **P3 vs SOAP:** worse on all 5 PDEs (0/10 wins each, ratios 7.9–520).
- **P3 vs Adam:** worse on 4 PDEs (6.9–205×); Allen–Cahn not significant, because both fail.
- **SOAP+MoQ vs SOAP:** better on Helmholtz (0.53×), worse on Allen–Cahn (1.41×), not significant on the other three.

**Paper values at 10 seeds:**
- SOAP on Allen–Cahn at 20k: 0.051 (3 seeds: 0.043). Adam stays at 0.95.
- P3 Kovasznay median: 0.102 at step 4000 and 0.53 at step 15,000 (3 seeds: 0.064 and 0.82). Longer training still does not help P3.

## What remains below ten seeds (by design or not covered)

- **Tuning seeds**, which select a learning rate only; every reported comparison uses 10 fresh confirmation seeds:
  - Stage 40 tuning: 2 seeds;
  - Stage 47A tuning: 3 seeds;
  - Stage 39 damping pilot: 2 seeds.
- **Stage 44 Allen–Cahn learning-rate cells** (SOAP and SOAP+MoQ at η = 3×10⁻³ and 10⁻²): 3 seeds. These carry the statement "SOAP on Allen–Cahn at 10⁻² is below its boundary (R = 0.77)" (H3).
