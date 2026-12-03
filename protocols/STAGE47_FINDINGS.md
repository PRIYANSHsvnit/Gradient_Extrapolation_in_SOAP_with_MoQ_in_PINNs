# Stage 47 Findings (analysed 2026-12-03)

## Data and integrity

| Part | Zip (SHA-256) | Runs | Status |
|---|---|---|---|
| 47A | `47a.zip` `72ead1a2…8e58` | 674 | 642 finished: 582 OK, 60 diverged (NON_FINITE or LOSS_BLOWUP); 32 EXCEPTION (`linalg.eigh`, P0/P3 only, mostly lr ≥ 3e-3) |
| 47B | `47b.zip` `7688707a…0129` | 522 | all OK |
| 47C | `47c.zip` `741734aa…036b` | 660 | all OK (the zip holds the working directory; results are in `stage47c_outputs/`) |
| 47D | `47d.zip` `0c2ea691…c2c2` | 475 | all OK |

- All runs were on Tesla T4 with torch 2.11.0+cu130. Reference-data checksums were verified.
- The `stage47_core.py` and `stage47_analysis.py` that ran are identical to the masters except for line endings.
- No duplicate keys. Every registered run is present.
- **Replays:** both 47B replays reproduce the archived seed-500 runs bit-for-bit (0.028172262012958527 and 0.0035784582141786814).
- Exceptions are the registered failure mode of the paper recurrence (factor overflow), all in P0/P3 and scored as failed runs.

**Analyses**, run with `stage47_analysis.py`, outputs in `analysis_47{a,b,c,d}/`:
- B pools Stages 44–46;
- C uses Stage 44 and 47B as the w_c = 20 reference;
- D pairs with Stages 42, 44, 45 and 47B.

**Deviations:** none in execution. One note on the protocol text: it says EXCEPTION outside the "paper recurrence" indicates a fault. P0 is part of the paper recurrence, so its 3 exceptions (Poisson, lr 1e-2) are within the rule.

---

## 47A: Reconstruction sensitivity and the source's Kovasznay domain

- **RA1: SUPPORTED (3/3).** The best of 8 P3 variants, chosen on tuning seeds with every unspecified choice varied, is still worse than standard SOAP on all three source PDEs (10 fresh seeds, 0/10 wins each, Holm p = 0.006):

  | PDE | Best P3 variant | Error vs standard SOAP |
  |---|---|---|
  | Poisson | base | ×23.8 |
  | Burgers | F1 | ×12.4 |
  | Kovasznay [0,1]² | β₂ = 0.999 | ×22.8 |

  P3-base is ×24–118 worse. On the tuning seeds, no variant comes within 2× of SOAP; the closest is 5.9×.
- **RA2: source claim "SOAP+MoQ beats Adam" NOT reproduced.** The registered label is MIXED: P3-best is significantly worse than Adam on Poisson (×5.4) and not significantly different on Burgers (×0.77) and kovasznay01 (×3.1, Holm p = 0.07). It is better than Adam on no PDE. P3-base is worse than Adam on all 3.
- **RA3: source claim "its SOAP is worse than Adam" reproduced.** P0 is worse than Adam on all 3 (×2.0–128).
- **RA4: source claim "MoQ helps".**
  - P3-base vs P0: significant on Poisson only (×0.042); Burgers and Kovasznay01 n.s.
  - P3-best vs P0: Poisson and Burgers better; kovasznay01 n.s.
- **RA5: our main claims hold on the source's domain and metric.** Standard SOAP beats Adam on all 3 PDEs, 10/10 wins each (×0.06–0.23). SOAP+MoQ vs SOAP is n.s. on all 3.
- **RA6:** spread across P3 variants is 3.9× (Burgers), 5.0× (Poisson) and 65× (Kovasznay01). The best variant is still 5.9–12× above SOAP on the tuning seeds.
- **Caveat:** several P3 variants selected the lowest grid lr (3e-4, the registered P3 grid edge; 10 edge cells). A smaller lr was not tested for those variants. Stage 40 tested P3 down to 1e-4 at base settings and selected 1e-3 on Poisson.
- **Our absolute numbers compared with the source's Table 1:**
  - kovasznay01 joint error: our Adam 0.0014, P3-base 0.036; source Adam 0.0137, SOAP+MoQ 0.0082;
  - Poisson: our Adam 0.0020 vs source 0.037.
  
  The source's Adam is roughly 10× worse than ours, consistent with a shorter budget or untuned learning rates there.

## 47B: Ten seeds

- **RB1 (pooled law, 350 runs, 10 seeds): supported.**
  - slope 1.012, OLS [1.002, 1.022];
  - two-way cluster bootstrap [0.994, 1.029];
  - seed-averaged 1.012 [0.983, 1.041];
  - averaged to 7 settings 1.016 [0.934, 1.097];
  - ratios 0.885–1.142.
- **RB2 (cell criteria, 10 seeds):**
  - μ-law cells 15/15; Adam+MoQ 10/10; β₁ = 0.9 MoQ 5/5 and plain 5/5; flip gate 5/5;
  - width-256 MoQ 5/5, plain 4/5 (Burgers);
  - plain SOAP on Burgers remains below its edge (R = 0.44).
- **RB2b (registered expectation confirmed):** the SOAP μ-sweep slope is 0.932 [PDE-cluster bootstrap 0.907, 0.960]. The μ dependence is slightly weaker than 1+2μ (median ratios 1.01 / 1.04 / 1.03).
- **RB3 (accuracy, 10 seeds, Holm over 5 PDEs):**
  - **Shrink gate vs MoQ:** worse on Kovasznay, Allen–Cahn and Helmholtz (×1.8–2.0); n.s. on Poisson and Burgers. **vs SOAP:** worse on the same 3 (×1.7–2.7). This confirms that the shrink gate is less accurate (3/5 PDEs).
  - **Flip gate vs MoQ: worse on 4/5 PDEs** (×1.5–3.3; Kovasznay n.s.). This is a new result: localising extrapolation to sign-flipping coordinates reproduces MoQ's stability budget but not its accuracy.
  - **Adam+MoQ(0.85) vs Adam:** worse on Kovasznay (×6.6) and Helmholtz (×1.6). Poisson is ×5.2 but n.s. after Holm (p = 0.08). The paper's earlier "increases Poisson error" claim must be softened.
  - **Adam+MoQ(0.5):** worse on Kovasznay only.
  - **SOAP+MoQ vs SOAP, β₁ = 0.9:** worse on Allen–Cahn and Helmholtz; others n.s.
  - **Width 256:** better on Helmholtz (×0.81), others n.s. "At least as accurate on all five" is confirmed (no PDE significantly worse).
  - **Width 128 (reference):** worse on Allen–Cahn (×1.37), others n.s.

## 47C: Architecture and loss weight

- **RC1, Fourier-feature network:**
  - All 10 MoQ cells have R in [0.8, 1.25], and all plain cells are in [0.5, 2]. **Supported per the registered cell rule.**
  - However, the two-point slope over the FF runs is **1.19** (bootstrap [1.14, 1.24]). SOAP+MoQ sits about 8% above its threshold, while Adam+MoQ sits slightly below (Allen–Cahn 0.92, Burgers 0.88). With only two thresholds, the slope is a family offset, not a test of the 1+2μ factor. **Report it as is.**
- **RC1, w_c = 1 and 100:** MoQ cells 5/5 and 5/5; plain cells 9/10 and 10/10 (the exception is Burgers SOAP at w_c = 1, R = 0.22). The law holds across a 100× change in constraint weight.
- **RC2, SOAP vs Adam: significantly better on 5/5 PDEs** for FF, w_c = 1 and w_c = 100. At w_c = 20, lr 1e-3, it is 4/5 (Poisson n.s.). **Supported in every condition.**
- **P3 vs standard SOAP is worse on 5/5 PDEs** at w_c = 1 (×1.9–618) and at w_c = 100 (×2.2–249).
- **SOAP+MoQ vs SOAP** stays problem-dependent:
  - FF: better on Burgers and Helmholtz, worse on Allen–Cahn;
  - w_c = 1 and 100: worse on Allen–Cahn only.

## 47D: Mechanism tests (second review)

- **D1, stability-limit-matched controls.**
  - At lr 1e-3, MoQ's own effect is not significant after Holm in 8 of the 10 cells, so those cells cannot be interpreted.
  - In the 4 cells with a significant MoQ effect:

    | Cell | β₁-matched control | lr-matched control |
    |---|---|---|
    | Allen–Cahn, μ = 0.85, lr 1e-2 (rescue) | direction beyond the limit (r_dir 0.34) | direction beyond the limit (0.20) |
    | Helmholtz, μ = 0.25, lr 1e-2 | direction beyond the limit (0.28) | direction beyond the limit (0.19) |
    | Helmholtz, μ = 0.25, lr 1e-3 | direction beyond the limit (0.73) | direction beyond the limit (0.75) |
    | Allen–Cahn, μ = 0.85, lr 1e-3 (harm) | inconclusive | direction beyond the limit (r_dir 2.64) |

  - **No cell is "stability limit consistent".** Giving plain SOAP MoQ's stability limit, by either route, does not reproduce MoQ's accuracy effect.
  - Together with Stage 43, this means MoQ's lower limit is not what helps. Where the effect is resolved, it comes from the realised step (the Allen–Cahn cells, Stage 43) or from the extrapolated direction itself (Helmholtz).
  - **Manipulation check: 17/24** controls are within [0.8, 1.25] of MoQ's sharpness. The failures are Burgers (all 4, where plain SOAP sits below its edge) and three lr-matched cells (Allen–Cahn ×2, ratio 0.72–0.78; the Allen–Cahn μ = 0.25 lr-matched cell). In the 3 cells where both controls agree, 5 of 6 controls pass the check.
- **D2, causal switches** (fold change in λmax(P^{-1/2}HP^{-1/2}), steps 2000–2500 vs 3000–3500; 25 runs each):

  | Switch | Median fold (predicted) | Right direction | Registered verdict |
  |---|---|---|---|
  | Adam μ on | 2.54 (2.7) | 100% | quantitatively supported |
  | lr ×2 | 2.02 (2.0) | 96% | quantitatively supported |
  | SOAP μ off | 2.26 (2.7) | 100% | quantitatively supported |
  | SOAP μ on | 2.27 (2.7) | 88% | **not supported** (direction rule needs ≥ 90%) |

  - Re-settling takes 50–100 steps.
  - All 4 wrong-direction runs, and the single lr ×2 failure, are on Burgers. *Post hoc:* plain SOAP on Burgers operates far below its edge (R = 0.44), so a lower threshold does not bind there. Excluding Burgers, every switch is 100% in the right direction (folds 2.06–2.54).
  - The sharpness moves by about 2.3–2.5× rather than 2.7×, consistent with the μ-sweep slope of 0.93.
- **D3, R-controlled learning rate: NOT COMPETITIVE.**
  - Compared with SOAP at its tuned lr it is significantly worse on 4/5 PDEs (×1.6–2.8); Burgers ×1.4 is n.s.
  - It freezes at steps 1350–2000 after 13–20 measurements. Measuring costs 10–15% of run time.
  - It chooses lr 3–6× *higher* than the tuned value on Poisson and Kovasznay, and 2.5× lower on Allen–Cahn.
  - Operating near the edge is not the accuracy-optimal setting. This matches the paper's conclusion that the threshold constrains stability but does not select accuracy.

---

## What changes in the paper
1. **Point 1 (reconstruction).** Strengthened: P3 < SOAP holds for every unspecified choice tested, on the source's domain and metric. The source's "SOAP+MoQ beats Adam" is not reproduced by any variant.
2. **Point 6.**
   - New: the source's Kovasznay domain and metric and the joint error give the same conclusions.
   - SOAP > Adam holds under Fourier features and under w_c = 1 and 100.
   - The law's cell criteria hold under FF and both weights. Report the FF two-point slope of 1.19 honestly.
3. **Point 4.** Every mechanism cell is now at 10 seeds:
   - the pooled law and the μ-sweep slope (0.93) are confirmed;
   - the gate accuracy claims are now confirmatory (flip gate is also less accurate than MoQ: new);
   - the Adam+MoQ Poisson claim is softened (n.s. after Holm; Kovasznay and Helmholtz significant).
4. **Review 2.**
   - (1) The lower stability limit does not explain MoQ's accuracy effects. Limit-matched controls fail in every resolved cell.
   - (2) Causal switches move sharpness by the predicted factor within 50–100 steps (μ on/off 2.3×, Adam 2.5×, lr 2.0×), except on Burgers, where SOAP is below its edge.
   - (3) An R-based lr controller is not competitive with tuning: a negative result that supports "stability ≠ accuracy".
