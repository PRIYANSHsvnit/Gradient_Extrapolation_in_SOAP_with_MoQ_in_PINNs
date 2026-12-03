# Stage 47 Protocol: closing the review gaps (registered 2026-12-02, before any Stage 47 run)

**Purpose.** Address the six review points that the post-hoc reanalysis (`paper/review_response/`) could not settle without new runs:
- implementation and damping choices of the reconstruction (point 1);
- three seeds (point 4);
- not a replication / domain / metric / architecture / loss weight (point 6).

**Common settings.** These are unchanged from Stages 44–46 unless a row says otherwise:
- tanh MLP of width 128 and depth 4, Xavier initialisation;
- 1024 collocation points and 256 boundary points per batch;
- K = 20, 5000 steps, constraint weight w_c = 20;
- SOAP β = (0.95, 0.95) and f = 10; Adam β = (0.9, 0.999); μ = 0.85;
- paper-arm damping from the Stage 39 pilot: P0 0.1, P3 0.3.

**Statistics.**
- Primary outcome: log10 rel-L2. Non-finite runs count as 10.
- Exact two-sided Wilcoxon on paired seeds, with Holm correction within each family.
- Geometric-mean ratio below 1 means the first arm is better.

**Code.** `stage47_core.py` = `stage46_core.py` plus the additions listed in §4. With the new options at their defaults it trains bit-identically to Stage 46: checked locally on CPU, and on Kaggle by replays.

---

## 47A: Reconstruction sensitivity and the source's Kovasznay domain (`stage47a_reconstruction.ipynb`)

**PDEs:** Poisson, Burgers, and **kovasznay01**: Kovasznay flow, Re = 40, on the source's domain [0,1]². For kovasznay01 the primary metric is the source's joint (u,v,p) rel-L2. For Poisson and Burgers it is the usual rel-L2.

**Choices the source leaves unspecified, and the P3 variants that cover them.** Change one at a time from the base P3: λ = 0.3, β₂ = 0.95, refresh F = 10, full Kronecker factors on every matrix.

| Variant | Change | Source text it covers |
|---|---|---|
| base | – | – |
| lam01 / lam1 | λ = 0.1 / 1.0 | "damping λ > 0" (value not given) |
| b2_099 / b2_0999 | β₂ = 0.99 / 0.999 | "β₂ ∈ (0,1)" (value not given) |
| F1 / F100 | refresh every 1 / 100 steps | "updated periodically" (period not given) |
| diag_small | diagonal preconditioner for matrices whose smaller side is ≤ 3 (the input and output layers) | "for very small tensors … fall back to a diagonal second-moment preconditioner" (threshold not given) |

**Phase T_tune** (seeds 600–602):
- Adam, standard SOAP, SOAP+MoQ and P0 at lr ∈ {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}.
- The 8 P3 variants at lr ∈ {3e-4, 1e-3, 3e-3, 1e-2}. Stage 40 never selected lr < 3e-4 for P3 on these PDEs.
- Total: 180 + 288 = 468 runs.

**Selection rule** (the Stage 40 rule, applied per PDE and configuration):
1. Maximise the number of finite tuning runs.
2. Then minimise the median log10 error.
3. Remaining ties go to the smaller lr.

**P3-best** per PDE is the P3 configuration with the lowest selected-lr median log error; ties go to base. Selection on the tuning seeds deliberately favours P3, because it picks the best of 8 configurations × 4 learning rates. It is conservative for RA1 and generous to the source for RA2.

**Phase V_confirm** (fresh seeds 610–619):
- Arms, each at its selected lr: Adam, SOAP, SOAP+MoQ, P0, P3-base, and P3-best if it differs from base.
- At most 180 runs.

**Hypotheses and decision rules** (each family is Holm-corrected over the 3 PDEs):
- **RA1 (our claim is robust to the reconstruction).** P3-best vs standard SOAP. *Supported* if P3-best is significantly worse (Holm p < 0.05, ratio > 1) on all 3 PDEs. *Partly supported* on 1–2 PDEs. Otherwise *not supported*, and then the paper's P3-vs-SOAP claim must be withdrawn or restricted.
- **RA2 (source claim: SOAP+MoQ beats Adam).** P3-best vs Adam. The source claim is *reproduced* if P3-best is significantly better on ≥ 2 of 3 PDEs. It is *not reproduced* if it is significantly worse on ≥ 2 of 3. Otherwise *mixed*. All outcomes are reported.
- **RA3 (source claim: SOAP worse than Adam).** P0 vs Adam, reported per PDE.
- **RA4 (source claim: MoQ improves the paper formulation).** P3-base vs P0, and P3-best vs P0, reported per PDE.
- **RA5 (our main claims on the source domain).** On kovasznay01: SOAP vs Adam, SOAP+MoQ vs SOAP, P3-base vs SOAP. We expect the same directions as on our domain (SOAP better than Adam; P3 worse than SOAP).
- **RA6 (descriptive).** For each PDE:
  - the median error of every P3 variant at its best lr (tuning seeds);
  - the spread factor across variants, compared with the gap to standard SOAP;
  - whether any variant comes within 2× of standard SOAP's tuned median.

## 47B: Ten seeds for every mechanism cell (`stage47b_ten_seeds.ipynb`)

**Runs:**
- Seeds 503–509, added to the existing 500–502, at lr 1e-3.
- Same curvature diagnostics as Stages 44–46: 24 checkpoints, 15 power iterations.
- 13 configurations × 5 PDEs × 7 seeds = 455 runs.
- Two replays of archived seed-500 runs (bit-identity check on T4).

**The 13 configurations:**
- Adam;
- SOAP; SOAP+MoQ with μ = 0.25, 0.5 and 0.85;
- flip gate; shrink gate;
- Adam+MoQ with μ = 0.5 and 0.85;
- SOAP with β₁ = 0.9, with and without MoQ;
- width 256, with and without MoQ.

**Hypotheses** (the analysis pools the new seeds with seeds 500–502 from Stages 44–46):
- **RB1.** The pooled extrapolation slope (all MoQ EMA runs at width 128/256) lies in [0.85, 1.15]. We report the OLS interval, a two-way cluster bootstrap (PDEs × seeds), the seed-averaged fit and the fit on optimizer settings.
- **RB2.** Per-cell criteria repeat those of Stages 44–46 with n = 10:
  - μ-law cells in [0.8, 1.25] c*;
  - MoQ cells in [0.8, 1.25];
  - plain β₁ = 0.9 and width-256 cells in [0.7, 1.25];
  - flip gate in [0.8, 1.25] × 28.9.
- **RB2b.** We report the SOAP μ-sweep slope with a PDE-cluster bootstrap. The registered expectation, from the 3-seed data, is a slope slightly below 1 (0.93).
- **RB3 (exploratory claims made confirmatory).** n = 10 seeds, Holm over 5 PDEs per family:
  - shrink vs SOAP+MoQ; shrink vs SOAP; flip vs SOAP+MoQ;
  - Adam+MoQ(0.85) vs Adam; Adam+MoQ(0.5) vs Adam;
  - SOAP+MoQ(β₁ = 0.9) vs SOAP(β₁ = 0.9);
  - width-256 SOAP+MoQ vs width-256 SOAP.
  
  The 3-seed expectations were: shrink worse than MoQ and SOAP; Adam+MoQ(0.85) worse on Poisson and Kovasznay; width-256 MoQ not worse on any PDE. A paper claim is kept only if this test confirms it. Otherwise it is reworded or withdrawn.

## 47C: Architecture and loss weight (`stage47c_architecture_weight.ipynb`)

- **C1, Fourier-feature network.** Input embedding γ(x) = [cos 2πBx, sin 2πBx], with B ∈ ℝ^{2×64}, B ~ N(0, 1) fixed (not trained, drawn from the run seed), followed by the same tanh MLP (128 × 4).
  - Arms: Adam, Adam+MoQ(0.85), SOAP, SOAP+MoQ(0.85).
  - Five PDEs, seeds 500–509, lr 1e-3; diagnostics on seeds 500–502.
  - 200 runs.
- **C2, constraint weight w_c ∈ {1, 100}.**
  - Arms: Adam, SOAP, SOAP+MoQ(0.85), P3 (λ = 0.3).
  - Five PDEs, seeds 500–509, lr 1e-3; diagnostics on seeds 500–502.
  - 400 runs.
  - The w_c = 20 comparison uses Stage 44 + 47B runs, with the same seeds and lr.
- **RC1 (law beyond the MLP and loss scaling).** Under FF and under each w_c:
  - MoQ cells: median R in [0.8, 1.25] on ≥ 4 of 5 PDEs;
  - plain Adam/SOAP cells: R in [0.5, 2] (the H1 rule).
  
  We also report the slope of the pooled fit including these runs.
- **RC2 (accuracy ranking).** SOAP vs Adam per PDE (Holm over 5 PDEs) for FF and for each w_c. Supported if SOAP is significantly better on ≥ 4 of 5 PDEs in each condition. We also report SOAP+MoQ vs SOAP, and, for C2, P3 vs SOAP.

## 47D: Mechanism tests from the second review (`stage47d_mechanism.ipynb`). Registered 2026-12-02, before any 47D run

### D1: Does MoQ help through the lower stability limit or through the changed update direction?
Step matching controls step length, not the stability limit. So we add two controls with the **same stability limit as SOAP+MoQ but no extrapolation**:
- **β₁-matched SOAP** (`vyas_soap_b1x`, the reviewer's design). SOAP with β₁ = b(μ) solving 2(1+b)/(1−b) = c*(0.95, μ), giving b = (c*−2)/(c*+2):
  - μ = 0.25: c* = 52, b = 0.92593;
  - μ = 0.85: c* = 28.89, b = 0.87050.
  
  The learning rate is the same as MoQ's.
- **lr-matched SOAP** (`vyas_soap`, variant `lrmatch`). β₁ = 0.95 at lr × (1+2μ), so that the sharpness ceiling c*/lr equals MoQ's.

Each control matches the limit but changes something else (β₁ changes momentum averaging; lr changes the step). Agreement between the two controls is therefore the evidence.

**Cells:**
- lr 1e-3 × μ ∈ {0.25, 0.85} × 5 PDEs, seeds 500–509. Plain SOAP and SOAP+MoQ come from Stages 44/45 and 47B (same code and seeds).
- Allen–Cahn, μ = 0.85, lr 1e-2 (the "rescue" cell) and Helmholtz, μ = 0.25, lr 1e-2 (the "beyond step size" cell), seeds 400–409. Plain and MoQ come from Stage 42.
- Diagnostics on all control runs. 240 runs.

**Contrasts per cell** (paired seeds; Holm over the 12 cells within each contrast and control type):
- r_moq: MoQ vs plain;
- r_ctrl: control vs plain;
- r_dir: MoQ vs control.

**Verdict per control:**
- *stability limit consistent*: r_ctrl significant in the same direction as r_moq, and r_dir not significant;
- *direction beyond the limit*: r_dir significant;
- otherwise *inconclusive*.

A cell counts only where r_moq is significant.

**Manipulation check.** The control's late preconditioned sharpness (median, steps ≥ 1000) should be within [0.8, 1.25] of MoQ's. For the lr 1e-2 cells, which have no MoQ diagnostics, the reference is c*_MoQ / lr.

### D2: Causal switch tests
All at 5000 steps, seeds 500–504, 5 PDEs, lr 1e-3. Diagnostics at the usual 24 checkpoints plus every 50 steps over 2000–3500.
- **μ on:** SOAP+MoQ with μ = 0 for steps 1–2500, then μ = 0.85.
- **μ off:** μ = 0.85, then 0.
- **lr ×2:** plain SOAP at lr 1e-3, then 2e-3.
- **Adam μ on:** Adam+MoQ with μ = 0, then 0.85.
- 100 runs.

**Predictions** (pre window = steps 2000–2500; post window = 3000–3500):

| Run | Predicted change in λ = λmax(P^{-1/2}HP^{-1/2}) |
|---|---|
| μ on | falls by 1+2μ = 2.7 |
| μ off | rises by 2.7 |
| Adam μ on | falls by 2.7 |
| lr ×2 | falls by 2 (η·λ stays at c*) |

**Decision rules:**
- *quantitatively supported*: the change is in the predicted direction in ≥ 90% of runs, and the median ratio lies within [0.7, 1.3] × prediction;
- *qualitatively supported*: direction correct only.

Registered caveat: plain SOAP has operated about 8% below its threshold, and the Stage 44 plain/MoQ ratio was 2.0 rather than 2.7, so the μ switches may fall short quantitatively. We also report the re-settling time: the first checkpoint after step 2500 within 10% of the post-window median.

### D3: Can measured R set the learning rate automatically?
**Rule** (`adaptive`), using the reviewer's specification:
- start at lr 1e-4 (below every tuned SOAP lr);
- every 100 steps, measure R = lr·λmax(P^{-1/2}HP^{-1/2}) / 78 on the current batch (15 power iterations, two-sided as for pc_top in the diagnostics, so that negative curvature is not mistaken for the top eigenvalue);
- if R < 0.7, multiply lr by 1.2;
- if R ≥ 0.9, freeze lr for the rest of training and stop measuring;
- if 0.7 ≤ R < 0.9, keep lr and measure again in 100 steps.

**Comparator:** standard SOAP at its Stage 40 tuned lr (Poisson 3e-4, Burgers 3e-3, Kovasznay 3e-4, Allen–Cahn 3e-3, Helmholtz 1e-3).

**Design:** 5 PDEs, seeds 500–509, 100 runs. Time spent measuring R is recorded separately.

**Decision rule:** adaptive SOAP is *competitive* if it is not significantly worse (Holm over 5 PDEs) and its geometric-mean ratio is ≤ 1.5 on ≥ 4 of 5 PDEs. We report:
- the final lr compared with the tuned lr;
- the freeze step and the number of measurements;
- measurement time as a fraction of run time;
- the cost of the tuning it replaces.

**Failed runs.** As in Stage 39, if the paper recurrence's factors overflow (`linalg.eigh` fails to converge), the run is recorded with status EXCEPTION and scored as a failed run (rel-L2 = 10). The CPU dry run saw this only for P3 at lr 1e-2 on kovasznay01. EXCEPTION in any other arm, or in the smoke test, indicates a code fault and stops the notebook.

## Local validation before Kaggle (2026-12-02)
- `check_bit_identity.py`: with default options, stage47_core reproduces stage46_core bit-for-bit (results, curves, telemetry, curvature diagnostics) for Adam, SOAP+MoQ, P3, the shrink gate, Adam+MoQ and P0.
- `selftest_stage47`:
  - the exact Kovasznay solution has residual below 1e-29 on both domains;
  - kovasznay01 geometry is correct;
  - w_c scaling is exact (1.8e-16);
  - the Fourier-feature network is deterministic and its B is not trained;
  - the diag_small fallback matches an independent literal reference (1.2e-15) and leaves large matrices unchanged.
- `local_dry_run.py` runs each notebook end-to-end on CPU with 20-step runs.

## Deviations
Deviations are logged here, dated, before interpretation.

## Local validation of 47D (2026-12-02, before any Kaggle run)
- `selftest_stage47d`:
  - β₁-override SOAP equals SOAP bit-for-bit at β₁ = 0.95;
  - SOAP+MoQ with μ = 0 equals SOAP bit-for-bit;
  - a μ switch equals SOAP fed the explicit extrapolated gradient;
  - measure_R matches a dense eigendecomposition (3e-16).
- Integration: training is identical before the switch step and differs after it; the lr switch doubles lr; the controller multiplies lr by 1.2 while R < 0.7.
- The controller was changed, before any run, from one-sided to two-sided power iteration. The one-sided version returned negative "R" when negative curvature dominated early in training.
- Stage 47 defaults remain bit-identical to Stage 46 (`check_bit_identity.py`).
- CPU dry run of the notebook: 475 runs, 0 exceptions.
- A synthetic test of `main_D` recovers the planted verdicts.
