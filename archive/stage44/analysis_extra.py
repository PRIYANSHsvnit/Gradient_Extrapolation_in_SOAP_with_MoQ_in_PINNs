"""Stage 44 robustness / theory checks (post hoc, labelled as such in STAGE44_FINDINGS.md)."""
import sys
import numpy as np, pandas as pd
from scipy import stats
D = pd.read_csv(sys.argv[1]); out = sys.argv[2]
D["lr_pc"] = D.R * D.threshold          # = lr * preconditioned sharpness (the raw measured quantity)
late = D[D.step >= 1000]
L = []
# 1) (1+2mu) theory: plain SOAP vs SOAP+MoQ, same seed, same lr -> ratio of median lr*pc_top
run = late.groupby(["pde", "arm", "lr", "seed"]).lr_pc.median().reset_index()
p = run[run.arm == "vyas_soap"].merge(run[run.arm == "vyas_soap_moq"], on=["pde", "lr", "seed"], suffixes=("_plain", "_moq"))
p["ratio"] = p.lr_pc_plain / p.lr_pc_moq
t = p.groupby(["pde", "lr"]).agg(lr_pc_plain=("lr_pc_plain", "median"), lr_pc_moq=("lr_pc_moq", "median"),
                                 ratio_median=("ratio", "median"), ratio_min=("ratio", "min"), ratio_max=("ratio", "max")).reset_index()
t.to_csv(f"{out}/moq_threshold_ratio.csv", index=False)
gm = float(np.exp(np.log(p.ratio).mean()))
L += ["## 1. (1+2mu) test: lr*pc_top for plain SOAP / SOAP+MoQ (same seed, same lr); theory = 2.70, null (no effect) = 1",
      t.to_markdown(index=False, floatfmt=".3g"),
      f"\nAll {len(p)} paired runs: geometric mean ratio {gm:.2f}; one-sample Wilcoxon of log(ratio/2.7): "
      f"p = {stats.wilcoxon(np.log(p.ratio / 2.7)).pvalue:.3g}; vs log(ratio/1): p = {stats.wilcoxon(np.log(p.ratio)).pvalue:.3g}\n"]
# lr*pc_top relative to each optimizer's own theoretical threshold
th = late.groupby(["arm"]).agg(lr_pc_median=("lr_pc", "median"), threshold=("threshold", "first")).reset_index()
L += ["## 1b. Pooled median lr*pc_top vs each optimizer's threshold c*", th.to_markdown(index=False, floatfmt=".3g"), ""]
# 2) H2 robustness: within-run Spearman (no pooling across runs)
ad = late[late.arm.isin(["adam", "vyas_soap", "vyas_soap_moq"])].dropna(subset=["cos_lag1"])
rr = []
for k, g in ad.groupby(["pde", "arm", "lr", "seed"]):
    if g.R.nunique() > 3 and g.cos_lag1.nunique() > 3:
        rr.append(stats.spearmanr(np.log(g.R), g.cos_lag1).statistic)
rr = np.array(rr)
L += [f"## 2. H2 within-run: {len(rr)} runs, median Spearman {np.median(rr):.3f}, negative in {int((rr < 0).sum())}/{len(rr)}; "
      f"sign test p = {stats.binomtest(int((rr < 0).sum()), len(rr)).pvalue:.3g}"]
# between-run: run-level median R vs run-level oscillation fraction
rl = ad.groupby(["pde", "arm", "lr", "seed"]).agg(R=("R", "median"), osc=("cos_lag1", lambda v: (v < -0.5).mean())).reset_index()
s = stats.spearmanr(rl.R, rl.osc)
L += [f"   between-run (run medians, n={len(rl)}): Spearman(R, osc_frac) = {s.statistic:.3f}, p = {s.pvalue:.3g}\n"]
# 3) trajectory of R (median over runs) by step
tr = D.groupby(["arm", "step"]).R.median().unstack(0)
tr = tr[[c for c in ["adam", "vyas_soap", "vyas_soap_moq", "P0_paper_soap", "P3_paper_soap_moq"] if c in tr]]
tr.to_csv(f"{out}/R_trajectory_by_arm.csv")
L += ["## 3. Median R over all runs by step (all PDEs, lr 1e-3 and AC extras pooled)",
      tr.loc[[50, 100, 150, 200, 500, 1000, 2000, 3000, 4000, 5000]].to_markdown(floatfmt=".3g"), ""]
# 4) Sharpness vs lr on AC (EoS self-stabilisation: h_top should fall as lr rises)
ac = late[(late.pde == "allen_cahn") & late.arm.isin(["vyas_soap", "vyas_soap_moq"])].groupby(["arm", "lr"]).agg(
    h_top=("h_top", "median"), pc_top=("pc_top", "median"), lr_pc=("lr_pc", "median")).reset_index()
L += ["## 4. Allen-Cahn: sharpness vs lr", ac.to_markdown(index=False, floatfmt=".3g"), ""]
# 5) Paper optimizer: R by PDE, vs final error
pp = late[late.arm.str.startswith("P")].groupby(["pde", "arm"]).agg(R=("R", "median"), final_err=("final_err", "median")).reset_index()
L += ["## 5. Paper optimizer: R vs final error", pp.to_markdown(index=False, floatfmt=".3g"), ""]
# 6) neg curvature: fraction of points with h_bottom < 0
nc = D.assign(neg=D.h_bottom < 0).groupby("pde").agg(frac_neg=("neg", "mean"), min_hb=("h_bottom", "min"),
                                                      max_ratio=("neg_curv", "max")).reset_index()
L += ["## 6. Negative curvature: fraction of diagnostic points with lambda_min < 0", nc.to_markdown(index=False, floatfmt=".3g"), ""]
open(f"{out}/STAGE44_EXTRA.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L))
