"""Stage 43 analysis (preregistered in stage43/STAGE43_PROTOCOL.md).

Usage: python stage43_analysis.py <stage43 results.jsonl> <out_dir> [<stage42 results.jsonl>]

A. Step-matched control (needs Stage 42 results: MoQ and plain-at-same-lr runs, same seeds 400-409)
   per cell:  r_orig  = MoQ(mu, lr) / plain(lr)          (the MoQ effect, Stage 42)
              r_resid = MoQ(mu, lr) / plain(matched lr)  (effect left after matching realised step)
              r_step  = plain(matched lr) / plain(lr)    (what the step change alone does)
   Rule: "step size explains the MoQ effect" in a cell if r_resid is n.s. AND r_step is significant
   in the same direction as r_orig. "MoQ adds beyond step size" if r_resid is significant (Holm over cells).
B. Paper optimizer damping rescue on Helmholtz / Allen-Cahn: best median error over (lambda, lr).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage40"))
sys.path.insert(0, str(HERE))
import stage40_analysis as AN  # noqa: E402


def med_step(r):
    t = [x["update_norm"] for x in (r.get("telemetry") or []) if x["step"] > 1000 and x["batch_boundary"] == 0]
    return float(np.median(t)) if t else float("nan")


def part_a(rows43, rows42, cells, L, out):
    def frame(rows, phase):
        recs = []
        for r in rows:
            if r.get("phase") != phase:
                continue
            fin = isinstance(r.get("rel_l2"), float) and np.isfinite(r["rel_l2"])
            mu = 0.0 if r["arm"] == "vyas_soap" else (float(r["mu"]) if r.get("mu") is not None else 0.85)
            recs.append(dict(pde=r["pde"], lr=float(r["lr"]), mu=mu, seed=r["seed"], steps=r["steps"],
                             log_err=np.log10(r["rel_l2"]) if fin else 1.0, step=med_step(r)))
        return pd.DataFrame(recs)
    S43 = frame(rows43, "A_step_matched")
    if not len(S43):
        return
    if rows42 is None:
        L += ["## A. Step-matched control: Stage 42 results not supplied; medians only\n",
              AN.md(S43.groupby(["pde", "lr"]).agg(median_log_err=("log_err", "median"), step=("step", "median")).reset_index(), index=False), "\n"]
        return
    S42 = frame(rows42, "D_mu_lr")
    S42 = S42[S42.steps.isin(S43.steps.unique())]  # pair only equal step budgets
    if not len(S42):
        L += ["## A. No Stage 42 runs with the same step budget as Stage 43; pairing skipped\n"]
        return
    res = []
    for c in cells:
        moq = S42[(S42.pde == c["pde"]) & (S42.mu == c["mu"]) & np.isclose(S42.lr, c["moq_lr"])].set_index("seed")
        same = S42[(S42.pde == c["pde"]) & (S42.mu == 0.0) & np.isclose(S42.lr, c["moq_lr"])].set_index("seed")
        mat = S43[(S43.pde == c["pde"]) & np.isclose(S43.lr, c["matched_lr"])].set_index("seed")
        idx = moq.index.intersection(same.index).intersection(mat.index)
        o = AN.paired_vals(moq.loc[idx, "log_err"], same.loc[idx, "log_err"])
        rr = AN.paired_vals(moq.loc[idx, "log_err"], mat.loc[idx, "log_err"])
        st = AN.paired_vals(mat.loc[idx, "log_err"], same.loc[idx, "log_err"])
        res.append(dict(pde=c["pde"], mu=c["mu"], moq_lr=c["moq_lr"], matched_lr=c["matched_lr"], how=c["how"], n=len(idx),
                        step_match_ratio=float(mat.loc[idx, "step"].median() / moq.loc[idx, "step"].median()),
                        r_orig=o["geo_ratio"], p_orig=o["p_wilcoxon"], r_resid=rr["geo_ratio"], p_resid=rr["p_wilcoxon"],
                        r_step=st["geo_ratio"], p_step=st["p_wilcoxon"]))
    R = pd.DataFrame(res)
    for col in ("p_orig", "p_resid", "p_step"):
        R[col.replace("p_", "holm_")] = AN.holm(R[col].values)
    R["explained_fraction"] = 1 - np.log10(R.r_resid) / np.log10(R.r_orig)

    def verdict(r):
        if r.holm_orig >= 0.05:
            return "no MoQ effect to explain"
        same_dir = (r.r_step < 1) == (r.r_orig < 1)
        if r.holm_resid >= 0.05 and r.holm_step < 0.05 and same_dir:
            return "STEP SIZE EXPLAINS"
        if r.holm_resid < 0.05:
            return "MoQ adds beyond step size" if r.r_resid < 1 else "MoQ worse than step-matched plain"
        return "inconclusive"
    R["verdict"] = R.apply(verdict, axis=1)
    R.to_csv(out / "step_matched_control.csv", index=False)
    L += ["## A. Causal step-matched control (MoQ vs plain SOAP at the lr that matches MoQ's realised step)\n",
          "r_orig = MoQ/plain(same lr) [Stage 42]; r_resid = MoQ/plain(matched lr); r_step = plain(matched)/plain(same). "
          "step_match_ratio = realised step of matched plain / MoQ (1.0 = perfect match). Holm over the 10 cells.\n",
          AN.md(R[["pde", "mu", "moq_lr", "matched_lr", "how", "n", "step_match_ratio", "r_orig", "holm_orig", "r_step", "holm_step",
                   "r_resid", "holm_resid", "explained_fraction", "verdict"]], index=False, floatfmt=".3g"), "\n"]


def part_b(df, L, out):
    B = df[df.phase == "B_damping"]
    if not len(B):
        return
    t = B.groupby(["pde", "arm", "damping", "lr"]).agg(n=("seed", "size"), failed=("finite", lambda f: int((~f).sum())),
                                                       median_rel_l2=("rel_l2", "median")).reset_index()
    t.to_csv(out / "paper_damping_rescue.csv", index=False)
    best = t.loc[t.groupby(["pde", "arm"]).median_rel_l2.idxmin()]
    L += ["## B. Paper optimizer with per-PDE damping lambda in {1,3,10} x lr in {1e-4,1e-3} (seeds 400-404)\n",
          AN.md(t, index=False, floatfmt=".4g"), "\nBest cell per (PDE, arm):\n", AN.md(best, index=False, floatfmt=".4g"),
          "\nReference (Stage 40/42): Vyas SOAP Helmholtz ~0.0075, Allen-Cahn ~0.13; untrained network ~1.0.\n"]


def main(res, out_dir, res42=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df, rows = AN.load(res)
    rows42 = [json.loads(l) for l in Path(res42).read_text().splitlines() if l.strip()] if res42 else None
    cpath = Path(res).parent / "step_matched_cells.json"
    cells = json.loads((cpath if cpath.exists() else HERE / "step_matched_cells.json").read_text())
    L = ["# Stage 43 results (auto-generated)\n"]
    part_a(rows, rows42, cells, L, out)
    part_b(df, L, out)
    (out / "STAGE43_RESULTS.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
