"""Stage 45 analysis (preregistered in stage45/STAGE45_PROTOCOL.md).

Usage: python stage45_analysis.py <stage45 results.jsonl> <out_dir> [<stage44 results.jsonl>]
The optional Stage 44 file supplies the paired controls (plain Vyas SOAP and MoQ mu=0.85, same seeds 500-502).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.append(str(Path(__file__).resolve().parent.parent / "stage44"))  # local repo layout; on Kaggle it is in cwd
import stage44_analysis as A44

PDE_ORDER = A44.PDE_ORDER
# c* of the gated recursions at mu = 0.85, from gate_thresholds.py (simulation; 'all' reproduces the closed form 28.9)
GATE_THRESHOLD = {"vyas_soap_moq_shrink": 57.0, "vyas_soap_moq_flip": 28.9, "vyas_soap_moq_allgate": 28.9}


def threshold(arm, mu):
    if arm in GATE_THRESHOLD:
        assert mu in (None, 0.85), "gate thresholds tabulated for mu = 0.85 only"
        return GATE_THRESHOLD[arm]
    return A44.arm_threshold(arm, mu)


def long_table(rows):
    D = []
    for r in rows:
        thr = threshold(r["arm"], r.get("mu"))
        fin = isinstance(r.get("rel_l2"), float) and math.isfinite(r["rel_l2"])
        tel = {t["step"]: t for t in (r.get("telemetry") or [])}
        for d in r.get("curvature") or []:
            if "error" in d:
                continue
            t = tel.get(d["step"])
            D.append(dict(phase=r["phase"], pde=r["pde"], arm=r["arm"], mu=r.get("mu") if r.get("mu") is not None else
                          (0.85 if "moq" in r["arm"] else 0.0), lr=r.get("lr") or 1e-3, seed=r["seed"],
                          step=d["step"], final_err=r["rel_l2"] if fin else 10.0, threshold=thr,
                          lr_pc=d["lr_used"] * d["pc_top"], R=d["lr_used"] * d["pc_top"] / thr, h_top=d["h_top"],
                          cos_lag1=t["cos_lag1"] if t else float("nan"), conv=max(d["h_conv"], d["pc_conv"])))
    return pd.DataFrame(D)


def run_level(D):
    late = D[D.step >= 1000]
    return late.groupby(["pde", "arm", "mu", "lr", "seed"]).agg(
        lr_pc=("lr_pc", "median"), R=("R", "median"), threshold=("threshold", "first"),
        osc=("cos_lag1", lambda v: float((v < -0.5).mean())), final_err=("final_err", "first")).reset_index()


def main(res, out_dir, res44=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    allrows = A44.load(res)
    rows = [r for r in allrows if r.get("phase") == "M_main"]
    L = ["# Stage 45 results (auto-generated)\n",
         f"Runs: {len(rows)} main, status {dict(pd.Series([r['status'] for r in rows]).value_counts())}\n"]
    D = long_table(rows); D.to_csv(out / "curvature_long_45.csv", index=False)
    RL = run_level(D)
    C = None
    if res44:
        C = long_table([r for r in A44.load(res44) if r.get("phase") == "M_main"
                        and r["arm"] in ("vyas_soap", "vyas_soap_moq")])
        RLc = run_level(C)
        RL = pd.concat([RL, RLc], ignore_index=True)
    RL.to_csv(out / "run_level.csv", index=False)
    cell = RL.groupby(["pde", "arm", "mu", "lr"]).agg(n=("seed", "nunique"), lr_pc=("lr_pc", "median"),
                                                     threshold=("threshold", "first"), R=("R", "median"),
                                                     osc=("osc", "median"), final_err=("final_err", "median")).reset_index()
    cell["pde"] = pd.Categorical(cell.pde, PDE_ORDER, ordered=True)
    cell = cell.sort_values(["pde", "arm", "mu", "lr"]); cell.to_csv(out / "summary_by_cell_45.csv", index=False)
    L += ["## Per cell (medians over 3 seeds of run medians over steps >= 1000). R = lr*pc_top / c*\n",
          cell.to_markdown(index=False, floatfmt=".3g"), "\n"]

    lr1 = cell[cell.lr == 1e-3]
    # H5: (1+2mu) law at mu = 0.25, 0.5
    h5 = lr1[(lr1.arm == "vyas_soap_moq") & lr1.mu.isin([0.25, 0.5])]
    ok5 = int(((h5.R >= 0.8) & (h5.R <= 1.25)).sum())
    L += [f"## H5 (1+2mu law): MoQ cells at mu 0.25/0.5 with R in [0.8, 1.25]: {ok5} of {len(h5)} "
          f"(supported if >= 8 of 10)\n"]
    if res44:
        dose = lr1[lr1.arm.isin(["vyas_soap", "vyas_soap_moq"])].copy()
        dose["mu"] = np.where(dose.arm == "vyas_soap", 0.0, dose.mu)
        piv = dose.pivot_table(index="pde", columns="mu", values="lr_pc", observed=True).reindex(PDE_ORDER)
        mono = int(sum(all(np.diff(row.dropna().values) < 0) for _, row in piv.iterrows()))
        L += ["Dose-response of lr*pc_top in mu (theory c*: mu 0 -> 78, .25 -> 52, .5 -> 39, .85 -> 28.9):\n",
              piv.to_markdown(floatfmt=".3g"), f"\nStrictly decreasing in mu in {mono} of {len(piv)} PDEs "
              "(supported if >= 4 of 5)\n"]
    # H6: flip gate reproduces MoQ's threshold
    h6 = lr1[lr1.arm == "vyas_soap_moq_flip"]
    L += [f"## H6 (flip gate == MoQ budget): cells with lr*pc_top / 28.9 in [0.8, 1.25]: "
          f"{int(((h6.R >= 0.8) & (h6.R <= 1.25)).sum())} of {len(h6)} (supported if >= 4 of 5)\n"]
    # H7: shrink gate restores budget
    h7 = lr1[lr1.arm == "vyas_soap_moq_shrink"]
    L += [f"## H7a (shrink gate operates at its own c* = 57): cells with R in [0.7, 1.25]: "
          f"{int(((h7.R >= 0.7) & (h7.R <= 1.25)).sum())} of {len(h7)} (supported if >= 4 of 5)\n"]
    if res44:
        key = ["pde", "lr", "seed"]
        sh = RL[RL.arm == "vyas_soap_moq_shrink"][key + ["lr_pc", "final_err"]]
        mq = RL[(RL.arm == "vyas_soap_moq") & (RL.mu == 0.85)][key + ["lr_pc", "final_err"]]
        pl = RL[RL.arm == "vyas_soap"][key + ["lr_pc", "final_err"]]
        P = sh.merge(mq, on=key, suffixes=("", "_moq")).merge(pl.rename(columns={"lr_pc": "lr_pc_plain",
                                                                                  "final_err": "final_err_plain"}), on=key)
        P.to_csv(out / "shrink_paired.csv", index=False)
        L += [f"## H7b: shrink lr*pc_top > MoQ lr*pc_top (same seed, same lr): {int((P.lr_pc > P.lr_pc_moq).sum())} "
              f"of {len(P)} pairs (supported if >= 80%)\n"]
        # H8 exploratory: performance
        L += ["## H8 (exploratory): rel-L2, shrink vs MoQ vs plain SOAP (paired by seed with Stage 44)\n",
              P.groupby(["pde", "lr"]).agg(shrink=("final_err", "median"), moq=("final_err_moq", "median"),
                                           plain=("final_err_plain", "median")).reset_index().to_markdown(index=False, floatfmt=".3g"), "\n"]
        p1 = P[P.lr == 1e-3]
        for other in ["moq", "plain"]:
            d = np.log10(p1.final_err) - np.log10(p1[f"final_err_{other}"])
            w = stats.wilcoxon(d, method="exact") if len(d) >= 6 and (d != 0).any() else None
            L += [f"lr 1e-3, 5 PDEs pooled ({len(d)} pairs): median log10(shrink/{other}) = {np.median(d):+.3f}; "
                  f"shrink better in {int((d < 0).sum())}/{len(d)}; exact Wilcoxon p = "
                  f"{(w.pvalue if w else float('nan')):.3g}\n"]
    # replay check (cross-session reproducibility of Stage 44 runs)
    rep = [r for r in allrows if r.get("phase") == "R_replay"]
    if rep and res44:
        ref = {(r["pde"], r["arm"], r["seed"], r.get("lr")): r for r in A44.load(res44) if r.get("phase") == "M_main"}
        for r in rep:
            o = ref.get((r["pde"], r["arm"], r["seed"], r.get("lr")))
            if o:
                L += [f"Replay {r['pde']}/{r['arm']}/s{r['seed']}: rel-L2 Stage 45 {r['rel_l2']:.6g} vs Stage 44 "
                      f"{o['rel_l2']:.6g} (|dlog10| = {abs(math.log10(r['rel_l2']) - math.log10(o['rel_l2'])):.2e})\n"]
    L += [f"Power-iteration convergence: median {D.conv.median():.2e}, 90th pct {D.conv.quantile(0.9):.2e}\n"]
    (out / "STAGE45_RESULTS.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
