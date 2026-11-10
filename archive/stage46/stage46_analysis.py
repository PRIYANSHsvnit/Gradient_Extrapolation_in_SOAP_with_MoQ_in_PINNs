"""Stage 46 analysis (preregistered in stage46/STAGE46_PROTOCOL.md): generality of the MoQ stability law
c*(beta1, mu) = 2(1+beta1) / ((1-beta1)(1+2mu)) across optimizer family (Adam), beta1 (0.9) and network width (256).

Usage: python stage46_analysis.py <stage46 results.jsonl> <out_dir> [<stage44 results.jsonl> [<stage45 results.jsonl>]]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.append(str(Path(__file__).resolve().parent.parent / "stage44"))
sys.path.append(str(Path(__file__).resolve().parent.parent / "stage45"))
import stage44_analysis as A44  # noqa: E402

PDE_ORDER = A44.PDE_ORDER
GATED = {"vyas_soap_moq_shrink": 57.0, "vyas_soap_moq_flip": 28.9, "vyas_soap_moq_allgate": 28.9}
# (b1, extrapolates?) for every EMA-type arm
EMA_ARMS = {"adam": (0.90, False), "adam_moq": (0.90, True), "vyas_soap": (0.95, False),
            "vyas_soap_moq": (0.95, True), "vyas_soap_b90": (0.90, False), "vyas_soap_moq_b90": (0.90, True)}
_cache = {}


def eff_mu(arm, mu):
    if arm in EMA_ARMS and EMA_ARMS[arm][1]:
        return 0.85 if mu is None else float(mu)
    return 0.0


def threshold(arm, mu):
    if arm in GATED:
        return GATED[arm]
    if arm in EMA_ARMS:
        k = (EMA_ARMS[arm][0], eff_mu(arm, mu))
        if k not in _cache:
            _cache[k] = A44.threshold("ema", k[0], k[1])
        return _cache[k]
    return A44.arm_threshold(arm, mu)


def selftest():
    closed = lambda b1, mu: 2 * (1 + b1) / ((1 - b1) * (1 + 2 * mu))
    out = {}
    for arm, mu in [("adam_moq", 0.5), ("adam_moq", 0.85), ("vyas_soap_b90", None), ("vyas_soap_moq_b90", 0.85),
                    ("vyas_soap_moq", 0.25)]:
        t = threshold(arm, mu); c = closed(EMA_ARMS[arm][0], eff_mu(arm, mu))
        assert abs(t - c) < 1e-3 * c, (arm, mu, t, c)
        out[f"{arm}@{mu}"] = round(t, 3)
    return out


def long_table(rows, stage):
    D = []
    for r in rows:
        thr = threshold(r["arm"], r.get("mu"))
        fin = isinstance(r.get("rel_l2"), float) and math.isfinite(r["rel_l2"])
        for d in r.get("curvature") or []:
            if "error" in d:
                continue
            D.append(dict(stage=stage, pde=r["pde"], arm=r["arm"], mu=eff_mu(r["arm"], r.get("mu")),
                          width=r.get("width", 128), lr=r.get("lr") or 1e-3, seed=r["seed"], step=d["step"],
                          final_err=r["rel_l2"] if fin else 10.0, threshold=thr,
                          lr_pc=d["lr_used"] * d["pc_top"], conv=max(d["h_conv"], d["pc_conv"])))
    return pd.DataFrame(D)


def run_level(D):
    late = D[D.step >= 1000]
    g = late.groupby(["stage", "pde", "arm", "mu", "width", "lr", "seed"])
    return g.agg(lr_pc=("lr_pc", "median"), threshold=("threshold", "first"),
                 final_err=("final_err", "first")).reset_index().assign(R=lambda x: x.lr_pc / x.threshold)


def band(cells, lo, hi):
    return int(((cells.R >= lo) & (cells.R <= hi)).sum()), len(cells)


def main(res, out_dir, res44=None, res45=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in A44.load(res) if r.get("phase") == "M_main"]
    L = ["# Stage 46 results (auto-generated)\n", f"Thresholds (checked against closed form): {json.dumps(selftest())}\n",
         f"Runs: {len(rows)}, status {dict(pd.Series([r['status'] for r in rows]).value_counts())}\n"]
    D = long_table(rows, 46); D.to_csv(out / "curvature_long_46.csv", index=False)
    RL = run_level(D)
    cell = RL.groupby(["pde", "arm", "mu", "width", "lr"]).agg(
        n=("seed", "nunique"), lr_pc=("lr_pc", "median"), threshold=("threshold", "first"),
        final_err=("final_err", "median")).reset_index().assign(R=lambda x: x.lr_pc / x.threshold)
    cell["pde"] = pd.Categorical(cell.pde, PDE_ORDER, ordered=True)
    cell = cell.sort_values(["arm", "width", "mu", "pde"]); cell.to_csv(out / "summary_by_cell_46.csv", index=False)
    L += ["## Per cell (median over 3 seeds of run medians over steps >= 1000); R = lr*pc_top / c*\n",
          cell.to_markdown(index=False, floatfmt=".3g"), "\n"]
    g1 = cell[cell.arm == "adam_moq"]
    L += ["## G1 (Adam + MoQ obeys 38/(1+2mu)): cells with R in [0.8, 1.25]: %d of %d (supported if >= 8 of 10)\n" % band(g1, 0.8, 1.25)]
    g2m, g2p = cell[cell.arm == "vyas_soap_moq_b90"], cell[cell.arm == "vyas_soap_b90"]
    L += ["## G2 (SOAP beta1 = 0.9): MoQ cells with R in [0.8, 1.25]: %d of %d; plain cells with R in [0.7, 1.25]: %d of %d "
          "(supported if >= 4 of 5 each)\n" % (band(g2m, 0.8, 1.25) + band(g2p, 0.7, 1.25))]
    w = cell[cell.width == 256]
    g3m, g3p = w[w.arm == "vyas_soap_moq"], w[w.arm == "vyas_soap"]
    L += ["## G3 (width 256): MoQ cells with R in [0.8, 1.25]: %d of %d; plain cells with R in [0.7, 1.25]: %d of %d "
          "(supported if >= 4 of 5 each)\n" % (band(g3m, 0.8, 1.25) + band(g3p, 0.7, 1.25))]
    # Universal law: every non-gated extrapolating EMA run from Stages 44-46 at lr 1e-3
    pool = [RL]
    if res44:
        pool.append(run_level(long_table([r for r in A44.load(res44) if r.get("phase") == "M_main"
                                          and r["arm"] in EMA_ARMS], 44)))
    if res45:
        pool.append(run_level(long_table([r for r in A44.load(res45) if r.get("phase") == "M_main"
                                          and r["arm"] in EMA_ARMS], 45)))
    U = pd.concat(pool, ignore_index=True)
    U = U[(U.lr == 1e-3) & U.arm.isin(EMA_ARMS)]
    U.to_csv(out / "universal_law_runs.csv", index=False)
    M = U[U.mu > 0]
    s = stats.linregress(np.log(M.threshold), np.log(M.lr_pc))
    ci = 1.96 * s.stderr
    L += [f"## Universal law: all MoQ runs (Adam/SOAP, beta1 0.9/0.95, mu 0.25-0.85, width 128/256; n = {len(M)}, "
          f"{M.threshold.nunique()} distinct c*): log-log slope {s.slope:.3f} [95% CI {s.slope - ci:.3f}, {s.slope + ci:.3f}], "
          f"r^2 {s.rvalue ** 2:.3f}; median lr*pc/c* = {np.median(M.lr_pc / M.threshold):.3f}, "
          f"10-90% [{np.quantile(M.lr_pc / M.threshold, 0.1):.3f}, {np.quantile(M.lr_pc / M.threshold, 0.9):.3f}] "
          "(supported if slope in [0.85, 1.15])\n"]
    by = U.groupby(["arm", "mu", "width"]).agg(n=("seed", "size"), c_star=("threshold", "first"),
                                               lr_pc_median=("lr_pc", "median"),
                                               ratio_median=("R", "median")).reset_index().sort_values("c_star")
    L += ["All EMA configurations (lr 1e-3; incl. no-MoQ):\n", by.to_markdown(index=False, floatfmt=".3g"), "\n"]
    # Exploratory accuracy
    acc = U.groupby(["pde", "arm", "mu", "width"]).final_err.median().unstack("pde")
    acc = acc[[p for p in PDE_ORDER if p in acc.columns]]
    L += ["## Exploratory: rel-L2 medians (lr 1e-3)\n", acc.to_markdown(floatfmt=".3g"), "\n"]
    L += [f"Power-iteration convergence (Stage 46): median {D.conv.median():.2e}, 90th pct {D.conv.quantile(0.9):.2e}\n"]
    (out / "STAGE46_RESULTS.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(*sys.argv[1:])
