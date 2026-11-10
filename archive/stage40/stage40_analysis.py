"""Stage 40/41 analysis (preregistered in stage40/STAGE40_41_PROTOCOL.md).

Usage: python stage40_analysis.py <results.jsonl> <out_dir> [<stage39_results.jsonl>]

Phases handled (whichever are present):
  T_tune     learning-rate tuning (Stage 40)            -> lr table + selected lr per (arm, pde)
  V_confirm  confirmation at tuned lr, fresh seeds      -> paired families F1-F10 with Holm
  K_noise    collocation reuse K in {1,5} (Stage 41)    -> MoQ gain vs K (+ K=20 from Stage 39 if given)
  M_dose     MoQ coefficient mu dose-response           -> error vs mu (+ mu=0/0.85 from Stage 39 if given)
  L_long     20k-step horizon                           -> curves, ranking stability 5k vs 20k
Conventions as Stage 39: primary = log10 rel-L2; non-finite -> rel-L2 = 10; exact Wilcoxon; Holm over PDEs.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PDE_ORDER = ["poisson", "burgers", "kovasznay", "allen_cahn", "helmholtz"]
FAMILIES = {
    "F1_paper_claim_P3_vs_P0": ("P3_paper_soap_moq", "P0_paper_soap"),
    "F2_velocity_P1_vs_P0": ("P1_paper_velocity_only", "P0_paper_soap"),
    "F3_extrap_P2_vs_P0": ("P2_paper_extrap_only", "P0_paper_soap"),
    "F4_extrap_given_velocity_P3_vs_P1": ("P3_paper_soap_moq", "P1_paper_velocity_only"),
    "F6_vyas_soap_vs_adam": ("vyas_soap", "adam"),
    "F7_vyas_moq_vs_vyas": ("vyas_soap_moq", "vyas_soap"),
    "F8_P3_vs_vyas_soap": ("P3_paper_soap_moq", "vyas_soap"),
    "F9_P3_vs_adam": ("P3_paper_soap_moq", "adam"),
    "F10_P0_vs_adam": ("P0_paper_soap", "adam"),
}


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, idx in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[idx])); adj[idx] = run
    return adj


def load(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    for c in ("lr", "mu"):
        if c not in df:
            df[c] = None
    df["finite"] = df["rel_l2"].apply(lambda v: isinstance(v, float) and math.isfinite(v))
    df["log_err"] = np.where(df["finite"], np.log10(df["rel_l2"].where(df["finite"], 1.0).astype(float)), 1.0)
    return df, rows


def paired_vals(x, y):
    d = x - y
    w = stats.wilcoxon(x, y).pvalue if (d != 0).any() else 1.0
    return dict(n=len(d), wins=int((d < 0).sum()), geo_ratio=float(10 ** d.mean()), p_wilcoxon=float(w),
                p_t_log=float(stats.ttest_rel(x, y).pvalue) if len(d) > 2 else float("nan"))


def md(df, **kw):
    try:
        return df.to_markdown(**kw)
    except Exception:
        return df.to_string()


def tuning(df, L, out):
    T = df[df.phase == "T_tune"]
    if not len(T):
        return None
    tab = T.groupby(["pde", "arm", "lr"]).agg(finite=("finite", "sum"), n=("finite", "size"),
                                             median_log=("log_err", "median")).reset_index()
    tab.to_csv(out / "tuning_table.csv", index=False)
    sel = select_lr(T)
    pd.DataFrame([dict(pde=k[0], arm=k[1], lr=v) for k, v in sel.items()]).to_csv(out / "selected_lr.csv", index=False)
    wide = tab.assign(cell=tab.apply(lambda r: f"{10 ** r.median_log:.3g}" + ("" if r.finite == r.n else f" ({int(r.n - r.finite)}f)"), axis=1))
    L += ["## Stage 40 tuning: median rel-L2 by learning rate (Nf = N failed runs)\n"]
    for pde in PDE_ORDER:
        sub = wide[wide.pde == pde].pivot(index="arm", columns="lr", values="cell")
        L += [f"### {pde}\n", md(sub), "\n"]
    s = pd.DataFrame([dict(pde=k[0], arm=k[1], lr=v) for k, v in sel.items()]).pivot(index="arm", columns="pde", values="lr")
    L += ["## Selected learning rate per (arm, PDE)\n", md(s), "\n"]
    # Is the selected lr on the edge of the grid? (signals the grid was too narrow)
    grid = sorted(T.lr.dropna().unique())
    edge = [(k, v) for k, v in sel.items() if v in (grid[0], grid[-1])]
    L += [f"Selected lr on grid edge ({grid[0]} or {grid[-1]}): {len(edge)} of {len(sel)} cells: {edge}\n"]
    return sel


def select_lr(T):
    """Preregistered rule: per (arm, pde) maximise #finite tuning runs, tie-break lowest
    median log10 error; remaining ties -> the smaller lr."""
    sel = {}
    for (pde, arm), g in T.groupby(["pde", "arm"]):
        best = None
        for lr, h in g.groupby("lr"):
            score = (int(h.finite.sum()), -float(h.log_err.median()), -lr)
            if best is None or score > best[0]:
                best = (score, lr)
        sel[(pde, arm)] = float(best[1])
    return sel


def confirm(df, L, out):
    V = df[df.phase == "V_confirm"]
    if not len(V):
        return
    med = V.groupby(["arm", "pde"])["rel_l2"].median().unstack()[[p for p in PDE_ORDER if p in set(V.pde)]]
    L += ["## Stage 40 confirmation at tuned lr: median rel-L2 (step 5000)\n", md(med, floatfmt=".4g"), "\n"]
    recs = []
    for fam, (a, b) in FAMILIES.items():
        rs = []
        for pde in PDE_ORDER:
            s = V[V.pde == pde].pivot_table(index="seed", columns="arm", values="log_err")
            if a in s and b in s:
                s = s[[a, b]].dropna()
                if len(s) >= 3:
                    rs.append(dict(family=fam, pde=pde, treatment=a, baseline=b, **paired_vals(s[a], s[b])))
        if rs:
            for r, h in zip(rs, holm([r["p_wilcoxon"] for r in rs])):
                r["p_holm"] = float(h)
                r["verdict"] = ("treatment better" if r["geo_ratio"] < 1 else "baseline better") if h < 0.05 else "n.s."
            recs += rs
    F = pd.DataFrame(recs)
    F.to_csv(out / "confirm_families_holm.csv", index=False)
    for fam in F.family.unique():
        L += [f"### {fam}  (geo_ratio<1: treatment lower error)\n",
              md(F[F.family == fam][["pde", "n", "wins", "geo_ratio", "p_wilcoxon", "p_holm", "verdict"]], index=False, floatfmt=".4g"), "\n"]
    div = V.groupby(["pde", "arm"]).apply(lambda g: f"{int((~g.finite).sum())}/{len(g)}").unstack()
    L += ["### Failed runs\n", md(div), "\n"]


def k_noise(df, df39, L, out):
    K = df[df.phase == "K_noise"]
    if not len(K):
        return
    if df39 is not None:
        ref = df39[(df39.phase == "B_main") & (df39.K == 20) & df39.pde.isin(K.pde.unique()) & df39.arm.isin(K.arm.unique())
                   & df39.seed.isin(K.seed.unique()) & df39.steps.isin(K.steps.unique())]  # pair only equal budgets
        K = pd.concat([K, ref])
    recs = []
    for (pde, k), g in K.groupby(["pde", "K"]):
        s = g.pivot_table(index="seed", columns="arm", values="log_err")
        for a, b, name in [("vyas_soap_moq", "vyas_soap", "Vyas MoQ gain"), ("P3_paper_soap_moq", "P0_paper_soap", "paper MoQ gain")]:
            if a in s and b in s:
                ss = s[[a, b]].dropna()
                r = paired_vals(ss[a], ss[b])
                recs.append(dict(pde=pde, K=int(k), contrast=name, moq_gain=1 / r["geo_ratio"], **r))
    R = pd.DataFrame(recs)
    for (pde, c), idx in R.groupby(["pde", "contrast"]).groups.items():
        R.loc[idx, "p_holm_over_K"] = holm(R.loc[idx, "p_wilcoxon"].values)
    R.to_csv(out / "k_noise_moq_gain.csv", index=False)
    L += ["## Stage 41 noise test: MoQ gain = err(no-MoQ)/err(MoQ) (geo-mean), by collocation reuse K\n",
          "(paper Table 2 reports gains of 1.1–6.5x growing with K; gain>1 means MoQ helps)\n",
          md(R[["contrast", "pde", "K", "n", "wins", "moq_gain", "p_wilcoxon", "p_holm_over_K"]].sort_values(["contrast", "pde", "K"]), index=False, floatfmt=".4g"), "\n"]
    # trend test: Spearman of per-seed log gain vs K
    tr = []
    for (pde, c), g in R.groupby(["pde", "contrast"]):
        tr.append(dict(pde=pde, contrast=c, gains_by_K=dict(zip(g.K, np.round(g.moq_gain, 3)))))
    L += ["Gain by K: " + json.dumps(tr) + "\n"]
    med = K.groupby(["pde", "arm", "K"])["rel_l2"].median().unstack("K")
    L += ["Median rel-L2 by K:\n", md(med, floatfmt=".4g"), "\n"]


def dose(df, df39, L, out):
    M = df[df.phase == "M_dose"].copy()
    if not len(M):
        return
    M["mu_eff"] = M["mu"].astype(float)
    parts = [M]
    if df39 is not None:
        b = df39[(df39.phase == "B_main") & df39.pde.isin(M.pde.unique()) & df39.seed.isin(M.seed.unique())
                 & df39.steps.isin(M.steps.unique())].copy()  # pair only equal budgets
        m85 = b[b.arm.isin(M.arm.unique())].assign(mu_eff=0.85)
        z = b[b.arm.isin(["vyas_soap", "P0_paper_soap"])].copy()
        z["arm"] = z["arm"].map({"vyas_soap": "vyas_soap_moq", "P0_paper_soap": "P3_paper_soap_moq"})
        z["mu_eff"] = 0.0  # mu=0 of the MoQ arm is exactly the baseline arm (verified identity)
        z = z[z.arm.isin(M.arm.unique())]
        parts += [m85, z]
    D = pd.concat(parts)
    tab = D.groupby(["pde", "arm", "mu_eff"]).agg(n=("seed", "size"), median=("rel_l2", "median"),
                                                 geo=("log_err", lambda v: 10 ** v.mean()), failed=("finite", lambda f: int((~f).sum()))).reset_index()
    tab.to_csv(out / "mu_dose_response.csv", index=False)
    rho = []
    for (pde, arm), g in D.groupby(["pde", "arm"]):
        r = stats.spearmanr(g.mu_eff, g.log_err)
        rho.append(dict(pde=pde, arm=arm, spearman_rho=float(r.statistic), p=float(r.pvalue), n=len(g)))
    L += ["## Stage 41 mu dose-response (mu=0 is the no-MoQ baseline; mu=0.85 from Stage 39 if provided)\n",
          md(tab, index=False, floatfmt=".4g"), "\nSpearman (mu vs log error, per-run; descriptive):\n", md(pd.DataFrame(rho), index=False, floatfmt=".3g"), "\n"]


def long_h(df, L, out):
    Lh = df[df.phase == "L_long"]
    if not len(Lh):
        return
    cur = []
    for _, r in Lh.iterrows():
        for k, v in (r["curve"] or {}).items():
            cur.append(dict(pde=r.pde, arm=r.arm, seed=r.seed, step=int(k), rel_l2=v))
    C = pd.DataFrame(cur)
    C.to_csv(out / "long_horizon_curves.csv", index=False)
    med = C.groupby(["pde", "arm", "step"])["rel_l2"].median().unstack("step")
    L += ["## Stage 41 long horizon (20k steps): median rel-L2 by step\n", md(med, floatfmt=".3g"), "\n"]
    rk = []
    for pde, g in C[C.step.isin([5000, 20000])].groupby("pde"):
        m = g.groupby(["step", "arm"])["rel_l2"].median().unstack("step")
        rk.append(dict(pde=pde, rank_5k=list(m[5000].sort_values().index), rank_20k=list(m[20000].sort_values().index),
                       same_order=list(m[5000].sort_values().index) == list(m[20000].sort_values().index)))
    L += ["Ranking stability 5k vs 20k:\n", md(pd.DataFrame(rk), index=False), "\n"]


def main(res, out_dir, res39=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df, rows = load(res)
    df39 = load(res39)[0] if res39 else None
    L = ["# Stage 40/41 results (auto-generated)\n"]
    tuning(df, L, out)
    confirm(df, L, out)
    k_noise(df, df39, L, out)
    dose(df, df39, L, out)
    long_h(df, L, out)
    (out / "STAGE40_41_RESULTS.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
