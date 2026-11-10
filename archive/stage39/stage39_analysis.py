"""Stage 39 analysis (preregistered; see STAGE39_PROTOCOL.md).

Usage:  python stage39_analysis.py <results.jsonl> <out_dir>

Primary endpoint: log10 terminal relative L2 at step 5000 (Kovasznay: velocity
(u,v); the paper's joint (u,v,p) metric is reported as secondary).
Paired by seed (identical init + collocation schedule across arms).
Tests: two-sided Wilcoxon signed-rank (exact, primary) and paired t on log10 (secondary).
Non-finite runs: assigned log10 error = +1 (rel L2 = 10, worse than any finite run)
for rank tests, and counted separately (divergence rate).
Holm step-down within each preregistered family across the 5 PDEs.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

FAMILIES = {
    # name: (treatment, baseline, description)
    "F1_paper_claim_P3_vs_P0": ("P3_paper_soap_moq", "P0_paper_soap", "Paper's claim in its own formulation: SOAP+MoQ vs SOAP"),
    "F2_mech_velocity_P1_vs_P0": ("P1_paper_velocity_only", "P0_paper_soap", "Heavy-ball velocity alone"),
    "F3_mech_extrap_P2_vs_P0": ("P2_paper_extrap_only", "P0_paper_soap", "Gradient extrapolation alone"),
    "F4_mech_extrap_given_velocity_P3_vs_P1": ("P3_paper_soap_moq", "P1_paper_velocity_only", "Extrapolation added on top of velocity"),
    "F5_steplen_control_P1_vs_P0b": ("P1_paper_velocity_only", "P0b_paper_soap_lr_matched", "Velocity vs step-size-matched no-momentum"),
    "F6_vyas_soap_vs_adam": ("vyas_soap", "adam", "Vyas SOAP vs Adam"),
    "F7_vyas_moq_vs_vyas": ("vyas_soap_moq", "vyas_soap", "Gradient-extrapolation MoQ on Vyas SOAP"),
    "F8_best_paper_vs_vyas": ("P3_paper_soap_moq", "vyas_soap", "Paper SOAP+MoQ vs Vyas SOAP"),
}
GROUP = {"poisson": "G1_paper", "burgers": "G1_paper", "kovasznay": "G1_paper",
         "allen_cahn": "G2_extension", "helmholtz": "G2_extension"}
PDE_ORDER = ["poisson", "burgers", "kovasznay", "allen_cahn", "helmholtz"]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, min(1.0, (m - i) * p[idx]))
        adj[idx] = run
    return adj


def load(path):
    rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
    df = pd.DataFrame(rows)
    df["finite"] = df["rel_l2"].apply(lambda v: v is not None and isinstance(v, float) and math.isfinite(v))
    df["log_err"] = np.where(df["finite"], np.log10(df["rel_l2"].where(df["finite"], 1.0).astype(float)), 1.0)
    return df, rows


def paired(df, pde, a, b):
    s = df[df.pde == pde].pivot_table(index="seed", columns="arm", values="log_err")
    if a not in s or b not in s:
        return None
    s = s[[a, b]].dropna()
    n = len(s)
    if n < 3:
        return None
    d = s[a] - s[b]
    w = stats.wilcoxon(s[a], s[b], zero_method="wilcox", alternative="two-sided") if (d != 0).any() else None
    t = stats.ttest_rel(s[a], s[b])
    return dict(n=n, wins=int((d < 0).sum()), geo_ratio=float(10 ** d.mean()),
                median_ratio=float(10 ** d.median()), p_wilcoxon=float(w.pvalue) if w else 1.0,
                p_t_log=float(t.pvalue), dz=float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else float("nan"))


def main(res_path, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    df, rows = load(res_path)
    main_df = df[df.phase == "B_main"].copy()
    lines = ["# Stage 39 results (auto-generated)\n"]

    # ---- pilot / damping selection
    pil = df[df.phase == "A_pilot"]
    if len(pil):
        tab = pil.groupby(["arm", "damping"]).agg(finite=("finite", "sum"), n=("finite", "size"),
                                                  mean_log=("log_err", "mean")).reset_index()
        tab.to_csv(out / "pilot_damping_table.csv", index=False)
        lines += ["## Phase A damping pilot\n", tab.to_markdown(index=False), "\n"]

    if not len(main_df):
        (out / "STAGE39_RESULTS.md").write_text("\n".join(lines))
        return

    # ---- descriptive table
    desc = main_df.groupby(["pde", "arm"]).agg(
        n=("seed", "size"), finite=("finite", "sum"),
        median=("rel_l2", lambda v: float(np.nanmedian(v.astype(float)))),
        geo_mean=("log_err", lambda v: float(10 ** v.mean())),
        q25=("rel_l2", lambda v: float(np.nanpercentile(v.astype(float), 25)) if np.isfinite(v.astype(float)).any() else float("nan")),
        q75=("rel_l2", lambda v: float(np.nanpercentile(v.astype(float), 75)) if np.isfinite(v.astype(float)).any() else float("nan")),
    ).reset_index()
    desc["pde"] = pd.Categorical(desc.pde, PDE_ORDER, ordered=True)
    desc = desc.sort_values(["pde", "arm"])
    desc.to_csv(out / "descriptive_by_pde_arm.csv", index=False)
    wide = desc.pivot(index="arm", columns="pde", values="median")
    lines += ["## Median terminal relative L2 (step 5000)\n", wide.to_markdown(floatfmt=".4g"), "\n"]

    # Kovasznay joint (paper metric)
    kj = main_df[main_df.pde == "kovasznay"].groupby("arm")["joint_uvp_l2"].median()
    lines += ["## Kovasznay joint (u,v,p) median (paper's metric)\n", kj.to_frame().to_markdown(floatfmt=".4g"), "\n"]

    # ---- paired families with Holm
    allrows = []
    for fam, (a, b, desc_) in FAMILIES.items():
        recs = []
        for pde in PDE_ORDER:
            r = paired(main_df, pde, a, b)
            if r:
                recs.append(dict(family=fam, description=desc_, pde=pde, group=GROUP[pde], treatment=a, baseline=b, **r))
        if not recs:
            continue
        ph = holm([r["p_wilcoxon"] for r in recs])
        for r, h in zip(recs, ph):
            r["p_holm"] = float(h)
            r["verdict"] = ("treatment better" if r["geo_ratio"] < 1 else "baseline better") if h < 0.05 else "no significant difference"
        allrows += recs
    fam_df = pd.DataFrame(allrows)
    fam_df.to_csv(out / "paired_families_holm.csv", index=False)
    for fam in fam_df.family.unique():
        sub = fam_df[fam_df.family == fam][["pde", "n", "wins", "geo_ratio", "dz", "p_wilcoxon", "p_t_log", "p_holm", "verdict"]]
        lines += [f"## {fam}: {FAMILIES[fam][2]}\n(geo_ratio < 1 means treatment has lower error; wins = seeds where treatment better)\n",
                  sub.to_markdown(index=False, floatfmt=".4g"), "\n"]

    # ---- divergence
    div = main_df.groupby(["pde", "arm"]).apply(lambda g: f"{int((~g.finite).sum())}/{len(g)}").unstack()
    lines += ["## Non-finite / blow-up runs\n", div.to_markdown(), "\n"]

    # ---- MoQ mechanism telemetry
    tel = []
    for r in rows:
        if r.get("phase") != "B_main":
            continue
        for t in r.get("telemetry") or []:
            tel.append(dict(pde=r["pde"], arm=r["arm"], seed=r["seed"], **t))
    if tel:
        T = pd.DataFrame(tel)
        T.to_csv(out / "telemetry_long.csv", index=False)
        agg = T.groupby(["pde", "arm", "batch_boundary"]).agg(
            cos_lag1=("cos_lag1", "median"), moq_norm_ratio=("moq_norm_ratio", "median"),
            cos_moq_raw=("cos_moq_raw", "median"), update_norm=("update_norm", "median"),
            grad_norm=("grad_norm", "median")).reset_index()
        if "precond_aniso_max" in T:
            an = T.groupby(["pde", "arm"])["precond_aniso_max"].median().rename("aniso_median")
            agg = agg.merge(an.reset_index(), on=["pde", "arm"], how="left")
        agg.to_csv(out / "telemetry_summary.csv", index=False)
        lines += ["## MoQ geometry telemetry (medians; batch_boundary=1 is the first step on a freshly sampled collocation batch)\n",
                  agg.to_markdown(index=False, floatfmt=".3g"), "\n"]

    # ---- budget dependence: error at 1000 vs 5000
    cur = []
    for r in rows:
        if r.get("phase") == "B_main" and r.get("curve"):
            for k, v in r["curve"].items():
                cur.append(dict(pde=r["pde"], arm=r["arm"], seed=r["seed"], step=int(k), rel_l2=v))
    if cur:
        C = pd.DataFrame(cur)
        C.to_csv(out / "learning_curves_long.csv", index=False)
        med = C.groupby(["pde", "arm", "step"])["rel_l2"].median().unstack("step")
        lines += ["## Median learning curves (rel L2 by step)\n", med.to_markdown(floatfmt=".3g"), "\n"]

    (out / "STAGE39_RESULTS.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
