"""Stage 42 analysis (preregistered in stage42/STAGE42_PROTOCOL.md).

Usage: python stage42_analysis.py <stage42 results.jsonl> <out_dir> [<stage40 results.jsonl>]

Phases:
  E_edge_tune / E_edge_confirm : lr grid-edge extension and re-confirmation (with Stage 40 data: verdict changes)
  D_mu_lr                      : mu x lr surface for Vyas SOAP (+MoQ); paired mu vs mu=0 at equal lr
Diagnostics: loss components at step 5000 and error-by-time, by mu (mechanism of the mu=0.85 harm).
Conventions as Stages 39/40: log10 rel-L2; non-finite -> 10; exact Wilcoxon; Holm.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "stage40"))
sys.path.insert(0, str(HERE))
import stage40_analysis as AN  # noqa: E402  (load, paired_vals, holm, select_lr, FAMILIES, md)

PDE_ORDER = AN.PDE_ORDER


def mu_of(r):
    if r["arm"] == "vyas_soap":
        return 0.0
    return float(r["mu"]) if r.get("mu") is not None else 0.85


def edge(df, df40, L, out, edge_data):
    E = df[df.phase == "E_edge_tune"]
    if not len(E):
        return
    old = pd.DataFrame(edge_data["tuning_records"]).assign(phase="T_tune")
    comb = pd.concat([old, E[["pde", "arm", "lr", "seed", "finite", "log_err"]].assign(phase="E_edge_tune")])
    new_sel = AN.select_lr(comb)
    rows = []
    for c in edge_data["edge_cells"]:
        k = (c["pde"], c["arm"])
        rows.append(dict(pde=c["pde"], arm=c["arm"], stage40_lr=c["selected"], new_lr=new_sel[k],
                         changed=new_sel[k] != c["selected"],
                         still_on_edge=new_sel[k] == comb[(comb.pde == c["pde"]) & (comb.arm == c["arm"])].lr.agg("min" if c["direction"] == "down" else "max")))
    R = pd.DataFrame(rows)
    R.to_csv(out / "edge_reselection.csv", index=False)
    L += ["## A. lr grid-edge extension: reselection over the extended grid\n", AN.md(R, index=False), "\n"]
    tab = comb.groupby(["pde", "arm", "lr"]).agg(finite=("finite", "sum"), n=("finite", "size"), median_log=("log_err", "median")).reset_index()
    tab["median_rel_l2"] = 10 ** tab.median_log
    L += ["Extended tuning table (Stage 40 + Stage 42 edge runs):\n", AN.md(tab.drop(columns="median_log"), index=False, floatfmt=".4g"), "\n"]
    C = df[df.phase == "E_edge_confirm"]
    if len(C) and df40 is not None:
        V = df40[df40.phase == "V_confirm"].copy()
        changed = {(r.pde, r.arm) for r in R.itertuples() if r.changed}
        keep = ~V.apply(lambda r: (r.pde, r.arm) in changed, axis=1)
        V2 = pd.concat([V[keep], C])
        comp = []
        for fam, (a, b) in AN.FAMILIES.items():
            for tag, D in (("stage40", V), ("with_edge_fix", V2)):
                rs = []
                for p in PDE_ORDER:
                    s = D[D.pde == p].pivot_table(index="seed", columns="arm", values="log_err")
                    if a in s and b in s:
                        s = s[[a, b]].dropna()
                        rs.append((p, AN.paired_vals(s[a], s[b])))
                ph = AN.holm([r["p_wilcoxon"] for _, r in rs])
                for (p, r), h in zip(rs, ph):
                    comp.append(dict(family=fam, pde=p, version=tag, geo_ratio=r["geo_ratio"], wins=r["wins"], p_holm=h,
                                     verdict=("T" if r["geo_ratio"] < 1 else "B") if h < 0.05 else "-"))
        Cm = pd.DataFrame(comp).pivot_table(index=["family", "pde"], columns="version", values="verdict", aggfunc="first")
        Cm.to_csv(out / "stage40_verdicts_with_edge_fix.csv")
        ch = Cm[Cm["stage40"] != Cm["with_edge_fix"]]
        L += ["### Stage 40 family verdicts after substituting the re-confirmed edge cells (T = treatment better, B = baseline better, - = n.s.)\n",
              "Changed verdicts:\n", AN.md(ch) if len(ch) else "**None: every Stage 40 verdict is unchanged.**", "\n"]
        med = C.groupby(["pde", "arm", "lr"])["rel_l2"].median()
        L += ["Re-confirmation medians (seeds 300-309):\n", AN.md(med.to_frame(), floatfmt=".4g"), "\n"]


def mu_lr(df, L, out):
    D = df[df.phase == "D_mu_lr"].copy()
    if not len(D):
        return
    D["mu_eff"] = [mu_of(r) for r in D.to_dict("records")]
    med = D.groupby(["pde", "mu_eff", "lr"])["rel_l2"].median().unstack("lr")
    med.to_csv(out / "mu_lr_median_surface.csv")
    L += ["## B. mu x lr surface for Vyas SOAP (+MoQ): median rel-L2 at step 5000 (mu=0 is plain Vyas SOAP)\n", AN.md(med, floatfmt=".4g"), "\n"]
    recs = []
    for (pde, lr), g in D.groupby(["pde", "lr"]):
        s = g.pivot_table(index="seed", columns="mu_eff", values="log_err")
        if 0.0 not in s:
            continue
        rs = [(mu, AN.paired_vals(s[mu].dropna(), s[0.0][s[mu].dropna().index])) for mu in s.columns if mu != 0.0]
        for (mu, r), h in zip(rs, AN.holm([r["p_wilcoxon"] for _, r in rs])):
            recs.append(dict(pde=pde, lr=lr, mu=mu, wins=r["wins"], n=r["n"], ratio_vs_mu0=r["geo_ratio"], p_holm=h,
                             verdict=("MoQ better" if r["geo_ratio"] < 1 else "MoQ worse") if h < 0.05 else "n.s."))
    P = pd.DataFrame(recs)
    P.to_csv(out / "mu_vs_mu0_by_lr.csv", index=False)
    L += ["### Paired: each mu vs mu=0 at the SAME lr (Holm over mu within each PDE x lr)\n",
          AN.md(P, index=False, floatfmt=".4g"), "\n"]
    cons = P.groupby(["pde", "mu"]).agg(n_lr=("lr", "size"), better=("verdict", lambda v: int((v == "MoQ better").sum())),
                                        worse=("verdict", lambda v: int((v == "MoQ worse").sum())),
                                        median_ratio=("ratio_vs_mu0", "median")).reset_index()
    cons.to_csv(out / "mu_effect_consistency_across_lr.csv", index=False)
    L += ["### Consistency of the mu effect across the 4 learning rates\n", AN.md(cons, index=False, floatfmt=".3g"), "\n"]
    best = D.groupby(["pde", "mu_eff", "lr"])["log_err"].median().reset_index()
    best = best.loc[best.groupby(["pde", "mu_eff"]).log_err.idxmin()].assign(best_median_rel_l2=lambda x: 10 ** x.log_err).drop(columns="log_err")
    L += ["### Best lr per (PDE, mu) (descriptive; same seeds for selection and evaluation, so optimistic)\n", AN.md(best, index=False, floatfmt=".4g"), "\n"]


def mechanism(rows, L, out):
    recs, ebt = [], []
    for r in rows:
        if r.get("phase") != "D_mu_lr" or r.get("status") != "OK":
            continue
        mu = mu_of(r)
        c = (r.get("loss_components") or {}).get(str(r["steps"]))
        if c and "error" not in c:
            recs.append(dict(pde=r["pde"], lr=r["lr"], mu=mu, seed=r["seed"], rel_l2=r["rel_l2"], **c))
        if r.get("error_by_time"):
            for i, e in enumerate(r["error_by_time"]):
                ebt.append(dict(pde=r["pde"], lr=r["lr"], mu=mu, seed=r["seed"], t_bin=i, rel_l2=e))
    if not recs:
        return
    C = pd.DataFrame(recs)
    C.to_csv(out / "loss_components_final.csv", index=False)
    comp_cols = [c for c in C.columns if c not in ("pde", "lr", "mu", "seed", "rel_l2")]
    g = C.groupby(["pde", "lr", "mu"])[comp_cols].median()
    L += ["## C. Mechanism: unweighted loss components at step 5000 (median)\n", AN.md(g, floatfmt=".3g"), "\n"]
    # Which component tracks the mu effect? per (pde, lr, seed): delta log component vs delta log error, mu=0.85 vs 0
    lines = []
    for pde, gp in C.groupby("pde"):
        a = gp[gp.mu == 0.85].set_index(["lr", "seed"]); b = gp[gp.mu == 0.0].set_index(["lr", "seed"])
        idx = a.index.intersection(b.index)
        if len(idx) < 5:
            continue
        de = np.log10(a.loc[idx, "rel_l2"]) - np.log10(b.loc[idx, "rel_l2"])
        for c in [c for c in comp_cols if c in a and a[c].notna().all()]:
            dc = np.log10(a.loc[idx, c] + 1e-30) - np.log10(b.loc[idx, c] + 1e-30)
            from scipy import stats
            rho = stats.spearmanr(dc, de)
            lines.append(dict(pde=pde, component=c, median_ratio_mu085_vs_mu0=float(10 ** dc.median()),
                              spearman_with_error_change=float(rho.statistic), p=float(rho.pvalue), n=len(idx)))
    if lines:
        T = pd.DataFrame(lines)
        T.to_csv(out / "component_tracks_mu_effect.csv", index=False)
        L += ["### Which loss term moves with the mu=0.85 effect? (paired over lr x seed; ratio>1: term larger with MoQ)\n",
              AN.md(T, index=False, floatfmt=".3g"), "\n"]
    if ebt:
        E = pd.DataFrame(ebt)
        E.to_csv(out / "error_by_time.csv", index=False)
        tb = E.groupby(["pde", "mu", "t_bin"])["rel_l2"].median().unstack("t_bin")
        L += ["### Error by time slice (10 equal bins of t; median over lr x seed)\n", AN.md(tb, floatfmt=".3g"), "\n"]


def main(res, out_dir, res40=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    df, rows = AN.load(res)
    df40 = AN.load(res40)[0] if res40 else None
    edge_data = json.loads((Path(res).parent / "stage40_edge_tuning_data.json").read_text()) \
        if (Path(res).parent / "stage40_edge_tuning_data.json").exists() else json.loads((HERE / "stage40_edge_tuning_data.json").read_text())
    L = ["# Stage 42 results (auto-generated)\n"]
    edge(df, df40, L, out, edge_data)
    mu_lr(df, L, out)
    mechanism(rows, L, out)
    (out / "STAGE42_RESULTS.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
