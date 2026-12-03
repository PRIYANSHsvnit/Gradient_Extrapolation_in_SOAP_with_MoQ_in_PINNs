"""Stage 47 analysis (registered in stage47/STAGE47_PROTOCOL.md).

Usage:
  python stage47_analysis.py A <stage47a results.jsonl> <out_dir>
  python stage47_analysis.py B <stage47b results.jsonl> <out_dir> [<stage44> <stage45> <stage46> results.jsonl]
  python stage47_analysis.py C <stage47c results.jsonl> <out_dir> [<stage44> <stage47b> results.jsonl]

Conventions (as Stages 39-46): outcome = log10 rel-L2 (kovasznay01: the source's joint (u,v,p) rel-L2); non-finite or
failed runs -> rel-L2 = 10; exact two-sided Wilcoxon on paired seeds; Holm within each family.
Operating point: per run, median over diagnostic steps >= 1000 of lr * lambda_max(P^-1/2 H P^-1/2); R = that / c*.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
for d in ("stage44", "stage46"):
    sys.path.append(str(HERE.parent / d))
sys.path.append(str(HERE))
import stage44_analysis as A44  # noqa: E402
import stage46_analysis as A46  # noqa: E402

PDES_A = ["poisson", "burgers", "kovasznay01"]
PDES = ["poisson", "burgers", "kovasznay", "allen_cahn", "helmholtz"]
LAMBDA = {"P0_paper_soap": 0.1, "P3_paper_soap_moq": 0.3}
# P3 reconstruction variants: name -> (damping, paper_kw). One change at a time from base.
VARIANTS = {"base": (0.3, {}), "lam01": (0.1, {}), "lam1": (1.0, {}),
            "b2_099": (0.3, {"beta2": 0.99}), "b2_0999": (0.3, {"beta2": 0.999}),
            "F1": (0.3, {"precondition_frequency": 1}), "F100": (0.3, {"precondition_frequency": 100}),
            "diag_small": (0.3, {"diag_small": 3})}
LR_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
LR_GRID_P3 = [3e-4, 1e-3, 3e-3, 1e-2]
BASE_ARMS_A = ["adam", "vyas_soap", "vyas_soap_moq", "P0_paper_soap"]


# ============================================================================ common
GATED_ARMS = ("vyas_soap_moq_shrink", "vyas_soap_moq_flip", "vyas_soap_moq_allgate")


def mu_of(arm, mu):
    """Extrapolation coefficient actually used (None -> 0.85 default); 0 for arms without extrapolation. Gated arms
    extrapolate with mu but are not EMA-law arms (their thresholds are simulated), so A46.eff_mu returns 0 for them."""
    if arm in GATED_ARMS:
        return 0.85 if mu is None else float(mu)
    return A46.eff_mu(arm, mu)


def threshold_of(r):
    """c* for a run; vyas_soap_b1x (47D) uses its run-level beta1 (no extrapolation)."""
    if r["arm"] == "vyas_soap_b1x":
        b = float(r["beta1"]); return 2 * (1 + b) / (1 - b)
    return A46.threshold(r["arm"], r.get("mu"))


def load(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]


def outcome(r):
    v = r.get("joint_uvp_l2") if r["pde"] == "kovasznay01" else r.get("rel_l2")
    ok = r.get("status") == "OK" and isinstance(v, (int, float)) and math.isfinite(v)
    return (float(v) if ok else 10.0), ok


def frame(rows):
    D = []
    for r in rows:
        e, ok = outcome(r)
        D.append(dict(phase=r.get("phase"), pde=r["pde"], arm=r["arm"], variant=r.get("variant"), seed=r["seed"],
                      lr=r.get("lr") if r.get("lr") is not None else 1e-3, mu=mu_of(r["arm"], r.get("mu")),
                      width=r.get("width", 128), wc=r.get("wc", 20.0) or 20.0, arch=r.get("arch", "mlp") or "mlp",
                      err=e, finite=ok, log_err=math.log10(e), status=r.get("status")))
    return pd.DataFrame(D)


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for i, idx in enumerate(o):
        run = max(run, min(1.0, (m - i) * p[idx])); adj[idx] = run
    return adj


def paired(x, y):
    """x, y: aligned arrays of log10 errors (same seeds). Exact two-sided Wilcoxon."""
    d = np.asarray(x) - np.asarray(y)
    if not (d != 0).any():
        p = 1.0
    else:
        try:
            p = float(stats.wilcoxon(x, y, method="exact").pvalue)
        except Exception:
            p = float(stats.wilcoxon(x, y).pvalue)
    return dict(n=len(d), wins=int((d < 0).sum()), geo_ratio=float(10 ** d.mean()), p=p)


def family(D, name, sel_a, sel_b, pdes, L, recs):
    """sel_a/sel_b: functions DataFrame -> subset for one arm; paired on (pde, seed); Holm over pdes."""
    rs = []
    for pde in pdes:
        a = sel_a(D[D.pde == pde]).set_index("seed").log_err
        b = sel_b(D[D.pde == pde]).set_index("seed").log_err
        if a.index.duplicated().any() or b.index.duplicated().any():
            raise ValueError(f"{name}/{pde}: more than one run per seed in an arm (selection bug)")
        common = sorted(set(a.index) & set(b.index))
        if len(common) >= 5:
            rs.append(dict(family=name, pde=pde, **paired(a.loc[common].values, b.loc[common].values)))
    for r, h in zip(rs, holm([r["p"] for r in rs])):
        r["p_holm"] = float(h)
        r["verdict"] = ("first better" if r["geo_ratio"] < 1 else "first worse") if h < 0.05 else "n.s."
    recs += rs
    if rs:
        L += [f"### {name}  (geo_ratio < 1: first arm has lower error)\n",
              pd.DataFrame(rs)[["pde", "n", "wins", "geo_ratio", "p", "p_holm", "verdict"]].to_markdown(index=False, floatfmt=".4g"), "\n"]
    return rs


def boot_slope(x, y, groups_a, groups_b=None, B=20000, seed=20261202):
    """Cluster bootstrap of the OLS slope: resample levels of groups_a (and independently groups_b; a row is kept with
    the multiplicity of its (a, b) cell)."""
    rng = np.random.default_rng(seed)
    x, y = np.asarray(x), np.asarray(y)
    ga = np.asarray(groups_a); la = np.unique(ga)
    gb = np.asarray(groups_b) if groups_b is not None else np.zeros(len(x)); lb = np.unique(gb)
    idx = {(a, b): np.where((ga == a) & (gb == b))[0] for a in la for b in lb}
    out = []
    for _ in range(B):
        pa = rng.choice(la, len(la)); pb = rng.choice(lb, len(lb))
        ii = np.concatenate([idx[(a, b)] for a in pa for b in pb])
        if len(ii) > 2 and np.ptp(x[ii]) > 0:
            out.append(np.polyfit(x[ii], y[ii], 1)[0])
    return np.percentile(out, [2.5, 97.5])


def ols(x, y):
    s = stats.linregress(x, y); t = stats.t.ppf(0.975, len(x) - 2)
    return s.slope, s.slope - t * s.stderr, s.slope + t * s.stderr, s.rvalue ** 2


def curv_runs(rows, stage):
    """One row per run with diagnostics: operating point (median over steps >= 1000) and R."""
    D = []
    for r in rows:
        late = [d["lr_used"] * d["pc_top"] for d in (r.get("curvature") or []) if "error" not in d and d["step"] >= 1000
                and isinstance(d.get("pc_top"), float) and math.isfinite(d["pc_top"])]
        if not late:
            continue
        e, ok = outcome(r)
        thr = threshold_of(r)
        D.append(dict(stage=stage, pde=r["pde"], arm=r["arm"], mu=mu_of(r["arm"], r.get("mu")),
                      width=r.get("width", 128), wc=r.get("wc", 20.0) or 20.0, arch=r.get("arch", "mlp") or "mlp",
                      lr=r.get("lr") if r.get("lr") is not None else 1e-3, seed=r["seed"], lr_pc=float(np.median(late)),
                      threshold=thr, R=float(np.median(late)) / thr, err=e, variant=r.get("variant")))
    return pd.DataFrame(D, columns=["stage", "pde", "arm", "mu", "width", "wc", "arch", "lr", "seed", "lr_pc",
                                    "threshold", "R", "err", "variant"])


def law_block(U, L, label):
    """Slope of log operating point on log threshold over extrapolating EMA runs, with dependence-aware intervals."""
    M = U[(U.mu > 0) & U.arm.isin(A46.EMA_ARMS)].reset_index(drop=True)
    if len(M) < 10 or M.threshold.nunique() < 2:
        L += [f"{label}: not enough extrapolation runs for a slope ({len(M)})\n"]; return None
    x, y = np.log(M.threshold.values), np.log(M.lr_pc.values)
    s, lo, hi, r2 = ols(x, y)
    c2 = boot_slope(x, y, M.pde.values, M.seed.values)
    cell = M.groupby(["arm", "mu", "width", "arch", "wc", "pde"]).agg(t=("threshold", "first"), v=("lr_pc", "median")).reset_index()
    s3, lo3, hi3, _ = ols(np.log(cell.t), np.log(cell.v))
    st = M.groupby(["arm", "mu", "width", "arch", "wc"]).agg(t=("threshold", "first"), v=("lr_pc", "median")).reset_index()
    s4 = ols(np.log(st.t), np.log(st.v)) if len(st) >= 3 and st.t.nunique() >= 2 else (float("nan"),) * 4
    L += [f"## {label}: law slope over {len(M)} extrapolation runs ({M.threshold.nunique()} distinct c*, "
          f"{M.seed.nunique()} seeds, {M.pde.nunique()} PDEs)\n",
          f"- OLS slope {s:.3f}, 95% CI [{lo:.3f}, {hi:.3f}], r^2 {r2:.3f} (supported if slope in [0.85, 1.15])",
          f"- two-way cluster bootstrap (PDEs x seeds): [{c2[0]:.3f}, {c2[1]:.3f}]",
          f"- seeds averaged within cells (n = {len(cell)}): slope {s3:.3f} [{lo3:.3f}, {hi3:.3f}]",
          f"- averaged to optimizer settings (n = {len(st)}): slope {s4[0]:.3f} [{s4[1]:.3f}, {s4[2]:.3f}]",
          f"- measured/predicted per run: median {np.median(M.R):.3f}, range {M.R.min():.3f}-{M.R.max():.3f}\n"]
    return s


def write(out, name, L):
    (out / name).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


# ============================================================================ 47A
def config_of(r_arm, r_variant):
    return f"P3:{r_variant}" if r_arm == "P3_paper_soap_moq" else r_arm


def select_lr(T):
    """Stage 40 rule per (pde, config): max #finite, then min median log10 error, then the smaller lr."""
    sel = {}
    for (pde, cfg), g in T.groupby(["pde", "cfg"]):
        best = None
        for lr, h in g.groupby("lr"):
            score = (int(h.finite.sum()), -float(h.log_err.median()), -lr)
            if best is None or score > best[0]:
                best = (score, lr, float(h.log_err.median()))
        sel[(pde, cfg)] = (float(best[1]), best[2])
    return sel


def p3_best(sel, pde):
    cands = [(v[1], cfg != "P3:base", cfg) for (p, cfg), v in sel.items() if p == pde and cfg.startswith("P3:")]
    return min(cands)[2] if cands else None


def tuning_frame(rows):
    T = frame([r for r in rows if r.get("phase") == "T_tune"])
    if len(T):
        T["cfg"] = [config_of(a, v) for a, v in zip(T.arm, T.variant)]
    return T


def confirm_plan(rows):
    """Run specs for V_confirm (deterministic function of the tuning results)."""
    T = tuning_frame(rows); sel = select_lr(T); plan = []
    for pde in PDES_A:
        best = p3_best(sel, pde)
        cfgs = BASE_ARMS_A + ["P3:base"] + ([best] if best and best != "P3:base" else [])
        for cfg in cfgs:
            if (pde, cfg) not in sel:
                continue
            lr = sel[(pde, cfg)][0]
            if cfg.startswith("P3:"):
                v = cfg[3:]; lam, kw = VARIANTS[v]
                plan.append(dict(pde=pde, arm="P3_paper_soap_moq", variant=v, damping=lam, paper_kw=kw or None, lr=lr))
            else:
                plan.append(dict(pde=pde, arm=cfg, variant=None, damping=LAMBDA.get(cfg), paper_kw=None, lr=lr))
    return plan


def main_A(res, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = load(res)
    L = ["# Stage 47A results (auto-generated; registered in STAGE47_PROTOCOL.md)\n",
         "Outcome: rel-L2 (kovasznay01: joint (u,v,p) rel-L2, the source's metric); failures scored 10.\n"]
    T = tuning_frame(rows)
    if not len(T):
        write(out, "STAGE47A_RESULTS.md", L + ["No tuning runs.\n"]); return
    sel = select_lr(T)
    tab = T.groupby(["pde", "cfg", "lr"]).agg(n=("finite", "size"), finite=("finite", "sum"), med=("err", "median")).reset_index()
    tab.to_csv(out / "tuning_table.csv", index=False)
    L += ["## Tuning (seeds 600-602): median outcome by learning rate (f = failed runs)\n"]
    for pde in PDES_A:
        t = tab[tab.pde == pde].assign(cell=lambda x: [f"{m:.3g}" + ("" if f == n else f" ({n - f}f)") for m, f, n in zip(x.med, x.finite, x.n)])
        L += [f"### {pde}\n", t.pivot(index="cfg", columns="lr", values="cell").to_markdown(), "\n"]
    S = pd.DataFrame([dict(pde=p, cfg=c, lr=v[0], median=10 ** v[1]) for (p, c), v in sel.items()])
    S.to_csv(out / "selected_lr.csv", index=False)
    edge = S[((~S.cfg.str.startswith("P3")) & S.lr.isin([LR_GRID[0], LR_GRID[-1]])) |
             (S.cfg.str.startswith("P3") & S.lr.isin([LR_GRID_P3[0], LR_GRID_P3[-1]]))]
    L += ["## Selected lr and its tuning median\n", S.pivot(index="cfg", columns="pde", values="lr").to_markdown(), "\n",
          S.pivot(index="cfg", columns="pde", values="median").to_markdown(floatfmt=".3g"), "\n",
          f"Selected lr on a grid edge: {len(edge)} cells {list(zip(edge.pde, edge.cfg, edge.lr))}\n"]
    # RA6 (descriptive): reconstruction sensitivity vs gap to standard SOAP
    L += ["## RA6 (descriptive): P3 variants at their selected lr vs standard SOAP (tuning seeds)\n"]
    ra6 = []
    for pde in PDES_A:
        p3 = S[(S.pde == pde) & S.cfg.str.startswith("P3:")]
        soap = S[(S.pde == pde) & (S.cfg == "vyas_soap")]["median"]
        adam = S[(S.pde == pde) & (S.cfg == "adam")]["median"]
        if len(p3) and len(soap):
            ra6.append(dict(pde=pde, best_variant=p3_best(sel, pde), best_p3=p3["median"].min(), worst_p3=p3["median"].max(),
                            spread=p3["median"].max() / p3["median"].min(), soap=float(soap.iloc[0]),
                            adam=float(adam.iloc[0]) if len(adam) else float("nan"),
                            best_p3_over_soap=p3["median"].min() / float(soap.iloc[0]),
                            within_2x_of_soap=bool(p3["median"].min() <= 2 * float(soap.iloc[0]))))
    L += [pd.DataFrame(ra6).to_markdown(index=False, floatfmt=".3g"), "\n"]
    # Confirmation
    V = frame([r for r in rows if r.get("phase") == "V_confirm"])
    if not len(V):
        write(out, "STAGE47A_RESULTS.md", L + ["No confirmation runs yet.\n"]); return
    V["cfg"] = [config_of(a, v) for a, v in zip(V.arm, V.variant)]
    med = V.groupby(["cfg", "pde"]).err.median().unstack()[[p for p in PDES_A if p in set(V.pde)]]
    fails = V.groupby(["cfg", "pde"]).finite.apply(lambda s: f"{int((~s).sum())}/{len(s)}").unstack()
    L += ["## Confirmation (fresh seeds 610-619, each configuration at its selected lr): median outcome\n",
          med.to_markdown(floatfmt=".4g"), "\nFailures:\n", fails.to_markdown(), "\n"]
    best = {pde: p3_best(sel, pde) for pde in PDES_A}
    L += [f"P3-best per PDE (selected on tuning seeds): {best}\n"]
    by = lambda cfg: (lambda d: d[d.cfg == cfg])
    bestsel = lambda d: d[d.cfg == best.get(d.pde.iloc[0] if len(d) else None, "P3:base")]
    recs = []
    fam = {}
    fam["RA1"] = family(V, "RA1 P3-best vs standard SOAP", bestsel, by("vyas_soap"), PDES_A, L, recs)
    family(V, "RA1b P3-base vs standard SOAP", by("P3:base"), by("vyas_soap"), PDES_A, L, recs)
    fam["RA2"] = family(V, "RA2 P3-best vs Adam (source claim: SOAP+MoQ better)", bestsel, by("adam"), PDES_A, L, recs)
    family(V, "RA2b P3-base vs Adam", by("P3:base"), by("adam"), PDES_A, L, recs)
    family(V, "RA3 P0 vs Adam (source claim: SOAP worse than Adam)", by("P0_paper_soap"), by("adam"), PDES_A, L, recs)
    family(V, "RA4 P3-base vs P0 (source claim: MoQ helps)", by("P3:base"), by("P0_paper_soap"), PDES_A, L, recs)
    family(V, "RA4b P3-best vs P0", bestsel, by("P0_paper_soap"), PDES_A, L, recs)
    family(V, "RA5 standard SOAP vs Adam", by("vyas_soap"), by("adam"), PDES_A, L, recs)
    family(V, "RA5b SOAP+MoQ vs standard SOAP", by("vyas_soap_moq"), by("vyas_soap"), PDES_A, L, recs)
    pd.DataFrame(recs).to_csv(out / "confirm_families_holm.csv", index=False)
    n1 = sum(r["verdict"] == "first worse" for r in fam["RA1"])
    v1 = "SUPPORTED" if n1 == len(PDES_A) else ("PARTLY SUPPORTED" if n1 else "NOT SUPPORTED")
    b2 = sum(r["verdict"] == "first better" for r in fam["RA2"]); w2 = sum(r["verdict"] == "first worse" for r in fam["RA2"])
    v2 = "REPRODUCED" if b2 >= 2 else ("NOT REPRODUCED" if w2 >= 2 else "MIXED")
    L += ["## Registered decisions\n", f"- RA1 (P3-best significantly worse than standard SOAP on all 3 PDEs): {v1} ({n1}/3)",
          f"- RA2 (source claim SOAP+MoQ beats Adam): {v2} (better on {b2}, worse on {w2} of 3)\n"]
    write(out, "STAGE47A_RESULTS.md", L)


# ============================================================================ 47B
FAMILIES_B = [
    ("RB3a shrink gate vs SOAP+MoQ", ("vyas_soap_moq_shrink", 0.85, 128), ("vyas_soap_moq", 0.85, 128)),
    ("RB3b shrink gate vs standard SOAP", ("vyas_soap_moq_shrink", 0.85, 128), ("vyas_soap", 0.0, 128)),
    ("RB3c flip gate vs SOAP+MoQ", ("vyas_soap_moq_flip", 0.85, 128), ("vyas_soap_moq", 0.85, 128)),
    ("RB3d Adam+MoQ(0.85) vs Adam", ("adam_moq", 0.85, 128), ("adam", 0.0, 128)),
    ("RB3e Adam+MoQ(0.5) vs Adam", ("adam_moq", 0.5, 128), ("adam", 0.0, 128)),
    ("RB3f SOAP+MoQ vs SOAP, beta1 0.9", ("vyas_soap_moq_b90", 0.85, 128), ("vyas_soap_b90", 0.0, 128)),
    ("RB3g SOAP+MoQ vs SOAP, width 256", ("vyas_soap_moq", 0.85, 256), ("vyas_soap", 0.0, 256)),
    ("RB3h SOAP+MoQ vs SOAP, width 128 (reference)", ("vyas_soap_moq", 0.85, 128), ("vyas_soap", 0.0, 128)),
]


def _cfg(a, mu, w):
    return lambda d: d[(d.arm == a) & np.isclose(d.mu, mu) & (d.width == w)]


def main_B(res, out_dir, *prev):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in load(res) if r.get("phase") == "M_main"]
    old = []
    for p, st in zip(prev, (44, 45, 46)):
        old += [dict(r, _stage=st) for r in load(p) if r.get("phase") == "M_main"]
    allrows = rows + old
    L = ["# Stage 47B results (auto-generated; registered in STAGE47_PROTOCOL.md)\n",
         f"New runs: {len(rows)} (status {dict(pd.Series([r['status'] for r in rows]).value_counts())}); "
         f"earlier Stage 44-46 runs pooled: {len(old)}\n"]
    rep = [r for r in load(res) if r.get("phase") == "R_replay"]
    for r in rep:
        L += [f"Replay {r['key']}: rel_l2 = {r.get('rel_l2')!r} (compare with the archived seed-500 run)\n"]
    U = pd.concat([curv_runs([r for r in allrows if r.get("_stage", 47) == st], st) for st in (44, 45, 46, 47)], ignore_index=True)
    U = U[(U.lr == 1e-3)]
    U.to_csv(out / "law_runs_10seed.csv", index=False)
    law_block(U[U.arm.isin(A46.EMA_ARMS)], L, "RB1 pooled law (all seeds)")
    cell = U.groupby(["arm", "mu", "width", "pde"]).agg(n=("seed", "nunique"), R=("R", "median")).reset_index()
    cell.to_csv(out / "cells_10seed.csv", index=False)
    if len(cell):
        L += ["## RB2 per-cell median R over all seeds\n", cell.pivot_table(index=["arm", "mu", "width"], columns="pde", values="R").to_markdown(floatfmt=".3f"), "\n",
              cell.pivot_table(index=["arm", "mu", "width"], columns="pde", values="n").to_markdown(), "\n"]
    else:
        L += ["No curvature diagnostics at steps >= 1000: law analysis skipped.\n"]
    band = lambda d, lo, hi: f"{int(((d.R >= lo) & (d.R <= hi)).sum())}/{len(d)}"
    sm = cell[(cell.arm == "vyas_soap_moq") & (cell.width == 128)]
    L += [f"- mu-law cells (SOAP+MoQ, mu 0.25/0.5/0.85) in [0.8, 1.25]: {band(sm, 0.8, 1.25)}",
          f"- Adam+MoQ cells in [0.8, 1.25]: {band(cell[cell.arm == 'adam_moq'], 0.8, 1.25)}",
          f"- SOAP+MoQ beta1 0.9 in [0.8, 1.25]: {band(cell[cell.arm == 'vyas_soap_moq_b90'], 0.8, 1.25)}; plain beta1 0.9 in [0.7, 1.25]: {band(cell[cell.arm == 'vyas_soap_b90'], 0.7, 1.25)}",
          f"- width 256 MoQ in [0.8, 1.25]: {band(cell[(cell.arm == 'vyas_soap_moq') & (cell.width == 256)], 0.8, 1.25)}; plain in [0.7, 1.25]: {band(cell[(cell.arm == 'vyas_soap') & (cell.width == 256)], 0.7, 1.25)}",
          f"- flip gate in [0.8, 1.25] x 28.9: {band(cell[cell.arm == 'vyas_soap_moq_flip'], 0.8, 1.25)}\n"]
    sw = U[(U.arm == "vyas_soap_moq") & (U.width == 128) & (U.mu > 0)].reset_index(drop=True)
    if len(sw) > 10:
        x, y = np.log(sw.threshold.values), np.log(sw.lr_pc.values)
        s, lo, hi, _ = ols(x, y); c = boot_slope(x, y, sw.pde.values)
        L += [f"## RB2b SOAP mu-sweep slope (n = {len(sw)}): {s:.3f}, OLS [{lo:.3f}, {hi:.3f}], PDE-cluster bootstrap [{c[0]:.3f}, {c[1]:.3f}]; "
              "median measured/predicted by mu: " + ", ".join(f"{m}: {sw[np.isclose(sw.mu, m)].R.median():.3f}" for m in (0.25, 0.5, 0.85)) + "\n"]
    D = frame(allrows); D = D[D.lr == 1e-3]
    recs = []
    L += ["## RB3 accuracy families (all seeds 500-509, lr 1e-3, Holm over 5 PDEs)\n"]
    for name, a, b in FAMILIES_B:
        family(D, name, _cfg(*a), _cfg(*b), PDES, L, recs)
    pd.DataFrame(recs).to_csv(out / "accuracy_families_10seed.csv", index=False)
    write(out, "STAGE47B_RESULTS.md", L)


# ============================================================================ 47C
def main_C(res, out_dir, res44=None, res47b=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in load(res) if r.get("phase") == "M_main"]
    ref = []
    for p in (res44, res47b):
        if p:
            ref += [r for r in load(p) if r.get("phase") == "M_main" and r["arm"] in ("adam", "vyas_soap", "vyas_soap_moq")
                    and r.get("width", 128) == 128 and (r.get("mu") in (None, 0.85)) and r.get("lr") in (None, 1e-3)]
    L = ["# Stage 47C results (auto-generated; registered in STAGE47_PROTOCOL.md)\n",
         f"Runs: {len(rows)} (status {dict(pd.Series([r['status'] for r in rows]).value_counts())}); w_c = 20 reference runs: {len(ref)}\n"]
    U = curv_runs(rows + ref, 47)
    U.to_csv(out / "law_runs_47c.csv", index=False)
    D = frame(rows + ref)
    conds = [("FF network", lambda d: d[d.arch == "ff"]), ("w_c = 1", lambda d: d[(d.arch == "mlp") & (d.wc == 1.0)]),
             ("w_c = 100", lambda d: d[(d.arch == "mlp") & (d.wc == 100.0)]), ("w_c = 20 (reference)", lambda d: d[(d.arch == "mlp") & (d.wc == 20.0)])]
    recs = []
    for label, f in conds:
        u = f(U)
        if len(u):
            c = u.groupby(["arm", "pde"]).agg(n=("seed", "nunique"), R=("R", "median")).reset_index()
            mo = c[c.arm.isin(["vyas_soap_moq", "adam_moq"])]; pl = c[c.arm.isin(["adam", "vyas_soap"])]
            L += [f"## RC1 {label}: median R per cell\n", c.pivot(index="arm", columns="pde", values="R").to_markdown(floatfmt=".3f"), "\n",
                  f"- MoQ cells in [0.8, 1.25]: {int(((mo.R >= 0.8) & (mo.R <= 1.25)).sum())}/{len(mo)} (per arm: supported if >= 4/5); "
                  f"plain cells in [0.5, 2]: {int(((pl.R >= 0.5) & (pl.R <= 2)).sum())}/{len(pl)}\n"]
            law_block(u, L, f"RC1 {label}")
        d = f(D)
        if len(d):
            L += [f"## RC2 {label}: accuracy (lr 1e-3)\n"]
            sel = lambda a: (lambda x: x[(x.arm == a) & ((x.mu == 0) | np.isclose(x.mu, 0.85))])
            rs = family(d, f"RC2 {label}: SOAP vs Adam", sel("vyas_soap"), sel("adam"), PDES, L, recs)
            nb = sum(r["verdict"] == "first better" for r in rs)
            L += [f"- SOAP significantly better than Adam on {nb}/{len(rs)} PDEs (supported if >= 4/5)\n"]
            family(d, f"RC2 {label}: SOAP+MoQ vs SOAP", sel("vyas_soap_moq"), sel("vyas_soap"), PDES, L, recs)
            family(d, f"RC2 {label}: Adam+MoQ vs Adam", sel("adam_moq"), sel("adam"), PDES, L, recs)
            family(d, f"RC2 {label}: P3 vs standard SOAP", sel("P3_paper_soap_moq"), sel("vyas_soap"), PDES, L, recs)
    law_block(U[U.arm.isin(A46.EMA_ARMS)], L, "RC1 pooled over all 47C conditions")
    pd.DataFrame(recs).to_csv(out / "accuracy_families_47c.csv", index=False)
    write(out, "STAGE47C_RESULTS.md", L)


# ============================================================================ 47D
D1_CELLS = [(p, mu, 1e-3) for p in PDES for mu in (0.25, 0.85)] + [("allen_cahn", 0.85, 1e-2), ("helmholtz", 0.25, 1e-2)]
D2_PRED = {"mu_on": ("falls", 2.7), "mu_off": ("rises", 2.7), "adam_mu_on": ("falls", 2.7), "lr_x2": ("falls", 2.0)}
TUNED_SOAP_LR = {"poisson": 3e-4, "burgers": 3e-3, "kovasznay": 3e-4, "allen_cahn": 3e-3, "helmholtz": 1e-3}


def matched_beta1(mu):
    """beta1 at which plain SOAP's threshold 2(1+b)/(1-b) equals SOAP+MoQ's c*(0.95, mu)."""
    c = 2 * (1 + 0.95) / ((1 - 0.95) * (1 + 2 * mu))
    return (c - 2) / (c + 2)


def d1_tag(kind, mu, lr):
    return f"{kind}|mu{mu}|lr{lr:g}"


def _d1_prev(prev_rows):
    """Plain SOAP and SOAP+MoQ runs paired with the 47D controls: lr 1e-3 seeds 500-509 (Stages 44/45/47B),
    lr 1e-2 seeds 400-409 (Stage 42)."""
    keep = []
    for r in prev_rows:
        if r.get("phase") not in ("M_main", "D_mu_lr") or r["arm"] not in ("vyas_soap", "vyas_soap_moq"):
            continue
        if r.get("width", 128) != 128 or (r.get("arch") or "mlp") != "mlp" or (r.get("wc") or 20.0) != 20.0:
            continue
        lr = r.get("lr") if r.get("lr") is not None else 1e-3
        if (lr == 1e-3 and 500 <= r["seed"] <= 509) or (lr == 1e-2 and 400 <= r["seed"] <= 409):
            keep.append(r)
    return keep


def main_D(res, out_dir, *prev):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = load(res)
    prev_rows = [r for p in prev for r in load(p)]
    L = ["# Stage 47D results (auto-generated; registered in STAGE47_PROTOCOL.md)\n",
         f"New runs: {len(rows)}; earlier runs supplied: {len(prev_rows)}\n"]
    # ---------------- D1: stability-limit-matched controls
    R1 = [r for r in rows if r.get("phase") == "M_D1"]
    base = _d1_prev(prev_rows)
    if R1 and base:
        F = frame(R1 + base)
        F["tag"] = [r.get("variant") for r in R1] + [None] * len(base)
        recs = []
        for kind in ("b1match", "lrmatch"):
            rs = []
            for pde, mu, lr in D1_CELLS:
                d = F[F.pde == pde]
                plain = d[(d.arm == "vyas_soap") & d.tag.isna() & np.isclose(d.lr, lr)]
                moq = d[(d.arm == "vyas_soap_moq") & np.isclose(d.mu, mu) & np.isclose(d.lr, lr)]
                ctrl = d[d.tag == d1_tag(kind, mu, lr)]
                for x in (plain, moq, ctrl):
                    if x.seed.duplicated().any():
                        raise ValueError(f"D1 {pde} {mu} {lr}: duplicate seeds (selection bug)")
                pa, mo, ct = (x.set_index("seed").log_err for x in (plain, moq, ctrl))
                seeds = sorted(set(pa.index) & set(mo.index) & set(ct.index))
                if len(seeds) < 5:
                    continue
                rec = dict(control=kind, pde=pde, mu=mu, lr=lr, n=len(seeds))
                for name, (a, b) in {"orig": (mo, pa), "ctrl": (ct, pa), "dir": (mo, ct)}.items():
                    t = paired(a.loc[seeds].values, b.loc[seeds].values)
                    rec[f"r_{name}"], rec[f"p_{name}"] = t["geo_ratio"], t["p"]
                rs.append(rec)
            for c in ("orig", "ctrl", "dir"):
                for r, h in zip(rs, holm([r[f"p_{c}"] for r in rs])):
                    r[f"holm_{c}"] = float(h)
            for r in rs:
                if r["holm_orig"] >= 0.05:
                    r["verdict"] = "MoQ effect n.s. (not interpretable)"
                elif r["holm_dir"] < 0.05:
                    r["verdict"] = "direction beyond the limit"
                elif r["holm_ctrl"] < 0.05 and (r["r_ctrl"] < 1) == (r["r_orig"] < 1):
                    r["verdict"] = "stability limit consistent"
                else:
                    r["verdict"] = "inconclusive"
            recs += rs
        T = pd.DataFrame(recs)
        T.to_csv(out / "d1_stability_matched.csv", index=False)
        if len(T):
            L += ["## D1 stability-limit-matched controls (r < 1: first arm lower error; Holm over cells per control and contrast)\n",
                  "r_orig = MoQ vs plain; r_ctrl = control vs plain; r_dir = MoQ vs control.\n",
                  T[["control", "pde", "mu", "lr", "n", "r_orig", "holm_orig", "r_ctrl", "holm_ctrl", "r_dir", "holm_dir",
                     "verdict"]].to_markdown(index=False, floatfmt=".3g"), "\n"]
            for kind in ("b1match", "lrmatch"):
                L += [f"- {kind}: {T[T.control == kind].verdict.value_counts().to_dict()}"]
        # manipulation check: late preconditioned sharpness (lambda = operating point / lr) of control vs MoQ
        Cc = curv_runs(R1, 47)
        Cm = curv_runs([r for r in base if r["arm"] == "vyas_soap_moq"], 0)
        chk = []
        for pde, mu, lr in D1_CELLS:
            ref_m = Cm[(Cm.pde == pde) & np.isclose(Cm.mu, mu) & np.isclose(Cm.lr, lr)]
            lam_moq = float((ref_m.lr_pc / ref_m.lr).median()) if len(ref_m) else 2 * 1.95 / (0.05 * (1 + 2 * mu)) / lr
            for kind in ("b1match", "lrmatch"):
                c = Cc[(Cc.pde == pde) & (Cc.variant == d1_tag(kind, mu, lr))]
                if len(c):
                    lam = float((c.lr_pc / c.lr).median())
                    chk.append(dict(pde=pde, mu=mu, lr=lr, control=kind, lam_ctrl=lam, lam_moq=lam_moq, ratio=lam / lam_moq,
                                    moq_reference="measured" if len(ref_m) else "c*/lr", within=bool(0.8 <= lam / lam_moq <= 1.25)))
        if chk:
            K = pd.DataFrame(chk); K.to_csv(out / "d1_manipulation_check.csv", index=False)
            L += ["\n## D1 manipulation check: control sharpness / MoQ sharpness (target [0.8, 1.25])\n",
                  K.to_markdown(index=False, floatfmt=".3g"), f"\nWithin target: {int(K.within.sum())}/{len(K)}\n"]
    # ---------------- D2: causal switches
    R2 = [r for r in rows if r.get("phase") == "M_D2" and r.get("status") == "OK"]
    recs2 = []
    for r in R2:
        cv = sorted([(d["step"], d["pc_top"]) for d in (r.get("curvature") or [])
                     if "error" not in d and isinstance(d.get("pc_top"), float) and math.isfinite(d["pc_top"])])
        pre = [v for s_, v in cv if 2000 <= s_ <= 2500]; post = [v for s_, v in cv if 3000 <= s_ <= 3500]
        late = [v for s_, v in cv if 4000 <= s_ <= 5000]
        if not pre or not post:
            continue
        kind = r.get("variant"); direction, pred = D2_PRED[kind]
        mpre, mpost = float(np.median(pre)), float(np.median(post))
        fold = mpre / mpost if direction == "falls" else mpost / mpre
        settle = next((s_ - 2500 for s_, v in cv if s_ > 2500 and abs(v - mpost) <= 0.1 * abs(mpost)), None)
        recs2.append(dict(kind=kind, pde=r["pde"], seed=r["seed"], pre=mpre, post=mpost,
                          late=float(np.median(late)) if late else float("nan"), fold=fold, predicted=pred,
                          right_direction=fold > 1, settle_steps=settle))
    if recs2:
        T = pd.DataFrame(recs2); T.to_csv(out / "d2_switch_runs.csv", index=False)
        S2 = T.groupby("kind").agg(n=("fold", "size"), median_fold=("fold", "median"), predicted=("predicted", "first"),
                                   right_direction=("right_direction", "mean"),
                                   median_settle=("settle_steps", "median")).reset_index()
        S2["verdict"] = ["quantitatively supported" if (d >= 0.9 and 0.7 * p <= m <= 1.3 * p) else
                         ("qualitatively supported" if d >= 0.9 else "not supported")
                         for d, m, p in zip(S2.right_direction, S2.median_fold, S2.predicted)]
        L += ["\n## D2 causal switches after step 2500: fold change of lambda_max(P^-1/2 H P^-1/2), pre (2000-2500) vs post (3000-3500)\n",
              S2.to_markdown(index=False, floatfmt=".3g"), "\nPer-PDE median fold:\n",
              T.pivot_table(index="kind", columns="pde", values="fold", aggfunc="median").to_markdown(floatfmt=".3g"), "\n"]
    # ---------------- D3: R-controlled learning rate
    R3 = [r for r in rows if r.get("phase") == "M_D3"]
    if R3:
        F3 = frame(R3); F3["kind"] = [r.get("variant") for r in R3]
        recs3 = []
        rs = family(F3, "D3 adaptive (R-controlled lr) vs SOAP at tuned lr", lambda d: d[d.kind == "adaptive"],
                    lambda d: d[d.kind == "tuned"], PDES, L, recs3)
        comp = sum((r["verdict"] != "first worse") and r["geo_ratio"] <= 1.5 for r in rs)
        L += [f"- competitive (not significantly worse and ratio <= 1.5) on {comp}/{len(rs)} PDEs "
              f"({'COMPETITIVE' if comp >= 4 else 'NOT COMPETITIVE'} by the registered rule)\n"]
        info = pd.DataFrame([dict(pde=r["pde"], seed=r["seed"], lr_final=r.get("lr_final"), tuned_lr=TUNED_SOAP_LR[r["pde"]],
                                  frozen=r.get("adaptive_freeze_step") is not None, freeze_step=r.get("adaptive_freeze_step"),
                                  n_measure=len(r.get("adaptive_trace") or []), ctrl_secs=r.get("ctrl_secs"), secs=r.get("secs"))
                             for r in R3 if r.get("variant") == "adaptive" and r.get("status") == "OK"])
        if len(info):
            info["ctrl_frac"] = info.ctrl_secs / info.secs
            g = info.groupby("pde").agg(lr_final=("lr_final", "median"), tuned_lr=("tuned_lr", "first"),
                                        frozen=("frozen", "mean"), freeze_step=("freeze_step", "median"),
                                        n_measure=("n_measure", "median"), ctrl_frac=("ctrl_frac", "median"),
                                        secs=("secs", "median")).reset_index()
            g["tuned_run_secs"] = [float(np.median([r["secs"] for r in R3 if r.get("variant") == "tuned" and r["pde"] == p
                                                    and r.get("secs")] or [float("nan")])) for p in g.pde]
            L += ["## D3 controller summary (medians over seeds)\n", g.to_markdown(index=False, floatfmt=".3g"),
                  "\nTuning that the controller replaces (Stage 40): 5 learning rates x 2 tuning seeds = 10 runs per PDE.\n"]
    write(out, "STAGE47D_RESULTS.md", L)


if __name__ == "__main__":
    part, args = sys.argv[1], sys.argv[2:]
    {"A": main_A, "B": main_B, "C": main_C, "D": main_D}[part](*args)
