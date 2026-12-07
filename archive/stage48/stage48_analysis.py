"""Stage 48 analysis (registered in stage48/STAGE48_PROTOCOL.md). Reuses the Stage 47 functions unchanged.

Usage:
  python stage48_analysis.py A <48a results> <out> <47c results> <44 results> <47b results>
  python stage48_analysis.py B <48b results> <out> <44 results> <47d results>
  python stage48_analysis.py C <48c results> <out> <44> <45> <46> <47b results>
  python stage48_analysis.py D <48d results> <out> <41 results>
Inside the Kaggle notebooks only the new results exist; then main_X(res, out) prints the new-run-only summaries.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
for d in ("stage44", "stage46", "stage47"):
    sys.path.append(str(HERE.parent / d))
sys.path.append(str(HERE))
import stage46_analysis as A46  # noqa: E402
import stage47_analysis as A47  # noqa: E402

load, ols, boot_slope, curv_runs, frame, family, holm, paired, write = (A47.load, A47.ols, A47.boot_slope, A47.curv_runs,
                                                                         A47.frame, A47.family, A47.holm, A47.paired, A47.write)
PDES = A47.PDES
B1X = {"adam_moq_b1x": "adam", "vyas_soap_moq_b1x": "soap"}
NEW_SETTINGS = [("N1", "adam_moq_b1x", 0.8, 0.85), ("N2", "vyas_soap_moq_b1x", 0.8, 0.5), ("N3", "adam_moq", None, 0.25),
                ("N4", "vyas_soap_moq_b1x", 0.98, 0.85), ("N5", "vyas_soap_moq_b1x", 0.98, 0.5)]


def cstar(b1, mu):
    return 2 * (1 + b1) / ((1 - b1) * (1 + 2 * mu))


# ---- extend the Stage 47 threshold / mu helpers to the two run-level-beta1 arms (all other arms unchanged)
# keep the ORIGINAL Stage 47 functions even if this module is reloaded (importlib.reload in the notebooks)
_thr47 = A47.__dict__.setdefault("_orig_threshold_of", A47.threshold_of)
_mu47 = A47.__dict__.setdefault("_orig_mu_of", A47.mu_of)


def threshold_of(r):
    if r["arm"] in B1X:
        return cstar(float(r["beta1"]), 0.85 if r.get("mu") is None else float(r["mu"]))
    return _thr47(r)


def mu_of(arm, mu):
    if arm in B1X:
        return 0.85 if mu is None else float(mu)
    return _mu47(arm, mu)


A47.threshold_of, A47.mu_of = threshold_of, mu_of
EMA_B1 = {a: b for a, (b, _) in A46.EMA_ARMS.items()}


def beta1_of(r):
    return float(r["beta1"]) if r["arm"] in B1X else EMA_B1.get(r["arm"], float("nan"))


def selftest():
    for _, arm, b1, mu in NEW_SETTINGS:
        r = dict(arm=arm, beta1=b1, mu=mu)
        want = cstar(0.9 if b1 is None else b1, mu)
        assert abs(threshold_of(r) - want) < 1e-3 * want, (arm, b1, mu, threshold_of(r), want)
    assert abs(threshold_of(dict(arm="vyas_soap_moq", mu=None)) - cstar(0.95, 0.85)) < 1e-3
    return {n: round(threshold_of(dict(arm=a, beta1=b, mu=m)), 3) for n, a, b, m in NEW_SETTINGS}


def law_runs(rows, stage):
    """curv_runs + beta1 + a setting label (arm, beta1, mu, width, arch, wc)."""
    U = curv_runs(rows, stage)
    if not len(U):
        return U.assign(beta1=pd.Series(dtype=float), setting=pd.Series(dtype=str))
    U["beta1"] = [beta1_of(dict(arm=a, beta1=None)) if a not in B1X else np.nan for a in U.arm]
    bx = [float(r["beta1"]) for r in rows if r["arm"] in B1X and r.get("curvature")]
    if bx:   # fill run-level beta1 by matching the threshold back (unique per arm/mu here)
        for i, row in U[U.arm.isin(list(B1X))].iterrows():
            for b1 in sorted(set(bx)):
                if abs(cstar(b1, row.mu) - row.threshold) < 1e-6 * row.threshold:
                    U.at[i, "beta1"] = b1
    U["setting"] = [f"{a}|b1={b:g}|mu={m:g}|w{w}|{ar}|wc{wc:g}" for a, b, m, w, ar, wc in
                    zip(U.arm, U.beta1, U.mu, U.width, U.arch, U.wc)]
    return U


def law_report(M, L, label):
    """Slope of log operating point on log c* with every dependence-aware interval of the paper."""
    M = M.reset_index(drop=True)
    if len(M) < 10 or M.threshold.nunique() < 2:
        L += [f"{label}: not enough runs for a slope ({len(M)})\n"]; return {}
    x, y = np.log(M.threshold.values), np.log(M.lr_pc.values)
    s, lo, hi, r2 = ols(x, y)
    c2 = boot_slope(x, y, M.pde.values, M.seed.values)
    cell = M.groupby(["setting", "pde"]).agg(t=("threshold", "first"), v=("lr_pc", "median")).reset_index()
    s3 = ols(np.log(cell.t), np.log(cell.v))
    st = M.groupby("setting").agg(t=("threshold", "first"), v=("lr_pc", "median")).reset_index()
    s4 = ols(np.log(st.t), np.log(st.v)) if len(st) >= 3 and st.t.nunique() >= 2 else (float("nan"),) * 4
    lopo = [ols(np.log(M[M.pde != p].threshold), np.log(M[M.pde != p].lr_pc))[0] for p in M.pde.unique()]
    loso = [ols(np.log(M[M.setting != q].threshold), np.log(M[M.setting != q].lr_pc))[0] for q in M.setting.unique()
            if M[M.setting != q].threshold.nunique() >= 2]
    L += [f"## {label}: {len(M)} runs, {M.setting.nunique()} settings, {M.threshold.nunique()} distinct c* "
          f"({M.threshold.min():.2f}-{M.threshold.max():.2f}), {M.seed.nunique()} seeds, {M.pde.nunique()} PDEs\n",
          f"- OLS slope {s:.3f}, 95% CI [{lo:.3f}, {hi:.3f}], r^2 {r2:.3f}",
          f"- two-way cluster bootstrap (PDEs x seeds): [{c2[0]:.3f}, {c2[1]:.3f}]",
          f"- cell-averaged (n = {len(cell)}): slope {s3[0]:.3f} [{s3[1]:.3f}, {s3[2]:.3f}]",
          f"- setting-averaged (n = {len(st)}): slope {s4[0]:.3f} [{s4[1]:.3f}, {s4[2]:.3f}]",
          f"- leave-one-PDE-out slopes {min(lopo):.3f}-{max(lopo):.3f}"
          + (f"; leave-one-setting-out {min(loso):.3f}-{max(loso):.3f}" if loso else ""),
          f"- measured/predicted per run: median {np.median(M.R):.3f}, range {M.R.min():.3f}-{M.R.max():.3f}\n"]
    return dict(slope=s, ci=(lo, hi), r2=r2, boot=tuple(c2), cell=s3[:3], setting=s4[:3], n=len(M))


def _ema_moq(U):
    return U[(U.mu > 0) & (U.arm.isin(list(A46.EMA_ARMS) + list(B1X)))]


# ============================================================================ 48C
def main_C(res, out_dir, *prev):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    L = ["# Stage 48C results: new settings for the stability law (auto-generated; registered in STAGE48_PROTOCOL.md)\n",
         f"Registered thresholds: {selftest()}\n"]
    rows = [r for r in load(res) if r.get("phase") == "M_main"]
    L += [f"New runs: {len(rows)} (status {dict(pd.Series([r['status'] for r in rows]).value_counts())})\n"]
    N = law_runs(rows, 48)
    N = N[N.lr == 1e-3]
    N.to_csv(out / "law_runs_48c.csv", index=False)
    cell = N.groupby(["setting", "pde"]).agg(t=("threshold", "first"), n=("seed", "nunique"), R=("R", "median")).reset_index()
    cell.to_csv(out / "cells_48c.csv", index=False)
    sup = []
    for name, arm, b1, mu in NEW_SETTINGS:
        thr = cstar(0.9 if b1 is None else b1, mu)
        c = cell[np.isclose(cell.t, thr)]
        k = int(((c.R >= 0.8) & (c.R <= 1.25)).sum())
        u = N[np.isclose(N.threshold, thr)]
        sup.append(dict(setting=name, arm=arm, beta1=0.9 if b1 is None else b1, mu=mu, cstar=thr, cells_in_band=f"{k}/{len(c)}",
                        supported=k >= 4, median_R=float(u.R.median()) if len(u) else float("nan"),
                        R_min=float(u.R.min()) if len(u) else float("nan"), R_max=float(u.R.max()) if len(u) else float("nan"),
                        cv_median=float(u.groupby("pde").lr_pc.agg(lambda v: v.std() / v.mean()).median()) if len(u) else float("nan"),
                        **{p: float(c[c.pde == p].R.iloc[0]) if (c.pde == p).any() else float("nan") for p in PDES}))
    S = pd.DataFrame(sup); S.to_csv(out / "settings_48c.csv", index=False)
    L += ["## H48C-1 per setting: cell median R (supported if >= 4/5 cells in [0.8, 1.25])\n",
          S.to_markdown(index=False, floatfmt=".3f"), f"\nSettings supported: {int(S.supported.sum())}/{len(S)}\n"]
    r2 = law_report(N, L, "H48C-2 out-of-sample slope (new runs only; supported if OLS slope in [0.85, 1.15])")
    if r2:
        L += [f"- H48C-2 verdict: {'SUPPORTED' if 0.85 <= r2['slope'] <= 1.15 else 'NOT SUPPORTED'}\n"]
    if prev:
        old = []
        for p in prev:
            old += [r for r in load(p) if r.get("phase") == "M_main"]
        O = law_runs(old, 47)
        O = O[(O.lr == 1e-3) & (O.arch == "mlp") & (O.wc == 20.0)]
        P = pd.concat([_ema_moq(O), _ema_moq(N)], ignore_index=True)
        P.to_csv(out / "law_runs_pooled_12settings.csv", index=False)
        r3 = law_report(_ema_moq(O), L, "Reference: Stages 44-47B extrapolation runs (7 settings)")
        r3 = law_report(P, L, "H48C-3 pooled law (supported if setting-averaged slope in [0.85, 1.15])")
        if r3:
            L += [f"- H48C-3 verdict: {'SUPPORTED' if 0.85 <= r3['setting'][0] <= 1.15 else 'NOT SUPPORTED'}; "
                  f"setting-averaged interval {'includes' if r3['setting'][1] <= 1 <= r3['setting'][2] else 'excludes'} 1\n"]
        st = P.groupby("setting").agg(cstar=("threshold", "first"), n=("seed", "size"), measured=("lr_pc", "median"),
                                      Rmin=("R", "min"), Rmax=("R", "max")).reset_index().sort_values("cstar")
        st.to_csv(out / "law_table_12settings.csv", index=False)
        L += ["## Law table (all extrapolation settings, 12 expected)\n", st.to_markdown(index=False, floatfmt=".3f"), "\n"]
    acc = frame(rows)
    acc["setting"] = [f"{r['arm']}|b1={beta1_of(r):g}|mu={r.get('mu')}" for r in rows]
    L += ["## Accuracy (descriptive; median rel-L2, failures counted separately)\n",
          acc.groupby(["setting", "pde"]).apply(lambda d: f"{d[d.finite].err.median():.3g} ({int((~d.finite).sum())} fail)")
          .unstack().to_markdown(), "\n"]
    write(out, "STAGE48C_RESULTS.md", L)


# ============================================================================ 48A
def main_A(res, out_dir, res47c=None, res44=None, res47b=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    new = [r for r in load(res) if r.get("phase") == "M_main"]
    L = ["# Stage 48A results: ten seeds for the 47C curvature checks (auto-generated)\n",
         f"New runs: {len(new)} (status {dict(pd.Series([r['status'] for r in new]).value_counts())})\n"]
    old = [r for r in load(res47c) if r.get("phase") == "M_main"] if res47c else []
    if old:
        acc = {r["key"]: r.get("rel_l2") for r in old if not r.get("curvature")}
        pairs = [(r["key"], r.get("rel_l2"), acc.get(r["key"])) for r in new if r["key"] in acc]
        same = sum(1 for _, a, b in pairs if a == b)
        L += [f"## Read-only check: {same}/{len(pairs)} runs reproduce the archived 47C (no-diagnostics) final rel-L2 exactly\n"]
        diff = [(k, a, b) for k, a, b in pairs if a != b]
        for k, a, b in diff[:10]:
            L += [f"- DIFFERENT {k}: {a!r} vs {b!r}"]
    ref = []
    for p in (res44, res47b):
        if p:
            ref += [r for r in load(p) if r.get("phase") == "M_main" and r["arm"] in ("adam", "vyas_soap", "vyas_soap_moq")
                    and r.get("width", 128) == 128 and (r.get("mu") in (None, 0.85)) and r.get("lr") in (None, 1e-3)]
    U = law_runs(new + [r for r in old if r.get("curvature")] + ref, 48)
    U.to_csv(out / "law_runs_48a_10seed.csv", index=False)
    conds = [("FF network", U[U.arch == "ff"]), ("w_c = 1", U[(U.arch == "mlp") & (U.wc == 1.0)]),
             ("w_c = 100", U[(U.arch == "mlp") & (U.wc == 100.0)]), ("w_c = 20 (reference)", U[(U.arch == "mlp") & (U.wc == 20.0)])]
    for label, u in conds:
        if not len(u):
            continue
        c = u.groupby(["arm", "pde"]).agg(n=("seed", "nunique"), R=("R", "median")).reset_index()
        mo = c[c.arm.isin(["vyas_soap_moq", "adam_moq"])]; pl = c[c.arm.isin(["adam", "vyas_soap"])]
        L += [f"## RC1 (10 seeds) {label}: median R per cell\n", c.pivot(index="arm", columns="pde", values="R").to_markdown(floatfmt=".3f"), "\n",
              c.pivot(index="arm", columns="pde", values="n").to_markdown(), "\n",
              f"- MoQ cells in [0.8, 1.25]: {int(((mo.R >= 0.8) & (mo.R <= 1.25)).sum())}/{len(mo)}; "
              f"plain cells in [0.5, 2]: {int(((pl.R >= 0.5) & (pl.R <= 2)).sum())}/{len(pl)}",
              "- median R by arm: " + ", ".join(f"{a}: {u[u.arm == a].R.median():.3f}" for a in sorted(u.arm.unique())) + "\n"]
        law_report(_ema_moq(u), L, f"RC1 (10 seeds) {label} law slope (two thresholds only; not a test of 1+2mu)")
    law_report(_ema_moq(U[(U.arch == "ff") | (U.wc != 20.0) | (U.arch == "mlp")]), L, "RC1 (10 seeds) pooled 47C conditions + w_c = 20 reference")
    write(out, "STAGE48A_RESULTS.md", L)


# ============================================================================ 48B
def main_B(res, out_dir, res44=None, res47d=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = load(res)
    L = ["# Stage 48B results: P0/P3 curvature cells and switch tests with 10 seeds (auto-generated)\n",
         f"New runs: {len(rows)} (status {dict(pd.Series([r['status'] for r in rows]).value_counts())})\n"]
    p03 = [r for r in rows if r.get("phase") == "M_P03"]
    old44 = [r for r in load(res44) if r.get("phase") == "M_main" and r["arm"] in A47.LAMBDA] if res44 else []
    def late44(rs):
        """Stage 44 definition: pool every diagnostic checkpoint at step >= 1000 (not per-run medians first)."""
        D = []
        for r in rs:
            thr = threshold_of(r)
            for d in r.get("curvature") or []:
                if "error" not in d and d["step"] >= 1000 and isinstance(d.get("pc_top"), float) and math.isfinite(d["pc_top"]):
                    D.append(dict(arm=r["arm"], pde=r["pde"], seed=r["seed"], step=d["step"], threshold=thr,
                                  op=d["lr_used"] * d["pc_top"], R=d["lr_used"] * d["pc_top"] / thr))
        return pd.DataFrame(D, columns=["arm", "pde", "seed", "step", "threshold", "op", "R"])
    U = late44(p03 + old44)
    U.to_csv(out / "p03_late_checkpoints_10seed.csv", index=False)
    if len(U):
        c = U.groupby(["arm", "pde"]).agg(n=("seed", "nunique"), R=("R", "median"), op=("op", "median")).reset_index()
        L += ["## B1 P0/P3 cell median R over late checkpoints (Stage 44 rule: R in [0.5, 2])\n", c.to_markdown(index=False, floatfmt=".3f"),
              f"\n- cells in [0.5, 2]: {int(((c.R > 0.5) & (c.R < 2)).sum())}/{len(c)}",
              "- pooled median operating point: " + ", ".join(f"{a}: {U[U.arm == a].op.median():.3f} (c* {U[U.arm == a].threshold.iloc[0]:.3f})"
                                                        for a in sorted(U.arm.unique())),
              "- per-run median R range: " + ", ".join(f"{a}: {g.groupby(['pde', 'seed']).R.median().min():.2f}-{g.groupby(['pde', 'seed']).R.median().max():.2f}"
                                                       for a, g in U.groupby("arm")) + "\n"]
        if old44:
            o = late44(old44)
            L += ["- Stage 44 only (seeds 500-502), check vs paper 1.77 / 1.16: "
                  + ", ".join(f"{a}: {o[o.arm == a].op.median():.3f}" for a in sorted(o.arm.unique())) + "\n"]
    sw = [r for r in rows if r.get("phase") == "M_D2"]
    if res47d:
        sw += [r for r in load(res47d) if r.get("phase") == "M_D2"]
    if sw:
        tmp = Path(tempfile.mkdtemp()) / "sw.jsonl"
        tmp.write_text("\n".join(json.dumps(r) for r in sw), encoding="utf-8")
        A47.main_D(str(tmp), str(out / "switches_pooled"))
        csv = out / "switches_pooled" / "d2_switch_runs.csv"
        T = pd.read_csv(csv) if csv.exists() else pd.DataFrame()
    if len(sw) and len(T):
        nb = T[T.pde != "burgers"]
        L += [f"## B2 switches pooled over {T.seed.nunique()} seeds ({len(T)} runs): see switches_pooled/STAGE47D_RESULTS.md\n",
              T.groupby("kind").agg(n=("fold", "size"), median_fold=("fold", "median"), right=("right_direction", "mean"),
                                    settle=("settle_steps", "median")).to_markdown(floatfmt=".3f"),
              "\nWithout Burgers (post hoc, as in the paper):\n",
              nb.groupby("kind").agg(n=("fold", "size"), median_fold=("fold", "median"), right=("right_direction", "mean")).to_markdown(floatfmt=".3f"),
              "\nBurgers median folds: " + str(T[T.pde == "burgers"].groupby("kind").fold.median().round(3).to_dict()) + "\n"]
    write(out, "STAGE48B_RESULTS.md", L)


# ============================================================================ 48D
def main_D(res, out_dir, res41=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = load(res)
    L = ["# Stage 48D results: 20,000-step experiment with 10 seeds (auto-generated)\n",
         f"New runs: {len(rows)} (status {dict(pd.Series([r['status'] for r in rows]).value_counts())})\n"]
    for r in rows:
        if r.get("phase") == "R_replay":
            L += [f"Replay {r['key']}: rel_l2 = {r.get('rel_l2')!r}; archived Stage 41 = 0.0006884729955345392 -> "
                  f"{'IDENTICAL' if r.get('rel_l2') == 0.0006884729955345392 else 'DIFFERENT'}\n"]
    new = [r for r in rows if r.get("phase") == "L_long"]
    old = [r for r in load(res41) if r.get("steps", 0) == 20000] if res41 else []
    allr = new + old
    D = frame(allr)
    L += [f"Seeds: {sorted(D.seed.unique())}\n"]
    cur = []
    for r in allr:
        for k, v in (r.get("curve") or {}).items():
            cur.append(dict(pde=r["pde"], arm=r["arm"], seed=r["seed"], step=int(k),
                            err=v if isinstance(v, (int, float)) and math.isfinite(v) else np.nan))
    Cv = pd.DataFrame(cur); Cv.to_csv(out / "long_horizon_curves_10seed.csv", index=False)
    if len(Cv):
        med = Cv.groupby(["pde", "arm", "step"]).err.median().unstack("step")
        L += ["## Median rel-L2 by checkpoint (10 seeds)\n", med.to_markdown(floatfmt=".3g"), "\n"]
    recs = []
    sel = lambda a: (lambda d: d[d.arm == a])
    for name, a, b in [("SOAP vs Adam (20k)", "vyas_soap", "adam"), ("P3 vs SOAP (20k)", "P3_paper_soap_moq", "vyas_soap"),
                       ("P3 vs Adam (20k)", "P3_paper_soap_moq", "adam"), ("SOAP+MoQ vs SOAP (20k)", "vyas_soap_moq", "vyas_soap")]:
        family(D, name, sel(a), sel(b), PDES, L, recs)
    pd.DataFrame(recs).to_csv(out / "long_horizon_families.csv", index=False)
    write(out, "STAGE48D_RESULTS.md", L)


if __name__ == "__main__":
    part, args = sys.argv[1], sys.argv[2:]
    if part == "selftest":
        print(selftest())
    else:
        {"A": main_A, "B": main_B, "C": main_C, "D": main_D}[part](*args)
