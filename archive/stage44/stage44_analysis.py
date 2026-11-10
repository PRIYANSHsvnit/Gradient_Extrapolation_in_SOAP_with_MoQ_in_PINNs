"""Stage 44 analysis (preregistered in stage44/STAGE44_PROTOCOL.md).

Usage: python stage44_analysis.py <results.jsonl> <out_dir>

Stability theory (linearised, frozen preconditioner): along an eigen-direction of the preconditioned Hessian
with eigenvalue a, each optimizer is a linear recurrence in c = lr * a. It is stable iff c < c*(optimizer):
  Adam / Vyas SOAP  : m_t = b1 m_{t-1} + (1-b1) c' theta_t ;          theta_{t+1} = theta_t - m_t
  Vyas SOAP + MoQ   : as above with theta_t -> (1+mu) theta_t - mu theta_{t-1}  (gradient extrapolation)
  Paper P3          : V_{t+1} = mu V_t - c ((1+mu) theta_t - mu theta_{t-1});  theta_{t+1} = theta_t + V_{t+1}
  Paper P0          : theta_{t+1} = theta_t - c theta_t                                (c* = 2)
Stability ratio R = lr * pc_top / c*.  R ~ 1  <=>  the optimizer operates at its edge of stability (EoS).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PDE_ORDER = ["poisson", "burgers", "kovasznay", "allen_cahn", "helmholtz"]
ARM_KIND = {"adam": ("ema", 0.90, 0.0), "vyas_soap": ("ema", 0.95, 0.0), "vyas_soap_moq": ("ema", 0.95, None),
            "P3_paper_soap_moq": ("hb_extrap", None, None), "P0_paper_soap": ("plain", None, None)}


def _companion(kind, c, b1=None, mu=0.0):
    if kind == "ema":   # state (theta_t, theta_{t-1}, m_{t-1})
        # m_t = b1 m + (1-b1) c ((1+mu) th - mu th_prev); th_next = th - m_t
        k = (1 - b1) * c
        m_row = [k * (1 + mu), -k * mu, b1]
        th_row = [1 - m_row[0], -m_row[1], -m_row[2]]
        return np.array([th_row, [1, 0, 0], m_row])
    if kind == "hb_extrap":  # state (theta_t, theta_{t-1}, V_t)
        v_row = [-c * (1 + mu), c * mu, mu]
        th_row = [1 + v_row[0], v_row[1], v_row[2]]
        return np.array([th_row, [1, 0, 0], v_row])
    if kind == "plain":
        return np.array([[1 - c]])
    raise ValueError(kind)


def threshold(kind, b1=None, mu=0.0, hi=1e4):
    """Smallest c > 0 at which the spectral radius exceeds 1 (stability region is [0, c*))."""
    rho = lambda c: max(abs(np.linalg.eigvals(_companion(kind, c, b1, mu))))
    grid = np.concatenate([np.linspace(1e-6, 10, 20001), np.geomspace(10, hi, 4000)])
    unstable = [c for c in grid if rho(c) > 1 + 1e-9]
    if not unstable:
        return float("inf")
    c_hi = unstable[0]; c_lo = grid[max(0, np.searchsorted(grid, c_hi) - 1)]
    for _ in range(80):
        mid = 0.5 * (c_lo + c_hi)
        (c_hi, c_lo) = (mid, c_lo) if rho(mid) > 1 + 1e-9 else (c_hi, mid)
    return 0.5 * (c_lo + c_hi)


def arm_threshold(arm, mu):
    kind, b1, mu_fixed = ARM_KIND[arm]
    m = mu_fixed if mu_fixed is not None else (0.85 if mu is None else float(mu))
    if kind == "plain":
        return 2.0
    return threshold(kind, b1, m)


def selftest_thresholds():
    # closed forms: EMA momentum 2(1+b1)/(1-b1); heavy ball without extrapolation 2(1+mu)
    t = {"adam(b1=.9)": threshold("ema", 0.9, 0.0), "soap(b1=.95)": threshold("ema", 0.95, 0.0)}
    assert abs(t["adam(b1=.9)"] - 38.0) < 1e-3, t
    assert abs(t["soap(b1=.95)"] - 78.0) < 1e-3, t
    hb = _hb_no_extrap_threshold(0.85)
    assert abs(hb - 3.7) < 1e-3, hb
    return {"adam": t["adam(b1=.9)"], "soap": t["soap(b1=.95)"], "heavy_ball_mu.85": hb}


def _hb_no_extrap_threshold(mu):
    rho = lambda c: max(abs(np.linalg.eigvals(np.array([[1 + mu - c, -mu], [1, 0]]))))
    lo, hi = 1e-6, 100.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        (lo, hi) = (mid, hi) if rho(mid) <= 1 + 1e-12 else (lo, mid)
    return lo


def load(path):
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def main(res, out_dir):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in load(res) if r.get("phase") == "M_main"]
    L = ["# Stage 44 results (auto-generated)\n", "Stability thresholds c* (checked against closed forms): "
         + json.dumps(selftest_thresholds()) + "\n"]
    thr = {}
    D, T = [], []
    for r in rows:
        key = (r["arm"], r.get("mu"))
        if key not in thr:
            thr[key] = arm_threshold(r["arm"], r.get("mu"))
        tel = {t["step"]: t for t in (r.get("telemetry") or [])}
        fin = isinstance(r.get("rel_l2"), float) and math.isfinite(r["rel_l2"])
        for d in r.get("curvature") or []:
            if "error" in d:
                continue
            lr = d["lr_used"]
            rec = dict(pde=r["pde"], arm=r["arm"], lr=r.get("lr") or lr, seed=r["seed"], step=d["step"],
                       final_err=r["rel_l2"] if fin else 10.0, threshold=thr[key],
                       R=lr * d["pc_top"] / thr[key], h_top=d["h_top"], h_bottom=d["h_bottom"],
                       neg_curv=max(-d["h_bottom"], 0.0) / abs(d["h_top"]) if d["h_top"] else float("nan"),
                       pc_top=d["pc_top"], cos_res_con=d["cos_res_con"],
                       grad_ratio_con_res=d["grad_con_norm"] / (d["grad_res_norm"] + 1e-30),
                       conv=max(d["h_conv"], d["pc_conv"]))
            t = tel.get(d["step"])
            rec["cos_lag1"] = t["cos_lag1"] if t else float("nan")
            D.append(rec)
    D = pd.DataFrame(D)
    D.to_csv(out / "curvature_long.csv", index=False)
    late = D[D.step >= 1000]
    summ = late.groupby(["pde", "arm", "lr"]).agg(
        n_runs=("seed", "nunique"), R_median=("R", "median"), R_in_band=("R", lambda v: float(((v > 0.5) & (v < 2)).mean())),
        h_top=("h_top", "median"), neg_curv=("neg_curv", "median"), cos_res_con=("cos_res_con", "median"),
        grad_ratio_con_res=("grad_ratio_con_res", "median"), osc_frac=("cos_lag1", lambda v: float((v < -0.5).mean())),
        final_err=("final_err", "median"), conv_median=("conv", "median")).reset_index()
    summ["pde"] = pd.Categorical(summ.pde, PDE_ORDER, ordered=True)
    summ = summ.sort_values(["pde", "arm", "lr"])
    summ.to_csv(out / "summary_by_cell.csv", index=False)
    L += ["## Per (PDE, optimizer, lr): medians over diagnostics at steps >= 1000, 3 seeds\n",
          "R = lr * preconditioned sharpness / stability threshold (R~1: edge of stability). "
          "neg_curv = |lambda_min| / lambda_max of the raw Hessian. cos_res_con = cosine between residual and "
          "constraint gradients. osc_frac = fraction of diagnostic steps with lag-1 gradient cosine < -0.5.\n",
          summ.to_markdown(index=False, floatfmt=".3g"), "\n"]

    # H1: adaptive optimizers sit at the edge of stability
    ad = summ[summ.arm.isin(["adam", "vyas_soap", "vyas_soap_moq"])]
    L += ["## H1 (edge of stability): adaptive cells with median R in [0.5, 2]: "
          f"{int(((ad.R_median > 0.5) & (ad.R_median < 2)).sum())} of {len(ad)}\n"]
    # H2: R tracks oscillation (pooled over runs x steps, adaptive arms)
    a2 = late[late.arm.isin(["adam", "vyas_soap", "vyas_soap_moq"])].dropna(subset=["cos_lag1", "R"])
    if len(a2) > 10:
        rho = stats.spearmanr(np.log10(a2.R.clip(lower=1e-12)), a2.cos_lag1)
        L += [f"## H2: Spearman(log R, lag-1 gradient cosine) over {len(a2)} (run, step) points: "
              f"rho = {rho.statistic:.3f}, p = {rho.pvalue:.3g}  (prediction: negative)\n"]
    # H3: Allen-Cahn lr 1e-2, plain vs MoQ
    h3 = summ[(summ.pde == "allen_cahn") & (summ.arm.isin(["vyas_soap", "vyas_soap_moq"]))][["arm", "lr", "R_median", "osc_frac", "final_err"]]
    L += ["## H3: Allen–Cahn, Vyas SOAP vs +MoQ across lr (prediction: at lr 1e-2 plain has R well above 1, MoQ closer to 1)\n",
          h3.to_markdown(index=False, floatfmt=".3g"), "\n"]
    # PDE property profile (all arms pooled, raw-Hessian properties)
    prof = late.groupby("pde").agg(h_top=("h_top", "median"), neg_curv=("neg_curv", "median"),
                                   cos_res_con=("cos_res_con", "median"),
                                   grad_ratio_con_res=("grad_ratio_con_res", "median")).reindex(PDE_ORDER)
    prof.to_csv(out / "pde_profile.csv")
    L += ["## PDE profile (raw loss landscape, pooled over optimizers; exploratory)\n", prof.to_markdown(floatfmt=".3g"), "\n"]
    # diagnostic reliability
    L += [f"Power-iteration convergence (relative change in last iteration): median {late.conv.median():.2e}, "
          f"90th pct {late.conv.quantile(0.9):.2e}; diagnostics with errors: "
          f"{sum(1 for r in rows for d in (r.get('curvature') or []) if 'error' in d)}\n"]
    (out / "STAGE44_RESULTS.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
