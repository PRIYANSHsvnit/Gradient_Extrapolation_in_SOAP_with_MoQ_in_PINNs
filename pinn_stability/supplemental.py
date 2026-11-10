"""Reconstruct the exploratory summary tables missing from original entry points.

These analyses are post hoc. Their inclusion does not make them prespecified.
"""
import numpy as np
import pandas as pd
from scipy import stats

from .analysis import holm, penalized_error
from .archive import rows


def late_telemetry(run):
    return [t for t in run.get("telemetry", []) if t["step"] > 1000 and t["batch_boundary"] == 0]


def stage41(output):
    base = [r for r in rows(39) if r["phase"] == "B_main"]
    dose = [r for r in rows(41) if r["phase"] == "M_dose"]
    comparisons = []
    for pde in ("allen_cahn", "helmholtz", "poisson"):
        for arm, baseline in [("P3_paper_soap_moq", "P0_paper_soap"), ("vyas_soap_moq", "vyas_soap")]:
            z = {r["seed"]: penalized_error(r) for r in base if r["pde"] == pde and r["arm"] == baseline}
            family = []
            for mu in (.25, .5, .85):
                source = base if mu == .85 else dose
                current = {r["seed"]: penalized_error(r) for r in source if r["pde"] == pde and
                           r["arm"] == arm and (mu == .85 or r["mu"] == mu)}
                seeds = sorted(current.keys() & z.keys())
                delta = np.log10([current[s] for s in seeds]) - np.log10([z[s] for s in seeds])
                family.append({"pde": pde, "arm": arm, "mu": mu, "wins": int(sum(delta < 0)),
                               "ratio_vs_mu0": round(float(10 ** delta.mean()), 3),
                               "p": stats.wilcoxon(delta).pvalue})
            for record, p in zip(family, holm([r["p"] for r in family])):
                record.pop("p")
                record["p_holm"] = round(p, 4)
            comparisons.extend(family)
    pd.DataFrame(comparisons).to_csv(output / "stage41/mu_dose_paired_vs_mu0.csv", index=False)
    observations = []
    for run in base + dose:
        if run["arm"] not in ("vyas_soap", "vyas_soap_moq"):
            continue
        mu = 0.0 if run["arm"] == "vyas_soap" else (run.get("mu") if run.get("mu") is not None else .85)
        for point in late_telemetry(run):
            observations.append({"pde": run["pde"], "mu": mu, "cos": point["cos_lag1"], "upd": point["update_norm"]})
    frame = pd.DataFrame(observations)
    result = frame.groupby(["pde", "mu"]).agg(median_cos_lag1=("cos", "median"),
              frac_oscillating=("cos", lambda v: (v < -.5).mean()), median_update_norm=("upd", "median")).reset_index()
    result.round(3).to_csv(output / "stage41/vyas_moq_oscillation_by_mu.csv", index=False)


def stage42(output):
    records = []
    for run in rows(42):
        if run["phase"] != "D_mu_lr" or run["status"] != "OK":
            continue
        points = late_telemetry(run)
        update = float(np.median([p["update_norm"] for p in points]))
        mu = 0.0 if run["arm"] == "vyas_soap" else run["mu"]
        records.append({"pde": run["pde"], "lr": run["lr"], "mu": mu, "seed": run["seed"],
                        "upd": update, "step_ratio": update / run["lr"], "err": run["rel_l2"]})
    frame = pd.DataFrame(records)
    frame.to_csv(output / "stage42/update_norm_by_mu_lr.csv", index=False)
    regression = []
    for pde, group in frame.groupby("pde"):
        y = np.log10(group.err.to_numpy())
        lr, step, mu = np.log10(group.lr), np.log10(group.upd), group.mu
        def fit(x):
            design = np.column_stack(x)
            residual = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
            sse = float(residual @ residual)
            return sse, 1 - sse / float(np.sum((y - y.mean()) ** 2))
        one = np.ones(len(group))
        lr_sse, lr_r2 = fit([one, lr, lr ** 2])
        step_sse, step_r2 = fit([one, step, step ** 2])
        full_sse, full_r2 = fit([one, step, step ** 2, mu, mu * step])
        f_value = ((step_sse - full_sse) / 2) / (full_sse / (len(group) - 5))
        regression.append({"pde": pde, "n": len(group), "R2_lr_only": round(lr_r2, 3),
                           "R2_step_size": round(step_r2, 3), "R2_step_size_plus_mu": round(full_r2, 3),
                           "F_mu_beyond_step": round(f_value, 2),
                           "p": float(f"{stats.f.sf(f_value, 2, len(group)-5):.3g}")})
    pd.DataFrame(regression).to_csv(output / "stage42/step_size_explains_moq.csv", index=False)
