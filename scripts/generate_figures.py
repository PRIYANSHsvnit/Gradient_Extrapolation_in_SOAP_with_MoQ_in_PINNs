"""Figures for the v5 research monograph (Stages 39-46). All data from the saved analysis CSVs / raw results.
Usage: python make_figures.py   (run from anywhere; writes ./figures/*.png next to this script)"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent / "results"
FIG = HERE.parent / "outputs/figures"; FIG.mkdir(parents=True, exist_ok=True)

# reference palette (light), fixed entity -> colour mapping used in every figure
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
C = {"vyas_soap": "#2a78d6", "adam": "#eb6834", "vyas_soap_moq": "#1baf7a", "P0_paper_soap": "#eda100",
     "P3_paper_soap_moq": "#e87ba4", "P1_paper_velocity_only": "#008300", "P2_paper_extrap_only": "#6250d6"}
NAME = {"adam": "Adam", "vyas_soap": "SOAP (standard)", "vyas_soap_moq": "SOAP + MoQ",
        "P0_paper_soap": "Paper P0 (Eq. 3 SOAP)", "P3_paper_soap_moq": "Paper P3 (full SOAP+MoQ)",
        "P1_paper_velocity_only": "Paper P1 (velocity only)", "P2_paper_extrap_only": "Paper P2 (extrapolation only)"}
PDES = ["poisson", "burgers", "kovasznay", "allen_cahn", "helmholtz"]
PNAME = {"poisson": "Poisson", "burgers": "Burgers", "kovasznay": "Kovasznay", "allen_cahn": "Allen–Cahn",
         "helmholtz": "Helmholtz"}
BLUE_RAMP = ["#b7d3f2", "#6fa6e6", "#2a78d6", "#174a8a"]   # sequential (light -> dark) for ordered mu

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "savefig.dpi": 200, "savefig.bbox": "tight", "axes.titlesize": 10, "axes.titleweight": "bold"})


def save(fig, name):
    fig.savefig(FIG / name, facecolor="white"); fig.savefig(FIG / name.replace(".png", ".pdf"), facecolor="white")
    plt.close(fig); print("wrote", name)


# ---------------------------------------------------------------- Fig 1: Stage 39 benchmark (10 seeds)
d = pd.read_csv(ROOT / "stage39/descriptive_by_pde_arm.csv")
arms = ["adam", "vyas_soap", "vyas_soap_moq", "P0_paper_soap", "P3_paper_soap_moq"]
fig, ax = plt.subplots(figsize=(7.2, 3.8))
for i, p in enumerate(PDES):
    for j, a in enumerate(arms):
        r = d[(d.pde == p) & (d.arm == a)].iloc[0]
        y = i + (j - 2) * 0.14
        ax.plot([r.q25, r.q75], [y, y], color=C[a], lw=2, solid_capstyle="round")
        ax.plot(r["median"], y, "o", ms=6, color=C[a], mec="white", mew=1.2, label=NAME[a] if i == 0 else None)
ax.set_xscale("log"); ax.set_yticks(range(5)); ax.set_yticklabels([PNAME[p] for p in PDES]); ax.invert_yaxis()
ax.set_xlabel("Relative L2 error at step 5000 (median, bar = IQR; 10 seeds; log scale)")
ax.set_title("Stage 39: five optimizers on five PDEs (lr 1e-3)", loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, fontsize=8)
save(fig, "fig01_stage39_benchmark.png")

# ---------------------------------------------------------------- Fig 2: Stage 39 learning curves
lc = pd.read_csv(ROOT / "stage39/learning_curves_long.csv")
fig, axs = plt.subplots(1, 5, figsize=(11, 2.7), sharex=True)
for ax, p in zip(axs, PDES):
    for a in arms:
        m = lc[(lc.pde == p) & (lc.arm == a)].groupby("step").rel_l2.median()
        ax.plot(m.index, m.values, color=C[a], lw=1.8, label=NAME[a])
    ax.set_yscale("log"); ax.set_title(PNAME[p], loc="left"); ax.set_xlabel("step")
axs[0].set_ylabel("rel-L2 (median of 10 seeds)")
axs[0].legend(loc="upper center", bbox_to_anchor=(2.9, -0.28), ncol=5, fontsize=8)
save(fig, "fig02_stage39_learning_curves.png")

# ---------------------------------------------------------------- Fig 3: Stage 41 long horizon
lh = pd.read_csv(ROOT / "stage41/long_horizon_curves.csv")
la = [a for a in arms if a in set(lh.arm)]
fig, axs = plt.subplots(1, 5, figsize=(11, 2.7), sharex=True)
for ax, p in zip(axs, PDES):
    for a in la:
        m = lh[(lh.pde == p) & (lh.arm == a)].groupby("step").rel_l2.median()
        if len(m): ax.plot(m.index, m.values, color=C[a], lw=1.8, label=NAME[a])
    ax.set_yscale("log"); ax.set_title(PNAME[p], loc="left"); ax.set_xlabel("step")
axs[0].set_ylabel("rel-L2 (median of 3 seeds)")
axs[0].legend(loc="upper center", bbox_to_anchor=(2.9, -0.28), ncol=5, fontsize=8)
save(fig, "fig03_stage41_long_horizon.png")

# ---------------------------------------------------------------- Fig 4: Stage 42 mu x lr surface
s = pd.read_csv(ROOT / "stage42/mu_lr_median_surface.csv")
lrs = [c for c in s.columns if c not in ("pde", "mu_eff")]
fig, axs = plt.subplots(1, 5, figsize=(11, 2.7))
for ax, p in zip(axs, PDES):
    for k, mu in enumerate([0.0, 0.25, 0.5, 0.85]):
        r = s[(s.pde == p) & (np.isclose(s.mu_eff, mu))]
        if len(r):
            ax.plot([float(x) for x in lrs], r[lrs].values[0], "-o", ms=3.5, lw=1.8, color=BLUE_RAMP[k],
                    label=f"μ = {mu:g}" + (" (no MoQ)" if mu == 0 else ""))
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_title(PNAME[p], loc="left"); ax.set_xlabel("learning rate")
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
fig.subplots_adjust(wspace=0.45)
axs[0].set_ylabel("rel-L2 (median, 10 seeds)")
axs[0].legend(loc="upper center", bbox_to_anchor=(2.9, -0.3), ncol=4, fontsize=8)
save(fig, "fig04_stage42_mu_lr_surface.png")

# ---------------------------------------------------------------- Fig 5: Stage 43 step-matched control
sm = pd.read_csv(ROOT / "stage43/step_matched_control.csv")
lab = [f"{PNAME[r.pde]}  μ={r.mu:g}, lr={r.moq_lr:g}" for r in sm.itertuples()]
fig, ax = plt.subplots(figsize=(7.2, 4.2))
ser = [("r_orig", "MoQ vs plain SOAP, same lr (total MoQ effect)", "#1baf7a"),
       ("r_step", "plain SOAP at matched step vs same lr (step-size part)", "#2a78d6"),
       ("r_resid", "MoQ vs step-matched plain SOAP (beyond step size)", "#eb6834")]
for k, (col, nm, cc) in enumerate(ser):
    ax.plot(sm[col], np.arange(len(sm)) + (k - 1) * 0.22, "o", ms=6, color=cc, mec="white", mew=1, label=nm.replace(chr(10), " "))
ax.axvline(1, color=INK2, lw=1)
ax.set_xscale("log"); ax.set_yticks(range(len(sm))); ax.set_yticklabels(lab, fontsize=8); ax.invert_yaxis()
ax.set_xlabel("error ratio (paired geometric mean; < 1 = better)")
ax.set_title("Stage 43: is MoQ just a smaller step? (10 seeds per cell)", loc="left")
ax.legend(loc="upper center", bbox_to_anchor=(0.35, -0.13), ncol=1, fontsize=8)
save(fig, "fig05_stage43_step_matched.png")

# ---------------------------------------------------------------- Fig 6: Stage 44 R trajectory
tr = pd.read_csv(ROOT / "stage44/R_trajectory_by_arm.csv").set_index("step")
fig, ax = plt.subplots(figsize=(7.2, 3.4))
for a in arms:
    ax.plot(tr.index, tr[a], lw=2, color=C[a], label=NAME[a])
ax.axhline(1, color=INK2, lw=1, ls="--"); ax.text(52, 1.03, "edge of stability (R = 1)", va="bottom", fontsize=8, color=INK2)
ax.set_xscale("log"); ax.set_ylim(0, 1.3); ax.set_xlabel("training step (log)")
ax.set_ylabel("R = lr · preconditioned sharpness / c*")
ax.set_title("Stage 44: every optimizer climbs to its own stability threshold", loc="left")
ax.legend(loc="lower right", fontsize=8)
save(fig, "fig06_stage44_R_trajectory.png")

# ---------------------------------------------------------------- Fig 7: universal law (headline)
U = pd.read_csv(ROOT / "stage46/universal_law_runs.csv")
fig, ax = plt.subplots(figsize=(6.4, 5.0))
rng = np.random.default_rng(0)
groups = [("MoQ, Adam", (U.mu > 0) & U.arm.str.startswith("adam"), "#1baf7a", "^"),
          ("MoQ, SOAP", (U.mu > 0) & U.arm.str.startswith("vyas"), "#2a78d6", "o"),
          ("no extrapolation (Adam, SOAP)", U.mu == 0, "#eb6834", "s")]
for nm, msk, cc, mk in groups:
    q = U[msk]
    x = q.threshold * np.exp(rng.normal(0, 0.03, len(q)))
    ax.scatter(x, q.lr_pc, s=22, color=cc, marker=mk, edgecolor="white", linewidth=0.6, label=f"{nm} (n={len(q)})", zorder=3)
xx = np.geomspace(10, 100, 50)
ax.plot(xx, xx, color=INK, lw=1.2, zorder=2, label="theory: measured = c*")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(10, 100); ax.set_ylim(10, 100)
tk = [14.1, 19, 28.9, 38, 52, 78]
ax.set_xticks(tk); ax.set_xticklabels([f"{t:g}" for t in tk]); ax.set_yticks([10, 20, 30, 50, 80]); ax.set_yticklabels(["10", "20", "30", "50", "80"])
ax.minorticks_off()
ax.set_xlabel("predicted threshold c* = 2(1+β₁) / ((1−β₁)(1+2μ))")
ax.set_ylabel("measured lr · preconditioned sharpness (run median)")
ax.set_title("The MoQ stability law (Stages 44–46, 165 runs)", loc="left")
ax.text(10.7, 75, "MoQ runs: slope 1.014 [0.995, 1.032]\nr² = 0.991, n = 105", fontsize=8.5, color=INK, va="top")
ax.legend(loc="lower right", fontsize=8)
save(fig, "fig07_universal_law.png")

# ---------------------------------------------------------------- Fig 8: mu dose-response (Stage 45 + 44)
rl = pd.read_csv(ROOT / "stage45/run_level.csv")
rl = rl[(rl.lr == 1e-3) & rl.arm.isin(["vyas_soap", "vyas_soap_moq"])].copy()
rl["mu"] = np.where(rl.arm == "vyas_soap", 0.0, rl.mu)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
mus = np.linspace(0, 0.9, 100)
ax.plot(mus, 78 / (1 + 2 * mus), color=INK, lw=1.4, label="theory 78 / (1+2μ)", zorder=2)
pc = {"poisson": "#2a78d6", "burgers": "#eb6834", "kovasznay": "#1baf7a", "allen_cahn": "#eda100", "helmholtz": "#e87ba4"}
for k, p in enumerate(PDES):
    q = rl[rl.pde == p]
    ax.scatter(q.mu + (k - 2) * 0.012, q.lr_pc, s=20, color=pc[p], edgecolor="white", linewidth=0.6, label=PNAME[p], zorder=3)
ax.set_xlabel("MoQ coefficient μ (0 = plain SOAP)"); ax.set_ylabel("lr · preconditioned sharpness (per run)")
ax.set_title("Stages 44–45: SOAP's operating point follows 78/(1+2μ)", loc="left")
ax.legend(fontsize=8, ncol=2, loc="upper right")
save(fig, "fig08_mu_dose.png")

# ---------------------------------------------------------------- Fig 9: gates (Stage 45)
r45 = pd.read_csv(ROOT / "stage45/run_level.csv")
r45 = r45[r45.lr == 1e-3]
cfg = [("vyas_soap", 0.0, "plain\nSOAP", 78), ("vyas_soap_moq", 0.85, "MoQ\n(μ=.85)", 28.9),
       ("vyas_soap_moq_flip", 0.85, "flip-gated\nMoQ", 28.9), ("vyas_soap_moq_shrink", 0.85, "shrink-gated\nMoQ", 57)]
gc = ["#2a78d6", "#1baf7a", "#6250d6", "#eda100"]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for k, (a, mu, nm, th) in enumerate(cfg):
    q = r45[(r45.arm == a) & np.isclose(r45.mu, mu)]
    axs[0].scatter(np.full(len(q), k) + rng.normal(0, 0.06, len(q)), q.lr_pc, s=20, color=gc[k], edgecolor="white", linewidth=0.6)
    axs[0].plot([k - 0.3, k + 0.3], [th, th], color=INK, lw=1.4)
    med = q.groupby("pde").final_err.median().reindex(PDES)
    axs[1].plot(range(5), med.values, "-o", ms=4, lw=1.6, color=gc[k], label=nm.replace(chr(10), " "))
axs[0].set_xticks(range(4)); axs[0].set_xticklabels([c[2] for c in cfg], fontsize=8)
axs[0].set_ylabel("lr · preconditioned sharpness (per run)"); axs[0].set_title("Operating point (black bar = predicted c*)", loc="left")
axs[1].set_yscale("log"); axs[1].set_xticks(range(5)); axs[1].set_xticklabels([PNAME[p] for p in PDES], fontsize=8)
axs[1].set_ylabel("rel-L2 (median, 3 seeds)"); axs[1].set_title("Accuracy", loc="left"); axs[1].legend(fontsize=8)
save(fig, "fig09_gates.png")

# ---------------------------------------------------------------- Fig 10: PDE profile (Stage 44)
sb = pd.read_csv(ROOT / "stage44/summary_by_cell.csv")
sb = sb[sb.lr == 1e-3]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
for j, a in enumerate(arms):
    q = sb[sb.arm == a].set_index("pde").reindex(PDES)
    x = np.arange(5) + (j - 2) * 0.15
    axs[0].bar(x, q.h_top, width=0.14, color=C[a], label=NAME[a])
    axs[1].bar(x, q.cos_res_con, width=0.14, color=C[a])
axs[0].set_yscale("log"); axs[0].set_ylabel("raw Hessian top eigenvalue (median)")
axs[0].set_title("Loss-landscape sharpness by PDE", loc="left")
axs[1].axhline(0, color=INK2, lw=1); axs[1].set_ylabel("cos(residual grad, BC/IC grad)")
axs[1].set_title("Residual vs boundary-condition gradient conflict", loc="left")
for ax in axs:
    ax.set_xticks(range(5)); ax.set_xticklabels([PNAME[p] for p in PDES], fontsize=8)
axs[0].legend(fontsize=7.5, loc="upper left")
save(fig, "fig10_pde_profile.png")
