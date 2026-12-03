"""Post-hoc reanalysis of EXISTING results for the professor's review points (no new training runs).

Run from the release root (needs numpy and scipy):
    python scripts/posthoc_review_checks.py
Writes outputs/posthoc_review_checks.md. Reported in the paper's robustness-check table.

All analyses here are post hoc and are labelled as such in the paper.
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "posthoc_review_checks.md"
rng = np.random.default_rng(20261202)
lines = []


def out(s=""):
    print(s)
    lines.append(s)


def load_jsonl(p):
    import gzip
    rows = []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                rows.append(json.loads(ln))
    return rows


def ols_slope(x, y):
    x, y = np.asarray(x), np.asarray(y)
    b, a = np.polyfit(x, y, 1)
    return b


def ols_ci(x, y):
    r = stats.linregress(x, y)
    t = stats.t.ppf(0.975, len(x) - 2)
    return r.slope, r.slope - t * r.stderr, r.slope + t * r.stderr, r.rvalue ** 2


# ---------------------------------------------------------------------------- 1. law dependence
import csv

law = []
with open(ROOT / "results/stage46/universal_law_runs.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        r["mu"] = float(r["mu"]); r["width"] = int(r["width"]); r["seed"] = int(r["seed"])
        r["lr_pc"] = float(r["lr_pc"]); r["threshold"] = float(r["threshold"])
        law.append(r)
ext = [r for r in law if r["mu"] > 0]
out("# Post-hoc reanalysis for the review (existing data only)")
out()
out("## A. Pooled stability law: dependence-aware uncertainty (review point 3)")
out(f"Extrapolation runs: n = {len(ext)}; PDEs = {sorted(set(r['pde'] for r in ext))}; seeds = {sorted(set(r['seed'] for r in ext))}; "
    f"distinct predicted thresholds = {sorted(set(round(r['threshold'], 2) for r in ext))}")
X = np.log([r["threshold"] for r in ext]); Y = np.log([r["lr_pc"] for r in ext])
s, lo, hi, r2 = ols_ci(X, Y)
out(f"- Naive OLS (as in paper): slope {s:.3f}, 95% CI [{lo:.3f}, {hi:.3f}], r^2 {r2:.3f}")

pdes = sorted(set(r["pde"] for r in ext)); seeds = sorted(set(r["seed"] for r in ext))
by_pde = defaultdict(list); by_seed = defaultdict(list); by_ps = defaultdict(list)
for i, r in enumerate(ext):
    by_pde[r["pde"]].append(i); by_seed[r["seed"]].append(i); by_ps[(r["pde"], r["seed"])].append(i)


def boot(groups_fn, B=20000):
    sl = []
    for _ in range(B):
        idx = groups_fn()
        xs, ys = X[idx], Y[idx]
        if np.ptp(xs) == 0:
            continue
        sl.append(ols_slope(xs, ys))
    sl = np.array(sl)
    return np.percentile(sl, [2.5, 97.5]), sl


def pde_cluster():
    pick = rng.choice(pdes, len(pdes), replace=True)
    return np.concatenate([by_pde[p] for p in pick])


def twoway():
    pp = rng.choice(pdes, len(pdes), replace=True)
    ss = rng.choice(seeds, len(seeds), replace=True)
    return np.concatenate([by_ps[(p, q)] for p in pp for q in ss])


ci_p, _ = boot(pde_cluster)
ci_2, _ = boot(twoway)
out(f"- PDE-cluster bootstrap (resample the 5 PDEs): 95% CI [{ci_p[0]:.3f}, {ci_p[1]:.3f}]")
out(f"- Two-way cluster bootstrap (PDEs x seeds): 95% CI [{ci_2[0]:.3f}, {ci_2[1]:.3f}]")

# cell-level regression: one point per (optimizer cell, PDE) median over seeds -> removes seed pseudo-replication
cell = defaultdict(list)
for r in ext:
    cell[(r["arm"], r["mu"], r["width"], r["pde"])].append(r)
cx = np.log([v[0]["threshold"] for v in cell.values()])
cy = np.log([np.median([q["lr_pc"] for q in v]) for v in cell.values()])
s2, lo2, hi2, r22 = ols_ci(cx, cy)
out(f"- Seed-averaged regression (one point per optimizer-cell x PDE, n = {len(cx)}): slope {s2:.3f}, 95% CI [{lo2:.3f}, {hi2:.3f}]")
# fully aggregated: one point per optimizer cell (median over PDEs and seeds)
oc = defaultdict(list)
for r in ext:
    oc[(r["arm"], r["mu"], r["width"])].append(r)
ox = np.log([v[0]["threshold"] for v in oc.values()])
oy = np.log([np.median([q["lr_pc"] for q in v]) for v in oc.values()])
s3, lo3, hi3, r23 = ols_ci(ox, oy)
out(f"- Fully aggregated (one point per optimizer cell, n = {len(ox)}): slope {s3:.3f}, 95% CI [{lo3:.3f}, {hi3:.3f}], r^2 {r23:.3f}")

out("- Leave-one-PDE-out slopes: " + ", ".join(
    f"{p}: {ols_slope(X[[i for i in range(len(ext)) if ext[i]['pde'] != p]], Y[[i for i in range(len(ext)) if ext[i]['pde'] != p]]):.3f}" for p in pdes))
out("- Per-PDE slopes (21 runs each): " + ", ".join(f"{p}: {ols_slope(X[by_pde[p]], Y[by_pde[p]]):.3f}" for p in pdes))
out("- Per-seed slopes (35 runs each): " + ", ".join(f"{q}: {ols_slope(X[by_seed[q]], Y[by_seed[q]]):.3f}" for q in seeds))
ratios = np.exp(Y - X)
out(f"- measured/predicted per run: median {np.median(ratios):.3f}, range {ratios.min():.2f}-{ratios.max():.2f}; "
    f"per-PDE median ratio: " + ", ".join(f"{p} {np.median(ratios[by_pde[p]]):.3f}" for p in pdes))
out("- Caveat: only five distinct predicted thresholds; the slope is effectively anchored by five optimizer settings.")
out()

# ---------------------------------------------------------------------------- 2. seed variability (point 4)
out("## B. Seed-to-seed variability of the operating point (review point 4)")
cells_all = defaultdict(list)
for r in law:
    cells_all[(r["arm"], r["mu"], r["width"], r["pde"])].append(r["lr_pc"])
cv = []; spread = []
for k, v in cells_all.items():
    v = np.array(v)
    cv.append(np.std(v, ddof=1) / np.mean(v)); spread.append((v.max() - v.min()) / np.median(v))
cv = np.array(cv); spread = np.array(spread)
out(f"- {len(cv)} (optimizer cell x PDE) groups of 3 seeds: median CV {np.median(cv) * 100:.1f}%, 90th pct CV {np.percentile(cv, 90) * 100:.1f}%, max CV {cv.max() * 100:.1f}%")
out(f"- (max-min)/median across seeds: median {np.median(spread) * 100:.1f}%, max {spread.max() * 100:.1f}%")
ext_cv = [np.std(v, ddof=1) / np.mean(v) for k, v in cells_all.items() if k[1] > 0]
out(f"- extrapolation groups only (n={len(ext_cv)}): median CV {np.median(ext_cv) * 100:.1f}%, max {np.max(ext_cv) * 100:.1f}%")
out()

# ---------------------------------------------------------------------------- 3. SOAP mu sweep slope 0.93 (point 4)
out("## C. SOAP mu-sweep (beta1 = 0.95, width 128) slope (review point 4)")
sw = [r for r in law if r["arm"] == "vyas_soap_moq" and r["width"] == 128 and r["mu"] > 0]
sx = np.log([r["threshold"] for r in sw]); sy = np.log([r["lr_pc"] for r in sw])
s4, lo4, hi4, r24 = ols_ci(sx, sy)
out(f"- n = {len(sw)}: slope {s4:.3f}, naive 95% CI [{lo4:.3f}, {hi4:.3f}], r^2 {r24:.3f}")
sw_pde = defaultdict(list)
for i, r in enumerate(sw):
    sw_pde[r["pde"]].append(i)
bs = []
for _ in range(20000):
    pick = rng.choice(list(sw_pde), len(sw_pde), replace=True)
    idx = np.concatenate([sw_pde[p] for p in pick])
    bs.append(ols_slope(sx[idx], sy[idx]))
out(f"- PDE-cluster bootstrap 95% CI [{np.percentile(bs, 2.5):.3f}, {np.percentile(bs, 97.5):.3f}]")
for mu in (0.25, 0.5, 0.85):
    v = [r["lr_pc"] / r["threshold"] for r in sw if r["mu"] == mu]
    out(f"- mu = {mu}: median measured/predicted {np.median(v):.3f} (range {min(v):.2f}-{max(v):.2f})")
pl = [r["lr_pc"] for r in law if r["arm"] == "vyas_soap" and r["width"] == 128 and r["mu"] == 0]
out(f"- plain SOAP (mu=0, beta1 .95, width 128, n={len(pl)}): median measured/78 = {np.median(pl) / 78:.3f}; excluding Burgers "
    f"{np.median([r['lr_pc'] for r in law if r['arm'] == 'vyas_soap' and r['width'] == 128 and r['mu'] == 0 and r['pde'] != 'burgers']) / 78:.3f}")
eff = (1 + 2 * 0.85) ** s4
out(f"- implied effective factor at mu=0.85 with slope {s4:.3f}: (1+2mu)^slope = {eff:.2f} vs 2.70")
out()

# ---------------------------------------------------------------------------- 4. Kovasznay joint metric (point 6)
out("## D. Kovasznay under the joint (u,v,p) error (the source study's metric) (review point 6)")


def paired_table(rows, label):
    kov = [r for r in rows if r["pde"] == "kovasznay"]
    by = defaultdict(dict)
    for r in kov:
        val = r.get("joint_uvp_l2")
        if r.get("status") != "OK" or val is None or not np.isfinite(val):
            val = 10.0
        by[r["arm"]][r["seed"]] = val
    out(f"**{label}** (median joint-uvp rel-L2; failures scored 10)")
    for a in sorted(by):
        out(f"- {a}: median {np.median(list(by[a].values())):.4g} (n={len(by[a])})")
    return by


def contrast(by, a, b):
    common = sorted(set(by[a]) & set(by[b]))
    if len(common) < 5:
        return
    la = np.log10([by[a][s] for s in common]); lb = np.log10([by[b][s] for s in common])
    d = la - lb
    p = stats.wilcoxon(la, lb, method="exact").pvalue if np.any(d != 0) else 1.0
    out(f"  - {a} vs {b}: geo-mean ratio {10 ** d.mean():.3g}, wins {int((d < 0).sum())}/{len(d)}, exact Wilcoxon p = {p:.2g}")


s39 = [r for r in load_jsonl(ROOT / "archive/stage39/results.jsonl.gz") if r.get("phase") == "B_main"]
by39 = paired_table(s39, "Stage 39, lr 1e-3, 10 seeds")
for a, b in [("vyas_soap", "adam"), ("vyas_soap_moq", "vyas_soap"), ("P3_paper_soap_moq", "vyas_soap"),
             ("P3_paper_soap_moq", "P0_paper_soap"), ("P3_paper_soap_moq", "adam"), ("P1_paper_velocity_only", "P0_paper_soap")]:
    if a in by39 and b in by39:
        contrast(by39, a, b)
s40 = [r for r in load_jsonl(ROOT / "archive/stage40/results.jsonl.gz") if r.get("phase") == "V_confirm"]
if s40:
    by40 = paired_table(s40, "Stage 40, tuned lr, 10 confirmation seeds")
    arms40 = sorted(by40)
    for a, b in [("vyas_soap", "adam"), ("P3_paper_soap_moq", "vyas_soap"), ("P3_paper_soap_moq", "adam"), ("P3_paper_soap_moq", "P0_paper_soap")]:
        if a in by40 and b in by40:
            contrast(by40, a, b)
# rank agreement between velocity metric and joint metric
for lab, rows in [("Stage 39", s39), ("Stage 40", s40)]:
    k = defaultdict(lambda: ([], []))
    for r in rows:
        if r["pde"] == "kovasznay" and r.get("status") == "OK" and r.get("joint_uvp_l2") is not None:
            k[r["arm"]][0].append(r["rel_l2"]); k[r["arm"]][1].append(r["joint_uvp_l2"])
    if k:
        arms = sorted(k)
        rv = stats.spearmanr([np.median(k[a][0]) for a in arms], [np.median(k[a][1]) for a in arms])
        out(f"- {lab}: Spearman rank correlation of arm medians, velocity vs joint metric: rho = {rv.statistic:.3f} over {len(arms)} arms")
out()

# ---------------------------------------------------------------------------- 5. damping sensitivity vs gap (point 1)
out("## E. Sensitivity of the reconstruction to damping vs the size of the gap (review point 1)")
pil = [r for r in load_jsonl(ROOT / "archive/stage39/results.jsonl.gz") if r.get("phase") == "A_pilot"]
grid = defaultdict(lambda: defaultdict(list))
for r in pil:
    v = r["rel_l2"] if r.get("status") == "OK" and r["rel_l2"] is not None and np.isfinite(r["rel_l2"]) else 10.0
    grid[(r["arm"], r["pde"])][r["damping"]].append(v)
out("Pilot (2000 steps, 2 seeds, lr 1e-3): best/worst geometric-mean error over damping in {0.1, 0.3, 1, 3}")
for arm in ("P0_paper_soap", "P3_paper_soap_moq"):
    for pde in ("poisson", "burgers", "kovasznay", "allen_cahn", "helmholtz"):
        g = grid.get((arm, pde))
        if not g:
            continue
        gm = {lam: 10 ** np.mean(np.log10(v)) for lam, v in g.items()}
        best = min(gm, key=gm.get); worst = max(gm, key=gm.get)
        out(f"- {arm}, {pde}: best lambda {best} ({gm[best]:.3g}), worst {worst} ({gm[worst]:.3g}), spread x{gm[worst] / gm[best]:.2f}")
# compare against main-run gap P3 / standard SOAP at lr 1e-3
for pde in ("poisson", "burgers", "kovasznay", "allen_cahn", "helmholtz"):
    p3 = [r["rel_l2"] for r in s39 if r["pde"] == pde and r["arm"] == "P3_paper_soap_moq" and r.get("status") == "OK"]
    sp = [r["rel_l2"] for r in s39 if r["pde"] == pde and r["arm"] == "vyas_soap" and r.get("status") == "OK"]
    out(f"- main-run median gap P3/standard SOAP on {pde}: x{np.median(p3) / np.median(sp):.1f}")
out()
OUT.parent.mkdir(exist_ok=True)
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(f"\nwrote {OUT}")
