"""Stage 49 analysis (prespecified in stage49/STAGE49_PROTOCOL.md): higher learning rates for P3-best (variant F1,
inverse roots recomputed every step) on Burgers.

Usage:
  python stage49_analysis.py <stage49 results.jsonl> <out_dir> [<archived_47a_burgers.jsonl>]

The archived 47A rows (read-only subset of stage47/kaggle_results_47a/results.jsonl, extracted by
build_stage49_notebooks.py) default to archived_47a_burgers.jsonl next to this script / in the working directory.
Conventions (as Stages 39-48): outcome = log10 rel-L2; non-finite / failed runs -> rel-L2 = 10; exact two-sided
Wilcoxon on paired seeds; Holm over the two prespecified comparisons; Stage 40 learning-rate selection rule.
"""
import json
import math
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
for d in (HERE, HERE.parent / "stage47", HERE.parent / "stage46", HERE.parent / "stage44"):
    sys.path.append(str(d))
import stage47_analysis as A47  # noqa: E402

PDE = "burgers"
ARM = "P3_paper_soap_moq"
VARIANT = "F1"
DAMPING, PAPER_KW = A47.VARIANTS[VARIANT]          # (0.3, {"precondition_frequency": 1})
ARCHIVED_LR = 1e-2                                 # 47A selected lr for P3:F1 on Burgers
NEW_LRS = [2e-2, 3e-2, 5e-2, 1e-1]
TUNE_SEEDS = (600, 601, 602)
CONFIRM_SEEDS = tuple(range(610, 620))
COMPARATORS = {"adam": 3e-4, "vyas_soap": 3e-3}    # archived 47A Burgers V_confirm arms and their selected lr
ARCHIVE_NAME = "archived_47a_burgers.jsonl"


def find_archive(p=None):
    for c in ([Path(p)] if p else []) + [Path(ARCHIVE_NAME), HERE / ARCHIVE_NAME]:
        if c.exists():
            return c
    raise FileNotFoundError(ARCHIVE_NAME)


def is_f1(r):
    return r["pde"] == PDE and r["arm"] == ARM and r.get("variant") == VARIANT


def tuning_rows(new, arch):
    """Archived 47A T_tune F1 rows (lr 3e-4..1e-2) + new Stage 49 T_tune rows (2e-2..1e-1)."""
    a = [r for r in arch if r["phase"] == "T_tune" and is_f1(r)]
    n = [r for r in new if r.get("phase") == "T_tune" and is_f1(r)]
    assert not ({r["lr"] for r in n} & {r["lr"] for r in a}), "new tuning lr overlaps archived grid"
    return a + n


def selection(new, arch):
    T = A47.frame(tuning_rows(new, arch))
    T["cfg"] = "P3:F1"
    sel = A47.select_lr(T)[(PDE, "P3:F1")]
    return T, float(sel[0])


def confirm_plan(new, arch):
    """Deterministic: [] if the selected lr stays at the archived 1e-2, else one spec (P3:F1 at the selected lr)."""
    _, lr = selection(new, arch)
    if math.isclose(lr, ARCHIVED_LR):
        return []
    return [dict(pde=PDE, arm=ARM, variant=VARIANT, damping=DAMPING, paper_kw=PAPER_KW, lr=lr)]


def replay_check(new, arch):
    ref = {r["seed"]: r for r in arch if r["phase"] == "T_tune" and is_f1(r) and math.isclose(r["lr"], ARCHIVED_LR)}
    out = []
    for r in sorted((r for r in new if r.get("phase") == "R_replay"), key=lambda r: r["seed"]):
        a = ref.get(r["seed"])
        x, y = r.get("rel_l2"), a.get("rel_l2") if a else None
        same = a is not None and r.get("status") == a.get("status") and x == y
        rd = abs(x - y) / abs(y) if isinstance(x, float) and isinstance(y, float) and y else None
        out.append(dict(seed=r["seed"], archived=y, replay=x, status=r.get("status"), device=r.get("device"),
                        rel_diff=rd, verdict="IDENTICAL" if same else "DIFFERENT"))
    return out


def main(res, out_dir, archive=None):
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    new, arch = A47.load(res), A47.load(find_archive(archive))
    L = ["# Stage 49 results (auto-generated; prespecified in STAGE49_PROTOCOL.md)\n",
         "P3-best on Burgers = P3 variant F1 (inverse roots recomputed every step), damping 0.3, other settings at the 47A base.\n"]

    # --- replay
    rp = replay_check(new, arch)
    L += ["## Replay of the archived 47A lr = 1e-2 tuning runs (reproducibility check)\n",
          pd.DataFrame(rp).to_markdown(index=False, floatfmt=".6g") if rp else "(no replay rows)", "\n"]

    # --- tuning
    T, lr_sel = selection(new, arch)
    tab = (T.groupby("lr").agg(n=("err", "size"), finite=("finite", "sum"), median_rel_l2=("err", "median"),
                               median_log10=("log_err", "median"), max_rel_l2=("err", "max")).reset_index())
    tab["source"] = ["47A archive" if lr <= ARCHIVED_LR + 1e-12 else "Stage 49" for lr in tab.lr]
    fails = T[~T.finite][["lr", "seed", "status"]]
    tab.to_csv(out / "tuning_table.csv", index=False)
    L += ["## Tuning (seeds 600-602), Stage 40 rule: max #finite, then min median log10 error, then smaller lr\n",
          tab.to_markdown(index=False, floatfmt=".4g"), "\n",
          "Failed / non-finite tuning runs:\n", fails.to_markdown(index=False) if len(fails) else "none", "\n",
          f"**Selected lr: {lr_sel:g}**" + (" (unchanged from 47A: no confirmation phase, decision D0)" if math.isclose(lr_sel, ARCHIVED_LR)
                                            else " (higher than 47A: confirmation on seeds 610-619)"), "\n"]
    json.dump(dict(selected_lr=lr_sel, plan=confirm_plan(new, arch)), open(out / "selection.json", "w"), indent=1)

    # --- confirmation
    V = [r for r in new if r.get("phase") == "V_confirm" and is_f1(r)]
    recs = []
    lr_conf = lr_sel
    if math.isclose(lr_sel, ARCHIVED_LR) and V:   # only in the forced dry run: confirmation rows without a selection
        lr_conf = float(V[0]["lr"])
        L += [f"WARNING: V_confirm rows at lr {lr_conf:g} exist although the rule selected 1e-2 (dry-run force?).\n"]
    if not math.isclose(lr_conf, ARCHIVED_LR):
        lr_sel = lr_conf
        D = A47.frame(V + [r for r in arch if r["phase"] == "V_confirm" and r["pde"] == PDE
                           and (r["arm"] in COMPARATORS or is_f1(r))])
        D["arm_tag"] = ["P3F1_new" if (a == ARM and math.isclose(lr, lr_sel)) else ("P3F1_1e-2" if a == ARM else a)
                        for a, lr in zip(D.arm, D.lr)]
        for a, lr in COMPARATORS.items():
            assert set(D[(D.arm == a)].lr.round(10)) == {lr}, f"unexpected archived lr for {a}"
        nv = D[D.arm_tag == "P3F1_new"]
        L += [f"## Confirmation (seeds 610-619): P3:F1 at lr {lr_sel:g}\n",
              f"runs {len(nv)}, finite {int(nv.finite.sum())}, median rel-L2 {nv.err.median():.4g}; "
              f"failures: {nv[~nv.finite][['seed', 'status']].to_dict('records') or 'none'}\n"]
        rs = []
        for name, b in (("P3:F1@new lr vs Adam (archived 47A)", "adam"), ("P3:F1@new lr vs standard SOAP (archived 47A)", "vyas_soap")):
            x = nv.set_index("seed").log_err; y = D[D.arm_tag == b].set_index("seed").log_err
            common = sorted(set(x.index) & set(y.index))
            rs.append(dict(comparison=name, median_first=float(10 ** x.loc[common].median()),
                           median_second=float(10 ** y.loc[common].median()),
                           **A47.paired(x.loc[common].values, y.loc[common].values)))
        for r, h in zip(rs, A47.holm([r["p"] for r in rs])):
            r["p_holm"] = float(h)
            r["verdict"] = ("first better" if r["geo_ratio"] < 1 else "first worse") if h < 0.05 else "n.s."
        recs = rs
        ra2 = {"first better": "D1: significantly better than Adam on Burgers at the higher lr",
               "first worse": "D3: significantly worse than Adam", "n.s.": "D2: not significantly different from Adam"}[rs[0]["verdict"]]
        ra1 = ("E1: still significantly worse than standard SOAP" if rs[1]["verdict"] == "first worse" else
               "E2: NOT significantly worse than standard SOAP (paper's P3-vs-SOAP claim on Burgers must be restricted)")
        L += [pd.DataFrame(rs).to_markdown(index=False, floatfmt=".4g"), "\n", f"**{ra2}.**  **{ra1}.**\n"]
        x = nv.set_index("seed").log_err; y = D[D.arm_tag == "P3F1_1e-2"].set_index("seed").log_err
        common = sorted(set(x.index) & set(y.index))
        if len(common) >= 5:
            d = A47.paired(x.loc[common].values, y.loc[common].values)
            L += [f"Descriptive (not in Holm): new lr vs archived 47A P3:F1 at 1e-2, n={d['n']}, wins {d['wins']}, "
                  f"geo ratio {d['geo_ratio']:.3g}, p {d['p']:.3g}\n"]
    else:
        L += ["## Confirmation\nNot run (selected lr unchanged). The 47A confirmation result stands: P3:F1 at 1e-2 "
              "median 0.231 vs Adam 0.240 (n.s.) and vs standard SOAP 0.017.\n"]
    pd.DataFrame(recs).to_csv(out / "confirm_holm.csv", index=False)
    A47.write(out, "STAGE49_RESULTS.md", L)
    return dict(selected_lr=lr_sel, replay=rp, confirm=recs)


if __name__ == "__main__":
    main(*sys.argv[1:4])
