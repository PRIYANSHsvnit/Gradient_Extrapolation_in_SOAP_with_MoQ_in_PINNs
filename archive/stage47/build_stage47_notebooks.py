"""Builds the three Stage 47 Kaggle notebooks (registered in STAGE47_PROTOCOL.md); reuses the Kaggle-tested
setup/launcher of Stages 40-46.
  stage47a_reconstruction.ipynb       47A: P3 reconstruction variants x lr (tuning) -> 10-seed confirmation; kovasznay01
  stage47b_ten_seeds.ipynb            47B: seeds 503-509 for every Stage 44-46 mechanism cell (with diagnostics)
  stage47c_architecture_weight.ipynb  47C: Fourier-feature network; constraint weight 1 and 100
Usage: python build_stage47_notebooks.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
src40 = (ROOT / "stage40" / "build_stage40_41_notebooks.py").read_text(encoding="utf-8")
ns = {"__file__": str(ROOT / "stage40" / "build_stage40_41_notebooks.py")}
exec(src40.split("# ---------------------------------------------------------------- Stage 40")[0], ns)
md, code, HOWTO = ns["md"], ns["code"], ns["HOWTO"]
SETUP = (ns["SETUP"].replace("import stage40_core as C", "import stage47_core as C")
         .replace("import stage40_analysis as AN; importlib.reload(AN)", "import stage47_analysis as A47; importlib.reload(A47)")
         .replace('"stage40_core.py", str(runlist)', '"stage47_core.py", str(runlist)')
         .replace('"User-Agent": "stage40"', '"User-Agent": "stage47"'))
assert 'import stage47_core as C' in SETUP and '"stage47_core.py", str(runlist)' in SETUP and "import stage47_analysis as A47" in SETUP
HOWTO = HOWTO.replace("The two Stage 40/41 notebooks are independent: if your account allows two GPU sessions at once, run both in parallel.",
                      "The three Stage 47 notebooks (47A, 47B, 47C) are independent: run them in any order, in parallel if your quota allows.")

FILES = {"stage47_core.py": HERE / "stage47_core.py", "stage44_analysis.py": ROOT / "stage44" / "stage44_analysis.py",
         "stage46_analysis.py": ROOT / "stage46" / "stage46_analysis.py", "stage47_analysis.py": HERE / "stage47_analysis.py"}
WRITE = [code(f"%%writefile {name}\n" + path.read_text(encoding="utf-8")) for name, path in FILES.items()]

MK = r"""
DIAG_STEPS = [50, 100, 150, 200] + list(range(250, 5001, 250))   # identical to Stages 44-46
DIAG_ITERS = 15

def mk47(phase, pde, arm, seed, lr=None, mu=None, variant=None, damping="default", paper_kw=None,
         width=128, wc=20.0, arch="mlp", diag=False, steps=None, beta1=None, switch=None, adaptive=None):
    lam = LAMBDA.get(arm) if damping == "default" else damping
    st = STEPS if steps is None else steps
    key = f"{phase}|{pde}|{arm}|s{seed}|n{st}|K20|lam{lam}|lr{lr}|mu{mu}"
    key += (f"|v{variant}" if variant else "") + (f"|w{width}" if width != 128 else "") + \
           (f"|wc{wc:g}" if wc != 20.0 else "") + (f"|{arch}" if arch != "mlp" else "") + \
           (f"|b1{beta1:.6f}" if beta1 is not None else "") + (f"|sw{json.dumps(switch, sort_keys=True)}" if switch else "") + \
           ("|adaptive" if adaptive else "")
    r = dict(key=key, phase=phase, pde=pde, arm=arm, seed=seed, steps=st, K=20, damping=lam, lr=lr, mu=mu,
             width=width, wc=float(wc), arch=arch, paper_kw=paper_kw, variant=variant, beta1=beta1, switch=switch,
             adaptive=adaptive)
    if diag:
        r["diag_steps"] = DIAG_STEPS if diag is True else diag
        r["diag_iters"] = DIAG_ITERS
    return r

def run_smoke(runs):
    launch("S_smoke", runs)
    S = [r for r in merged() if r["phase"] == "S_smoke"]
    exc = [r for r in S if r["status"] == "EXCEPTION"]
    for r in exc: print(r["key"], r.get("error"))
    assert not exc, "exceptions in smoke test"
    assert len({r["key"] for r in S}) >= len(runs), "missing smoke results"
    print(len(S), "smoke runs OK")
"""

SELFTESTS = r"""
print("stage47 self-test:", C.selftest_stage47())
print("stage47d self-test:", C.selftest_stage47d())
print("precond self-test:", C.selftest_precond())
print("hessian self-test:", C.selftest_hessian())
print("gate self-test:", C.selftest_gates(), "| adam_moq self-test:", C.selftest_adam_moq())
"""


def final(part, zipname, extra=""):
    return code(f"""
# ===== analysis + package =====
merged()
try:
    A47.main_{part}(str(OUT / "results.jsonl"), str(OUT / "analysis"){extra})
except Exception as e:   # the raw results are what matter; analysis is re-run offline
    import traceback; traceback.print_exc(); print("analysis failed (results are still packaged):", e)
for f in {list(FILES)!r}:
    shutil.copy(f, OUT / f)
shutil.make_archive("{zipname}", "zip", OUT)
print("DONE ->", Path("{zipname}.zip").resolve(), sha("{zipname}.zip"))
""")


def notebook(fname, title, cfg, launch_cells, part, zipname, extra=""):
    cells = [md(title + HOWTO.replace("{zipname}", zipname + ".zip")), code(cfg)] + WRITE + \
            [code(SETUP + MK + SELFTESTS)] + launch_cells + [final(part, zipname, extra)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (HERE / fname).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", HERE / fname)


# ---------------------------------------------------------------------------------------------------- 47A
notebook("stage47a_reconstruction.ipynb", r"""
# Stage 47A — Is "P3 worse than standard SOAP" robust to the reconstruction? + the source's Kovasznay domain

Registered in `STAGE47_PROTOCOL.md` (47A). PDEs: Poisson, Burgers and **kovasznay01** (Kovasznay flow on the source's
[0,1]^2, scored with the source's joint (u,v,p) error).
* **T_tune** (seeds 600-602): Adam / SOAP / SOAP+MoQ / P0 over 5 learning rates; **8 P3 variants** covering every
  choice the source leaves unspecified (damping 0.1/0.3/1, beta2 0.95/0.99/0.999, refresh every 1/10/100 steps,
  diagonal fallback for small tensors) over 4 learning rates. 468 runs.
* **V_confirm** (fresh seeds 610-619): every arm at its selected lr, plus the best P3 variant. <= 180 runs.
Expected time on T4 x2: about 7 h.
""", r"""
# ===== configuration =====
OUT_NAME = "stage47a_outputs"
STEPS = 5000
WORKERS_PER_GPU = 2
""", [
    code(r"""
# ===== smoke test: every configuration, 30 steps =====
sm = [mk47("S_smoke", p, a, 7, steps=30) for p in A47.PDES_A for a in A47.BASE_ARMS_A]
sm += [mk47("S_smoke", p, "P3_paper_soap_moq", 7, variant=v, damping=lam, paper_kw=kw or None, steps=30)
       for p in A47.PDES_A for v, (lam, kw) in A47.VARIANTS.items()]
run_smoke(sm)
"""),
    code(r"""
# ===== T_tune: learning-rate x configuration grid on seeds 600-602 =====
runs = []
for s in (600, 601, 602):
    for p in A47.PDES_A:
        runs += [mk47("T_tune", p, a, s, lr=lr) for a in A47.BASE_ARMS_A for lr in A47.LR_GRID]
        runs += [mk47("T_tune", p, "P3_paper_soap_moq", s, lr=lr, variant=v, damping=lam, paper_kw=kw or None)
                 for v, (lam, kw) in A47.VARIANTS.items() for lr in A47.LR_GRID_P3]
assert len({r["key"] for r in runs}) == len(runs) == 468, len(runs)
launch("T_tune", runs)
"""),
    code(r"""
# ===== V_confirm: registered selection rule, fresh seeds 610-619 =====
plan = A47.confirm_plan(merged())
json.dump(plan, open(OUT / "confirm_plan.json", "w"), indent=1)
for q in plan: print(q)
runs = [mk47("V_confirm", q["pde"], q["arm"], s, lr=q["lr"], variant=q["variant"], damping=q["damping"],
             paper_kw=q["paper_kw"]) for q in plan for s in range(610, 620)]
assert len({r["key"] for r in runs}) == len(runs)
print(len(runs), "confirmation runs"); launch("V_confirm", runs)
"""),
], "A", "stage47a_outputs")

# ---------------------------------------------------------------------------------------------------- 47B
notebook("stage47b_ten_seeds.ipynb", r"""
# Stage 47B — Ten seeds for every mechanism cell of Stages 44-46

Registered in `STAGE47_PROTOCOL.md` (47B). Seeds **503-509** (added to the archived 500-502) for all 13 configurations of
Stages 44-46 on 5 PDEs, lr 1e-3, with the same curvature diagnostics; plus 2 replays of archived seed-500 runs
(bit-identity check on T4). 457 runs. Expected time on T4 x2: about 6.5 h.
""", r"""
# ===== configuration =====
OUT_NAME = "stage47b_outputs"
STEPS = 5000
WORKERS_PER_GPU = 2
CONFIGS = [("adam", None, 128), ("vyas_soap", None, 128), ("vyas_soap_moq", None, 128), ("vyas_soap_moq", 0.25, 128),
           ("vyas_soap_moq", 0.5, 128), ("vyas_soap_moq_flip", None, 128), ("vyas_soap_moq_shrink", None, 128),
           ("adam_moq", 0.5, 128), ("adam_moq", 0.85, 128), ("vyas_soap_b90", None, 128), ("vyas_soap_moq_b90", None, 128),
           ("vyas_soap", None, 256), ("vyas_soap_moq", None, 256)]
# archived seed-500 results (Stage 46 / Stage 45 on Tesla T4) for the bit-identity replays
REPLAYS = [("poisson", "adam_moq", 0.85, 0.0035784582141786814), ("burgers", "vyas_soap_moq_shrink", None, 0.028172262012958527)]
""", [
    code(r"""
# ===== smoke test: every configuration, 30 steps, with two diagnostic checkpoints =====
run_smoke([mk47("S_smoke", p, a, 7, mu=mu, width=w, diag=[10, 30], steps=30) for p in C.PDES for (a, mu, w) in CONFIGS])
"""),
    code(r"""
# ===== main launch =====
runs = [mk47("M_main", p, a, s, mu=mu, width=w, diag=True) for s in range(503, 510) for p in C.PDES for (a, mu, w) in CONFIGS]
runs += [mk47("R_replay", p, a, 500, mu=mu, diag=True) for (p, a, mu, _) in REPLAYS]
assert len({r["key"] for r in runs}) == len(runs) == 457, len(runs)
launch("M_main", runs)
for (p, a, mu, want) in REPLAYS:
    got = [r["rel_l2"] for r in merged() if r["phase"] == "R_replay" and r["pde"] == p and r["arm"] == a]
    print("replay", p, a, "archived", want, "now", got, "IDENTICAL" if got and got[0] == want else "DIFFERENT")
"""),
], "B", "stage47b_outputs")

# ---------------------------------------------------------------------------------------------------- 47C
notebook("stage47c_architecture_weight.ipynb", r"""
# Stage 47C — Beyond one architecture and one loss weight

Registered in `STAGE47_PROTOCOL.md` (47C). 5 PDEs, lr 1e-3, seeds 500-509 (curvature diagnostics on 500-502).
* **C1** Fourier-feature network (fixed B ~ N(0,1), 64 frequencies, + the same tanh MLP): Adam, Adam+MoQ, SOAP, SOAP+MoQ. 200 runs.
* **C2** constraint weight w_c = 1 and 100 (standard MLP): Adam, SOAP, SOAP+MoQ, P3. 400 runs.
Expected time on T4 x2: about 6.5-7 h.
""", r"""
# ===== configuration =====
OUT_NAME = "stage47c_outputs"
STEPS = 5000
WORKERS_PER_GPU = 2
FF_ARMS = [("adam", None), ("adam_moq", 0.85), ("vyas_soap", None), ("vyas_soap_moq", None)]
WC_ARMS = [("adam", None), ("vyas_soap", None), ("vyas_soap_moq", None), ("P3_paper_soap_moq", None)]
""", [
    code(r"""
# ===== smoke test: every new combination, 30 steps, with two diagnostic checkpoints =====
sm = [mk47("S_smoke", p, a, 7, mu=mu, arch="ff", diag=[10, 30], steps=30) for p in C.PDES for (a, mu) in FF_ARMS]
sm += [mk47("S_smoke", p, a, 7, mu=mu, wc=w, diag=[10, 30], steps=30) for p in C.PDES for (a, mu) in WC_ARMS for w in (1.0, 100.0)]
run_smoke(sm)
"""),
    code(r"""
# ===== main launch =====
runs = [mk47("M_main", p, a, s, mu=mu, arch="ff", diag=s <= 502) for s in range(500, 510) for p in C.PDES for (a, mu) in FF_ARMS]
runs += [mk47("M_main", p, a, s, mu=mu, wc=w, diag=s <= 502) for s in range(500, 510) for p in C.PDES
         for (a, mu) in WC_ARMS for w in (1.0, 100.0)]
assert len({r["key"] for r in runs}) == len(runs) == 600, len(runs)
launch("M_main", runs)
"""),
], "C", "stage47c_outputs")

# ---------------------------------------------------------------------------------------------------- 47D
notebook("stage47d_mechanism.ipynb", r"""
# Stage 47D — Mechanism tests from the second review

Registered in `STAGE47_PROTOCOL.md` (47D). lr 1e-3 unless stated, 5 PDEs.
* **D1** Does MoQ help through its lower stability limit or its changed direction? Two controls with MoQ's stability
  limit but no extrapolation: SOAP with matched beta1 (0.926 / 0.871 for mu 0.25 / 0.85) and SOAP at lr x (1+2mu).
  12 cells x 10 seeds, paired with archived plain SOAP / SOAP+MoQ runs. 240 runs (with curvature diagnostics).
* **D2** Causal switches after step 2500: MoQ on (0 -> 0.85), MoQ off (0.85 -> 0), lr x2 (SOAP), MoQ on (Adam);
  dense curvature diagnostics over steps 2000-3500. Seeds 500-504. 100 runs.
* **D3** R-controlled learning rate (start 1e-4; every 100 steps x1.2 while R < 0.7; freeze at R >= 0.9) vs SOAP at its
  tuned lr. Seeds 500-509. 100 runs.
Expected time on T4 x2: about 6.5 h.
""", r"""
# ===== configuration =====
OUT_NAME = "stage47d_outputs"
STEPS = 5000
WORKERS_PER_GPU = 2
SWITCH_AT = 2500
DENSE = sorted(set([50, 100, 150, 200] + list(range(250, 5001, 250)) + list(range(2000, 3501, 50))))
ADAPTIVE = {"every": 100, "lo": 0.7, "hi": 0.9, "factor": 1.2, "cstar": 78.0, "iters": 15}
SWITCHES = {"mu_on": ("vyas_soap_moq", 0.0, None, {"mu": 0.85}), "mu_off": ("vyas_soap_moq", 0.85, None, {"mu": 0.0}),
            "lr_x2": ("vyas_soap", None, 1e-3, {"lr_factor": 2.0}), "adam_mu_on": ("adam_moq", 0.0, None, {"mu": 0.85})}
""", [
    code(r"""
# ===== smoke test: every 47D run type, 30 steps (switch after step 15, controller every 10 steps) =====
sm = []
for p in C.PDES:
    for mu in (0.25, 0.85):
        sm.append(mk47("S_smoke", p, "vyas_soap_b1x", 7, lr=1e-3, beta1=A47.matched_beta1(mu), variant=A47.d1_tag("b1match", mu, 1e-3), diag=[10, 30], steps=30))
    for kind, (a, mu, lr, sw) in SWITCHES.items():
        sm.append(mk47("S_smoke", p, a, 7, lr=lr, mu=mu, variant=kind, switch=dict(at=15, **sw), diag=[10, 20, 30], steps=30))
    sm.append(mk47("S_smoke", p, "vyas_soap", 7, lr=1e-4, variant="adaptive", adaptive=dict(ADAPTIVE, every=10), steps=30))
run_smoke(sm)
"""),
    code(r"""
# ===== main launch =====
runs = []
for (p, mu, lr) in A47.D1_CELLS:                                                        # D1: 240
    seeds = range(500, 510) if lr == 1e-3 else range(400, 410)
    for s in seeds:
        runs.append(mk47("M_D1", p, "vyas_soap_b1x", s, lr=lr, beta1=A47.matched_beta1(mu), variant=A47.d1_tag("b1match", mu, lr), diag=True))
        runs.append(mk47("M_D1", p, "vyas_soap", s, lr=lr * (1 + 2 * mu), variant=A47.d1_tag("lrmatch", mu, lr), diag=True))
for kind, (a, mu, lr, sw) in SWITCHES.items():                                          # D2: 100
    runs += [mk47("M_D2", p, a, s, lr=lr, mu=mu, variant=kind, switch=dict(at=SWITCH_AT, **sw), diag=DENSE)
             for p in C.PDES for s in range(500, 505)]
for p in C.PDES:                                                                        # D3: 100
    for s in range(500, 510):
        runs.append(mk47("M_D3", p, "vyas_soap", s, lr=1e-4, variant="adaptive", adaptive=ADAPTIVE))
        runs.append(mk47("M_D3", p, "vyas_soap", s, lr=A47.TUNED_SOAP_LR[p], variant="tuned"))
assert len({r["key"] for r in runs}) == len(runs) == 440, len(runs)
launch("M_main", runs)
"""),
], "D", "stage47d_outputs")
