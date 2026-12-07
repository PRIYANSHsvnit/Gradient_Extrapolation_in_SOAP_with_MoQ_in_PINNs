"""Builds the four Stage 48 Kaggle notebooks (registered in STAGE48_PROTOCOL.md); reuses the Kaggle-tested
setup/launcher of Stages 40-47.
  stage48a_curvature_47c.ipynb   48A: seeds 503-509 with curvature diagnostics for the 12 Stage 47C configurations
  stage48b_p03_switches.ipynb    48B: P0/P3 curvature seeds 503-509; causal switches seeds 505-509
  stage48c_law_settings.ipynb    48C: five new (beta1, mu) settings of the stability law, seeds 500-509
  stage48d_long_horizon.ipynb    48D: 20,000-step experiment, seeds 103-109 (+1 replay of Stage 41)
Usage: python build_stage48_notebooks.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
src40 = (ROOT / "stage40" / "build_stage40_41_notebooks.py").read_text(encoding="utf-8")
ns = {"__file__": str(ROOT / "stage40" / "build_stage40_41_notebooks.py")}
exec(src40.split("# ---------------------------------------------------------------- Stage 40")[0], ns)
md, code, HOWTO = ns["md"], ns["code"], ns["HOWTO"]
SETUP = (ns["SETUP"].replace("import stage40_core as C", "import stage48_core as C")
         .replace("import stage40_analysis as AN; importlib.reload(AN)",
                  "import stage47_analysis as A47; importlib.reload(A47)\nimport stage48_analysis as A48; importlib.reload(A48)")
         .replace('"stage40_core.py", str(runlist)', '"stage48_core.py", str(runlist)')
         .replace('"User-Agent": "stage40"', '"User-Agent": "stage48"'))
assert 'import stage48_core as C' in SETUP and '"stage48_core.py", str(runlist)' in SETUP and "import stage48_analysis as A48" in SETUP
HOWTO = HOWTO.replace("The two Stage 40/41 notebooks are independent: if your account allows two GPU sessions at once, run both in parallel.",
                      "The four Stage 48 notebooks are independent: run them in any order, in parallel if your quota allows.")

# stage48_analysis imports stage46/stage47 analysis from sibling folders offline; on Kaggle all files sit in one folder.
FILES = {"stage48_core.py": HERE / "stage48_core.py", "stage44_analysis.py": ROOT / "stage44" / "stage44_analysis.py",
         "stage46_analysis.py": ROOT / "stage46" / "stage46_analysis.py", "stage47_analysis.py": ROOT / "stage47" / "stage47_analysis.py",
         "stage48_analysis.py": HERE / "stage48_analysis.py"}
WRITE = [code(f"%%writefile {name}\n" + path.read_text(encoding="utf-8")) for name, path in FILES.items()]

MK = r"""
DIAG_STEPS = [50, 100, 150, 200] + list(range(250, 5001, 250))   # identical to Stages 44-47
DIAG_ITERS = 15

def mk47(phase, pde, arm, seed, lr=None, mu=None, variant=None, damping="default", paper_kw=None,
         width=128, wc=20.0, arch="mlp", diag=False, steps=None, beta1=None, switch=None, adaptive=None):
    # identical to the Stage 47 run-key builder, so 48A keys equal the archived 47C keys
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
print("stage48 self-test:", C.selftest_stage48())
print("stage48 thresholds:", A48.selftest())
print("stage47d self-test:", C.selftest_stage47d())
print("precond self-test:", C.selftest_precond())
print("hessian self-test:", C.selftest_hessian())
print("adam_moq self-test:", C.selftest_adam_moq())
"""


def final(part, zipname):
    return code(f"""
# ===== analysis of the new runs + package =====
merged()
try:
    A48.main_{part}(str(OUT / "results.jsonl"), str(OUT / "analysis"))
except Exception as e:   # the raw results are what matter; the pooled analysis is run offline with the archived stages
    import traceback; traceback.print_exc(); print("analysis failed (results are still packaged):", e)
for f in {list(FILES)!r}:
    shutil.copy(f, OUT / f)
shutil.make_archive("{zipname}", "zip", OUT)
print("DONE ->", Path("{zipname}.zip").resolve(), sha("{zipname}.zip"))
""")


def notebook(fname, title, cfg, launch_cells, part, zipname):
    cells = [md(title + HOWTO.replace("{zipname}", zipname + ".zip")), code(cfg)] + WRITE + \
            [code(SETUP + MK + SELFTESTS)] + launch_cells + [final(part, zipname)]
    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
    (HERE / fname).write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", HERE / fname)


# ---------------------------------------------------------------------------------------------------- 48A
notebook("stage48a_curvature_47c.ipynb", r"""
# Stage 48A — Ten seeds for the Stage 47C curvature checks

Registered in `STAGE48_PROTOCOL.md` (48A). Seeds **503-509** with curvature diagnostics for the 12 Stage 47C
configurations (Fourier-feature network: Adam, Adam+MoQ, SOAP, SOAP+MoQ; constraint weight 1 and 100: Adam, SOAP,
SOAP+MoQ, P3), 5 PDEs, lr 1e-3. 420 runs. The run keys equal the archived 47C (no-diagnostics) runs, so every run is also
a check that the diagnostics are read-only. Expected time on T4 x2: about 6 h.
""", r"""
# ===== configuration =====
OUT_NAME = "stage48a_outputs"
STEPS = 5000
WORKERS_PER_GPU = 2
FF_ARMS = [("adam", None), ("adam_moq", 0.85), ("vyas_soap", None), ("vyas_soap_moq", None)]
WC_ARMS = [("adam", None), ("vyas_soap", None), ("vyas_soap_moq", None), ("P3_paper_soap_moq", None)]
""", [
    code(r"""
# ===== smoke test: every configuration, 30 steps, with two diagnostic checkpoints =====
sm = [mk47("S_smoke", p, a, 7, mu=mu, arch="ff", diag=[10, 30], steps=30) for p in C.PDES for (a, mu) in FF_ARMS]
sm += [mk47("S_smoke", p, a, 7, mu=mu, wc=w, diag=[10, 30], steps=30) for p in C.PDES for (a, mu) in WC_ARMS for w in (1.0, 100.0)]
run_smoke(sm)
"""),
    code(r"""
# ===== main launch =====
runs = [mk47("M_main", p, a, s, mu=mu, arch="ff", diag=True) for s in range(503, 510) for p in C.PDES for (a, mu) in FF_ARMS]
runs += [mk47("M_main", p, a, s, mu=mu, wc=w, diag=True) for s in range(503, 510) for p in C.PDES
         for (a, mu) in WC_ARMS for w in (1.0, 100.0)]
assert len({r["key"] for r in runs}) == len(runs) == 420, len(runs)
import random; random.Random(48).shuffle(runs)   # balance the round-robin workers; results do not depend on order
launch("M_main", runs)
"""),
], "A", "stage48a_outputs")

# ---------------------------------------------------------------------------------------------------- 48B
notebook("stage48b_p03_switches.ipynb", r"""
# Stage 48B — Ten seeds for the P0/P3 curvature cells and the causal switch tests

Registered in `STAGE48_PROTOCOL.md` (48B). lr 1e-3, 5 PDEs.
* **B1** P0 (damping 0.1) and P3 (damping 0.3) with the Stage 44 curvature diagnostics, seeds 503-509. 70 runs.
* **B2** The four Stage 47D switches after step 2500 (SOAP MoQ on / off, SOAP lr x2, Adam MoQ on), dense diagnostics
  over steps 2000-3500, seeds 505-509. 100 runs.
Expected time on T4 x2: about 3 h.
""", r"""
# ===== configuration =====
OUT_NAME = "stage48b_outputs"
STEPS = 5000
WORKERS_PER_GPU = 2
SWITCH_AT = 2500
DENSE = sorted(set([50, 100, 150, 200] + list(range(250, 5001, 250)) + list(range(2000, 3501, 50))))   # = Stage 47D
SWITCHES = {"mu_on": ("vyas_soap_moq", 0.0, None, {"mu": 0.85}), "mu_off": ("vyas_soap_moq", 0.85, None, {"mu": 0.0}),
            "lr_x2": ("vyas_soap", None, 1e-3, {"lr_factor": 2.0}), "adam_mu_on": ("adam_moq", 0.0, None, {"mu": 0.85})}
P03 = ["P0_paper_soap", "P3_paper_soap_moq"]
""", [
    code(r"""
# ===== smoke test: every run type, 30 steps =====
sm = [mk47("S_smoke", p, a, 7, diag=[10, 30], steps=30) for p in C.PDES for a in P03]
sm += [mk47("S_smoke", p, a, 7, lr=lr, mu=mu, variant=kind, switch=dict(at=15, **sw), diag=[10, 20, 30], steps=30)
       for p in C.PDES for kind, (a, mu, lr, sw) in SWITCHES.items()]
run_smoke(sm)
"""),
    code(r"""
# ===== main launch =====
runs = [mk47("M_P03", p, a, s, diag=True) for s in range(503, 510) for p in C.PDES for a in P03]                 # B1: 70
for kind, (a, mu, lr, sw) in SWITCHES.items():                                                                     # B2: 100
    runs += [mk47("M_D2", p, a, s, lr=lr, mu=mu, variant=kind, switch=dict(at=SWITCH_AT, **sw), diag=DENSE)
             for p in C.PDES for s in range(505, 510)]
assert len({r["key"] for r in runs}) == len(runs) == 170, len(runs)
import random; random.Random(48).shuffle(runs)   # balance the round-robin workers; results do not depend on order
launch("M_main", runs)
"""),
], "B", "stage48b_outputs")

# ---------------------------------------------------------------------------------------------------- 48C
notebook("stage48c_law_settings.ipynb", r"""
# Stage 48C — Five new settings for the MoQ stability law

Registered in `STAGE48_PROTOCOL.md` (48C). Thresholds c* = 2(1+b1)/((1-b1)(1+2mu)) fixed before any run:
N1 Adam+MoQ b1 0.8 mu 0.85 (6.67); N2 SOAP+MoQ b1 0.8 mu 0.5 (9.0); N3 Adam+MoQ b1 0.9 mu 0.25 (25.3);
N4 SOAP+MoQ b1 0.98 mu 0.85 (73.3); N5 SOAP+MoQ b1 0.98 mu 0.5 (99.0).
5 PDEs, lr 1e-3, seeds 500-509, curvature diagnostics. 250 runs. Expected time on T4 x2: about 3.7 h.
""", r"""
# ===== configuration =====
OUT_NAME = "stage48c_outputs"
STEPS = 5000
WORKERS_PER_GPU = 2
SETTINGS = [("adam_moq_b1x", 0.8, 0.85), ("vyas_soap_moq_b1x", 0.8, 0.5), ("adam_moq", None, 0.25),
            ("vyas_soap_moq_b1x", 0.98, 0.85), ("vyas_soap_moq_b1x", 0.98, 0.5)]
""", [
    code(r"""
# ===== smoke test: every setting, 30 steps, with two diagnostic checkpoints =====
run_smoke([mk47("S_smoke", p, a, 7, mu=mu, beta1=b1, diag=[10, 30], steps=30) for p in C.PDES for (a, b1, mu) in SETTINGS])
"""),
    code(r"""
# ===== main launch =====
runs = [mk47("M_main", p, a, s, mu=mu, beta1=b1, diag=True) for s in range(500, 510) for p in C.PDES for (a, b1, mu) in SETTINGS]
assert len({r["key"] for r in runs}) == len(runs) == 250, len(runs)
import random; random.Random(48).shuffle(runs)   # balance the round-robin workers; results do not depend on order
launch("M_main", runs)
"""),
], "C", "stage48c_outputs")

# ---------------------------------------------------------------------------------------------------- 48D
notebook("stage48d_long_horizon.ipynb", r"""
# Stage 48D — Ten seeds for the 20,000-step experiment

Registered in `STAGE48_PROTOCOL.md` (48D). The Stage 41 long-horizon design (Adam, SOAP, SOAP+MoQ, P3 with damping 0.3;
5 PDEs; 20,000 steps; lr 1e-3) with seeds **103-109**, added to the archived 100-102. 140 runs, plus one replay of the
archived Stage 41 run poisson / Adam / seed 100. Expected time on T4 x2: about 5.5 h.
""", r"""
# ===== configuration =====
OUT_NAME = "stage48d_outputs"
STEPS = 20000
WORKERS_PER_GPU = 2
ARMS = ["adam", "vyas_soap", "vyas_soap_moq", "P3_paper_soap_moq"]
REPLAY_WANT = 0.0006884729955345392   # archived Stage 41 L_long|poisson|adam|s100 on Tesla T4
""", [
    code(r"""
# ===== smoke test: every arm, 30 steps =====
run_smoke([mk47("S_smoke", p, a, 7, steps=30) for p in C.PDES for a in ARMS])
"""),
    code(r"""
# ===== main launch =====
order = ["kovasznay", "allen_cahn", "helmholtz", "poisson", "burgers"]
runs = [mk47("R_replay", "poisson", "adam", 100)]
runs += [mk47("L_long", p, a, s) for p in order for s in range(103, 110) for a in ARMS]
assert len({r["key"] for r in runs}) == len(runs) == 141, len(runs)
import random; random.Random(48).shuffle(runs)   # balance the round-robin workers; results do not depend on order
launch("L_long", runs)
got = [r["rel_l2"] for r in merged() if r["phase"] == "R_replay"]
print("replay poisson adam s100: archived", REPLAY_WANT, "now", got, "IDENTICAL" if got and got[0] == REPLAY_WANT else "DIFFERENT")
"""),
], "D", "stage48d_outputs")
