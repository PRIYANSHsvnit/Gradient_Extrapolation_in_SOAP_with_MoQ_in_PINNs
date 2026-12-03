"""Local CPU check: stage47_core with default options reproduces stage46_core bit-for-bit (results, curves, telemetry,
curvature diagnostics). Usage: python check_bit_identity.py"""
import importlib.util
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


C46 = load("c46", HERE.parent / "stage46" / "stage46_core.py")
C47 = load("c47", HERE / "stage47_core.py")
dev = torch.device("cpu")
skip = {"secs", "diag_secs", "wc", "arch", "paper_kw", "device"}
cases = [("poisson", "adam", None, None), ("kovasznay", "vyas_soap_moq", None, 0.5),
         ("helmholtz", "P3_paper_soap_moq", 0.3, None), ("poisson", "vyas_soap_moq_shrink", None, None),
         ("kovasznay", "adam_moq", None, 0.85), ("helmholtz", "P0_paper_soap", 0.1, None)]
ok = True
for pde, arm, lam, mu in cases:
    out = []
    for C in (C46, C47):
        ev = C.get_eval_data(pde, dev, "", "")
        out.append(C.run_one(pde, arm, 7, 60, 20, lam, dev, ev, telemetry_every=10, mu=mu, diag_steps=[30, 60], diag_iters=5))
    # compare every Stage 46 field (Stage 47 only adds metadata fields such as wc/arch/switch/adaptive)
    a, b = ({k: v for k, v in r.items() if k not in skip and k in out[0]} for r in out)
    same = json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    ok &= same
    print(f"{pde:10s} {arm:22s} identical={same} rel_l2={out[0]['rel_l2']:.6g} / {out[1]['rel_l2']:.6g} "
          f"pc_top={out[0]['curvature'][-1].get('pc_top'):.6g}")
print("ALL IDENTICAL" if ok else "MISMATCH")
sys.exit(0 if ok else 1)
