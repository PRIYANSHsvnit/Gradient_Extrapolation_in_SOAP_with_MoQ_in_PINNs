"""Executes a Stage 48 notebook end-to-end on CPU with tiny runs (STEPS = 20) to test the plumbing:
file writing, self-tests, smoke, launch/merge/resume, the registered selection rule, the analysis and packaging.
Results are meaningless numerically. Usage: python local_dry_run.py <notebook.ipynb> <empty work dir>"""
import json
import os
import shutil
import sys
from pathlib import Path

nb, work = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
work.mkdir(parents=True, exist_ok=True)
root = Path(__file__).resolve().parent.parent
for f in ("burgers_shock.mat", "allen_cahn.mat"):
    shutil.copy(root / f, work / f)
os.chdir(work)
sys.path.insert(0, str(work))
PATCH = [("STEPS = 5000", "STEPS = 20"), ("STEPS = 20000", "STEPS = 20"), ("WORKERS_PER_GPU = 2", "WORKERS_PER_GPU = 4"),
         ("NGPU = torch.cuda.device_count()", "NGPU = 1"),
         ("GPU_NAMES = [torch.cuda.get_device_name(i) for i in range(NGPU)]", 'GPU_NAMES = ["cpu-dry-run"]'),
         ("time.sleep(60)", "time.sleep(2)")]
g = {"__name__": "__main__"}
for i, cell in enumerate(json.loads(nb.read_text(encoding="utf-8"))["cells"]):
    if cell["cell_type"] != "code":
        continue
    src = "".join(cell["source"])
    if src.startswith("%%writefile"):
        name, body = src.split("\n", 1)
        Path(name.split()[1]).write_text(body, encoding="utf-8")
        continue
    for a, b in PATCH:
        src = src.replace(a, b)
    print(f"--- cell {i} ---", flush=True)
    exec(compile(src, f"cell{i}", "exec"), g)
print("DRY RUN COMPLETED")
