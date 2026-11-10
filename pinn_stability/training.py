"""Validated, portable single-worker runner for the original experiment lists."""
import inspect
import json
import platform
import sys
from pathlib import Path

from .archive import ROOT, core, sha256


def run(stage, runlist, output, limit=None, device=None):
    import torch
    config_path = Path(runlist).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest_path = output.with_suffix(output.suffix + ".manifest.json")
    implementation = core(stage)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    data = {}
    for field in ("burgers_mat", "ac_mat"):
        path = Path(config[field])
        data[field] = path if path.is_absolute() else ROOT / path
    needed = {r["pde"] for r in config["runs"][:limit]}
    for pde, field in [("burgers", "burgers_mat"), ("allen_cahn", "ac_mat")]:
        if pde in needed and not data[field].is_file():
            raise FileNotFoundError(f"Missing {data[field]}; run python -m pinn_stability fetch-data")
    manifest = {"stage": stage, "runlist_sha256": sha256(config_path),
                "core_sha256": sha256(implementation.__file__), "device": str(dev),
                "python": sys.version.split()[0], "torch": torch.__version__, "platform": platform.platform(),
                "reference_hashes": {k: sha256(v) for k, v in data.items() if v.is_file()}}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous != manifest:
            raise ValueError("Output belongs to a different configuration/environment; use a new output filename.")
    elif output.exists() and output.stat().st_size:
        raise ValueError("Existing results lack a matching manifest; use a new output filename.")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    done = set()
    if output.exists():
        for line in output.read_text().splitlines():
            done.add(json.loads(line)["key"])
    cache = {}
    for config_row in config["runs"][:limit]:
        if config_row["key"] in done:
            continue
        pde = config_row["pde"]
        if pde not in cache:
            cache[pde] = implementation.get_eval_data(pde, dev, str(data["burgers_mat"]), str(data["ac_mat"]))
        arguments = {k: v for k, v in config_row.items() if k in inspect.signature(implementation.run_one).parameters}
        arguments.update(dev=dev, eval_data=cache[pde])
        try:
            record = implementation.run_one(**arguments)
        except Exception as error:
            record = {**config_row, "status": "EXCEPTION", "error": repr(error), "rel_l2": float("nan")}
        record.update(key=config_row["key"], phase=config_row["phase"], width=config_row.get("width", 128))
        with output.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"{record['key']}: {record['status']}", flush=True)


def smoke(output):
    """A tiny, clearly labelled run; it is not manuscript benchmark evidence."""
    import torch
    implementation = core()
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    evaluation = implementation.get_eval_data("poisson", dev, "", "")
    results = []
    for arm in ("adam", "vyas_soap", "P3_paper_soap_moq"):
        damping = 0.3 if arm.startswith("P") else None
        record = implementation.run_one("poisson", arm, 7, 3, 1, damping, dev, evaluation, width=8)
        if record["status"] != "OK":
            raise RuntimeError(f"Smoke run failed: {arm}")
        results.append(record)
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return {"smoke_runs": len(results), "device": "cpu", "steps": 3, "width": 8}
