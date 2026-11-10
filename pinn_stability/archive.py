"""Load frozen experiment versions and verify their recorded artifacts."""
import gzip
import hashlib
import importlib.util
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STAGES = tuple(range(39, 47))


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def core(stage=46):
    version = {41: 40, 43: 42}.get(stage, stage)
    path = ROOT / "archive" / f"stage{version}" / f"stage{version}_core.py"
    spec = importlib.util.spec_from_file_location(f"pinn_frozen_stage{version}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rows(stage):
    with gzip.open(ROOT / "archive" / f"stage{stage}/results.jsonl.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def verify():
    manifest = ROOT / "SHA256SUMS"
    checked = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = (ROOT / relative).resolve()
        if not path.is_relative_to(ROOT) or sha256(path) != expected:
            raise ValueError(f"Checksum failed: {relative}")
        checked += 1
    inventory = json.loads((ROOT / "archive/inventory.json").read_text())
    for item in inventory:
        path = ROOT / "archive" / f"stage{item['stage']}/results.jsonl.gz"
        if hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest() != item["uncompressed_sha256"]:
            raise ValueError(f"Raw record mismatch in stage {item['stage']}")
    return {"verified_files": checked, "non_smoke_runs": sum(
        x["rows"] - x["phases"].get("S_smoke", 0) for x in inventory)}
