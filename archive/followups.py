"""Run the moment and rate analyses in the decompressed archive."""
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root / "stage50"))
from stage50 import paired_followup as io
from stage50 import stage50_analysis as moments
from stage51 import stage51_analysis as burgers

output = Path(sys.argv[1])

def data(key):
    return io.rows(root / f"stage{key}/results.jsonl")

moments.main(data("50a") + data("50b"), io.rows(root / "stage50/archive50.jsonl"), output / "stage50")
burgers.main(data(51), io.rows(root / "stage51/archive51.jsonl"), output / "stage51")
