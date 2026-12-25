"""Execute the archived analysis scripts in an isolated portable directory."""
import gzip
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .archive import ROOT, STAGES
from .analysis import headline


def reproduce(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pinn-analysis-") as temporary:
        work = Path(temporary)
        shutil.copytree(ROOT / "archive", work / "archive")
        for stage in STAGES:
            source = work / "archive" / f"stage{stage}"
            with gzip.open(source / "results.jsonl.gz", "rb") as inp, (source / "results.jsonl").open("wb") as out:
                shutil.copyfileobj(inp, out)
        for stage in STAGES:
            code_stage = 40 if stage == 41 else stage
            args = [sys.executable, str(work / "archive" / f"stage{code_stage}/stage{code_stage}_analysis.py"),
                    str(work / "archive" / f"stage{stage}/results.jsonl"), str(output / f"stage{stage}")]
            dependencies = {40: [39], 41: [39], 42: [40], 43: [42], 45: [44], 46: [44, 45]}
            args += [str(work / "archive" / f"stage{dep}/results.jsonl") for dep in dependencies.get(stage, [])]
            result = subprocess.run(args, capture_output=True, encoding="utf-8", errors="replace",
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            (output / f"stage{stage}_console.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
            if result.returncode:
                raise RuntimeError(f"Stage {stage} analysis failed; see {output / f'stage{stage}_console.txt'}")
            print(f"Stage {stage}: analysis complete", flush=True)
        # Stage 47 (review-gap experiments): four notebooks, one analysis script, earlier stages as references
        for part in "abcd":
            source = work / "archive" / f"stage47{part}"
            with gzip.open(source / "results.jsonl.gz", "rb") as inp, (source / "results.jsonl").open("wb") as out:
                shutil.copyfileobj(inp, out)
        raw = lambda s: str(work / "archive" / f"stage{s}/results.jsonl")
        stage47 = {"a": [], "b": [raw(44), raw(45), raw(46)], "c": [raw(44), raw("47b")],
                   "d": [raw(42), raw(44), raw(45), raw("47b")]}
        for part, refs in stage47.items():
            args = [sys.executable, str(work / "archive/stage47/stage47_analysis.py"), part.upper(), raw(f"47{part}"),
                    str(output / f"stage47{part}")] + refs
            result = subprocess.run(args, capture_output=True, encoding="utf-8", errors="replace",
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            (output / f"stage47{part}_console.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
            if result.returncode:
                raise RuntimeError(f"Stage 47{part} analysis failed; see stage47{part}_console.txt")
            print(f"Stage 47{part}: analysis complete", flush=True)
        # Stage 48 (ten seeds everywhere; five new law settings): one analysis script, earlier stages as references
        for part in "abcd":
            source = work / "archive" / f"stage48{part}"
            with gzip.open(source / "results.jsonl.gz", "rb") as inp, (source / "results.jsonl").open("wb") as out:
                shutil.copyfileobj(inp, out)
        stage48 = {"a": [raw("47c"), raw(44), raw("47b")], "b": [raw(44), raw("47d")],
                   "c": [raw(44), raw(45), raw(46), raw("47b")], "d": [raw(41)]}
        for part, refs in stage48.items():
            args = [sys.executable, str(work / "archive/stage48/stage48_analysis.py"), part.upper(), raw(f"48{part}"),
                    str(output / f"stage48{part}")] + refs
            result = subprocess.run(args, capture_output=True, encoding="utf-8", errors="replace",
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            (output / f"stage48{part}_console.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
            if result.returncode:
                raise RuntimeError(f"Stage 48{part} analysis failed; see stage48{part}_console.txt")
            print(f"Stage 48{part}: analysis complete", flush=True)
        result = subprocess.run([sys.executable, str(work / "archive/stage44/analysis_extra.py"),
                                 str(output / "stage44/curvature_long.csv"), str(output / "stage44")],
                                capture_output=True, encoding="utf-8", errors="replace")
        (output / "stage44_extra_console.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise RuntimeError("Stage 44 supplementary analysis failed; see stage44_extra_console.txt")
        for stage in (49, "50a", "50b", 51):
            with gzip.open(raw(stage) + ".gz", "rb") as inp, open(raw(stage), "wb") as out:
                shutil.copyfileobj(inp, out)
        for script, args in [
            ("stage49/stage49_analysis.py", [raw(49), output / "stage49"]),
            ("followups.py", [output]),
            ("stage50/pooled.py", [output / "stage50"]),
            ("archive_diagnostics.py", [output]),
        ]:
            log = output / (Path(script).stem + "_console.txt")
            with log.open("w", encoding="utf-8") as stream:
                subprocess.run([sys.executable, work / "archive" / script, *args], check=True,
                               stdout=stream, stderr=subprocess.STDOUT,
                               env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        print("Stages 49-51: analysis complete", flush=True)
    from .supplemental import stage41, stage42
    stage41(output)
    stage42(output)
    from pandas import read_csv
    from pandas.testing import assert_frame_equal
    checked = []
    for expected in sorted((ROOT / "results").glob("stage*/*.csv")):
        relative = expected.relative_to(ROOT / "results")
        actual = output / relative
        assert_frame_equal(read_csv(expected), read_csv(actual), check_dtype=False, rtol=1e-9, atol=1e-12)
        checked.append(relative.as_posix())
    (output / "table_validation.json").write_text(json.dumps({"matching_tables": len(checked), "tables": checked}, indent=2), encoding="utf-8")
    print(f"Validated {len(checked)} numerical tables against saved results", flush=True)
    return headline(output)
