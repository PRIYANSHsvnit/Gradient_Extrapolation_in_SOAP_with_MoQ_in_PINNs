# Gradient extrapolation and stability in PINNs

Research artifacts for **Gradient extrapolation tightens the edge of stability: an independent re-examination of momentum-accelerated SOAP for physics-informed neural networks**.

This release includes the raw results, exact saved execution code, experiment lists, protocols, analysis tables and figures for Stages 39–48. Stages 47 (four notebooks, 47A–47D) and 48 (four notebooks, 48A–48D) were added in response to reviewer comments; their protocols (`protocols/STAGE47_PROTOCOL.md`, `protocols/STAGE48_PROTOCOL.md`) were written before their runs. It distinguishes standard eigenbasis SOAP from the reconstructed inverse-root SOAP+MoQ method. The two implementations are different algorithms.

The manuscript (PDF and LaTeX source) is in [`paper/`](paper/).

## Quick start

Use Python 3.10 or newer. From this folder:

```sh
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pinn_stability verify
python -m unittest discover -s tests -v
python -m pinn_stability analyse
python -m pinn_stability smoke
```

`analyse` regenerates the analyses of Stages 39–46, the four Stage 47 and four Stage 48 analyses and six supplemental tables from the compressed raw records, checks all 58 included numerical tables against the saved results, then writes paired comparisons and the pooled stability regression into `outputs/reproduced/`. It needs no GPU or reference-data download. `smoke` runs three short Poisson checks on CPU; these are software checks, not new benchmark results.

Expected findings: standard SOAP wins all 50 tuned seed pairs against Adam; reconstructed P3 wins zero of 50 against standard SOAP. The pooled extrapolation regression has 105 runs, slope 1.013815182 and r² 0.991258481. Its nominal 95% slope interval is [0.995428802, 1.032201562]. Shared seeds and PDEs create dependence that this interval does not model.

Stage 47 results: `archive/stage47{a,b,c,d}/` (raw records, run lists, environment), `archive/stage47/` (code, notebooks, local validation scripts), `results/stage47{a,b,c,d}/` (analysis tables) and `protocols/STAGE47_FINDINGS.md`.

Stage 48 results (ten seeds for every remaining three- or five-seed mechanism result, and five new settings of the stability law whose thresholds were registered before the runs): `archive/stage48{a,b,c,d}/`, `archive/stage48/`, `results/stage48{a,b,c,d}/` and `protocols/STAGE48_FINDINGS.md`. Expected: the 12-setting law over 600 extrapolation runs has slope 1.002 (two-way cluster bootstrap [0.987, 1.015]); the five new settings alone give slope 1.000.

Post-hoc robustness checks added during review use only the archived runs. They cover dependence-aware intervals for the pooled slope, seed variability of operating points, the Kovasznay joint (u,v,p) metric and damping sensitivity. Run `python scripts/posthoc_review_checks.py` (needs numpy and scipy); it writes `outputs/posthoc_review_checks.md`. Expected: two-way cluster-bootstrap slope interval [0.993, 1.031]; slope 1.021 [0.945, 1.098] when averaged to the seven optimizer settings.

## Contents

| Path | Purpose |
| --- | --- |
| `pinn_stability/` | Portable CLI, validated training runner, optimizer imports and independent headline analysis |
| `archive/stage*/` | Frozen execution cores, original analysis scripts, portable run lists, compressed raw JSONL and selected environment metadata |
| `archive/inventory.json` | Raw file hashes, phase counts and source mapping |
| `protocols/` | Original local protocols; these are not evidence of public preregistration |
| `results/stage*/` | Saved numerical analysis tables |
| `results/figures/` | Ten manuscript PDF figures |
| `results/headline_results.json` | Independently recomputed headline comparisons |
| `scripts/generate_figures.py` | Recreate figures from the included analysis tables |
| `tests/` | Equation parity, stability boundary, failure handling and archive checks |
| `THIRD_PARTY_NOTICES.md` | Implementation and dataset attribution |
| `SHA256SUMS` | Integrity manifest for committed release files |

The modular API imports the saved Stage 46 implementation rather than rewriting its numerical update. Earlier experiments retain their own code versions. Stages 41 and 43 use the Stage 40 and Stage 42 cores, respectively. Code cleanup affects entry points, paths, validation, resume checks and organization; it does not replace the algorithms behind the supplied evidence.

## Train an archived configuration

```sh
python -m pinn_stability fetch-data
python -m pinn_stability run --stage 46 --runlist archive/stage46/runlist_S_smoke.json --output outputs/stage46/results.jsonl --limit 1
```

Remove `--limit 1` to execute the full selected list. Use `--device cpu` or `--device cuda` to choose explicitly. The runner resolves data paths from the release root, records a configuration/code/environment manifest, and resumes only under the same manifest. Use a separate output filename for each worker; this runner is single-process. Full training can take substantial compute. Original GPU and CPU environment differences prevent a blanket promise of identical training trajectories on other hardware. Archived analyses can be reproduced independently of retraining.

Reference arrays are downloaded from their original public repositories and checked against the exact hashes recorded during the experiments. They are not bundled here. See the attribution file for sources and original license terms.

## Figures

```sh
python scripts/generate_figures.py
```

Outputs go to `outputs/figures/`. Included manuscript figures and regenerated figures share the same archived numerical inputs; plot metadata can differ across software versions.

## Record counts and failures

The release contains 6,564 raw records: **6,028 excluding 536 smoke runs** (Stages 39–46: 2,912; Stage 47: 2,135; Stage 48: 981). These include pilots, tuning runs and replays; they are not 6,028 independent confirmation trials. The inventory specifies each phase. Original JSONL uses Python-style `NaN` for non-finite outcomes; Python's JSON reader accepts it. Files remain unchanged after decompression.

Descriptive medians use finite errors. Paired inference and geometric-mean ratios assign non-finite outcomes error 10. Tuned P1 on Burgers has six failures in ten runs, so its finite-run median describes four runs. Never drop failed seeds before inference. Original Stage 39 protocol prose mentions six failures; the supplied main records contain five non-finite outcomes. The manuscript and release checks use the records. Original protocols are preserved for provenance.

## Attribution and release metadata

Authors, affiliations and the repository URL are given in the manuscript (`paper/`). Record the final commit or archive a tagged release for a stable citation.

Claude assisted earlier code, analysis and drafting; ChatGPT assisted editing, verification and release preparation. The seven authors must review the code, results and final manuscript and confirm the tool history. AI-detector scores are not an authorship or originality certificate.

Third-party licenses are retained under `third_party/`. No blanket license has been assigned to the authors' new work; the authors can add their chosen license before public release. Do not overwrite the third-party notices.

## Push this folder

Create an empty repository on GitHub, then run the following **inside this folder**, replacing the remote address:

```sh
git init
git add .
git commit -m "Add reproducible PINN stability experiments and results"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

The manuscript source, backups, local review files, tools and original workspace are not part of this release. Every included file is below GitHub's per-file upload limit; the full raw records are compressed without changing their contents.

After deliberately editing a committed file, run `python scripts/update_checksums.py` and `python -m pinn_stability verify` before committing. The `.gitattributes` file preserves file bytes across Windows/Linux checkouts.
