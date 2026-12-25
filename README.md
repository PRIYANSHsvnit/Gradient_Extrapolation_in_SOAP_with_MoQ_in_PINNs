# Gradient extrapolation and stability in PINNs

Research artifacts for **Gradient extrapolation tightens the edge of stability: an independent re-examination of momentum-accelerated SOAP for physics-informed neural networks**.

[Main paper](paper/paper.pdf) · [Supplementary material](paper/supplementary.pdf) · [LaTeX project](paper/) · [Experiment protocols](protocols/)

This archive covers Stages 39–51 of the PINN optimizer study. It includes the original training records, saved execution code, run lists, analysis tables and figures. Standard SOAP uses an eigenbasis update. P3 is our reconstruction of an inverse-root method with momentum and gradient extrapolation. We report the two methods separately.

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

`analyse` regenerates the Stage 39–51 analyses, including the seven-cohort synthesis and the Burgers rate sweep. It checks all 79 saved CSV tables and writes the comparison report to `outputs/reproduced/table_validation.json`. No GPU or reference data download is needed. The three CPU smoke runs check software behavior only.

Expected findings: standard SOAP wins all 50 tuned seed pairs against Adam; reconstructed P3 wins zero of 50 against standard SOAP. The pooled extrapolation regression has 105 runs, slope 1.013815182 and r² 0.991258481. Its nominal 95% slope interval is [0.995428802, 1.032201562]. Shared seeds and PDEs create dependence that this interval does not model.

Stage 47 results: `archive/stage47{a,b,c,d}/` (raw records, run lists, environment), `archive/stage47/` (code, notebooks, local validation scripts), `results/stage47{a,b,c,d}/` (analysis tables) and `protocols/STAGE47_FINDINGS.md`.

Stage 48 results (ten seeds for every remaining three- or five-seed mechanism result, and five new settings of the stability law whose thresholds were registered before the runs): `archive/stage48{a,b,c,d}/`, `archive/stage48/`, `results/stage48{a,b,c,d}/` and `protocols/STAGE48_FINDINGS.md`. Expected: the 12-setting law over 600 extrapolation runs has slope 1.002 (two-way cluster bootstrap [0.987, 1.015]); the five new settings alone give slope 1.000.

## Final experiments

| Stage | Question | Finding |
| --- | --- | --- |
| [49](results/stage49/) | Does the Burgers grid need a higher upper bound? | Three tuning seeds selected 0.02. On ten confirmation seeds P3 lost all pairs to standard SOAP. |
| [50](results/stage50/) | Which moment changes the realized step? | The second-moment criterion held in four of six primary settings. The first moment alone did not recover the accuracy gains. |
| [51](results/stage51/) | How sensitive is P3 to the learning rate? | Standard SOAP won all ten pairs at each of six rates. No rate significantly beat Adam after adjustment for twelve tests. |

The self-contained Kaggle notebooks are under `archive/stage49/`, `archive/stage50/` and `archive/stage51/`. Stage 50 uses two sessions, with separate records under `archive/stage50a/` and `archive/stage50b/`. Each notebook contains its own worker code. The training CLI below supports the earlier Stage 39–46 run lists. Use the archived notebooks for later training.

The ten Burgers seed identifiers recur across rates. At 0.03 the median P3 error is lowest, but that rate was selected on the evaluation seeds. Repeats within the same session matched. Both SOAP and P3 differed from earlier sessions. See [repeat comparisons](results/stage51/repeats.csv) and [Stage 50 replays](results/stage50/replay.csv). These differences limit comparisons across sessions.

Post-hoc robustness checks added during review use only the archived runs. They cover dependence-aware intervals for the pooled slope, seed variability of operating points, the Kovasznay joint (u,v,p) metric and damping sensitivity. Run `python scripts/posthoc_review_checks.py` (needs numpy and scipy); it writes `outputs/posthoc_review_checks.md`. Expected: two-way cluster-bootstrap slope interval [0.993, 1.031]; slope 1.021 [0.945, 1.098] when averaged to the seven optimizer settings.

## Contents

| Path | Purpose |
| --- | --- |
| `pinn_stability/` | Portable CLI, validated training runner, optimizer imports and independent headline analysis |
| `archive/stage*/` | Frozen execution cores, original analysis scripts, portable run lists, compressed raw JSONL and selected environment metadata |
| `archive/inventory.json` | Raw file hashes, phase counts and source mapping |
| `protocols/` | Original local protocols; these are not evidence of public preregistration |
| `results/stage*/` | Saved numerical analysis tables |
| `results/figures/` | Ten regenerated figures. The full set of eleven manuscript figures is in paper/figures/ |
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

The inventory contains **6,451 research runs and 537 smoke runs** (6,988 records). The research runs comprise 2,912 from Stages 39–46, 2,135 from Stage 47, 981 from Stage 48, 25 from Stage 49, 350 from Stage 50 and 48 from Stage 51. Counts include pilots, tuning and replays. Reused baseline records are counted once. The compressed JSONL preserves the recorded bytes, including Python-style `NaN` values.

Descriptive medians use finite errors. Paired inference and geometric-mean ratios assign non-finite outcomes error 10. Tuned P1 on Burgers has six failures in ten runs, so its finite-run median describes four runs. Never drop failed seeds before inference. Original Stage 39 protocol prose mentions six failures; the supplied main records contain five non-finite outcomes. The manuscript and release checks use the records. Original protocols are preserved for provenance.

## Attribution and integrity

The paper lists the authors, affiliations and disclosure of AI assistance. The [third-party notices](THIRD_PARTY_NOTICES.md) document the implementation and dataset sources. Third-party licenses are retained under `third_party/`.

After intentional changes to release files, run `python scripts/update_checksums.py` followed by `python -m pinn_stability verify`. The manifest covers the distributed files. The raw inventory also records the uncompressed hashes.
