# Paper

- `paper.pdf`: the manuscript, *Gradient extrapolation tightens the edge of stability: an independent re-examination of momentum-accelerated SOAP for physics-informed neural networks*.
- `main.tex` and `references.bib`: the LaTeX source.
- `figures/`: the figures the source uses.

## Compiling
The source uses the Springer Nature LaTeX template (`sn-jnl.cls` with the `sn-mathphys-num` bibliography style). The template files are not redistributed here. To compile:
1. Download the template from Springer Nature.
2. Place `sn-jnl.cls` and `sn-mathphys-num.bst` next to `main.tex`.
3. Compile with pdfLaTeX + BibTeX (for example in Overleaf).

## Where the numbers come from
Every number in the paper comes from the archived runs in this repository:
- Stages 39–46: `archive/` and `results/`;
- Stage 47 (reconstruction variants, ten seeds, architecture and constraint weights, mechanism tests): `archive/stage47*` and `results/stage47*`.

To regenerate all tables from the raw records, run `python -m pinn_stability analyse`.
