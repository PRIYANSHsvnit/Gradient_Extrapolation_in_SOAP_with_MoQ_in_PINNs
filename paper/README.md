# Journal of Computational Science manuscript

[Main paper](paper.pdf) · [Supplementary material](supplementary.pdf)

Compile the two documents separately. In Overleaf choose main.tex or supplementary.tex as the main document and use pdfLaTeX. Both use elsarticle, references.bib and the figures directory. With TeX Live run these commands from this directory.

    latexmk -pdf main.tex
    latexmk -pdf supplementary.tex

The repository root explains how to reproduce the numerical tables.
