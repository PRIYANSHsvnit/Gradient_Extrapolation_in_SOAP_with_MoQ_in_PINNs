# Attribution and provenance

The standard SOAP implementation is adapted from the official code by Nikhil Vyas and collaborators: https://github.com/nikhilvyas/SOAP, associated with *SOAP: Improving and Stabilizing Shampoo using Adam* (ICLR 2025; arXiv:2409.11321). Its MIT license is preserved in `third_party/SOAP-MIT.txt`. This release does not claim authorship of the original SOAP algorithm.

The original SOAP source credits PyTorch AdamW and GaLore's projector. Their upstream notices are preserved in `third_party/PyTorch-LICENSE.txt` and `third_party/GaLore-LICENSE.txt`. These notices describe upstream components, not a new license for this entire research archive.

The inverse-root implementation is an independent reconstruction of the equations in Priyadarsini, Boyar and Klampt, *Momentum-accelerated structured preconditioning for physics-informed neural networks*, ICLR 2026 Workshop on AI and PDEs: https://openreview.net/forum?id=IYKeKBFKCo. It is not represented as code supplied or endorsed by those authors.

Reference datasets are retrieved by `pinn_stability.data` from:

- Burgers: https://github.com/maziarraissi/PINNs, `appendix/Data/burgers_shock.mat` (verified against the original experiment hash).
- Allen–Cahn: https://github.com/thuml/ProPINN, `allen_cahn.mat`.

The files are not redistributed here. Their original repository terms apply. Exact SHA-256 values are recorded in the fetcher and experiment environment metadata. A different file is rejected rather than silently substituted.

Execution cores come from the saved copies alongside the original result files. These copies can differ from workspace masters in encoding, docstrings or comments. Frozen analysis scripts and protocols retain their historical wording, including references to the original computing platform. Portable run lists change only the two reference-data paths. Environment exports retain selected relevant metadata and omit machine-specific package listings.

The new wrapper and documentation organize these artifacts for inspection and reproduction. They do not establish ownership of third-party material or retrospectively certify the research. Original protocols are local planning records; no public preregistration is claimed.
