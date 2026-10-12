# Light-induced electron pairing: final revision code

Calculation and figure code for the revised manuscript
[Light-induced Pairing Instability of Ultrafast Electron Beams with Space Charge Interactions](https://arxiv.org/abs/2507.00869).
This code release was reconciled with the final working revision on 12 October 2026.

Only the final calculation and plotting implementations are kept in `code/`.
Superseded scripts, exploratory scans, notebooks, document-editing programs,
server credentials, and compiled binaries are omitted. The previous release
remains available in Git history.

## Final figure sources

| Manuscript result | Code | Model / input |
|---|---|---|
| Fig. 2(a,b) | [`code/fig2`](code/fig2/README.md) | Final momentum-labeled schematic and unchanged saved pairing-potential array |
| Fig. 3(a–g) | [`code/fig3`](code/fig3/README.md) | Odd-relative-orbital electronic dynamics; screening `kappa = 0.1 nm^-1`; optical potential `-2*g^2/delta0*cos(q_L*zeta)` |
| Figs. E1/E2 | [`code/appendix_e`](code/appendix_e/README.md) | Explicit-photon relative-coordinate eigenproblem and periodic background spectrum |
| Figs. F1/F2 | [`code/appendix_f`](code/appendix_f/README.md) | Explicit joint electron–photon dynamics with finite, maintained, and zero coupling |

The Appendix E1 benchmark retains its own screening `kappa = 0.01 nm^-1`;
it shares the optical parameters of Fig. 3c, not every parameter. E2 uses
the separately declared literature-calibrated, conditional local-mode model.
Final parameter files and the numerical controls cited in the manuscript
are included beside their solvers. These are inputs to one implementation,
not intermediate code versions.

## Installation and quick checks

Use Python 3.11 or newer:

```sh
python -m pip install -r requirements.txt
python code/fig3/odd_sixth_backend.py --numpy-self-test
python code/fig3/plot.py --self-test
python code/appendix_e/run_fig_e2.py --self-test
python code/appendix_f/joint_solver.py --self-test
python code/appendix_f/off_reference.py --self-test
```

These checks use small CPU problems. Full propagation and spectral searches
are substantial; run them on suitable compute resources as described in the
module READMEs. Fig. 3 additionally needs its included C++/OpenMP operator
compiled locally. GPU propagation in Appendix F requires a CuPy build matching
the host CUDA installation; the default CPU backend needs no CUDA.

Arial and Times New Roman reproduce the final lettering most closely;
portable font fallbacks are provided. PyMuPDF is optional for Appendix E PDF
previews. The optional editable Fig. 2 PPTX exporter uses Node.js and
`@oai/artifact-tool`; the Python PDF/SVG/PNG exporter has no Node dependency.

## Running and plotting

Run commands from the repository root. A complete Fig. 2 can be drawn directly
from the saved array already in the repository:

```sh
python code/fig2/plot_fig2.py
```

For the new calculations, follow the corresponding module README. Calculation
outputs go under `results/` by default and are excluded from Git. Plotting
commands can read existing completed results without running a new calculation.

The existing `data/` and `figures/` directories are retained unchanged from the
original public release. Their old wavepacket files do **not** substitute for
the revised odd-orbital or explicit-photon results. This update publishes code
and configuration files only; it adds no new large numerical datasets. The
included solvers generate the new results, or the plotters accept previously
computed result files through their documented input options.

## Provenance and validation

[`SOURCE_MANIFEST.json`](SOURCE_MANIFEST.json) records the SHA-256 of every
published code/configuration file. Each module's `source_map.json` identifies
the final source used during revision and the portability changes. Source
locations are provenance labels, not runtime dependencies.

The release was checked with small algebraic self-tests, CLI/import checks,
and redraws from existing results. Fig. 3 and Figs. E1/E2/F1/F2 reproduce the
final source PNGs pixel for pixel in the validation environment. The portable
Fig. 2 exporter retains the final geometry, momentum labels and saved physical
array; it simplifies only the pale arrow gradients. Packaging checks add no
new physical results or production convergence claims.
