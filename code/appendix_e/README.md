# Appendix E: explicit-photon relative-coordinate spectrum

This directory contains the final calculation and plotting code used for
Figs. E1 and E2, together with the numerical controls discussed in Appendix E.
One shared `solver.py` assembles the fixed-total-wave-number, odd-orbital
two-electron–photon Hamiltonian, searches for relative-coordinate eigenstates,
and encloses the Coulomb-free periodic background spectrum. The photon basis
is explicit; no Schrieffer–Wolff reduction replaces the interaction.

Run commands from the repository root with Python 3.11 or newer. Dependencies
are NumPy, SciPy, Matplotlib and threadpoolctl. PyMuPDF is optional and only
needed for `plot_spectra.py --pdf-preview`.

```sh
# Small algebraic, calibration and electrostatic-kernel checks only.
python code/appendix_e/run_fig_e2.py --self-test

# Substantial sparse calculations: submit these to suitable compute resources.
python code/appendix_e/run_fig_e1.py
python code/appendix_e/run_fig_e2.py

# Run the final cases and the numerical controls cited in the appendix.
python code/appendix_e/run_fig_e1.py --all
python code/appendix_e/run_fig_e2.py --all --workers 1

# Plot completed results; no eigenproblem is solved by this command.
python code/appendix_e/plot_spectra.py
```

The default result directory is `results/appendix_e/` and the default figure
directory is `figures/appendix_e/`, both relative to the repository root,
independent of the current working directory. Use `--outdir` to change them.
Plotting accepts `--data-root` or explicit `--e1-input` and `--e2-input` JSON
files; each JSON requires a matching NPZ file beside it. Large result arrays
are not included in this release. The scripts create these files when run;
existing archived results can instead be supplied through the input options.

## Figure mapping and parameters

| Figure | Default calculation | Parameters that distinguish this case |
|---|---|---|
| E1 | `run_fig_e1.py` | `g = delta0 = 0.10 eV`, `kappa = 0.01 nm^-1`, Coulomb softening 0.1 nm, `q_L = 0.01014 nm^-1`, `gamma = 1.4`, requested grid spacing 0.0625 nm, photon cutoff 24 |
| E2 | `run_fig_e2.py` | `static_delta5_dx05_n64`: conditional forward-mode coupling 5.135 meV, detuning 5 meV, static silicon-slot image-charge kernel, grid spacing 0.5 nm, photon cutoff 64 |

**E1 intentionally uses \(\kappa=0.01\) nm\(^{-1}\); current Fig. 3 uses
\(\kappa=0.1\) nm\(^{-1}\).** The optical-coupling parameters agree, but the
screening is not interchangeable. Both calculations use \(K=0\) and an odd
relative orbital. The solver also compares calculation lengths \(\lambda\)
and \(2\lambda\), where \(\lambda=2\pi/q_L\).

`configs/e1_cases.json` retains the final E1 point, the 0.125-nm spatial
comparison, and the photon-cutoff-20 comparison. `configs/e2_cases.json`
retains the final E2 point, the 2-meV-detuning results, the screened-kernel
comparison, and the grid/photon-cutoff controls cited in the appendix.
These are distinct verification inputs, rather than old program versions.
Select one with `--case NAME` or replace the input list with `--config PATH`.

`configs/calibration.csv` retains only the assumed Gaussian-profile width
852 nm and the calibration fields used by E2. Its 100-keV peak coupling is
calibrated to an assumed mean photon excitation of 0.01; `run_fig_e2.py`
rescales with velocity and takes the forward Fourier component. The profile
is a declared modeling assumption based on the excitation scale reported in
Bézard et al., ACS Nano 18, 10417–10426 (2024),
[doi:10.1021/acsnano.3c11211](https://doi.org/10.1021/acsnano.3c11211).
The local coupling is not a directly measured cavity parameter.

The 16 October 2026 plot uses centered local zooms with connecting lines,
wavelength ticks (lambda for E1 and lambda-prime for E2), and the legend
ordered State 3, State 2, State 1, Others. Coordinates and densities are unchanged.

The final plot highlights three selected, checked localized states. Gray
curves are other computed finite-box states, not a classification of all
other states as unbound. The background marks represent numerically narrow
Bloch-band ranges, not discrete free-electron levels. Localization and gap
placement concern the maintained, uniform, lossless model; they do not give
finite-cavity formation probabilities or experimental lifetimes.

`source_map.json` records the exact source files and hashes. The release
deduplicates the spectral core and adapts imports, paths, CLI defaults and
metadata; it retains the Hamiltonian assembly, eigensolvers, calibration,
electrostatic kernel and final figure geometry/data transformations.
