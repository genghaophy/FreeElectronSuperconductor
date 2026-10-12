# Appendix F: final finite-mode calculations and figures

Only the calculation and plotting programs used for the revised F1/F2 results are included. No numerical arrays, intermediate scans, server setup scripts, logs or environment files are included.

- `joint_solver.py`: latest explicit quantum center-of-mass, relative-coordinate and photon propagation; supports NumPy or CuPy. No SWT is used.
- `off_reference.py`: exact photon-vacuum reduction used by `run_off_reference.py`; includes a small equivalence self-test.
- `run_off_reference.py`: the final 8192-nm-half-length no-light reference, storing exact 1-nm probability bins for plotting.
- `plot_fig_f1.py`: final four-column 500-fs comparison: no light and g = 0.10, 0.30, 0.60 eV, followed for 1 ps after exit.
- `plot_fig_f2.py`: final three-column 2-ps comparison: no light, finite mode and maintained mode, followed for 5 ps after the finite-mode exit.
- `result_io.py`: validates completed per-case reports and raw or binned density files without copying or renormalizing them.

Run commands from the repository root. Python needs NumPy and Matplotlib; GPU propagation additionally needs a compatible CuPy installation. Production joint-state calculations are substantial; the self-tests below use small CPU matrices.

```sh
python code/appendix_f/joint_solver.py --self-test
python code/appendix_f/off_reference.py --self-test
python code/appendix_f/joint_solver.py --config code/appendix_f/configs/Fig3c_T500fs_g060_ph256.json --backend cupy
python code/appendix_f/run_off_reference.py
```

The same joint solver accepts all five joint-state configs. Default numerical output is `results/appendix_f/`; use `--outdir` to select a different directory. Existing completed result JSON files are not overwritten.

```sh
python code/appendix_f/plot_fig_f1.py --data-root results/appendix_f
python code/appendix_f/plot_fig_f2.py --data-root results/appendix_f
```

Plotters search each `--data-root` recursively; repeat this option for results in separate directories. Every case requires its own completed `<case>.json` report and either `<case>_densities.npz` from the solver or `<case>_view.npz` containing probability-conserving 1-nm bins. Hash checks apply when the report records an expected density hash. Ambiguous different copies are rejected. No original workspace bundle or combined summary is required. Figures and plot metadata default to `results/appendix_f/figures/`; `--output-dir` overrides it. `--audit-only` validates inputs without drawing.

F1 requires `Fig3c_off_L8192_reference_20261011`, `Fig3c_finite_T500fs_refined`, `Fig3c_T500fs_g030_ph128`, and `Fig3c_T500fs_g060_ph256`. F2 requires the same no-light case plus `Fig3c_finite_T2000fs_ph48` and `Fig3c_maintained_Tmax_ph48`.

The six configurations preserve the final physical and numerical parameters. In the no-light configuration `g_eV=0.1` is the nominal comparison parameter; `mode=off` sets the optical coupling to zero. The prescribed spatial envelope is not a Maxwell reconstruction. The original finite-grid, timestep and late-time boundary limitations, including the provisional g = 0.60 eV post-exit result, remain as stated in Appendix F. Packaging and small self-tests do not add a production convergence certification.

`source_map.json` records relative source locations, source hashes and release adaptations. The Hamiltonian, propagators, density definitions and approved F1/F2 panel layouts are unchanged.
