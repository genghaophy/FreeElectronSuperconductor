# Final revised Figure 3

This is the final odd-orbital effective-model calculation for panels a–g. It uses `parameters.json`: all panels have κ = 0.1 nm⁻¹, the optical term is −2g²/δ₀ cos(q_L ζ), and the stored times cover 0–9.1 ps. This is the electronic effective model, not the explicit photon calculation in Appendix E/F.

Only one calculation entry and one plotting entry are included. No historical runs, server submission scripts, compiled libraries, data arrays, or private fonts are included. NumPy and SciPy are needed for calculation; Matplotlib is also needed for plotting. Install Arial locally to reproduce the approved lettering; the plot uses Liberation Sans or DejaVu Sans if unavailable.

From the repository root, build the native operator (Linux):

```sh
g++ -O3 -std=c++17 -fPIC -shared -fopenmp code/fig3/native_odd_sixth.cpp -o code/fig3/native_odd_sixth.so
python code/fig3/odd_sixth_backend.py --self-test
```

On Windows with MinGW, use the same command without `-fPIC` and output `native_odd_sixth.dll`. `QED_ODD6_LIBRARY` can specify another compiled-library location. A small independent check needs no compiler:

```sh
python code/fig3/odd_sixth_backend.py --numpy-self-test
python code/fig3/plot.py --self-test
```

Full propagation is substantial. Run it on a suitable compute node, not as an installation test:

```sh
python code/fig3/run.py
python code/fig3/plot.py --input results/fig3/fig3_triplet_all_dx0125.npz
```

Both commands default to `results/fig3`; `--output-dir`, `--figures-dir`, and `--config` can change paths. Existing outputs are protected unless `--overwrite` is supplied. The propagation writes the full half-axis density and metadata. The plotting command reconstructs the total electron-number density by convolving with the analytic center-of-mass Gaussian, checks normalization and moments on the full support, and exports the final figure plus compact marginals.

To redraw from the existing compact archive without any propagation or convolution:

```sh
python code/fig3/plot.py --input /path/to/fig3_triplet_all_dx0125_marginals.npz --metadata /path/to/fig3_triplet_all_dx0125_marginals.json --figures-dir results/fig3
```

The compact inputs are not distributed in this code-only update. `source_map.json` records the exact original sources and the portability edits. The manuscript embeds the user V2's 150-dpi Office PNG; the approved source export is 600 dpi, so their binary hashes differ despite matching panel content. The Appendix E1 benchmark retains its separately declared screening κ = 0.01 nm⁻¹ and must not be relabeled as this Fig. 3 calculation.

Panels (d,f) use the current manuscript title "Crossover". Only these titles
changed; numerical data, coordinates and density reconstruction are unchanged.
