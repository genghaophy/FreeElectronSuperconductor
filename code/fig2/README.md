# Figure 2

`plot_fig2.py` exports the final labeled schematic and saved-potential heatmap:

```sh
python code/fig2/plot_fig2.py
```

The schematic uses `diagram_geometry.json`, extracted from the final revised
manuscript source. It includes the electron momentum labels and retains the
approved Classical regime / Quantum regime captions. The potential comes from
the existing `data/pairing_potential_data.npz`; both its heatmap and zero contour
use `V_pair.T`, without recalculation, smoothing or clipping.

Outputs go to `results/fig2`. Fonts fall back to open fonts when Arial or Times
New Roman are unavailable. This portable exporter simplifies only the pale
gradient inside transition arrows; the geometry and scientific data are fixed.

`export_native.mjs` is the final native diagram source adapted to public paths.
It optionally exports editable PPTX objects when `@oai/artifact-tool` is available:

```sh
node code/fig2/export_native.mjs --formal --b-image results/fig2/Fig2b.png
```

The Python exporter does not require that optional Node package.
