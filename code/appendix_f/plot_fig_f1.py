"""Reproduce final Fig. F1 from completed per-case reports and densities.

No simulation, data copying, or workspace-specific bundle is involved.
Raw solver densities and archived probability-conserving 1-nm views are accepted.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.ticker import MaxNLocator


ROOT = Path(__file__).resolve().parent
REPOSITORY = ROOT.parents[1]
WORK = REPOSITORY
OUT = REPOSITORY / "results/appendix_f/figures"
from result_io import load_result, OFF_CASE, RESULTS
sys.path.insert(0, str(ROOT.parent/"common"))
from aps_figure_style import style as aps_style
# Retain the approved per-figure typography and panel geometry below.
plt.rcParams.update({key:value for key,value in aps_style().items()
                     if key in {"pdf.fonttype","ps.fonttype","svg.fonttype"}})
SPEC = [
    ("No light", "off", 0.0, "#333333", "--"),
    (r"$g=0.10$ eV", "g010", 0.10, "#0072b2", "-"),
    (r"$g=0.30$ eV", "Fig3c_T500fs_g030_ph128", 0.30, "#cc79a7", "-"),
    (r"$g=0.60$ eV", "Fig3c_T500fs_g060_ph256", 0.60, "#d55e00", "-"),
]
PHYSICAL_KEYS = ["r0_nm", "dz_nm", "soft_nm", "kappa_nm_inverse",
                 "delta0_eV", "q_nm_inverse", "gamma", "beta",
                 "krel_nm_inverse", "COM_sigma_nm", "hbar_eV_fs",
                 "electron_mass_eV_fs2_nm2", "light_nm_fs", "epsilon0_e2_per_eV_nm"]
OBSERVABLES = ["mean_abs_r_nm", "std_abs_r_nm", "mean_abs_r_velocity_nm_fs"]
CMAP = LinearSegmentedColormap.from_list(
    "density_blue", ["#ffffff", "#dceaf3", "#94bfd8", "#3483ae", "#00517f", "#002d4a"])
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans", "font.size": 11, "axes.labelsize": 11.5,
    "axes.titlesize": 11, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
    "legend.fontsize": 10, "axes.linewidth": .8, "lines.linewidth": 1.35,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "pdf.fonttype": 42, "ps.fonttype": 42,
    "svg.fonttype": "none"})


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def relative_path(path):
    try:
        return str(Path(path).resolve().relative_to(WORK.resolve()))
    except ValueError:
        return str(Path(path).resolve())


def load_case(label, key, g, color, linestyle, result_dirs):
    name={"off":OFF_CASE,"g010":"Fig3c_finite_T500fs_refined"}.get(key,key)
    case=load_result(name,result_dirs)
    for observable in OBSERVABLES:
        if observable not in case["rec"] or not np.isfinite(case["rec"][observable]).all():
            raise ValueError(f"Missing or nonfinite {observable} in {name}")
    case.update(label=label,key=key,g_eV=g,color=color,linestyle=linestyle)
    return case


def check_parameters(cases):
    reference = cases[1]["report"]["config"]
    for case in cases:
        cfg = case["report"]["config"]
        for name in PHYSICAL_KEYS:
            if name not in reference or name not in cfg:
                raise ValueError(f"Physical parameter {name} missing for {case['key']}")
            if not np.isclose(float(cfg[name]), float(reference[name]), rtol=1e-12, atol=1e-14):
                raise ValueError(f"Fig.3c parameter {name} differs in {case['key']}")
        if case["key"] == "off":
            if cfg.get("mode") != "off":
                raise ValueError("No-light reference is not in mode=off")
        else:
            if cfg.get("mode") != "finite" or float(cfg["duration_fs"]) != 500:
                raise ValueError(f"Case {case['key']} is not the 500-fs finite spatial mode")
            if not np.isclose(float(cfg["g_eV"]), case["g_eV"], rtol=0, atol=1e-14):
                raise ValueError(f"g label/config mismatch for {case['key']}")
        if case["time"][0] > 0 or case["time"][-1] < 504 - 1e-8:
            raise ValueError(f"Case {case['key']} does not cover the complete 500-fs passage")
    return {name: reference[name] for name in PHYSICAL_KEYS}


def label(ax, letter, xpos=-.20):
    ax.text(xpos, 1.055, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=14, va="bottom", ha="left")


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    outputs = []
    for ext in ("pdf", "svg", "png"):
        path = OUT / f"{name}.{ext}"
        fig.savefig(path, dpi=300, facecolor="white")
        outputs.append({"path": relative_path(path), "sha256": sha256(path)})
    plt.close(fig)
    return outputs


def time_edges(times):
    if len(times) < 2:
        raise ValueError("At least two time samples are required for a density panel")
    return np.r_[times[0] - (times[1] - times[0]) / 2,
                 (times[:-1] + times[1:]) / 2,
                 times[-1] + (times[-1] - times[-2]) / 2]


def window_mask(case, begin, end):
    # Include original sampled centers whose time bins overlap the panel.
    # No interpolation of density in time is introduced.
    times = case["time"]
    edges = time_edges(times)
    return (edges[:-1] < end) & (edges[1:] > begin)


def density_figure(cases, rmax, overlay, post_end=None, post_rmax=200):
    windows = [(0.0, 500.0)]
    if post_end is not None:
        windows.append((504.0, post_end))
    nrow = len(windows)
    panels = [(case, window_mask(case, begin, end), row, col)
              for row, (begin, end) in enumerate(windows) for col, case in enumerate(cases)]
    maxval = max(case["p"][mask, :min(rmax if row == 0 else post_rmax, case["p"].shape[1])].max()
                 for case, mask, row, col in panels)
    vmax = float(np.ceil(maxval / .02) * .02)
    size = (8.05, 2.7 if nrow == 1 else 4.95)
    fig, axes = plt.subplots(nrow, len(cases), figsize=size, squeeze=False)
    fig.subplots_adjust(left=.075, right=.895, bottom=.19 if nrow == 1 else .105,
                        top=.79 if nrow == 1 else .875, wspace=.14, hspace=.58)
    crops = []
    for case, mask, row, col in panels:
        ax = axes[row, col]
        begin, end = windows[row]
        time = case["time"][mask]
        plotted_time = time / 1000 if row == 0 else (time - 504) / 1000
        row_rmax = rmax if row == 0 else post_rmax
        nr = min(row_rmax, case["p"].shape[1])
        mesh = ax.pcolormesh(case["edges"][:nr + 1], time_edges(plotted_time),
            case["p"][mask, :nr], cmap=CMAP, norm=PowerNorm(.5, vmin=0, vmax=vmax),
            shading="flat", rasterized=True)
        if overlay:
            ax.plot(case["rec"]["mean_abs_r_nm"][mask], plotted_time,
                    color="black", alpha=.55, lw=.55)
        ax.set_xlim(0, row_rmax)
        ax.set_ylim(0, (end - begin) / 1000)
        ax.xaxis.set_major_locator(MaxNLocator(3, integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        ax.set_xlabel(r"$|\zeta|$ (nm)")
        if col == 0:
            ax.set_ylabel("Time $t$ (ps)" if row == 0 else r"Time after exit $\tau$ (ps)")
        else:
            ax.tick_params(labelleft=False)
        if row == 0:
            ax.set_title(case["label"], pad=15)
        label(ax, "abcdefgh"[row * len(cases) + col], -.23)
        crops.append({"case": case["key"], "row": row,
            "display_range_nm": [0, row_rmax],
            "max_probability_outside_display": float(case["p"][mask, nr:].sum(axis=1).max()),
            "first_original_sample_fs": float(time[0]), "last_original_sample_fs": float(time[-1])})
    # Leave enough outer room for 10.5-pt ticks and the 11.5-pt colorbar label
    # when the source figure is embedded at 6.24 inch in the Word manuscript.
    cax = fig.add_axes([.908, .22 if nrow == 1 else .135, .013, .52 if nrow == 1 else .69])
    cb = fig.colorbar(mesh, cax=cax)
    # Label physical density values with short, round numbers. The common
    # square-root mapping remains unchanged; long 0.01125-style tick strings
    # would consume the extra room provided for readable embedded text.
    ticks = MaxNLocator(5).tick_values(0, vmax)
    ticks = ticks[(ticks >= 0) & (ticks <= vmax + 1e-12)]
    cb.set_ticks(ticks)
    cb.set_ticklabels([f"{value:.2g}" for value in ticks])
    cb.set_label(r"$P$ (nm$^{-1}$)", labelpad=5)
    cb.ax.tick_params(labelsize=10.5)
    fig.text(.485, .975, r"Finite spatial mode, $T=500$ fs; explicit quantum photons", ha="center", va="top", fontsize=11.5)
    name = "R1C5_g060_500fs_relative_density" + ("_with_post" if nrow == 2 else "")
    return {"figure": name, "physical_size_in": list(size), "color_range_nm_inverse": [0, vmax],
            "color_mapping": "Common square-root mapping for every panel; no frame normalization or smoothing",
            "mean_overlay": overlay, "display_crop_checks": crops, "files": save(fig, name)}


def choose_post_window(cases, post_end, tail_tolerance=1e-3):
    """Choose shared extent from actual, unrenormalized folded density.

    Take the maximum needed extent across every stored post-exit sample in
    all cases. Round upward by 50 nm, with a 200-nm floor; retain the full
    probability outside the display in the audit. This changes presentation
    only, not the calculated density or the full-grid scalar observables.
    """
    required = []
    for case in cases:
        mask = window_mask(case, 504.0, post_end)
        if not mask.any():
            raise ValueError(f"No post-exit samples for {case['key']}")
        selected = case["p"][mask]
        tails = selected.sum(axis=1, keepdims=True) - np.cumsum(selected, axis=1)
        worst_tail = np.max(np.maximum(tails, 0), axis=0)
        admissible = np.flatnonzero(worst_tail <= tail_tolerance)
        if not len(admissible):
            raise ValueError(f"Cannot select probability-complete display for {case['key']}")
        first_edge = int(admissible[0] + 1)
        required.append({"case": case["key"], "required_extent_nm": first_edge})
    choice = max(200, int(np.ceil(max(row["required_extent_nm"] for row in required) / 50) * 50))
    return choice, {"method": "Full-grid integrated tail probability across every stored post-exit sample; round up to 50 nm",
                    "maximum_allowed_omitted_probability": tail_tolerance,
                    "minimum_extent_nm": 200, "automatic_range_nm": choice,
                    "per_case_required_extents": required}


def moments_figure(cases, post_end=None):
    nrow = 2 if post_end is not None else 1
    size = (8.05, 2.85 if nrow == 1 else 5.2)
    fig, axes = plt.subplots(nrow, 3, figsize=size, squeeze=False)
    fig.subplots_adjust(left=.08, right=.975, bottom=.20 if nrow == 1 else .115,
                        top=.73 if nrow == 1 else .85, wspace=.33, hspace=.6)
    ylabels = [r"$\langle|\zeta|\rangle$ (nm)", r"$\mathrm{SD}(|\zeta|)$ (nm)",
               r"$d\langle|\zeta|\rangle/dt$ (nm/ps)"]
    for row in range(nrow):
        begin, end = (0, 500) if row == 0 else (504, post_end)
        for col, name in enumerate(OBSERVABLES):
            ax = axes[row, col]
            for case in cases:
                mask = window_mask(case, begin, end)
                t = case["time"][mask]
                t = t / 1000 if row == 0 else (t - 504) / 1000
                scale = 1000 if col == 2 else 1
                ax.plot(t, case["rec"][name][mask] * scale, color=case["color"],
                        ls=case["linestyle"], label=case["label"])
            if col == 2:
                ax.axhline(0, color="#808080", lw=.7, ls=":", zorder=0)
            ax.set_xlim(0, (end - begin) / 1000)
            ax.set_xlabel("Time $t$ (ps)" if row == 0 else r"Time after exit $\tau$ (ps)")
            ax.set_ylabel(ylabels[col])
            xmax = (end - begin) / 1000
            ticks = MaxNLocator(4).tick_values(0, xmax)
            ax.set_xticks(ticks[(ticks >= 0) & (ticks <= xmax + 1e-12)])
            ax.yaxis.set_major_locator(MaxNLocator(5))
            label(ax, "abcdef"[row * 3 + col], -.20)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.52, .977),
               ncol=len(cases), frameon=False, columnspacing=1.0, handlelength=1.7, handletextpad=.4)
    name = "R1C5_g060_500fs_relative_moments" + ("_with_post" if nrow == 2 else "")
    return {"figure": name, "physical_size_in": list(size), "files": save(fig, name)}


def interpolate(case, t, key):
    if t < case["time"][0] or t > case["time"][-1]:
        raise ValueError("Scalar interpolation requested outside stored time range")
    return float(np.interp(t, case["time"], case["rec"][key]))


def turns(case):
    mask = (case["time"] >= 0) & (case["time"] <= 504)
    t = case["time"][mask]
    v = case["rec"]["mean_abs_r_velocity_nm_fs"][mask]
    found = []
    for j in range(len(t) - 1):
        if v[j] * v[j + 1] < 0:
            crossing = float(t[j] - v[j] * (t[j + 1] - t[j]) / (v[j + 1] - v[j]))
            found.append({"time_fs": crossing,
                "kind": "outward_to_inward" if v[j] > 0 else "inward_to_outward",
                "mean_abs_r_nm": interpolate(case, crossing, "mean_abs_r_nm"),
                "speed_before_nm_ps": float(v[j] * 1000),
                "speed_after_nm_ps": float(v[j + 1] * 1000)})
    return found


def produce_table(cases, post_end):
    rows = []
    times = [0., 125., 250., 375., 500., 504.]
    if post_end is not None:
        times += [float(post_end)]
    for t in sorted(set(times)):
        for case in cases:
            rows.append({"case": case["key"], "g_eV": case["g_eV"], "time_fs": t,
                "mean_abs_r_nm": interpolate(case, t, "mean_abs_r_nm"),
                "std_abs_r_nm": interpolate(case, t, "std_abs_r_nm"),
                "relative_speed_nm_ps": 1000 * interpolate(case, t, "mean_abs_r_velocity_nm_fs")})
    path = OUT / "aligned_summary.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", "--results-dir", dest="results_dir", action="append", type=Path,
                        help="Folder with completed report JSON and densities NPZ; repeat if needed")
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--rmax-nm", type=int, default=80,
                        help="Common density display window; all moments retain the full computed grid")
    parser.add_argument("--post-rmax-nm", type=int, default=None,
                        help="Post-exit display window; default chooses a common window with <0.1%% omitted probability at every stored time")
    parser.add_argument("--no-mean-overlay", action="store_true")
    parser.add_argument("--audit-only", action="store_true", help="Report availability and validate inputs without plotting")
    args = parser.parse_args()
    if args.rmax_nm <= 0:
        parser.error("--rmax-nm must be positive")
    if args.post_rmax_nm is not None and args.post_rmax_nm <= 0:
        parser.error("--post-rmax-nm must be positive")
    OUT = args.output_dir.resolve()
    OUT.mkdir(parents=True,exist_ok=True)
    folders = [p.resolve() for p in (args.results_dir or [RESULTS])]
    cases, missing = [], []
    for spec in SPEC:
        try:
            cases.append(load_case(*spec, folders))
        except FileNotFoundError as exc:
            missing.append(str(exc))
    status = {"requested_cases": [row[1] for row in SPEC],
              "available_cases": [case["key"] for case in cases], "missing_cases": missing,
              "source_sha256": sha256(__file__)}
    physical = check_parameters(cases) if not missing else None
    if missing or args.audit_only:
        status["status"] = "waiting_for_completed_scan" if missing else "all_cases_available_audit_only"
        status["final_comparison_produced"] = False
        write_json(OUT / "plot_status.json", status)
        print(json.dumps(status, indent=2, ensure_ascii=False))
        return 0 if args.audit_only else 2
    figures = [density_figure(cases, args.rmax_nm, not args.no_mean_overlay), moments_figure(cases)]
    common_final = min(float(case["time"][-1]) for case in cases)
    post_end = min(common_final, 1504.0) if common_final >= 504 + 5 else None
    post_range_audit = None
    if post_end is not None:
        automatic_range, post_range_audit = choose_post_window(cases, post_end)
        if args.post_rmax_nm is None:
            args.post_rmax_nm = automatic_range
        post_range_audit["used_range_nm"] = args.post_rmax_nm
        post_range_audit["user_override"] = args.post_rmax_nm != automatic_range
    if post_end is not None:
        figures += [density_figure(cases, args.rmax_nm, not args.no_mean_overlay, post_end, args.post_rmax_nm),
                    moments_figure(cases, post_end)]
    table = produce_table(cases, post_end)
    diagnostics = []
    for case in cases:
        mask = (case["time"] >= 0) & (case["time"] <= 504)
        rec = case["rec"]
        diagnostics.append({"case": case["key"], "g_eV": case["g_eV"],
            "mean_abs_r_range_during_passage_nm": [float(rec["mean_abs_r_nm"][mask].min()),
                                                   float(rec["mean_abs_r_nm"][mask].max())],
            "turning_points_from_sampled_velocity": turns(case),
            "max_norm_error_during_passage": float(np.max(np.abs(rec["norm"][mask] - 1))),
            "max_top_photon_probability_during_passage": float(rec["top_photon_probability"][mask].max()),
            "max_relative_edge_probability_during_passage": float(rec["relative_edge_probability"][mask].max()),
            "max_COM_edge_probability_during_passage": float(rec["COM_edge_probability"][mask].max()),
            "max_relative_edge_probability_full_stored_evolution": float(rec["relative_edge_probability"].max()),
            "max_COM_edge_probability_full_stored_evolution": float(rec["COM_edge_probability"].max()),
            "relative_half_length_nm": case["report"]["config"]["relative_half_length_nm"],
            "relative_dx_nm": case["report"]["config"]["relative_dx_nm"],
            "photon_max": case["report"]["config"]["photon_max"],
            "interaction_dt_fs": case["report"]["config"]["dt_fs"]})
    caption = (
        "Relative electron motion during passage through the same prescribed finite spatial optical mode "
        "at T=500 fs, comparing no light with g=0.10, 0.30 and 0.60 eV. Every optical case evolves "
        "the quantum center-of-mass coordinate, the odd relative orbital and explicit photon-number amplitudes; "
        "no Schrieffer-Wolff elimination is used. All electronic and other interaction parameters equal "
        "Fig. 3c: delta0=0.10 eV, kappa=0.10 nm^-1, qL=0.01013539 nm^-1, gamma=1.4, v0=0.7c, "
        "initial separation 30 nm, Gaussian amplitude width 10 nm, and Coulomb softening 0.1 nm. "
        "The initial photon state is the bare vacuum. The spatial envelope is sin^2(pi*z/L) for 0<z<L "
        "and zero outside, with L=v0*T about 105 micrometres. The no-light reference retains Coulomb repulsion. "
        "P(|zeta|,t) integrates over center of mass and sums over photon number and both signs of zeta. "
        "Densities are normalized on the full computational grid and binned into exact 1-nm intervals; "
        "every panel uses the same square-root color scale, without smoothing or frame-wise normalization. "
        "The passage and post-exit rows can use separately declared coordinate display windows, "
        "and their omitted tail probabilities are recorded in the metadata. "
        "The thin black line, when shown, is the mean absolute separation. Moments use the entire grid, "
        "including tails outside the displayed window. The velocity is the directly evaluated "
        "d<|zeta|>/dt, expressed in nm/ps; crossing zero identifies a reversal of the mean relative motion. "
        "Scalar tabulation alone may linearly interpolate between recorded times; heatmaps retain "
        "the original recorded density samples. Where a post-exit row is available for every case, "
        "tau=t-504 fs aligns the time after the optical coupling vanishes across the full grid. "
        "The parameter scan tests response time within this model; it does not calibrate g to laser power "
        "or reconstruct an experimental optical geometry.")
    metadata = dict(status, status="completed_four_case_comparison", final_comparison_produced=True,
        caption=caption, fixed_physical_parameters=physical, numerical_diagnostics=diagnostics,
        figures=figures, aligned_scalar_table=table,
        post_row={"produced": post_end is not None, "common_final_absolute_time_fs": common_final,
                  "shown_final_absolute_time_fs": post_end,
                  "time_origin_fs": 504.0, "range_selection": post_range_audit},
        data_provenance=[case["provenance"] for case in cases],
        scope="Direct unitary joint model with a prescribed spatial mode; no optical loss or spin dynamics. "
              "Mean turning and localized density are dynamical diagnostics, not a formation probability.")
    write_json(OUT / "gscan_plot_metadata.json", metadata)
    write_json(OUT / "plot_status.json", {"status": metadata["status"],
               "final_comparison_produced": True, "missing_cases": [],
               "source_sha256": metadata["source_sha256"]})
    print(json.dumps({"status": metadata["status"], "figures": figures,
                      "numerical_diagnostics": diagnostics}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
