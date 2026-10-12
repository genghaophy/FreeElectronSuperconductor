"""Reconstruct and plot the revised triplet effective-model Fig. 3 (a--g).

Input may be the full six-panel odd-orbital density archive or the final
compact marginal archive with matching JSON metadata.
The electron number density is reconstructed from the separable free COM
Gaussian and the computed absolute-relative density. This operation is not
valid for a COM-traced density from the explicit electron--photon model.

Full FFT output is checked panel by panel and then discarded. Only compact
display samples and moments are saved. No time slice is renormalized, smoothed,
or independently rescaled. The red curves are ordered-position means; they
are not trajectories of labelled electrons.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
ROOT = REPOSITORY / "results/fig3"
PANELS = ("b", "c", "d", "e", "f", "g")
BLUE, RED, GRAY = "#0070C0", "#C00000", "#777777"
EXPECTED = {
    "b": dict(r0_nm=30., dz_nm=10., g_eV=0., kappa_nm_inverse=.1, softening_nm=.1),
    "c": dict(r0_nm=30., dz_nm=10., g_eV=.1, kappa_nm_inverse=.1, softening_nm=.1),
    "d": dict(r0_nm=155., dz_nm=10., g_eV=.1, kappa_nm_inverse=.1, softening_nm=.01),
    "e": dict(r0_nm=300., dz_nm=10., g_eV=.1, kappa_nm_inverse=.1, softening_nm=.02),
    "f": dict(r0_nm=460., dz_nm=20., g_eV=.1, kappa_nm_inverse=.1, softening_nm=.02),
    "g": dict(r0_nm=600., dz_nm=20., g_eV=.1, kappa_nm_inverse=.1, softening_nm=.02),
}
TITLES = {
    "b": "Coulomb repulsion", "c": "Short-range attraction",
    "d": "Critical point", "e": "Long-range repulsion",
    "f": "Critical point", "g": "Long-range attraction",
}
# Original y = amp*n + index/ttrans. With 91 fs between stored frames,
# multiplication by ttrans*0.091 converts the complete ordinate to ps.
# These are graphical gains, not changes to the stored physical density.
ORIGINAL_RIDGE_SETTINGS = {
    "b": (10., 15.), "c": (5., 10.), "d": (3., 15.),
    "e": (8., 15.), "f": (8., 15.), "g": (8., 15.),
}
RIDGE_GAIN_PS_NM = {p: a*t*.091 for p, (a, t) in ORIGINAL_RIDGE_SETTINGS.items()}
VIEW_NM = {p: (150. if p in ("b", "c", "d") else 500.) for p in PANELS}
DISPLAY_SPACING_NM = .5
REFERENCE_DELTA_EV = .1  # Explicitly specified for this figure, checked if present in input.
REFERENCE_KAPPA_NM_INVERSE = .1
REFERENCE_SOFTENING_NM = .02


def trapezoid(values, coordinates, axis=-1):
    if hasattr(np, "trapezoid"):
        return np.trapezoid(values, coordinates, axis=axis)
    return np.trapz(values, coordinates, axis=axis)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def serializable(value):
    if isinstance(value, dict):
        return {key: serializable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serializable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def required_positive(mapping, key):
    if key not in mapping:
        raise ValueError(f"Missing declared parameter {key}; no fallback is allowed")
    value = float(mapping[key])
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid declared parameter {key}: {value}")
    return value


def source_parameters(info):
    cfg = info.get("config")
    if not isinstance(cfg, dict) or not isinstance(cfg.get("panels"), list):
        raise ValueError("Metadata must contain config.panels")
    values = {key: required_positive(info, key) for key in
              ("D_eV_nm2", "q_nm_inverse", "hbar_eV_fs", "C0_eV_nm")}
    panel_cfg = {}
    for row in cfg["panels"]:
        name = row.get("panel")
        if name not in PANELS or name in panel_cfg:
            raise ValueError(f"Invalid or duplicate panel declaration: {name}")
        for key, expected in EXPECTED[name].items():
            if key not in row or not np.isclose(float(row[key]), expected, rtol=1e-12, atol=1e-12):
                raise ValueError(f"Panel {name}: expected {key}={expected}, got {row.get(key)}")
        phase = float(row.get("relative_phase_q_fraction", float("nan")))
        expected_phase = .0025 if name in ("f", "g") else .01
        if not np.isfinite(phase) or not np.isclose(phase, expected_phase, rtol=1e-12, atol=1e-12):
            raise ValueError(f"Panel {name}: missing or unexpected relative phase gradient")
        sigma_r = float(row["dz_nm"])/np.sqrt(2)
        sigma_z = sigma_r/2
        # dz denotes the original amplitude-envelope width, not probability SD.
        for key, derived in (("relative_probability_sigma_nm", sigma_r),
                             ("com_probability_sigma_nm", sigma_z)):
            if key in row and not np.isclose(float(row[key]), derived, rtol=1e-12, atol=1e-12):
                raise ValueError(f"Panel {name}: {key} conflicts with its declared dz_nm")
        panel_cfg[name] = dict(row, relative_probability_sigma_nm=sigma_r,
                              com_probability_sigma_nm=sigma_z)
    if set(panel_cfg) != set(PANELS):
        raise ValueError("Metadata must declare all six panels b--g")
    for container in (info, cfg):
        for key in ("delta0_eV", "delta_eV", "detuning_eV"):
            if key in container and not np.isclose(float(container[key]), REFERENCE_DELTA_EV,
                                                   rtol=1e-12, atol=1e-12):
                raise ValueError(f"Declared {key} disagrees with the specified figure detuning")
    values.update(panel_config=panel_cfg,
                  dx_nm=required_positive(cfg, "dx_nm"),
                  length_nm=required_positive(cfg, "length_nm"),
                  final_time_fs=required_positive(cfg, "final_time_fs"),
                  delta0_eV=REFERENCE_DELTA_EV)
    return values


def validate_source(r, times, density, names, parameters):
    if tuple(str(x) for x in names) != PANELS:
        raise ValueError(f"Expected panel order {PANELS}; got {tuple(names)}")
    if r.ndim != 1 or len(r) < 3 or not np.all(np.diff(r) > 0):
        raise ValueError("Invalid absolute-relative coordinate axis")
    if not np.isclose(r[0], 0, atol=1e-12):
        raise ValueError("The half-axis must include the origin exactly once")
    dr = float(r[1]-r[0])
    if not np.allclose(np.diff(r), dr, rtol=1e-10, atol=1e-12):
        raise ValueError("The relative grid must be uniform")
    if not np.isclose(dr, parameters["dx_nm"], rtol=1e-10, atol=1e-12):
        raise ValueError("Relative-grid spacing disagrees with metadata")
    if not np.isclose(r[-1], parameters["length_nm"], rtol=1e-10, atol=1e-10):
        raise ValueError("The stored outer endpoint disagrees with metadata")
    if times.shape != (101,) or not np.allclose(times, np.arange(101)*91., atol=1e-8, rtol=0):
        raise ValueError("Fig.3 requires actual times 0,91,...,9100 fs")
    if not np.isclose(parameters["final_time_fs"], times[-1], atol=1e-8):
        raise ValueError("The final time disagrees with metadata")
    if density.shape != (6, len(times), len(r)):
        raise ValueError("relative_abs_density must have shape (6,101,Nr)")
    if not np.isfinite(density).all() or np.min(density) < -1e-13:
        raise ValueError("Invalid absolute-relative density")
    if np.max(np.abs(density[..., 0])) > 1e-12:
        raise ValueError("All panels must obey the odd-orbital node at the origin")
    if np.max(np.abs(density[..., -1])) > 1e-12:
        raise ValueError("The declared outer Dirichlet endpoint must have zero density")
    norms = trapezoid(density, r)
    if np.max(np.abs(norms-1)) > 2e-7:
        raise ValueError("The source norm fails; time-wise renormalization is forbidden")
    ratio_z = DISPLAY_SPACING_NM/(dr/2)
    ratio_r = DISPLAY_SPACING_NM/dr
    if not np.isclose(ratio_z, round(ratio_z), atol=1e-10) or not np.isclose(ratio_r, round(ratio_r), atol=1e-10):
        raise ValueError("The requested .5 nm display grid must be a raw-grid stride")
    return norms


def com_sigma(times, sigma_z0, coefficient_d, hbar):
    return sigma_z0*np.sqrt(1+(coefficient_d*np.asarray(times)/(4*hbar*sigma_z0**2))**2)


def reconstruct_panel(r, times, relative_density, sigma_z0, coefficient_d, hbar,
                      view_nm, display_spacing_nm=DISPLAY_SPACING_NM, batch_size=8):
    """Return compact raw samples after full-support convolution/moment checks.

    For y=ζ/2, q(y)=P_abs(2|y|). The origin appears once, dy=dr/2,
    and the two outer signed endpoints have half quadrature weights. Thus
    dy*sum(q)=trapz(P_abs, r), including when the origin is nonzero.
    n(z)=2*(q*p_Z)(z). Gaussian support extends to at least nine final SDs.
    """
    dr = float(r[1]-r[0]); dy = dr/2
    stride_z = int(round(display_spacing_nm/dy))
    stride_r = int(round(display_spacing_nm/dr))
    if min(stride_z, stride_r) < 1 or not np.isclose(stride_z*dy, display_spacing_nm, atol=1e-12):
        raise ValueError("Display samples must be a fixed integer raw-grid stride")
    widths = com_sigma(times, sigma_z0, coefficient_d, hbar)
    gaussian_intervals = int(math.ceil(9*float(widths.max())/dy))
    gaussian_z = dy*np.arange(-gaussian_intervals, gaussian_intervals+1)
    output_count = 2*len(r)-1+len(gaussian_z)-1
    centre = (output_count-1)//2
    z_full = dy*(np.arange(output_count)-centre)
    nfft = 1 << (output_count-1).bit_length()
    indices_z = centre+np.arange(-int(round(view_nm/display_spacing_nm)),
                                 int(round(view_nm/display_spacing_nm))+1)*stride_z
    if indices_z[0] < 0 or indices_z[-1] >= output_count:
        raise ValueError("The convolution coordinate support does not cover the display")
    z_display = z_full[indices_z]
    indices_r = np.arange(0, int(np.floor(min(2*view_nm, r[-1])/dr))+1, stride_r)
    r_display = r[indices_r]
    compact_n = np.empty((len(times), len(indices_z)))
    source_norm = trapezoid(relative_density, r)
    mean_r = trapezoid(relative_density*r, r)/source_norm
    second_r = trapezoid(relative_density*r*r, r)/source_norm
    checks = {key: np.empty(len(times)) for key in (
        "electron_number_integral", "electron_number_mean_nm", "electron_number_variance_nm2",
        "analytic_expected_variance_nm2", "number_reflection_max_error_nm_inverse",
        "number_within_display_window", "gaussian_norm", "gaussian_variance_nm2",
        "convolution_mass_identity_error", "minimum_raw_number_density_nm_inverse")}
    checks["relative_norm"] = source_norm
    checks["mean_abs_r_nm"] = mean_r
    checks["std_abs_r_nm"] = np.sqrt(np.maximum(second_r-mean_r**2, 0))
    checks["com_sigma_nm"] = widths
    checks["ordered_position_mean_left_nm"] = -mean_r/2
    checks["ordered_position_mean_right_nm"] = mean_r/2
    checks["outer_40nm_relative_probability"] = trapezoid(
        relative_density[:, r >= r[-1]-40], r[r >= r[-1]-40])
    in_view_full = (z_full >= -view_nm) & (z_full <= view_nm)
    for lo in range(0, len(times), batch_size):
        hi = min(lo+batch_size, len(times))
        sigma = widths[lo:hi, None]
        gaussian = np.exp(-gaussian_z[None, :]**2/(2*sigma**2))/(np.sqrt(2*np.pi)*sigma)
        gaussian[:, [0, -1]] *= .5
        gaussian_norm = dy*gaussian.sum(axis=-1)
        gaussian_variance = dy*(gaussian*gaussian_z[None, :]**2).sum(axis=-1)/gaussian_norm
        half = relative_density[lo:hi]
        folded = np.concatenate((half[:, :0:-1], half), axis=-1).copy()
        folded[:, [0, -1]] *= .5
        convolution = np.fft.irfft(np.fft.rfft(folded, n=nfft, axis=-1)*
                                  np.fft.rfft(gaussian, n=nfft, axis=-1),
                                  n=nfft, axis=-1)[:, :output_count]*dy
        number = 2*convolution
        compact_n[lo:hi] = number[:, indices_z]
        mass = trapezoid(number, z_full)
        mean = trapezoid(number*z_full, z_full)/mass
        variance = trapezoid(number*z_full*z_full, z_full)/mass-mean**2
        checks["electron_number_integral"][lo:hi] = mass
        checks["electron_number_mean_nm"][lo:hi] = mean
        checks["electron_number_variance_nm2"][lo:hi] = variance
        checks["analytic_expected_variance_nm2"][lo:hi] = widths[lo:hi]**2+second_r[lo:hi]/4
        checks["number_reflection_max_error_nm_inverse"][lo:hi] = np.max(np.abs(number-number[:, ::-1]), axis=-1)
        checks["number_within_display_window"][lo:hi] = trapezoid(number[:, in_view_full], z_full[in_view_full])
        checks["gaussian_norm"][lo:hi] = gaussian_norm
        checks["gaussian_variance_nm2"][lo:hi] = gaussian_variance
        checks["convolution_mass_identity_error"][lo:hi] = mass-2*source_norm[lo:hi]*gaussian_norm
        checks["minimum_raw_number_density_nm_inverse"][lo:hi] = number.min(axis=-1)
    checks["number_integral_max_error_from_two"] = float(np.max(np.abs(checks["electron_number_integral"]-2)))
    variance_error = checks["electron_number_variance_nm2"]-checks["analytic_expected_variance_nm2"]
    checks["analytic_variance_max_abs_error_nm2"] = float(np.max(np.abs(variance_error)))
    checks["analytic_variance_max_relative_error"] = float(np.max(np.abs(variance_error)/
                                                                checks["analytic_expected_variance_nm2"]))
    checks["full_convolution_spacing_nm"] = dy
    checks["full_convolution_extent_nm"] = float(z_full[-1])
    checks["full_convolution_point_count"] = int(output_count)
    checks["nfft"] = int(nfft)
    checks["display_spacing_nm"] = display_spacing_nm
    checks["number_display_raw_stride"] = stride_z
    checks["relative_display_raw_stride"] = stride_r
    checks["view_half_width_nm"] = view_nm
    checks["gaussian_truncation_at_least_standard_deviations"] = 9
    checks["origin_quadrature"] = "One centre sample; dy=dr/2; only outer signed endpoints have half weights."
    checks["density_processing"] = "No renormalization, clipping, smoothing, or time-dependent rescaling."
    if checks["number_integral_max_error_from_two"] > 5e-7:
        raise ValueError("Full electron-number integral differs from two")
    if checks["analytic_variance_max_relative_error"] > 2e-7:
        raise ValueError("Full number-density variance fails the analytic COM+relative identity")
    if np.max(checks["number_reflection_max_error_nm_inverse"]) > 2e-12:
        raise ValueError("Number-density reflection symmetry fails")
    if np.min(checks["minimum_raw_number_density_nm_inverse"]) < -1e-12:
        raise ValueError("Negative number density exceeds FFT roundoff")
    checks["status"] = "passed full-domain number, symmetry, and moment checks"
    return {"z_nm": z_display, "number_density_nm_inverse": compact_n,
            "r_abs_nm": r_display, "relative_abs_density_nm_inverse": relative_density[:, indices_r],
            "ordered_mean_left_nm": -mean_r/2, "ordered_mean_right_nm": mean_r/2,
            "checks": checks}


def check_record_consistency(info, times, panel_data):
    records = info.get("records")
    if not isinstance(records, list) or len(records) != len(times):
        raise ValueError("Source records must contain every actual stored time")
    maximum = {"norm": 0., "mean_abs_r_nm": 0., "std_abs_r_nm": 0.}
    for idx, record in enumerate(records):
        if not np.isclose(float(record["time_fs"]), times[idx], atol=1e-8, rtol=0):
            raise ValueError("Source record times disagree with NPZ")
        for p in PANELS:
            row = record["panels"][p]
            for field, computed in (("norm", panel_data[p]["checks"]["relative_norm"][idx]),
                                    ("mean_abs_r_nm", panel_data[p]["checks"]["mean_abs_r_nm"][idx]),
                                    ("std_abs_r_nm", panel_data[p]["checks"]["std_abs_r_nm"][idx])):
                difference = abs(float(row[field])-float(computed))
                maximum[field] = max(maximum[field], difference)
    if maximum["norm"] > 1e-7 or max(maximum["mean_abs_r_nm"], maximum["std_abs_r_nm"]) > 2e-6:
        raise ValueError(f"Recomputed relative moments disagree with source records: {maximum}")
    return maximum


def reference_potential(r_nm, g_eV, parameters):
    r = np.asarray(r_nm)
    coulomb = parameters["C0_eV_nm"]*np.exp(-REFERENCE_KAPPA_NM_INVERSE*np.abs(r))/\
              np.sqrt(r*r+REFERENCE_SOFTENING_NM**2)
    return coulomb-2*g_eV*g_eV/REFERENCE_DELTA_EV*np.cos(parameters["q_nm_inverse"]*r)


def configure_matplotlib():
    import matplotlib
    from matplotlib import font_manager
    matplotlib.use("Agg")
    # Use the shared publication style, retaining the approved Fig. 3 sizes.
    import importlib.util
    style_path = REPOSITORY / "code/common/aps_figure_style.py"
    spec = importlib.util.spec_from_file_location("aps_figure_style", style_path)
    style_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(style_module)
    matplotlib.rcParams.update(style_module.style(11.5))
    available = {font.name for font in font_manager.fontManager.ttflist}
    sans = next((name for name in ("Arial", "Liberation Sans", "DejaVu Sans")
                 if name in available), "DejaVu Sans")
    matplotlib.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": [sans, "Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "custom", "mathtext.rm": sans,
        "mathtext.it": f"{sans}:italic", "mathtext.bf": f"{sans}:bold",
        "font.size": 11.5, "axes.labelsize": 13, "axes.titlesize": 15,
        "xtick.labelsize": 11.5, "ytick.labelsize": 11.5, "legend.fontsize": 10.5,
        "axes.linewidth": .8, "lines.linewidth": .85, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": False, "ytick.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "figure.facecolor": "white", "savefig.facecolor": "white", "axes.labelpad": 3,
        "path.simplify": False,
        "lines.markersize": 6., "xtick.major.size": 3.5, "ytick.major.size": 3.5,
        "xtick.major.width": .8, "ytick.major.width": .8,
        "xtick.major.pad": 3.5, "ytick.major.pad": 3.5,
        "image.interpolation": "auto", "svg.fonttype": "path",
    })


def panel_letter(ax, letter, x=-.22, y=1.025):
    ax.text(x, y, letter, transform=ax.transAxes, fontweight="bold",
            fontsize=22, ha="left", va="bottom", clip_on=False)


def draw_potential(ax, parameters):
    r = np.r_[0., np.geomspace(.001, 2., 81), np.linspace(2., 800., 3991)[1:]]
    curves = ((0., RED, "-.", "g=0.0 eV"), (.05, GRAY, "--", "g=0.05 eV"),
              (.1, BLUE, "-", "g=0.1 eV"))
    for g, color, style, label in curves:
        ax.plot(r, reference_potential(r, g, parameters), color=color, ls=style, lw=1., label=label)
    ax.set(xlim=(0, 800), ylim=(-.29, .32), xlabel=r"$|z_1-z_2|$ (nm)", ylabel=r"$V$ (eV)")
    ax.set_xticks(np.arange(0, 801, 100)); ax.set_yticks([-.2, -.1, 0, .1, .2, .3])
    ax.minorticks_on()
    ax.legend(loc="upper left", bbox_to_anchor=(.035, 1.06), ncol=1, frameon=False,
              handlelength=1.9, borderaxespad=.35, labelspacing=.25)
    for p in PANELS:
        r0 = EXPECTED[p]["r0_nm"]
        g = 0. if p == "b" else .1
        value = float(reference_potential(r0, g, parameters))
        ring = ax.scatter([r0], [value], s=66, facecolors="none", edgecolors=BLUE, lw=.8, zorder=5)
        ring.set_linestyle((0, (2.5, 2)))
        dx, dy = {"b": (0, 12), "c": (8, -5), "d": (4, -14),
                  "e": (-14, 11), "f": (-11, -14), "g": (10, -5)}[p]
        ax.annotate(p, (r0, value), xytext=(dx, dy), textcoords="offset points", color=BLUE,
                    fontsize=15, ha="left", va="center")
    # Same analytic reference kernel and energy convention; this is a true zoom.
    inset = ax.inset_axes([.65, .58, .22, .38])
    zoom_r = np.r_[0., np.geomspace(.001, 2., 81), np.linspace(2., 100., 1001)[1:]]
    for g, color, style, _ in curves:
        inset.plot(zoom_r, reference_potential(zoom_r, g, parameters), color=color, ls=style, lw=.75)
    inset.set(xlim=(0, 100), ylim=(-.23, .32))
    inset.set_xticks([0, 50, 100]); inset.set_yticks([-.2, 0, .2])
    inset.minorticks_on()
    inset.tick_params(labelsize=8.5, pad=1.5, length=2.5)
    panel_letter(ax, "a", x=-.095)


def draw_ridges(ax, panel, times, data, letter_x=-.22):
    z = data["z_nm"]
    number = data["number_density_nm_inverse"]
    gain = RIDGE_GAIN_PS_NM[panel]
    indices = np.arange(0, 101, 2)
    for idx in indices:
        ax.plot(z, times[idx]/1000+gain*number[idx], color=BLUE, lw=.75, alpha=1.)
    # These are permutation-invariant ordered positions, not electron labels.
    for key in ("ordered_mean_left_nm", "ordered_mean_right_nm"):
        ax.plot(data[key], times/1000, color=RED, lw=.85, ls="--", alpha=.3, zorder=55)
    # These unlabelled symbols are illustrative annotations, placed to match
    # the original figure. They do not encode a density or a measured moment.
    symbol_x, symbol_y = {
        "b": (.26, .15), "c": (.27, .105), "d": (.26, .20),
        "e": (.28, .39), "f": (.32, .48), "g": (.34, .43),
    }[panel]
    for x_fraction in (symbol_x, 1-symbol_x):
        ax.text(x_fraction, symbol_y, r"$e^-$", transform=ax.transAxes,
                color="black", fontsize=25.5, math_fontfamily="stix",
                ha="center", va="center", zorder=60)
    ridge_upper = max(float(times[idx]/1000+gain*np.max(number[idx])) for idx in indices)
    ax.set(xlim=(-1.1*VIEW_NM[panel], 1.1*VIEW_NM[panel]), ylim=(-.15, ridge_upper+.18),
           xlabel=r"$z$ (nm)", ylabel="Time (ps)")
    ax.set_xticks([-100, 0, 100] if VIEW_NM[panel] == 150 else [-500, 0, 500])
    ax.set_yticks([0, 3, 6, 9])
    ax.minorticks_on()
    ax.set_title(TITLES[panel], pad=7, fontweight="normal")
    panel_letter(ax, panel, x=letter_x)
    return {"selected_raw_time_indices": indices, "selected_times_fs": times[indices],
            "density_gain_ps_nm": gain, "raw_notebook_amp": ORIGINAL_RIDGE_SETTINGS[panel][0],
            "raw_notebook_ttrans": ORIGINAL_RIDGE_SETTINGS[panel][1],
            "density_ordinate_definition": "t_ps + A_ps_nm*n_nm_inverse; A fixed for every time in a panel",
            "display_z_spacing_nm": DISPLAY_SPACING_NM,
            "time_tick_baselines_ps": [0, 3, 6, 9],
            "ordered_position_curves": "<z_<>=-<|z1-z2|>/2; <z_>>=+<|z1-z2|>/2; COM mean zero",
            "electron_text": "Illustrative unlabelled e^- symbols at fixed axes-fraction positions matching the supplied original figure",
            "ylim_ps": list(ax.get_ylim()), "view_z_nm": list(ax.get_xlim())}


def figure_qa(fig):
    from matplotlib.text import Text
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    canvas = fig.bbox
    ignored = set()
    for ax in fig.axes:
        for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            for tick in list(axis.get_major_ticks())+list(axis.get_minor_ticks()):
                if tick.get_loc() < min(lim)-1e-10 or tick.get_loc() > max(lim)+1e-10:
                    ignored.update((tick.label1, tick.label2))
    texts = []
    outside = []
    for artist in fig.findobj(match=Text):
        if not artist.get_visible() or not artist.get_text().strip() or artist in ignored:
            continue
        box = artist.get_window_extent(renderer)
        texts.append((artist.get_text(), artist.get_fontsize()))
        if box.x0 < canvas.x0-1 or box.y0 < canvas.y0-1 or box.x1 > canvas.x1+1 or box.y1 > canvas.y1+1:
            outside.append({"text": artist.get_text(), "bounds_px": list(box.bounds)})
    if outside:
        raise ValueError(f"Figure text lies outside its fixed canvas: {outside}")
    from matplotlib import font_manager
    return {"canvas_inches": list(fig.get_size_inches()),
            "canvas_cm": list(fig.get_size_inches()*2.54),
            "minimum_visible_text_fontsize_pt": min(size for _, size in texts),
            "visible_text_count": len(texts), "text_inside_fixed_canvas": True,
            "sans_font_selected": font_manager.findfont(font_manager.FontProperties(family=["sans-serif"])),
            "save_bbox": "fixed canvas; no bbox_inches='tight'", "pdf_fonts": "embedded TrueType (type 42)"}


def build_main_figure(parameters, times, panels):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(18/2.54, 24/2.54))
    grid = fig.add_gridspec(4, 2, left=.12, right=.97, bottom=.065, top=.955,
                            height_ratios=[.90, 1, 1, 1], hspace=.57, wspace=.36)
    draw_potential(fig.add_subplot(grid[0, :]), parameters)
    plot_metadata = {}
    for k, panel in enumerate(PANELS):
        ax = fig.add_subplot(grid[1+k//2, k % 2])
        plot_metadata[panel] = draw_ridges(ax, panel, times, panels[panel])
    return fig, plot_metadata


def build_single_panel(panel, times, data):
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(9/2.54, 6.9/2.54))
    ax = fig.add_axes([.20, .19, .76, .66])
    plot_metadata = draw_ridges(ax, panel, times, data, letter_x=-.20)
    return fig, plot_metadata


def output_figure_paths(figures_dir):
    stems = ["Fig3_triplet_all_panels_APS"]+[f"Fig3_triplet_panel_{p}_APS" for p in PANELS]
    return [figures_dir/f"{stem}.{extension}" for stem in stems for extension in ("pdf", "png", "svg")]


def plot_and_export(figures_dir, parameters, times, panels, dpi):
    configure_matplotlib()
    import matplotlib.pyplot as plt
    results = {}
    fig, main_meta = build_main_figure(parameters, times, panels)
    figures = [("Fig3_triplet_all_panels_APS", fig, main_meta)]
    for p in PANELS:
        fig, meta = build_single_panel(p, times, panels[p])
        figures.append((f"Fig3_triplet_panel_{p}_APS", fig, {p: meta}))
    try:
        for stem, fig, meta in figures:
            qa = figure_qa(fig)
            exported = {}
            for extension in ("pdf", "png", "svg"):
                path = figures_dir/f"{stem}.{extension}"
                fig.savefig(path, dpi=dpi, facecolor="white")
                exported[extension] = {"path": str(path.absolute()), "sha256": sha256(path),
                                       "bytes": path.stat().st_size}
            results[stem] = {"qa": qa, "panels": meta, "files": exported}
    finally:
        for _, fig, _ in figures:
            plt.close(fig)
    return results


def caption(parameters):
    return (
        "Figure 3. Effective-model evolution of two fully spin-polarized electrons with an odd relative orbital. "
        "(a) Reference relative-coordinate potential V(r)=C0 exp(-kappa*r)/sqrt(r^2+s^2) "
        "-2g^2/delta0 cos(q_L r), for g=0, 0.05, and 0.10 eV. The reference kernel has "
        "kappa=0.1 nm^-1 and s=0.02 nm; the inset is a zoom of exactly the same curves. "
        "Circles b--g mark initial separations: b is on the g=0 curve, c--g on the g=0.10 eV curve. "
        "These reference markers indicate initial positions. Panels b--g use initial separations "
        "30, 30, 155, 300, 460, and 600 nm; Gaussian amplitude widths 10, 10, 10, 10, 20, and 20 nm; "
        "screening kappa=0.1 nm^-1 in every panel; and softening "
        "s=0.1, 0.1, 0.01, 0.02, 0.02, and 0.02 nm, respectively. "
        "The coupling is zero in b and 0.10 eV in c--g. Panels c/g start near potential minima, "
        "e near a potential maximum, and d/f near potential zero crossings. The retained original "
        "headings identify these potential regions; the instantaneous relative force is -dV/dr. "
        "(b--g) Blue ridges show the total electron number density n(z,t)=rho_1(z,t)+rho_2(z,t), "
        "whose full spatial integral is two, in the comoving frame. Both normalized labelled marginals equal n/2. "
        "The red dashed curves show the mean ordered positions <z_<>=-<|z1-z2|>/2 and "
        "<z_>>=+<|z1-z2|>/2, rather than trajectories of labelled electrons. "
        "The unindexed e^- symbols represent the two electrons. The 51 blue sections use actual times "
        "0, 182, ..., 9100 fs. Vertical ridge heights retain the original fixed graphical gains, "
        "A_b=13.65, A_c=4.55, A_d=4.095, and A_e=A_f=A_g=10.92 ps nm, "
        "using ordinate t[ps]+A*n[nm^-1]; densities are not normalized at each time. "
        "The displayed z and r samples use a fixed raw-grid stride to 0.5 nm, without interpolation or smoothing. "
        f"The declared common parameters are delta0=0.10 eV, q_L={parameters['q_nm_inverse']:.8g} nm^-1, "
        f"D={parameters['D_eV_nm2']:.8g} eV nm^2, and C0={parameters['C0_eV_nm']:.8g} eV nm. "
        "The effective COM Gaussian is propagated analytically and convolved with the computed relative density. "
        "These marginals are not inferred from an explicit electron--photon calculation."
    )


def self_test(plot_test=False):
    # A normalized odd density gives a known relative second moment 3*sigma_r^2.
    r = np.arange(0, 40.0001, .125); times = np.array([0., 91., 910.])
    sr = 3.; sz = 2.; d = .02; hbar = .6582
    odd = np.sqrt(2/np.pi)*r*r/sr**3*np.exp(-r*r/(2*sr**2))
    density = np.repeat(odd[None, :], len(times), axis=0)
    data = reconstruct_panel(r, times, density, sz, d, hbar, 20.)
    expected = com_sigma(times, sz, d, hbar)**2+3*sr**2/4
    if not np.allclose(data["checks"]["electron_number_variance_nm2"], expected, rtol=1e-12, atol=1e-10):
        raise AssertionError("Odd-density analytic variance test failed")
    # Also test a nonzero half-axis origin to detect accidental centre duplication.
    half = np.sqrt(2/np.pi)/sr*np.exp(-r*r/(2*sr**2))
    auxiliary = reconstruct_panel(r, times[:1], half[None, :], sz, d, hbar, 20.)
    variance = sz*sz+sr*sr/4
    exact = 2*np.exp(-auxiliary["z_nm"]**2/(2*variance))/np.sqrt(2*np.pi*variance)
    error = float(np.max(np.abs(auxiliary["number_density_nm_inverse"][0]-exact)))
    if error > 2e-12:
        raise AssertionError("Nonzero-origin analytic convolution test failed")
    result = {"status": "passed", "number_integral_max_error": data["checks"]["number_integral_max_error_from_two"],
              "analytic_variance_max_relative_error": data["checks"]["analytic_variance_max_relative_error"],
              "nonzero_origin_density_max_error_nm_inverse": error,
              "actual_data_recomputed": False, "output_files_written": False}
    if plot_test:
        configure_matplotlib()
        import matplotlib.pyplot as plt
        tplot = np.arange(101)*91.
        test_panels = {}
        for p in PANELS:
            # Synthetic canvas test only; these arrays are never exported as scientific figures.
            z = np.arange(-VIEW_NM[p], VIEW_NM[p]+.25, .5)
            s = 7. if p in ("b", "c", "d") else 14.
            location = EXPECTED[p]["r0_nm"]/2
            n = (np.exp(-(z-location)**2/(2*s*s))+np.exp(-(z+location)**2/(2*s*s)))/(np.sqrt(2*np.pi)*s)
            test_panels[p] = {"z_nm": z, "number_density_nm_inverse": np.repeat(n[None, :], 101, axis=0),
                              "ordered_mean_left_nm": np.full(101, -location),
                              "ordered_mean_right_nm": np.full(101, location)}
        parameters = {"q_nm_inverse": .01013539, "C0_eV_nm": .735}
        fig, _ = build_main_figure(parameters, tplot, test_panels)
        try:
            result["main_figure_canvas"] = figure_qa(fig)
        finally:
            plt.close(fig)
        single_checks = {}
        for p in PANELS:
            fig, _ = build_single_panel(p, tplot, test_panels[p])
            try:
                single_checks[p] = figure_qa(fig)
            finally:
                plt.close(fig)
        result["single_panel_canvases"] = single_checks
    return result



def plot_compact(input_path, metadata_path, figures_dir, dpi, overwrite=False):
    """Redraw the final figure from archived compact arrays, without propagation."""
    info = json.loads(metadata_path.read_text(encoding="utf-8"))
    declared = info.get("compact_npz", {}).get("sha256")
    digest_before = sha256(input_path)
    if declared and declared != digest_before:
        raise ValueError("Compact array hash disagrees with its metadata")
    parameters = info["parameters"]
    for name in PANELS:
        for key, expected in EXPECTED[name].items():
            if not np.isclose(parameters["panel_config"][name][key], expected, rtol=1e-12, atol=1e-12):
                raise ValueError(f"Panel {name}: unexpected {key}")
    if not np.isclose(parameters["delta0_eV"], REFERENCE_DELTA_EV):
        raise ValueError("Unexpected detuning")
    destinations = [figures_dir/f"Fig3_triplet_all_panels_APS.{ext}" for ext in ("png", "pdf", "svg")]
    manifest_path = figures_dir/"Fig3_triplet_all_panels_APS_metadata.json"
    if not overwrite and any(path.exists() for path in destinations+[manifest_path]):
        raise FileExistsError("Choose a new figure directory or pass --overwrite")
    if input_path in destinations+[manifest_path] or metadata_path in destinations+[manifest_path]:
        raise ValueError("Outputs must not overwrite source data or metadata")
    figures_dir.mkdir(parents=True, exist_ok=True)
    with np.load(input_path, allow_pickle=False) as data:
        times = data["times_fs"]
        if tuple(data["panel_names"].tolist()) != PANELS or times.shape != (101,) or not np.allclose(times, np.arange(101)*91.):
            raise ValueError("Unexpected panel order or time samples")
        panels = {name: {
            "z_nm": data[f"z_{name}_nm"],
            "number_density_nm_inverse": data[f"number_density_{name}_nm_inverse"],
            "ordered_mean_left_nm": data[f"ordered_mean_left_{name}_nm"],
            "ordered_mean_right_nm": data[f"ordered_mean_right_{name}_nm"],
        } for name in PANELS}
        for name, panel in panels.items():
            if panel["number_density_nm_inverse"].shape != (101, len(panel["z_nm"])):
                raise ValueError(f"Panel {name}: unexpected compact density shape")
            if any(not np.isfinite(values).all() for values in panel.values()):
                raise ValueError(f"Panel {name}: nonfinite compact data")
        configure_matplotlib()
        figure, panel_meta = build_main_figure(parameters, times, panels)
        try:
            qa = figure_qa(figure)
            for path in destinations:
                figure.savefig(path, dpi=dpi, facecolor="white")
        finally:
            import matplotlib.pyplot as plt
            plt.close(figure)
    if sha256(input_path) != digest_before:
        raise AssertionError("Source data changed")
    metadata = {
        "source": {"input_npz": str(input_path), "input_npz_sha256": digest_before,
                   "input_json_sha256": sha256(metadata_path),
                   "plotting_source_sha256": sha256(__file__)},
        "parameters": parameters, "panels": panel_meta, "qa": qa,
        "new_propagation_performed": False,
        "display_processing": "Saved compact arrays drawn directly, no renormalization, smoothing or interpolation.",
        "files": {path.name: {"sha256": sha256(path)} for path in destinations},
    }
    manifest_path.write_text(json.dumps(serializable(metadata), indent=2)+"\n", encoding="utf-8")
    print(json.dumps({"status": "completed", "input_format": "saved compact arrays", "output": str(figures_dir)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT/"fig3_triplet_all_dx0125.npz")
    parser.add_argument("--metadata", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--figures-dir", type=Path, default=ROOT)
    parser.add_argument("--png-dpi", type=int, default=600)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--plot-self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test or args.plot_self_test:
        print(json.dumps(serializable(self_test(args.plot_self_test)), indent=2))
        return
    input_path = args.input.absolute()
    metadata_path = (args.metadata or input_path.with_suffix(".json")).absolute()
    info = json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(input_path, allow_pickle=False) as archive:
        compact_input = "number_density_b_nm_inverse" in archive.files
    if compact_input:
        if args.no_figures:
            raise ValueError("Compact input already contains display marginals; omit --no-figures")
        plot_compact(input_path, metadata_path, args.figures_dir.absolute(), args.png_dpi, args.overwrite)
        return
    parameters = source_parameters(info)
    source_hash = sha256(input_path)
    declared_hash = info.get("npz_sha256", info.get("output_npz_sha256"))
    if declared_hash and declared_hash != source_hash:
        raise ValueError("The input NPZ hash disagrees with the source metadata")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    out_npz = args.output_dir/f"{input_path.stem}_marginals.npz"
    out_json = args.output_dir/f"{input_path.stem}_marginals.json"
    figure_json = args.figures_dir/"Fig3_triplet_all_panels_APS_metadata.json"
    protected = [out_npz, out_json]+([] if args.no_figures else [figure_json]+output_figure_paths(args.figures_dir))
    if any(p.absolute() == input_path or p.absolute() == metadata_path for p in protected):
        raise ValueError("Output paths must not overwrite the source data")
    existing = [str(p) for p in protected if p.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(f"Output already exists; --overwrite is required: {existing}")
    with np.load(input_path, allow_pickle=False) as archive:
        r = np.asarray(archive["r_abs_nm"], dtype=float)
        times = np.asarray(archive["times_fs"], dtype=float)
        names = tuple(archive["panel_names"].tolist())
        density = np.asarray(archive["relative_abs_density"], dtype=float)
    validate_source(r, times, density, names, parameters)
    panels = {}
    compact = {"times_fs": times, "panel_names": np.asarray(PANELS)}
    for index, p in enumerate(PANELS):
        panels[p] = reconstruct_panel(r, times, density[index],
                                      parameters["panel_config"][p]["com_probability_sigma_nm"],
                                      parameters["D_eV_nm2"], parameters["hbar_eV_fs"], VIEW_NM[p])
        for source_key, output_key in (
            ("z_nm", f"z_{p}_nm"), ("number_density_nm_inverse", f"number_density_{p}_nm_inverse"),
            ("r_abs_nm", f"r_abs_{p}_nm"), ("relative_abs_density_nm_inverse", f"relative_abs_density_{p}_nm_inverse"),
            ("ordered_mean_left_nm", f"ordered_mean_left_{p}_nm"),
            ("ordered_mean_right_nm", f"ordered_mean_right_{p}_nm")):
            compact[output_key] = panels[p][source_key]
        print(f"Panel {p}: full n integral error {panels[p]['checks']['number_integral_max_error_from_two']:.3g}; "
              f"variance relative error {panels[p]['checks']['analytic_variance_max_relative_error']:.3g}", flush=True)
    record_checks = check_record_consistency(info, times, panels)
    del density
    np.savez_compressed(out_npz, **compact)
    metadata = {
        "source": {"input_npz": str(input_path), "input_npz_sha256": source_hash,
                   "input_json": str(metadata_path), "input_json_sha256": sha256(metadata_path),
                   "plotting_source": str(Path(__file__).absolute()), "plotting_source_sha256": sha256(__file__)},
        "model": "Separable effective electron model in the fully polarized triplet odd relative-orbital sector",
        "number_density_definition": "n(z,t)=integral_0^infinity P_abs(r,t)[p_Z(z-r/2,t)+p_Z(z+r/2,t)]dr; integral n dz=2",
        "labelled_marginals": "rho_1=rho_2=n/2; there are no distinguishable-electron trajectories",
        "com_preparation": "sigma_r=dz_nm/sqrt(2); sigma_Z0=sigma_r/2; zero mean COM momentum",
        "ordered_positions": "z_< = Z-|r|/2, z_> = Z+|r|/2; their means are +/-<|r|>/2 for mean Z=0",
        "parameters": parameters, "numerical_checks": {p: panels[p]["checks"] for p in PANELS},
        "source_record_consistency_max_abs_difference": record_checks,
        "compact_npz": {"path": str(out_npz.absolute()), "sha256": sha256(out_npz), "bytes": out_npz.stat().st_size,
                        "display_spacing_nm": DISPLAY_SPACING_NM,
                        "relative_display_windows_nm": {p: [0, 2*VIEW_NM[p]] for p in PANELS},
                        "full_convolution_arrays_saved": False,
                        "warning": "Compact display arrays are cropped raw samples; full normalization/moment checks use the full fine-grid convolution."},
        "potential_reference": {"kappa_nm_inverse": REFERENCE_KAPPA_NM_INVERSE,
                                "softening_nm": REFERENCE_SOFTENING_NM,
                                "delta0_eV": REFERENCE_DELTA_EV,
                                "couplings_eV": [0, .05, .1],
                                "same_main_and_inset_kernel": True,
                                "energy_convention": "-2g^2/delta0*cos(q_L*r); spatially constant light shift omitted",
                                "marker_definition": "Initial separations only; b on g=0, c--g on g=.1 reference curve"},
        "caption_draft": caption(parameters), "new_propagation_performed": False,
    }
    if not args.no_figures:
        metadata["figures"] = plot_and_export(args.figures_dir, parameters, times, panels, args.png_dpi)
        figure_json.write_text(json.dumps(serializable(metadata), indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    out_json.write_text(json.dumps(serializable(metadata), indent=2, ensure_ascii=False)+"\n", encoding="utf-8")
    print(json.dumps({"compact_npz": str(out_npz.absolute()), "metadata_json": str(out_json.absolute()),
                      "figure_metadata_json": None if args.no_figures else str(figure_json.absolute()),
                      "status": "completed"}, indent=2))


if __name__ == "__main__":
    main()
