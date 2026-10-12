"""Configurable Matplotlib starting style; not a journal compliance check.

This module preserves data and leaves subplot layout to the caller.
Use a style context so unrelated figures are not changed:

    with mpl.rc_context(style()):
        fig, ax = plt.subplots(figsize=figure_size(8.5, 6.0))
        ax.plot(x, y)
        export(fig, output_stem)

At the final embedded size, inspect glyph heights, marker sizes and layout.
"""
from pathlib import Path
import math


def figure_size(width_cm, height_cm):
    """Return inches without choosing a panel layout or aspect ratio."""
    values = (width_cm, height_cm)
    if any(not math.isfinite(value) or value <= 0 for value in values):
        raise ValueError('Figure width and height must be finite positive cm.')
    return tuple(value / 2.54 for value in values)


def style(font_pt=9.0):
    """A readable starting point, to be adjusted after final-size inspection."""
    if not math.isfinite(font_pt) or font_pt <= 0.5:
        raise ValueError('font_pt must be finite and greater than 0.5.')
    return {
        'font.family': 'DejaVu Sans',
        'font.size': font_pt,
        'mathtext.fontset': 'dejavusans',
        'axes.labelsize': font_pt,
        'axes.titlesize': font_pt,
        'xtick.labelsize': font_pt - 0.5,
        'ytick.labelsize': font_pt - 0.5,
        'legend.fontsize': font_pt - 0.5,
        'legend.frameon': False,
        'axes.linewidth': 0.7,
        'axes.labelpad': 2.0,
        'lines.linewidth': 1.1,
        'lines.markersize': 3.5,
        'xtick.direction': 'in',
        'ytick.direction': 'in',
        'xtick.top': True,
        'ytick.right': True,
        'xtick.major.size': 2.8,
        'ytick.major.size': 2.8,
        'xtick.major.width': 0.7,
        'ytick.major.width': 0.7,
        'xtick.major.pad': 2.0,
        'ytick.major.pad': 2.0,
        'pdf.fonttype': 42,
        'ps.fonttype': 42,
        'svg.fonttype': 'none',
        'image.interpolation': 'none',
        'savefig.bbox': None,
        'savefig.facecolor': 'white',
        'figure.facecolor': 'white',
    }


def export(fig, output_stem, formats=('pdf', 'png'), dpi=600):
    """Export the fixed canvas; inspect decorations for clipping beforehand.

    Does not call tight_layout, constrained_layout, or tight bounding-box crop.
    Files at the requested output paths are replaced, so callers must archive
    an approved baseline when required before choosing an existing stem.
    """
    if not math.isfinite(dpi) or dpi <= 0:
        raise ValueError('dpi must be finite and positive.')
    formats = tuple(formats)
    if not formats or any(fmt not in {'pdf', 'png', 'svg', 'eps'} for fmt in formats):
        raise ValueError('Use a nonempty sequence of pdf, png, svg, or eps.')
    stem = Path(output_stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    outputs = []
    import matplotlib as mpl
    with mpl.rc_context({'savefig.bbox': None}):
        for fmt in formats:
            path = stem.parent / f'{stem.name}.{fmt}'
            fig.savefig(path, format=fmt, dpi=dpi, bbox_inches=None)
            outputs.append(path)
    return outputs
