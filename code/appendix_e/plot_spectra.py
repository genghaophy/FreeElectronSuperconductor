"""Show all archived neighbouring joint eigenpairs, highlighting verified states.

No eigenproblem is rerun. Gray denotes other computed finite-box eigenstates,
not an unbound-state classification. Duplicate search returns are consolidated
only when both their energies and their normalized densities agree.
"""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, ConnectionPatch
from matplotlib.ticker import MaxNLocator
import numpy as np

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
STYLE_PATH = HERE.parent/'common/aps_figure_style.py'
COLORS = ['#0072B2', '#D55E00', '#009E73']
WIDTH_CM, HEIGHT_CM = 16.0, 8.8
CASES = {
    'E1': ('spectral_gap_historical_V4_c_dx00625.json', 80.0, (-1.35, 4.4)),
    'E2': ('static_delta5_dx05_n64.json', 200.0, (-.20, 1.16)),
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_states(source):
    doc = json.loads(source.read_text(encoding='utf-8'))
    box = max(doc['extended_boxes'], key=lambda x: x['length_nm'])
    assert box['length_in_cells'] == 2
    dx = doc['parameters']['actual_dx_nm']
    records = []
    raw_count = 0
    with np.load(source.with_suffix('.npz'), allow_pickle=False) as arrays:
        r = arrays['extended_2cell_r_nm'].copy()
        for search in box['candidate_searches']:
            rank = search['candidate_rank_1_based']
            densities = arrays[f'extended_2cell_candidate_{rank}_densities_nm_inverse']
            for index, state in enumerate(search['states']):
                raw_count += 1
                density = densities[index].copy()
                assert density.shape == r.shape
                assert np.isfinite(density).all() and (density >= 0).all()
                norm = float(density.sum()*dx)
                assert abs(norm-1) < 1e-7
                energy = state['energy_eV']
                selected = rank if index == search['selected_index'] else None
                matches = [rec for rec in records if abs(rec['energy_eV']-energy) < 1e-9]
                if matches:
                    assert len(matches) == 1
                    rec = matches[0]
                    l1 = float(dx*np.abs(rec['density']-density).sum())
                    # This data set has no unresolved near-degenerate distinct
                    # densities. Do not silently merge an ambiguous return.
                    assert l1 < 1e-6, (energy, l1)
                    assert selected is None or rec['selected_rank'] in (None, selected)
                    if selected is not None:
                        rec['selected_rank'] = selected
                    rec['duplicate_returns'].append({'search_rank': rank, 'index': index, 'density_L1_difference': l1})
                else:
                    records.append({'energy_eV': energy, 'density': density,
                                    'selected_rank': selected, 'metrics': state,
                                    'normalization': norm, 'source_search_rank': rank,
                                    'source_index': index, 'duplicate_returns': []})
    records.sort(key=lambda x: x['energy_eV'])
    selected = sorted([s for s in records if s['selected_rank'] is not None], key=lambda x: x['selected_rank'])
    assert [s['selected_rank'] for s in selected] == [1, 2, 3]
    for state in selected:
        assert state['metrics']['asymptotic_energy_test']['status'] == 'outside_enclosures_in_covered_finite_grid_energy_range'
        assert state['metrics']['P_r_below_half_wavelength'] > .99
    return doc, box, r, records, selected, raw_count


def plot_case(name, source, zoom_limit, energy_limits, helper, outdir, pdf_preview=False):
    source = Path(source)
    before_hashes = {str(p): sha(p) for p in [source, source.with_suffix('.npz')]}
    doc, box, r, states, selected, raw_count = load_states(source)
    others = [s for s in states if s['selected_rank'] is None]
    reference = selected[0]['energy_eV']
    relative_levels = [1000*(s['energy_eV']-reference) for s in states]
    assert min(relative_levels) >= energy_limits[0] and max(relative_levels) <= energy_limits[1]
    enclosures = doc['asymptotic_enclosures']
    lo = np.minimum(enclosures['neumann']['energies_eV'], enclosures['upper']['energies_eV'])-enclosures['numerical_guard_eV']
    hi = np.maximum(enclosures['neumann']['energies_eV'], enclosures['upper']['energies_eV'])+enclosures['numerical_guard_eV']
    shown = (1000*(hi-reference) >= energy_limits[0]) & (1000*(lo-reference) <= energy_limits[1])

    style = helper.style(9)
    style.update({'font.family': 'serif', 'font.serif': ['Times New Roman', 'STIXGeneral', 'DejaVu Serif'],
                  'mathtext.fontset': 'stix', 'font.size': 9,
                  'axes.titlesize': 9, 'axes.labelsize': 9,
                  'xtick.labelsize': 8.5, 'ytick.labelsize': 8.5,
                  'legend.fontsize': 8.2, 'axes.labelpad': 3,
                  'axes.spines.top': True, 'axes.spines.right': True,
                  'axes.linewidth': .75, 'xtick.major.pad': 2.5, 'ytick.major.pad': 2.5})
    with matplotlib.rc_context(style):
        fig = plt.figure(figsize=(WIDTH_CM/2.54, HEIGHT_CM/2.54))
        spectrum = fig.add_axes([.095, .19, .335, .70])
        density_ax = fig.add_axes([.595, .19, .38, .70])
        for label, axis in [('(a)', spectrum), ('(b)', density_ax)]:
            axis.text(-.20, 1.07, label, transform=axis.transAxes,
                      ha='left', va='bottom', weight='bold', fontsize=9)
        for low, high in zip(lo[shown], hi[shown]):
            # True enclosure height retained; line thickness is graphical only.
            low, high = 1000*(low-reference), 1000*(high-reference)
            spectrum.fill_between([.08, .42], low, high, color='.46', linewidth=0)
            spectrum.hlines((low+high)/2, .08, .42, color='.42', lw=.85, ls='--')
        for state in others:
            level = 1000*(state['energy_eV']-reference)
            spectrum.hlines(level, .64, .94, color='.68', lw=.85, zorder=2)
        for state, color in zip(selected, COLORS):
            level = 1000*(state['energy_eV']-reference)
            spectrum.hlines(level, .64, .94, color=color, lw=1.45, zorder=3)
            spectrum.text(.985, level, str(state['selected_rank']), color=color, fontsize=9, va='center')
        spectrum.set(xlim=(0, 1.09), ylim=energy_limits,
                     ylabel=r'Energy $E-E_1$ (meV)', title='Relative eigenenergies')
        spectrum.set_xticks([.25, .79], ['Asymptotic\nbands', 'Joint\neigenstates'])
        spectrum.tick_params(axis='x', length=0, top=False, pad=5)
        if name == 'E1':
            spectrum.set_yticks([-1, 0, 1, 2, 3, 4])
        else:
            spectrum.set_yticks([0, .2, .4, .6, .8, 1.0])

        def draw_densities(axis, xmax):
            mask = r <= xmax
            for state in others:
                axis.plot(np.r_[0, r[mask]], np.r_[0, state['density'][mask]],
                          color='.68', lw=.75, zorder=1)
            for state, color in zip(selected, COLORS):
                axis.plot(np.r_[0, r[mask]], np.r_[0, state['density'][mask]],
                          color=color, lw=1.1, zorder=2)

        draw_densities(density_ax, box['length_nm'])
        global_max = max(float(s['density'].max()) for s in states)
        # The empty upper part holds a zoom without concealing any full-domain
        # curve, including peaks at the outer boundary.
        density_ax.set(xlim=(0, box['length_nm']), ylim=(0, 2.4*global_max),
                       xlabel=r'Absolute relative coordinate $|\zeta|$',
                       ylabel=r'Probability density (nm$^{-1}$)',
                       title='Relative-coordinate distributions')
        period_symbol = r'\lambda' if name == 'E1' else r"\lambda^{\prime}"
        density_ax.set_xticks([0, box['length_nm']/2, box['length_nm']],
                             ['0', f'${period_symbol}$', f'$2{period_symbol}$'])
        full_ticks = MaxNLocator(nbins=4).tick_values(0, 2.4*global_max)
        density_ax.set_yticks(full_ticks[(full_ticks >= 0) & (full_ticks <= 2.4*global_max)])
        handles = [Line2D([], [], color=c, lw=1.1) for c in reversed(COLORS)] + [Line2D([], [], color='.68', lw=.85)]
        density_ax.legend(handles, ['State 3', 'State 2', 'State 1', 'Others'],
                          loc='upper left', frameon=False, handlelength=1.1,
                          handletextpad=.4, labelspacing=.20, borderaxespad=.45)
        inset_bounds = [.39, .46, .49, .30]
        inset = density_ax.inset_axes(inset_bounds)
        draw_densities(inset, zoom_limit)
        local_max = max(float(s['density'][r <= zoom_limit].max()) for s in states)
        inset.set(xlim=(0, zoom_limit), ylim=(0, local_max*1.12), title='Local zoom')
        inset.set_xlabel(r'$|\zeta|$ (nm)', fontsize=8, labelpad=1)
        inset.set_xticks([zoom_limit/4, zoom_limit/2, 3*zoom_limit/4])
        inset.tick_params(labelsize=7.5, length=2, pad=1.5)
        inset.set_title('Local zoom', fontsize=8, pad=2)
        zoom_ticks = MaxNLocator(nbins=2).tick_values(0, local_max*1.12)
        inset.set_yticks(zoom_ticks[(zoom_ticks >= 0) & (zoom_ticks <= local_max*1.12)])
        # Mark the exact data window and join its outer corners to the inset.
        # Draw both connectors behind the densities, as in a standard zoom
        # construction, and retain the original numerical axes in the inset.
        zoom_ymax = float(inset.get_ylim()[1])
        zoom_box = Rectangle((0, 0), zoom_limit, zoom_ymax, fill=False,
                             edgecolor='.40', linewidth=.65,
                             linestyle='-', zorder=3)
        density_ax.add_patch(zoom_box)
        for source_corner, inset_corner in [((0, zoom_ymax), (0, 1)),
                                            ((zoom_limit, 0), (1, 0))]:
            connector = ConnectionPatch(
                xyA=source_corner, coordsA=density_ax.transData,
                xyB=inset_corner, coordsB=inset.transAxes,
                arrowstyle='-', linewidth=.55, color='.50',
                shrinkA=0, shrinkB=0, clip_on=False, zorder=.5)
            density_ax.add_artist(connector)
        # Inset labels extend below the inset but remain above all full-domain
        # probability peaks; this is checked at the actual canvas resolution.
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        visible_text = []
        for text in fig.findobj(match=matplotlib.text.Text):
            if text.get_visible() and text.get_text():
                bounds = text.get_window_extent(renderer)
                assert (bounds.x0 >= fig.bbox.x0-.1 and bounds.y0 >= fig.bbox.y0-.1
                        and bounds.x1 <= fig.bbox.x1+.1 and bounds.y1 <= fig.bbox.y1+.1), text.get_text()
                visible_text.append(text.get_text())
        stem = outdir/f'Appendix_{name}_all_computed_states_APS'
        stem.parent.mkdir(parents=True, exist_ok=True)
        outputs = []
        for ext in ['pdf', 'svg', 'png']:
            dest = stem.with_suffix('.'+ext)
            fig.savefig(dest, dpi=600)
            outputs.append({'path': str(dest), 'sha256': sha(dest)})
        plt.close(fig)
    preview = None
    if pdf_preview:
        import fitz  # Optional PyMuPDF, only for PDF rendering QA.
        with fitz.open(stem.with_suffix('.pdf')) as pdf:
            page = pdf[0]
            assert abs(page.rect.width*2.54/72-WIDTH_CM) < .01
            assert abs(page.rect.height*2.54/72-HEIGHT_CM) < .01
            preview = stem.with_name(stem.name+'_preview').with_suffix('.png')
            page.get_pixmap(matrix=fitz.Matrix(2.5, 2.5), alpha=False).save(preview)
    assert before_hashes == {str(p): sha(p) for p in [source, source.with_suffix('.npz')]}
    manifest = {
        'purpose': 'Compare selected verified relative bound states with the other computed neighbouring eigenstates of the same full Hamiltonian.',
        'case': name, 'sources': before_hashes, 'physical_data_unchanged': True,
        'new_eigensolves': False, 'width_cm': WIDTH_CM, 'height_cm': HEIGHT_CM,
        'source_search_return_count': raw_count, 'unique_computed_states': len(states),
        'colored_selected_states': len(selected), 'gray_other_states': len(others),
        'gray_state_meaning': 'Other computed finite-box eigenstates; neither classified uniformly as extended nor as unbound.',
        'deduplication': 'Energy difference <1e-9 eV and normalized density L1 difference <1e-6; ambiguity causes assertion failure.',
        'complete_spectrum_enumerated': False, 'full_box_length_nm': box['length_nm'],
        'zoom_indicator': {'source_data_bounds': [0, zoom_limit, 0, zoom_ymax],
                           'inset_axes_bounds': inset_bounds,
                           'style': 'thin neutral solid rectangle with two outer corner connector lines; no arrows',
                           'connectors': ['source upper left to inset upper left', 'source lower right to inset lower right'],
                           'connector_zorder': .5},
        'legend_top_to_bottom': ['State 3', 'State 2', 'State 1', 'Others'],
        'main_x_tick_labels': ['0', 'lambda', '2lambda'] if name == 'E1' else ['0', 'lambda_prime', '2lambda_prime'],
        'period_nm': box['length_nm']/2,
        'inset_x_ticks_nm': [zoom_limit/4, zoom_limit/2, 3*zoom_limit/4],
        'main_x_coordinates_nm_unchanged': True,
        'local_zoom_limit_nm': zoom_limit, 'density_transform': 'No rescaling, renormalization, smoothing or interpolation. Same unit-integral densities in main axis and zoom.',
        'energy_reference_eV': reference, 'energy_limits_meV': energy_limits,
        'all_computed_eigenenergies_within_displayed_window': True,
        'state_records': [{k: v for k, v in s.items() if k not in ['density', 'metrics']} | {
            'mean_absolute_separation_nm': s['metrics']['mean_r_nm'],
            'separation_std_nm': s['metrics']['std_r_nm'],
            'first_half_period_probability': s['metrics']['P_r_below_half_wavelength'],
            'finite_box_gap_status': s['metrics']['asymptotic_energy_test']['status'],
        } for s in states],
        'outputs': outputs, 'pdf_preview': str(preview) if preview else None,
        'style_source': str(STYLE_PATH), 'style_sha256': sha(STYLE_PATH),
        'script_sha256': sha(__file__), 'visual_qa': 'pending independent and embedded inspection',
    }
    stem.with_suffix('.manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({'case': name, 'unique_states': len(states), 'gray_states': len(others), 'png': str(stem.with_suffix('.png'))}))
    return manifest



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=REPOSITORY/'results/appendix_e',
                        help='Directory containing completed JSON and matching NPZ pairs')
    parser.add_argument('--e1-input', type=Path, help='Override the completed E1 JSON file')
    parser.add_argument('--e2-input', type=Path, help='Override the completed E2 JSON file')
    parser.add_argument('--case', choices=['E1', 'E2', 'both'], default='both')
    parser.add_argument('--outdir', type=Path, default=REPOSITORY/'figures/appendix_e')
    parser.add_argument('--pdf-preview', action='store_true',
                        help='Also render a PDF preview; requires optional PyMuPDF')
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('aps_style', STYLE_PATH)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    manifests = []
    for name, (filename, zoom_limit, energy_limits) in CASES.items():
        if args.case not in ('both', name):
            continue
        override = args.e1_input if name == 'E1' else args.e2_input
        source = override or args.data_root/filename
        manifests.append(plot_case(name, source.resolve(), zoom_limit, energy_limits,
                                   helper, args.outdir.resolve(), args.pdf_preview))
    args.outdir.mkdir(parents=True, exist_ok=True)
    (args.outdir/'figure_manifest.json').write_text(
        json.dumps(manifests, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
