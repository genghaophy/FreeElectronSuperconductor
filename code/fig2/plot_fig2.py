"""Export final revised Fig. 2 from its saved potential and labeled geometry.

The potential is never recomputed or transposed inconsistently: both the
heatmap and zero contour receive V_pair.T. The schematic geometry comes from
the final manuscript export, including the momentum labels added on revision.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Rectangle, Ellipse, Polygon

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
WIDTH_CM, HEIGHT_CM = 13.697384777321782, 5.896877777777778
W, H = 6260, 2695


def font_family(preferred):
    """Use the manuscript font when installed, with an open fallback."""
    try:
        font_manager.findfont(preferred, fallback_to_default=False)
        return preferred
    except ValueError:
        return 'STIXGeneral' if preferred == 'Times New Roman' else 'DejaVu Sans'


def schematic(fig, geometry):
    ax = fig.add_axes((0, 0, 1, 1), label='schematic')
    ax.set(xlim=(0, W), ylim=(H, 0)); ax.set_axis_off()
    scale = geometry['source_to_css_px'] * .75
    styles = {'solid': '-', 'dashed': '--', 'dotted': ':'}
    for item in geometry['objects']:
        kind = item['type']
        if kind == 'text':
            family = font_family(item['font'])
            options = dict(fontfamily=family, fontsize=item['fontSize']*scale,
                           fontweight='bold' if item['bold'] else 'normal',
                           fontstyle='italic' if item['italic'] else 'normal')
            if item['rotation']:
                ax.text(item['x']+item['w']/2, item['y']+item['h']/2, item['txt'],
                        ha='center', va='center', rotation=-item['rotation'], **options)
            else:
                ax.text(item['x'], item['y'], item['txt'], ha=item.get('alignment', 'left'),
                        va='top', **options)
        elif kind in ('rect', 'ellipse'):
            edge = item.get('lineFill', 'none')
            options = dict(facecolor=item['fill'], edgecolor=edge,
                           linewidth=item.get('lineWidth', 0)*scale,
                           linestyle=styles.get(item.get('lineStyle', 'solid'), '-'))
            if kind == 'rect':
                patch = Rectangle((item['x'], item['y']), item['w'], item['h'], **options)
            else:
                patch = Ellipse((item['x']+item['w']/2, item['y']+item['h']/2),
                                item['w'], item['h'], **options)
            ax.add_patch(patch)
        elif kind == 'path':
            fill = item['fill']
            if isinstance(fill, dict):
                # Only a transition-arrow color gradient is simplified in this
                # portable vector exporter. The native exporter retains it.
                fill = '#c5d8ef'
            points = np.asarray(item['points'])
            if item['close']:
                ax.add_patch(Polygon(points, closed=True, facecolor=fill,
                                     edgecolor=item['lineFill'], linewidth=item['lineWidth']*scale))
            else:
                ax.plot(points[:, 0], points[:, 1], color=item['lineFill'],
                        linewidth=item['lineWidth']*scale,
                        linestyle=styles[item['lineStyle']])
    return ax


def bounds(x0, y0, x1, y1, offset=0, canvas=(W,H)):
    width, height = canvas
    return [(offset+x0)/width, 1-y1/height, (x1-x0)/width, (y1-y0)/height]


def potential_panel(fig, source, standalone=False):
    with np.load(source, allow_pickle=False) as arrays:
        x, g, v = (arrays[key].copy() for key in ('hvqL', 'g_abs_range', 'V_pair'))
    assert v.shape == (len(x), len(g)) and np.isfinite(v).all()
    assert np.all(np.diff(x)>0) and np.all(np.diff(g)>0)
    canvas, offset = ((3590,H), 0) if standalone else ((W,H), 2670)
    ax = fig.add_axes(bounds(782,453,2841,2081,offset,canvas))
    cax = fig.add_axes(bounds(2872,453,2975,2081,offset,canvas))
    values = v.T
    norm = TwoSlopeNorm(vmin=float(values.min()), vcenter=0, vmax=float(values.max()))
    mesh = ax.pcolormesh(x,g,values,cmap='RdBu',norm=norm,shading='nearest',rasterized=True)
    contour = ax.contour(x,g,values,levels=[0],colors='black',linewidths=.4,linestyles='--')
    ax.clabel(contour,fmt={0:'0 eV'},fontsize=8.06,inline=True,inline_spacing=3,
              manual=[(1.10,.125)])
    ax.set(xlim=(x[0],x[-1]),ylim=(g[0],g[-1]))
    ax.set_xticks([1,1.05,1.10,1.15,1.20,1.25],labels=['1.00','1.05','1.10','1.15','1.20','1.25'])
    ax.set_yticks([.05,.1,.15,.2],labels=['0.05','0.10','0.15','0.20'])
    ax.set_xlabel(r'Energy recoil $E_{q_L}$ (eV)',labelpad=3.2)
    ax.set_ylabel(r'E-ph coupling strength $|g|$ (eV)',labelpad=3.1)
    ax.text(.43,.40,'Repulsion regime',transform=ax.transAxes,ha='center',fontsize=8.06)
    ax.text(.96,.91,'Attraction regime',transform=ax.transAxes,ha='right',fontsize=8.06)
    bar = fig.colorbar(mesh,cax=cax)
    bar.set_ticks([-.2,-.1,0,.05]);bar.set_label('Pairing potential (eV)',fontsize=9.1,labelpad=3)
    return {'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'array_shape':list(v.shape),'display_transform':'V_pair.T',
            'range_eV':[float(v.min()),float(v.max())]}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=REPO/'data/pairing_potential_data.npz')
    parser.add_argument('--geometry',type=Path,default=HERE/'diagram_geometry.json')
    parser.add_argument('--output-dir',type=Path,default=REPO/'results/fig2')
    parser.add_argument('--dpi',type=int,default=600)
    args=parser.parse_args()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':font_family('Arial'),'font.size':8.06,
        'axes.labelsize':9.1,'xtick.labelsize':8.06,'ytick.labelsize':8.06,
        'axes.linewidth':.48,'xtick.direction':'in','ytick.direction':'in',
        'xtick.major.size':2,'ytick.major.size':2,'xtick.major.width':.5,'ytick.major.width':.5,
        'mathtext.fontset':'stix','svg.fonttype':'none','pdf.fonttype':42})
    figure=plt.figure(figsize=(WIDTH_CM/2.54,HEIGHT_CM/2.54))
    schematic(figure,json.loads(args.geometry.read_text(encoding='utf-8')))
    metadata=potential_panel(figure,args.input)
    for ext in ('png','pdf','svg'):
        figure.savefig(args.output_dir/f'Fig2.{ext}',dpi=args.dpi,facecolor='white')
    plt.close(figure)
    b=plt.figure(figsize=(WIDTH_CM*3590/W/2.54,HEIGHT_CM/2.54))
    potential_panel(b,args.input,standalone=True)
    b.savefig(args.output_dir/'Fig2b.png',dpi=3590/(WIDTH_CM*3590/W/2.54),facecolor='white')
    plt.close(b)
    metadata.update(geometry_sha256=hashlib.sha256(args.geometry.read_bytes()).hexdigest(),
                    potential_recomputed=False)
    (args.output_dir/'Fig2_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    print(json.dumps(metadata))


if __name__=='__main__':
    main()
