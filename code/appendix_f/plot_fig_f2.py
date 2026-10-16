"""Plot the verified 2-ps comparison supporting the Appendix F discussion.

This supplementary comparison is not a numbered figure in the current manuscript.

Controls use identical absolute elapsed times. The off case is the exact
photon-vacuum invariant sector of the same full Hamiltonian. Finite and
maintained cases retain the quantum COM, relative coordinate and photon mode.
"""
import argparse
import sys
from pathlib import Path
import hashlib
import json
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
from matplotlib.ticker import MaxNLocator

ROOT = Path(__file__).resolve().parent
WORK = ROOT.parents[1]
OUT = WORK/"results/appendix_f/figures"
from result_io import load_result, OFF_CASE, RESULTS
sys.path.insert(0,str(ROOT.parent/"common"))
from aps_figure_style import style as aps_style
plt.rcParams.update({key:value for key,value in aps_style().items()
                     if key in {"pdf.fonttype","ps.fonttype","svg.fonttype"}})
COLORS = ['#414141', '#d55e00', '#0072b2']
STYLES = ['--', '-', '-.']
LABELS = ['No optical coupling', 'Finite spatial mode', 'Maintained optical coupling']
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'mathtext.fontset':'dejavusans','font.size':9.5,'axes.labelsize':10,
    'axes.titlesize':10,'xtick.labelsize':9,'ytick.labelsize':9,
    'legend.fontsize':9,'axes.linewidth':.8,'lines.linewidth':1.4,
    'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
CMAP = LinearSegmentedColormap.from_list('density_blue',
    ['#ffffff','#dceaf3','#94bfd8','#3483ae','#00517f','#002d4a'])

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def label(ax, letter):
    ax.text(-.19,1.045,letter,transform=ax.transAxes,fontweight='bold',fontsize=12,
            va='bottom',ha='left')

def save(fig, name):
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/(name+'.'+ext),dpi=300,facecolor='white')
    plt.close(fig)

def time_edges(t):
    mid=(t[:-1]+t[1:])/2
    return np.r_[t[0]-(t[1]-t[0])/2,mid,t[-1]+(t[-1]-t[-2])/2]

def density_figure(cases, duration_fs):
    exit_fs = duration_fs+4
    xmax = 400 if duration_fs==2000 else 350
    panels=[]
    row_ranges=[(0,exit_fs), (exit_fs,exit_fs+5000)]
    for j,(begin,end) in enumerate(row_ranges):
        for case in cases:
            mask=(case['time']>=begin)&(case['time']<=end)
            xx=(100 if duration_fs==2000 else 70) if j==0 else xmax
            nr=int(xx)
            panels.append((case,mask,nr,j))
    maximum=max(c['p'][mask,:nr].max() for c,mask,nr,j in panels)
    vmax=np.ceil(maximum/.02)*.02
    fig, axes=plt.subplots(2,3,figsize=(7.4,5.35))
    fig.subplots_adjust(left=.105,right=.855,bottom=.105,top=.855,wspace=.12,hspace=.43)
    crop=[]
    for idx,(case,mask,nr,j) in enumerate(panels):
        i=idx%3; ax=axes[j,i]
        times=case['time'][mask]
        plotted_time=times/1000 if j==0 else (times-exit_fs)/1000
        mesh=ax.pcolormesh(case['edges'][:nr+1],time_edges(plotted_time),
            case['p'][mask,:nr],cmap=CMAP,norm=PowerNorm(.5,vmin=0,vmax=vmax),shading='flat',rasterized=True)
        ax.set_xlim(0,nr); ax.set_ylim(0,exit_fs/1000 if j==0 else 5)
        ax.xaxis.set_major_locator(MaxNLocator(4,integer=True))
        ax.yaxis.set_major_locator(MaxNLocator(4))
        label(ax,'abcdef'[idx])
        if j==0:
            ax.set_title(['No light','Finite near field','Maintained field'][i],pad=13)
        if i==0:
            ax.set_ylabel('Time $t$ (ps)' if j==0 else r'Time after exit $\tau$ (ps)')
        else:
            ax.tick_params(labelleft=False)
        ax.set_xlabel(r'$|\zeta|$ (nm)')
        if j==0 and i==1:
            ax.axhline(duration_fs/1000,color='#c65350',ls='--',lw=1)
        if j==1 and i==1:
            ax.text(.96,.97,'Optical coupling off',ha='right',va='top',
                    transform=ax.transAxes,color='#6f4633',fontsize=8.5)
        outside=case['p'][mask,nr:].sum(axis=1)
        crop.append({'case':case['name'],'row':'in_field' if j==0 else 'after_exit',
                     'display_rmax_nm':nr,'max_probability_outside_display':float(outside.max())})
    cax=fig.add_axes([.88,.13,.018,.70])
    cb=fig.colorbar(mesh,cax=cax)
    cb.ax.tick_params(labelsize=8.5)
    cb.set_ticks([0,.01,.04,.09,.16,.18] if vmax==.18 else [0,vmax/16,vmax/4,vmax*.5625,vmax])
    cb.set_label(r'$P$ (nm$^{-1}$)',labelpad=5)
    fig.text(.48,.98,f'Finite-mode transit time $T={duration_fs/1000:g}$ ps',ha='center',va='top',fontsize=10.5)
    name=f'R1C5_relative_density_T{duration_fs}fs'
    save(fig,name)
    return {'figure':name,'same_color_scale_nm_inverse':[0,float(vmax)],'color_mapping':'square root, same for all six panels',
            'display_crop_checks':crop,'physical_size_in':[7.4,5.35]}

def moment_figure(cases,duration_fs):
    exit_fs=duration_fs+4
    fig,axes=plt.subplots(2,2,figsize=(7.0,5.3))
    fig.subplots_adjust(left=.095,right=.98,bottom=.105,top=.84,wspace=.25,hspace=.62)
    for j,key in enumerate(['mean_abs_r_nm','std_abs_r_nm']):
        for i,case in enumerate(cases):
            time=case['time']; value=case['rec'][key]
            inside=(time>=0)&(time<=exit_fs)
            after=(time>=exit_fs)&(time<=exit_fs+5000)
            axes[0,j].plot(time[inside]/1000,value[inside],color=COLORS[i],ls=STYLES[i],label=LABELS[i])
            axes[1,j].plot((time[after]-exit_fs)/1000,value[after],color=COLORS[i],ls=STYLES[i])
        axes[0,j].set_xlim(0,exit_fs/1000); axes[1,j].set_xlim(0,5)
        axes[0,j].set_xlabel('Time $t$ (ps)'); axes[1,j].set_xlabel(r'Time after exit $\tau$ (ps)')
        axes[0,j].set_ylabel(r'$\langle |\zeta|\rangle$ (nm)' if j==0 else r'$\mathrm{SD}(|\zeta|)$ (nm)')
        axes[1,j].set_ylabel(r'$\langle |\zeta|\rangle$ (nm)' if j==0 else r'$\mathrm{SD}(|\zeta|)$ (nm)')
        axes[0,j].set_title('During passage',pad=12)
        axes[1,j].set_title('After exit',pad=12)
        for r in range(2):
            axes[r,j].xaxis.set_major_locator(MaxNLocator(5));axes[r,j].yaxis.set_major_locator(MaxNLocator(5))
    for ax,l in zip(axes.flat,'abcd'):label(ax,l)
    handles,labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.53,.968),ncol=3,
               frameon=False,columnspacing=1.1,handlelength=2.0,fontsize=9)
    name=f'R1C5_relative_moments_T{duration_fs}fs'
    save(fig,name)
    return {'figure':name,'physical_size_in':[7,5.3]}

def scalar(case,time,key):
    # Linear interpolation of scalar records only, stated explicitly in the
    # tabular metadata. Heatmaps retain all original recorded time samples.
    return float(np.interp(time,case['time'],case['rec'][key]))

def main():
    global OUT
    parser=argparse.ArgumentParser(description="Reproduce final Fig. F2: 2-ps finite mode, no-light and maintained controls")
    parser.add_argument("--data-root",type=Path,action="append",help="Root containing completed per-case JSON and raw densities/view NPZ; repeat if needed")
    parser.add_argument("--output-dir",type=Path,default=OUT)
    parser.add_argument("--audit-only",action="store_true",help="Validate input availability, physical parameters and time coverage without plotting")
    args=parser.parse_args()
    OUT=args.output_dir.resolve()
    roots=args.data_root or [RESULTS]
    names=[OFF_CASE,"Fig3c_finite_T2000fs_ph48","Fig3c_maintained_Tmax_ph48"]
    cases=[load_result(name,roots) for name in names]
    reference=cases[2]["report"]["config"]
    physical_keys=["r0_nm","dz_nm","soft_nm","kappa_nm_inverse","g_eV","delta0_eV",
                   "q_nm_inverse","gamma","beta","krel_nm_inverse","COM_sigma_nm"]
    for case in cases:
        for key in physical_keys:
            if not np.isclose(case["report"]["config"][key],reference[key],rtol=1e-12,atol=1e-14):
                raise ValueError(f"Physical parameter mismatch for {case['name']}: {key}")
        if case["time"][0]>0 or case["time"][-1]<7004-1e-8:
            raise ValueError(f"{case['name']} does not cover the 2-ps passage and 5-ps post-exit interval")
    if [c["report"]["config"]["mode"] for c in cases] != ["off","finite","maintained"]:
        raise ValueError("Expected off, finite and maintained preparations, in that order")
    if float(cases[1]["report"]["config"]["duration_fs"])!=2000:
        raise ValueError("The finite-mode case is not the final 2-ps calculation")
    if args.audit_only:
        print(json.dumps({"status":"inputs_validated","cases":names},indent=2))
        return 0
    OUT.mkdir(parents=True,exist_ok=True)
    figures=[density_figure(cases,2000),moment_figure(cases,2000)]
    table=[]
    for event,time in [("exit",2004.),("5ps_after_exit",7004.)]:
        for case in cases:
            table.append({"duration_fs":2000,"event":event,"absolute_time_fs":time,
                "case":case["name"],"mean_abs_r_nm":scalar(case,time,"mean_abs_r_nm"),
                "std_abs_r_nm":scalar(case,time,"std_abs_r_nm"),
                "separation_speed_nm_ps":1000*scalar(case,time,"mean_abs_r_velocity_nm_fs")})
    with (OUT/"aligned_comparison.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(table[0]));writer.writeheader();writer.writerows(table)
    diagnostics=[]
    for case in cases:
        report=case["report"]; cfg=report["config"]; t=case["time"]; rec=case["rec"]
        mask=(t>=0)&(t<=2004)
        diagnostics.append({"case":case["name"],"max_relative_edge_probability":report["max_relative_edge_probability"],
            "max_relative_edge_probability_during_optical_passage":float(rec["relative_edge_probability"][mask].max()),
            "max_COM_edge_probability_during_optical_passage":float(rec["COM_edge_probability"][mask].max()),
            "max_energy_work_residual_eV":report["max_energy_work_residual_eV"]})
    metadata={"status":"completed_data_plotted; original numerical limits retained","figures":figures,
        "diagnostics":diagnostics,"aligned_scalar_table":table,"data_provenance":[c["provenance"] for c in cases],
        "source_sha256":digest(__file__),
        "scalar_alignment":"Linear interpolation only for scalar records if exact timestamps are absent. Original density samples are retained.",
        "scope":"Prescribed finite spatial single mode and fixed initial pair, without optical loss. Finite and maintained cases remain first-scan results; this release makes no new convergence or formation-probability claim. Controls have no exit event; tau=t-2004 fs is a comparison convention."}
    (OUT/"fig_f2_metadata.json").write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"status":metadata["status"],"figures":figures},indent=2))
    return 0

if __name__=="__main__":
    raise SystemExit(main())
