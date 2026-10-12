"""Matched original Fig3 b-g triplet propagation, corrected effective model.

Every case is an odd longitudinal orbital represented on the positive half-axis.
Sixth-order kinetic energy is compared on two grids; no explicit spin dynamics.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
REPOSITORY=HERE.parents[1]
from model import D,Q,C0,HBAR,GAMMA
from odd_sixth_backend import build_operator,propagate

def run(config, output_dir, overwrite=False):
    stem=config["name"]
    out=Path(output_dir).resolve()
    if not overwrite and any((out/(stem+ext)).exists() for ext in (".npz", ".json")):
        raise FileExistsError("Choose a new output directory or pass --overwrite")
    out.mkdir(parents=True,exist_ok=True)
    start=time.perf_counter()
    count=int(round(config['length_nm']/config['dx_nm']))-1
    dx=config['length_nm']/(count+1)
    r=dx*np.arange(1,count+1)
    r_with_edges=np.concatenate(([0.],r,[config['length_nm']]))
    panels=config['panels']
    potentials=[];initial=[];cell_bounds=[]
    wavelength=2*np.pi/Q
    for panel in panels:
        vc=C0*np.exp(-panel['kappa_nm_inverse']*r)/np.sqrt(r*r+panel['softening_nm']**2)
        potentials.append(vc-2*panel['g_eV']**2/config['delta0_eV']*np.cos(Q*r))
        krel=Q*panel['relative_phase_q_fraction']
        f=np.exp(-(r-panel['r0_nm'])**2/(2*panel['dz_nm']**2)+1j*krel*r)
        reflected=np.exp(-(r+panel['r0_nm'])**2/(2*panel['dz_nm']**2)-1j*krel*r)
        odd=f-reflected
        initial.append(odd/np.sqrt(dx*np.vdot(odd,odd).real))
        cell_index=int(np.floor(panel['r0_nm']/wavelength+.5))
        cell_bounds.append((max(0,(cell_index-.5)*wavelength),(cell_index+.5)*wavelength))
    potentials=np.array(potentials)
    psi=np.ascontiguousarray(initial,dtype=np.complex128)
    initial=psi.copy()
    op,center,scale=build_operator(potentials,dx)
    times=np.linspace(0,config['final_time_fs'],config['time_samples'])
    records=[];densities=[];snapshots=[];snapshot_times=[];cache={}
    for j,t in enumerate(times):
        p=abs(psi)**2
        norms=dx*p.sum(axis=1)
        means=dx*np.sum(p*r,axis=1)/norms
        std=np.sqrt(dx*np.sum(p*(r[None,:]-means[:,None])**2,axis=1)/norms)
        energy=dx*np.sum(np.conj(psi)*(scale*op(psi)+center*psi),axis=1).real/norms
        record={'time_fs':float(t),'panels':{}}
        for i,panel in enumerate(panels):
            low,high=cell_bounds[i]
            record['panels'][panel['panel']]={
                'norm':float(norms[i]),'energy_eV':float(energy[i]),
                'mean_abs_r_nm':float(means[i]),'std_abs_r_nm':float(std[i]),
                'nearest_cell_bounds_nm':[float(low),float(high)],
                'nearest_cell_probability':float(dx*p[i,(r>low)&(r<high)].sum()/norms[i]),
                'r_below_100nm_probability':float(dx*p[i,r<100].sum()/norms[i]),
                'edge_probability':float(dx*p[i,r>config['length_nm']-80].sum()/norms[i]),
                'odd_boundary_node_probability':0.0}
        records.append(record)
        densities.append(np.pad(p,((0,0),(1,1))))
        if j in (0,len(times)//2,len(times)-1):
            snapshots.append(psi.copy());snapshot_times.append(t)
        if j%10==0 or j==len(times)-1:
            print(json.dumps({'time_fs':float(t),'dx_nm':dx,
                'mean_abs_r_nm':{key:val['mean_abs_r_nm'] for key,val in record['panels'].items()},
                'max_norm_error':float(np.max(abs(norms-1)))}),flush=True)
        if j<len(times)-1:
            psi=propagate(psi,op,center,scale,float(times[j+1]-t),cache)
    path=out/(stem+'.npz')
    np.savez_compressed(path,r_abs_nm=r_with_edges,times_fs=times,
        panel_names=np.array([panel['panel'] for panel in panels]),
        relative_abs_density=np.transpose(np.array(densities),(1,0,2)),
        snapshot_times_fs=np.array(snapshot_times),odd_half_wave_snapshots=np.array(snapshots),
        initial_odd_half_wave=initial)
    result={'config':config,'D_eV_nm2':D,'hbar_eV_fs':HBAR,'q_nm_inverse':Q,
            'C0_eV_nm':C0,'gamma':GAMMA,'dx_actual_nm':dx,'grid_interior_points':count,
            'records':records,'wall_seconds':time.perf_counter()-start,
            'max_norm_drift':max(abs(value['norm']-1) for record in records for value in record['panels'].values()),
            'max_energy_drift_eV':max(abs(value['energy_eV']-records[0]['panels'][key]['energy_eV'])
                for record in records for key,value in record['panels'].items()),
            'npz_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'chebyshev_intervals':[{'scale_eV':key[0],'interval_fs':key[1],**value[1]} for key,value in cache.items()],
            'scope':'Corrected effective two-electron Hamiltonian with fixed spin-polarized triplet. Odd relative orbital. All b-g retain prior triplet parameters except the user-specified uniform kappa=0.1 nm^-1; no explicit photon Fock evolution in this new run.'}
    (out/(stem+'.json')).write_text(json.dumps(result,indent=2),encoding='utf-8')
    assert result['max_norm_drift']<3e-9
    assert result['max_energy_drift_eV']<3e-9
    print(json.dumps({'completed':stem,'seconds':result['wall_seconds'],
        'max_norm_drift':result['max_norm_drift'],'max_energy_drift_eV':result['max_energy_drift_eV']}),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=HERE/'parameters.json')
    parser.add_argument('--dx',type=float)
    parser.add_argument('--name')
    parser.add_argument('--output-dir',type=Path,default=REPOSITORY/'results/fig3')
    parser.add_argument('--overwrite',action='store_true')
    args=parser.parse_args()
    config=json.loads(args.config.read_text(encoding='utf-8'))
    if args.dx is not None:config['dx_nm']=args.dx
    if args.name is not None:config['name']=args.name
    run(config,args.output_dir,args.overwrite)
