"""Nonperturbative Appendix-E uniform-forward-mode benchmark.

This is NOT the full finite standing-wave cavity. The fixed-K reduction needs
a spatially uniform single travelling mode. Its g is the forward Fourier
coefficient of the declared calibrated finite standing-wave profile. No SWT,
BO projection, or second-order potential replaces the explicit photon basis.
"""
from __future__ import annotations
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
import math
from itertools import repeat
from pathlib import Path
import sys
import numpy as np
from scipy.special import k0e
import solver as spectrum

HERE=Path(__file__).resolve().parent
REPOSITORY=HERE.parents[1]
HBAR=0.6582119569
LIGHT=299.792458
MC2=510998.95
C0=1.43996454784255
Q=math.pi/426.0
VREF=LIGHT*math.sqrt(1-(1+100000/MC2)**-2)

def static_slit(r, sigma=10.0, width=100.0, epsilon=3.45**2):
    """Exact electrostatic image-series Gaussian y projection, x fixed at center."""
    r=np.asarray(r,dtype=float)
    reflection=(1-epsilon)/(1+epsilon)
    prefactor=1/(2*math.sqrt(math.pi)*sigma)
    terms=math.ceil(math.log(1e-14)/math.log(abs(reflection)))
    result=np.zeros_like(r)
    for j in range(terms+1):
        coefficient=1.0 if j==0 else 2*reflection**j
        x=(r*r+(j*width)**2)/(8*sigma*sigma)
        result+=coefficient*prefactor*k0e(x)
    return C0*result

def calibrate(delta):
    with (HERE/'configs/calibration.csv').open(encoding='utf-8-sig') as f:
        family=next(r for r in csv.DictReader(f) if float(r['s_nm'])==852.0)
    velocity=(.81-delta)/(HBAR*Q)
    beta=velocity/LIGHT
    gamma=1/math.sqrt(1-beta*beta)
    gplus=float(family['gpeak_at_100keV_eV'])*velocity/VREF/2
    return dict(delta_eV=delta,g_eV=gplus,velocity_nm_fs=velocity,beta=beta,gamma=gamma,
                electron_keV=(gamma-1)*MC2/1000,g_over_delta=gplus/delta,
                bandwidth_eV=HBAR*velocity/852.0,q_nm_inverse=Q)

def run_case(config, outdir):
    cfg=dict(config)
    name=cfg['name']
    physical=calibrate(cfg['delta_eV'])
    # Use exact constants consistently in this independent copy of the E solver.
    spectrum.HBAR=HBAR
    spectrum.ME=MC2/LIGHT**2
    spectrum.LIGHT=LIGHT
    spectrum.EPS0=1/(4*math.pi*C0)
    p=spectrum.Parameters(gamma=physical['gamma'],beta=physical['beta'],
         g_eV=physical['g_eV'],delta_eV=physical['delta_eV'],
         transition_eV=HBAR*physical['beta']*LIGHT*Q,
         requested_dx_nm=cfg['dx_nm'],photon_max=cfg['photon_max'],
         screening_nm_inverse=.1,softening_nm=.1)
    if cfg['background']=='static_slit':
        spectrum.coulomb=lambda r,parameters: static_slit(r)
        background='Static Si-slot image series; 100 nm gap, epsilon=3.45^2, Gaussian-y SD10 nm, x=center. No gamma^-2 rescaling.'
    elif cfg['background']=='screened_original':
        background='C0/gamma^2*exp(-0.1*abs(r))/sqrt(r^2+0.1^2); original declared kappa=0.1 nm^-1.'
    else:
        raise ValueError('Unknown background')
    save=spectrum.save_json
    def save_declared(path,result):
        result['calibrated_parameters']=physical
        result['case']=cfg
        result['model']['Coulomb']=background
        result['model']['gamma_choice']='Computed from the velocity at the declared detuning, keeping q fixed.'
        result['model']['forward_harmonic_scope']='Uniform single travelling harmonic g+=gpk/2. Not full finite standing-mode cavity.'
        if cfg['background']=='static_slit':
            result['model']['unused_legacy_parameter_fields']=['screening_nm_inverse','softening_nm','C0_eV_nm']
            result['limitations'][1]='Static planar Si-slot electrostatic projected background; not the moving-charge retarded or perforated-cavity Green kernel. No gamma^-2 multiplier is applied to this diagnostic.'
        result['source_sha256']={Path(__file__).name:hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'solver.py':hashlib.sha256(Path(spectrum.__file__).read_bytes()).hexdigest()}
        save(path,result)
    spectrum.save_json=save_declared
    args=argparse.Namespace(outdir=str(outdir),prefix=name,variant='base',
         sigma=None,candidates=3,bands=cfg.get('bands',96),near_count=8,tol=1e-10,
         maxiter=4000,sigma_offset=2e-7,guard=1e-10,tail_width=80.,localization_floor=.8)
    with spectrum.threadpool_limits(limits=1):
        result=spectrum.run(p,args)
    return {'name':name,'status':result['status'],'elapsed_seconds':result['elapsed_seconds']}

def self_test():
    # Original solver's independent every-link matrix and all-phase bracket tests.
    spectrum.self_test()
    for delta in [.1,.005,.002]:
        p=calibrate(delta)
        assert abs(.81-HBAR*p['velocity_nm_fs']*Q-delta)<1e-14
        assert abs(p['gamma']-1/math.sqrt(1-p['beta']**2))<1e-14
    r=np.array([.5,1.,30.,100.,1000.,10000.])
    values=static_slit(r)
    assert np.all(values>0) and np.all(np.diff(values)<0)
    print(json.dumps({'self_test_extra':'PASS','calibrations':[calibrate(d) for d in [.1,.005,.002]],
           'static_test_r_nm':r.tolist(),'static_test_V_eV':values.tolist()},indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--self-test',action='store_true')
    parser.add_argument('--config',type=Path,default=HERE/'configs/e2_cases.json')
    parser.add_argument('--outdir',type=Path,default=REPOSITORY/'results/appendix_e')
    parser.add_argument('--all',action='store_true',help='Run all final and cited-control cases')
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--case',default='static_delta5_dx05_n64',help='Case name; defaults to the final Fig. E2')
    args=parser.parse_args()
    if args.self_test:
        self_test();sys.exit(0)
    configs=json.loads(Path(args.config).read_text(encoding='utf-8-sig'))
    if not args.all:
        configs=[c for c in configs if c['name']==args.case]
    if not configs:
        raise ValueError('No cases selected')
    # Even serial cases use fresh subprocesses: no persistent monkey-patches.
    with ProcessPoolExecutor(max_workers=args.workers,max_tasks_per_child=1) as pool:
        for result in pool.map(run_case,configs,repeat(args.outdir.resolve())):
            print(json.dumps(result),flush=True)
