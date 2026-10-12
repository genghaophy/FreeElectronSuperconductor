"""Matched Fig. 3 constants and Chebyshev coefficients (eV, nm, fs)."""
from __future__ import annotations
import numpy as np
from scipy.special import jv

HBAR=.6582
ME=5.685
GAMMA=1.4  # Retain the public Fig3 numerical value for matched diagnostics.
Q=1.4/(HBAR*.7*299.8)
D=HBAR**2/(GAMMA**3*ME)
C0=1/(4*np.pi*.0553*GAMMA**2)

def chebyshev_coefficients(scale,tau,tolerance=1e-14):
    x=scale*tau/HBAR
    mmax=int(np.ceil(x+32*(x+1)**(1/3)+60))
    js=jv(np.arange(mmax+1),x)
    assert np.max(np.abs(js[-20:])) < 1e-18
    weights=2*(-1j)**np.arange(mmax+1)*js
    weights[0]=js[0]
    tails=np.cumsum(np.abs(weights[::-1]))[::-1]
    eligible=np.where((np.arange(mmax+1)>x)&(tails<tolerance))[0]
    order=int(eligible[0]) if len(eligible) else mmax
    return weights[:order], {'x':float(x),'order':order,
                            'computed_discarded_coefficient_sum':float(tails[order])}
