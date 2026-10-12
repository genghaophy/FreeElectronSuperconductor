"""Exact invariant-sector reduction of the g=0 Fig. 3c control.

For a photon vacuum and a product initial orbital, the full quantum model
factorizes as chi(Z,t)*phi(zeta,t)*|0>. H_COM commutes with H_rel.  The relative
FFT grid, odd projection, Coulomb kernel, and Strang timestep are the same as
joint_solver.py; this reduction introduces no additional physical
approximation. The sampled finite periodic grids still require edge checks.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import runpy

import numpy as np

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT.parents[1]/"results/appendix_f"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def default_config():
    return json.loads((ROOT/"configs/Fig3c_off_L8192_reference_20261011.json").read_text(encoding="utf-8"))


class OffRelative:
    def __init__(self, cfg):
        self.cfg = dict(cfg)
        self.hbar = float(cfg.get("hbar_eV_fs", .6582))
        gamma = float(cfg.get("gamma", 1.4))
        me = float(cfg.get("electron_mass_eV_fs2_nm2", 5.685))
        epsilon = float(cfg.get("epsilon0_e2_per_eV_nm", .0553))
        self.D = self.hbar**2/(gamma**3*me)
        self.q = float(cfg.get("q_nm_inverse", 1.4/(self.hbar*.7*299.8)))
        self.C0 = float(cfg.get("C0_eV_nm", 1/(4*np.pi*epsilon*gamma**2)))
        def grid(length, dx):
            count = max(4, int(round(length/dx)))
            count += count % 2
            spacing = length/count
            return (np.arange(count)-count//2)*spacing, spacing
        self.r, self.dr = grid(2*float(cfg["relative_half_length_nm"]), float(cfg["relative_dx_nm"]))
        self.Z, self.dZ = grid(float(cfg["Z_length_nm"]), float(cfg["Z_dx_nm"]))
        self.kr = 2*np.pi*np.fft.fftfreq(len(self.r), self.dr)
        self.kz = 2*np.pi*np.fft.fftfreq(len(self.Z), self.dZ)
        self.negative = (-np.arange(len(self.r))) % len(self.r)
        self.positive = np.flatnonzero(self.r >= 0)
        self.positive_negative = (-self.positive) % len(self.r)
        dz, r0 = float(cfg["dz_nm"]), float(cfg["r0_nm"])
        krel = float(cfg.get("krel_nm_inverse", self.q*cfg.get("relative_phase_q_fraction", .01)))
        f = np.exp(-(self.r-r0)**2/(2*dz**2)+1j*krel*self.r)
        f -= np.exp(-(self.r+r0)**2/(2*dz**2)-1j*krel*self.r)
        f = .5*(f-f[self.negative])
        self.phi = f/np.sqrt(self.dr*np.vdot(f, f).real)
        sigmaZ = float(cfg.get("COM_sigma_nm", dz/np.sqrt(8)))
        kcom = float(cfg.get("COM_k_nm_inverse", 0.))
        chi = np.exp(-self.Z**2/(4*sigmaZ**2)+1j*kcom*self.Z)
        self.chi0 = chi/np.sqrt(self.dZ*np.vdot(chi, chi).real)
        self.chi0_k = np.fft.fft(self.chi0, norm="ortho")
        self.com_energy = float(self.dZ*np.sum(np.abs(self.chi0_k)**2*self.D/4*self.kz**2))
        soft, kappa = float(cfg["soft_nm"]), float(cfg["kappa_nm_inverse"])
        self.vc = self.C0*np.exp(-kappa*np.abs(self.r))/np.sqrt(self.r**2+soft**2)
        self.kinetic = self.D*self.kr**2
        period = 2*np.pi/self.q
        cell = int(np.floor(r0/period+.5))
        self.cell_bounds = [max(0., (cell-.5)*period), (cell+.5)*period]
        self.cell_mask = (np.abs(self.r) >= self.cell_bounds[0]) & (np.abs(self.r) < self.cell_bounds[1])
        r_margin = float(cfg.get("relative_edge_margin_nm", min(80., .1*float(cfg["relative_half_length_nm"]))))
        z_margin = float(cfg.get("Z_edge_margin_nm", min(20., .1*float(cfg["Z_length_nm"]))))
        self.edge_r = np.abs(self.r) > float(cfg["relative_half_length_nm"])-r_margin
        self.edge_Z = np.abs(self.Z) > float(cfg["Z_length_nm"])/2-z_margin
        self.cache = {}

    def advance(self, duration, dt_limit):
        count = max(1, int(math.ceil(duration/dt_limit-1e-10)))
        dt = duration/count
        key = round(dt, 12)
        if key not in self.cache:
            self.cache[key] = (np.exp(-.5j*dt/self.hbar*self.kinetic),
                               np.exp(-1j*dt/self.hbar*self.kinetic),
                               np.exp(-1j*dt/self.hbar*self.vc))
        half, full, vc = self.cache[key]
        self.phi = np.fft.ifft(half*np.fft.fft(self.phi, norm="ortho"), norm="ortho")
        for j in range(count):
            self.phi *= vc
            phase = half if j == count-1 else full
            self.phi = np.fft.ifft(phase*np.fft.fft(self.phi, norm="ortho"), norm="ortho")
        return count, dt

    def com_state(self, elapsed):
        return np.fft.ifft(self.chi0_k*np.exp(-1j*elapsed/self.hbar*self.D/4*self.kz**2), norm="ortho")

    def observe(self, t, elapsed):
        density = np.abs(self.phi)**2
        norm = self.dr*density.sum()
        mean = self.dr*np.dot(np.abs(self.r), density)/norm
        sd = np.sqrt(self.dr*np.dot((np.abs(self.r)-mean)**2, density)/norm)
        transformed = np.fft.fft(self.phi, norm="ortho")
        derivative = np.fft.ifft(1j*self.kr*transformed, norm="ortho")
        current = 2*self.D/self.hbar*np.imag(self.phi.conj()*derivative)
        speed = self.dr*np.dot(np.sign(self.r), current)/norm
        sd_speed = self.dr*np.dot((np.abs(self.r)-mean)*np.sign(self.r), current)/(norm*max(sd, 1e-30))
        relative_kinetic = self.dr*np.sum(np.abs(transformed)**2*self.kinetic)/norm
        energy = relative_kinetic+self.dr*np.dot(density, self.vc)/norm+self.com_energy
        com_density = np.abs(self.com_state(elapsed))**2
        cnorm = self.dZ*com_density.sum()
        mean_com = self.dZ*np.dot(self.Z, com_density)/cnorm
        sd_com = np.sqrt(self.dZ*np.dot((self.Z-mean_com)**2, com_density)/cnorm)
        row = {"time_fs": float(t), "norm": float(norm*cnorm), "mean_abs_r_nm": float(mean),
               "std_abs_r_nm": float(sd), "mean_abs_r_velocity_nm_fs": float(speed),
               "std_abs_r_velocity_nm_fs": float(sd_speed), "mean_COM_nm": float(mean_com),
               "std_COM_nm": float(sd_com),
               "initial_cell_probability": float(self.dr*density[self.cell_mask].sum()/norm),
               "relative_edge_probability": float(self.dr*density[self.edge_r].sum()/norm),
               "COM_edge_probability": float(self.dZ*com_density[self.edge_Z].sum()/cnorm),
               "photon_mean": 0., "top_photon_probability": 0.,
               "odd_parity_error": float(self.dr*np.sum(np.abs(self.phi+self.phi[self.negative])**2)/(4*norm)),
               "energy_eV": float(energy), "kinetic_plus_detuning_eV": float(relative_kinetic+self.com_energy),
               "optical_energy_eV": 0., "power_eV_fs": 0., "accumulated_work_eV": 0.}
        folded = density[self.positive]+density[self.positive_negative]
        folded[0] *= .5
        return row, folded/norm, com_density/cnorm, current/norm


def self_test():
    original = runpy.run_path(str(ROOT/"joint_solver.py"))
    cfg = default_config()
    cfg.update(Z_length_nm=64., Z_dx_nm=4., relative_half_length_nm=128., relative_dx_nm=2.,
               photon_max=1, mode="off")
    full = original["JointSpatial"](cfg, "numpy")
    reduced = OffRelative(cfg)
    state = full.initial()
    for j in range(40):
        state = full.step(state, -4+j*.5, .5)
    reduced.advance(20., .5)
    expected = reduced.com_state(20.)[:, None]*reduced.phi[None, :]
    state_error = float(np.sqrt(full.dv)*np.linalg.norm(state[:, :, 0]-expected))
    full_row, full_density, _, _ = full.observe(state, 16., np.asarray(0.))
    row, density, _, _ = reduced.observe(16., 20.)
    density_TV = float(.5*reduced.dr*np.sum(np.abs(full_density-density)))
    observable_error = max(abs(full_row[k]-row[k]) for k in row)
    assert state_error < 3e-13, state_error
    assert density_TV < 3e-13 and observable_error < 3e-12, (density_TV, observable_error)
    result = {"status": "PASS", "direct_original_2D_full_state_error": state_error,
              "relative_density_TV_vs_original_2D": density_TV,
              "observable_max_error_vs_original_2D": observable_error,
              "original_engine_sha256": digest(ROOT/"joint_solver.py")}
    print(json.dumps(result, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="Exact no-light reduction; run_off_reference.py is the production entry point")
    parser.add_argument("--self-test",action="store_true",help="Compare the reduced sector with the packaged full joint solver on a small grid")
    args=parser.parse_args()
    if not args.self_test:
        parser.error("Use --self-test, or run_off_reference.py for the final no-light calculation")
    self_test()
