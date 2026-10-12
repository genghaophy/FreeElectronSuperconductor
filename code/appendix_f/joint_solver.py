"""Full Z, zeta, photon evolution through a prescribed finite traveling mode.

The photon-phase gauge removes exp(i*q*Z) from the optical links and retains
the exact quadratic COM recoil D*(k_Z-q*n)**2/4.  Unlike a fixed-K calculation,
the spatial envelope is evaluated at v*t+Z+/-zeta/2 on the quantum COM grid.
The model is unitary and has a prescribed, stationary laboratory envelope;
it does not include a Maxwell mode calculation, optical loss, or spin flips.

Array order is (Z, signed zeta, photon number).  Both spatial grids are
periodic Fourier grids; an odd initial zeta orbital is conserved and monitored.
Boundary probability, not the periodic box, must control physical conclusions.
This independent refined copy permits a separate field_free_dt_fs only after
the coupling vanishes on the entire grid for all subsequent times.
Strang splitting uses a time-midpoint local Hamiltonian.  Its scalar Coulomb
term commutes with the photon link, so the local exponential is exact.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time

import numpy as np

HBAR_DEFAULT = .6582
ME_DEFAULT = 5.685
C_DEFAULT = 299.8
EPS_DEFAULT = .0553
ORIGINAL_ENGINE_SHA256 = "e8113ddba235418ba2dad55070b302ee84514eec7887b3f3cf072f429df72775"
ORIGINAL_ENGINE_FILENAME = "full_spatial_joint.py"


def _digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _json_default(obj):
    if isinstance(obj, (np.integer, np.floating)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(type(obj).__name__)


def _backend(name):
    if name in ("numpy", "cpu"):
        return np, lambda a: np.asarray(a), lambda: None
    if name in ("cupy", "gpu"):
        import cupy as cp
        return cp, cp.asnumpy, lambda: cp.cuda.Stream.null.synchronize()
    raise ValueError("backend must be numpy/cpu or cupy/gpu")


def _even_grid(length, requested_dx):
    count = max(4, int(round(length / requested_dx)))
    if count % 2:
        count += 1
    spacing = length / count
    return (np.arange(count) - count // 2) * spacing, spacing


class JointSpatial:
    def __init__(self, cfg, backend="numpy"):
        self.cfg = dict(cfg)
        self.xp, self.to_cpu, self.synchronize = _backend(backend)
        xp = self.xp
        self.hbar = float(cfg.get("hbar_eV_fs", HBAR_DEFAULT))
        self.me = float(cfg.get("electron_mass_eV_fs2_nm2", ME_DEFAULT))
        self.c = float(cfg.get("c_nm_fs", cfg.get("light_nm_fs", C_DEFAULT)))
        self.gamma = float(cfg.get("gamma", 1.4))
        self.beta = float(cfg.get("beta", .7))
        self.v = self.beta * self.c
        self.q = float(cfg.get("q_nm_inverse", 1.4 / (self.hbar * self.v)))
        self.delta = float(cfg.get("delta0_eV", .1))
        self.g = float(cfg.get("g_eV", .1))
        self.D = self.hbar**2 / (self.gamma**3 * self.me)
        epsilon = float(cfg.get("epsilon0_e2_per_eV_nm", EPS_DEFAULT))
        self.C0 = float(cfg.get("C0_eV_nm", 1 / (4*np.pi*epsilon*self.gamma**2)))
        self.mode = cfg.get("mode", "finite")
        if self.mode not in ("finite", "maintained", "off"):
            raise ValueError("mode must be finite, maintained, or off")
        self.duration = float(cfg["duration_fs"])
        self.length = self.v * self.duration
        if self.duration <= 0 or self.v <= 0:
            raise ValueError("duration_fs and velocity must be positive")
        zc, self.dZ = _even_grid(float(cfg["Z_length_nm"]), float(cfg["Z_dx_nm"]))
        rc, self.dr = _even_grid(2*float(cfg["relative_half_length_nm"]),
                                 float(cfg["relative_dx_nm"]))
        self.Z_cpu, self.r_cpu = zc, rc
        self.Z, self.r = xp.asarray(zc), xp.asarray(rc)
        self.nz, self.nr = len(zc), len(rc)
        self.nph = int(cfg["photon_max"]) + 1
        if self.nph < 2:
            raise ValueError("photon_max must be at least one")
        self.n = xp.arange(self.nph, dtype=xp.float64)
        self.sqrt_n = xp.sqrt(self.n[1:])
        self.kz = xp.asarray(2*np.pi*np.fft.fftfreq(self.nz, self.dZ))
        self.kr = xp.asarray(2*np.pi*np.fft.fftfreq(self.nr, self.dr))
        self.kr_energy = self.D*self.kr**2
        self.kz_n_energy = self.D/4*(self.kz[:, None]-self.q*self.n[None, :])**2 + self.delta*self.n[None, :]
        soft, kappa = float(cfg["soft_nm"]), float(cfg["kappa_nm_inverse"])
        if soft <= 0 or kappa < 0:
            raise ValueError("soft_nm must be positive, kappa nonnegative")
        ar = xp.abs(self.r)
        self.vc = self.C0*xp.exp(-kappa*ar)/xp.sqrt(self.r**2+soft**2)
        self.z1_offset = self.Z[:, None] + self.r[None, :]/2
        self.z2_offset = self.Z[:, None] - self.r[None, :]/2
        self.min_offset = float(zc.min()-max(abs(rc.min()), abs(rc.max()))/2)
        self.max_offset = float(zc.max()+max(abs(rc.min()), abs(rc.max()))/2)
        self.carrier = xp.exp(.5j*self.q*self.r)
        xmat = np.diag(np.sqrt(np.arange(1, self.nph)), 1)
        xmat += xmat.T
        ev, vectors = np.linalg.eigh(xmat)
        self.x_eig, self.x_vectors = xp.asarray(ev), xp.asarray(vectors)
        self.negative_r_index = xp.asarray((-np.arange(self.nr)) % self.nr)
        self.positive_indices_cpu = np.flatnonzero(rc >= 0)
        self.positive_indices = xp.asarray(self.positive_indices_cpu)
        self.positive_negative_indices = xp.asarray((-self.positive_indices_cpu) % self.nr)
        self.dv = self.dZ*self.dr
        self.cell_index = int(math.floor(float(cfg["r0_nm"])/(2*np.pi/self.q)+.5))
        period = 2*np.pi/self.q
        self.cell_bounds = (max(0., (self.cell_index-.5)*period), (self.cell_index+.5)*period)
        self.cell_mask = (ar >= self.cell_bounds[0]) & (ar < self.cell_bounds[1])
        r_margin = float(cfg.get("relative_edge_margin_nm", min(80., .1*float(cfg["relative_half_length_nm"]))))
        z_margin = float(cfg.get("Z_edge_margin_nm", min(20., .1*float(cfg["Z_length_nm"]))))
        self.edge_r = ar > float(cfg["relative_half_length_nm"])-r_margin
        self.edge_Z = xp.abs(self.Z) > float(cfg["Z_length_nm"])/2-z_margin
        self.kinetic_cache = {}
        self.relative_phase_cache = {}

    def initial(self):
        xp, c = self.xp, self.cfg
        dz, r0 = float(c["dz_nm"]), float(c["r0_nm"])
        sigma_Z = float(c.get("COM_sigma_nm", dz/np.sqrt(8)))
        krel = float(c.get("krel_nm_inverse", self.q*c.get("relative_phase_q_fraction", .01)))
        kcom = float(c.get("COM_k_nm_inverse", 0.))
        f = xp.exp(-(self.r-r0)**2/(2*dz**2)+1j*krel*self.r)
        f -= xp.exp(-(self.r+r0)**2/(2*dz**2)-1j*krel*self.r)
        # Exact discrete oddness, including the Fourier Nyquist boundary node.
        f = .5*(f-f[self.negative_r_index])
        com = xp.exp(-self.Z**2/(4*sigma_Z**2)+1j*kcom*self.Z)
        psi = xp.zeros((self.nz, self.nr, self.nph), dtype=xp.complex128)
        psi[:, :, 0] = com[:, None]*f[None, :]
        psi /= xp.sqrt(self.dv*xp.sum(xp.abs(psi)**2))
        return psi

    def field_active(self, t):
        if self.mode == "off" or self.g == 0:
            return False
        if self.mode == "maintained":
            return True
        return self.v*t+self.max_offset > 0 and self.v*t+self.min_offset < self.length

    def field(self, t, derivative=False):
        xp = self.xp
        if not self.field_active(t):
            return xp.zeros((self.nz, self.nr), dtype=xp.complex128)
        if self.mode == "maintained":
            if derivative:
                return xp.zeros((self.nz, self.nr), dtype=xp.complex128)
            return xp.broadcast_to((2*self.g*xp.cos(self.q*self.r/2))[None, :], (self.nz, self.nr))
        z1, z2 = self.v*t+self.z1_offset, self.v*t+self.z2_offset
        def shape(z):
            inside = (z > 0) & (z < self.length)
            if derivative:
                return self.v*np.pi/self.length*xp.sin(2*np.pi*z/self.length)*inside
            return xp.sin(np.pi*z/self.length)**2*inside
        return self.g*(shape(z1)*self.carrier[None, :] + shape(z2)*self.carrier.conj()[None, :])

    def kinetic(self, psi, dt):
        xp = self.xp
        key = round(float(dt), 12)
        if key not in self.kinetic_cache:
            self.kinetic_cache[key] = (
                xp.exp(-1j*dt/self.hbar*self.kr_energy)[None, :, None],
                xp.exp(-1j*dt/self.hbar*self.kz_n_energy)[:, None, :])
        pr, pzn = self.kinetic_cache[key]
        transformed = xp.fft.fftn(psi, axes=(0, 1), norm="ortho")
        transformed *= pr
        transformed *= pzn
        return xp.fft.ifftn(transformed, axes=(0, 1), norm="ortho")

    def optical(self, psi, F, dt):
        xp = self.xp
        amplitude = xp.abs(F)
        theta = xp.angle(F)
        phase = xp.exp(1j*theta[:, :, None]*self.n[None, None, :])
        # R=exp(-i*n*arg(F)); H_F=R |F| (a+a^dagger) R^dagger.
        psi *= phase
        transformed = psi @ self.x_vectors
        transformed *= xp.exp(-1j*dt/self.hbar*amplitude[:, :, None]*self.x_eig[None, None, :])
        psi = transformed @ self.x_vectors.T
        psi *= phase.conj()
        return psi

    def step(self, psi, t, dt):
        psi = self.kinetic(psi, dt/2)
        if self.field_active(t+dt/2):
            psi = self.optical(psi, self.field(t+dt/2), dt)
        psi *= self.xp.exp(-1j*dt/self.hbar*self.vc)[None, :, None]
        return self.kinetic(psi, dt/2)

    def field_free_interval_available(self, t):
        """True only when the coupling is zero everywhere for all future times."""
        if self.mode == "off" or self.g == 0:
            return True
        return self.mode == "finite" and self.v*t+self.min_offset >= self.length

    def relative_kinetic(self, psi, dt):
        xp = self.xp
        key = round(float(dt), 12)
        if key not in self.relative_phase_cache:
            self.relative_phase_cache[key] = xp.exp(-1j*dt/self.hbar*self.kr_energy)[None, :, None]
        transformed = xp.fft.fft(psi, axis=1, norm="ortho")
        transformed *= self.relative_phase_cache[key]
        return xp.fft.ifft(transformed, axis=1, norm="ortho")

    def field_free_interval(self, psi, dt, substeps):
        """Same Strang steps, with exactly commuting COM/photon phases collected.

        H_COM+ph commutes with H_rel after F=0 throughout the spatial grid.
        This retains the complete state and the original dt. It merely avoids
        repeating COM transforms, and merges adjacent relative half steps.
        """
        xp = self.xp
        transformed = xp.fft.fft(psi, axis=0, norm="ortho")
        transformed *= xp.exp(-1j*(dt*substeps)/self.hbar*self.kz_n_energy)[:, None, :]
        psi = xp.fft.ifft(transformed, axis=0, norm="ortho")
        vc_phase = xp.exp(-1j*dt/self.hbar*self.vc)[None, :, None]
        psi = self.relative_kinetic(psi, dt/2)
        for j in range(substeps):
            psi *= vc_phase
            psi = self.relative_kinetic(psi, dt/2 if j == substeps-1 else dt)
        return psi

    def power(self, psi, t):
        xp = self.xp
        if self.mode != "finite" or not self.field_active(t):
            return xp.asarray(0., dtype=xp.float64)
        cross = xp.sum(psi[:, :, :-1].conj()*psi[:, :, 1:]*self.sqrt_n[None, None, :], axis=2)
        return 2*self.dv*xp.real(xp.sum(self.field(t, True)*cross))

    def observe(self, psi, t, work):
        xp = self.xp
        rho = xp.sum(xp.abs(psi)**2, axis=2)
        norm = self.dv*xp.sum(rho)
        pr, pz = self.dZ*xp.sum(rho, axis=0), self.dr*xp.sum(rho, axis=1)
        mean = self.dr*xp.sum(xp.abs(self.r)*pr)/norm
        sd = xp.sqrt(self.dr*xp.sum((xp.abs(self.r)-mean)**2*pr)/norm)
        mean_Z = self.dZ*xp.sum(self.Z*pz)/norm
        sd_Z = xp.sqrt(self.dZ*xp.sum((self.Z-mean_Z)**2*pz)/norm)
        momentum_wave = xp.fft.fftn(psi, axes=(0, 1), norm="ortho")
        momentum_prob = xp.abs(momentum_wave)**2
        energy_kin = self.dv*(xp.sum(momentum_prob*self.kr_energy[None, :, None]) +
                                   xp.sum(momentum_prob*self.kz_n_energy[:, None, :]))/norm
        cross = xp.sum(psi[:, :, :-1].conj()*psi[:, :, 1:]*self.sqrt_n[None, None, :], axis=2)
        optical_energy = 2*self.dv*xp.real(xp.sum(self.field(t)*cross))/norm
        energy = energy_kin + self.dr*xp.sum(pr*self.vc)/norm + optical_energy
        derivative = xp.fft.ifft(xp.fft.fft(psi, axis=1)* (1j*self.kr)[None, :, None], axis=1)
        current = 2*self.D/self.hbar*self.dZ*xp.imag(xp.sum(psi.conj()*derivative, axis=(0, 2)))
        mean_velocity = self.dr*xp.sum(xp.sign(self.r)*current)/norm
        sd_velocity = self.dr*xp.sum((xp.abs(self.r)-mean)*xp.sign(self.r)*current)/(norm*xp.maximum(sd, 1e-30))
        photon = self.dv*xp.sum(xp.abs(psi)**2, axis=(0, 1))/norm
        odd = psi + psi[:, self.negative_r_index, :]
        odd_error = self.dv*xp.sum(xp.abs(odd)**2)/(4*norm)
        values = xp.stack((norm, mean, sd, mean_velocity, sd_velocity, mean_Z, sd_Z,
                           self.dr*xp.sum(pr[self.cell_mask])/norm,
                           self.dr*xp.sum(pr[self.edge_r])/norm,
                           self.dZ*xp.sum(pz[self.edge_Z])/norm,
                           xp.sum(self.n*photon), photon[-1], odd_error,
                           energy, energy_kin, optical_energy, self.power(psi, t)/norm, work,
                           xp.sum(photon[-16:]),
                           xp.sum(self.n**2*photon)-xp.sum(self.n*photon)**2,
                           self.dr*xp.sum(pr[xp.abs(self.r)<1.0])/norm,
                           self.dr*xp.sum(pr[xp.abs(self.r)<2.0])/norm,
                           self.dv*xp.sum(momentum_prob[:, xp.abs(self.kr)>0.75*np.pi/self.dr, :])/norm))
        values = self.to_cpu(values).tolist()
        keys = ("norm", "mean_abs_r_nm", "std_abs_r_nm", "mean_abs_r_velocity_nm_fs",
                "std_abs_r_velocity_nm_fs", "mean_COM_nm", "std_COM_nm",
                "initial_cell_probability", "relative_edge_probability", "COM_edge_probability",
                "photon_mean", "top_photon_probability", "odd_parity_error",
                "energy_eV", "kinetic_plus_detuning_eV", "optical_energy_eV",
                "power_eV_fs", "accumulated_work_eV", "top_16_photon_probability",
                "photon_variance", "separation_below_1nm_probability",
                "separation_below_2nm_probability", "relative_high_momentum_probability")
        record = {"time_fs": float(t), **dict(zip(keys, values))}
        positive = pr[self.positive_indices] + pr[self.positive_negative_indices]
        positive[0] *= .5
        return record, self.to_cpu(positive/norm), self.to_cpu(pz/norm), self.to_cpu(current/norm)


def run(cfg, outdir, backend="numpy"):
    cfg = dict(cfg)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    name = cfg["name"]
    result_path = outdir/(name+".json")
    if result_path.exists():
        raise FileExistsError(f"Refusing to overwrite {result_path}")
    started = time.perf_counter()
    engine = JointSpatial(cfg, backend)
    psi = engine.initial()
    buffer_default = (float(cfg["relative_half_length_nm"])/2+float(cfg["Z_length_nm"])/2)/engine.v
    entry_buffer = float(cfg.get("entry_buffer_fs", cfg.get("buffer_fs", buffer_default)))
    exit_buffer = float(cfg.get("exit_buffer_fs", cfg.get("buffer_fs", buffer_default)))
    t0 = -entry_buffer
    exit_time = engine.duration+exit_buffer
    tf = exit_time+float(cfg.get("post_fs", 0.))
    dt_max, sample = float(cfg["dt_fs"]), float(cfg["sample_fs"])
    field_free_dt = float(cfg.get("field_free_dt_fs", dt_max))
    if dt_max <= 0 or field_free_dt <= 0 or sample <= 0 or tf <= t0:
        raise ValueError("Invalid timestep, sampling interval, or final time")
    peak_time = engine.duration/2
    regular = np.arange(t0, tf+sample*.5, sample)
    targets = sorted(set([float(x) for x in regular if t0 < x < tf]+[0., peak_time, exit_time, tf]))
    targets = [x for x in targets if t0 < x <= tf]
    records, relative, com, currents = [], [], [], []
    state_files = {}
    work = engine.xp.asarray(0., dtype=engine.xp.float64)
    power0 = engine.power(psi, t0)
    initial_energy = None
    max_dt_used, steps = 0., 0
    optimized_field_free_steps = 0

    def record(t):
        nonlocal initial_energy
        row, rp, zp, current = engine.observe(psi, t, work)
        if initial_energy is None:
            initial_energy = row["energy_eV"]
        row["energy_minus_initial_minus_work_eV"] = row["energy_eV"]-initial_energy-row["accumulated_work_eV"]
        records.append(row); relative.append(rp); com.append(zp); currents.append(current)
        print(json.dumps({"case": name, "time_fs": t, "mean_abs_r_nm": row["mean_abs_r_nm"],
                          "std_abs_r_nm": row["std_abs_r_nm"], "photon_mean": row["photon_mean"],
                          "norm_error": abs(row["norm"]-1)}, default=_json_default), flush=True)

    def save_state(label, t):
        if label not in cfg.get("save_state_labels", ["peak", "exit", "final"]) or not cfg.get("save_full_states", cfg.get("save_states", True)):
            return
        path = outdir/(name+"_"+label+"_state.npz")
        np.savez_compressed(path, psi=engine.to_cpu(psi), Z_nm=engine.Z_cpu, zeta_nm=engine.r_cpu,
                            time_fs=t, photon_number=np.arange(engine.nph),
                            dZ_nm=engine.dZ, dzeta_nm=engine.dr)
        state_files[label] = {"path": str(path), "time_fs": float(t),
                              "sha256": _digest(path)}

    record(t0)
    t = t0
    for target in targets:
        is_field_free = engine.field_free_interval_available(t)
        interval_dt_limit = field_free_dt if is_field_free else dt_max
        substeps = max(1, int(math.ceil((target-t)/interval_dt_limit-1e-10)))
        dt = (target-t)/substeps
        max_dt_used = max(max_dt_used, dt)
        start_t = t
        if is_field_free:
            psi = engine.field_free_interval(psi, dt, substeps)
            power0 = engine.xp.asarray(0., dtype=engine.xp.float64)
            optimized_field_free_steps += substeps
        else:
            for j in range(substeps):
                tj = start_t+j*dt
                psi = engine.step(psi, tj, dt)
                power1 = engine.power(psi, tj+dt)
                work += dt/2*(power0+power1)
                power0 = power1
        steps += substeps
        t = target
        record(t)
        if abs(t-peak_time) < 1e-9:
            save_state("peak", t)
        if abs(t-exit_time) < 1e-9:
            save_state("exit", t)
        if abs(t-tf) < 1e-9:
            save_state("final", t)
    engine.synchronize()
    with (outdir/(name+".csv")).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    density_path = outdir/(name+"_densities.npz")
    np.savez_compressed(density_path,
                        time_fs=np.array([r["time_fs"] for r in records]),
                        r_abs_nm=engine.r_cpu[engine.positive_indices_cpu],
                        relative_abs_density=np.array(relative), Z_nm=engine.Z_cpu,
                        COM_density=np.array(com), signed_zeta_nm=engine.r_cpu,
                        signed_relative_current=np.array(currents))
    result = {"schema": "R1C5.full_spatial_joint.v1", "status": "complete", "config": cfg,
              "backend": backend, "array_order": ["Z", "signed_zeta", "photon_n"],
              "shape": [engine.nz, engine.nr, engine.nph], "dZ_actual_nm": engine.dZ,
              "dzeta_actual_nm": engine.dr, "D_eV_nm2": engine.D, "q_nm_inverse": engine.q,
              "velocity_nm_fs": engine.v, "mode_length_nm": engine.length,
              "initial_cell_bounds_nm": engine.cell_bounds,
              "entry_time_fs": t0, "peak_time_fs": peak_time, "exit_time_fs": exit_time,
              "final_time_fs": tf, "max_dt_fs": max_dt_used, "steps": steps,
              "optimized_field_free_steps": optimized_field_free_steps,
              "initial": records[0], "final": records[-1], "records": records,
              "max_norm_error": max(abs(r["norm"]-1) for r in records),
              "max_odd_parity_error": max(r["odd_parity_error"] for r in records),
              "max_top_photon_probability": max(r["top_photon_probability"] for r in records),
              "max_relative_edge_probability": max(r["relative_edge_probability"] for r in records),
              "max_COM_edge_probability": max(r["COM_edge_probability"] for r in records),
              "max_top_16_photon_probability": max(r["top_16_photon_probability"] for r in records),
              "max_relative_high_momentum_probability": max(r["relative_high_momentum_probability"] for r in records),
              "max_separation_below_1nm_probability": max(r["separation_below_1nm_probability"] for r in records),
              "max_separation_below_2nm_probability": max(r["separation_below_2nm_probability"] for r in records),
              "max_energy_work_residual_eV": max(abs(r["energy_minus_initial_minus_work_eV"]) for r in records),
              "state_files": state_files, "density_file_sha256": _digest(density_path),
              "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "original_engine_filename": ORIGINAL_ENGINE_FILENAME,
              "original_engine_sha256": ORIGINAL_ENGINE_SHA256,
              "interaction_dt_limit_fs": dt_max, "field_free_dt_limit_fs": field_free_dt,
              "wall_seconds": time.perf_counter()-started, "python": platform.python_version(),
              "numpy": np.__version__, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "hamiltonian": "-D*d_zeta^2+D*(-i*d_Z-q*n)^2/4+delta0*n+Vc+[F*a+conj(F)*a^dagger]; F=g[u(vt+Z+zeta/2)*exp(i*q*zeta/2)+u(vt+Z-zeta/2)*exp(-i*q*zeta/2)]",
              "scope": "Quantum COM, relative coordinate, and explicit photon mode; odd relative orbital and fixed symmetric triplet spin. Prescribed compact sin^2 stationary laboratory mode; maintained/off controls use the same initial state. No SWT, RWA, optical loss, spin dynamics, or experimental Maxwell normalization. Initial-cell probability is a confinement diagnostic, not a formation rate. Energy-work balance uses timestep trapezoidal quadrature of <partial_t H>."}
    if backend in ("cupy", "gpu"):
        cp = engine.xp
        result["cupy"] = cp.__version__
        gpu_name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
        result["gpu"] = gpu_name.decode() if isinstance(gpu_name, bytes) else str(gpu_name)
    result_path.write_text(json.dumps(result, indent=2, default=_json_default)+"\n", encoding="utf-8")
    print(json.dumps({"complete": name, "seconds": result["wall_seconds"],
                      "max_norm_error": result["max_norm_error"],
                      "max_odd_parity_error": result["max_odd_parity_error"]}), flush=True)
    return result


def self_test():
    """Small independent dense-matrix checks, never a production run."""
    def expm(antihermitian):
        hermitian = 1j*antihermitian
        ev, vectors = np.linalg.eigh(hermitian)
        return (vectors*np.exp(-1j*ev)[None, :])@vectors.conj().T
    cfg = {"name": "test", "r0_nm": 2., "dz_nm": 1., "soft_nm": .4,
           "kappa_nm_inverse": .1, "g_eV": .13, "delta0_eV": .1,
           "q_nm_inverse": .3, "gamma": 1.4, "beta": .7, "duration_fs": .04,
           "Z_length_nm": 8., "Z_dx_nm": 2., "relative_half_length_nm": 4.,
           "relative_dx_nm": 1., "photon_max": 2, "mode": "finite"}
    eng = JointSpatial(cfg)
    rng = np.random.default_rng(731)
    state = rng.normal(size=(eng.nz, eng.nr, eng.nph))+1j*rng.normal(size=(eng.nz, eng.nr, eng.nph))
    F = rng.normal(size=(eng.nz, eng.nr))+1j*rng.normal(size=(eng.nz, eng.nr))
    dt = .071
    got = eng.optical(state.copy(), F, dt)
    ladder = np.diag(np.sqrt(np.arange(1, eng.nph)), 1)
    optical_error = 0.
    for iz in range(eng.nz):
        for ir in range(eng.nr):
            h = F[iz, ir]*ladder+F[iz, ir].conjugate()*ladder.T
            expected = expm(-1j*dt/eng.hbar*h)@state[iz, ir]
            optical_error = max(optical_error, float(np.max(np.abs(got[iz, ir]-expected))))
    n = state.size
    tmid = .02
    fmid = eng.field(tmid)
    def apply_h(a):
        wave = np.fft.fftn(a, axes=(0, 1), norm="ortho")
        wave *= eng.kr_energy[None, :, None]+eng.kz_n_energy[:, None, :]
        out = np.fft.ifftn(wave, axes=(0, 1), norm="ortho")+a*eng.vc[None, :, None]
        out[:, :, :-1] += fmid[:, :, None]*eng.sqrt_n[None, None, :]*a[:, :, 1:]
        out[:, :, 1:] += fmid.conj()[:, :, None]*eng.sqrt_n[None, None, :]*a[:, :, :-1]
        return out
    eye = np.eye(n, dtype=complex)
    dense = np.column_stack([apply_h(eye[:, j].reshape(state.shape)).ravel() for j in range(n)])
    hermitian_error = float(np.max(np.abs(dense-dense.conj().T)))
    initial = eng.initial()
    exact = (expm(-1j*.08/eng.hbar*dense)@initial.ravel()).reshape(initial.shape)
    errors = []
    # Freeze F explicitly to isolate the independently assembled autonomous H.
    for substeps in (1, 2, 4):
        trial = initial.copy()
        ds = .08/substeps
        for _ in range(substeps):
            trial = eng.kinetic(trial, ds/2)
            trial = eng.optical(trial, fmid, ds)
            trial *= np.exp(-1j*ds/eng.hbar*eng.vc)[None, :, None]
            trial = eng.kinetic(trial, ds/2)
        errors.append(float(np.linalg.norm(trial-exact)*np.sqrt(eng.dv)))
    psi = initial.copy()
    work = 0.
    for j in range(20):
        psi = eng.step(psi, -.02+j*.004, .004)
    observation, _, _, _ = eng.observe(psi, .06, work)
    free_original = psi.copy()
    for j in range(9):
        free_original = eng.step(free_original, 1.+j*.013, .013)
    # All grid points have left the compact profile by t=1 fs in this test.
    assert eng.field_free_interval_available(1.)
    free_optimized = eng.field_free_interval(psi.copy(), .013, 9)
    free_optimization_error = float(np.sqrt(eng.dv)*np.linalg.norm(free_original-free_optimized))
    assert optical_error < 2e-13, optical_error
    assert hermitian_error < 2e-13, hermitian_error
    assert errors[0]/errors[1] > 3.8 and errors[1]/errors[2] > 3.8, errors
    assert abs(observation["norm"]-1) < 2e-12, observation
    assert observation["odd_parity_error"] < 1e-25, observation
    assert free_optimization_error < 2e-13, free_optimization_error
    report = {"optical_exponential_max_error": optical_error,
              "dense_H_hermiticity_error": hermitian_error,
              "autonomous_state_errors_1_2_4_substeps": errors,
              "finite_passage_norm_error": abs(observation["norm"]-1),
              "finite_passage_odd_error": observation["odd_parity_error"],
              "field_free_optimization_state_error": free_optimization_error}
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path)
    parser.add_argument("--outdir", type=Path, default=Path(__file__).resolve().parents[2]/"results/appendix_f")
    parser.add_argument("--backend", choices=("numpy", "cupy", "cpu", "gpu"), default="numpy")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if args.config is None:
            parser.error("--config is required")
        run(json.loads(args.config.read_text(encoding="utf-8")), args.outdir, args.backend)
