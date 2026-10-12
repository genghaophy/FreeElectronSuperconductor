"""Static full two-electron / one-mode K=0 spectral diagnostics.

This is a prescribed uniform, lossless single-mode model, with the legacy
softened, exponentially screened Coulomb kernel. It is not a material-mode
calculation or a many-electron calculation. The photon coordinate is explicit:

 H = -D d_r^2 + V_C(r) + delta*n + D*q^2*n^2/4
       + 2*g*cos(q*r/2)*(a+a^dagger).

The half-axis r>0 has Dirichlet boundaries (the odd orbital sector). The
asymptotic comparison omits V_C and uses one cell of length lambda=2*pi/q.
Translation by lambda changes the coupling sign, so its Bloch wrap includes
Fock parity P_nn=(-1)^n. All-theta enclosures are finite-matrix variational
bounds, not a proof for an infinite spatial/Fock Hilbert space. For each rank,
the Neumann path matrix and that matrix plus 2*T at each end enclose every
twisted-periodic cell eigenvalue. Numerically unresolved enclosure widths are
reported as unresolved, never as zero physical bandwidth.

Examples (run separately; the default is a substantial sparse calculation):
  python code/appendix_e/solver.py --self-test
  python code/appendix_e/run_fig_e1.py --help
  python code/appendix_e/run_fig_e2.py --help

base requests dx=0.5 nm, photon_max=20; refine requests dx=0.25 nm,
photon_max=24. The actual dx is adjusted slightly so lambda has an even
number of intervals. A full run finds the three lowest half-cell candidates,
computes twenty asymptotic cell enclosures and theta=0,pi checks, then uses
shift-invert near each candidate in lambda and 2*lambda half-axis boxes.
Outputs include JSON, compressed NPZ, per-phase progress, and a checkpoint
JSON after each completed phase. Compare both variants before interpreting
gaps or localized states. Finite-box negative energy alone is insufficient.
"""
from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import ArpackNoConvergence, eigsh

try:
    from threadpoolctl import threadpool_limits
except ModuleNotFoundError:
    def threadpool_limits(limits=1):
        return nullcontext()

HBAR = 0.6582                 # eV fs
ME = 5.685                   # eV fs^2 / nm^2
LIGHT = 299.8                # nm / fs
EPS0 = 0.0553                # e^2 / (eV nm)
SCRIPT_ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = SCRIPT_ROOT.parents[1]/"results"/"appendix_e"


@dataclass(frozen=True)
class Parameters:
    gamma: float = 1.4
    beta: float = 0.7
    g_eV: float = 0.1
    delta_eV: float = 0.1
    transition_eV: float = 1.4
    requested_dx_nm: float = 0.5
    photon_max: int = 20
    screening_nm_inverse: float = 0.1
    softening_nm: float = 10.0

    @property
    def q(self):
        return self.transition_eV / (HBAR*self.beta*LIGHT)

    @property
    def wavelength(self):
        return 2*np.pi/self.q

    @property
    def D(self):
        return HBAR**2/(self.gamma**3*ME)

    @property
    def C0(self):
        return 1/(4*np.pi*EPS0*self.gamma**2)

    @property
    def cell_points(self):
        # Commensurate with both a half cell and a full cell.
        return max(8, 2*int(round(self.wavelength/self.requested_dx_nm/2)))

    @property
    def dx(self):
        return self.wavelength/self.cell_points

    @property
    def hopping(self):
        return self.D/self.dx**2


def progress(phase, **values):
    print(json.dumps({"phase": phase, **values}, ensure_ascii=False), flush=True)


def path_kinetic(count, hopping, boundary="dirichlet"):
    """Positive second-difference kinetic matrix in the sampled coordinates."""
    if count < 2:
        raise ValueError("At least two spatial sites are required")
    diagonal = np.full(count, 2*hopping)
    if boundary == "neumann":
        diagonal[[0, -1]] = hopping
    elif boundary == "upper":
        diagonal[[0, -1]] = 3*hopping
    elif boundary != "dirichlet":
        raise ValueError("Unknown path boundary")
    return sparse.diags([-hopping*np.ones(count-1), diagonal,
                         -hopping*np.ones(count-1)], [-1, 0, 1], format="csr")


def fock_operators(photon_max):
    count = photon_max+1
    n = np.arange(count, dtype=float)
    ladder = np.sqrt(np.arange(1, count, dtype=float))
    b = sparse.diags([ladder, ladder], [-1, 1], shape=(count, count), format="csr")
    return n, b, sparse.eye(count, format="csr")


def coulomb(r, parameters):
    return (parameters.C0*np.exp(-parameters.screening_nm_inverse*np.abs(r))
            / np.sqrt(r*r+parameters.softening_nm**2))


def assemble_on_grid(r, parameters, kinetic, include_coulomb):
    """r-major ordering: index(r_j,n)=j*(photon_max+1)+n."""
    n, b, photon_identity = fock_operators(parameters.photon_max)
    e_n = parameters.delta_eV*n+parameters.D*parameters.q**2*n*n/4
    diagonal_r = coulomb(r, parameters) if include_coulomb else np.zeros(len(r))
    coupling = 2*parameters.g_eV*np.cos(parameters.q*r/2)
    spatial_identity = sparse.eye(len(r), format="csr")
    result = sparse.kron(kinetic, photon_identity, format="csr")
    result += sparse.kron(spatial_identity, sparse.diags(e_n), format="csr")
    result += sparse.kron(sparse.diags(diagonal_r), photon_identity, format="csr")
    result += sparse.kron(sparse.diags(coupling), b, format="csr")
    return result.tocsr()


def half_axis_matrix(parameters, length_in_cells):
    intervals = int(round(parameters.cell_points*length_in_cells))
    r = parameters.dx*np.arange(1, intervals, dtype=float)
    kinetic = path_kinetic(len(r), parameters.hopping, "dirichlet")
    return r, assemble_on_grid(r, parameters, kinetic, True)


def cell_matrix(parameters, boundary="neumann", theta=None):
    """Asymptotic cell; theta is the Bloch phase after a parity translation."""
    r = -parameters.wavelength/2+parameters.dx*np.arange(parameters.cell_points)
    if theta is None:
        kinetic = path_kinetic(len(r), parameters.hopping, boundary)
        return r, assemble_on_grid(r, parameters, kinetic, False)
    # Start from the graph/Neumann operator and add the positive wrap-edge form.
    kinetic = path_kinetic(len(r), parameters.hopping, "neumann")
    result = assemble_on_grid(r, parameters, kinetic, False)
    pcount = parameters.photon_max+1
    n = np.arange(pcount)
    first = n
    last = (len(r)-1)*pcount+n
    phase = np.exp(1j*theta)
    if abs(phase.imag) < 1e-14:
        phase = float(phase.real)
    parity = (-1.0)**n
    data = np.concatenate((np.full(pcount, parameters.hopping),
                           np.full(pcount, parameters.hopping),
                           -parameters.hopping*phase*parity,
                           -parameters.hopping*np.conj(phase)*parity))
    rows = np.concatenate((first, last, last, first))
    columns = np.concatenate((first, last, first, last))
    wrap = sparse.coo_matrix((data, (rows, columns)), shape=result.shape).tocsr()
    return r, (result+wrap).tocsr()


def eigenpairs(matrix, count, sigma, tolerance, maxiter, label):
    """Return sorted shift-invert eigenpairs with independently checked residuals."""
    begin = time.monotonic()
    if count >= matrix.shape[0]-1:
        raise ValueError("Requested eigenpair count is too large for sparse eigsh")
    progress("eigensolve_started", label=label, dimension=matrix.shape[0],
             nnz=matrix.nnz, count=count, sigma_eV=float(sigma))
    # Deterministic starting vector avoids different random starts on refinements.
    generator = np.random.default_rng(3107)
    v0 = generator.standard_normal(matrix.shape[0])
    try:
        values, vectors = eigsh(matrix, k=count, sigma=sigma, which="LM",
                                tol=tolerance, maxiter=maxiter,
                                ncv=min(matrix.shape[0], max(2*count+8, 32)), v0=v0)
    except ArpackNoConvergence as error:
        progress("eigensolve_failed", label=label,
                 converged_count=len(error.eigenvalues))
        raise
    order = np.argsort(values)
    values, vectors = values[order].real, vectors[:, order]
    residuals = np.linalg.norm(matrix@vectors-vectors*values[None, :], axis=0)
    orthogonality = np.linalg.norm(vectors.conj().T@vectors-np.eye(len(values)), ord=2)
    info = {"label": label, "dimension": matrix.shape[0], "nnz": matrix.nnz,
            "sigma_eV": float(sigma), "energies_eV": values.tolist(),
            "absolute_residuals_eV": residuals.tolist(),
            "orthogonality_error": float(orthogonality),
            "elapsed_seconds": time.monotonic()-begin}
    progress("eigensolve_completed", label=label,
             elapsed_seconds=info["elapsed_seconds"],
             energy_min_eV=float(values.min()), energy_max_eV=float(values.max()),
             maximum_residual_eV=float(residuals.max()))
    return values, vectors, residuals, info


def state_metrics(r, vector, parameters, well_edge, tail_width):
    amplitudes = vector.reshape(len(r), parameters.photon_max+1)
    weights = np.sum(np.abs(amplitudes)**2, axis=1)
    total = float(weights.sum())
    weights /= total
    mean = float(np.dot(r, weights))
    std = float(np.sqrt(np.dot((r-mean)**2, weights)))
    ipr = float(np.sum(weights**2)/parameters.dx)
    photons = np.sum(np.abs(amplitudes)**2, axis=0)/total
    return {
        "euclidean_norm_squared": total,
        "P_r_below_half_wavelength": float(weights[r < well_edge].sum()),
        "P_r_above_half_wavelength": float(weights[r >= well_edge].sum()),
        "outer_boundary_tail_probability": float(weights[r > r[-1]-tail_width].sum()),
        "outer_tail_width_nm": float(tail_width),
        "mean_r_nm": mean, "std_r_nm": std,
        "IPR_nm_inverse": ipr, "participation_length_nm": 1/ipr,
        "photon_probabilities": photons.tolist(),
        "mean_photon_number": float(np.dot(np.arange(len(photons)), photons)),
        "last_photon_probability": float(photons[-1]),
    }, weights/parameters.dx


def classify_energy(energy, residual, bounds, guard):
    lower = np.asarray(bounds["neumann"]["energies_eV"])
    upper = np.asarray(bounds["upper"]["energies_eV"])
    left = np.minimum(lower, upper)-guard
    right = np.maximum(lower, upper)+guard
    overlapping = np.flatnonzero((energy+residual >= left)
                                & (energy-residual <= right))
    # Any higher rank has lambda_theta >= the last computed lower eigenvalue.
    covered_below_next_unknown_rank = bool(energy+residual < lower[-1]-guard)
    if len(overlapping):
        status = "overlaps_finite_grid_all_theta_enclosure"
        distance = 0.0
    elif covered_below_next_unknown_rank:
        status = "outside_enclosures_in_covered_finite_grid_energy_range"
        distance = float(np.min(np.minimum(np.abs(energy-left), np.abs(energy-right))))
    else:
        status = "insufficient_computed_eigenranks_for_this_energy"
        distance = None
    return {
        "status": status,
        "overlapping_ranks_1_based": (overlapping+1).tolist(),
        "covered_below_uncomputed_ranks": covered_below_next_unknown_rank,
        "distance_to_nearest_widened_enclosure_eV": distance,
        "scope": "Finite spatial grid and finite Fock cutoff only; numerical Ritz residual checks are not a validated infinite-dimensional spectral certificate.",
    }


def save_json(path, result):
    # A readable checkpoint remains available if a later sparse factorization fails.
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False)+"\n",
                    encoding="utf-8")


def run(parameters, args):
    begin = time.monotonic()
    outdir = Path(args.outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    prefix = args.prefix or f"spectral_gap_{args.variant}"
    destination = outdir/f"{prefix}.json"
    lower_bound = -4*parameters.g_eV**2/parameters.delta_eV
    sigma = args.sigma if args.sigma is not None else lower_bound-0.005
    if not sigma < lower_bound:
        raise ValueError("The lowest-spectrum sigma must lie below -4*g^2/delta")
    result = {
        "schema": "full_K0_static_spectral_diagnostics_v1",
        "variant": args.variant,
        "status": "started",
        "parameters": {**asdict(parameters), "hbar_eV_fs": HBAR,
                       "electron_mass_eV_fs2_nm2": ME, "light_nm_fs": LIGHT,
                       "epsilon0_e2_per_eV_nm": EPS0,
                       "q_nm_inverse": parameters.q,
                       "wavelength_nm": parameters.wavelength,
                       "actual_dx_nm": parameters.dx,
                       "cell_points": parameters.cell_points,
                       "D_eV_nm2": parameters.D,
                       "kinetic_hopping_eV": parameters.hopping,
                       "C0_eV_nm": parameters.C0,
                       "K_nm_inverse": 0.0},
        "model": {
            "Hamiltonian": "-D*d_r^2 + V_C(r) + delta*n + D*q^2*n^2/4 + 2*g*cos(q*r/2)*(a+a_dagger)",
            "Coulomb": "C0*exp(-0.1*abs(r))/sqrt(r^2+10^2)",
            "half_axis_boundary": "Dirichlet at r=0 and at finite outer box; odd orbital sector",
            "asymptotic_cell": "[-lambda/2,lambda/2) sampled without V_C",
            "Bloch_wrap": "T*||x_last-exp(i*theta)*diag((-1)^n)*x_first||^2",
            "energy_reference": "Full moving-frame K=0 energy; photon self shift is retained",
            "gamma_choice": "Declared gamma=1.4 by default, as in the original strong-coupling parameters; not silently recomputed from beta",
        },
        "numerical_plan": {"candidate_count": args.candidates, "band_ranks": args.bands,
                           "near_count": args.near_count, "tolerance": args.tol,
                           "lowest_sigma_eV": sigma, "near_sigma_offset_eV": args.sigma_offset,
                           "tail_width_nm": args.tail_width,
                           "shift_invert": True},
        "limitations": [
            "Prescribed uniform lossless one-mode, fixed N=2 model; no realistic optical geometry or many-electron calculation.",
            "The screened softened Coulomb kernel is the legacy model, not a unified retarded electromagnetic environment.",
            "Negative finite-box energy does not imply a bound state: the asymptotic background is periodic and its continuum starts below zero.",
            "A repulsive defect may support a state in a periodic spectral gap; energy, localization, box dependence, dx and Fock cutoff must be checked together.",
            "All-theta matrix brackets apply exactly to the declared finite grid/Fock matrix. Their numerical eigenpairs and extensions do not prove the continuum infinite-Fock spectrum.",
            "Theta=0,pi eigenpairs check the brackets; they are not assumed to locate every band extremum.",
            "No loss, time-dependent preparation, photon-mode isolation, or dynamical survival claim is inferred from this static spectrum.",
        ],
    }
    arrays = {}
    save_json(destination, result)
    progress("configuration", variant=args.variant, **result["parameters"])

    r, matrix = half_axis_matrix(parameters, 0.5)
    values, vectors, residuals, information = eigenpairs(
        matrix, args.candidates, sigma, args.tol, args.maxiter, "candidate_half_cell")
    candidate_records = []
    for index, (energy, residual) in enumerate(zip(values, residuals)):
        metrics, density = state_metrics(r, vectors[:, index], parameters,
                                         parameters.wavelength/2, args.tail_width)
        candidate_records.append({"rank_1_based": index+1, "energy_eV": float(energy),
                                  "absolute_residual_eV": float(residual), **metrics})
        arrays[f"candidate_{index+1}_density_nm_inverse"] = density
    result["half_cell_candidates"] = {**information, "length_nm": parameters.wavelength/2,
                                      "states": candidate_records,
                                      "note": "P(r<lambda/2)=1 by construction here; localization requires the extended boxes."}
    arrays["candidate_r_nm"] = r
    arrays["candidate_energies_eV"] = values
    arrays["candidate_vectors"] = vectors
    result["status"] = "candidate_complete"
    save_json(destination, result)
    del matrix, vectors

    bounds = {}
    maximum_cell_residual = 0.0
    for boundary in ["neumann", "upper"]:
        _, matrix = cell_matrix(parameters, boundary)
        cell_values, cell_vectors, cell_residuals, information = eigenpairs(
            matrix, args.bands, sigma, args.tol, args.maxiter, f"asymptotic_{boundary}")
        bounds[boundary] = information
        maximum_cell_residual = max(maximum_cell_residual, float(cell_residuals.max()))
        arrays[f"asymptotic_{boundary}_energies_eV"] = cell_values
        arrays[f"asymptotic_{boundary}_residuals_eV"] = cell_residuals
        del matrix, cell_vectors
    for theta, name in [(0.0, "theta_0"), (np.pi, "theta_pi")]:
        cell_r, matrix = cell_matrix(parameters, theta=theta)
        theta_values, theta_vectors, theta_residuals, information = eigenpairs(
            matrix, args.bands, sigma, args.tol, args.maxiter, f"asymptotic_{name}")
        bounds[name] = information
        maximum_cell_residual = max(maximum_cell_residual, float(theta_residuals.max()))
        arrays[f"asymptotic_{name}_energies_eV"] = theta_values
        arrays[f"asymptotic_{name}_residuals_eV"] = theta_residuals
        del matrix, theta_vectors
    arrays["asymptotic_r_nm"] = cell_r
    guard = max(args.guard, 10*maximum_cell_residual)
    lo = np.asarray(bounds["neumann"]["energies_eV"])
    hi = np.asarray(bounds["upper"]["energies_eV"])
    widths = hi-lo
    theta_checks = {}
    for name in ["theta_0", "theta_pi"]:
        theta_values = np.asarray(bounds[name]["energies_eV"])
        theta_checks[name] = {
            "all_ranks_within_bounds_with_numerical_guard": bool(np.all(
                (theta_values >= lo-guard) & (theta_values <= hi+guard))),
            "maximum_lower_violation_eV": float(max(0, np.max(lo-theta_values))),
            "maximum_upper_violation_eV": float(max(0, np.max(theta_values-hi))),
        }
    result["asymptotic_enclosures"] = {
        **bounds, "numerical_guard_eV": guard,
        "raw_enclosure_widths_eV": widths.tolist(),
        "width_resolved_above_guard": (widths > 2*guard).tolist(),
        "theta_checks": theta_checks,
        "bracket_derivation": "0 <= T*||x_last-exp(i theta)*P*x_first||^2 <= 2*T*(||x_first||^2+||x_last||^2); the min-max principle gives lambda_N(rank) <= lambda_theta(rank) <= lambda_upper(rank).",
        "width_interpretation": "An enclosure width is an upper bound on that finite-matrix band's range, not its measured bandwidth. Widths at numerical resolution remain unresolved.",
        "scope": "One declared finite dx/Fock cutoff, all Bloch theta. Compare independent refinements; no infinite-dimensional guarantee.",
    }
    for candidate in candidate_records:
        candidate["asymptotic_energy_test"] = classify_energy(
            candidate["energy_eV"], candidate["absolute_residual_eV"], bounds, guard)
    result["status"] = "asymptotic_complete"
    save_json(destination, result)
    if not all(item["all_ranks_within_bounds_with_numerical_guard"]
               for item in theta_checks.values()):
        raise RuntimeError("Theta checks violate the variational brackets")

    extended = []
    for length_cells in [1.0, 2.0]:
        r, matrix = half_axis_matrix(parameters, length_cells)
        arrays[f"extended_{int(length_cells)}cell_r_nm"] = r
        box = {"length_in_cells": length_cells,
               "length_nm": length_cells*parameters.wavelength,
               "dimension": matrix.shape[0], "candidate_searches": []}
        for candidate in candidate_records:
            rank = candidate["rank_1_based"]
            target = candidate["energy_eV"]
            near_sigma = target+args.sigma_offset
            near_values, near_vectors, near_residuals, information = eigenpairs(
                matrix, args.near_count, near_sigma, args.tol, args.maxiter,
                f"extended_{int(length_cells)}cell_candidate_{rank}")
            states = []
            densities = []
            for index, (energy, residual) in enumerate(zip(near_values, near_residuals)):
                metrics, density = state_metrics(r, near_vectors[:, index], parameters,
                                                 parameters.wavelength/2, args.tail_width)
                states.append({"eigenpair_index": index,
                               "energy_eV": float(energy),
                               "distance_to_half_cell_candidate_eV": float(abs(energy-target)),
                               "absolute_residual_eV": float(residual), **metrics,
                               "asymptotic_energy_test": classify_energy(
                                   energy, residual, bounds, guard)})
                densities.append(density)
            localized = [index for index, state in enumerate(states)
                         if state["P_r_below_half_wavelength"] >= args.localization_floor]
            if localized:
                selected = min(localized, key=lambda index: abs(near_values[index]-target))
                selection_rule = "closest_energy_among_states_above_declared_first_cell_probability_floor"
            else:
                selected = int(np.argmax([state["P_r_below_half_wavelength"] for state in states]))
                selection_rule = "maximum_first_cell_probability_fallback_no_state_passed_floor"
            search = {**information, "candidate_rank_1_based": rank,
                      "half_cell_candidate_energy_eV": target,
                      "localization_probability_floor": args.localization_floor,
                      "selected_index": selected, "selection_rule": selection_rule,
                      "states": states,
                      "note": "This selection is a diagnostic, not automatic identification of a bound state."}
            box["candidate_searches"].append(search)
            key = f"extended_{int(length_cells)}cell_candidate_{rank}"
            arrays[f"{key}_energies_eV"] = near_values
            arrays[f"{key}_residuals_eV"] = near_residuals
            arrays[f"{key}_densities_nm_inverse"] = np.asarray(densities)
            arrays[f"{key}_selected_vector"] = near_vectors[:, selected]
            del near_vectors
            result["extended_boxes"] = [*extended, box]
            save_json(destination, result)
        extended.append(box)
        del matrix
    result["extended_boxes"] = extended
    comparison = []
    for candidate in candidate_records:
        rank = candidate["rank_1_based"]
        selected_states = []
        for box in extended:
            search = next(item for item in box["candidate_searches"]
                          if item["candidate_rank_1_based"] == rank)
            selected_states.append(search["states"][search["selected_index"]])
        first, second = selected_states
        comparison.append({
            "candidate_rank_1_based": rank,
            "half_cell_energy_eV": candidate["energy_eV"],
            "lambda_box_energy_eV": first["energy_eV"],
            "two_lambda_box_energy_eV": second["energy_eV"],
            "selected_energy_change_eV": second["energy_eV"]-first["energy_eV"],
            "first_cell_probability_lambda": first["P_r_below_half_wavelength"],
            "first_cell_probability_two_lambda": second["P_r_below_half_wavelength"],
            "IPR_lambda_nm_inverse": first["IPR_nm_inverse"],
            "IPR_two_lambda_nm_inverse": second["IPR_nm_inverse"],
            "outer_tail_lambda": first["outer_boundary_tail_probability"],
            "outer_tail_two_lambda": second["outer_boundary_tail_probability"],
            "two_lambda_asymptotic_energy_test": second["asymptotic_energy_test"],
            "note": "State selection may switch between eigenstates; inspect stored densities and selections before claiming continuity.",
        })
    result["box_comparison"] = comparison
    result["status"] = "complete"
    result["elapsed_seconds"] = time.monotonic()-begin
    npz_path = outdir/f"{prefix}.npz"
    np.savez_compressed(npz_path, **arrays)
    result["npz_file"] = npz_path.name
    result["stored_vector_normalization"] = "Euclidean sum|v|^2=1; physical amplitude is v/sqrt(dx); densities integrate with dx."
    save_json(destination, result)
    progress("complete", json_file=str(destination), npz_file=str(npz_path),
             elapsed_seconds=result["elapsed_seconds"])
    return result


def self_test():
    """Only very small dense matrices; independent assembly checks every link."""
    parameters = Parameters(requested_dx_nm=100.0, photon_max=3)
    r = np.arange(1, 5)*0.5
    hopping = parameters.D/0.5**2
    actual = assemble_on_grid(r, parameters,
                              path_kinetic(len(r), hopping, "dirichlet"), True).toarray()
    count = parameters.photon_max+1
    expected = np.zeros_like(actual)
    for j, coordinate in enumerate(r):
        for n in range(count):
            index = j*count+n
            expected[index, index] = (2*hopping+coulomb(np.array([coordinate]), parameters)[0]
                + parameters.delta_eV*n+parameters.D*parameters.q**2*n*n/4)
            if j+1 < len(r):
                expected[index, index+count] = -hopping
                expected[index+count, index] = -hopping
            if n+1 < count:
                link = 2*parameters.g_eV*np.cos(parameters.q*coordinate/2)*np.sqrt(n+1)
                expected[index, index+1] = link
                expected[index+1, index] = link
    assembly_error = float(np.max(np.abs(actual-expected)))
    hermitian_error = float(np.max(np.abs(actual-actual.conj().T)))
    # The default adjusted cell is small (eight points) in this self-test.
    _, neumann = cell_matrix(parameters, "neumann")
    _, upper = cell_matrix(parameters, "upper")
    neumann, upper = neumann.toarray(), upper.toarray()
    lower_values = np.linalg.eigvalsh(neumann)
    upper_values = np.linalg.eigvalsh(upper)
    checks = []
    for theta in [0.0, np.pi, 0.713]:
        _, periodic = cell_matrix(parameters, theta=theta)
        periodic = periodic.toarray()
        values = np.linalg.eigvalsh(periodic)
        wrap_psd_min = float(np.linalg.eigvalsh(periodic-neumann).min())
        upper_difference_psd_min = float(np.linalg.eigvalsh(upper-periodic).min())
        first = np.arange(count)
        last = (parameters.cell_points-1)*count+first
        expected_wrap = -parameters.hopping*np.exp(1j*theta)*(-1.0)**first
        wrap_error = float(np.max(np.abs(periodic[last, first]-expected_wrap)))
        checks.append({"theta": theta,
                       "hermitian_error": float(np.max(np.abs(periodic-periodic.conj().T))),
                       "wrap_link_error": wrap_error,
                       "wrap_psd_min_eigenvalue_eV": wrap_psd_min,
                       "upper_minus_periodic_psd_min_eigenvalue_eV": upper_difference_psd_min,
                       "rank_lower_violation_eV": float(max(0, np.max(lower_values-values))),
                       "rank_upper_violation_eV": float(max(0, np.max(values-upper_values)))})
    n, b, _ = fock_operators(24)
    local = np.diag(parameters.delta_eV*n)+2*parameters.g_eV*b.toarray()
    local_error = float(abs(np.linalg.eigvalsh(local)[0]+4*parameters.g_eV**2/parameters.delta_eV))
    errors = [assembly_error, hermitian_error, local_error]
    for check in checks:
        errors.extend([check["hermitian_error"], check["wrap_link_error"],
                       max(0, -check["wrap_psd_min_eigenvalue_eV"]),
                       max(0, -check["upper_minus_periodic_psd_min_eigenvalue_eV"]),
                       check["rank_lower_violation_eV"], check["rank_upper_violation_eV"]])
    result = {"self_test": "PASS" if max(errors) < 1e-9 else "FAIL",
              "independent_full_matrix_assembly_max_error_eV": assembly_error,
              "half_axis_hermitian_max_error_eV": hermitian_error,
              "cell_points": parameters.cell_points,
              "cell_fock_dimension": count,
              "cell_checks": checks,
              "local_displaced_oscillator_ground_error_photon_max24_eV": local_error,
              "normalization_convention": "Euclidean eigenvectors; probability density=sum_n|v_jn|^2/dx",
              "coupling_check": "r neighbors preserve n with -D/dx^2; n neighbors preserve r with 2*g*cos(q*r/2)*sqrt(n+1)",
              "scope": "Small algebraic matrix checks only; no production spectral calculation."}
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if result["self_test"] != "PASS":
        raise RuntimeError("Small matrix self-test failed")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--variant", choices=["base", "refine"], default="base")
    parser.add_argument("--outdir", default=str(DEFAULT_RESULTS))
    parser.add_argument("--prefix", default=None)
    parser.add_argument("--dx", type=float, default=None)
    parser.add_argument("--photon-max", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=1.4)
    parser.add_argument("--beta", type=float, default=0.7)
    parser.add_argument("--g", type=float, default=0.1)
    parser.add_argument("--delta", type=float, default=0.1)
    parser.add_argument("--candidates", type=int, default=3)
    parser.add_argument("--bands", type=int, default=20)
    parser.add_argument("--near-count", type=int, default=12)
    parser.add_argument("--tol", type=float, default=1e-10)
    parser.add_argument("--maxiter", type=int, default=2000)
    parser.add_argument("--sigma", type=float, default=None)
    parser.add_argument("--sigma-offset", type=float, default=2e-6)
    parser.add_argument("--guard", type=float, default=1e-10)
    parser.add_argument("--tail-width", type=float, default=40.0)
    parser.add_argument("--localization-floor", type=float, default=0.5)
    args = parser.parse_args(argv)
    if args.variant == "refine":
        dx, photon_max = 0.25, 24
    else:
        dx, photon_max = 0.5, 20
    parameters = Parameters(gamma=args.gamma, beta=args.beta, g_eV=args.g,
                            delta_eV=args.delta,
                            requested_dx_nm=args.dx if args.dx is not None else dx,
                            photon_max=args.photon_max if args.photon_max is not None else photon_max)
    if parameters.delta_eV <= 0 or parameters.gamma <= 0 or not 0 < parameters.beta < 1:
        parser.error("Positive delta/gamma and 0<beta<1 are required")
    if parameters.requested_dx_nm <= 0 or parameters.photon_max < 1:
        parser.error("Positive dx and photon_max>=1 are required")
    if min(args.candidates, args.bands, args.near_count) < 1:
        parser.error("All eigenpair counts must be positive")
    if args.guard <= 0 or args.tol <= 0 or args.maxiter < 1 or args.tail_width <= 0:
        parser.error("Positive guard, tol, maxiter, tail-width are required")
    if not 0 < args.localization_floor <= 1:
        parser.error("localization-floor must be in (0,1]")
    return args, parameters


def main(argv=None):
    args, parameters = parse_args(argv)
    with threadpool_limits(limits=1):
        if args.self_test:
            self_test()
        else:
            run(parameters, args)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        progress("fatal_error", error_type=type(error).__name__, message=str(error))
        raise
