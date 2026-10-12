"""Sixth-order effective relative-coordinate backend with odd boundary reflection.

Public interface:
    op, center, scale = build_operator(potentials, dx)  # (batch,nr)
    psi = propagate(psi, op, center, scale, tau_fs, cache)

The default backend is compiled C++/OpenMP. Select QED_ODD6_LIBRARY if the
library is elsewhere. An explicit NumPy reference backend is available for
small independent checks, not as an implicit production fallback.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
from pathlib import Path
import sys

import numpy as np
from numpy.ctypeslib import ndpointer

from model import D, HBAR, chebyshev_coefficients

DIAGONAL_COEFFICIENT = 49. / 18.
OFF_COEFFICIENTS = (-1.5, .15, -1. / 90.)
_REAL_VECTOR = ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
_LIBRARIES = {}


def library_path():
    selected = os.environ.get("QED_ODD6_LIBRARY")
    if selected:
        return Path(selected).expanduser().absolute()
    suffix = ".dll" if os.name == "nt" else ".so"
    return Path(__file__).absolute().with_name("native_odd_sixth" + suffix)


def load_native_library():
    path = library_path()
    if not path.is_file():
        raise RuntimeError(f"Sixth-order library missing: {path}. Build native_odd_sixth.cpp with "
                           "g++ -O3 -std=c++17 -fPIC -shared -fopenmp; use --numpy-self-test only for a small reference check.")
    key = str(path)
    if key not in _LIBRARIES:
        lib = ctypes.CDLL(key)
        common = [ctypes.c_size_t, ctypes.c_size_t, _REAL_VECTOR, ctypes.c_double, _REAL_VECTOR]
        lib.qed_odd6_apply.argtypes = common + [_REAL_VECTOR]
        lib.qed_odd6_apply.restype = ctypes.c_int
        lib.qed_odd6_chebyshev.argtypes = common + [_REAL_VECTOR, ctypes.c_size_t, _REAL_VECTOR]
        lib.qed_odd6_chebyshev.restype = ctypes.c_int
        _LIBRARIES[key] = lib
    return _LIBRARIES[key]


def _check_status(status):
    if status:
        reason = {-1: "invalid dimensions/pointer", -2: "input/output alias",
                  -3: "native allocation failure", -4: "unexpected native exception"}.get(status, "unknown")
        raise RuntimeError(f"Sixth-order C++ status {status}: {reason}")


class _BaseOperator:
    def __init__(self, diagonal, hop):
        self.diagonal = np.ascontiguousarray(diagonal, dtype=np.float64)
        self.hop = float(hop)
        if self.diagonal.ndim != 2 or min(self.diagonal.shape) < 1:
            raise ValueError("diagonal must have nonempty shape (batch,nr)")
        if not (np.isfinite(self.diagonal).all() and np.isfinite(self.hop)):
            raise ValueError("operator coefficients must be finite")
        self.shape = self.diagonal.shape
        self.kinetic_order = 6
        self.boundary = "odd reflection at r=0,L, with zero endpoint values"

    def _state(self, state):
        state = np.ascontiguousarray(state, dtype=np.complex128)
        if state.shape != self.shape or not np.isfinite(state).all():
            raise ValueError(f"Expected finite state shape {self.shape}, got {state.shape}")
        return state


class NativeOdd6Operator(_BaseOperator):
    def __init__(self, diagonal, hop):
        super().__init__(diagonal, hop)
        self.lib = load_native_library()
        self.backend = "C++ OpenMP sixth-order odd-reflection stencil"

    def __call__(self, state):
        state = self._state(state)
        out = np.empty_like(state)
        _check_status(self.lib.qed_odd6_apply(*self.shape, self.diagonal.ravel(), self.hop,
                                            state.view(np.float64).ravel(), out.view(np.float64).ravel()))
        return out

    def polynomial(self, state, coefficients):
        state = self._state(state)
        coefficients = np.ascontiguousarray(coefficients, dtype=np.complex128)
        if coefficients.ndim != 1 or not len(coefficients) or not np.isfinite(coefficients).all():
            raise ValueError("nonempty finite complex Chebyshev coefficients required")
        out = np.empty_like(state)
        _check_status(self.lib.qed_odd6_chebyshev(*self.shape, self.diagonal.ravel(), self.hop,
            state.view(np.float64).ravel(), coefficients.view(np.float64).ravel(), len(coefficients),
            out.view(np.float64).ravel()))
        return out


class NumpyOdd6Operator(_BaseOperator):
    """Explicit small-check reference, with no compiled-library dependency."""
    def __init__(self, diagonal, hop):
        super().__init__(diagonal, hop)
        self.backend = "NumPy sixth-order odd-reflection reference"
        nr = self.shape[-1]
        N = nr + 1
        j = np.arange(1, N)
        self.neighbors = []
        for distance, coefficient in enumerate(OFF_COEFFICIENTS, start=1):
            for offset in (-distance, distance):
                wrapped = (j + offset) % (2 * N)
                reflected = np.where(wrapped < N, wrapped, 2 * N - wrapped)
                sign = np.where(wrapped < N, 1., -1.)
                sign[(wrapped == 0) | (wrapped == N)] = 0.
                index = np.clip(reflected - 1, 0, nr - 1)
                self.neighbors.append((index, coefficient * sign))

    def __call__(self, state):
        state = self._state(state)
        out = self.diagonal * state
        for index, coefficient in self.neighbors:
            out += self.hop * coefficient * state[:, index]
        return out

    def polynomial(self, state, coefficients):
        previous = self._state(state)
        result = coefficients[0] * previous
        if len(coefficients) == 1:
            return result
        current = self(previous)
        result += coefficients[1] * current
        for coefficient in coefficients[2:]:
            following = 2 * self(current) - previous
            result += coefficient * following
            previous, current = current, following
        return result


def build_operator(potentials, dx, *, backend="native"):
    """Conservative bounds include reflected diagonal/off-diagonal terms.

    Reflection does not eliminate a stencil coefficient's contribution to
    the triangle bound, including when it returns to the same grid point.
    Therefore diagonal +/- 2*sum(abs(off))*D/dx**2 encloses all case spectra.
    """
    potentials = np.ascontiguousarray(potentials, dtype=np.float64)
    dx = float(dx)
    if potentials.ndim != 2 or min(potentials.shape) < 1 or dx <= 0 or \
            not np.isfinite(dx) or not np.isfinite(potentials).all():
        raise ValueError("finite nonempty (batch,nr) potentials and positive dx required")
    hop = D / dx**2
    diagonal = DIAGONAL_COEFFICIENT * hop + potentials
    radius = 2 * sum(abs(c) for c in OFF_COEFFICIENTS) * hop
    guard = 1e-9
    low = float(np.min(diagonal) - radius - guard)
    high = float(np.max(diagonal) + radius + guard)
    center, scale = (low + high) / 2, (high - low) / 2
    if backend not in ("native", "numpy"):
        raise ValueError("backend must be 'native' or explicitly 'numpy'")
    operator_class = NativeOdd6Operator if backend == "native" else NumpyOdd6Operator
    op = operator_class((diagonal - center) / scale, hop / scale)
    op.bounds_eV = (low, high)
    op.dx_nm = dx
    return op, center, scale


def propagate(psi, op, center, scale, tau, cache):
    """Apply the polynomial, then the scalar energy phase exactly once."""
    tau, scale, center = float(tau), float(scale), float(center)
    if tau < 0 or scale <= 0 or not all(np.isfinite(v) for v in (tau, scale, center)):
        raise ValueError("finite nonnegative tau and positive scale required")
    state = op._state(psi)
    if tau == 0:
        return state.copy()
    key = (scale, tau)
    if key not in cache:
        cache[key] = chebyshev_coefficients(scale, tau)
    coefficients, _ = cache[key]
    return op.polynomial(state, coefficients) * np.exp(-1j * center * tau / HBAR)


propagate_chebyshev = propagate


def kinetic_sine_eigenvalue(theta, dx):
    theta = np.asarray(theta, dtype=np.float64)
    return D / dx**2 * (DIAGONAL_COEFFICIENT - 3 * np.cos(theta)
                       + .3 * np.cos(2 * theta) - np.cos(3 * theta) / 45.)


def self_test(backend="native"):
    """Small tests use a sine-basis matrix independent of stencil reflection."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.linalg import expm_multiply

    sine_errors = []
    for nr in (1, 2, 8, 31):
        dx = .5
        j = np.arange(1, nr + 1)
        potential = .013
        op, center, scale = build_operator(np.full((1, nr), potential), dx, backend=backend)
        for m in range(1, nr + 1):
            theta = m * np.pi / (nr + 1)
            wave = np.sin(theta * j).astype(complex)[None, :]
            wave /= np.sqrt(dx * np.sum(abs(wave)**2))
            expected = (kinetic_sine_eigenvalue(theta, dx) + potential) * wave
            actual = scale * op(wave) + center * wave
            sine_errors.append(float(np.sqrt(dx * np.sum(abs(actual - expected)**2))))
    nr, batch, dx, tau = 32, 3, .5, 1.2
    j = np.arange(1, nr + 1)
    modes = np.arange(1, nr + 1)
    orthogonal = np.sqrt(2 / (nr + 1)) * np.sin(np.pi * j[:, None] * modes / (nr + 1))
    kinetic = (orthogonal * kinetic_sine_eigenvalue(np.pi * modes / (nr + 1), dx)) @ orthogonal.T
    r = dx * j
    potentials = np.array([.03 * np.cos(.15 * r), .01 * r, .02 * np.sin(.2 * r)])
    op, center, scale = build_operator(potentials, dx, backend=backend)
    rng = np.random.default_rng(4316)
    initial = rng.normal(size=(batch, nr)) + 1j * rng.normal(size=(batch, nr))
    initial /= np.sqrt(dx * np.sum(abs(initial)**2, axis=-1))[:, None]
    evolved = propagate(initial, op, center, scale, tau, {})
    matrix_errors, propagation_errors, energies = [], [], []
    for b in range(batch):
        matrix = kinetic + np.diag(potentials[b])
        native_hpsi = scale * op(initial)[b] + center * initial[b]
        matrix_errors.append(float(np.sqrt(dx * np.sum(abs(native_hpsi - matrix @ initial[b])**2))))
        exact = expm_multiply((-1j * tau / HBAR) * csr_matrix(matrix), initial[b])
        propagation_errors.append(float(np.sqrt(dx * np.sum(abs(evolved[b] - exact)**2))))
        energies.append(float(np.linalg.eigvalsh(matrix).min()))
    norm_error = float(np.max(abs(dx * np.sum(abs(evolved)**2, axis=-1) - 1)))
    single_coefficient_error = float(np.max(abs(op.polynomial(initial, np.array([.7 + .2j]))
                                                - (.7 + .2j) * initial)))
    min_eig = min(energies)
    max_eig = max(float(np.linalg.eigvalsh(kinetic + np.diag(p)).max()) for p in potentials)
    bounds_ok = op.bounds_eV[0] < min_eig and op.bounds_eV[1] > max_eig
    result = {
        "backend": op.backend,
        "maximum_discrete_sine_mode_l2_error_eV": max(sine_errors),
        "sine_basis_matrix_apply_l2_errors_eV": matrix_errors,
        "sparse_exponential_l2_errors": propagation_errors,
        "norm_error": norm_error,
        "single_coefficient_error": single_coefficient_error,
        "bounds_enclose_test_matrix": bounds_ok,
        "points": nr, "batch_cases": batch, "tau_fs": tau,
        "scope": "Small finite-matrix/operator verification; not a spatial-convergence test of the panel dynamics.",
    }
    result["passed"] = max(sine_errors + matrix_errors + propagation_errors +
                           [norm_error, single_coefficient_error]) < 2e-11 and bool(bounds_ok)
    if not result["passed"]:
        raise AssertionError(json.dumps(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true", help="Check compiled C++/OpenMP backend")
    group.add_argument("--numpy-self-test", action="store_true", help="Check explicit NumPy reference only")
    args = parser.parse_args()
    print(json.dumps(self_test("numpy" if args.numpy_self_test else "native"), indent=2))
