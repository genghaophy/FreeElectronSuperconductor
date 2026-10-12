"""Calculate the final Fig. E1 spectrum or its cited numerical controls.

The explicit-photon Hamiltonian uses kappa=0.01 nm^-1 for Fig. E1.
This screening is different from the kappa=0.1 nm^-1 used in Fig. 3.
Production calculations are substantial; --self-test uses small matrices only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import solver as spectrum

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
DEFAULT_CASE = "spectral_gap_historical_V4_c_dx00625"


def run_case(config, outdir):
    cfg = dict(config)
    parameters = spectrum.Parameters(
        gamma=cfg["gamma"], beta=cfg["beta"], g_eV=cfg["g_eV"],
        delta_eV=cfg["delta_eV"], transition_eV=cfg["transition_eV"],
        requested_dx_nm=cfg["dx_nm"], photon_max=cfg["photon_max"],
        screening_nm_inverse=cfg["screening_nm_inverse"],
        softening_nm=cfg["softening_nm"],
    )
    args = argparse.Namespace(
        outdir=str(outdir), prefix=cfg["name"], variant="refine", sigma=None,
        candidates=cfg["candidates"], bands=cfg["bands"],
        near_count=cfg["near_count"], tol=cfg["tol"], maxiter=cfg["maxiter"],
        sigma_offset=cfg["sigma_offset"], guard=cfg["guard"],
        tail_width=cfg["tail_width"], localization_floor=cfg["localization_floor"],
    )
    original_save = spectrum.save_json

    def save_declared(path, result):
        result["model"]["Coulomb"] = (
            f"C0*exp(-{parameters.screening_nm_inverse}*abs(r))"
            f"/sqrt(r^2+{parameters.softening_nm}^2)"
        )
        result["parameter_authority"] = (
            "Final Appendix E Fig. E1: recovered Fig. 3c optical parameters; "
            "kappa=0.01 nm^-1 and rC=0.1 nm, distinct from current Fig. 3 screening."
        )
        result["case"] = cfg
        result["source_sha256"] = {
            Path(__file__).name: hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "solver.py": hashlib.sha256(Path(spectrum.__file__).read_bytes()).hexdigest(),
        }
        original_save(path, result)

    spectrum.save_json = save_declared
    try:
        with spectrum.threadpool_limits(limits=1):
            return spectrum.run(parameters, args)
    finally:
        spectrum.save_json = original_save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=HERE / "configs/e1_cases.json")
    parser.add_argument("--case", default=DEFAULT_CASE, help="Name in the case configuration")
    parser.add_argument("--all", action="store_true", help="Run final case and cited numerical controls")
    parser.add_argument("--outdir", type=Path, default=REPOSITORY / "results/appendix_e")
    parser.add_argument("--self-test", action="store_true", help="Small matrix checks; no production eigensolve")
    args = parser.parse_args()
    if args.self_test:
        with spectrum.threadpool_limits(limits=1):
            spectrum.self_test()
        return
    cases = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if not args.all:
        cases = [case for case in cases if case["name"] == args.case]
    if not cases:
        parser.error("No matching case in the supplied configuration")
    for config in cases:
        run_case(config, args.outdir.resolve())


if __name__ == "__main__":
    main()
