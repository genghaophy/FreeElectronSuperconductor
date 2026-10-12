"""Large-box exact off-sector plotting reference; no old result is changed."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
from pathlib import Path
import runpy
import time
import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT/"off_reference.py"
OUT = ROOT.parents[1]/"results/appendix_f"
NAME = "Fig3c_off_L8192_reference_20261011"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda:stream.read(8*1024*1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    global OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=OUT)
    parser.add_argument("--self-test", action="store_true", help="Small exact-sector equivalence check, no production simulation")
    args = parser.parse_args()
    if args.self_test:
        runpy.run_path(str(SOURCE))["self_test"]()
        return
    OUT = args.outdir
    OUT.mkdir(parents=True, exist_ok=True)
    report_path = OUT/(NAME+".json")
    assert not report_path.exists(), report_path
    m = runpy.run_path(str(SOURCE))
    cfg = m["default_config"]()
    cfg.update(name=NAME, relative_half_length_nm=8192., relative_dx_nm=.25,
               dt_fs=.5, sample_fs=5., post_fs=5000.)
    model = m["OffRelative"](cfg)
    t0, tf = -4., 7004.
    extras = [0., 2.5, 9., 50., 104., 250., 504., 1000., 2004., 5009., 5104., 5504., 7004.]
    targets = sorted(set([float(x) for x in np.arange(t0, tf, 5.) if x > t0]+extras))
    factor = int(round(1./model.dr))
    assert abs(factor*model.dr-1.) < 1e-12
    centers = model.r[model.positive].reshape(-1, factor).mean(axis=1)
    rows, densities = [], []
    max_mass_error = 0.
    max_float32_error = 0.
    started = time.perf_counter()
    def record(t):
        nonlocal max_mass_error, max_float32_error
        row, density, _, _ = model.observe(t, t-t0)
        binned = density.reshape(-1, factor).mean(axis=1)
        mass = model.dr*density.sum()
        max_mass_error = max(max_mass_error, float(abs(binned.sum()-mass)))
        view = binned.astype(np.float32)
        max_float32_error = max(max_float32_error, float(abs(view.sum(dtype=np.float64)-mass)))
        rows.append(row); densities.append(view)
    record(t0)
    t, steps = t0, 0
    for i, target in enumerate(targets):
        count, _ = model.advance(target-t, .5)
        steps += count; t = target; record(t)
        if i % 200 == 0 or t in (504., 2004., 5504., 7004.):
            print(json.dumps({"time_fs":t,"mean_abs_r_nm":rows[-1]["mean_abs_r_nm"],
                              "std_abs_r_nm":rows[-1]["std_abs_r_nm"],
                              "edge":rows[-1]["relative_edge_probability"],
                              "seconds":time.perf_counter()-started}),flush=True)
    initial_energy = rows[0]["energy_eV"]
    for row in rows:
        row["energy_minus_initial_minus_work_eV"] = row["energy_eV"]-initial_energy
    keys = list(rows[0])
    values = np.array([[r[k] for k in keys] for r in rows],dtype=np.float64)
    with (OUT/(NAME+".csv")).open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=keys);writer.writeheader();writer.writerows(rows)
    view_path = OUT/(NAME+"_view.npz")
    np.savez_compressed(view_path,time_fs=values[:,keys.index("time_fs")],
                        r_abs_bin_centers_nm=centers,relative_abs_density=np.array(densities,dtype=np.float32),
                        record_keys=np.array(keys),records=values)
    selected = [r for r in rows if r["time_fs"] in (504.,5504.,2004.,7004.)]
    result = {"schema":"R1C5.exact_off_largebox_view.v1","status":"complete","config":cfg,
              "entry_time_fs":t0,"exit_time_fs":2004.,"final_time_fs":tf,"steps":steps,
              "selected":selected,"initial":rows[0],"final":rows[-1],
              "max_norm_error":max(abs(r["norm"]-1) for r in rows),
              "max_odd_parity_error":max(r["odd_parity_error"] for r in rows),
              "max_relative_edge_probability":max(r["relative_edge_probability"] for r in rows),
              "max_COM_edge_probability":max(r["COM_edge_probability"] for r in rows),
              "max_energy_work_residual_eV":max(abs(r["energy_minus_initial_minus_work_eV"]) for r in rows),
              "maximum_pre_float32_bin_mass_error":max_mass_error,
              "maximum_float32_bin_mass_error":max_float32_error,
              "view_file_sha256":digest(view_path),"source_sha256":digest(__file__),
              "propagator_source_sha256":digest(SOURCE),"wall_seconds":time.perf_counter()-started,
              "shape_relative":len(model.r),"dzeta_actual_nm":model.dr,"D_eV_nm2":model.D,
              "scope":"g=0 exact invariant photon-vacuum factorization, full quantum COM separately propagated; Fig3c identical physical initial data. Large-box Fourier relative propagation with same dr=.25nm and dt=.5fs as the refined controls. 1nm bin masses conserved in float64 before conversion; float32 density for visualization only. No full current or full joint states stored; scalar diagnostics retain float64. Initial-cell probability is not a formation rate."}
    report_path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"complete":NAME,"seconds":result["wall_seconds"],"view":str(view_path),
                      "edge":result["max_relative_edge_probability"],"selected":selected},indent=2),flush=True)


if __name__ == "__main__":
    main()
