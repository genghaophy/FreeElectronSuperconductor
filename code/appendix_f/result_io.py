"""Read completed Appendix F cases without copying or modifying their data."""
from pathlib import Path
import hashlib
import json
import numpy as np

RESULTS = Path(__file__).resolve().parents[2]/"results/appendix_f"
OFF_CASE = "Fig3c_off_L8192_reference_20261011"

def digest(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8*1024*1024),b""): h.update(block)
    return h.hexdigest()

def load_result(name, roots=None):
    """Read report + raw densities or exact 1-nm view, rejecting ambiguity.

    Roots are searched recursively. Every case must have its own completed
    JSON report; a summary of multiple runs is deliberately insufficient.
    """
    roots=[Path(p).resolve() for p in (roots or [RESULTS])]
    pairs=[]
    for root in roots:
        for report_path in sorted(root.rglob(name+".json")):
            for suffix in ("_view.npz","_densities.npz"):
                density_path=report_path.with_name(name+suffix)
                if density_path.is_file():
                    pairs.append((report_path,density_path))
                    break
    if not pairs: raise FileNotFoundError(f"{name}: completed JSON + density/view NPZ not found under {roots}")
    hashes={(digest(rp),digest(dp)) for rp,dp in pairs}
    if len(hashes)>1: raise ValueError(f"Ambiguous result copies for {name}; choose --data-root explicitly")
    report_path,density_path=pairs[0]
    report=json.loads(report_path.read_text(encoding="utf-8-sig"))
    if report.get("status") not in ("complete","completed"): raise ValueError(f"Incomplete case {name}")
    expected=report.get("view_file_sha256" if density_path.name.endswith("_view.npz") else "density_file_sha256")
    actual=digest(density_path)
    if expected and expected!=actual: raise ValueError(f"Density hash mismatch for {name}")
    with np.load(density_path,allow_pickle=False) as raw:
        time=raw["time_fs"].astype(float)
        p=raw["relative_abs_density"].astype(float)
        if "record_keys" in raw:
            records={str(key):raw["records"][:,j].astype(float) for j,key in enumerate(raw["record_keys"].tolist())}
            binning="Unchanged probability-conserving [j,j+1)-nm view bins"
        else:
            r=raw["r_abs_nm"].astype(float);dr=float(r[1]-r[0]);factor=int(round(1/dr))
            if abs(dr*factor-1)>1e-10 or abs(r[0])>1e-10 or len(r)%factor or not np.allclose(np.diff(r),dr,rtol=0,atol=1e-9):
                raise ValueError(f"Cannot exactly rebin {name} into 1-nm intervals")
            p=p.reshape(len(time),-1,factor).sum(axis=2)*dr
            records={key:np.array([row[key] for row in report["records"]],dtype=float) for key in report["records"][0]}
            binning=f"Exact sum of discrete density times dr={dr:g} nm into [j,j+1)-nm intervals"
    if p.shape[0]!=len(time) or np.any(np.diff(time)<=0) or not np.array_equal(time,records["time_fs"]): raise ValueError(f"Time/density mismatch for {name}")
    if not np.isfinite(p).all() or p.min() < -1e-14: raise ValueError(f"Invalid density for {name}")
    mass_error=float(np.max(np.abs(p.sum(axis=1)-1)))
    if mass_error>2e-6: raise ValueError(f"Full density mass error {mass_error:g} for {name}; no renormalization applied")
    return {"name":name,"time":time,"edges":np.arange(p.shape[1]+1,dtype=float),"p":p,"rec":records,"report":report,
        "path":str(density_path),"sha256":actual,"provenance":{"case":name,"density_path":str(density_path),"density_sha256":actual,
        "report_path":str(report_path),"report_sha256":digest(report_path),"binning":binning,"max_full_probability_mass_error":mass_error}}
