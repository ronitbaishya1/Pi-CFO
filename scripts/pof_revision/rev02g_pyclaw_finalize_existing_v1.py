#!/usr/bin/env python3
"""Finalize existing REV-02G PyClaw temporal-convergence outputs.

The PyClaw simulations and per-run files were saved before the original script
stopped at an unnecessary pandas import. This script aggregates those files
without rerunning PyClaw and without requiring pandas.
"""
from __future__ import annotations
import argparse, csv, json, re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def rel_l2(reference, candidate):
    r=np.asarray(reference,dtype=np.float64); c=np.asarray(candidate,dtype=np.float64)
    return float(np.linalg.norm(c-r)/(np.linalg.norm(r)+1e-12))

def component_metrics(reference,candidate):
    r=np.asarray(reference,dtype=np.float64); c=np.asarray(candidate,dtype=np.float64); d=c-r
    out={"space_time_rel_l2_all":rel_l2(r,c),
         "final_rel_l2_all":rel_l2(r[-1],c[-1]),
         "space_time_max_abs_all":float(np.max(np.abs(d)))}
    for j,label in enumerate(("h","hu","hv")):
        out[f"space_time_rel_l2_{label}"]=rel_l2(r[...,j],c[...,j])
        out[f"final_rel_l2_{label}"]=rel_l2(r[-1,...,j],c[-1,...,j])
        out[f"space_time_max_abs_{label}"]=float(np.max(np.abs(d[...,j])))
    return out

def write_csv(path,rows):
    if not rows: raise RuntimeError(f"No rows to write: {path}")
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,default=Path("results/pof_revision/REV02G_PyClaw_time_convergence_v1"))
    a=p.parse_args(); root=a.run_dir.expanduser().resolve()
    if not root.is_dir(): raise FileNotFoundError(f"Experiment folder not found: {root}")
    cases=sorted(x for x in root.iterdir() if x.is_dir() and x.name.startswith("gaussian_eta"))
    if not cases: raise FileNotFoundError(f"No gaussian_eta case folders in {root}")
    rows=[]; pairs=[]; cfl=[]; plot_data=[]
    for case in cases:
        m=re.search(r"_eps([0-9.eE+-]+)$",case.name)
        if not m: raise ValueError(f"Cannot parse epsilon from {case.name}")
        eps=float(m.group(1)); saved={}
        for d in sorted(x for x in case.iterdir() if x.is_dir() and x.name.startswith("dt_")):
            dt=float(d.name[3:].replace("p",".")); sp=d/"summary.json"; npz=d/"reference.npz"
            if not sp.is_file() or not npz.is_file(): raise FileNotFoundError(f"Incomplete output: {d}")
            row=json.loads(sp.read_text(encoding="utf-8"))
            row.update({"case":case.name,"epsilon":eps,"refined_dt":dt,"refinement_factor":0.02/dt})
            rows.append(row)
            cfl.append({k:row.get(k) for k in ("case","epsilon","refined_dt","cfl_desired","cfl_max","actual_cfl_max","solver_numsteps","order","elapsed_from_solver_seconds","wall_seconds")})
            with np.load(npz,allow_pickle=False) as z:
                saved[dt]={"sampled":z["reference_sampled_at_baseline_times"].astype(np.float64),
                           "baseline_times":z["baseline_time"].astype(np.float64)}
        if len(saved)<2: raise RuntimeError(f"Expected at least two refined runs in {case}")
        dts=sorted(saved,reverse=True); coarse_dt,fine_dt=dts[0],dts[-1]
        coarse,fine=saved[coarse_dt],saved[fine_dt]
        if not np.array_equal(coarse["baseline_times"],fine["baseline_times"]):
            raise ValueError(f"Baseline output times differ for {case.name}")
        if coarse["sampled"].shape!=fine["sampled"].shape:
            raise ValueError(f"Sampled field shapes differ for {case.name}")
        pairs.append({"case":case.name,"epsilon":eps,"coarser_refined_dt":coarse_dt,
                      "finer_refined_dt":fine_dt,**component_metrics(fine["sampled"],coarse["sampled"])})
        pts=[]
        for dt in sorted(saved,reverse=True):
            val=next(x["space_time_rel_l2_all"] for x in rows if x["case"]==case.name and x["refined_dt"]==dt)
            pts.append((dt,val))
        plot_data.append((eps,pts))
    rows.sort(key=lambda x:(x["epsilon"],x["refined_dt"]))
    pairs.sort(key=lambda x:x["epsilon"]); cfl.sort(key=lambda x:(x["epsilon"],x["refined_dt"]))
    write_csv(root/"reference_time_convergence.csv",rows)
    write_csv(root/"refined_pairwise_convergence.csv",pairs)
    write_csv(root/"solver_cfl_settings.csv",cfl)
    fig,ax=plt.subplots(figsize=(7.5,4.8))
    for eps,pts in plot_data:
        ax.plot([x[0] for x in pts],[x[1] for x in pts],marker="o",linewidth=1.8,label=rf"$\epsilon={eps:g}$")
    ax.set_xlabel("PyClaw output / maximum step interval")
    ax.set_ylabel("Space-time relative $L_2$ vs original reference")
    ax.set_title("PyClaw temporal-reference refinement"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(root/"pyclaw_temporal_convergence.png",dpi=220); plt.close(fig)
    report={"experiment":"REV-02G PyClaw temporal-reference convergence",
            "finalization":"Aggregated existing per-run outputs; PyClaw simulations were not rerun.",
            "baseline_output_dt":0.02,"refined_output_dts":sorted({x["refined_dt"] for x in rows},reverse=True),
            "epsilons":sorted({x["epsilon"] for x in rows}),
            "grid":"Same 64x64 saved initial states and bathymetry as baseline references.",
            "reference_precision":"Float64","all_saved_runs_present":True,
            "rows":rows,"pairwise_refined_comparison":pairs,
            "interpretation":"This assesses temporal-reference sensitivity at common output times, not spatial grid convergence."}
    (root/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps({"status":"FINALIZATION_COMPLETE","run_directory":str(root),
                      "refined_runs_found":len(rows),"case_count":len(cases),
                      "files_written":["reference_time_convergence.csv","refined_pairwise_convergence.csv",
                                      "solver_cfl_settings.csv","pyclaw_temporal_convergence.png","summary.json"]},indent=2))

if __name__=="__main__": main()
