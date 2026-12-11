#!/usr/bin/env python3
"""REV05 controlled CPU/MPS CFO and PyClaw timings. Run from repo root.
Fresh process per configuration. No training, no checkpoint changes.
"""
from __future__ import annotations
import argparse, os, sys, time, json, csv, resource, platform, subprocess
from pathlib import Path
from types import SimpleNamespace
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import rev03_canonical_benchmarks_v1 as c
import rev03de_radial_bathymetry_v1 as de
import rev04_integrator_comparison_v1 as r4

# Prefixes of same sixteen distinct configurations for each batch size.
BANK=list(de.CASES)+[f"id_{i:02d}" for i in range(6)]+[f"eval_{i:02d}" for i in range(6)]
SINGLE=[*de.CASES,"id_00","id_01"]
def peak():
    r=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform=="darwin" else r*1024)
def machine():
    out=dict(platform=platform.platform(),processor=platform.processor(),python=platform.python_version(),
             logical_cpus=os.cpu_count(),threads={k:os.environ.get(k) for k in
             ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS")})
    if sys.platform=="darwin":
        for k in ("hw.memsize","hw.ncpu","machdep.cpu.brand_string"):
            try: out[k]=subprocess.check_output(["sysctl","-n",k],text=True).strip()
            except Exception: pass
    return out
def stat(x):
    return dict(median_seconds=float(np.median(x)),mean_seconds=float(np.mean(x)),
                min_seconds=float(min(x)),max_seconds=float(max(x)),iqr_seconds=float(np.percentile(x,75)-np.percentile(x,25)))
def load(a,name,n,ts):
    if name in de.CASES:
        x,b,q=de.initial(name,n)
        path=a.radial/name/"reference.npz"
        d=r4.read_npz(path)
        if c.hashfile(path)!=json.loads((a.radial/"summary.json").read_text())["reference_hashes"][name]:
            raise ValueError("Reference hash mismatch")
        _,bc,qc=de.initial(name,64)
        if not (np.array_equal(d["initial"],qc) and np.array_equal(d["bathymetry"],bc)):
            raise ValueError("Reference input mismatch")
        if not np.allclose(d["time"][:len(ts)],ts,atol=1e-7,rtol=0): raise ValueError("Time mismatch")
        ref=d["pyclaw_n256"][:len(ts)]
        label="restricted_PyClaw256"
    else:
        if n!=64: raise ValueError("Dataset inputs only supported at native 64")
        import h5py
        split="eval" if name.startswith("eval") else "test_id"
        i=int(name.split("_")[-1])
        with h5py.File(a.dataset,"r") as f:
            g=f[split]; qfull=np.asarray(g["q"][i],np.float32)
            b=np.asarray(g["bathymetry"][i],np.float32).squeeze(-1)
            x=np.asarray(f["x"],np.float64); y=np.asarray(f["y"],np.float64)
            t=np.asarray(g["time"],np.float64)
            if t.ndim==2: t=t[i]
        centres=-2.5+(np.arange(64)+.5)*5/64
        if not (np.allclose(x,centres,atol=1e-7,rtol=0) and np.allclose(y,centres,atol=1e-7,rtol=0)):
            raise ValueError("Dataset grid mismatch")
        if not np.allclose(t[:len(ts)],ts,atol=1e-7,rtol=0): raise ValueError("Dataset time mismatch")
        q=qfull[0]; ref=qfull[:len(ts)].astype(np.float64); label="original_dataset_PyClaw64"
    if q.shape!=(n,n,3) or b.shape!=(n,n) or ref.shape!=(len(ts),64,64,3) or not np.isfinite(ref).all() or not np.isfinite(q).all() or not np.isfinite(b).all() or q[...,0].min()<=0:
        raise ValueError(f"Bad input {name}")
    return name,b,q,ref,label
def workloads(a,ts):
    if a.suite=="batch":
        if a.cases: raise ValueError("Batch suite uses fixed BANK prefix")
        names=BANK[:a.batch_size]
        return [[load(a,n,a.resolution,ts) for n in names]]
    names=a.cases or (SINGLE if a.resolution==64 else list(de.CASES))
    return [[load(a,n,a.resolution,ts)] for n in names]
def errors(q,work):
    rows=[]
    for i,(name,b,q0,ref,label) in enumerate(work):
        z=q[:,i]
        if z.shape[1]!=64: z=de.restrict(z,64)
        if z.shape!=ref.shape or not np.isfinite(z).all() or z[...,0].min()<=0: raise RuntimeError("Invalid rollout")
        # Use common 64^2 equilibrium, not native high-resolution bed.
        bc=de.initial(name,64)[1] if name in de.CASES else b
        rows.append(dict(case=name,reference=label,rel_l2=c.ratio(c.norm(z-ref),c.norm(ref)),
                         perturbation_rel_l2=c.ratio(c.norm(z-ref),c.norm(ref-c.eq_for(bc,1.5))),
                         final_rel_l2=c.ratio(c.norm(z[-1]-ref[-1]),c.norm(ref[-1])),
                         dynamic_rel_l2=c.ratio(c.norm(z-ref),c.norm(ref-ref[0]))))
    return rows
def cfo(a,works,ts,meta):
    import rev02h_linearized_operator_v1 as h
    h.bootstrap()
    import jax, jax.numpy as jnp
    if jax.default_backend()!=a.backend or jax.__version__!="0.9.0" or jax.config.read("jax_enable_x64"):
        raise RuntimeError("Use cfo-metal313 JAX 0.9.0 Float32 with requested backend")
    import rev02_equilibrium as base
    start=time.perf_counter()
    model,params,info=base.load_model(SimpleNamespace(checkpoint=a.checkpoint or base.DEFAULT_CKPT,step=180))
    meta.update(checkpoint_restore_seconds=time.perf_counter()-start,checkpoint=info,
                peak_after_restore_bytes=peak(),jax_version=jax.__version__,devices=[str(x) for x in jax.devices()])
    if info["parameter_sha256"]!=c.HASH: raise RuntimeError("Checkpoint mismatch")
    meta["parameter_bytes"]=sum(int(x.size*x.dtype.itemsize) for x in jax.tree_util.tree_leaves(params))
    meta["checkpoint_step_disk_bytes"]=sum(f.stat().st_size for f in (Path(info["checkpoint"])/"180").rglob("*") if f.is_file())
    def raw(q,t,b):
        return model.apply({"params":params},q,jnp.full((q.shape[0],),t,dtype=jnp.float32),b[...,None])
    step=r4.make_step(raw,jax,jnp,a.model,a.integrator,a.substeps)
    def inputs(work):
        b=np.stack([x[1] for x in work]); q=np.stack([x[2] for x in work])
        eq=c.eq_for(b,1.5)
        return jnp.asarray((q.astype(np.float64)-eq).astype(np.float32)),jnp.asarray(b),jnp.asarray(eq),eq
    def rollout(work):
        start=time.perf_counter()
        v,b,eq,eh=inputs(work)
        states=[np.asarray(jax.device_get(v),np.float64)+eh]; md=float("inf")
        for t,tn in zip(ts[:-1],ts[1:]):
            v,m=step(v,jnp.float32(t),jnp.float32(tn-t),b,eq)
            vh,mh=jax.device_get((v,m))
            states.append(np.asarray(vh,np.float64)+eh)
            md=min(md,float(mh))
        out=np.stack(states)
        elapsed=time.perf_counter()-start
        if not np.isfinite(out).all() or not np.isfinite(md) or md<=0: raise RuntimeError("Invalid CFO stage")
        return out,elapsed,dict(min_stage_depth=md)
    v,b,eq,_=inputs(works[0])
    jax.block_until_ready((v,b,eq))
    start=time.perf_counter()
    jax.block_until_ready(step(v,jnp.float32(0),jnp.float32(.02),b,eq))
    meta["first_interval_including_compile_seconds"]=time.perf_counter()-start
    allrows=[]; trials=[]; erows=[]
    for wi,work in enumerate(works):
        # First complete rollout also exercises all time values before measured repeats.
        warm,wt,_=rollout(work)
        for _ in range(a.warmups-1): rollout(work)
        secs=[]
        for k in range(a.repeats):
            q,elapsed,diag=rollout(work)
            secs.append(elapsed); trials.append(dict(workload=wi,trial=k+1,seconds=elapsed,**diag))
        row=record(a,wi,work,secs,wt)
        row["repeat_vs_warm_max"]=float(np.max(abs(q-warm)))
        allrows.append(row); erows.extend(dict(workload=wi,**x) for x in errors(q,work))
        save(a,wi,work,q,ts)
        progress(a,allrows,trials,erows)
    meta["peak_before_batch_audit_bytes"]=peak()
    # Independent single-item interval equivalence; outside all timed trials.
    if a.suite=="batch" and a.batch_size>1:
        v,b,eq,_=inputs(works[0])
        vb,mb=jax.device_get(step(v,jnp.float32(0),jnp.float32(.02),b,eq))
        checks=[]
        for i,name in enumerate([x[0] for x in works[0]]):
            vs,ms=jax.device_get(step(v[i:i+1],jnp.float32(0),jnp.float32(.02),b[i:i+1],eq[i:i+1]))
            d=c.norm(vb[i]-vs[0]); den=c.norm(vs[0])
            checks.append(dict(case=name,relative=c.ratio(d,den),max_abs=float(abs(vb[i]-vs[0]).max()),
                pass_check=bool(np.isfinite(vb[i]).all() and np.isfinite(vs[0]).all() and d<=1e-7+1e-4*den)))
        meta["batch_endpoint_checks"]=checks
        meta["batch_endpoint_pass"]=all(x["pass_check"] for x in checks)
        c.dump(a.out/"batch_checks.json",dict(pass_check=meta["batch_endpoint_pass"],checks=checks))
        if not meta["batch_endpoint_pass"]: raise RuntimeError("Batch/single first-interval discrepancy; inspect batch_checks.json")
    return allrows,trials,erows
def pc_worker(arg):
    b,q0,ts=arg
    from rev02f_pyclaw_reference import run
    start=time.perf_counter()
    q,t,controller,settings=run(b,q0,ts)
    return q,time.perf_counter()-start,controller,peak(),settings
def pyclaw(a,works,ts,meta):
    pool=None
    if a.workers>1:
        pool=ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context("spawn"))
    def rollout(work):
        tasks=[(w[1],w[2],ts) for w in work]
        start=time.perf_counter()
        result=list(pool.map(pc_worker,tasks)) if pool else [pc_worker(t) for t in tasks]
        q=np.stack([r[0] for r in result],axis=1)
        elapsed=time.perf_counter()-start
        return q,elapsed,dict(sum_controller_seconds=sum(r[2] for r in result),
                              max_worker_peak_bytes=max(r[3] for r in result),
                              sum_worker_task_seconds=sum(r[1] for r in result))
    rows=[]; trials=[]; erows=[]
    try:
        for wi,work in enumerate(works):
            warm,wt,_=rollout(work)
            for _ in range(a.warmups-1): rollout(work)
            secs=[]
            for k in range(a.repeats):
                q,elapsed,diag=rollout(work); secs.append(elapsed)
                trials.append(dict(workload=wi,trial=k+1,seconds=elapsed,**diag))
            row=record(a,wi,work,secs,wt)
            row["repeat_vs_warm_max"]=float(abs(q-warm).max())
            rows.append(row); erows.extend(dict(workload=wi,**x) for x in errors(q,work))
            save(a,wi,work,q,ts); progress(a,rows,trials,erows)
    finally:
        if pool: pool.shutdown()
    meta["max_observed_worker_process_peak_bytes"]=max(r["max_worker_peak_bytes"] for r in trials)
    return rows,trials,erows
def record(a,i,work,secs,warm):
    row=dict(workload=i,suite=a.suite,engine=a.mode,backend=a.backend if a.mode=="cfo" else "cpu",
             resolution=a.resolution,model=a.model if a.mode=="cfo" else "pyclaw",
             integrator=a.integrator if a.mode=="cfo" else "adaptive_fwave",
             substeps=a.substeps if a.mode=="cfo" else None,workers=a.workers if a.mode=="pyclaw" else None,
             batch_size=len(work),cases=";".join(w[0] for w in work),first_rollout_seconds=warm,**stat(secs))
    row["trajectories_per_second"]=len(work)/row["median_seconds"]
    row["seconds_per_trajectory"]=row["median_seconds"]/len(work)
    return row
def progress(a,rows,trials,erows):
    c.csvout(a.out/"timings.csv",rows); c.csvout(a.out/"trials.csv",trials); c.csvout(a.out/"accuracy.csv",erows)
    print(rows[-1],flush=True)
def save(a,i,work,q,ts):
    # Only common-grid predictions retained to avoid huge files.
    arr=q if q.shape[2]==64 else de.restrict(q,64)
    np.savez_compressed(a.out/f"workload_{i:02d}.npz",time=ts,cases=np.asarray([w[0] for w in work]),prediction=arr)
def aggregate(a):
    rows=[]; acc=[]; meta=[]
    for f in sorted(a.runs.glob("*/summary.json")):
        d=json.loads(f.read_text())
        if d.get("status")!="completed" or d.get("protocol")!="REV05-v1": continue
        run=f.parent.name
        for r in d["timings"]: rows.append(dict(run=run,tfinal=d["tfinal"],**r))
        for r in d["accuracy"]: acc.append(dict(run=run,**r))
        meta.append(dict(run=run,peak_process_bytes=d["peak_process_bytes"],**{k:d[k] for k in ("parameter_bytes","checkpoint_step_disk_bytes","peak_before_batch_audit_bytes","max_observed_worker_process_peak_bytes","first_interval_including_compile_seconds","checkpoint_restore_seconds") if k in d}))
    if not rows: raise ValueError("No completed REV05 runs")
    c.csvout(a.out/"all_timings.csv",rows); c.csvout(a.out/"all_accuracy.csv",acc); c.csvout(a.out/"memory.csv",meta)
    pairs=[]
    for x in rows:
        if x["engine"]!="cfo": continue
        for y in rows:
            if y["engine"]!="pyclaw" or (x["suite"],x["cases"],x["tfinal"])!=(y["suite"],y["cases"],y["tfinal"]): continue
            # All resolution comparisons explicit; no claim of matched accuracy.
            saving=y["median_seconds"]-x["median_seconds"]
            total=None if a.training_seconds is None or a.data_seconds is None else a.training_seconds+a.data_seconds
            xa=[r["rel_l2"] for r in acc if r["run"]==x["run"] and r["workload"]==x["workload"]]
            ya=[r["rel_l2"] for r in acc if r["run"]==y["run"] and r["workload"]==y["workload"]]
            pairs.append(dict(cfo_mean_rel_l2=float(np.mean(xa)),pyclaw_mean_rel_l2=float(np.mean(ya)),cfo_run=x["run"],pyclaw_run=y["run"],cases=x["cases"],batch_size=x["batch_size"],
              pyclaw_resolution=y["resolution"],pyclaw_workers=y["workers"],speedup=y["median_seconds"]/x["median_seconds"],
              seconds_saved_per_workload=saving,break_even_workloads=(int(np.ceil(total/saving)) if total is not None and saving>0 else None),
              break_even_status="no_positive_saving" if saving<=0 else "cost_unknown" if total is None else "conditional_on_input_costs"))
    c.csvout(a.out/"comparisons.csv",pairs)
    c.dump(a.out/"summary.json",dict(runs=len(meta),timings=len(rows),comparisons=len(pairs),training_seconds=a.training_seconds,data_seconds=a.data_seconds,
        note="Break-even uses supplied actual cost and warm workload median; excludes deployment startup; accuracy equivalence must be assessed separately."))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for r in rows:
        label=r["run"]
        if r["suite"]=="batch": ax[0].scatter(r["batch_size"],r["trajectories_per_second"],label=label)
        if r["suite"]=="single":
            z=next((q for q in acc if q["run"]==label and q["workload"]==r["workload"]),None)
            if z and z["case"] in de.CASES:
                ax[1].scatter(r["median_seconds"],100*z["rel_l2"],label=label if r["workload"]==0 else None)
    ax[0].set(xlabel="Batch size",ylabel="Trajectories / second",title="Warm throughput")
    ax[1].set(xlabel="Seconds / trajectory",ylabel="Full-state error (%)",title="Radial accuracy–cost",xscale="log")
    for x in ax:
        x.grid(alpha=.2)
        handles,labels=x.get_legend_handles_labels()
        if handles: x.legend(fontsize=6)
    for ext in ("png","pdf"): fig.savefig(a.out/f"accuracy_cost.{ext}",dpi=180)
    plt.close(fig)
def self_test():
    b=np.zeros((64,64),np.float32); q=c.eq_for(b,1.5)
    z=np.stack([q,q]); work=[("id_00",b,q,z.astype(np.float64),"synthetic")]
    assert errors(z[:,None],work)[0]["rel_l2"]==0
    assert len(BANK)==16 and len(set(BANK))==16
    assert stat([1,2,3])["median_seconds"]==2
    return dict(pass_check=True,bank=BANK)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",required=True,choices=("self-test","cfo","pyclaw","aggregate"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--radial",type=Path,default=Path("results/pof_revision/REV03DE_reference_full_v1"))
    p.add_argument("--dataset",type=Path,default=Path("data/shallow_water_bathy/swe_bathy_64_id.h5"))
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--suite",choices=("single","batch"),default="single")
    p.add_argument("--cases",nargs="+",choices=BANK)
    p.add_argument("--resolution",type=int,choices=(64,128,256),default=64)
    p.add_argument("--batch-size",type=int,choices=(1,2,4,8,16),default=1)
    p.add_argument("--workers",type=int,default=1)
    p.add_argument("--backend",choices=("cpu","mps"),default="mps")
    p.add_argument("--model",choices=("original","fixed"),default="original")
    p.add_argument("--integrator",choices=("rk4","ssprk3"),default="rk4")
    p.add_argument("--substeps",type=int,default=4)
    p.add_argument("--tfinal",type=float,default=1.)
    p.add_argument("--warmups",type=int,default=1)
    p.add_argument("--repeats",type=int,default=3)
    p.add_argument("--runs",type=Path)
    p.add_argument("--training-seconds",type=float)
    p.add_argument("--data-seconds",type=float)
    a=p.parse_args()
    if min(a.repeats,a.warmups,a.substeps,a.workers)<1 or not 0<a.tfinal<=1: p.error("Invalid timing parameters")
    if a.mode=="cfo" and a.resolution!=64: p.error("CFO uses 64 only")
    if a.suite=="batch" and a.resolution!=64: p.error("Batch uses native 64")
    if a.suite=="single" and a.workers!=1: p.error("Parallel workers only for batch")
    if a.mode=="aggregate" and a.runs is None: p.error("--runs required")
    if any(x is not None and (not np.isfinite(x) or x<0) for x in (a.training_seconds,a.data_seconds)): p.error("Invalid costs")
    a.out.mkdir(parents=True,exist_ok=False)
    c.dump(a.out/"self_test.json",self_test())
    if a.mode=="self-test": return
    if a.mode=="aggregate": aggregate(a); return
    ts=c.times(a.tfinal,.02)
    meta=dict(protocol="REV05-v1",machine=machine(),peak_before_inputs_bytes=peak(),tfinal=a.tfinal,
              requested_output_dt=.02,warmups=a.warmups,repeats=a.repeats,
              note="Full rollout wall time includes input transfer, host output collection and stacking; excludes model restore, reference construction, metrics and writing. First complete warmup may include process pool startup. Process RSS is not GPU VRAM; worker maxima are not summed concurrent RSS.")
    works=workloads(a,ts)
    meta["dataset_sha256"]=c.hashfile(a.dataset) if any(w[0] not in de.CASES for work in works for w in work) else None
    meta["peak_after_inputs_bytes"]=peak()
    rows,trials,acc=(cfo if a.mode=="cfo" else pyclaw)(a,works,ts,meta)
    c.dump(a.out/"summary.json",dict(status="completed",peak_process_bytes=peak(),timings=rows,accuracy=acc,**meta))
if __name__=="__main__": main()
