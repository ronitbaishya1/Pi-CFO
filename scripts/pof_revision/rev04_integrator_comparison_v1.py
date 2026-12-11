#!/usr/bin/env python3
"""REV04: frozen CFO time integrator comparison, matched dt and RHS budgets.
Place in scripts/pof_revision. Use cfo-metal313; no retraining.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import rev03_canonical_benchmarks_v1 as c
import rev03de_radial_bathymetry_v1 as de

CANON=("lake_gaussian_eta1p5","smooth_simple_wave","wet_dam_break")
RADIAL=("D1_center_flat","E2_shift_ridge")
CASES=CANON+RADIAL+("id_00","id_01")
CONFIGS=(("rk4",1),("rk4",2),("rk4",3),("rk4",4),("rk4",6),("rk4",8),
         ("ssprk3",1),("ssprk3",2),("ssprk3",4),("ssprk3",8))
STAGES={"rk4":4,"ssprk3":3}
def tag(method,n): return f"{method}_s{n}"

def advance(rhs,z,t,dt,method):
    # Increment form of SSPRK3 avoids rounding a stationary state via convex combinations.
    k1,m1=rhs(z,t)
    if method=="rk4":
        k2,m2=rhs(z+.5*dt*k1,t+.5*dt)
        k3,m3=rhs(z+.5*dt*k2,t+.5*dt)
        k4,m4=rhs(z+dt*k3,t+dt)
        return z+dt/6*(k1+2*k2+2*k3+k4),(m1,m2,m3,m4)
    k2,m2=rhs(z+dt*k1,t+dt)
    k3,m3=rhs(z+.25*dt*(k1+k2),t+.5*dt)
    return z+dt*(k1/6+k2/6+2*k3/3),(m1,m2,m3)

def self_test():
    # Nonautonomous exact y'=y+t, y(0)=1, y=2exp(t)-t-1.
    rows=[]
    for method in STAGES:
        prev=None
        for n in (10,20,40,80):
            y=1.
            for i in range(n):
                y,_=advance(lambda z,t:(z+t,0.),y,i/n,1/n,method)
            err=abs(y-(2*np.e-2))
            order=np.log2(prev/err) if prev else None
            rows.append(dict(integrator=method,steps=n,abs_error=float(err),order=float(order) if order else None))
            prev=err
        if not (STAGES[method]-.15 < rows[-1]["order"] < STAGES[method]+.15):
            raise RuntimeError("Manufactured ODE order failed")
        z=np.array([1.25,-2.75],np.float32)
        zn,_=advance(lambda y,t:(np.zeros_like(y),0.),z,0.,.02,method)
        if not np.array_equal(zn,z): raise RuntimeError("Stationary state failed")
    return dict(pass_check=True,ode="y'=y+t, y(0)=1",rows=rows)

def make_step(raw,jax,jnp,kind,method,substeps):
    @jax.jit
    def step(v,t,dt,b,eq):
        ds=dt/substeps
        def guard(q):
            # Numeric masks, not Boolean conjunctions, for AppleJAX.
            md=jnp.min(q[...,0])
            good=jnp.min(jnp.where(jnp.abs(q)<jnp.float32(jnp.inf),1.,0.))
            good=good*jnp.where(md>0,1.,0.)*jnp.where(jnp.max(jnp.abs(q))<=100.,1.,0.)
            return good,md
        def rhs(z,ti):
            q=eq+z; good,md=guard(q)
            f=raw(q,ti,b)
            if kind=="fixed": f=f-raw(eq,ti,b)
            return jnp.where(good==1.,f,jnp.full_like(f,jnp.nan)),md
        def body(i,carry):
            z,md=carry
            zn,depths=advance(rhs,z,t+i*ds,ds,method)
            good,mnew=guard(eq+zn)
            zn=jnp.where(good==1.,zn,jnp.full_like(zn,jnp.nan))
            return zn,jnp.minimum(md,jnp.min(jnp.stack((*depths,mnew))))
        return jax.lax.fori_loop(0,substeps,body,(v,jnp.float32(jnp.inf)))
    return step

def integrate(step,q0,b,eq,ts,jax,jnp):
    v=jnp.asarray((q0.astype(np.float64)-eq).astype(np.float32)); bj=jnp.asarray(b); ej=jnp.asarray(eq)
    states=[np.asarray(v,dtype=np.float64)+eq]; secs=[]; md=float("inf")
    for t,tn in zip(ts[:-1],ts[1:]):
        start=time.perf_counter()
        v,m=step(v,jnp.float32(t),jnp.float32(tn-t),bj,ej)
        vh,mh=jax.device_get((v,m)); secs.append(time.perf_counter()-start)
        q=np.asarray(vh,dtype=np.float64)+eq
        if not np.isfinite(q).all() or not np.isfinite(mh) or q[...,0].min()<=0 or abs(q).max()>100:
            return np.stack(states),dict(status="failed",failure_time=float(tn),attempted_intervals=len(secs),failure="invalid stage or accepted state")
        md=min(md,float(mh)); states.append(q)
    return np.stack(states),dict(status="completed",attempted_intervals=len(secs),min_stage_depth=md,
        first_interval_seconds=secs[0],median_warm_interval_seconds=float(np.median(secs[1:])) if len(secs)>1 else None,
        total_interval_seconds=float(sum(secs)),sum_after_first_seconds=float(sum(secs[1:])))

def read_npz(path):
    with np.load(path,allow_pickle=False) as z: return {k:z[k] for k in z.files}

def load_case(a,case,ts):
    n=len(ts)
    if case in CANON:
        path=a.canonical/case/"n64"/"reference.npz"
        d=read_npz(path); x,b,eta,exact=c.exact(case,64,ts)
        if not (np.array_equal(d["x"],x) and np.array_equal(d["bathymetry"],b)
                and float(d["eta"])==eta and np.array_equal(d["initial"],exact[0].astype(np.float32))
                and np.allclose(d["exact"][:n],exact,atol=1e-12,rtol=0)):
            raise ValueError(f"Canonical reference mismatch: {case}")
        ref=d["exact"][:n]; pc=d["pyclaw"][:n]; q0=d["initial"]; label="analytical_cell_averages"
    elif case in RADIAL:
        path=a.radial/case/"reference.npz"
        source=json.loads((a.radial/"summary.json").read_text())
        if c.hashfile(path)!=source["reference_hashes"][case]: raise ValueError("Radial reference hash mismatch")
        d=read_npz(path); x,b,q0=de.initial(case,64)
        if not (np.array_equal(d["x"],x) and np.array_equal(d["bathymetry"],b) and np.array_equal(d["initial"],q0)):
            raise ValueError("Radial reference mismatch")
        ref=d["pyclaw_n256"][:n]; pc=d["pyclaw_n64"][:n]; label="restricted_PyClaw256"
    else:
        path=a.dataset
        import h5py
        with h5py.File(path,"r") as f:
            g=f["test_id"]; i=int(case.split("_")[-1])
            q=np.asarray(g["q"][i],np.float32); b=np.asarray(g["bathymetry"][i,...,0],np.float32)
            t=np.asarray(g["time"],np.float64); x=np.asarray(f["x"],np.float64); y=np.asarray(f["y"],np.float64)
        if t.ndim==2: t=t[i]
        d={"time":t}; q0=q[0]; pc=ref=q[:n].astype(np.float64); label="original_test_id_PyClaw64"
        centres=-2.5+(np.arange(64)+.5)*5/64
        if not np.allclose(x,centres,atol=1e-7,rtol=0) or not np.allclose(y,centres,atol=1e-7,rtol=0):
            raise ValueError("ID grid mismatch")
    if len(d["time"])<n or not np.allclose(d["time"][:n],ts,atol=1e-7,rtol=0): raise ValueError("Time mismatch")
    if not np.array_equal(pc[0],q0): raise ValueError("Initial reference mismatch")
    for f in (ref,pc):
        if f.shape!=(n,64,64,3) or not np.isfinite(f).all() or f[...,0].min()<=0: raise ValueError("Invalid reference")
    return x,b,q0,ref,pc,label,c.hashfile(path)

def measure(q,ref,pc,q0,b,x,ts,case):
    if case in RADIAL: row=de.metrics(q,ref,b,case)
    else:
        row=c.measure(q,ref,ref[0],case)
        if case in CANON: c.add_features(row,q,ref,x,ts,case)
        else:
            row.pop("y_variation_rms",None); row.pop("transverse_momentum_rms",None)
    row["rel_l2_vs_pyclaw64"]=c.ratio(c.norm(q-pc),c.norm(pc))
    row["perturbation_rel_l2"]=c.ratio(c.norm(q-ref),c.norm(ref-c.eq_for(b,1.5))) if not case.startswith("lake") else None
    for j,ch in enumerate(("h","hu","hv")):
        row[ch+"_rel_l2"]=c.ratio(c.norm(q[...,j]-ref[...,j]),c.norm(ref[...,j]))
    return row

def comparisons(case,kind,fields,rows,ref,eq):
    result=[]
    mapping={(r["integrator"],r["substeps"]):r for r in rows if r["status"]=="completed"}
    def compare(a,b,typ):
        if a not in mapping or b not in mapping: return
        qa,qb=fields[tag(*a)],fields[tag(*b)]
        diff=c.norm(qa-qb); denom=c.norm(ref-eq) if not case.startswith("lake") else 0.
        ra,rb=mapping[a],mapping[b]
        result.append(dict(case=case,model=kind,comparison=typ,first=tag(*a),second=tag(*b),
            first_rhs_per_interval=ra["rhs_per_interval"],second_rhs_per_interval=rb["rhs_per_interval"],
            first_error=ra["rel_l2"],second_error=rb["rel_l2"],difference_full_state=c.ratio(diff,c.norm(ref)),
            difference_perturbation=c.ratio(diff,denom),difference_max=float(np.max(abs(qa-qb))),
            first_warm_seconds=ra["median_warm_interval_seconds"],second_warm_seconds=rb["median_warm_interval_seconds"]))
    for n in (1,2,4,8): compare(("rk4",n),("ssprk3",n),"matched_dt")
    for a,b in ((3,4),(6,8)): compare(("rk4",a),("ssprk3",b),"matched_rhs_budget")
    for m in STAGES:
        for a,b in ((1,2),(2,4),(4,8)): compare((m,a),(m,b),"step_halving")
    compare(("rk4",8),("ssprk3",8),"finest_crosscheck")
    return result

def plot(out,rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups=list(dict.fromkeys((r["case"],r["model"]) for r in rows))
    fig,axs=plt.subplots(len(groups),2,figsize=(10,3.0*len(groups)),squeeze=False,layout="constrained")
    for (case,kind),ax in zip(groups,axs):
        rr=[r for r in rows if r["case"]==case and r["model"]==kind and r["status"]=="completed"]
        for m in STAGES:
            vals=sorted((r for r in rr if r["integrator"]==m),key=lambda r:r["substeps"])
            if not vals: continue
            ax[0].plot([r["internal_dt"] for r in vals],[100*r["rel_l2"] for r in vals],"o-",label=m)
            vals=[r for r in vals if r["median_warm_interval_seconds"] is not None]
            ax[1].plot([1000*r["median_warm_interval_seconds"] for r in vals],[100*r["rel_l2"] for r in vals],"o-",label=m)
        ax[0].set(xscale="log",xlabel="Internal step",ylabel="Full-state relative L2 (%)",title=case+" / "+kind)
        ax[1].set(xlabel="Median warm interval (ms)",ylabel="Full-state relative L2 (%)",title="Accuracy vs time")
        for a in ax: a.grid(alpha=.2); a.legend()
    for ext in ("png","pdf"): fig.savefig(out/f"integrator_comparison.{ext}",dpi=180)
    plt.close(fig)

def run(a):
    import rev02h_linearized_operator_v1 as h
    h.bootstrap()
    import jax, jax.numpy as jnp
    if jax.default_backend()!=a.expected_backend or jax.__version__!="0.9.0" or jax.config.read("jax_enable_x64"):
        raise RuntimeError("Use cfo-metal313 JAX 0.9.0 Float32 with requested backend")
    import rev02_equilibrium as base
    model,params,info=base.load_model(SimpleNamespace(checkpoint=a.checkpoint or base.DEFAULT_CKPT,step=180))
    if info["parameter_sha256"]!=c.HASH: raise RuntimeError("Checkpoint mismatch")
    def raw(q,t,b): return model.apply({"params":params},q[None],jnp.full((1,),t,dtype=jnp.float32),b[None,...,None])[0]
    ts=c.times(a.tfinal,.02)
    cfgs=(("rk4",1),("ssprk3",1),("rk4",3),("ssprk3",4)) if a.mode=="smoke" else CONFIGS
    cases=a.cases or (["lake_gaussian_eta1p5","smooth_simple_wave","id_00"] if a.mode=="smoke" else list(CASES))
    steps={}; rows=[]; pairrows=[]; baselines=[]; hashes={}
    for case in cases:
        x,b,q0,ref,pc,label,digest=load_case(a,case,ts); hashes[case]=digest
        eq=c.eq_for(b,1.5); folder=a.out/case; folder.mkdir()
        np.savez_compressed(folder/"reference.npz",time=ts,x=x,y=x,bathymetry=b,initial=q0,equilibrium=eq,reference=ref,pyclaw64=pc)
        baselines.append(dict(case=case,reference=label,**measure(pc,ref,pc,q0,b,x,ts,case)))
        kinds=("original","fixed") if case in ("lake_gaussian_eta1p5","smooth_simple_wave") else ("original",)
        for kind in kinds:
            fields={}; local=[]
            for m,n in cfgs:
                key=(kind,m,n)
                if key not in steps: steps[key]=make_step(raw,jax,jnp,kind,m,n)
                q,stats=integrate(steps[key],q0,b,eq,ts,jax,jnp)
                name=tag(m,n); fields[name]=q
                row=dict(case=case,model=kind,reference=label,integrator=m,substeps=n,internal_dt=.02/n,
                    rhs_per_interval=n*STAGES[m],network_calls_per_interval=n*STAGES[m]*(2 if kind=="fixed" else 1),
                    completed_frames=len(q),initial_reconstruction_max=float(abs(q[0]-q0).max()),**stats)
                if stats["status"]=="completed":
                    row.update(measure(q,ref,pc,q0,b,x,ts,case))
                    if case.startswith("lake"): row["bitwise_stationary"]=bool(np.array_equal(q,np.broadcast_to(q[0],q.shape)))
                local.append(row); rows.append(row)
                print(case,kind,name,stats["status"],row.get("rel_l2"),flush=True)
                # Save progress even if a later configuration fails.
                c.csvout(a.out/"metrics.csv",rows)
                np.savez_compressed(folder/f"{kind}_{name}.npz",time=ts[:len(q)],prediction=q)
            pairrows.extend(comparisons(case,kind,fields,local,ref,eq)); c.csvout(a.out/"comparisons.csv",pairrows)
        c.csvout(a.out/"reference_baselines.csv",baselines)
    plot(a.out,rows)
    c.dump(a.out/"configuration.json",dict(checkpoint_sha256=c.HASH,backend=jax.default_backend(),jax_version=jax.__version__,
        reference_hashes=hashes,configs=[list(k) for k in cfgs],output_dt=.02,tfinal=a.tfinal,cases=cases,
        note="Float32 perturbation-coordinate integration. SSPRK3 increment form; RHS counts exclude guards. Fixed uses two network calls per RHS; no caching. Warm timing includes host transfer, may retain first-use effects; not controlled REV05."))
    c.dump(a.out/"summary.json",dict(status="completed" if all(r["status"]=="completed" for r in rows) else "completed_with_failures",
        completed=sum(r["status"]=="completed" for r in rows),total=len(rows),rows=rows,comparisons=pairrows))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",required=True,choices=("self-test","smoke","full"))
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--canonical",type=Path,default=Path("results/pof_revision/REV03_reference_full_v1"))
    p.add_argument("--radial",type=Path,default=Path("results/pof_revision/REV03DE_reference_full_v1"))
    p.add_argument("--dataset",type=Path,default=Path("data/shallow_water_bathy/swe_bathy_64_id.h5"))
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--expected-backend",choices=("cpu","mps"),default="mps")
    p.add_argument("--cases",nargs="+",choices=CASES)
    p.add_argument("--tfinal",type=float)
    a=p.parse_args()
    if a.tfinal is None: a.tfinal=.1 if a.mode=="smoke" else 1.
    if not 0<a.tfinal<=1: p.error("0<tfinal<=1")
    c.times(a.tfinal,.02)
    a.out.mkdir(parents=True,exist_ok=False)
    check=self_test(); c.dump(a.out/"self_test.json",check)
    print(json.dumps(check,indent=2),flush=True)
    if a.mode!="self-test": run(a)
if __name__=="__main__": main()
