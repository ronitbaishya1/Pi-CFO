#!/usr/bin/env python3
"""REV03A-C: independent analytical SWE benchmarks and frozen CFO assessment.
Place in scripts/pof_revision. reference: swegen; rollout: cfo-metal313.
No training. Domain [-2.5,2.5]^2, g=1, fully wet, extrapolation boundaries.
Exact profiles are conserved cell averages, not point samples.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

HASH="f210ce52d4f0ad924078ac8e05581acc977683e2454e68de7db049baba864213"
CASES=("lake_gaussian_eta1p5","lake_gaussian_eta1p0","lake_ridge_eta1p5","smooth_simple_wave","wet_dam_break")
HL,HR=1.5,1.0
BASE,A,XC,W=1.5,.05,-.8,.55
GN,GW=np.polynomial.legendre.leggauss(16)

def dump(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False))
def csvout(path,rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
def hashfile(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(2**20),b""): h.update(b)
    return h.hexdigest()
def grid(n): return np.linspace(-2.5,2.5,n+1)
def times(tf,dt):
    n=round(tf/dt)
    if n<1 or abs(n*dt-tf)>1e-10: raise ValueError("tfinal must be a positive multiple of dt")
    return np.arange(n+1,dtype=np.float64)*dt
def star():
    def left(h): return 2*(np.sqrt(HL)-np.sqrt(h))
    def right(h): return (h-HR)*np.sqrt(.5*(1/h+1/HR))
    lo,hi=HR,HL
    for _ in range(80):
        m=.5*(lo+hi)
        if left(m)>right(m): lo=m
        else: hi=m
    h=.5*(lo+hi); u=left(h); shock=h*u/(h-HR)
    return h,u,-np.sqrt(HL),u-np.sqrt(h),shock
def dam_point(x,t):
    h,u,head,tail,shock=star()
    if t==0:
        depth=np.where(x<0,HL,HR); velocity=np.zeros_like(x)
    else:
        xi=x/t; c=(2*np.sqrt(HL)-xi)/3
        depth=np.where(xi<head,HL,np.where(xi<tail,c*c,np.where(xi<shock,h,HR)))
        velocity=np.where(xi<head,0.,np.where(xi<tail,2*(np.sqrt(HL)-c),np.where(xi<shock,u,0.)))
    return np.stack((depth,depth*velocity,np.zeros_like(depth)),axis=-1)
def bump(a):
    z=(a-XC)/W
    return BASE+A*np.where(np.abs(z)<1,np.cos(np.pi*np.clip(z,-1,1)/2)**4,0.)
def speed(a): return 3*np.sqrt(bump(a))-2*np.sqrt(BASE)
def smooth_point(x,t):
    # Right-going simple wave: u-2sqrt(h)=-2sqrt(BASE).
    # x=a+(u(a)+sqrt(h(a)))*t, invert strictly monotone map.
    lo=x-t*float(3*np.sqrt(BASE+A)-2*np.sqrt(BASE))-1e-12
    hi=x-t*np.sqrt(BASE)+1e-12
    for _ in range(48):
        m=(lo+hi)/2
        mask=m+t*speed(m)<x
        lo=np.where(mask,m,lo); hi=np.where(mask,hi,m)
    h=bump((lo+hi)/2); u=2*(np.sqrt(h)-np.sqrt(BASE))
    return np.stack((h,h*u,np.zeros_like(h)),axis=-1)
def smooth_valid(tf):
    # |h'| <= 2*pi*A/W, sufficient conservative bound for |speed'|.
    bound=3/(2*np.sqrt(BASE))*2*np.pi*A/W
    if tf*bound>=1: raise ValueError("Simple wave may form a shock")
    if XC-W<=-2.5 or XC+W+np.sqrt(BASE)*tf>=2.5:
        raise ValueError("Simple wave reaches boundary")
    return bound
def profile(edges,t,case):
    l,r=edges[:-1],edges[1:]; dx=r-l
    if case=="smooth_simple_wave":
        cuts=[XC-W+t*np.sqrt(BASE),XC+W+t*np.sqrt(BASE)]
        point=smooth_point
    elif case=="wet_dam_break":
        cuts=[0.] if t==0 else [t*z for z in star()[2:]]
        point=dam_point
    else: raise ValueError(case)
    # Break each cell quadrature at physical wave boundaries, including shocks.
    ends=[l]+[np.clip(c,l,r) for c in cuts]+[r]
    avg=np.zeros((len(l),3),np.float64)
    for a,b in zip(ends[:-1],ends[1:]):
        mid=(a+b)/2; half=(b-a)/2
        xx=mid[:,None]+half[:,None]*GN[None]
        avg+=half[:,None]*np.einsum("q,iqc->ic",GW,point(xx,t))
    return avg/dx[:,None]
def bed_eta(case,n):
    ed=grid(n); x=(ed[:-1]+ed[1:])/2; X,Y=np.meshgrid(x,x,indexing="ij")
    eta=1.0 if case=="lake_gaussian_eta1p0" else 1.5
    if "gaussian" in case:
        b=.2*np.exp(-.5*((X-.35)/.45)**2-.5*((Y+.20)/.45)**2)
    elif "ridge" in case:
        b=.23*np.exp(-.5*((np.cos(np.pi/4)*X+np.sin(np.pi/4)*Y-.15)/.25)**2)
    else: b=np.zeros_like(X)
    return x,b.astype(np.float32),eta
def eq_for(b,eta):
    eq=np.zeros((*b.shape,3),np.float32); eq[...,0]=np.float32(eta)-b
    return eq
def exact(case,n,ts):
    x,b,eta=bed_eta(case,n)
    if case.startswith("lake"):
        eq=eq_for(b,eta)
        # Nominal exact stationary state uses represented Float32 initial state;
        # tiny initial free-surface rounding measured separately.
        return x,b,eta,np.broadcast_to(eq.astype(np.float64),(len(ts),*eq.shape)).copy()
    if case=="smooth_simple_wave": smooth_valid(float(ts[-1]))
    if case=="wet_dam_break" and max(abs(star()[2]),abs(star()[-1]))*ts[-1]>=2.5:
        raise ValueError("Riemann waves reach domain boundary")
    pr=np.stack([profile(grid(n),t,case) for t in ts])
    return x,b,eta,np.broadcast_to(pr[:,:,None,:],(len(ts),n,n,3)).copy()
def norm(q): return float(np.linalg.norm(np.asarray(q,dtype=np.float64).ravel()))
def ratio(a,b): return float(a/b) if b>1e-14 else None
def measure(pred,ref,initial,case):
    p=np.asarray(pred,np.float64); r=np.asarray(ref,np.float64); d=p-r
    if p.shape!=r.shape or not np.isfinite(p).all(): raise ValueError("Invalid comparison")
    delta=r-initial
    m=dict(rel_l2=ratio(norm(d),norm(r)),final_rel_l2=ratio(norm(d[-1]),norm(r[-1])),
        dynamic_rel_l2=ratio(norm(d),norm(delta)) if not case.startswith("lake") else None,
        depth_mae=float(abs(d[...,0]).mean()),final_depth_mae=float(abs(d[-1,...,0]).mean()),
        depth_max_abs=float(abs(d[...,0]).max()),momentum_rmse=float(np.sqrt(np.mean(d[...,1:]**2))),
        min_depth=float(p[...,0].min()),
        mass_rel_change=float((p[-1,...,0]-p[0,...,0]).sum()/p[0,...,0].sum()),
        transverse_momentum_rms=float(np.sqrt(np.mean(p[...,2]**2))),
        y_variation_rms=None if case.startswith("lake") else float(np.sqrt(np.mean((p-p.mean(axis=2,keepdims=True))**2))))
    if case=="smooth_simple_wave":
        bg=np.array([BASE,0.,0.])
        m["perturbation_rel_l2"]=ratio(norm(d),norm(r-bg))
    if case.startswith("lake"):
        m["equilibrium_depth_drift"]=float(abs(p[...,0]-p[0,...,0]).max())
        m["equilibrium_momentum_max"]=float(abs(p[...,1:]).max())
    return m
def shock_loc(p,x):
    y=p[-1,...,0].mean(axis=1); target=.5*(star()[0]+HR)
    inds=np.flatnonzero((x[:-1]>0)&(y[:-1]>=target)&(y[1:]<target))
    if not len(inds): return None
    j=inds[-1]; return float(x[j]+(target-y[j])*(x[j+1]-x[j])/(y[j+1]-y[j]))
def add_features(row,p,r,x,ts,case):
    if case=="wet_dam_break" and ts[-1]>0:
        loc=shock_loc(p,x); truth=star()[-1]*float(ts[-1])
        row.update(shock_location=loc,exact_shock_location=truth,shock_abs_error=abs(loc-truth) if loc is not None else None,
                   exact_cell_average_shock_estimate=shock_loc(r,x))
    if case=="smooth_simple_wave":
        def centroid(q):
            w=np.maximum(q[-1,...,0].mean(axis=1)-BASE,0)
            return float(np.dot(x,w)/w.sum()) if w.sum()>1e-14 else None
        c,ce=centroid(p),centroid(r)
        row.update(wave_centroid=c,exact_centroid=ce,centroid_abs_error=abs(c-ce) if c is not None and ce is not None else None)
def self_test():
    h,u,head,tail,s=star()
    rh=abs(s*(h-HR)-h*u)
    rm=abs(s*h*u-(h*u*u+.5*h*h-.5*HR*HR))
    assert max(rh,rm)<1e-12 and head<tail<s and HR<h<HL
    assert u+np.sqrt(h)>s>np.sqrt(HR)
    for c in ("smooth_simple_wave","wet_dam_break"):
        for n in (16,64,128):
            e=grid(n); q0=profile(e,0,c); q1=profile(e,1,c)
            assert np.min(q1[...,0])>0
            # Before boundary interaction mass is conserved.
            assert abs((q1[:,0]-q0[:,0]).sum()*5/n)<1e-8
            coarse=profile(e,1,c); fine=profile(grid(2*n),1,c).reshape(n,2,3).mean(1)
            assert np.max(abs(coarse-fine))<1e-8
    x=np.linspace(-2.4,2.4,501)
    assert np.max(abs(smooth_point(x,0)[:,0]-bump(x)))<1e-12
    # Independent numerical check of the smooth characteristic PDE.
    d=1e-5; t=.4
    qt=(smooth_point(x,t+d)-smooth_point(x,t-d))/(2*d)
    def flux(q):
        h,m=q[:,0],q[:,1]
        return np.stack((m,m*m/h+.5*h*h,np.zeros_like(h)),axis=-1)
    residual=qt+(flux(smooth_point(x+d,t))-flux(smooth_point(x-d,t)))/(2*d)
    assert np.max(abs(residual))<1e-6
    return dict(pass_check=True,star_depth=h,star_velocity=u,rarefaction_head_speed=head,rarefaction_tail_speed=tail,
                shock_speed=s,mass_jump_residual=rh,momentum_jump_residual=rm,smooth_speed_derivative_bound=smooth_valid(1.),
                smooth_pde_residual_max=float(abs(residual).max()))
def plots(out,case,x,ts,ref,fields):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    if case.startswith("lake"):
        for label,q in fields.items():
            ax[0].plot(ts,np.max(abs(q[...,0]-q[0,...,0]),axis=(1,2)),label=label)
            ax[1].plot(ts,np.max(abs(q[...,1:]),axis=(1,2,3)),label=label)
        ax[0].set(ylabel="Max depth drift",xlabel="Time"); ax[1].set(ylabel="Max momentum",xlabel="Time")
    else:
        for j,name in enumerate(("Depth","x momentum")):
            ax[j].plot(x,ref[-1,...,j].mean(1),"k-",lw=2,label="Exact")
            for label,q in fields.items(): ax[j].plot(x,q[-1,...,j].mean(1),label=label,lw=1.3)
            ax[j].set(xlabel="x",ylabel=name,title=f"t = {ts[-1]:g}")
        if case=="wet_dam_break":
            for a in ax: a.axvline(star()[-1]*ts[-1],color=".5",ls=":",label="Exact shock")
    for a in ax: a.grid(alpha=.2); a.legend(fontsize=8)
    fig.savefig(out/"01_profiles.png",dpi=200); fig.savefig(out/"01_profiles.pdf"); plt.close(fig)
    if not case.startswith("lake"):
        entries=[("Exact",ref)]+list(fields.items())
        fig,axs=plt.subplots(len(entries),3,figsize=(10,2.55*len(entries)),squeeze=False,layout="constrained")
        for j,ch in enumerate(("h","hu","hv")):
            lim=[min(q[-1,...,j].min() for _,q in entries),max(q[-1,...,j].max() for _,q in entries)]
            if lim[1]-lim[0]<1e-12: lim=[lim[0]-1e-8,lim[1]+1e-8]
            for i,(label,q) in enumerate(entries):
                im=axs[i,j].imshow(q[-1,...,j].T,origin="lower",extent=(-2.5,2.5,-2.5,2.5),vmin=lim[0],vmax=lim[1],cmap="viridis" if j==0 else "coolwarm")
                axs[i,j].set(title=f"{label}: {ch}",xlabel="x",ylabel="y")
            fig.colorbar(im,ax=axs[:,j],shrink=.7)
        fig.savefig(out/"02_fields.png",dpi=180); fig.savefig(out/"02_fields.pdf"); plt.close(fig)
def reference(a,out):
    from rev02f_pyclaw_reference import run
    ts=times(a.tfinal,.02); fine=times(a.tfinal,.005); rows=[]; convergence=[]
    for case in a.cases:
        for n in ([64] if case.startswith("lake") else a.resolutions):
            x,b,eta,r=exact(case,n,ts); q0=r[0].astype(np.float32)
            folder=out/case/f"n{n}"; folder.mkdir(parents=True)
            q,tt,elapsed,solver=run(b,q0,fine); q=q[::4].copy()
            if not np.allclose(tt[::4],ts,rtol=0,atol=1e-8) or not np.array_equal(q[0],q0): raise ValueError("Reference mismatch")
            row=dict(case=case,resolution=n,method="pyclaw",seconds=elapsed,initial_rounding_max=float(abs(q0-r[0]).max()),**measure(q,r,r[0],case))
            add_features(row,q,r,x,ts,case)
            if case.startswith("lake"): row["initial_free_surface_rounding_max"]=float(abs(q0[...,0].astype(np.float64)+b-eta).max())
            rows.append(row)
            if n==64:
                np.savez_compressed(folder/"reference.npz",time=ts,x=x,y=x,bathymetry=b,eta=eta,initial=q0,exact=r,pyclaw=q)
            else:
                # Keep high-resolution full trajectories for numerical comparison
                # as profiles only: all exact errors were computed from full fields.
                np.savez_compressed(folder/"profiles.npz",time=ts,x=x,exact=r.mean(2),pyclaw=q.mean(2))
            dump(folder/"solver.json",dict(**solver,reference_output_dt=.005))
            plots(folder,case,x,ts,r,{"PyClaw":q})
            csvout(out/"reference_metrics.csv",rows)
            print(case,n,row["rel_l2"],flush=True)
        rr=sorted([r for r in rows if r["case"]==case],key=lambda r:r["resolution"])
        if not case.startswith("lake"):
            for c,f in zip(rr[:-1],rr[1:]):
                for k in ("rel_l2","depth_mae","final_depth_mae","perturbation_rel_l2"):
                    if c.get(k) and f.get(k):
                        convergence.append(dict(case=case,metric=k,coarse=c["resolution"],fine=f["resolution"],
                            coarse_error=c[k],fine_error=f[k],observed_order=float(np.log(c[k]/f[k])/np.log(f["resolution"]/c["resolution"]))))
    csvout(out/"convergence.csv",convergence)
    dump(out/"summary.json",dict(status="completed",checks=self_test(),rows=rows,convergence=convergence))
def build(raw,jax,jnp,substeps):
    import rev02i2_tc_cfo_v1 as i2
    import rev02i3_nonlinear_ablation_v1 as i3
    def make(method):
        @jax.jit
        def step(v,t,dt,b,eq):
            ds=dt/substeps
            def rhs(z,ti):
                q=eq+z
                if method=="original": f=raw(q,ti,b)
                elif method=="fixed": f=raw(q,ti,b)-raw(eq,ti,b)
                else: f=i2.fv_rhs(z,eq[...,0],jnp)+i3.nonlinear_rhs(z,eq[...,0],jnp)
                # Float indicators avoid the Boolean lowering problem on MPS.
                ok=jnp.min(jnp.where(jnp.abs(q)<jnp.float32(jnp.inf),1.,0.))*jnp.where(jnp.min(q[...,0])>0,1.,0.)
                if method=="fv_nonlinear":
                    hh=jnp.where(q[...,0]>0,q[...,0],1.)
                    cfl=ds/(5/64)*jnp.max((jnp.abs(q[...,1])+jnp.abs(q[...,2]))/hh+2*jnp.sqrt(hh))
                    ok=ok*jnp.where(cfl<=.8,1.,0.)
                return jnp.where(ok==1.,f,jnp.full_like(f,jnp.nan)),jnp.min(q[...,0])
            def body(i,carry):
                z,m=carry; ti=t+i*ds
                k1,m1=rhs(z,ti); k2,m2=rhs(z+.5*ds*k1,ti+.5*ds)
                k3,m3=rhs(z+.5*ds*k2,ti+.5*ds); k4,m4=rhs(z+ds*k3,ti+ds)
                return z+ds/6*(k1+2*k2+2*k3+k4),jnp.minimum(m,jnp.min(jnp.stack((m1,m2,m3,m4))))
            return jax.lax.fori_loop(0,substeps,body,(v,jnp.float32(jnp.inf)))
        return step
    return {m:make(m) for m in ("original","fixed","fv_nonlinear")}
def integrate(step,initial,b,eq,ts,jax,jnp):
    v=jnp.asarray((initial.astype(np.float64)-eq).astype(np.float32)); bj=jnp.asarray(b); ej=jnp.asarray(eq)
    states=[np.asarray(v,dtype=np.float64)+eq]; secs=[]; md=float("inf")
    for t,tn in zip(ts[:-1],ts[1:]):
        start=time.perf_counter(); v,m=step(v,jnp.float32(t),jnp.float32(tn-t),bj,ej)
        vhost,mhost=jax.device_get((v,m)); secs.append(time.perf_counter()-start)
        q=np.asarray(vhost,dtype=np.float64)+eq; md=min(md,float(mhost))
        if not np.isfinite(q).all() or not np.isfinite(mhost) or q[...,0].min()<=0 or abs(q).max()>100:
            return np.stack(states),dict(status="failed",failure_time=float(tn),failure="Nonfinite/nonpositive/excessive state or active FV CFL guard")
        states.append(q)
    return np.stack(states),dict(status="completed",min_stage_depth=md,first_interval_seconds=secs[0],
        median_warm_interval_seconds=float(np.median(secs[1:])) if len(secs)>1 else None,total_interval_seconds=sum(secs))
def rollout(a,out):
    import rev02h_linearized_operator_v1 as h
    h.bootstrap()
    import jax, jax.numpy as jnp
    if jax.default_backend()!=a.expected_backend or jax.__version__!="0.9.0" or jax.config.read("jax_enable_x64"):
        raise RuntimeError("Use cfo-metal313 JAX 0.9.0 Float32 and requested backend")
    import rev02_equilibrium as base
    model,params,info=base.load_model(SimpleNamespace(checkpoint=a.checkpoint or base.DEFAULT_CKPT,step=180))
    if info["parameter_sha256"]!=HASH: raise RuntimeError("Checkpoint mismatch")
    def raw(q,t,b): return model.apply({"params":params},q[None],jnp.full((1,),t,dtype=jnp.float32),b[None,...,None])[0]
    steps=build(raw,jax,jnp,a.substeps); rows=[]; hashes={}
    for case in a.cases:
        path=a.references/case/"n64"/"reference.npz"; hashes[case]=hashfile(path)
        with np.load(path,allow_pickle=False) as f: data={k:f[k] for k in f.files}
        ts=times(a.tfinal,.02); n=len(ts); x=data["x"]; b=data["bathymetry"]; initial=data["initial"]; eta=float(data["eta"])
        r=data["exact"][:n]; pc=data["pyclaw"][:n]
        xx,bb,ee,rr=exact(case,64,ts)
        if not (np.array_equal(xx,x) and np.array_equal(b,bb) and eta==ee and np.array_equal(initial,r[0].astype(np.float32)) and np.array_equal(pc[0],initial) and np.allclose(rr,r,rtol=0,atol=1e-12) and len(data["time"])>=n and np.allclose(data["time"][:n],ts,rtol=0,atol=1e-12)):
            raise ValueError("Reference or protocol mismatch")
        folder=out/case; folder.mkdir()
        methods=[("original","original",1.5),("fixed_eta1p5","fixed",1.5)]
        if case=="lake_gaussian_eta1p0": methods.append(("fixed_matched_eta","fixed",eta))
        if case!="wet_dam_break": methods.append(("fv_nonlinear","fv_nonlinear",eta))
        fields={"PyClaw":pc}; saved=dict(time=ts,x=x,y=x,bathymetry=b,initial=initial,exact=r,pyclaw=pc)
        row=dict(case=case,method="pyclaw",status="completed",**measure(pc,r,r[0],case))
        add_features(row,pc,r,x,ts,case); rows.append(row)
        for name,m,e in methods:
            q,stats=integrate(steps[m],initial,b,eq_for(b,e),ts,jax,jnp)
            saved[name]=q; saved[name+"_time"]=ts[:len(q)]
            row=dict(case=case,method=name,reference_eta=e,completed_frames=len(q),initial_reconstruction_max=float(abs(q[0]-initial).max()),**stats)
            if stats["status"]=="completed":
                row.update(measure(q,r,r[0],case)); row["rel_l2_vs_pyclaw"]=ratio(norm(q-pc),norm(pc))
                add_features(row,q,r,x,ts,case); fields[name]=q
            rows.append(row); print(case,name,stats["status"],row.get("rel_l2"),flush=True)
        np.savez_compressed(folder/"fields.npz",**saved)
        plots(folder,case,x,ts,r,fields); csvout(out/"metrics.csv",rows)
    dump(out/"configuration.json",dict(checkpoint_sha256=HASH,backend=jax.default_backend(),jax_version=jax.__version__,
        substeps=a.substeps,output_dt=.02,reference_hashes=hashes,precision="Float32 model, Float64 diagnostics",
        note="Fixed eta=1.5 is frozen across cases; matched eta diagnostic supplied for alternate equilibrium. FV nonlinear excluded from dam-break."))
    dump(out/"summary.json",dict(status="completed" if all(r["status"]=="completed" for r in rows) else "completed_with_failures",rows=rows))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("self-test","reference","rollout"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cases",nargs="+",choices=CASES,default=list(CASES))
    p.add_argument("--resolutions",nargs="+",type=int,default=[64,128,256])
    p.add_argument("--tfinal",type=float,default=1.)
    p.add_argument("--references",type=Path)
    p.add_argument("--expected-backend",choices=("cpu","mps"),default="mps")
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--substeps",type=int,default=4)
    a=p.parse_args()
    if a.tfinal<=0 or a.tfinal>1 or a.substeps<1: p.error("Use 0<tfinal<=1 and positive substeps")
    if 64 not in a.resolutions or len(set(a.resolutions))!=len(a.resolutions) or any(n<16 or n%2 for n in a.resolutions): p.error("Include 64; unique even resolutions >=16")
    if a.mode=="rollout" and not a.references: p.error("--references required")
    a.out.mkdir(parents=True,exist_ok=False)
    check=self_test(); dump(a.out/"analytical_checks.json",check)
    if a.mode=="reference": reference(a,a.out)
    elif a.mode=="rollout": rollout(a,a.out)
    else: print(json.dumps(check,indent=2))
if __name__=="__main__": main()
