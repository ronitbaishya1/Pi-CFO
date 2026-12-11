#!/usr/bin/env python3
"""REV03D-E radial and terrain benchmarks. Run from repository root.
Reference in swegen; rollout in cfo-metal313. Reuses REV03A-C and PyClaw helper.
No training or changes to checkpoint. All diagnostics use conserved cell averages.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import rev03_canonical_benchmarks_v1 as c

CASES={"D1_center_flat":(0.,0.,"flat"),"D2_shift_flat":(-.45,.35,"flat"),
       "E1_center_gaussian":(0.,0.,"gaussian"),"E2_shift_ridge":(-.45,.35,"ridge")}
ETA=1.5
AMP=.5
RADIUS=.6
FINE=256
SUB=8
RES=(64,128,256)
PAIRS=(("D1_center_flat","E1_center_gaussian"),("D2_shift_flat","E2_shift_ridge"))
def restrict(q,n):
    q=np.asarray(q)
    ny,nx=q.shape[-3:-1]
    if nx!=ny or nx%n: raise ValueError("Invalid restriction grid")
    r=nx//n
    return q.reshape(*q.shape[:-3],n,r,n,r,q.shape[-1]).mean(axis=(-4,-2),dtype=np.float64)
def initial(case,n):
    # Common 2048^2 midpoint subcell quadrature; all three levels restrict same
    # approximate underlying cell averages, then cast to Float32 for matched input.
    xc,yc,terrain=CASES[case]
    N=FINE*SUB
    x=-2.5+(np.arange(N)+.5)*5/N
    X=x[:,None]; Y=x[None,:]
    frac=((X-xc)**2+(Y-yc)**2<=RADIUS**2).reshape(n,N//n,n,N//n).mean((1,3))
    if terrain=="flat": b=np.zeros((n,n))
    else:
        if terrain=="gaussian": z=.20*np.exp(-.5*((X-.35)/.45)**2-.5*((Y+.20)/.45)**2)
        else: z=.23*np.exp(-.5*((np.cos(np.pi/4)*X+np.sin(np.pi/4)*Y-.15)/.25)**2)
        b=z.reshape(n,N//n,n,N//n).mean((1,3))
    q=np.zeros((n,n,3),np.float32)
    q[...,0]=(ETA+AMP*frac-b).astype(np.float32)
    return -2.5+(np.arange(n)+.5)*5/n,b.astype(np.float32),q
def relative(a,b): return c.ratio(c.norm(a),c.norm(b))
def audit_dataset(path,out):
    import h5py
    rows=[]
    with h5py.File(path,"r") as f:
        centres=-2.5+(np.arange(64)+.5)*5/64
        for k in ("x","y"):
            if not np.allclose(f[k][:],centres,rtol=0,atol=1e-7): raise ValueError("Dataset grid mismatch")
        for split in ("train","eval","test_id"):
            g=f[split]; q=np.asarray(g["q"][:,0],np.float64); b=np.asarray(g["bathymetry"],np.float64)
            if b.ndim==4 and b.shape[-1]==1: b=b[...,0]
            if q.shape[1:]!=(64,64,3) or b.shape!=(len(q),64,64): raise ValueError("Dataset shape mismatch")
            for case in CASES:
                _,bc,qc=initial(case,64)
                eta=q[...,0]+b; ec=qc[...,0].astype(np.float64)+bc
                e=np.sqrt(np.mean((eta-ec)**2,axis=(1,2)))
                z=np.sqrt(np.mean((b-bc)**2,axis=(1,2)))
                m=np.sqrt(np.mean((q[...,1:]-qc[...,1:])**2,axis=(1,2,3)))
                d=np.sqrt(e**2+z**2+2*m**2)
                for i in np.argsort(d)[:3]:
                    rows.append(dict(case=case,split=split,index=int(i),joint_rms=float(d[i]),surface_rms=float(e[i]),bed_rms=float(z[i]),momentum_rms=float(m[i]),
                        exact_input_match=bool(np.array_equal(q[i],qc) and np.array_equal(b[i],bc))))
    c.csvout(out/"dataset_similarity.csv",rows)
    c.dump(out/"dataset_audit.json",dict(dataset_sha256=c.hashfile(path),rows=rows,note="Unweighted joint RMS in nondimensional variables; nearest matches, not a calibrated OOD classifier. No model selection."))
def self_test():
    max_init=0.; max_bed=0.; area=[]
    for case in CASES:
        _,b,q=initial(case,64); _,bf,qf=initial(case,256)
        max_init=max(max_init,float(abs(restrict(qf,64)-q).max()))
        max_bed=max(max_bed,float(abs(restrict(bf[...,None],64)[...,0]-b).max()))
        area.append(float(((q[...,0].astype(np.float64)+b-ETA)/AMP).sum()*(5/64)**2))
        assert q[...,0].min()>0
        assert abs(area[-1]-np.pi*RADIUS**2)<.001
    rng=np.random.default_rng(3); z=rng.normal(size=(2,256,256,3))
    mass=float(abs(z.sum((1,2))*(5/256)**2-restrict(z,64).sum((1,2))*(5/64)**2).max())
    assert max(max_init,max_bed)<3e-7 and mass<1e-12
    return dict(pass_check=True,max_initial_restriction_error=max_init,max_bed_restriction_error=max_bed,
        conservative_integral_error=mass,represented_disk_area=area,exact_disk_area=float(np.pi*RADIUS**2))
def polar(q,case):
    # Common 64-grid angular sampling; bilinear interpolation, no extrapolation.
    xc,yc,_=CASES[case]; n=q.shape[1]; dx=5/n
    r=np.linspace(.08,1.88,91); th=np.arange(128)*2*np.pi/128
    X=xc+r[:,None]*np.cos(th); Y=yc+r[:,None]*np.sin(th)
    ix=(X+2.5)/dx-.5; iy=(Y+2.5)/dx-.5
    i=np.floor(ix).astype(int); j=np.floor(iy).astype(int); a=ix-i; b=iy-j
    if min(i.min(),j.min())<0 or max(i.max(),j.max())>=n-1: raise ValueError("Polar outside grid")
    f=((1-a)*(1-b))[None,...,None]*q[:,i,j]+(a*(1-b))[None,...,None]*q[:,i+1,j]+((1-a)*b)[None,...,None]*q[:,i,j+1]+(a*b)[None,...,None]*q[:,i+1,j+1]
    mr=f[...,1]*np.cos(th)+f[...,2]*np.sin(th); mt=-f[...,1]*np.sin(th)+f[...,2]*np.cos(th)
    return r, f[...,0], mr, mt
def features(q,b,case):
    r,h,mr,mt=polar(q,case)
    amp=mr[-1].mean(1)
    j=int(np.argmax(amp))
    row=dict(radial_momentum_peak_radius=float(r[j]) if amp[j]>1e-10 else None,radial_momentum_peak=float(amp[j]),
        tangential_momentum_rms=float(np.sqrt(np.mean(mt**2))),
        angular_depth_rms=float(np.sqrt(np.mean((h-h.mean(2,keepdims=True))**2))),
        angular_radial_momentum_rms=float(np.sqrt(np.mean((mr-mr.mean(2,keepdims=True))**2))),
        boundary_change_max=float(max(abs(q[...,0]-q[0,...,0])[:,0,:].max(),abs(q[...,0]-q[0,...,0])[:,-1,:].max(),abs(q[...,0]-q[0,...,0])[:,:,0].max(),abs(q[...,0]-q[0,...,0])[:,:,-1].max())))
    return row
def metrics(q,ref,b,case):
    row=c.measure(q,ref,ref[0],case)
    # REV03 measure uses y-variation only for planar flows; not relevant here.
    row.pop("y_variation_rms",None); row.pop("transverse_momentum_rms",None)
    row["perturbation_rel_l2"]=relative(q-ref,ref-c.eq_for(b,ETA))
    for j,k in enumerate(("h","hu","hv")): row[k+"_rel_l2"]=relative(q[...,j]-ref[...,j],ref[...,j])
    row.update(features(q,b,case))
    r,h,mr,mt=polar(ref,case)
    amp=mr[-1].mean(1); j=int(np.argmax(amp))
    target=float(r[j]) if amp[j]>1e-10 else None
    row["reference_radial_momentum_peak_radius"]=target
    loc=row["radial_momentum_peak_radius"]
    row["radial_momentum_peak_radius_error"]=abs(loc-target) if loc is not None and target is not None else None
    return row
def plot(out,case,ts,b,fields,ref,reference_label="PyClaw 256 restricted"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    entries=[(reference_label,ref)]+list(fields.items())
    fig,axs=plt.subplots(len(entries),3,figsize=(10,2.8*len(entries)),squeeze=False,layout="constrained")
    for j,label in enumerate(("Free surface","x momentum","y momentum")):
        vals=[q[-1,...,j]+(b if j==0 else 0) for _,q in entries]
        lo,hi=min(v.min() for v in vals),max(v.max() for v in vals)
        if j: hi=max(abs(lo),abs(hi),1e-8); lo=-hi
        if hi==lo: hi+=1e-8
        for i,((name,_),v) in enumerate(zip(entries,vals)):
            im=axs[i,j].imshow(v.T,origin="lower",extent=(-2.5,2.5,-2.5,2.5),vmin=lo,vmax=hi,cmap="viridis" if j==0 else "coolwarm")
            axs[i,j].set(title=f"{name}: {label}",xlabel="x",ylabel="y")
        fig.colorbar(im,ax=axs[:,j],shrink=.75)
    fig.savefig(out/"01_fields.png",dpi=180); fig.savefig(out/"01_fields.pdf"); plt.close(fig)
    fig,ax=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    for name,q in entries:
        r,h,mr,mt=polar(q,case)
        for a,z in zip(ax,(h[-1].mean(1),mr[-1].mean(1),np.sqrt(np.mean(mt[-1]**2,axis=1)))): a.plot(r,z,label=name)
    for a,title in zip(ax,("Depth","Radial momentum","Tangential momentum RMS")):
        a.set(xlabel="Radius",ylabel=title,title=f"t={ts[-1]:g}"); a.grid(alpha=.2); a.legend(fontsize=7)
    fig.savefig(out/"02_radial_profiles.png",dpi=180); fig.savefig(out/"02_radial_profiles.pdf"); plt.close(fig)
def reference(a,out):
    from rev02f_pyclaw_reference import run
    ts=c.times(a.tfinal,.02); fine=c.times(a.tfinal,.005)
    rows=[]; conv=[]; hashes={}
    for case in a.cases:
        folder=out/case; folder.mkdir()
        grids={}
        for n in a.resolutions:
            x,b,q0=initial(case,n)
            q,tt,sec,settings=run(b,q0,fine)
            q=q[::4].copy()
            if not np.array_equal(q[0],q0) or not np.allclose(tt[::4],ts,atol=1e-8,rtol=0): raise ValueError("PyClaw reference mismatch")
            grids[n]=q
            rows.append(dict(case=case,resolution=n,seconds=sec,min_depth=float(q[...,0].min()),mass_rel_change=float((q[-1,...,0]-q[0,...,0]).sum()/q[0,...,0].sum()),**settings))
            print(case,n,sec,flush=True)
            if a.save_native and n!=64: np.savez_compressed(folder/f"native_n{n}.npz",time=ts,x=x,y=x,bathymetry=b,initial=q0,reference=q)
        x,b,q0=initial(case,64)
        saved=dict(time=ts,x=x,y=x,bathymetry=b,initial=q0)
        for n,q in grids.items(): saved[f"pyclaw_n{n}"]=restrict(q,64)
        for n,m in zip(a.resolutions[:-1],a.resolutions[1:]):
            low=grids[n]; high=restrict(grids[m],n); _,bc,_=initial(case,n)
            conv.append(dict(case=case,coarse=n,fine=m,comparison_grid=n,**metrics(low,high,bc,case)))
        dest=folder/"reference.npz"; np.savez_compressed(dest,**saved); hashes[case]=c.hashfile(dest)
        if len(grids)>1: plot(folder,case,ts,b,{f"PyClaw {n} restricted":saved[f"pyclaw_n{n}"] for n in a.resolutions[:-1]},saved[f"pyclaw_n{a.resolutions[-1]}"],reference_label=f"PyClaw {a.resolutions[-1]} restricted")
        c.csvout(out/"reference_metrics.csv",rows); c.csvout(out/"refinement.csv",conv)
    c.dump(out/"summary.json",dict(status="completed",rows=rows,refinement=conv,reference_hashes=hashes,
        initial_condition="Common 2048^2 midpoint subcell quadrature then Float32 cast; initial eta=1.5+0.5 disk fraction, depth=eta-bed",
        reference_output_dt=.005,comparison_output_dt=.02,resolutions=a.resolutions))
def counterfactual(out,fields):
    rows=[]
    for flat,bed in PAIRS:
        if flat not in fields or bed not in fields: continue
        f,g=fields[flat],fields[bed]
        def effect(key):
            a,b=f[key],g[key]
            return (b-b[0])-(a-a[0])
        ref=effect("pyclaw_n256")
        for key in ("pyclaw_n64","pyclaw_n128","original","fixed_eta1p5"):
            if key not in f or key not in g or f[key].shape!=f["pyclaw_n256"].shape or g[key].shape!=g["pyclaw_n256"].shape: continue
            z=effect(key); rows.append(dict(pair=f"{flat} -> {bed}",method=key,relative_l2=relative(z-ref,ref),
                norm_ratio=relative(z,ref),reference_norm=c.norm(ref),effect_norm=c.norm(z),
                cosine=float(np.vdot(z.ravel(),ref.ravel())/(c.norm(z)*c.norm(ref))) if min(c.norm(z),c.norm(ref))>1e-14 else None))
        np.savez_compressed(out/f"counterfactual_{bed}.npz",time=f["time"],reference_effect=ref,
            **{k+"_effect":effect(k) for k in ("original","fixed_eta1p5","pyclaw_n64","pyclaw_n128") if k in f and k in g and f[k].shape==f["pyclaw_n256"].shape and g[k].shape==g["pyclaw_n256"].shape})
    c.csvout(out/"counterfactual.csv",rows)
    return rows
def rollout(a,out):
    import rev02h_linearized_operator_v1 as h
    h.bootstrap()
    import jax, jax.numpy as jnp
    if jax.default_backend()!=a.expected_backend or jax.__version__!="0.9.0" or jax.config.read("jax_enable_x64"): raise RuntimeError("Use cfo-metal313 JAX 0.9.0 Float32 and requested backend")
    import rev02_equilibrium as base
    model,params,info=base.load_model(SimpleNamespace(checkpoint=a.checkpoint or base.DEFAULT_CKPT,step=180))
    if info["parameter_sha256"]!=c.HASH: raise RuntimeError("Checkpoint mismatch")
    def raw(q,t,b): return model.apply({"params":params},q[None],jnp.full((1,),t,dtype=jnp.float32),b[None,...,None])[0]
    steps=c.build(raw,jax,jnp,a.substeps); rows=[]; fields={}; hashes={}
    source=json.loads((a.references/"summary.json").read_text())
    for case in a.cases:
        path=a.references/case/"reference.npz"; hashes[case]=c.hashfile(path)
        if hashes[case]!=source["reference_hashes"][case]: raise ValueError("Reference hash mismatch")
        with np.load(path,allow_pickle=False) as f: data={k:f[k] for k in f.files}
        ts=c.times(a.tfinal,.02); n=len(ts); x,b,q0=initial(case,64)
        if not np.array_equal(data["x"],x) or not np.array_equal(data["bathymetry"],b) or not np.array_equal(data["initial"],q0) or len(data["time"])<n or not np.allclose(data["time"][:n],ts,rtol=0,atol=1e-12): raise ValueError("Reference protocol mismatch")
        saved=dict(time=ts,x=x,y=x,bathymetry=b,initial=q0)
        for res in RES:
            q=data[f"pyclaw_n{res}"][:n]
            if q.shape!=(n,64,64,3) or not np.isfinite(q).all() or q[...,0].min()<=0: raise ValueError("Invalid reference")
            saved[f"pyclaw_n{res}"]=q
        ref=saved["pyclaw_n256"]; pc=saved["pyclaw_n64"]; folder=out/case; folder.mkdir()
        for res in (64,128):
            q=saved[f"pyclaw_n{res}"]; rows.append(dict(case=case,method=f"pyclaw_n{res}",status="completed",**metrics(q,ref,b,case)))
        vis={"PyClaw 64":pc}
        for name,method in (("original","original"),("fixed_eta1p5","fixed")):
            q,stats=c.integrate(steps[method],q0,b,c.eq_for(b,ETA),ts,jax,jnp)
            saved[name]=q; saved[name+"_time"]=ts[:len(q)]
            row=dict(case=case,method=name,completed_frames=len(q),**stats)
            if stats["status"]=="completed":
                row.update(metrics(q,ref,b,case)); row["rel_l2_vs_pyclaw64"]=relative(q-pc,pc)
                vis[name]=q
            rows.append(row); print(case,name,stats["status"],row.get("rel_l2"),flush=True)
        np.savez_compressed(folder/"fields.npz",**saved); fields[case]=saved
        plot(folder,case,ts,b,vis,ref); c.csvout(out/"metrics.csv",rows)
    cf=counterfactual(out,fields)
    c.dump(out/"configuration.json",dict(checkpoint_sha256=c.HASH,backend=jax.default_backend(),jax_version=jax.__version__,substeps=a.substeps,reference_hashes=hashes,
        dataset_sha256=c.hashfile(a.dataset),note="Same initial eta across paired terrain cases; counterfactual compares changes from initial conserved state, not raw state difference. No exact radial reference."))
    c.dump(out/"summary.json",dict(status="completed" if all(r["status"]=="completed" for r in rows) else "completed_with_failures",rows=rows,counterfactual=cf))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("self-test","audit","reference","rollout"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--cases",nargs="+",choices=list(CASES),default=list(CASES))
    p.add_argument("--resolutions",nargs="+",type=int,choices=RES,default=list(RES))
    p.add_argument("--tfinal",type=float,default=1.)
    p.add_argument("--references",type=Path)
    p.add_argument("--dataset",type=Path,default=Path("data/shallow_water_bathy/swe_bathy_64_id.h5"))
    p.add_argument("--checkpoint",type=Path)
    p.add_argument("--expected-backend",choices=("cpu","mps"),default="mps")
    p.add_argument("--substeps",type=int,default=4)
    p.add_argument("--save-native",action="store_true",help="Additionally save native 128/256 full fields for later REV06; large files.")
    a=p.parse_args()
    if not 0<a.tfinal<=1 or a.substeps<1 or len(set(a.cases))!=len(a.cases) or a.resolutions!=sorted(set(a.resolutions)) or 64 not in a.resolutions: p.error("Invalid cases, resolutions or integration")
    c.times(a.tfinal,.02)
    if a.mode=="rollout" and not a.references: p.error("--references required (full 64/128/256)")
    a.out.mkdir(parents=True,exist_ok=False)
    check=self_test(); c.dump(a.out/"self_test.json",check)
    if a.mode=="audit": audit_dataset(a.dataset,a.out)
    elif a.mode=="reference": reference(a,a.out)
    elif a.mode=="rollout": rollout(a,a.out)
    else: print(json.dumps(check,indent=2))
if __name__=="__main__": main()
