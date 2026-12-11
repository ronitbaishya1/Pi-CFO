#!/usr/bin/env python3
"""REV07C isolated local-branch scale ablation; run from repository root.
No training. Reference files from REV03DE --save-native required.
Each fine-resolution/variant run is separate; metrics use conserved cell averages.
"""
from __future__ import annotations
import argparse, json, platform, resource, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import rev03_canonical_benchmarks_v1 as c
import rev03de_radial_bathymetry_v1 as d

def load(path):
    with np.load(path,allow_pickle=False) as f: return {k:f[k] for k in f.files}

def prolong(q,n,kind):
    q=np.asarray(q); m=q.shape[-2]
    if q.shape[-3]!=m or n%m: raise ValueError("Expected integer square grid refinement")
    r=n//m
    if kind=="constant": return np.repeat(np.repeat(q,r,axis=-3),r,axis=-2)
    if kind!="linear": raise ValueError(kind)
    # Cell-centred coordinates; constant extension outside outer coarse centres.
    x=np.clip((np.arange(n)+.5)/r-.5,0,m-1)
    i=np.floor(x).astype(int); j=np.minimum(i+1,m-1); w=x-i
    shape=[1]*q.ndim; shape[-3]=n; a=w.reshape(shape)
    z=np.take(q,i,axis=-3)*(1-a)+np.take(q,j,axis=-3)*a
    shape=[1]*q.ndim; shape[-2]=n; a=w.reshape(shape)
    return np.take(z,i,axis=-2)*(1-a)+np.take(z,j,axis=-2)*a

def norm(z):
    # Chunk by frame to avoid allocating a second full Float64 trajectory.
    a=np.asarray(z)
    return float(np.sqrt(np.sum(a*a,dtype=np.float64)))
def rel(a,b):
    nb=norm(b)
    return norm(a)/nb if nb>1e-14 else None
def compare(q,r,b):
    # Framewise metrics; keep resident memory bounded at 256.
    sums=np.zeros(10); mx=0.; mn=float("inf")
    eq=c.eq_for(b,1.5).astype(np.float64)
    for i in range(len(q)):
        a=np.asarray(q[i],np.float64); z=np.asarray(r[i],np.float64); e=a-z
        sums[:4]+= [np.sum(e*e),np.sum(z*z),np.sum((z-eq)**2),np.sum((z-r[0])**2)]
        sums[4:7]+=np.sum(e*e,axis=(0,1)); sums[7:10]+=np.sum(z*z,axis=(0,1))
        mx=max(mx,float(abs(e).max())); mn=min(mn,float(a[...,0].min()))
    ratio=lambda x,y: float(np.sqrt(x/y)) if y>1e-28 else None
    row=dict(rel_l2=ratio(sums[0],sums[1]),perturbation_rel_l2=ratio(sums[0],sums[2]),
        dynamic_rel_l2=ratio(sums[0],sums[3]),final_rel_l2=rel(q[-1]-r[-1],r[-1]),
        initial_rel_l2=rel(q[0]-r[0],r[0]),max_abs=mx,min_depth=mn,
        mass_rel_change=float((q[-1,...,0].sum(dtype=np.float64)-q[0,...,0].sum(dtype=np.float64))/q[0,...,0].sum(dtype=np.float64)))
    for j,k in enumerate(("h","hu","hv")): row[k+"_rel_l2"]=ratio(sums[4+j],sums[7+j])
    return row

def check_inputs(a,case,n):
    root=a.references; cr=a.coarse
    meta=json.loads((root/"summary.json").read_text())
    conf=json.loads((cr/"configuration.json").read_text())
    if conf["checkpoint_sha256"]!=c.HASH or conf["substeps"]!=4: raise ValueError("Coarse checkpoint or substep mismatch")
    rp=root/case/"reference.npz"
    sha=c.hashfile(rp)
    if sha!=meta["reference_hashes"][case] or sha!=conf["reference_hashes"][case]: raise ValueError("Coarse reference fingerprint mismatch")
    ref=load(rp); coarse=load(cr/case/"fields.npz")
    ts=c.times(a.tfinal,.02); k=len(ts)
    if len(ref["time"])<k or not np.allclose(ref["time"][:k],ts,rtol=0,atol=1e-12): raise ValueError("Coarse times")
    for key in ("initial","bathymetry","time","pyclaw_n64","pyclaw_n128","pyclaw_n256"):
        if not np.array_equal(coarse[key],ref[key]): raise ValueError("Coarse fields mismatch: "+key)
    if coarse["original"].shape!=ref["pyclaw_n64"].shape or not np.isfinite(coarse["original"]).all(): raise ValueError("Incomplete coarse prediction")
    data={}
    for m in sorted({n,256}):
        path=root/case/f"native_n{m}.npz"
        f=load(path)
        x,b,q=d.initial(case,m)
        if not (np.array_equal(f["initial"],q) and np.array_equal(f["bathymetry"],b) and np.array_equal(f["x"],x) and np.array_equal(f["y"],x)): raise ValueError("Native grid/input mismatch")
        if not np.array_equal(f["time"],ref["time"]) or f["reference"].shape!=(len(f["time"]),m,m,3): raise ValueError("Native times/shapes")
        if not np.isfinite(f["reference"]).all() or f["reference"][...,0].min()<=0 or not np.array_equal(f["reference"][0],q): raise ValueError("Invalid native reference")
        delta=float(abs(d.restrict(f["reference"][:k],64)-ref[f"pyclaw_n{m}"][:k]).max())
        if delta>1e-12: raise ValueError("Native/restricted reference discrepancy "+str(delta))
        data[m]=dict(x=x,b=b,q0=q,ref=f["reference"][:k],sha=c.hashfile(path),restriction_error=delta)
    fine=data[n]; target=d.restrict(data[256]["ref"],n) if n<256 else data[256]["ref"]
    return ts,ref,coarse,fine,target,data[256]["sha"]

def self_test():
    rng=np.random.default_rng(23)
    q=rng.normal(size=(3,8,8,3))
    z=prolong(q,32,"constant")
    err=float(abs(d.restrict(z,8)-q).max())
    assert err<2e-15
    q=np.ones((2,8,8,3))*2
    assert np.array_equal(prolong(q,16,"linear"),np.ones((2,16,16,3))*2)
    x=np.arange(8,dtype=float); q=np.broadcast_to(x[None,:,None,None],(1,8,8,1))
    z=prolong(q,16,"linear")[0,:,0,0]
    assert np.allclose(z,np.clip((np.arange(16)+.5)/2-.5,0,7))
    b=np.zeros((8,8)); q=np.zeros((2,8,8,3)); q[...,0]=1.5; q[1,...,1]=.1
    assert compare(q,q,b)["rel_l2"]==0
    return dict(pass_check=True,constant_restriction_max_error=err,bilinear_constant_exact=True,bilinear_affine_interior=True,metric_identity=True)

def rss():
    v=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(v*(1 if platform.system()=="Darwin" else 1024)/2**30)

def model_for(model,n,variant):
    kw=dict(dx=5/n,dy=5/n)
    if variant not in ("direct","canonical","canonical_unet","canonical_geometry"):
        raise ValueError(variant)
    kw.update(canonical_geometry_resolution=64 if variant in ("canonical","canonical_geometry") else None,
              canonical_unet_resolution=64 if variant in ("canonical","canonical_unet") else None,
              canonical_downsample_mode="area",canonical_upsample_mode="linear",
              canonical_native_blend=0.,source_resolution_filter=None)
    return model.clone(**kw)

def raw_for(model,params,jax,jnp):
    def raw(q,t,b):
        return model.apply({"params":params},q[None],jnp.full((1,),t,dtype=jnp.float32),b[None,...,None])[0]
    return raw

def consistency(pred,coarse,ref,b):
    q=d.restrict(pred,64); z=coarse[:len(q)]
    return dict(rollout_restriction_rel_l2=rel(q-z,z),
        rollout_restriction_perturbation_rel_l2=rel(q-z,z-c.eq_for(b,1.5)),
        rollout_restriction_vs_ref_rel_l2=rel(q-ref[:len(q)],ref[:len(q)]),
        initial_restriction_max=float(abs(q[0]-z[0]).max()))

def detail_metrics(q,r):
    # Subcell detail relative to piecewise constant reconstruction from 64.
    en=rn=0.
    for a,b in zip(q,r):
        a=np.asarray(a,np.float64); b=np.asarray(b,np.float64)
        za=a-prolong(d.restrict(a,64),a.shape[0],"constant")
        zb=b-prolong(d.restrict(b,64),b.shape[0],"constant")
        en+=np.sum((za-zb)**2); rn+=np.sum(zb**2)
    return float(np.sqrt(en/rn)) if rn>1e-28 else None

def plot(folder,case,ref,b,entries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    entries=[("Refined PyClaw",ref)]+entries
    fig,ax=plt.subplots(len(entries),3,figsize=(10,2.5*len(entries)),squeeze=False,layout="constrained")
    for j,k in enumerate(("Free surface","hu","hv")):
        vals=[q[-1,...,j]+(b if j==0 else 0) for _,q in entries]
        lo=min(v.min() for v in vals); hi=max(v.max() for v in vals)
        if j: hi=max(abs(lo),abs(hi),1e-9);lo=-hi
        if hi==lo: hi+=1e-9
        for i,((name,_),v) in enumerate(zip(entries,vals)):
            im=ax[i,j].imshow(v.T,origin="lower",extent=(-2.5,2.5,-2.5,2.5),vmin=lo,vmax=hi,cmap="viridis" if j==0 else "coolwarm")
            ax[i,j].set_title(name+" "+k,fontsize=9)
        fig.colorbar(im,ax=ax[:,j],shrink=.75)
    fig.savefig(folder/"fields.png",dpi=160);fig.savefig(folder/"fields.pdf");plt.close(fig)

def rollout(a):
    import rev02h_linearized_operator_v1 as h
    h.bootstrap()
    import jax,jax.numpy as jnp
    if jax.default_backend()!=a.expected_backend or jax.__version__!="0.9.0" or jax.config.read("jax_enable_x64"): raise RuntimeError("Use cfo-metal313 JAX 0.9.0 Float32 and requested backend")
    import rev02_equilibrium as base
    start=time.perf_counter()
    model,params,info=base.load_model(SimpleNamespace(checkpoint=a.checkpoint or base.DEFAULT_CKPT,step=180))
    if info["parameter_sha256"]!=c.HASH: raise RuntimeError("Checkpoint mismatch")
    restore=time.perf_counter()-start
    raw64=raw_for(model,params,jax,jnp); modeln=model_for(model,a.resolution,a.variant)
    raw=raw_for(modeln,params,jax,jnp); field=jax.jit(raw); field64=jax.jit(raw64)
    step=c.build(raw,jax,jnp,4)["original"]
    rows=[]; commute=[]; timings=[]; geometry={}; hashes={}
    for case in a.cases:
        ts,ref,coarse,fine,target,hash256=check_inputs(a,case,a.resolution)
        n=a.resolution;k=len(ts); b=fine["b"]; q0=fine["q0"]; pc=ref["pyclaw_n64"][:k]; cfo=coarse["original"][:k]
        folder=a.out/case;folder.mkdir()
        hashes[case]=dict(native=fine["sha"],n256=hash256,restriction_error=fine["restriction_error"])
        # Native fine grid plus optional prolonged initial state control.
        if a.input=="lifted":
            q0=prolong(ref["initial"],n,"constant").astype(np.float32)
            b=prolong(ref["bathymetry"][...,None],n,"constant")[...,0].astype(np.float32)
        for i in sorted({0,k//2,k-1}):
            q=fine["ref"][i].astype(np.float32); bb=fine["b"]
            qr=d.restrict(q,64).astype(np.float32); br=d.restrict(bb[...,None],64)[...,0].astype(np.float32)
            fn=np.asarray(jax.device_get(field(jnp.asarray(q),jnp.float32(ts[i]),jnp.asarray(bb))),np.float64)
            fc=np.asarray(jax.device_get(field64(jnp.asarray(qr),jnp.float32(ts[i]),jnp.asarray(br))),np.float64)
            if not np.isfinite(fn).all() or not np.isfinite(fc).all(): raise RuntimeError("Nonfinite vector field")
            rd=d.restrict(fn,64)-fc
            commute.append(dict(case=case,resolution=n,variant=a.variant,time=float(ts[i]),relative_l2=rel(rd,fc),max_abs=float(abs(rd).max()),
                **{ch+"_relative_l2":rel(rd[...,j],fc[...,j]) for j,ch in enumerate(("h","hu","hv"))}))
        peak_before=rss()
        pred,stats=c.integrate(step,q0,b,c.eq_for(b,1.5),ts,jax,jnp)
        peak_after=rss()
        timing=dict(case=case,resolution=n,variant=a.variant,input=a.input,peak_rss_before_gib=peak_before,peak_rss_after_gib=peak_after,**stats)
        timings.append(timing); print(timing,flush=True)
        np.savez_compressed(folder/"prediction.npz",time=ts[:len(pred)],x=fine["x"],y=fine["x"],bathymetry=b,initial=q0,prediction=pred)
        methods=[("pyclaw_native",fine["ref"]),("cfo64_constant",prolong(cfo,n,"constant")),("cfo64_linear",prolong(cfo,n,"linear")),
                 ("pyclaw64_constant",prolong(pc,n,"constant")),("pyclaw64_linear",prolong(pc,n,"linear"))]
        if stats["status"]=="completed":
            methods.append(("direct_"+a.variant,pred))
            c.dump(folder/"consistency.json",consistency(pred,cfo,ref["pyclaw_n256"],ref["bathymetry"]))
        else: rows.append(dict(case=case,resolution=n,variant=a.variant,method="direct_"+a.variant,status="failed",input=a.input))
        # Use physical target bathymetry for normalization even in lifted-input control.
        for name,q in methods:
            row=dict(case=case,resolution=n,variant=a.variant,method=name,status="completed",input=a.input,
                **compare(q,target,fine["b"]))
            row["vs_native_rel_l2"]=compare(q,fine["ref"],fine["b"])["rel_l2"]
            row["subcell_detail_rel_l2"]=detail_metrics(q,target)
            row.update(d.features(d.restrict(q,64),ref["bathymetry"],case))
            rows.append(row)
        if stats["status"]=="completed":
            geometry[case]=dict(reference=d.restrict(target,64),prediction=d.restrict(pred,64))
        plot(folder,case,target,fine["b"],[(name,q) for name,q in methods if name in ("cfo64_linear","pyclaw64_linear","direct_"+a.variant)])
        c.csvout(a.out/"metrics.csv",rows);c.csvout(a.out/"generator_consistency.csv",commute);c.csvout(a.out/"timing.csv",timings)
        del methods,pred,target,fine,ref,coarse,cfo,pc,q
    cf=[]
    for flat,bed in d.PAIRS:
        if flat not in geometry or bed not in geometry: continue
        f,g=geometry[flat],geometry[bed]
        effect=lambda key:(g[key]-g[key][0])-(f[key]-f[key][0])
        r=effect("reference");z=effect("prediction")
        cf.append(dict(pair=flat+" -> "+bed,resolution=a.resolution,variant=a.variant,relative_l2=rel(z-r,r),norm_ratio=rel(z,r),
          cosine=float(np.vdot(z,r)/(norm(z)*norm(r))) if norm(z)*norm(r)>1e-14 else None))
    c.csvout(a.out/"counterfactual.csv",cf)
    c.dump(a.out/"summary.json",dict(status="completed" if all(x["status"]=="completed" for x in timings) else "completed_with_failures",
       checkpoint_sha256=c.HASH,model_restore_seconds=restore,backend=jax.default_backend(),jax_version=jax.__version__,resolution=a.resolution,variant=a.variant,input=a.input,
       reference_hashes=hashes,substeps=4,output_dt=.02,tfinal=a.tfinal,rows=rows,timing=timings,counterfactual=cf,
       note="Fine target restricted from 256; native 256 comparison is identity, not exact-solution error. Rollout time includes first interval, not accuracy/plot/file I/O. RSS is process high-water, not GPU VRAM."))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("self-test","audit","rollout"),required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--references",type=Path,default=Path("results/pof_revision/REV03DE_reference_full_v1"))
    p.add_argument("--coarse",type=Path,default=Path("results/pof_revision/REV03DE_MPS_full_v1"))
    p.add_argument("--cases",nargs="+",choices=list(d.CASES),default=list(d.CASES))
    p.add_argument("--resolution",type=int,choices=(128,256),default=128)
    p.add_argument("--variant",choices=("direct","canonical","canonical_unet","canonical_geometry"),default="direct")
    p.add_argument("--input",choices=("native","lifted"),default="native")
    p.add_argument("--tfinal",type=float,default=1.)
    p.add_argument("--expected-backend",choices=("cpu","mps"),default="mps")
    p.add_argument("--checkpoint",type=Path)
    a=p.parse_args()
    if not 0<a.tfinal<=1 or len(set(a.cases))!=len(a.cases): p.error("Invalid time/cases")
    c.times(a.tfinal,.02)
    a.out.mkdir(parents=True,exist_ok=False)
    c.dump(a.out/"self_test.json",self_test())
    if a.mode=="audit":
        rows=[]
        for case in a.cases:
            for n in (128,256):
                ts,ref,coarse,fine,target,sha=check_inputs(a,case,n)
                rows.append(dict(case=case,resolution=n,native_sha256=fine["sha"],reference256_sha256=sha,
                    restriction_error=fine["restriction_error"],initial_restriction_max=float(abs(d.restrict(fine["q0"],64)-ref["initial"]).max())))
                del ts,ref,coarse,fine,target
        c.dump(a.out/"audit.json",dict(pass_check=True,rows=rows));print("Reference audit passed",flush=True)
    elif a.mode=="rollout": rollout(a)
    else: print("Self-test passed")
if __name__=="__main__": main()
