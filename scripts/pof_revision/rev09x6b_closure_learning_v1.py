#!/usr/bin/env python3
"""REV09X6B: equilibrium-gauged closure, new wet SWE data, ridge baselines.
No JAX, original checkpoint or reference forcing during autonomous rollouts.
Train/validation/test split is by complete trajectory; separate fine scales.
Uses REV09X6A/X5 unchanged. Requires NumPy + Matplotlib.
"""
from pathlib import Path
import argparse, json, time, hashlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rev09x6a_closure_oracle_v1 as a6
fv=a6.fv
d=a6.d
NAMES=("flat","gaussian","ridge","double")
MODELS=("linear","nonlinear")
LAM=(1e-6,1e-4,1e-2)
VERSION="X6B_v1"
def norm(x): return float(np.linalg.norm(np.asarray(x).ravel()))
def rel(a,b): return d.ratio(norm(a-b),norm(b))
def eq(b,eta):
    q=np.zeros(b.shape+(3,),float);q[...,0]=eta-b;fv.check(q);return q
def specs(pilot):
    counts=(4,2,2) if pilot else (16,4,4)
    out=[]
    for si,(split,count) in enumerate(zip(("train","val","test"),counts)):
        for i in range(count):
            rng=np.random.default_rng(2026120900+(1000 if pilot else 0)+100*si+i)
            terrain=NAMES[i%4] if not pilot or split=="train" else NAMES[(i+si)%4]
            out.append(dict(case=f"{split}_{i:02d}",split=split,terrain=terrain,
                eta=float(rng.uniform(1.15,1.65)),amp=float(rng.uniform(.18,.48)),
                radius=float(rng.uniform(.38,.68)),xc=float(rng.uniform(-.40,.40)),
                yc=float(rng.uniform(-.40,.40)),bed_amp=float(rng.uniform(.12,.30)),
                bx=float(rng.uniform(-.65,.65)),by=float(rng.uniform(-.65,.65)),
                sx=float(rng.uniform(.30,.60)),sy=float(rng.uniform(.30,.60)),
                angle=float(rng.uniform(-np.pi,np.pi))))
    return out
def initial(s,n):
    # Common quadrature grid ensures identical restricted initial cell averages.
    N=2048
    if N%n:raise ValueError("unaligned grid")
    x=-2.5+(np.arange(N)+.5)*5/N;X=x[:,None];Y=x[None,:]
    def average(v):return v.reshape(n,N//n,n,N//n).mean((1,3))
    def hill(xc,yc,sx,sy):return np.exp(-.5*((X-xc)/sx)**2-.5*((Y-yc)/sy)**2)
    if s["terrain"]=="flat": b=np.zeros((n,n))
    elif s["terrain"]=="gaussian":b=s["bed_amp"]*average(hill(s["bx"],s["by"],s["sx"],s["sy"]))
    elif s["terrain"]=="ridge":
        b=s["bed_amp"]*average(np.exp(-.5*((np.cos(s["angle"])*(X-s["bx"])+np.sin(s["angle"])*(Y-s["by"]))/s["sx"])**2))
    else:b=s["bed_amp"]*average(.6*hill(s["bx"],s["by"],s["sx"],s["sy"])+.4*hill(-s["bx"]+.3,-s["by"]-.2,s["sy"],s["sx"]))
    frac=average(((X-s["xc"])**2+(Y-s["yc"])**2<=s["radius"]**2))
    q=eq(b,s["eta"]);q[...,0]+=s["amp"]*frac
    return b,q
def gauge(q,b,n):
    z=a6.closure(q,b,n)
    # Coarse mean free surface, evaluated at each state; no fine-state feature.
    eta=float(np.mean(z["q"][...,0]+z["bed"]))
    e=a6.closure(eq(b,eta),b,n)
    fx=z["delta_fx"]-e["delta_fx"];fy=z["delta_fy"]-e["delta_fy"]
    src=z["delta_source"]-e["delta_source"]
    c=-a6.div(fx,fy,5/n)+src
    err=float(np.max(abs(c-z["closure"])))
    mass=float(abs(c[...,0].sum()*(5/n)**2+a6.outflow(fx,fy,5/n)))
    if max(err,mass,np.max(abs(src[...,0])))>1e-10:raise ValueError("gauge identity failed")
    return dict(reference=z["q"],bed=z["bed"],flux_x=fx,flux_y=fy,source=src,closure=z["closure"],
        fine_rhs=z["fine_rhs"],eta_star=eta,gauge_error=err,mass_error=mass,
        equilibrium_total_max=float(np.max(abs(e["closure"]))))
def dyn(q,b,axis):
    h=q[...,0];eta=h+b;dev=eta-eta.mean()
    # Suppress only Float64 roundoff at exact equilibrium.
    dev=np.where(abs(dev)<1e-13,0.,dev)
    u=q[...,1:]/h[...,None]
    w=np.stack([dev,u[...,axis],u[...,1-axis]],-1)
    return np.swapaxes(w,0,axis),np.swapaxes(b,0,axis),np.swapaxes(h,0,axis)
def shifts(z,axis):
    p=np.pad(z,[(1,1) if k==axis else (0,0) for k in range(z.ndim)],mode="edge")
    if axis==0:return p[:-2],p[2:]
    return p[:,:-2],p[:,2:]
def features(q,b,axis,kind,model):
    # Normal/tangential coordinates; share parameters under x-y exchange.
    w,g,h=dyn(q,b,axis)
    wp,wn=shifts(w,0);wtp,wtn=shifts(w,1)
    gp,gn=shifts(g,0);gtp,gtn=shifts(g,1)
    def face(z):
        p=np.pad(z,[(1,1)]+[(0,0)]*(z.ndim-1),mode="edge")
        return p[:-1],p[1:]
    if kind=="face":
        l,r=face(w);a,c=face(h);gl,gr=face(g)
        wl,wr=face(wn-2*w+wp);tl,tr=face(.5*(wtn-wtp))
        mean=.5*(l+r);diff=r-l;second=.5*(wl+wr);tangent=.5*(tl+tr)
        base=np.concatenate([mean,diff,second,tangent],-1)
        geom=[.5*(a+c),gr-gl,.5*(gl+gr)]
    else:
        mean=w;diff=.5*(wn-wp);second=wn-2*w+wp;tangent=.5*(wtn-wtp)
        base=np.concatenate([mean,diff,second,tangent],-1)
        geom=[h,.5*(gn-gp),g]
    # No intercept or geometry-only term: every column vanishes at lake-at-rest.
    columns=[base]
    if model=="nonlinear":
        columns.extend([base*(geom[0]-1.4)[...,None],base*geom[1][...,None],
                        base*geom[2][...,None],base*mean[...,0,None],
                        base*np.linalg.norm(diff,axis=-1)[...,None],
                        base*np.linalg.norm(mean[...,1:],axis=-1)[...,None]])
    x=np.concatenate(columns,axis=-1)
    if kind=="source":
        # Source must vanish on globally flat beds, including at moving states.
        # Two distinct local normal bed-variation factors allow both signs.
        x=np.concatenate([x*(gn-gp)[...,None],x*(gn-2*g+gp)[...,None]],-1)
    return x
def targets(z,i,axis,kind):
    if kind=="face":
        f=z["flux_x" if axis==0 else "flux_y"][i]
        return np.swapaxes(f[..., [0,axis+1,2-axis]],0,axis)
    return np.swapaxes(z["source"][i,...,axis+1,None],0,axis)
def predict(q,b,w,model):
    ff=[];src=np.zeros_like(q)
    for axis in (0,1):
        z=features(q,b,axis,"face",model)@w["face"]
        ff.append(np.swapaxes(z[..., [0,axis+1,2-axis]],0,axis))
        src[...,axis+1]=np.swapaxes((features(q,b,axis,"source",model)@w["source"])[...,0],0,axis)
    c=-a6.div(*ff,5/len(b))+src
    return c,ff[0],ff[1],src
def weights_zero(n=16,model="linear",rng=None):
    b=np.zeros((n,n));q=eq(b,1.5);out={}
    for kind,k in (("face",3),("source",1)):
        shape=(features(q,b,0,kind,model).shape[-1],k)
        out[kind]=np.zeros(shape) if rng is None else rng.normal(size=shape)*.02
    return out
def selftest():
    n,N=16,32;x=-2.5+(np.arange(N)+.5)*5/N;X,Y=np.meshgrid(x,x,indexing="ij")
    beds=[np.zeros_like(X),.2*np.exp(-X*X-Y*Y),.23*np.exp(-((X+Y)/.5)**2),.2*(X>0)]
    err=mass=eqmax=flatmom=axiserr=0.;count=0
    for b in beds:
        for eta in (1.,1.5,2.):
            z=gauge(eq(b,eta),b,n);count+=1
            for k in ("flux_x","flux_y","source","closure"):eqmax=max(eqmax,float(abs(z[k]).max()))
            for m in MODELS:
                w=weights_zero(n,m,np.random.default_rng(3))
                c,fx,fy,ss=predict(z["reference"],z["bed"],w,m)
                assert np.max(abs(c))==0 and np.max(abs(ss))==0
        q=eq(b,1.5);q[...,0]+=.12*np.sin(X);q[...,1]=.05*np.cos(Y);q[...,2]=.04*np.sin(X)
        z=gauge(q,b,n);err=max(err,z["gauge_error"]);mass=max(mass,z["mass_error"])
        for m in MODELS:
            w=weights_zero(n,m,np.random.default_rng(5));c,fx,fy,ss=predict(z["reference"],z["bed"],w,m)
            H=5/n;mass=max(mass,abs(c[...,0].sum()*H**2+a6.outflow(fx,fy,H)))
            ct,*_=predict(z["reference"].transpose(1,0,2)[...,[0,2,1]],z["bed"].T,w,m)
            axiserr=max(axiserr,float(abs(ct.transpose(1,0,2)[...,[0,2,1]]-c).max()))
            if not b.any():
                assert np.max(abs(ss))==0
                out=H*(np.sum(fx[-1]-fx[0],axis=0)+np.sum(fy[:,-1]-fy[:,0],axis=0))
                flatmom=max(flatmom,float(abs(c.sum((0,1))*H**2+out).max()))
    assert max(err,mass,eqmax,flatmom,axiserr)<1e-10
    s=specs(False)[0];b,q=initial(s,64);B,Q=initial(s,128)
    initerr=max(float(abs(a6.restrict(Q,64)-q).max()),float(abs(a6.restrict(B[...,None],64)[...,0]-b).max()))
    assert initerr<1e-12
    return dict(pass_check=True,equilibria=count,gauge_identity_max=err,gauged_equilibrium_max=eqmax,
      mass_defect=mass,flat_momentum_budget=flatmom,axis_swap_max=axiserr,initial_restriction_max=initerr)
def write(p,z):d.dump(p,z)
def load(p):return a6.load(p)
def digest(p):return d.sha(p)
def manifest(root):return json.loads((root/"manifest.json").read_text())
def check_manifest(root):
    m=manifest(root)
    if m["version"]!=VERSION or m["backbone_sha256"]!=digest(Path(fv.__file__)) or m["closure_sha256"]!=digest(Path(a6.__file__)):
        raise ValueError("source fingerprint mismatch")
    return m
def dataset(a):
    a.out.mkdir(parents=True,exist_ok=True);n=a.coarse;N=a.fine
    if N<=n or N%n:raise ValueError("nested grids required")
    ts=np.arange(round(a.tfinal/.02)+1)*.02
    if not np.isclose(ts[-1],a.tfinal):raise ValueError("tfinal multiple of .02 required")
    allspec=specs(a.pilot)
    chosen=[s for s in allspec if not a.ids or s["case"] in a.ids]
    if a.ids and set(a.ids)!=set(s["case"] for s in chosen):raise ValueError("unknown case")
    config=dict(version=VERSION,coarse=n,fine=N,time=ts.tolist(),pilot=a.pilot,
      cases=chosen,backbone_sha256=digest(Path(fv.__file__)),closure_sha256=digest(Path(a6.__file__)))
    if (a.out/"manifest.json").exists() and manifest(a.out)!=config:raise ValueError("output manifest mismatch; use new folder")
    write(a.out/"manifest.json",config);rows=[]
    for s in chosen:
        f=a.out/s["case"];f.mkdir(exist_ok=True);p=f/"targets.npz";meta=f/"audit.json";native=f/"native.npz"
        if p.is_file() and native.is_file() and meta.is_file():
            record=json.loads(meta.read_text())
            if record["target_sha256"]!=digest(p) or record["native_sha256"]!=digest(native):raise ValueError("resume hash mismatch")
            rows.append(record);continue
        b,q0=initial(s,N);q,stats,hist=fv.integrate(q0,b,ts,"hll2")
        if stats["relative_mass_defect"]>1e-10:raise ValueError("fine mass balance failed")
        v=[gauge(qi,b,n) for qi in q]
        keys=("reference","flux_x","flux_y","source","closure","fine_rhs","eta_star")
        z={k:np.stack([w[k] for w in v]) for k in keys};z["bathymetry"]=a6.restrict(b[...,None],n)[...,0];z["time"]=ts
        bc,qc=initial(s,n)
        if not np.allclose(z["reference"][0],qc,atol=1e-12,rtol=0) or not np.allclose(z["bathymetry"],bc,atol=1e-12,rtol=0):raise ValueError("input restriction mismatch")
        np.savez_compressed(p,**z)
        np.savez_compressed(native,time=ts,bathymetry=b,prediction=q)
        record=dict(case=s["case"],split=s["split"],terrain=s["terrain"],fine=N,coarse=n,
            target_sha256=digest(p),native_sha256=digest(native),gauge_error=max(w["gauge_error"] for w in v),
            closure_mass_error=max(w["mass_error"] for w in v),eq_total_max=max(w["equilibrium_total_max"] for w in v),**stats)
        write(meta,record);rows.append(record);d.csvout(a.out/"dataset_metrics.csv",rows)
        print("DATA",s["case"],N,flush=True)
    write(a.out/"summary.json",dict(status="completed",count=len(rows),cases=rows))
def readcase(root,s):
    p=root/s["case"]/"targets.npz";a=json.loads((p.parent/"audit.json").read_text())
    if digest(p)!=a["target_sha256"]:raise ValueError("target hash mismatch "+s["case"])
    return load(p)
def fit_gram(root,train,model,a):
    # Streaming sufficient statistics; uniform samples include quiescent regions.
    G={};B={};count={};rng=np.random.default_rng(61209)
    for s in train:
        z=readcase(root,s);b=z["bathymetry"]
        for i in range(0,len(z["time"]),a.stride):
            q=z["reference"][i]
            for axis in (0,1):
                for k in ("face","source"):
                    X=features(q,b,axis,k,model);Y=targets(z,i,axis,k)
                    X=X.reshape(-1,X.shape[-1]);Y=Y.reshape(-1,Y.shape[-1])
                    ids=rng.choice(len(X),min(a.samples,len(X)),replace=False);X=X[ids];Y=Y[ids]
                    if k not in G:G[k]=np.zeros((X.shape[1],X.shape[1]));B[k]=np.zeros((X.shape[1],Y.shape[1]));count[k]=0
                    G[k]+=X.T@X;B[k]+=X.T@Y;count[k]+=len(X)
    return G,B,count
def solve(G,B,count,lam):
    w={}
    for k in G:
        A=G[k]/count[k];rhs=B[k]/count[k]
        scale=np.sqrt(np.maximum(np.diag(A),1e-24))
        # no centring or intercept: zero input maps to zero output
        w[k]=np.linalg.solve(A/scale[:,None]/scale[None,:]+lam*np.eye(len(scale)),rhs/scale[:,None])/scale[:,None]
    return w
def offline(z,w,model,stride):
    b=z["bathymetry"];se=np.zeros(3);den=np.zeros(3);fe=np.zeros(3);fd=np.zeros(3);so=np.zeros(2);sd=np.zeros(2)
    for i in range(0,len(z["time"]),stride):
        c,fx,fy,s=predict(z["reference"][i],b,w,model)
        se+=np.sum((c-z["closure"][i])**2,(0,1));den+=np.sum(z["closure"][i]**2,(0,1))
        for f,k in ((fx,"flux_x"),(fy,"flux_y")):
            fe+=np.sum((f-z[k][i])**2,(0,1));fd+=np.sum(z[k][i]**2,(0,1))
        so+=np.sum((s[...,1:]-z["source"][i,...,1:])**2,(0,1));sd+=np.sum(z["source"][i,...,1:]**2,(0,1))
    result={}
    for k,e,v,names in (("closure",se,den,("h","hu","hv")),("face",fe,fd,("h","hu","hv")),("source",so,sd,("hu","hv"))):
        for j,ch in enumerate(names):result[k+"_"+ch]=d.ratio(float(np.sqrt(e[j])),float(np.sqrt(v[j])))
    result["balanced_closure_mse"]=float(np.mean(se/np.maximum(den,1e-24)))
    result["closure_rel_l2"]=d.ratio(float(np.sqrt(se.sum())),float(np.sqrt(den.sum())))
    return result
def train(a):
    m=check_manifest(a.data)
    groups={k:[s for s in m["cases"] if s["split"]==k] for k in ("train","val","test")}
    if any(not g for g in groups.values()):raise ValueError("need all splits in manifest")
    a.out.mkdir(parents=True,exist_ok=True);rows=[];sel={}
    for model in MODELS:
        G,B,num=fit_gram(a.data,groups["train"],model,a)
        candidates=[]
        for lam in LAM:
            w=solve(G,B,num,lam);scores=[]
            for s in groups["val"]:
                met=offline(readcase(a.data,s),w,model,a.stride);scores.append(met["balanced_closure_mse"])
                rows.append(dict(model=model,lambda_ridge=lam,case=s["case"],split="val",**met))
            candidates.append((float(np.mean(scores)),lam,w))
        score,lam,w=min(candidates,key=lambda r:r[0]);p=a.out/(model+".npz");np.savez(p,**w)
        sel[model]=dict(lambda_ridge=lam,val_objective=score,samples=num,weights_sha256=digest(p))
        # Test is deliberately not evaluated during training.
        print("FIT",model,lam,score,flush=True)
    d.csvout(a.out/"validation_sweep.csv",rows)
    write(a.out/"fit.json",dict(version=VERSION,data_manifest_sha256=digest(a.data/"manifest.json"),
          data_case_hashes={s["case"]:json.loads((a.data/s["case"]/"audit.json").read_text())["target_sha256"] for s in m["cases"]},
          selected=sel,stride=a.stride,samples_per_snapshot=a.samples,note="Selected only on complete validation trajectories; no test scores used."))
def evolve(q0,b,ts,w,model):
    # Current-state correction at every SSPRK stage, no reference array access.
    q=q0.copy();dx=5/len(b);m0=fv.mass(q,dx);budget=0.;frames=[q.copy()];hist=[]
    accepted=rejected=0;minimum=float(q[...,0].min());maxdef=maxcfl=0.;t=float(ts[0]);start=time.perf_counter()
    def stage(q):
        if np.max(abs(q))>100 or np.max(abs(q[...,1:]/q[...,0,None]))>50:
            raise FloatingPointError("outside prototype admissibility envelope")
        k,f,s=fv.rhs(q,b,dx,"hll2")
        c,fx,fy,src=predict(q,b,w,model)
        if not np.isfinite(c).all():raise FloatingPointError("nonfinite correction")
        return k+c,f+a6.outflow(fx,fy,dx),s
    for target in ts[1:]:
        while t<target-1e-13:
            k1,f1,s1=stage(q);dt=min(target-t,fv.CFL/max(s1,1e-14))
            for _ in range(24):
                try:
                    q1=q+dt*k1;fv.check(q1);k2,f2,s2=stage(q1)
                    q2=q+.25*((q1-q)+dt*k2);fv.check(q2);k3,f3,s3=stage(q2)
                    qn=q+(2/3)*((q2-q)+dt*k3);fv.check(qn)
                    if np.max(abs(qn))>100 or np.max(abs(qn[...,1:]/qn[...,0,None]))>50:raise FloatingPointError("outside prototype admissibility envelope")
                    cfl=dt*max(s1,s2,s3)
                    if cfl>fv.CFL*(1+1e-12):raise FloatingPointError("stage CFL")
                    break
                except FloatingPointError:dt*=.5;rejected+=1
            else:raise RuntimeError("rejection limit")
            if dt<1e-10 or accepted>20000:raise RuntimeError("step limit")
            budget+=dt*(f1/6+f2/6+2*f3/3);q=qn;t+=dt;accepted+=1
            minimum=min(minimum,float(q1[...,0].min()),float(q2[...,0].min()),float(q[...,0].min()))
            maxdef=max(maxdef,abs(fv.mass(q,dx)-m0+budget));maxcfl=max(maxcfl,cfl)
        t=float(target);frames.append(q.copy());hist.append(dict(time=t,mass=fv.mass(q,dx),integrated_outflow=budget,mass_defect=fv.mass(q,dx)-m0+budget))
    return np.stack(frames),dict(seconds=time.perf_counter()-start,accepted_steps=accepted,rejected_steps=rejected,
        min_stage_depth=minimum,max_stage_cfl=maxcfl,relative_mass_defect=maxdef/m0),hist
def measure(q,r,b,s,ts):
    n=len(b);x=-2.5+(np.arange(n)+.5)*5/n;X,Y=np.meshgrid(x,x,indexing="ij")
    mask=np.hypot(X-s["xc"],Y-s["yc"])<=s["radius"]
    u=q[-1,...,1:]/q[-1,...,0,None];v=r[-1,...,1:]/r[-1,...,0,None]
    def profile(a):
        eta,ur,mr=a6.al.prof(a,b,x,x,(s["xc"],s["yc"]))
        rr,_,status=d.peak(eta[-1]-s["eta"],d.R>=s["radius"])
        def crossing(vv):
            ids=np.flatnonzero(d.R<=s["radius"]);j=ids[np.argmin(vv[ids])]
            if vv[j]>=-d.SIGN_TOL:return False
            return any(vv[k]<=0<vv[k+1] and np.max(vv[k+1:])>d.SIGN_TOL for k in range(j,len(vv)-1))
        onset=[float(t) for t,vv in zip(ts,ur) if crossing(vv)]
        return rr,status,float(ur[-1,d.R<=s["radius"]].min()),onset[0] if onset else None
    pr,ps,mi,on=profile(q);rr,rs,mr,ro=profile(r)
    return dict(full_rel_l2=rel(q,r),perturbation_rel_l2=d.ratio(norm(q-r),norm(r-eq(b,s["eta"]))),
        inner_velocity_rel_l2=rel(u[mask],v[mask]),inner_velocity_cosine=d.ratio(float(np.sum(u[mask]*v[mask])),norm(u[mask])*norm(v[mask])),
        peak_radius=pr,peak_status=ps,reference_peak_radius=rr,reference_peak_status=rs,
        inner_radial_min=mi,reference_inner_radial_min=mr,first_detected_reversal_time=on,reference_reversal_time=ro)
def plots(folder,z,preds,s,ref_label):
    b=z["bathymetry"];n=len(b);x=-2.5+(np.arange(n)+.5)*5/n;X,Y=np.meshgrid(x,x,indexing="ij")
    qq=[z["reference"],*preds.values()];labels=[ref_label,*preds.keys()]
    eta=[q[-1,...,0]+b for q in qq];lo=min(v.min() for v in eta);hi=max(v.max() for v in eta)
    fig=plt.figure(figsize=(10,3.5*((len(qq)+1)//2)),layout="constrained");axs=[]
    for j,(v,l) in enumerate(zip(eta,labels)):
        ax=fig.add_subplot((len(qq)+1)//2,2,j+1,projection="3d");axs.append(ax)
        im=ax.plot_surface(X,Y,v,cmap="viridis",vmin=lo,vmax=hi,rcount=n,ccount=n,linewidth=0)
        ax.plot_surface(X,Y,b,cmap="terrain",alpha=.5,linewidth=0);ax.set(zlim=(min(0,b.min()),hi+.03),xlabel="x",ylabel="y",title=l);ax.view_init(26,-55)
    fig.colorbar(im,ax=axs,shrink=.65,label="Free surface");d.save(fig,folder,"01_surfaces")
    u=[q[-1,...,1:]/q[-1,...,0,None] for q in qq];sp=[np.linalg.norm(v,axis=-1) for v in u];lim=max(v.max() for v in sp)
    fig,axs=plt.subplots((len(qq)+1)//2,2,figsize=(7.1,3.2*((len(qq)+1)//2)),layout="constrained",squeeze=False)
    for ax in axs.ravel():ax.set_visible(False)
    for ax,v,vel,l in zip(axs.ravel(),sp,u,labels):
        ax.set_visible(True);im=ax.pcolormesh(X,Y,v,vmin=0,vmax=max(lim,1e-12),shading="nearest")
        sl=slice(None,None,max(1,n//22));ax.quiver(X[sl,sl],Y[sl,sl],vel[sl,sl,0],vel[sl,sl,1],scale=1.5,scale_units="xy",angles="xy",color="white",width=.003)
        ax.set_aspect("equal");ax.set(xlabel="x",ylabel="y",title=l)
    fig.colorbar(im,ax=[ax for ax in axs.ravel() if ax.get_visible()],label="Speed");d.save(fig,folder,"02_velocity")
    fig,axs=plt.subplots(1,3,figsize=(9,3),layout="constrained")
    for q,l in zip(qq,labels):
        for ax,v,yl in zip(axs,a6.al.prof(q[-1:],b,x,x,(s["xc"],s["yc"])),["Free surface","Radial velocity","Radial momentum"]):
            ax.plot(d.R,v[0],label=l);ax.set(xlabel="Radius",ylabel=yl);ax.grid(alpha=.2)
    axs[0].legend(fontsize=7);d.save(fig,folder,"03_radial_profiles")
def fitted(a):
    m=check_manifest(a.data);f=json.loads((a.fit/"fit.json").read_text())
    if f["data_manifest_sha256"]!=digest(a.data/"manifest.json"):raise ValueError("fit dataset mismatch")
    w={}
    for model in MODELS:
        p=a.fit/(model+".npz")
        if digest(p)!=f["selected"][model]["weights_sha256"]:raise ValueError("weight hash mismatch")
        w[model]=load(p)
    return m,f,w
def rollout(a):
    m,f,w=fitted(a);a.out.mkdir(parents=True,exist_ok=True);rows=[];off=[];eqrows=[]
    # Fitted-parameter equilibrium tests at three elevations on nonflat beds.
    for model in MODELS:
        s=next(s for s in m["cases"] if s["terrain"]!="flat");b,_=initial(s,m["coarse"])
        for eta in (1.,1.5,2.):
            q0=eq(b,eta);c,*_=predict(q0,b,w[model],model);assert np.max(abs(c))==0
            ts=np.arange(6)*.02;q,stats,_=evolve(q0,b,ts,w[model],model)
            drift=float(abs(q-q0).max());assert drift<1e-10
            eqrows.append(dict(model=model,eta=eta,closure_max=float(abs(c).max()),drift=drift,**stats))
    d.csvout(a.out/"fitted_equilibrium.csv",eqrows)
    chosen=[s for s in m["cases"] if s["split"] in a.splits and (not a.ids or s["case"] in a.ids)]
    if not chosen:raise ValueError("no requested rollout cases")
    for s in chosen:
        folder=a.out/s["case"];folder.mkdir(exist_ok=True);z=readcase(a.data,s);b=z["bathymetry"];ts=z["time"];r=z["reference"]
        if f["data_case_hashes"][s["case"]]!=digest(a.data/s["case"]/"targets.npz"):raise ValueError("fit case hash mismatch")
        preds={}
        for model in ("baseline",*MODELS):
            try:
                if model=="baseline":q,stats,hist=fv.integrate(r[0],b,ts,"hll2")
                else:
                    off.append(dict(case=s["case"],split=s["split"],model=model,**offline(z,w[model],model,1)))
                    q,stats,hist=evolve(r[0],b,ts,w[model],model)
                assert stats["relative_mass_defect"]<1e-10
                row=dict(case=s["case"],split=s["split"],terrain=s["terrain"],model=model,status="completed",**stats,**measure(q,r,b,s,ts))
                preds[model]=q;d.csvout(folder/(model+"_mass.csv"),hist)
            except (FloatingPointError,RuntimeError) as e:
                row=dict(case=s["case"],split=s["split"],terrain=s["terrain"],model=model,status="failed",reason=str(e))
            rows.append(row);d.csvout(a.out/"rollout_metrics.csv",rows);d.csvout(a.out/"offline_metrics.csv",off)
            print("ROLLOUT",s["case"],model,row["status"],row.get("full_rel_l2"),flush=True)
        np.savez_compressed(folder/"fields.npz",time=ts,bathymetry=b,reference=r,**preds)
        if not a.no_plots:plots(folder,z,preds,s,f"Restricted HLL2 {m['fine']}²")
    write(a.out/"summary.json",dict(status="completed",completed=sum(r["status"]=="completed" for r in rows),
       attempted=len(rows),rows=rows,fit_sha256=digest(a.fit/"fit.json"),note="Autonomous coarse rollouts; no future reference forcing. Fine HLL2 is training target, not independent truth."))
def scaleaudit(a):
    lo=check_manifest(a.data);hi=check_manifest(a.other)
    if hi["fine"]!=2*lo["fine"] or hi["coarse"]!=lo["coarse"] or hi["time"]!=lo["time"]:raise ValueError("incompatible scales")
    n=lo["coarse"];N=lo["fine"];a.out.mkdir(parents=True,exist_ok=True);rows=[]
    low={s["case"]:s for s in lo["cases"]}
    for s in hi["cases"]:
        if s["case"] not in low or s!=low[s["case"]]:raise ValueError("case mismatch")
        z=readcase(a.data,s);h=readcase(a.other,s)
        pp=a.other/s["case"]/"native.npz";meta=json.loads((pp.parent/"audit.json").read_text())
        if digest(pp)!=meta["native_sha256"]:raise ValueError("native hash mismatch")
        v=load(pp);b=a6.restrict(v["bathymetry"][...,None],N)[...,0]
        ii=np.arange(0,len(v["time"]),a.stride)
        matched=np.stack([gauge(a6.restrict(v["prediction"][i],N),b,n)["closure"] for i in ii])
        for j,ch in enumerate(("h","hu","hv")):
            r=h["closure"][ii,...,j]
            rows.append(dict(case=s["case"],channel=ch,independent_trajectory_discrepancy=rel(z["closure"][ii,...,j],r),
              nested_matched_state_discrepancy=rel(matched[...,j],r),samples=len(ii)))
        print("SCALE",s["case"],flush=True)
    d.csvout(a.out/"scale_metrics.csv",rows);write(a.out/"summary.json",dict(status="completed",rows=rows))
def pyclawref(a):
    # Run separately in swegen. Reference data NEVER used to fit.
    import rev02f_pyclaw_reference as pc
    m=check_manifest(a.data);a.out.mkdir(parents=True,exist_ok=True);rows=[]
    for s in m["cases"]:
        if s["split"] not in a.splits or (a.ids and s["case"] not in a.ids):continue
        ts=np.asarray(m["time"]);n=m["coarse"]
        for N in (n,a.fine):
            b,q=initial(s,N)
            stride=1 if N==n else 4
            requested=np.arange((len(ts)-1)*stride+1)*(.02/stride)
            ref,tt,elapsed,info=pc.run(b,q,requested)
            ref=ref[::stride];tt=tt[::stride]
            f=a.out/s["case"];f.mkdir(exist_ok=True)
            np.savez_compressed(f/f"n{N}.npz",time=tt,bathymetry=a6.restrict(b[...,None],n)[...,0],reference=a6.restrict(ref,n))
            rows.append(dict(case=s["case"],resolution=N,output_dt=.02/stride,seconds=elapsed,**info))
    d.csvout(a.out/"pyclaw_metrics.csv",rows)
    write(a.out/"manifest.json",dict(data_sha256=digest(a.data/"manifest.json"),fine=a.fine,cases=rows))
def compare(a):
    m=check_manifest(a.data);pmeta=manifest(a.other)
    if pmeta["data_sha256"]!=digest(a.data/"manifest.json"):raise ValueError("reference dataset mismatch")
    a.out.mkdir(parents=True,exist_ok=True);rows=[]
    for s in m["cases"]:
        p=a.fit/s["case"]/"fields.npz"
        if not p.is_file() or s["split"] not in a.splits:continue
        z=load(p);r=load(a.other/s["case"]/f"n{pmeta['fine']}.npz");lo=load(a.other/s["case"]/f"n{m['coarse']}.npz")
        for v in (r,lo):
            assert np.allclose(v["time"],z["time"],atol=1e-8,rtol=0)
            assert np.allclose(v["bathymetry"],z["bathymetry"],atol=1e-12,rtol=0)
            assert np.allclose(v["reference"][0],z["reference"][0],atol=1e-12,rtol=0)
        preds={"PyClaw coarse":lo["reference"],"Fine HLL2 restricted":z["reference"]}
        preds.update({k:z[k] for k in ("baseline",*MODELS) if k in z})
        for k,q in preds.items():rows.append(dict(case=s["case"],split=s["split"],model=k,**measure(q,r["reference"],z["bathymetry"],s,z["time"])))
        folder=a.out/s["case"];folder.mkdir(exist_ok=True)
        if not a.no_plots:plots(folder,dict(reference=r["reference"],bathymetry=z["bathymetry"]),preds,s,f"Restricted PyClaw {pmeta['fine']}²")
    d.csvout(a.out/"independent_metrics.csv",rows);write(a.out/"summary.json",dict(status="completed",rows=rows))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",required=True,choices=("self-test","dataset","fit","rollout","scale-audit","pyclaw","compare"))
    p.add_argument("--out",type=Path,required=True);p.add_argument("--data",type=Path);p.add_argument("--fit",type=Path);p.add_argument("--other",type=Path)
    p.add_argument("--pilot",action="store_true");p.add_argument("--coarse",type=int,default=64);p.add_argument("--fine",type=int,default=128)
    p.add_argument("--tfinal",type=float,default=1.);p.add_argument("--ids",nargs="+");p.add_argument("--splits",nargs="+",choices=("train","val","test"),default=["val","test"])
    p.add_argument("--stride",type=int,default=2);p.add_argument("--samples",type=int,default=512);p.add_argument("--no-plots",action="store_true")
    a=p.parse_args()
    if a.stride<1 or a.samples<1 or a.tfinal<=0: p.error("positive stride, samples, tfinal required")
    if a.mode=="self-test":
        a.out.mkdir(parents=True,exist_ok=True);r=selftest();write(a.out/"self_test.json",r);print(json.dumps(r,indent=2));return
    if a.mode!="dataset" and a.data is None:p.error("--data required")
    if a.mode in ("rollout","compare") and a.fit is None:p.error("--fit required")
    if a.mode in ("scale-audit","compare") and a.other is None:p.error("--other required")
    {"dataset":dataset,"fit":train,"rollout":rollout,"scale-audit":scaleaudit,"pyclaw":pyclawref,"compare":compare}[a.mode](a)
if __name__=="__main__":main()
