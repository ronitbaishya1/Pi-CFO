#!/usr/bin/env python3
"""REV09 reproducible figure atlas. Run from repository root; no training or checkpoint edits.
PNG (300 dpi) and PDF vector plots, original images copied unchanged with provenance.
All plots read existing arrays/tables; missing data is reported, never fabricated.
"""
import argparse, hashlib, json, shutil, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.size":10,"axes.titlesize":10,"axes.labelsize":10,
    "legend.fontsize":8,"xtick.labelsize":8,"ytick.labelsize":8,
    "pdf.fonttype":42,"ps.fonttype":42,"savefig.dpi":300,
    "axes.spines.top":False,"axes.spines.right":False})
RADIAL=["D1_center_flat","D2_shift_flat","E1_center_gaussian","E2_shift_ridge"]
OLD_DIRS=["final_project/native_64","final_project/zero_shot_64_to_128",
          "final_cfo_vs_geometry_ufno/figures","final_resolution_study/res64/figures",
          "final_resolution_comparison/64_vs_zero128_vs_128",
          "final_resolution_comparison/zero_shot_64_to_128/figures",
          "bathy_all_eight_plots","bathy_ood_generalization","bed_counterfactual_lam07",
          "bathymetry_preview","bathy_cfo_full/seed0",
          "final_lam1e-3_e1000",
          "rollout_stable/geometry_ufno/res64/K2_lamroll_0p1_rk4_4/final_suite",
          "rollout_stable/geometry_ufno/res64/baseline_suite",
          "rollout_stable/geometry_ufno/res64/finetuned_suite"]
LABEL={"original":"Submitted PI-CFO","fixed_eta1p5":"Fixed equilibrium",
       "pyclaw_n64":"PyClaw 64²","pyclaw_n256":"Restricted PyClaw 256²",
       "exact":"Analytical","pyclaw":"PyClaw 64²","fv_nonlinear":"Nonlinear FV",
       "geometry_baseline":"Geometry baseline","lambda_pde01_bed07_wb01":"PDE–bed–WB sweep",
       "rollout005":"Rollout 0.05","submitted":"Submitted 0.10",
       "direct":"Direct","canonical_unet":"U-Net 64²",
       "canonical_geometry":"Geometry 64²","canonical":"Both 64²"}
COLORS=["#202020","#0072B2","#D55E00","#009E73","#CC79A7","#56B4E9"]
def label(k):return LABEL.get(k,k)
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):h.update(block)
    return h.hexdigest()
def load(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def norm(x):return np.linalg.norm(np.asarray(x,dtype=np.float64).ravel())
def rel(q,r):return norm(q-r)/norm(r) if norm(r)>1e-14 else np.nan
def restrict(a,n):
    a=np.asarray(a,dtype=np.float64); m=a.shape[-3]; r=m//n
    if m% n or a.shape[-2]!=m:raise ValueError("Noninteger grid ratio")
    return a.reshape(*a.shape[:-3],n,r,n,r,a.shape[-1]).mean(axis=(-4,-2))
def prolong(a,n,linear=False):
    m=a.shape[-3];r=n//m
    if n%m or a.shape[-2]!=m:raise ValueError("Noninteger grid ratio")
    if not linear:return np.repeat(np.repeat(a,r,axis=-3),r,axis=-2)
    # Cell-centred linear interpolation with constant extension at the boundary.
    u=(np.arange(n)+.5)/r-.5
    i=np.floor(u).astype(int); w=u-i
    lo=np.clip(i,0,m-1);hi=np.clip(i+1,0,m-1)
    x=np.take(a,lo,axis=-3)*(1-w).reshape((1,)*(a.ndim-3)+(n,1,1))+np.take(a,hi,axis=-3)*w.reshape((1,)*(a.ndim-3)+(n,1,1))
    sh=(1,)*(a.ndim-2)+(n,1)
    return np.take(x,lo,axis=-2)*(1-w).reshape(sh)+np.take(x,hi,axis=-2)*w.reshape(sh)
def safe_speed(q):
    # All benchmark states are wet; refuse invalid states rather than silently clipping.
    if not np.isfinite(q).all() or np.any(q[...,0]<=0):raise ValueError("Nonpositive/nonfinite depth")
    return np.hypot(q[...,1],q[...,2])/q[...,0]
def extent(x,y):
    dx=x[1]-x[0];dy=y[1]-y[0]
    return [x[0]-dx/2,x[-1]+dx/2,y[0]-dy/2,y[-1]+dy/2]
def im(ax,z,x,y,norm_,cmap):
    # Stored axes: x then y. Transpose for horizontal physical x.
    return ax.imshow(z.T,origin="lower",extent=extent(x,y),interpolation="nearest",
                     cmap=cmap,norm=norm_,aspect="equal",rasterized=True)
def scale(arrs,signed=False):
    lo=min(float(np.min(z)) for z in arrs);hi=max(float(np.max(z)) for z in arrs)
    if signed:
        m=max(abs(lo),abs(hi),1e-14);return Normalize(-m,m)
    if hi==lo:hi=lo+1e-14
    return Normalize(lo,hi)
class Atlas:
    def __init__(self,a):
        self.a=a;self.r=a.root/"results"/"pof_revision";self.out=a.out
        self.out.mkdir(parents=True,exist_ok=True)
        self.rows=[];self.missing=[];self.old=[]
    def save(self,fig,name,source,description):
        dest=self.out/"revised"/name;dest.parent.mkdir(parents=True,exist_ok=True)
        for suffix in [".png",".pdf"]:fig.savefig(dest.with_suffix(suffix),bbox_inches="tight",facecolor="white")
        plt.close(fig)
        self.rows.append({"figure":str(dest.relative_to(self.out)),"sources":"; ".join(str(Path(s)) for s in source),"description":description})
    def attempt(self,name,fn):
        try:fn()
        except Exception as e:
            plt.close("all");self.missing.append({"figure":name,"reason":str(e)})
            print("SKIP",name, str(e),flush=True)
    def archive(self):
        base=self.a.root/"results"
        for sub in OLD_DIRS:
            d=base/sub
            if not d.is_dir():
                self.missing.append({"figure":"original_archive/"+sub,"reason":"Original figure folder not found"});continue
            for p in sorted(d.rglob("*")):
                if p.is_file() and p.suffix.lower() in {".png",".pdf",".svg",".jpg",".jpeg",".webp"}:
                    dst=self.out/"original_archive"/p.relative_to(base)
                    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
                    self.old.append({"original":str(p.relative_to(self.a.root)),"copy":str(dst.relative_to(self.out)),"sha256":sha(p)})
    def maps(self,name,src,fields,b,x,y,t):
        # rows are quantities; columns include numerical and neural predictions plus signed error.
        ks=list(fields);ref=fields[ks[0]]
        q=[fields[k] for k in ks]
        if any(z.shape!=ref.shape for z in q):raise ValueError("Map shape mismatch")
        vals=[([z[...,0]+b for z in q],r"$\eta=h+b$",False),
              ([z[...,1] for z in q],r"$hu$",True),
              ([z[...,2] for z in q],r"$hv$",True),
              ([safe_speed(z) for z in q],r"$|\mathbf{u}|$",False)]
        fig,ax=plt.subplots(4,len(q)+1,figsize=(2.35*(len(q)+1)+1,9.4),layout="constrained",squeeze=False)
        for i,(v,quantity,signed) in enumerate(vals):
            norm_=scale(v,signed)
            for j,z in enumerate(v):
                h=im(ax[i,j],z,x,y,norm_,"RdBu_r" if signed else "viridis")
                if i==0:ax[i,j].set_title(label(ks[j]))
            err=v[1]-v[0] # submitted model is always second column
            he=im(ax[i,-1],err,x,y,scale([err],True),"RdBu_r")
            if i==0:ax[i,-1].set_title(label(ks[1])+"\nminus reference")
            ax[i,0].set_ylabel(quantity+"\ny")
            fig.colorbar(h,ax=ax[i,:-1],shrink=.78,pad=.015)
            fig.colorbar(he,ax=ax[i,-1],shrink=.78,pad=.02)
            for aa in ax[i]:
                if i==3:aa.set_xlabel("x")
                else:aa.tick_params(labelbottom=False)
        fig.suptitle(f"{name.split('/')[-2].replace('_',' ')} | t = {t:.2f}")
        self.save(fig,name,src,"Common scales per physical variable; signed submitted-minus-reference error has separate symmetric scale.")
    def terrain(self,name,src,b,q,x,y):
        fig,ax=plt.subplots(1,2,figsize=(7.1,3.2),layout="constrained")
        for a,z,title in zip(ax,[b,q[...,0]+b],["Bathymetry b","Initial free surface η"]):
            h=im(a,z,x,y,scale([z]),"terrain" if title.startswith("Bath") else "viridis")
            a.set_title(title);a.set_xlabel("x");a.set_ylabel("y");fig.colorbar(h,ax=a,shrink=.8)
        self.save(fig,name,src,"Terrain and initial free surface, not interchangeable with water depth.")
    def surfaces(self,name,src,fields,b,x,y,t):
        X,Y=np.meshgrid(x,y,indexing="ij");k=list(fields)
        v=[fields[i][...,0]+b for i in k]; zlim=scale(v)
        fig=plt.figure(figsize=(3.5*len(k),3.7),layout="constrained")
        for i,z in enumerate(v):
            a=fig.add_subplot(1,len(k),i+1,projection="3d")
            a.plot_surface(X,Y,b,cmap="terrain",alpha=.55,linewidth=0,rasterized=True)
            surf=a.plot_surface(X,Y,z,cmap="viridis",norm=zlim,linewidth=0,rasterized=True)
            a.set_zlim(min(float(b.min()),zlim.vmin),zlim.vmax+1e-8)
            a.set_title(label(k[i]));a.set_xlabel("x");a.set_ylabel("y");a.set_zlabel("Elevation")
            a.view_init(26,-125)
        fig.colorbar(surf,ax=fig.axes,shrink=.55,pad=.04,label="Free surface η")
        fig.suptitle(f"Matched 3D surfaces at t = {t:.2f}")
        self.save(fig,name,src,"Same camera, vertical limits and surface color scale; bed shown underneath.")
    def velocity(self,name,src,fields,b,x,y,t):
        X,Y=np.meshgrid(x,y,indexing="ij");qs=list(fields.values())
        speeds=[safe_speed(q) for q in qs];norm_=scale(speeds)
        vmax=max(float(z.max()) for z in speeds)
        fig,ax=plt.subplots(1,len(qs),figsize=(3.2*len(qs),3.6),layout="constrained",squeeze=False)
        stride=max(1,len(x)//16)
        for a,k,q,z in zip(ax[0],fields,qs,speeds):
            h=im(a,z,x,y,norm_,"viridis")
            s=(slice(None,None,stride),slice(None,None,stride))
            a.quiver(X[s],Y[s],(q[...,1]/q[...,0])[s],(q[...,2]/q[...,0])[s],color="white",angles="xy",scale_units="xy",scale=max(vmax,1e-12)*4,width=.004)
            a.set_title(label(k));a.set_xlabel("x");a.set_ylabel("y")
        fig.colorbar(h,ax=ax.ravel().tolist(),shrink=.75,label="Speed")
        fig.suptitle(f"Velocity magnitude and direction | t = {t:.2f}")
        self.save(fig,name,src,"Velocity vectors u=hu/h, v=hv/h, identical arrow scaling and speed range.")
    def profiles(self,name,src,fields,b,x,y,t):
        j=int(np.argmin(abs(y)));fig,ax=plt.subplots(1,3,figsize=(9.2,3.1),layout="constrained")
        for i,a in enumerate(ax):
            for n,(k,z) in enumerate(fields.items()):
                a.plot(x,z[:,j,i],label=label(k),color=COLORS[n%len(COLORS)],lw=1.55,ls=["-","--","-.",":"][n%4])
            a.set_xlabel("x");a.set_ylabel(["h","hu","hv"][i]);a.grid(alpha=.18)
        ax[0].legend();fig.suptitle(f"Cross-section at y = {y[j]:.4f}, t = {t:.2f}")
        self.save(fig,name,src,"Matched physical cell-centre transect, not independently selected peak slices.")
    def histories(self,name,src,fields,b,t):
        ks=list(fields);ref=fields[ks[0]];eq=np.zeros_like(ref[0]);eq[...,0]=1.5-b
        fig,ax=plt.subplots(1,3,figsize=(10,3.3),layout="constrained")
        for n,(k,z) in enumerate(fields.items()):
            e=[100*rel(a,c) for a,c in zip(z,ref)]
            ep=[100*norm(a-c)/norm(c-eq) if norm(c-eq)>1e-12 else np.nan for a,c in zip(z,ref)]
            m=z[...,0].sum(axis=(1,2));dm=100*(m-m[0])/m[0]
            for a,v in zip(ax,[e,ep,dm]):a.plot(t,v,label=label(k),color=COLORS[n%len(COLORS)],lw=1.5)
        for a,s in zip(ax,["Full-state error (%)","Perturbation error (%)","Mass change (%)"]):
            a.set(xlabel="Time",ylabel=s);a.grid(alpha=.2)
        ax[0].legend();self.save(fig,name,src,"Per-snapshot errors, perturbation normalized by reference minus η=1.5 equilibrium; mass change not flux-corrected.")
    def case(self,case):
        src=self.r/"REV03DE_MPS_full_v1"/case/"fields.npz";d=load(src)
        x,y,b,t=(d[k] for k in ["x","y","bathymetry","time"])
        ks=["pyclaw_n256","original","fixed_eta1p5","pyclaw_n64"]
        full={k:d[k] for k in ks}
        if any(z.shape!=(len(t),len(x),len(y),3) for z in full.values()):raise ValueError("Incomplete field arrays")
        for requested in self.a.times:
            j=int(np.argmin(abs(t-requested)))
            if abs(t[j]-requested)>1e-6:raise ValueError("Requested time unavailable")
            fields={k:z[j] for k,z in full.items()};tag=f"t{t[j]:.2f}".replace(".","p")
            self.maps(f"radial/{case}/fields_{tag}",[src],fields,b,x,y,t[j])
            if requested==self.a.times[-1]:
                self.velocity(f"radial/{case}/velocity_{tag}",[src],fields,b,x,y,t[j])
                self.profiles(f"radial/{case}/cross_section_{tag}",[src],fields,b,x,y,t[j])
                if case.startswith("E"):self.surfaces(f"radial/{case}/surface3d_{tag}",[src],dict(list(fields.items())[:3]),b,x,y,t[j])
        self.terrain(f"radial/{case}/terrain",[src],b,d["initial"],x,y)
        self.histories(f"radial/{case}/history",[src],full,b,t)
    def id_case(self,i):
        # Prefer matched REV07 arrays; use verified REV04 submitted prediction if only uploaded archive is available.
        case=f"id_{i:02d}";p=self.r/"REV07B_runs_v1"/"submitted"/(case+".npz")
        if p.exists():
            d=load(p);src=[p];full={"ID numerical reference":d["reference"],"original":d["prediction"]}
            for k in ["geometry_baseline","rollout005"]:
                f=self.r/"REV07B_runs_v1"/k/(case+".npz")
                if f.exists():
                    e=load(f)
                    for a in ["time","reference","bathymetry","initial","x","y"]:
                        if not np.array_equal(e[a],d[a]):raise ValueError("ID reference mismatch "+str(f))
                    full[k]=e["prediction"];src.append(f)
        else:
            r=self.r/"REV04C_MPS_full_v1"/case/"reference.npz"
            p=self.r/"REV04C_MPS_full_v1"/case/"original_rk4_s4.npz"
            d=load(r);pred=load(p)
            if not np.allclose(pred["time"],d["time"],rtol=0,atol=1e-12):raise ValueError("ID time mismatch")
            src=[r,p];full={"ID numerical reference":d["reference"],"original":pred["prediction"]}
        # Include original Bathy-CFO only if saved truth AND bed match this exact reference uniquely.
        legacy=self.a.root/"results/bathy_cfo_full/seed0"
        files=[legacy/k for k in ["test_pred.npy","test_true.npy","test_bathymetry.npy"]]
        if all(p.exists() for p in files):
            qold,rold,bold=[np.load(p,mmap_mode="r",allow_pickle=False) for p in files]
            if bold.ndim==4 and bold.shape[-1]==1:bold=bold[...,0]
            hits=[k for k in range(len(rold)) if rold[k].shape==d["reference"].shape and
                  np.allclose(rold[k],d["reference"],rtol=0,atol=2e-6) and
                  np.allclose(bold[k],d["bathymetry"],rtol=0,atol=2e-6)]
            if len(hits)==1 and qold[hits[0]].shape==d["reference"].shape and np.isfinite(qold[hits[0]]).all() and np.min(qold[hits[0],...,0])>0:
                full["Historical Bathy-CFO"]=qold[hits[0]];src+=files
            else:self.missing.append({"figure":"ID/"+case+" historical Bathy-CFO","reason":"No unique complete reference and terrain match"})
        else:self.missing.append({"figure":"ID/"+case+" historical Bathy-CFO","reason":"Original baseline arrays not all available"})
        x,y,b,t=(d[k] for k in ["x","y","bathymetry","time"])
        for requested in self.a.times:
            j=int(np.argmin(abs(t-requested)))
            if abs(t[j]-requested)>1e-6:raise ValueError("Requested time unavailable")
            f={k:z[j] for k,z in full.items()}
            tag=f"t{t[j]:.2f}".replace(".","p")
            self.maps(f"ID/{case}/fields_{tag}",src,f,b,x,y,t[j])
            if requested==self.a.times[-1]:
                self.velocity(f"ID/{case}/velocity_{tag}",src,f,b,x,y,t[j])
                self.profiles(f"ID/{case}/cross_section_{tag}",src,f,b,x,y,t[j])
        self.terrain(f"ID/{case}/terrain",src,b,d["initial"],x,y)
        self.histories(f"ID/{case}/history",src,full,b,t)
    def counter(self,case):
        p=self.r/"REV03DE_MPS_full_v1"/("counterfactual_"+case+".npz");d=load(p)
        z=load(self.r/"REV03DE_MPS_full_v1"/case/"fields.npz")
        x,y=z["x"],z["y"]
        keys=["reference_effect","original_effect","fixed_eta1p5_effect","pyclaw_n64_effect"]
        a=[d[k][-1] for k in keys]
        # G_b is a difference of conserved states, not a state: do not divide momentum by G_h.
        fig,ax=plt.subplots(3,5,figsize=(11,7),layout="constrained")
        for i,quantity in enumerate(["ΔΔh","ΔΔhu","ΔΔhv"]):
            v=[q[...,i] for q in a]; n=scale(v,True)
            for j,q in enumerate(v):
                h=im(ax[i,j],q,x,y,n,"RdBu_r")
                if i==0:ax[i,j].set_title(["Reference","Submitted","Fixed equilibrium","PyClaw 64²"][j])
            err=v[1]-v[0];he=im(ax[i,-1],err,x,y,scale([err],True),"RdBu_r")
            if i==0:ax[i,-1].set_title("Submitted − reference")
            ax[i,0].set_ylabel(quantity+"\ny");fig.colorbar(h,ax=ax[i,:-1],shrink=.76)
            fig.colorbar(he,ax=ax[i,-1],shrink=.76)
            for aa in ax[i]:
                if i==2:aa.set_xlabel("x")
        fig.suptitle(f"Terrain-induced dynamical response | {case} | t = {d['time'][-1]:.2f}")
        self.save(fig,f"counterfactual/{case}_response",[p],"G=(q_b(t)-q_b(0))-(q_flat(t)-q_flat(0)); common symmetric limits.")
        flat="D1_center_flat" if case.startswith("E1") else "D2_shift_flat"
        pp=self.r/"REV03DE_MPS_full_v1"/flat/"fields.npz";f=load(pp)
        keys=["pyclaw_n256","original","fixed_eta1p5","pyclaw_n64"]
        # speed is nonlinear: calculate from actual physical states, not counterfactual state differences.
        v=[safe_speed(z[k][-1])-safe_speed(f[k][-1]) for k in keys]
        fig,ax=plt.subplots(1,5,figsize=(12,3.1),layout="constrained")
        n=scale(v,True)
        for aa,k,w in zip(ax,keys,v):
            hh=im(aa,w,x,y,n,"RdBu_r");aa.set_title(label(k));aa.set_xlabel("x")
        err=v[1]-v[0];he=im(ax[-1],err,x,y,scale([err],True),"RdBu_r")
        ax[-1].set_title("Submitted − reference");ax[0].set_ylabel("y")
        fig.colorbar(hh,ax=ax[:-1],shrink=.75,label="Speed change")
        fig.colorbar(he,ax=ax[-1],shrink=.75,label="Error")
        self.save(fig,f"counterfactual/{case}_speed",[pp,self.r/"REV03DE_MPS_full_v1"/case/"fields.npz"],"Signed terrain-minus-flat speed difference at final time; shared scales.")
    def exact(self,case):
        p=self.r/"REV03_MPS_full_v1"/case/"fields.npz";d=load(p);x,y,b,t=(d[k] for k in ["x","y","bathymetry","time"])
        keys=["exact","original","fixed_eta1p5","pyclaw"]+(["fv_nonlinear"] if "fv_nonlinear" in d else [])
        fig,ax=plt.subplots(2,3,figsize=(9.2,5.3),layout="constrained")
        for i,j in enumerate([len(t)//2,len(t)-1]):
            for c in range(3):
                a=ax[i,c]
                for n,k in enumerate(keys):
                    a.plot(x,d[k][j,...,c].mean(axis=1),label=label(k),color=COLORS[n%len(COLORS)],ls=["-","--","-.",":","-"][n],lw=1.4)
                a.set_title(f"t={t[j]:.2f} | "+["h","hu","hv"][c]);a.set_xlabel("x");a.grid(alpha=.15)
        ax[0,0].legend();self.save(fig,f"canonical/{case}_profiles",[p],"Exact analytical cell averages versus y-averaged numerical/learned predictions.")
    def equilibrium(self):
        # Original trajectory stopped at invalid depth; plot only recorded valid history.
        paths={}
        for k in ["original","subtract_fixed"]:
            matches=sorted(self.r.rglob("gaussian_eta1.5_"+k+"/history.csv"))
            matches=[p for p in matches if "equilibrium_t20" in str(p)]
            if not matches:raise FileNotFoundError("Long-time history "+k)
            paths[k]=matches[0]
        fig,ax=plt.subplots(1,3,figsize=(9.5,3.2),layout="constrained")
        for n,(k,p) in enumerate(paths.items()):
            d=pd.read_csv(p);good=d["finite"].astype(str).str.lower().isin(["true","1"]) & (d.min_depth>0)
            for a,c in zip(ax,["eta_linf","momentum_linf","min_depth"]):
                a.plot(d.time[good],d[c][good],label="Submitted" if k=="original" else "Fixed equilibrium",color=COLORS[n],lw=1.5)
            if not good.all():ax[-1].axvline(d.time[~good].iloc[0],ls=":",color=COLORS[n],label="First invalid depth")
        for a,s in zip(ax,["Free-surface L∞ deviation","Momentum L∞","Minimum depth"]):a.set(xlabel="Time",ylabel=s);a.grid(alpha=.15)
        ax[0].legend();ax[-1].legend()
        self.save(fig,"canonical/equilibrium_t20",list(paths.values()),"Valid history only; original invalid depth indicated, no artificial continuation.")
    def resolution(self,case,n):
        co=self.r/"REV03DE_MPS_full_v1"/case/"fields.npz";d=load(co)
        folders={128:"REV06A2_direct128_full_v1",256:"REV06A2_direct256_full_v1"}
        pp=self.r/folders[n]/case/"prediction.npz";f=load(pp)
        x,y,b,t=(f[k] for k in ["x","y","bathymetry","time"])
        j=-1
        if not np.allclose(t,d["time"],rtol=0,atol=1e-12):raise ValueError("Time mismatch")
        # Actual fine reference is necessary; do not substitute interpolated coarse reference.
        native=self.r/"REV03DE_reference_full_v1"/case/"native_n256.npz"
        g=load(native)
        # native file schema verified from REV06 source; support only explicit keys
        k=next((k for k in ("reference","q","pyclaw","solution","fields","trajectory","prediction") if k in g and g[k].ndim==4 and g[k].shape[-1]==3),None)
        if k is None:raise ValueError("Native 256 reference key unavailable: "+str(list(g)))
        ts=g["time"];idx=int(np.argmin(abs(ts-t[-1])))
        if abs(ts[idx]-t[-1])>1e-8:raise ValueError("Reference time mismatch")
        rr=restrict(g[k][idx],n);refco=restrict(rr,64)
        if not np.allclose(refco,d["pyclaw_n256"][-1],rtol=0,atol=2e-6):raise ValueError("Fine reference restriction mismatch")
        fields={"Refined PyClaw":rr,"Direct fine CFO":f["prediction"][j],"Interpolated 64² CFO":prolong(d["original"][j],n,True)}
        src=[co,pp,native]
        if n==128:
            for variant,folder in [("Canonical both","REV06B2_canonical128_full_v1"),("U-Net only","REV07C_unet128_full_v1"),("Geometry only","REV07C_geometry128_full_v1")]:
                p=self.r/folder/case/"prediction.npz"
                if p.exists():
                    h=load(p)
                    for key in ["time","x","y","bathymetry","initial"]:
                        if not np.array_equal(h[key],f[key]):raise ValueError("Variant input mismatch")
                    fields[variant]=h["prediction"][j];src.append(p)
        # two rows: free surface and momentum magnitude, separate plots for each resolution.
        fig,ax=plt.subplots(2,len(fields),figsize=(2.15*len(fields)+.7,4.6),layout="constrained",squeeze=False)
        for i in range(2):
            vals=[q[...,0]+b if i==0 else np.hypot(q[...,1],q[...,2]) for q in fields.values()]
            nrm=scale(vals)
            for j,(k,z) in enumerate(zip(fields,vals)):
                hh=im(ax[i,j],z,x,y,nrm,"viridis")
                if i==0:ax[i,j].set_title(k)
                if i==1:ax[i,j].set_xlabel("x")
            ax[i,0].set_ylabel(("η" if i==0 else "Momentum magnitude")+"\ny")
            fig.colorbar(hh,ax=ax[i,:].tolist(),shrink=.8)
        fig.suptitle(f"{case} | target {n}² | t = {t[-1]:.2f}")
        self.save(fig,f"resolution/{case}_n{n}",src,"Fine reference versus interpolation and direct/branch variants. All plotted on target grid.")

    def resolution_restricted(self,case):
        co=self.r/"REV03DE_MPS_full_v1"/case/"fields.npz";d=load(co)
        fields={"Restricted PyClaw":d["pyclaw_n256"][-1],"Native CFO 64²":d["original"][-1]}
        src=[co]
        for k,folder in [("Direct 128²","REV06A2_direct128_full_v1"),("Canonical both 128²","REV06B2_canonical128_full_v1"),
                         ("U-Net only 128²","REV07C_unet128_full_v1"),("Geometry only 128²","REV07C_geometry128_full_v1"),
                         ("Direct 256²","REV06A2_direct256_full_v1")]:
            p=self.r/folder/case/"prediction.npz"
            if not p.exists():continue
            f=load(p)
            if not np.allclose(f["time"],d["time"],rtol=0,atol=1e-12) or not np.allclose(restrict(f["initial"],64),d["initial"],rtol=0,atol=2e-6):
                raise ValueError("Fine input/time restriction mismatch "+str(p))
            fields[k]=restrict(f["prediction"][-1],64);src.append(p)
        if len(fields)==2:raise ValueError("No fine-grid predictions available")
        x,y,b=d["x"],d["y"],d["bathymetry"];fig,ax=plt.subplots(2,len(fields),figsize=(2.12*len(fields)+.5,4.7),layout="constrained",squeeze=False)
        for i in range(2):
            v=[z[...,0]+b if i==0 else np.hypot(z[...,1],z[...,2]) for z in fields.values()]
            nrm=scale(v)
            for j,(k,z) in enumerate(zip(fields,v)):
                hh=im(ax[i,j],z,x,y,nrm,"viridis")
                if i==0:ax[i,j].set_title(k)
                else:ax[i,j].set_xlabel("x")
            ax[i,0].set_ylabel(("η" if i==0 else "Momentum magnitude")+"\ny");fig.colorbar(hh,ax=ax[i,:].tolist(),shrink=.8)
        fig.suptitle(case+" | final time | all solutions restricted to 64²")
        self.save(fig,f"resolution/{case}_restricted64",src,"Common 64² view of native and restricted fine predictions; not a fine-grid reconstruction comparison.")

    def summary(self):
        r=self.r
        p=r/"REV07D_summary_v1"/"matched_model_means.csv";d=pd.read_csv(p)
        order=["geometry_baseline","lambda_pde01_bed07_wb01","rollout005","submitted"]
        fig,ax=plt.subplots(1,2,figsize=(8.6,3.6),layout="constrained")
        for a,g in zip(ax,["original_ID","new_radial"]):
            u=d[d.group==g].set_index("model").loc[order]
            a.bar(np.arange(4),100*u.rel_l2,color=COLORS[1]);a.set_xticks(range(4),[label(k) for k in order],rotation=22,ha="right")
            a.set_ylabel("Space-time relative L2 (%)");a.set_title(g.replace("_"," "));a.grid(axis="y",alpha=.18)
        self.save(fig,"summary/matched_models",[p],"Separate original ID and independent radial means; historical training settings not fully controlled.")
    def branches(self):
        p=self.r/"REV07D_summary_v1"/"branch_means.csv";d=pd.read_csv(p).set_index("variant").loc[["direct","canonical_unet","canonical_geometry","canonical"]]
        fig,ax=plt.subplots(1,3,figsize=(10,3.5),layout="constrained")
        for a,k,s in zip(ax,["rel_l2","generator_rel_l2","rollout_rel_l2"],["Physical error","Generator restriction discrepancy","Rollout restriction discrepancy"]):
            a.bar(range(4),100*d[k],color=[COLORS[2],COLORS[1],COLORS[2],COLORS[1]])
            a.set_xticks(range(4),[label(v) for v in d.index],rotation=25,ha="right");a.set_ylabel(s+" (%)");a.grid(axis="y",alpha=.2)
        self.save(fig,"summary/branch_ablation",[p],"Four frozen-parameter inference variants, mean across four cases.")
    def resolution_metrics(self):
        paths=[self.r/f/"metrics.csv" for f in ["REV06A2_direct128_full_v1","REV06A2_direct256_full_v1"]]
        fig,ax=plt.subplots(1,2,figsize=(8.2,3.5),layout="constrained")
        for a,metric,title in zip(ax,["rel_l2","subcell_detail_rel_l2"],["Full-state error","Fine-scale detail error"]):
            for i,k in enumerate(["pyclaw64_linear","cfo64_linear","direct_direct"]):
                v=[]
                for p in paths:
                    d=pd.read_csv(p);v.append(100*d[d.method==k][metric].mean())
                a.plot([128,256],v,marker=["o","s","^"][i],color=COLORS[i],label=["PyClaw interpolation","CFO interpolation","Direct CFO"][i])
            a.set(xlabel="Target resolution",ylabel=title+" (%)",xticks=[128,256]);a.grid(alpha=.2)
        ax[0].legend();self.save(fig,"summary/resolution_accuracy",paths,"Matched target-grid comparison; direct CFO versus both interpolation families.")
    def integrators(self):
        p=self.r/"REV04C_MPS_full_v1"/"metrics.csv";d=pd.read_csv(p)
        d=d[(d.model=="original") & d.substeps.isin([1,2,4,8]) & (d.status=="completed")]
        fig,ax=plt.subplots(1,2,figsize=(7.4,3.2),layout="constrained")
        for i,k in enumerate(["rk4","ssprk3"]):
            u=d[d.integrator==k].groupby("substeps")
            ax[0].plot([1,2,4,8],100*u.rel_l2.mean().loc[[1,2,4,8]],marker=["o","s"][i],label=k.upper(),color=COLORS[i])
            ax[1].plot([1,2,4,8],1000*u.median_warm_interval_seconds.median().loc[[1,2,4,8]],marker=["o","s"][i],label=k.upper(),color=COLORS[i])
        for a,y in zip(ax,["Mean physical relative L2 (%)","Median warm interval (ms)"]):
            a.set(xlabel="RK substeps per output interval",ylabel=y,xticks=[1,2,4,8]);a.grid(alpha=.2);a.legend()
        self.save(fig,"summary/integrator_comparison",[p],"Seven original-CFO cases. Physical error mean; runtime median of case medians.")
    def cost(self):
        tp=self.r/"REV05E_summary_v1"/"all_timings.csv";ap=self.r/"REV05E_summary_v1"/"all_accuracy.csv"
        t=pd.read_csv(tp);a=pd.read_csv(ap);d=a[a.case.isin(RADIAL)].merge(t,on=["run","workload"],validate="many_to_one")
        runs=["pyclaw_cpu_n64","pyclaw_cpu_n128","pyclaw_cpu_n256","cfo_mps_rk4","cfo_mps_ssprk3","fixed_mps_rk4","cfo_cpu_rk4"]
        names=["PyClaw 64²","PyClaw 128²","PyClaw 256²","CFO RK4 MPS","CFO SSPRK3 MPS","Fixed CFO MPS","CFO CPU"]
        fig,ax=plt.subplots(1,2,figsize=(10,4),layout="constrained")
        for run,name in zip(runs,names):
            s=d[d.run==run]
            if len(s)!=4:raise ValueError("Expected four radial rows for "+run)
            ax[0].scatter(s.median_seconds.mean(),100*s.rel_l2.mean(),label=name,s=40)
        ax[0].set(xscale="log",yscale="log",xlabel="Median rollout time (s), averaged",ylabel="Mean relative L2 (%)")
        ax[0].legend(fontsize=7);ax[0].grid(alpha=.18,which="both")
        for pref,name in [("cfo_mps_rk4_b","CFO RK4"),("cfo_mps_ssprk3_b","CFO SSPRK3"),("pyclaw_serial_b","PyClaw serial"),("pyclaw_parallel_b","PyClaw parallel")]:
            u=t[t.run.str.startswith(pref)].sort_values("batch_size")
            ax[1].plot(u.batch_size,u.trajectories_per_second,marker="o",label=name)
        ax[1].set(xlabel="Batch size",ylabel="Trajectories / second",yscale="log",xticks=[1,2,4,8,16]);ax[1].legend();ax[1].grid(alpha=.18,which="both")
        self.save(fig,"summary/accuracy_cost_and_throughput",[tp,ap],"REV05 repeated warm inference; four radial cases in left panel, matched ensemble prefixes in right.")
    def architecture(self):
        # Schematic only; no fabricated experimental fields.
        fig,ax=plt.subplots(figsize=(10,3.4),layout="constrained");ax.set(xlim=(0,10),ylim=(0,3.4));ax.axis("off")
        boxes=[(.15,1.15,1.45,.85,"State q, bed b,\ntime t"),(2.1,1.15,1.7,.85,"Lift + geometry\nconditioning"),(4.3,.65,2.0,1.85,"Fourier + pointwise\n+ local U-Net\n\n4 blocks, 2 U-blocks"),(6.8,1.15,1.2,.85,"Learned\nfield Fθ"),(8.5,1.15,1.3,.85,"RK4\nrollout")]
        for x,y,w,h,s in boxes:
            ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.04",facecolor="#E8F1F8",edgecolor="#0072B2"))
            ax.text(x+w/2,y+h/2,s,ha="center",va="center",fontsize=10)
        for l,r in zip(boxes,boxes[1:]):ax.annotate("",xy=(r[0],1.575),xytext=(l[0]+l[2],1.575),arrowprops={"arrowstyle":"->","lw":1.3})
        ax.text(5,3.05,"Training: flow matching + PDE, bed, equilibrium and rollout objectives",ha="center",fontsize=10)
        ax.text(5,.15,"Inference: frozen learned generator; no guarantee of exact conservation or well-balancedness",ha="center",fontsize=9)
        self.save(fig,"summary/architecture_schematic",[],"Conceptual architecture, not a field prediction. Confirm historical loss weights before typesetting.")


    def well_balanced(self):
        paths=sorted(self.r.rglob("REV01/equilibrium_verification.csv"))
        if len(paths)!=1:raise ValueError("Need one REV01 equilibrium_verification.csv")
        p=paths[0];s=p.parent/"smooth_consistency.csv";d=pd.read_csv(p);e=pd.read_csv(s)
        q=d[(d.terrain!="flat") & (d.precision=="float64")].groupby("nx")[["naive_max_abs","wb_max_abs"]].max()
        fig,ax=plt.subplots(1,2,figsize=(7.8,3.4),layout="constrained")
        # zeros plotted explicitly as zero with symlog, no fake log floor
        for c,n in [("naive_max_abs","Naive central residual"),("wb_max_abs","WB residual")]:
            ax[0].plot(q.index,q[c],marker="o",label=n)
        ax[0].set(xlabel="Grid size N",ylabel="Max equilibrium residual");ax[0].set_yscale("symlog",linthresh=1e-15);ax[0].legend()
        for c,n in [("naive_l2_error","Naive central"),("wb_l2_error","WB")]:
            ax[1].loglog(e.dx,e[c],marker="o",label=n)
        ax[1].set(xlabel="Grid spacing",ylabel="Smooth-state L2 error");ax[1].legend()
        for a in ax:a.grid(alpha=.2)
        self.save(fig,"summary/well_balanced_spatial_residual",[p,s],"REV01 discrete residual, not the learned neural generator. Nonflat float64 maximum over tested configurations.")
    def tangent(self):
        p=self.r/"REV02H_MPS_full_v1"/"operator_metrics.csv";d=pd.read_csv(p)
        d=d[d.interior_discrete_reference_norm>1e-12]
        groups=[(d[d.kind=="gaussian"],"Gaussian")]+[(d[d.wavenumber==k],f"k={k}") for k in [1,2,4,8]]
        fig,ax=plt.subplots(1,2,figsize=(8.3,3.4),layout="constrained")
        for a,c,title in zip(ax,["interior_discrete_rel_l2","interior_discrete_norm_ratio"],["Relative JVP error","Response norm ratio"]):
            a.boxplot([q[c].dropna().values for q,_ in groups],labels=[n for _,n in groups],showfliers=False)
            a.set_ylabel(title);a.grid(axis="y",alpha=.2)
        ax[1].axhline(1,color="black",ls="--",lw=1)
        self.save(fig,"summary/tangent_consistency",[p],"Nonzero reference directions only; learned Jacobian-vector products versus well-balanced discrete tangent. Boxplots hide outlier markers, not data.")
    def nonlinear_holdout(self):
        p=self.r/"REV02I3B_MPS_holdout_v1"/"method_scores.csv";d=pd.read_csv(p)
        fig,ax=plt.subplots(1,2,figsize=(8.5,3.5),layout="constrained")
        names={"fv_linear":"Linear FV","fv_nonlinear":"Nonlinear FV","tc_cfo":"TC-CFO","tc_calibrated":"Calibrated TC-CFO"}
        for a,c,s in zip(ax,["mean_signed_error","mean_even_error_over_pair"],["Mean signed error (%)","Even response error / paired norm (%)"]):
            a.bar(range(len(d)),100*d[c],color=COLORS[1]);a.set_xticks(range(len(d)),[names.get(k,k) for k in d.method],rotation=20,ha="right")
            a.set_ylabel(s);a.grid(axis="y",alpha=.2)
        self.save(fig,"summary/nonlinear_holdout",[p],"REV02I3B independent smooth wet perturbation holdout, not shock validation.")

    def old_new_gallery(self):
        # Original submitted suite preferred; fallback to historical final-project directory.
        oldroot=self.out/"original_archive"
        folders=[oldroot/"rollout_stable/geometry_ufno/res64/K2_lamroll_0p1_rk4_4/final_suite/figures",
                 oldroot/"final_project/native_64/figures"]
        mapping=[
            ("01_direct_condition_test.png","radial/E1_center_gaussian/fields_t1p00.png"),
            ("02_isolated_hill_effect_error.png","counterfactual/E1_center_gaussian_response.png"),
            ("03_terrain_induced_speed_gaussian.png","counterfactual/E1_center_gaussian_speed.png"),
            ("04_terrain_induced_speed_unseen.png","counterfactual/E2_shift_ridge_speed.png"),
            ("05_gaussian_cross_sections_h_hu_hv.png","radial/E1_center_gaussian/cross_section_t1p00.png"),
            ("06_gaussian_3d_bathymetry_cross_sections.png","radial/E1_center_gaussian/terrain.png"),
            ("07_gaussian_3d_free_surface.png","radial/E1_center_gaussian/surface3d_t1p00.png"),
            ("08_gaussian_3d_h_hu_hv_cross_sections.png","radial/E1_center_gaussian/fields_t1p00.png")]
        for old,new in mapping:
            o=next((f/old for f in folders if (f/old).exists()),None)
            n=self.out/"revised"/new
            if o is None or not n.exists():
                self.missing.append({"figure":"old_new/"+old,"reason":"Original or revised image not available"});continue
            fig,ax=plt.subplots(1,2,figsize=(14,7),layout="constrained")
            for a,p,title in zip(ax,[o,n],["Original historical visual","Revised independent benchmark visual"]):
                a.imshow(plt.imread(p));a.set_title(title);a.axis("off")
            fig.suptitle("Visual redesign comparison by theme — different benchmark inputs; not a matched prediction improvement",fontsize=11)
            self.save(fig,"old_new/"+Path(old).stem,[o,n],"Original image preserved; paired by theme, not by identical trajectory. Not quantitative before/after model accuracy.")

    def finish(self):
        pd.DataFrame(self.rows).to_csv(self.out/"figure_manifest.csv",index=False)
        pd.DataFrame(self.old,columns=["original","copy","sha256"]).to_csv(self.out/"original_manifest.csv",index=False)
        pd.DataFrame(self.missing,columns=["figure","reason"]).to_csv(self.out/"missing_sources.csv",index=False)
        (self.out/"summary.json").write_text(json.dumps({"revised_figures":len(self.rows),"original_images":len(self.old),"skipped":len(self.missing),"note":"Original files copied unchanged. Revised figures replot stored arrays; not retrained models. Missing source files explicitly recorded."},indent=2))
        print((self.out/"summary.json").read_text())
def main():
    a=argparse.ArgumentParser()
    a.add_argument("--root",type=Path,default=Path("."))
    a.add_argument("--out",type=Path,default=Path("results/pof_revision/REV09_figure_atlas_v1"))
    a.add_argument("--mode",choices=["all","archive","plots"],default="all")
    a.add_argument("--cases",nargs="+",choices=RADIAL,default=RADIAL)
    a.add_argument("--id",nargs="*",type=int,default=list(range(6)))
    a.add_argument("--times",nargs="+",type=float,default=[.26,.5,.74,1.])
    a.add_argument("--resolutions",nargs="+",type=int,choices=[128,256],default=[128,256])
    a=a.parse_args();a.times=sorted(set(a.times))
    atlas=Atlas(a)
    if a.mode in ("all","archive"):atlas.attempt("archive",atlas.archive)
    if a.mode in ("all","plots"):
        for i in a.id:atlas.attempt("ID/"+str(i),lambda i=i:atlas.id_case(i))
        for k in a.cases:atlas.attempt("radial/"+k,lambda k=k:atlas.case(k))
        for k in ["E1_center_gaussian","E2_shift_ridge"]:atlas.attempt("counterfactual/"+k,lambda k=k:atlas.counter(k))
        for k in ["smooth_simple_wave","wet_dam_break"]:atlas.attempt("canonical/"+k,lambda k=k:atlas.exact(k))
        atlas.attempt("equilibrium",atlas.equilibrium)
        for k in a.cases:
            atlas.attempt(f"resolution/{k}/restricted64",lambda k=k:atlas.resolution_restricted(k))
            for n in a.resolutions:atlas.attempt(f"resolution/{k}/{n}",lambda k=k,n=n:atlas.resolution(k,n))
        for fn in [atlas.architecture,atlas.summary,atlas.branches,atlas.resolution_metrics,atlas.integrators,atlas.cost,atlas.well_balanced,atlas.tangent,atlas.nonlinear_holdout]:
            atlas.attempt(fn.__name__,fn)
    if a.mode=="all":atlas.attempt("old_new_gallery",atlas.old_new_gallery)
    atlas.finish()
if __name__=="__main__":main()
