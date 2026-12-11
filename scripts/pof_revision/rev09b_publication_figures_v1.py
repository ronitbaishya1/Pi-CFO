#!/usr/bin/env python3
"""REV09B: publication figures from stored numerical results only.

Run from repository root. Requires rev09_figure_atlas_v1.py alongside this file.
No JAX, checkpoint changes, training, or numerical integration.
Main slots are provisional; missing data are reported, never replaced by fake fields.
"""
from pathlib import Path
import argparse, json, csv, shutil, hashlib, string
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import FancyBboxPatch
import rev09_figure_atlas_v1 as old

WIDTH = 7.1
RADIAL = old.RADIAL
BLUE, ORANGE, GREEN, BLACK = "#0072B2", "#D55E00", "#009E73", "#252525"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 9,
    "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 300, "axes.spines.top": True, "axes.spines.right": True,
    "figure.facecolor": "white", "axes.linewidth": .7,
})
VARS = [
    ("eta", r"$\eta=h+b$", False, lambda q,b: q[...,0]+b),
    ("hu", r"$hu$", True, lambda q,b: q[...,1]),
    ("hv", r"$hv$", True, lambda q,b: q[...,2]),
    ("speed", r"$|\mathbf{u}|$", False, lambda q,b: old.safe_speed(q))
]
def load(p): return old.load(p)
def finite(q):
    if q.ndim != 4 or q.shape[-1] != 3 or not np.isfinite(q).all() or (q[...,0]<=0).any():
        raise ValueError("Expected finite wet conserved-state trajectory (time,x,y,3)")
def match(a,b,keys):
    for k in keys:
        if k not in a or k not in b or a[k].shape != b[k].shape or not np.allclose(a[k],b[k],rtol=0,atol=1e-8):
            raise ValueError("Mismatched "+k)
def table(path, rows, columns):
    pd.DataFrame(rows, columns=columns).to_csv(path,index=False)
def texesc(s):
    # Used only for plain-language captions, not mathematical LaTeX.
    return "".join({"&":r"\&","%":r"\%","_":r"\_","#":r"\#","$":r"\$",
                   "{":r"\{","}":r"\}","²":r"$^2$","η":r"$\eta$",
                   "Δ":r"$\Delta$","–":"--","−":"-","∞":r"$\infty$"}.get(c,c) for c in s)
class Publication(old.Atlas):
    def __init__(self,a):
        super().__init__(a)
        self.slot=None
        self.source_atlas=self.r/"REV09_figure_atlas_v1"
        self.figrows=[]
        self.main_parts={}
        self.panel_offsets={}
        self.captions={}
        self.supp=[]
        self.out.mkdir(parents=True,exist_ok=True)
    def task(self,slot,caption,fn):
        self.slot=slot
        try: fn()
        except Exception as e:
            plt.close("all")
            self.missing.append({"figure":slot,"reason":str(e)})
            print("SKIP",slot,str(e),flush=True)
        finally:self.slot=None
        if slot.startswith("fig"): self.captions[slot]=caption
    def save(self,fig,name,source,description):
        # Base Atlas methods call this override. Every output has a unique slot.
        slot=self.slot or name.replace("/","_")
        main=slot.startswith("fig")
        dest=self.out/("main" if main else "supplementary")/slot
        dest.parent.mkdir(parents=True,exist_ok=True)
        w,h=fig.get_size_inches()
        if w>WIDTH or main:
            fig.set_size_inches(WIDTH,min(9.1,h*WIDTH/w),forward=True)
        # Label non-colorbar panels; no letters on legend-only axes.
        axes=[a for a in fig.axes if a.get_label()!="<colorbar>" and a.axison]
        if len(axes)>1:
            group=slot[:5] if main else slot
            offset=self.panel_offsets.get(group,0)
            self.panel_offsets[group]=offset+len(axes)
            for i,a in enumerate(axes):
                a.text(.015,.985,f"({string.ascii_lowercase[offset+i]})",transform=a.transAxes,
                       ha="left",va="top",fontsize=8,fontweight="bold",
                       bbox=dict(fc="white",ec="none",alpha=.85,pad=1.1),zorder=20)
        # Do not crop the canvas: physical width stays fixed for LaTeX.
        fig.savefig(dest.with_suffix(".png"),dpi=300,facecolor="white")
        fig.savefig(dest.with_suffix(".pdf"),facecolor="white")
        plt.close(fig)
        row={"slot":slot,"file":str(dest.relative_to(self.out))+".pdf",
             "sources":"; ".join(str(p) for p in source),"description":description}
        self.figrows.append(row)
        if main:self.main_parts[slot]=row
        else:self.supp.append(row)
        print("SAVED",slot,flush=True)
    def get_case(self,case):
        if case.startswith("id_"):
            p=self.r/"REV07B_runs_v1/submitted"/(case+".npz")
            if p.is_file():
                d=load(p);src=[p];ref=d["reference"];q=d["prediction"]
            else:
                p=self.r/"REV04C_MPS_full_v1"/case/"reference.npz"
                pp=p.parent/"original_rk4_s4.npz"
                d=load(p);pred=load(pp);match(d,pred,["time"])
                ref=d["reference"];q=pred["prediction"];src=[p,pp]
            label="ID numerical reference"
        else:
            p=self.r/"REV03DE_MPS_full_v1"/case/"fields.npz"
            d=load(p);src=[p];ref=d["pyclaw_n256"];q=d["original"]
            label="Restricted PyClaw 256²"
        finite(ref);finite(q)
        t,x,y,b=[d[k] for k in ("time","x","y","bathymetry")]
        if ref.shape!=q.shape or ref.shape!=(len(t),len(x),len(y),3) or b.shape!=(len(x),len(y)):
            raise ValueError("Reference/prediction/grid mismatch")
        return d,ref,q,t,x,y,b,src,label
    def timeidx(self,t):
        ix=[int(np.argmin(abs(t-v))) for v in self.a.times]
        if any(abs(t[j]-v)>1e-6 for j,v in zip(ix,self.a.times)):raise ValueError("Requested output time missing")
        return ix
    def temporal(self,case,var):
        d,r,q,t,x,y,b,src,label=self.get_case(case)
        key,quantity,signed,fn=next(v for v in VARS if v[0]==var)
        ix=self.timeidx(t); rr=fn(r[ix],b);qq=fn(q[ix],b);ee=qq-rr
        nr=old.scale([rr,qq],signed); ne=old.scale([ee],True)
        fig,ax=plt.subplots(len(ix),3,figsize=(WIDTH,1.75*len(ix)+.55),
                            layout="constrained",squeeze=False)
        for i,j in enumerate(ix):
            for k,z in enumerate([rr[i],qq[i],ee[i]]):
                im=old.im(ax[i,k],z,x,y,ne if k==2 else nr,
                          "RdBu_r" if signed or k==2 else "viridis")
                if k==2:err=im
                else:common=im
                if i==0:ax[i,k].set_title([label,"Submitted PI-CFO","Prediction - reference"][k])
                ax[i,k].set_xticks([-2,0,2]);ax[i,k].set_yticks([-2,0,2])
                if i==len(ix)-1:ax[i,k].set_xlabel("x")
                else:ax[i,k].tick_params(labelbottom=False)
                if k==0:ax[i,k].set_ylabel(f"t = {t[j]:.2f}\ny")
                else:ax[i,k].tick_params(labelleft=False)
        fig.colorbar(common,ax=ax[:,:2].ravel().tolist(),location="bottom",
                     shrink=.8,pad=.025,label=quantity)
        fig.colorbar(err,ax=ax[:,2].tolist(),location="bottom",shrink=.9,pad=.025,label="Signed error")
        self.save(fig,"temporal",src,f"{case}; {var}; common limits across all selected times and methods; signed error uses one separate symmetric scale.")
    def transects(self,case):
        d,r,q,t,x,y,b,src,label=self.get_case(case)
        j=self.timeidx(t)[-1]; ix=int(np.argmin(abs(x)));iy=int(np.argmin(abs(y)))
        fig,ax=plt.subplots(2,3,figsize=(WIDTH,4.3),layout="constrained")
        for c,s in enumerate(["h","hu","hv"]):
            for k,z in enumerate([r,q]):
                ax[0,c].plot(x,z[j,:,iy,c],color=[BLACK,BLUE][k],ls=["-","--"][k],lw=1.4,label=[label,"Submitted"][k])
                ax[1,c].plot(y,z[j,ix,:,c],color=[BLACK,BLUE][k],ls=["-","--"][k],lw=1.4)
            ax[0,c].set(title=f"y = {y[iy]:.4f}",xlabel="x",ylabel=s)
            ax[1,c].set(title=f"x = {x[ix]:.4f}",xlabel="y",ylabel=s)
        ax[0,0].legend(loc="best")
        self.save(fig,"transects",src,f"{case}, t={t[j]:.2f}; nearest-to-zero physical cell-centre transects in both directions.")
    def architecture_final(self):
        fig,ax=plt.subplots(figsize=(WIDTH,4.5),layout="constrained")
        ax.set(xlim=(0,10),ylim=(0,6.5));ax.axis("off")
        def box(x,y,w,h,s,color=BLUE):
            ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.04",
                         fc="#F2F6FA" if color==BLUE else "#FFF3E8",ec=color,lw=1.0))
            ax.text(x+w/2,y+h/2,s,ha="center",va="center",fontsize=9)
        def arr(x,y,X,Y,style="-"):
            ax.annotate("",xy=(X,Y),xytext=(x,y),arrowprops=dict(arrowstyle="->",lw=1.0,linestyle=style,color=BLACK))
        ax.text(.15,6.22,"Training",weight="bold",fontsize=10)
        box(.2,5.05,2.45,.85,"Numerical trajectories\nstates and bed")
        box(3.0,5.05,3.1,.85,"Stochastic flow-matching path\npath derivative target")
        box(7.0,5.05,2.8,.85,"Flow matching + PDE,\nbed, WB, rollout losses",ORANGE)
        arr(2.65,5.48,3.0,5.48);arr(6.1,5.48,7,5.48)
        ax.text(.15,4.53,"Learned generator",weight="bold",fontsize=10)
        box(.2,3.25,1.95,.85,"State q, time t,\nbed b, coordinates")
        box(2.55,3.25,2.1,.85,"Lifting + time\nembedding")
        box(2.55,2.02,2.1,.75,"Geometry encoder\nb and gradients")
        box(5.1,2.65,2.55,1.45,"4 operator blocks\nFourier + pointwise\n2 local U-Net blocks")
        box(8.1,3.25,1.7,.85,r"$F_\theta(t,q,b)$")
        arr(2.15,3.68,2.55,3.68);arr(2.15,3.40,2.55,2.40)
        arr(4.65,3.68,5.1,3.68);arr(4.65,2.40,5.1,2.95)
        arr(7.65,3.68,8.1,3.68)
        arr(4.55,5.05,3.6,4.1);arr(8.95,4.1,8.45,5.05,"--")
        ax.text(.15,1.55,"Inference (frozen parameters)",weight="bold",fontsize=10)
        box(.2,.35,2.55,.8,"Initial state and bed")
        box(3.2,.35,3.05,.8,"Repeated generator evaluations\nRK4 (SSPRK3 diagnostic)")
        box(6.7,.35,3.1,.8,"Predicted conserved trajectory\n"+r"$q=(h,hu,hv)$")
        arr(2.75,.75,3.2,.75);arr(6.25,.75,6.7,.75);arr(8.95,3.25,5.1,1.15,"--")
        self.save(fig,"architecture",[],"Schematic; training losses are objectives, not exact physical guarantees. Historical numerical weights require provenance verification.")
    def terrain_final(self):
        fig,ax=plt.subplots(2,2,figsize=(WIDTH,6.0),layout="constrained")
        cases=["E1_center_gaussian","E2_shift_ridge"];data=[self.get_case(c) for c in cases]
        bn=old.scale([d[6] for d in data]);en=old.scale([d[1][0,...,0]+d[6] for d in data])
        src=[]
        for i,(d,r,q,t,x,y,b,s,l) in enumerate(data):
            src+=s
            h=old.im(ax[i,0],b,x,y,bn,"terrain")
            g=old.im(ax[i,1],r[0,...,0]+b,x,y,en,"viridis")
            ax[i,0].set_ylabel(["Gaussian\n y","Rotated ridge\n y"][i])
            for a in ax[i]:a.set_xlabel("x")
        ax[0,0].set_title("Bathymetry");ax[0,1].set_title("Initial free surface")
        fig.colorbar(h,ax=ax[:,0].tolist(),shrink=.75,label="b")
        fig.colorbar(g,ax=ax[:,1].tolist(),shrink=.75,label=r"$\eta$")
        self.save(fig,"terrain",src,"E1 and E2 independent initial states and terrains; flat companion cases D1/D2 share the corresponding initial free surfaces.")
    def matched_final(self):
        p=self.r/"REV07D_summary_v1/matched_model_means.csv";d=pd.read_csv(p)
        order=["geometry_baseline","lambda_pde01_bed07_wb01","rollout005","submitted"]
        names=["Geometry","Loss sweep","Rollout .05","Submitted"]
        cp=self.r/"REV07D_summary_v1/matched_model_cases.csv";c=pd.read_csv(cp)
        c=c[c.status=="completed"].copy()
        c["group"]=np.where(c.case.str.startswith("id_"),"original_ID","new_radial")
        c["abs_mass"]=c.mass_rel_change.abs()
        fig,ax=plt.subplots(3,2,figsize=(WIDTH,6.8),layout="constrained")
        for i,group in enumerate(["original_ID","new_radial"]):
            u=d[d.group==group].set_index("model").loc[order]
            cc=c[c.group==group].groupby("model").abs_mass
            if not (cc.count().loc[order]==(6 if i==0 else 4)).all():
                raise ValueError("Incomplete matched-model mass-change records")
            u["abs_mass"]=cc.mean().loc[order]
            for j,(k,title) in enumerate([("rel_l2","Full-state error (%)"),("perturbation_rel_l2","Perturbation error (%)"),("abs_mass","Absolute mass change (%)")]):
                a=ax[j,i];a.bar(range(4),100*u[k],color=[BLUE,BLUE,BLUE,GREEN])
                a.set_xticks(range(4),names,rotation=20,ha="right");a.set_ylabel(title);a.grid(axis="y",alpha=.2)
                if j==0:a.set_title(["Original ID (6 cases)","Independent radial (4 cases)"][i])
        self.save(fig,"matched", [p,cp],"Matched inference; historical training protocols not fully controlled. Means over the indicated case groups. Absolute global mass change is not a flux-corrected conservation defect.")
    def counter_final(self):
        data=[];src=[]
        for a,b in [("E1_center_gaussian","D1_center_flat"),("E2_shift_ridge","D2_shift_flat")]:
            e,er,eq,t,x,y,bed,ss,_=self.get_case(a)
            f,fr,fq,tf,xf,yf,bf,fs,_=self.get_case(b)
            match(e,f,["time","x","y"])
            v=old.safe_speed(er[-1])-old.safe_speed(fr[-1]);w=old.safe_speed(eq[-1])-old.safe_speed(fq[-1])
            data.append((v,w,w-v,x,y));src+=ss+fs
        nr=old.scale([z for row in data for z in row[:2]],True)
        ne=old.scale([row[2] for row in data],True)
        fig,ax=plt.subplots(2,3,figsize=(WIDTH,4.85),layout="constrained")
        for i,(v,w,e,x,y) in enumerate(data):
            for j,z in enumerate([v,w,e]):
                hh=old.im(ax[i,j],z,x,y,ne if j==2 else nr,"RdBu_r")
                if j==2:he=hh
                else:h=hh
                if i==0:ax[i,j].set_title(["Reference","Submitted","Error"][j])
                ax[i,j].set_xlabel("x")
            ax[i,0].set_ylabel(["Gaussian\n y","Ridge\n y"][i])
        fig.colorbar(h,ax=ax[:,:2].ravel().tolist(),location="bottom",label="Terrain-minus-flat speed",shrink=.8)
        fig.colorbar(he,ax=ax[:,2].tolist(),location="bottom",label="Signed error",shrink=.95)
        self.save(fig,"counter",src,"Final-time speed(terrain)-speed(flat), calculated from actual wet states; signed error shown separately. Not the conserved-state dynamical counterfactual.")
    def radial_final(self):
        case="E1_center_gaussian";d,r,q,t,x,y,b,src,label=self.get_case(case)
        fig,ax=plt.subplots(3,3,figsize=(WIDTH,7.0),layout="constrained")
        for i,(_,name,signed,fn) in enumerate(VARS[:3]):
            a,c=fn(r,b),fn(q,b);e=c-a;nn=old.scale([a,c],signed);ne=old.scale([e],True)
            for j,z in enumerate([a[-1],c[-1],e[-1]]):
                hh=old.im(ax[i,j],z,x,y,ne if j==2 else nn,"RdBu_r" if signed or j==2 else "viridis")
                if j==2:he=hh
                else:h=hh
                if i==0:ax[i,j].set_title(["Restricted PyClaw","Submitted CFO","Signed error"][j])
                if i==2:ax[i,j].set_xlabel("x")
            ax[i,0].set_ylabel(name+"\ny")
            fig.colorbar(h,ax=ax[i,:2].tolist(),shrink=.78)
            fig.colorbar(he,ax=ax[i,2],shrink=.78)
        self.save(fig,"radial",src,"E1 at final time; reference restricted from 256² to 64²; scales use all recorded times, not independent panel normalization.")
    def analytical_final(self):
        fig,ax=plt.subplots(2,2,figsize=(WIDTH,4.8),layout="constrained");src=[]
        for i,case in enumerate(["smooth_simple_wave","wet_dam_break"]):
            p=self.r/"REV03_MPS_full_v1"/case/"fields.npz";d=load(p);src.append(p)
            for j in range(2):
                for k,lab,col,ls in [("exact","Exact",BLACK,"-"),("pyclaw","PyClaw 64²",GREEN,"-."),("original","Submitted",BLUE,"--"),("fixed_eta1p5","Fixed equilibrium",ORANGE,":")]:
                    ax[i,j].plot(d["x"],d[k][-1,...,j].mean(axis=1),label=lab,color=col,ls=ls,lw=1.5)
                ax[i,j].set(xlabel="x",ylabel=["h","hu"][j],title=["Smooth wave","Wet-bed dam-break"][i])
                ax[i,j].grid(alpha=.15)
        ax[0,0].legend(loc="best")
        self.save(fig,"analytical",src,"Final-time y-averaged profiles versus analytical conserved cell averages; fixed equilibrium variant is diagnostic.")
    def integrators_final(self):
        p=self.r/"REV04C_MPS_full_v1/metrics.csv";d=pd.read_csv(p)
        d=d[(d.model=="original") & d.substeps.isin([1,2,4,8]) & (d.status=="completed")]
        fig,ax=plt.subplots(1,2,figsize=(WIDTH,3.1),layout="constrained")
        for k,c,m in [("rk4",BLUE,"o"),("ssprk3",ORANGE,"s")]:
            u=d[d.integrator==k].groupby("substeps")
            ax[0].plot([1,2,4,8],100*u.rel_l2.mean().loc[[1,2,4,8]],marker=m,label=k.upper(),color=c)
            ax[1].plot([1,2,4,8],1000*u.median_warm_interval_seconds.median().loc[[1,2,4,8]],marker=m,label=k.upper(),color=c)
        for a,y in zip(ax,["Mean relative L2 (%)","Median warm interval (ms)"]):
            a.set(xlabel="Substeps per output interval",ylabel=y,xticks=[1,2,4,8],ylim=(0,None));a.legend();a.grid(alpha=.2)
        self.save(fig,"integrators",[p],"Seven original-CFO cases; zero-origin error axes avoid exaggerating small integrator differences.")
    def fine_final(self,n=128,branch=False,case="E1_center_gaussian"):
        d,r,q,t,x,y,b,src,label=self.get_case(case)
        folder=f"REV06A2_direct{n}_full_v1";p=self.r/folder/case/"prediction.npz";f=load(p)
        native=self.r/"REV03DE_reference_full_v1"/case/"native_n256.npz";g=load(native)
        k=next((k for k in ("reference","q","pyclaw","solution","fields","trajectory","prediction") if k in g and g[k].ndim==4 and g[k].shape[-1]==3),None)
        if k is None:raise ValueError("No native conserved field in "+str(native))
        ti=int(np.argmin(abs(g["time"]-t[-1])))
        if abs(g["time"][ti]-t[-1])>1e-8:raise ValueError("Native reference time mismatch")
        rr=old.restrict(g[k][ti],n);src += [p,native]
        if not np.allclose(old.restrict(rr,64),r[-1],rtol=0,atol=2e-6):raise ValueError("Reference restriction mismatch")
        match(d,f,["time"])
        if not np.allclose(old.restrict(f["initial"],64),d["initial"],rtol=0,atol=2e-6):
            raise ValueError("Fine initial state restriction mismatch")
        bb=f["bathymetry"]
        if not np.allclose(old.restrict(bb[...,None],64)[...,0],b,rtol=0,atol=2e-6):raise ValueError("Fine bed mismatch")
        fields=[rr,old.prolong(q[-1],n,True),f["prediction"][-1]]
        names=["Refined PyClaw","Bilinear CFO 64²","Direct CFO"]
        if branch:
            fields=[rr];names=["Refined PyClaw"]
            for nm,fd in [("U-Net only","REV07C_unet128_full_v1"),("Both canonical","REV06B2_canonical128_full_v1")]:
                pp=self.r/fd/case/"prediction.npz";h=load(pp);match(f,h,["time","x","y","initial","bathymetry"]);fields.append(h["prediction"][-1]);names.append(nm);src.append(pp)
        if not all(np.isfinite(z).all() and (z[...,0]>0).all() for z in fields):raise ValueError("Invalid plotted field")
        fig,ax=plt.subplots(2,3,figsize=(WIDTH,4.75),layout="constrained")
        for i,vals in enumerate([[z[...,0]+bb for z in fields],[np.hypot(z[...,1],z[...,2]) for z in fields]]):
            nn=old.scale(vals)
            for j,z in enumerate(vals):
                hh=old.im(ax[i,j],z,f["x"],f["y"],nn,"viridis")
                if i==0:ax[i,j].set_title(names[j])
                else:ax[i,j].set_xlabel("x")
            ax[i,0].set_ylabel([r"$\eta$","Momentum magnitude"][i]+"\ny")
            fig.colorbar(hh,ax=ax[i,:].tolist(),shrink=.8)
        self.save(fig,"fine",src,f"{case}, target {n}²; final time; actual restricted 256² numerical reference; common scales per row.")
    def branches_final(self):
        p=self.r/"REV07D_summary_v1/branch_means.csv";d=pd.read_csv(p).set_index("variant").loc[["direct","canonical_unet","canonical_geometry","canonical"]]
        fig,ax=plt.subplots(2,2,figsize=(WIDTH,5.0),layout="constrained")
        for a,k,lab in zip(ax.ravel(),["rel_l2","generator_rel_l2","rollout_rel_l2","subcell_detail_rel_l2"],["Physical error (%)","Generator discrepancy (%)","Rollout discrepancy (%)","Subcell detail error (%)"]):
            a.bar(range(4),100*d[k],color=[ORANGE,BLUE,ORANGE,GREEN]);a.set_xticks(range(4),["Direct","U-Net","Geometry","Both"],rotation=15,ha="right")
            a.set_ylabel(lab);a.grid(axis="y",alpha=.15)
        self.save(fig,"branches",[p],"Four frozen-parameter inference variants; means over four independent radial cases.")
    def preserve(self):
        # Preserve the existing atlas rather than silently discard the historical plots.
        for folder in ("original_archive","revised"):
            src=self.source_atlas/folder
            if src.is_dir():shutil.copytree(src,self.out/"retained_atlas"/folder,dirs_exist_ok=True)
            else:self.missing.append({"figure":"retained_atlas/"+folder,"reason":"Existing atlas folder missing"})
        for name in ("original_manifest.csv","figure_manifest.csv","missing_sources.csv","summary.json"):
            p=self.source_atlas/name
            if p.is_file():
                dest=self.out/"retained_atlas"/name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
        p=self.source_atlas/"original_manifest.csv"
        if p.is_file():
            d=pd.read_csv(p)
            for _,row in d.iterrows():
                dest=self.out/"retained_atlas"/row["copy"]
                status="missing" if not dest.is_file() else "matched" if old.sha(dest)==row["sha256"] else "hash_mismatch"
                self.old.append({"copy":row["copy"],"sha256":row["sha256"],"status":status})
            table(self.out/"original_hash_audit.csv",self.old,["copy","sha256","status"])
    def finish_final(self):
        table(self.out/"publication_manifest.csv",self.figrows,["slot","file","sources","description"])
        table(self.out/"missing_sources.csv",self.missing,["figure","reason"])
        # One logical figure slot per number; multiple parts use consecutive images in one float.
        groups={}
        for slot in sorted(self.main_parts):
            number=slot[:5];groups.setdefault(number,[]).append(slot)
        lines=["% Provisional figure order. Copy main/ and supplementary/ under figures/ in Overleaf.",
               "% Requires graphicx; figure* assumes a two-column manuscript. Review float placement.",
               "% LaTeX assigns figure numbers; labels do not hard-code numbering."]
        for number,slots in groups.items():
            lines += [r"\begin{figure*}[t]",r"\centering"]
            for slot in slots:lines += [r"\includegraphics[width=\textwidth]{figures/"+self.main_parts[slot]["file"]+"}",r"\par\medskip"]
            caption=" ".join(self.captions[s] for s in slots)
            lines += [r"\caption{"+texesc(caption)+"}",r"\label{fig:"+number+"}",r"\end{figure*}",""]
        (self.out/"main_figures.tex").write_text("\n".join(lines),encoding="utf-8")
        lines=["% Supplementary plots newly regenerated in REV09B. Historical atlas retained separately."]
        for row in self.supp:
            lines += [r"\begin{figure*}[t]",r"\centering",r"\includegraphics[width=\textwidth]{figures/"+row["file"]+"}",r"\caption{"+texesc(row["description"])+"}",r"\end{figure*}",""]
        (self.out/"supplementary_figures.tex").write_text("\n".join(lines),encoding="utf-8")
        placement=[
            (1,"Methodology","CFO training and architecture"),(2,"Data and physical setup","Terrain and initial conditions"),
            (3,"ID results","Matched checkpoint comparison"),(4,"ID results","Time evolution maps"),
            (5,"Geometry response","Terrain-induced speed; retained original analyses separately"),
            (6,"Physical consistency","Discrete residual and equilibrium rollout"),
            (7,"Physical consistency","Learned tangent"),(8,"Independent verification","Exact canonical profiles"),
            (9,"Independent verification","Radial fields"),(10,"Numerical efficiency","Integrator and runtime"),
            (11,"Resolution transfer","Interpolation and direct fine-grid predictions"),(12,"Resolution ablation","U-Net and geometry")
        ]
        table(self.out/"figure_placement.csv",[{"proposed_number":n,"section":s,"theme":t} for n,s,t in placement],
              ["proposed_number","section","theme"])
        mapping=[
            ("01_direct_condition_test.png","fig04, fig05","Retain original condition test; new maps are not matched before/after predictions"),
            ("02_isolated_hill_effect_error.png","fig05","Retain original temporal error curves; add new speed-response maps"),
            ("03_terrain_induced_speed_gaussian.png","fig05","Retain original map; new signed difference is an independent case"),
            ("04_terrain_induced_speed_unseen.png","fig05","Retain original unseen-terrain set in supplement"),
            ("05_gaussian_cross_sections_h_hu_hv.png","S_E1_center_gaussian_transects","Both x and y transects; original retained"),
            ("06_gaussian_3d_bathymetry_cross_sections.png","fig02 and retained atlas","Original 3D view retained"),
            ("07_gaussian_3d_free_surface.png","retained_atlas/revised/radial","Retain common-scale 3D surfaces in supplement"),
            ("08_gaussian_3d_h_hu_hv_cross_sections.png","fig09 and retained atlas","Main-paper field maps; 3D original retained")
        ]
        table(self.out/"original_to_revised.csv",
              [{"original_filename":a,"proposed_destination":b,"note":c} for a,b,c in mapping],
              ["original_filename","proposed_destination","note"])
        required={"fig01","fig02","fig03","fig04","fig05","fig06a","fig06b","fig07","fig08","fig09","fig10a","fig10b","fig11a","fig11b","fig12"}
        complete=sum(all(k in self.main_parts for k in required if k.startswith(g)) for g in groups)
        status={"main_slots_with_available_components":len(groups),"complete_main_slots":complete,
                "missing_main_components":sorted(required-set(self.main_parts)),"main_components":len(self.main_parts),
                "supplementary_regenerated":len(self.supp),"missing":self.missing,
                "original_hash_status":{k:sum(r["status"]==k for r in self.old) for k in ["matched","missing","hash_mismatch"]},
                "note":"Provisional figures; no new training/inference. Missing source components are not fabricated."}
        (self.out/"summary.json").write_text(json.dumps(status,indent=2),encoding="utf-8")
        print(json.dumps(status,indent=2),flush=True)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--root",type=Path,default=Path("."))
    p.add_argument("--out",type=Path,default=Path("results/pof_revision/REV09B_publication_v1"))
    p.add_argument("--mode",choices=["smoke","main","all"],default="all")
    p.add_argument("--id",nargs="+",type=int,default=list(range(6)))
    p.add_argument("--times",nargs="+",type=float,default=[.26,.50,.74,1.])
    p.add_argument("--cases",nargs="+",choices=RADIAL,default=RADIAL)
    a=p.parse_args();a.times=sorted(set(a.times))
    if a.out.resolve()==(a.root/"results/pof_revision/REV09_figure_atlas_v1").resolve():
        p.error("Output must not overwrite REV09 atlas")
    if not a.times or any(t<0 or t>1 for t in a.times):p.error("Times must lie in [0,1]")
    v=Publication(a)
    tasks=[
        ("fig01","Conceptual PI-CFO training and inference. Physics terms are training objectives rather than exact constraints.",v.architecture_final),
        ("fig02","Bathymetry and initial free surface for independent Gaussian and ridge benchmarks. Flat companion cases have the corresponding free-surface inputs.",v.terrain_final),
        ("fig03","Matched checkpoint evaluation on six original ID and four independent radial cases: mean full-state and perturbation errors and mean absolute relative mass change. Mass change is not a flux-corrected conservation defect. Historical training protocols are not fully controlled.",v.matched_final),
        ("fig04","Original ID sample 00: reference, submitted PI-CFO and signed free-surface error. Common limits across all shown times.",lambda:v.temporal("id_00","eta")),
        ("fig05","Terrain-induced speed differences at the final time, using the flat companion of each nonflat case. Refined numerical reference restricted to 64².",v.counter_final),
        ("fig06a","Discrete well-balanced residual verification, separate from the learned vector field.",v.well_balanced),
        ("fig06b","Long-time Gaussian equilibrium history. The submitted trajectory is shown only while valid; equilibrium subtraction preserves the selected reference state.",v.equilibrium),
        ("fig07","Learned Jacobian-vector products versus the well-balanced discrete physical tangent for nonzero reference directions.",v.tangent),
        ("fig08","Analytical cell averages and planar-averaged numerical predictions at final time for smooth-wave and wet-bed dam-break benchmarks.",v.analytical_final),
        ("fig09","Independent Gaussian radial benchmark at final time. Refined 256² PyClaw restricted to 64², submitted prediction and signed errors.",v.radial_final),
        ("fig10a","Matched-step RK4 and SSPRK3 error and warm interval cost across seven original-CFO cases.",v.integrators_final),
        ("fig10b","Repeated warm-inference accuracy-cost and ensemble throughput. Different backends and precisions are used; startup and training costs excluded.",v.cost),
        ("fig11a","Target-resolution prediction and subcell-detail errors against refined PyClaw, comparing direct CFO with bilinear interpolation.",v.resolution_metrics),
        ("fig11b","Gaussian benchmark at target 128²: restricted 256² PyClaw, bilinear coarse prediction and direct fine prediction at final time.",lambda:v.fine_final(128)),
        ("fig12","Factorial ablation of the U-Net and geometry evaluation resolutions. Frozen parameters; four radial cases; no retraining.",v.branches_final),
    ]
    for slot,caption,fn in tasks:
        if a.mode=="smoke" and slot not in ("fig01","fig04","fig05","fig09","fig12"):continue
        v.task(slot,caption,fn)
    if a.mode=="all":
        for case in [f"id_{i:02d}" for i in a.id]+a.cases:
            for key,_,_,_ in VARS:
                v.task(f"S_{case}_{key}","",lambda case=case,key=key:v.temporal(case,key))
            v.task(f"S_{case}_transects","",lambda case=case:v.transects(case))
        for case in a.cases:
            for n in [128,256]:
                v.task(f"S_{case}_fine{n}","",lambda case=case,n=n:v.fine_final(n,False,case))
            v.task(f"S_{case}_canonical128","",lambda case=case:v.fine_final(128,True,case))
        v.task("preserve_atlas","",v.preserve)
    v.finish_final()
if __name__=="__main__":main()
