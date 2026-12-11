#!/usr/bin/env python3
"""REV09X1-4: postprocess saved REV03DE fields, no model inference.
NumPy + Matplotlib only. Run from repo root or use --input.
"""
import argparse, csv, hashlib, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CASES={"D1_center_flat":(0.,0.),"D2_shift_flat":(-.45,.35),
       "E1_center_gaussian":(0.,0.),"E2_shift_ridge":(-.45,.35)}
METHODS=["pyclaw_n256","pyclaw_n128","pyclaw_n64","original","fixed_eta1p5"]
LABELS=["PyClaw 256² restricted","PyClaw 128² restricted","PyClaw 64²","Submitted PI-CFO","Fixed equilibrium"]
STYLES=[("k","-"),("#888888",":"),("#009E73","-."),("#0072B2","--"),("#D55E00","-")]
EXPECTED="f210ce52d4f0ad924078ac8e05581acc977683e2454e68de7db049baba864213"
R=np.round(np.arange(.08,1.881,.02),8)
TH=np.arange(128)*2*np.pi/128
INNER=.6
SIGN_TOL=.005
G=1.
plt.rcParams.update({"font.size":9,"axes.titlesize":9,"legend.fontsize":7,"pdf.fonttype":42,"savefig.dpi":300})

def sha(p):
    with open(p,"rb") as f:
        h=hashlib.sha256()
        for chunk in iter(lambda:f.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def dump(p,obj): p.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n")
def csvout(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with p.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def rms(a):return float(np.sqrt(np.mean(np.asarray(a)**2)))
def vrms(a):return float(np.sqrt(np.mean(np.sum(a*a,axis=-1))))
def ratio(a,b):return float(a/b) if b>1e-12 else None
def polar(f,x,y,center):
    """Bilinearly sample cell-centred fields (T,nx,ny,C), no extrapolation."""
    xx=center[0]+R[:,None]*np.cos(TH);yy=center[1]+R[:,None]*np.sin(TH)
    ii=(xx-x[0])/(x[1]-x[0]);jj=(yy-y[0])/(y[1]-y[0])
    i=np.floor(ii).astype(int);j=np.floor(jj).astype(int);a=ii-i;b=jj-j
    if min(i.min(),j.min())<0 or i.max()>=len(x)-1 or j.max()>=len(y)-1:
        raise ValueError("Polar sampling outside cell-centre grid")
    return sum(w[None,...,None]*f[:,i+di,j+dj] for w,di,dj in
               [((1-a)*(1-b),0,0),(a*(1-b),1,0),((1-a)*b,0,1),(a*b,1,1)])
def decompose(u,cos,sin):
    return u[...,0]*cos+u[...,1]*sin,-u[...,0]*sin+u[...,1]*cos
def spatial(q,b,dx,dy):
    """Interior SWE residual spatial part, REV01-type balanced pressure/source.
    Advective flux and mass use central differences. NOT a shock-capturing solver.
    """
    h,m,n=np.moveaxis(q,-1,0)
    eta=h+b
    fx=np.stack([m,m*m/h,m*n/h],axis=-1)
    fy=np.stack([n,m*n/h,n*n/h],axis=-1)
    s=(fx[:,2:,1:-1]-fx[:,:-2,1:-1])/(2*dx)+(fy[:,1:-1,2:]-fy[:,1:-1,:-2])/(2*dy)
    s[...,1]+=G*.5*(h[:,2:,1:-1]+h[:,:-2,1:-1])*(eta[:,2:,1:-1]-eta[:,:-2,1:-1])/(2*dx)
    s[...,2]+=G*.5*(h[:,1:-1,2:]+h[:,1:-1,:-2])*(eta[:,1:-1,2:]-eta[:,1:-1,:-2])/(2*dy)
    return s
def residual(q,b,t,dx,dy,stride=1):
    idx=np.arange(stride,len(t)-stride)
    # uniform time grid validated at load
    qt=(q[idx+stride,1:-1,1:-1]-q[idx-stride,1:-1,1:-1])/(t[idx+stride]-t[idx-stride])[:,None,None,None]
    return idx,qt+spatial(q[idx],b,dx,dy)
def peak(a,mask,tol=1e-6):
    # A sampled maximum, not necessarily a unique front. Report edge hits.
    ids=np.flatnonzero(mask);j=ids[np.argmax(a[ids])]
    if a[j]<=tol:return None,float(a[j]),"weak"
    edge=j==ids[0] or j==ids[-1]
    return float(R[j]),float(a[j]),"edge" if edge else "interior"
def reversal(u):
    # First negative-to-positive zero crossing after inner trough; require
    # inward and outward speeds beyond fixed threshold somewhere in ranges.
    ids=np.flatnonzero(R<=INNER);i=ids[np.argmin(u[ids])]
    if u[i]>=-SIGN_TOL:return None
    for j in range(i,len(R)-1):
        if u[j]<=0<u[j+1] and np.max(u[j+1:])>SIGN_TOL:
            return float(R[j]-u[j]*(R[j+1]-R[j])/(u[j+1]-u[j]))
    return None
def vecmetrics(u,v,mask):
    a=u[mask];b=v[mask]
    return {"velocity_rms":vrms(a),"velocity_error_rms":vrms(a-b),
            "velocity_rel_l2":ratio(np.linalg.norm(a-b),np.linalg.norm(b)),
            "velocity_cosine":ratio(np.sum(a*b),np.linalg.norm(a)*np.linalg.norm(b))}
def selftest():
    x=-2.5+(np.arange(64)+.5)*5/64;X,Y=np.meshgrid(x,x,indexing="ij")
    b=.2*np.exp(-X*X-Y*Y);t=np.arange(11)*.02
    q=np.zeros((len(t),64,64,3));q[...,0]=1.5-b
    _,rr=residual(q,b,t,5/64,5/64)
    wb=float(np.max(abs(rr)))
    u=np.stack([X-.1,Y+.2],-1)[None]
    pol=polar(u,x,x,(.1,-.2))
    ur,ut=decompose(pol,np.cos(TH),np.sin(TH))
    radial=float(np.max(abs(ur-R[None,:,None])));tang=float(np.max(abs(ut)))
    q[...,0]=1.5+t[:,None,None]
    _,rr=residual(q,np.zeros_like(b),t,5/64,5/64)
    temporal=float(np.max(abs(rr[...,0]-1)))
    assert max(wb,radial,tang,temporal)<1e-11
    assert abs(reversal(R-.4)-.4)<1e-12
    return dict(pass_check=True,lake_at_rest_max=wb,radial_error=radial,tangential_error=tang,time_derivative_error=temporal)
def save(fig,folder,name):
    fig.savefig(folder/(name+".png"),dpi=300)
    fig.savefig(folder/(name+".pdf"))
    plt.close(fig)
def line(ax,t,v,k,**kw):
    c,ls=STYLES[k];ax.plot(t,np.array([np.nan if a is None else a for a in v],float),color=c,ls=ls,lw=1.3,label=LABELS[k],**kw)
def plotcase(folder,t,x,y,profiles,hist,regions,rrs,indices,vels,center):
    fig,axs=plt.subplots(2,2,figsize=(7.1,5),layout="constrained")
    for k,m in enumerate(METHODS):
        h=hist[m]
        for a,key in zip(axs.ravel(),["eta_peak_radius","momentum_peak_radius","inner_radial_min","reversal_radius"]):
            # Edge hits not reliable interior peak estimates; omit from radius curves.
            val=[r[key] if not (key in ("eta_peak_radius","momentum_peak_radius") and r[key.replace("_radius","_status")]!="interior") else None for r in h]
            line(a,t,val,k)
    for a,yl in zip(axs.ravel(),["Outer surface peak radius","Outer momentum peak radius","Inner minimum radial velocity","Inward→outward zero crossing radius"]):
        a.set(xlabel="Time",ylabel=yl);a.grid(alpha=.2)
    axs[1,0].axhline(0,color="grey",lw=.6);axs[0,0].legend()
    save(fig,folder,"01_propagation_history")
    fig,axs=plt.subplots(2,2,figsize=(7.1,5),layout="constrained")
    for k,m in enumerate(METHODS):
        for a,key in zip(axs.ravel(),["eta","ur","mr","ut_rms"]):
            line(a,R,profiles[m][key][-1],k)
    for a,yl in zip(axs.ravel(),["Free-surface elevation","Signed radial velocity","Signed radial momentum","Tangential velocity RMS"]):
        a.set(xlabel="Radius",ylabel=yl);a.axvline(INNER,color="grey",lw=.7,ls=":");a.grid(alpha=.2)
    axs[0,1].axhline(0,color="grey",lw=.7);axs[0,0].legend()
    save(fig,folder,"02_final_radial_profiles")
    # Radial velocity spacetime diagram, signed common range across all methods.
    sel=["pyclaw_n256","pyclaw_n64","original","fixed_eta1p5"]
    lim=max(np.max(abs(profiles[m]["ur"])) for m in sel)
    fig,axs=plt.subplots(2,2,figsize=(7.1,5),layout="constrained")
    for a,m in zip(axs.ravel(),sel):
        im=a.pcolormesh(R,t,profiles[m]["ur"],shading="auto",cmap="RdBu_r",vmin=-lim,vmax=lim)
        a.axvline(INNER,color="k",lw=.6,ls=":");a.set(xlabel="Radius",ylabel="Time",title=LABELS[METHODS.index(m)])
    fig.colorbar(im,ax=axs.ravel().tolist(),label="Radial velocity")
    save(fig,folder,"03_radial_velocity_spacetime")
    # Directional disagreement in Cartesian cells, with low-reference-speed mask.
    X,Y=np.meshgrid(x,y,indexing="ij")
    radius=np.hypot(X-center[0],Y-center[1]);co=np.divide(X-center[0],radius,out=np.zeros_like(radius),where=radius>1e-12);si=np.divide(Y-center[1],radius,out=np.zeros_like(radius),where=radius>1e-12)
    ref=vels["pyclaw_n256"][-1];uv={m:decompose(vels[m][-1],co,si) for m in sel}
    lm=max(np.max(abs(uv[m][j])) for m in sel for j in (0,1))
    fig,axs=plt.subplots(3,3,figsize=(7.1,7),layout="constrained")
    for i,m in enumerate(["pyclaw_n64","original","fixed_eta1p5"]):
        a=vels[m][-1];sp=np.linalg.norm(a,axis=-1);sr=np.linalg.norm(ref,axis=-1)
        cos=np.divide(np.sum(a*ref,axis=-1),sp*sr,out=np.full_like(sp,np.nan),where=(sp>SIGN_TOL)&(sr>SIGN_TOL))
        cos=np.clip(cos,-1,1)
        for j,v in enumerate([uv[m][0]-uv["pyclaw_n256"][0],uv[m][1]-uv["pyclaw_n256"][1],cos]):
            ax=axs[i,j];im=ax.pcolormesh(x,y,v.T,shading="nearest",cmap="RdBu_r" if j<2 else "RdYlGn",vmin=-2*lm if j<2 else -1,vmax=2*lm if j<2 else 1)
            ax.add_patch(plt.Circle(center,INNER,fill=False,edgecolor="black",linestyle=":",lw=.8));ax.set_aspect("equal")
            if j==0:ax.set_ylabel(LABELS[METHODS.index(m)]+"\ny")
            if i==0:ax.set_title(["Radial velocity error","Tangential velocity error","Direction cosine"][j])
            if i==2:ax.set_xlabel("x")
            if j==2:ic=im
            else:ie=im
    fig.colorbar(ie,ax=axs[:,:2].ravel().tolist(),location="bottom",label="Signed velocity error",shrink=.8)
    fig.colorbar(ic,ax=axs[:,2].tolist(),location="bottom",label="Cosine",shrink=.9)
    save(fig,folder,"04_directional_error_maps")
    # residual maps at latest centred derivative time, not t=1.
    k=-1;tt=t[indices[k]];xx=x[1:-1];yy=y[1:-1]
    fig,axs=plt.subplots(3,3,figsize=(7.1,7),layout="constrained")
    sel=["pyclaw_n256","pyclaw_n64","original","fixed_eta1p5"]
    # Separate matched plots for reference and both neural variants
    sel=["pyclaw_n256","original","fixed_eta1p5"]
    lims=[max(np.max(abs(rrs[m][k,...,j])) for m in sel) for j in range(3)]
    for j in range(3):
        for i,m in enumerate(sel):
            a=axs[i,j];im=a.pcolormesh(xx,yy,rrs[m][k,...,j].T,shading="nearest",cmap="RdBu_r",vmin=-max(lims[j],1e-12),vmax=max(lims[j],1e-12))
            a.set_aspect("equal");a.add_patch(plt.Circle(center,INNER,fill=False,edgecolor="black",linestyle=":",lw=.8))
            if i==0:a.set_title(["Mass residual","x-momentum residual","y-momentum residual"][j])
            if j==0:a.set_ylabel(LABELS[METHODS.index(m)]+"\ny")
            if i==2:a.set_xlabel("x")
        fig.colorbar(im,ax=axs[:,j].tolist(),location="bottom",shrink=.9)
    fig.suptitle(f"Snapshot PDE residual, t={tt:.2f} (interior centred diagnostic)")
    save(fig,folder,"05_local_residual_maps")
    fig,axs=plt.subplots(2,2,figsize=(7.1,5),layout="constrained")
    ir=np.hypot(xx[:,None]-center[0],yy[None,:]-center[1])<=INNER
    for k,m in enumerate(METHODS):
        z=rrs[m]
        for ax,vals in zip(axs.ravel(),[np.sqrt(np.mean(z[...,0]**2,axis=(1,2))),np.sqrt(np.mean(np.sum(z[...,1:]**2,axis=-1),axis=(1,2))),np.sqrt(np.mean(z[:,ir,0]**2,axis=1)),np.sqrt(np.mean(np.sum(z[:,ir,1:]**2,axis=-1),axis=1))]):
            line(ax,t[indices],vals,k)
    for a,yl in zip(axs.ravel(),["Interior mass residual RMS","Interior momentum residual RMS","Inner mass residual RMS","Inner momentum residual RMS"]):
        a.set(xlabel="Time",ylabel=yl);a.grid(alpha=.2)
    axs[0,0].legend()
    save(fig,folder,"06_residual_history")

def run_case(case,args,config):
    path=args.input/case/"fields.npz";center=CASES[case]
    with np.load(path,allow_pickle=False) as d:
        t,x,y,b,q0=[d[k].astype(float) for k in ("time","x","y","bathymetry","initial")]
        fields={m:d[m].astype(float) for m in METHODS}
        for m in ("original","fixed_eta1p5"):
            if not np.array_equal(t,d[m+"_time"]):raise ValueError("Neural time mismatch")
    if len(t)!=51 or not np.allclose(t,np.linspace(0,1,51),atol=1e-8,rtol=0) or x.shape!=(64,) or y.shape!=(64,):raise ValueError("Expected full REV03DE grid")
    if not all(np.allclose(a,-2.5+(np.arange(64)+.5)*5/64,atol=1e-8,rtol=0) for a in (x,y)):raise ValueError("Grid mismatch")
    if b.shape!=(64,64) or not np.isfinite(b).all():raise ValueError("Bed mismatch")
    for m,q in fields.items():
        if q.shape!=(51,64,64,3) or not np.isfinite(q).all() or np.min(q[...,0])<=0 or not np.allclose(q[0],q0,atol=1e-7,rtol=0):
            raise ValueError("Invalid trajectory "+m)
    # Independently confirm reference arrays against source archive if provided.
    rp=args.references/case/"reference.npz"
    checked=False
    if rp.is_file():
        if sha(rp)!=config["reference_hashes"][case]:raise ValueError("Reference SHA mismatch")
        with np.load(rp,allow_pickle=False) as d:
            for k,v in [("time",t),("x",x),("y",y),("bathymetry",b),("initial",q0)]+[(m,fields[m]) for m in METHODS[:3]]:
                if not np.array_equal(d[k],v):raise ValueError("Reference array mismatch: "+k)
        checked=True
    folder=args.out/case;folder.mkdir(parents=True,exist_ok=True)
    xx,yy=np.meshgrid(x,y,indexing="ij");rad=np.hypot(xx-center[0],yy-center[1])
    co=np.divide(xx-center[0],rad,out=np.zeros_like(rad),where=rad>1e-12)
    si=np.divide(yy-center[1],rad,out=np.zeros_like(rad),where=rad>1e-12)
    inner=(rad<=INNER)&(rad>1e-12);whole=rad>1e-12
    vel={m:q[...,1:]/q[...,0,None] for m,q in fields.items()}
    ref=vel["pyclaw_n256"];refur,_=decompose(ref,co,si)
    profiles={};hist={};rows=[];regions=[];resrows=[];rrs={};cadence=[]
    for m,q in fields.items():
        # Match prior radial diagnostic: interpolate conserved variables then divide.
        pq=polar(q,x,y,center);pb=polar(b[None,...,None],x,y,center)[0,...,0]
        pmr,pmt=decompose(pq[...,1:],np.cos(TH),np.sin(TH))
        ur,ut=pmr/pq[...,0],pmt/pq[...,0]
        prof={"eta":(pq[...,0]+pb).mean(2),"mr":pmr.mean(2),"ur":ur.mean(2),"ut_rms":np.sqrt(np.mean(ut**2,axis=2))}
        profiles[m]=prof;hist[m]=[]
        cru,ctu=decompose(vel[m],co,si)
        for i,ti in enumerate(t):
            # report peak over full prior polar radius range separately from
            # outer ring peak (r>=0.6). t=0 plateau is not a tracked wave peak.
            er,ev,es=peak(prof["eta"][i]-1.5,R>=INNER)
            mr,mv,ms=peak(prof["mr"][i],R>=INNER)
            if i==0:er=mr=None;es=ms="initial"
            ids=np.flatnonzero(R<=INNER);j=ids[np.argmin(prof["ur"][i,ids])]
            row=dict(case=case,method=m,time=float(ti),eta_peak_radius=er,eta_peak_elevation=ev+1.5,eta_peak_status=es,momentum_peak_radius=mr,momentum_peak=mv,momentum_peak_status=ms,
                     inner_radial_min=float(prof["ur"][i,j]),inner_min_radius=float(R[j]),reversal_radius=reversal(prof["ur"][i]))
            hist[m].append(row);rows.append(row)
            for reg,mask in (("inner",inner),("whole",whole)):
                vm=vecmetrics(vel[m][i],ref[i],mask)
                active=mask&(abs(refur[i])>SIGN_TOL)
                inward=mask&(refur[i]<-SIGN_TOL)
                # Sign mismatch counts near-zero predicted radial speed as missed, not opposite.
                opposite=active&(cru[i]*refur[i]<0)&(abs(cru[i])>SIGN_TOL)
                missed=inward&(cru[i]>=-SIGN_TOL)
                regions.append(dict(case=case,method=m,time=float(ti),region=reg,**vm,
                     tangential_rms=rms(ctu[i][mask]),radial_velocity_error_rms=rms((cru[i]-refur[i])[mask]),
                     reference_active_cells=int(active.sum()),opposite_sign_fraction=ratio(opposite.sum(),active.sum()),
                     reference_inward_cells=int(inward.sum()),missed_inward_fraction=ratio(missed.sum(),inward.sum())))
        idx,z=residual(q,b,t,5/64,5/64);idx2,z2=residual(q,b,t,5/64,5/64,2)
        rrs[m]=z
        # Compare centred time differences using +/- one and two snapshot intervals.
        for reg,mask in (("interior",np.ones((62,62),bool)),("inner",inner[1:-1,1:-1])):
            for j in range(3):
                aa=z[1:-1,...,j][:,mask];bb=z2[...,j][:,mask]
                cadence.append(dict(case=case,method=m,region=reg,channel=["h","hu","hv"][j],rms_dt002=rms(aa),rms_dt004=rms(bb),difference_rms=rms(aa-bb)))
    for m,z in rrs.items():
        refz=rrs["pyclaw_n256"]
        for j,i in enumerate(idx):
            for reg,mask in (("interior",np.ones((62,62),bool)),("inner",inner[1:-1,1:-1])):
                zz=z[j][mask];rz=refz[j][mask]
                resrows.append(dict(case=case,method=m,time=float(t[i]),region=reg,mass_rms=rms(zz[:,0]),momentum_rms=vrms(zz[:,1:]),mass_difference_rms=rms(zz[:,0]-rz[:,0]),momentum_difference_rms=vrms(zz[:,1:]-rz[:,1:])))
    # Signed radius errors relative to same-time reference only when both maxima interior.
    for row in rows:
        i=int(round(row["time"]/.02));r=hist["pyclaw_n256"][i]
        for key in ("eta_peak","momentum_peak"):
            row[key+"_radius_error"]=float(row[key+"_radius"]-r[key+"_radius"]) if row[key+"_status"]==r[key+"_status"]=="interior" else None
    csvout(folder/"peak_history.csv",rows);csvout(folder/"regional_velocity.csv",regions)
    csvout(folder/"residual_history.csv",resrows);csvout(folder/"residual_cadence.csv",cadence)
    np.savez_compressed(folder/"diagnostic_fields.npz",time=t,radius=R,theta=TH,x=x,y=y,bathymetry=b,residual_time=t[idx],
         **{f"{m}_{k}":v for m,pr in profiles.items() for k,v in pr.items()},**{f"{m}_residual":v for m,v in rrs.items()})
    plotcase(folder,t,x,y,profiles,hist,regions,rrs,idx,vel,center)
    finals=[r|{k:v for k,v in next(z for z in regions if z["method"]==r["method"] and z["region"]=="inner" and z["time"]==r["time"]).items() if k not in ("case","method","time","region")} for r in rows if r["time"]==t[-1]]
    print(case, "completed",flush=True)
    return finals,dict(case=case,fields_sha256=sha(path),reference_verified=checked),rows,regions,resrows,cadence

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["self-test","diagnose"],default="diagnose")
    p.add_argument("--input",type=Path,default=Path("results/pof_revision/REV03DE_MPS_full_v1"))
    p.add_argument("--references",type=Path,default=Path("results/pof_revision/REV03DE_reference_full_v1"))
    p.add_argument("--cases",nargs="+",choices=list(CASES),default=list(CASES))
    p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):p.error("Use a new empty output folder")
    a.out.mkdir(parents=True,exist_ok=True);dump(a.out/"self_test.json",selftest())
    if a.mode=="self-test":return
    conf=json.loads((a.input/"configuration.json").read_text())
    if conf["checkpoint_sha256"]!=EXPECTED:raise ValueError("Unexpected recorded checkpoint fingerprint")
    finals=[];audit=[];history=[];regions=[];res=[];cad=[]
    for case in a.cases:
        f,au,h,v,r,c=run_case(case,a,conf);finals+=f;audit.append(au);history+=h;regions+=v;res+=r;cad+=c
    for name,data in [("final_metrics.csv",finals),("all_peak_history.csv",history),("all_regional_velocity.csv",regions),("all_residual_history.csv",res),("all_residual_cadence.csv",cad)]:csvout(a.out/name,data)
    dump(a.out/"summary.json",dict(status="completed",cases=a.cases,methods=METHODS,checkpoint_sha256=conf["checkpoint_sha256"],audit=audit,
         polar_radius_range=[float(R[0]),float(R[-1])],outer_peak_range=[INNER,float(R[-1])],inner_radius=INNER,sign_threshold=SIGN_TOL,
         notes=["Reference is restricted PyClaw 256², not exact.","Peak location is sampled maximum, not shock front; edge/initial/weak peaks omitted from radius curves.","Inward and outward signs measured relative to initial disturbance centre; nonflat tangential flow may be physical.",
                "Residual uses saved snapshots, centered time difference and balanced centered spatial discretization on wet interior. Nonzero reference residual expected near fronts and at finite resolution. Not training residual, exact conservation defect, or causal diagnosis.",
                "Cadence comparison uses same times and wider centered time stencil, not independent temporal refinement.",
                "No checkpoint restore, model modifications, or new simulations. Checkpoint hash from prior run metadata."]))
if __name__=="__main__":main()
