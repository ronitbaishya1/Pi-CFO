#!/usr/bin/env python3
"""REV09X6C: frozen branch ablation, nested closure identity, refined-reference
ridge and prior-centred transfer. Reuses X6B/X6A/X5 without modifying them.
All predictive integrations are autonomous; fine fields are scoring only.
"""
from pathlib import Path
import argparse, json, shutil
import numpy as np
import rev09x6b_closure_learning_v1 as b
a6=b.a6; fv=b.fv; d=b.d
VERSION="X6C_v1"
def save(root,rows,name="metrics.csv"):
    root.mkdir(parents=True,exist_ok=True)
    if rows:d.csvout(root/name,rows)
def select(m,a):
    return [s for s in m["cases"] if s["split"] in a.splits and (not a.ids or s["case"] in a.ids)]
def check_case(root,s):
    m=b.check_manifest(root)
    if s not in m["cases"]:raise ValueError("physical case mismatch")
    return b.readcase(root,s)
def audited_native(root,s):
    p=root/s["case"]/"native.npz";meta=json.loads((p.parent/"audit.json").read_text())
    if b.digest(p)!=meta["native_sha256"]:raise ValueError("native hash mismatch")
    return b.load(p)
def branch(w,kind):
    return {k:(v.copy() if kind=="full" or (kind=="flux" and k=="face") or (kind=="source" and k=="source") else np.zeros_like(v)) for k,v in w.items()}
def nested(q,bed,m,n):
    qm=a6.restrict(q,m);bm=a6.restrict(bed[...,None],m)[...,0]
    direct=b.gauge(q,bed,n);upper=b.gauge(q,bed,m);lower=b.gauge(qm,bm,n)
    errors={}
    for k in ("closure","source","flux_x","flux_y"):
        r=(a6.face_restrict(upper[k],n,0 if k=="flux_x" else 1) if k.startswith("flux") else a6.restrict(upper[k],n))
        comp=r+lower[k]
        errors[k+"_identity_max"]=float(abs(direct[k]-comp).max())
    errors["eta_star_spread"]=float(np.ptp([direct["eta_star"],upper["eta_star"],lower["eta_star"]]))
    # Also verify ungauged flux/source composition independently.
    raw=[a6.closure(q,bed,n),a6.closure(q,bed,m),a6.closure(qm,bm,n)]
    for k in ("closure","delta_source","delta_fx","delta_fy"):
        r=(a6.face_restrict(raw[1][k],n,0 if k=="delta_fx" else 1) if k in ("delta_fx","delta_fy") else a6.restrict(raw[1][k],n))
        errors["raw_"+k+"_identity_max"]=float(abs(raw[0][k]-r-raw[2][k]).max())
    if max(errors.values())>1e-10:raise ValueError("nested closure identity failed "+str(errors))
    return direct,lower,errors
def selftest(a):
    N,m,n=32,16,8;x=-2.5+(np.arange(N)+.5)*5/N;X,Y=np.meshgrid(x,x,indexing="ij")
    beds=[np.zeros_like(X),.2*np.exp(-X*X-Y*Y),.23*np.exp(-((X+Y)/.5)**2),.2*(X>0)]
    rows=[]
    for i,bed in enumerate(beds):
        for eta in (1.,1.5,2.):
            q=b.eq(bed,eta);_,_,er=nested(q,bed,m,n);rows.append(dict(bed=i,eta=eta,state="equilibrium",**er))
        q=b.eq(bed,1.5);q[...,0]+=.1*np.sin(X);q[...,1]=.05*np.cos(Y);q[...,2]=.03*np.sin(X)
        _,_,er=nested(q,bed,m,n);rows.append(dict(bed=i,eta=1.5,state="moving",**er))
        for model in b.MODELS:
            w=b.weights_zero(n,model,np.random.default_rng(11));qc=a6.restrict(q,n);bc=a6.restrict(bed[...,None],n)[...,0]
            c,*_=b.predict(qc,bc,w,model);cf,*_=b.predict(qc,bc,branch(w,"flux"),model);cs,*_=b.predict(qc,bc,branch(w,"source"),model)
            assert np.max(abs(c-cf-cs))<1e-12
            for k in ("flux","source","full"):
                assert np.max(abs(b.predict(b.eq(bc,1.5),bc,branch(w,k),model)[0]))==0
    # Prior-centred ridge: identity with direct at zero prior, residual solution equivalence.
    rng=np.random.default_rng(12);X=rng.normal(size=(100,7));Y=rng.normal(size=(100,3));W=rng.normal(size=(7,3))
    G={"face":X.T@X};B={"face":X.T@Y};cnt={"face":len(X)}
    direct=b.solve(G,B,cnt,1e-3)["face"];z=prior_solve(G,B,cnt,1e-3,{"face":W})["face"]
    zz=prior_solve(G,B,cnt,1e-3,{"face":np.zeros_like(W)})["face"]
    assert np.max(abs(direct-zz))<1e-12
    assert np.max(abs(z-W-b.solve(G,{"face":X.T@(Y-X@W)},cnt,1e-3)["face"]))<1e-12
    save(a.out,rows,"identity_checks.csv")
    b.write(a.out/"self_test.json",dict(pass_check=True,identity_checks=len(rows),max_identity=max(max(v for k,v in row.items() if k.endswith("_max") or k=="eta_star_spread") for row in rows),branch_additivity=True,prior_ridge=True))
def hierarchy(a):
    lo=b.check_manifest(a.data);hi=b.check_manifest(a.other)
    n=hi["coarse"];m=lo["fine"];N=hi["fine"]
    if lo["coarse"]!=n or not n<m<N or m%n or N%m or lo["time"]!=hi["time"]:raise ValueError("incompatible nested scales")
    rows=[];summ=[]
    for s in select(hi,a):
        z=check_case(a.data,s);h=check_case(a.other,s);v=audited_native(a.other,s)
        if not np.array_equal(v["time"],h["time"]):raise ValueError("native time mismatch")
        errs=[];e1=np.zeros(3);e2=np.zeros(3);den=np.zeros(3)
        for i in range(0,len(v["time"]),a.stride):
            direct,lower,er=nested(v["prediction"][i],v["bathymetry"],m,n)
            if np.max(abs(direct["closure"]-h["closure"][i]))>1e-10:raise ValueError("stored closure mismatch")
            if np.max(abs(direct["reference"]-h["reference"][i]))>1e-12:raise ValueError("stored state mismatch")
            rr=direct["closure"];inc=rr-lower["closure"]
            e1+=np.sum((z["closure"][i]-rr)**2,axis=(0,1));e2+=np.sum(inc**2,axis=(0,1));den+=np.sum(rr**2,axis=(0,1))
            row=dict(case=s["case"],time=float(v["time"][i]),**er);errs.append(row);rows.append(row)
        for j,ch in enumerate(("h","hu","hv")):
            summ.append(dict(case=s["case"],channel=ch,independent_discrepancy=d.ratio(float(np.sqrt(e1[j])),float(np.sqrt(den[j]))),matched_scale_increment_ratio=d.ratio(float(np.sqrt(e2[j])),float(np.sqrt(den[j]))),max_identity=max(max(v for k,v in row.items() if k.endswith("_max")) for row in errs)))
        save(a.out,rows,"identity_history.csv");save(a.out,summ,"scale_summary.csv")
        print("HIERARCHY",s["case"],flush=True)
    if not rows:raise ValueError("no selected cases")
    b.write(a.out/"summary.json",dict(status="completed",cases=len(set(x["case"] for x in rows)),sampled_states=len(rows),max_identity=max(x["max_identity"] for x in summ),rows=summ))
def ablate(a):
    m,f,w=b.fitted(a);rows=[]
    for s in select(m,a):
        z=check_case(a.data,s);r=z["reference"];bed=z["bathymetry"];ts=z["time"]
        if f["data_case_hashes"][s["case"]]!=b.digest(a.data/s["case"]/"targets.npz"):raise ValueError("fitted dataset changed")
        folder=a.out/s["case"];folder.mkdir(parents=True,exist_ok=True);preds={}
        for model in ("baseline",*b.MODELS):
            for k in (("full",) if model=="baseline" else ("flux","source","full")):
                label=model if model=="baseline" else model+"_"+k
                try:
                    if model=="baseline":q,st,hist=fv.integrate(r[0],bed,ts,"hll2")
                    else:q,st,hist=b.evolve(r[0],bed,ts,branch(w[model],k),model)
                    if st["relative_mass_defect"]>1e-10:raise ValueError("mass audit failed")
                    row=dict(case=s["case"],split=s["split"],terrain=s["terrain"],model=label,status="completed",**st,**b.measure(q,r,bed,s,ts))
                    preds[label]=q;save(folder,hist,label+"_mass.csv")
                except (FloatingPointError,RuntimeError) as e:row=dict(case=s["case"],split=s["split"],terrain=s["terrain"],model=label,status="failed",reason=str(e))
                rows.append(row);save(a.out,rows,"rollout_metrics.csv");print("ABLATE",s["case"],label,row["status"],flush=True)
        np.savez_compressed(folder/"fields.npz",time=ts,bathymetry=bed,reference=r,**preds)
        if not a.no_plots:b.plots(folder,z,preds,s,"Restricted HLL2 "+str(m["fine"]))
    if not rows:raise ValueError("no cases selected")
    b.write(a.out/"summary.json",dict(attempted=len(rows),completed=sum(x["status"]=="completed" for x in rows),fit_sha256=b.digest(a.fit/"fit.json"),rows=rows))
def equilibrium(a):
    m,f,w=b.fitted(a);rows=[];ts=np.arange(round(a.tfinal/.1)+1)*.1
    if not np.isclose(ts[-1],a.tfinal):raise ValueError("tfinal multiple of .1")
    for terrain in b.NAMES:
        s=next((s for s in m["cases"] if s["terrain"]==terrain),None)
        if s is None:continue
        bed,_=b.initial(s,m["coarse"])
        for eta in (1.,1.5,2.):
            q0=b.eq(bed,eta);model="nonlinear";ww=w[model]
            c,*_=b.predict(q0,bed,ww,model)
            if abs(c).max()!=0:raise ValueError("nonzero equilibrium correction")
            q,st,hist=b.evolve(q0,bed,ts,ww,model);drift=float(abs(q-q0).max())
            row=dict(terrain=terrain,eta=eta,tfinal=a.tfinal,drift=drift,**st);rows.append(row)
            save(a.out,rows);save(a.out,hist,f"{terrain}_{eta}_mass.csv")
            if drift>1e-10 or st["relative_mass_defect"]>1e-10:raise ValueError("long-time equilibrium failed")
            print("EQ",terrain,eta,drift,flush=True)
    b.write(a.out/"summary.json",dict(completed=len(rows),rows=rows))
def extend(a):
    # Reuse verified 256 subset in a NEW complete manifest; original is unchanged.
    lo=b.check_manifest(a.data);hi=b.check_manifest(a.other)
    if lo["coarse"]!=hi["coarse"] or hi["fine"]!=2*lo["fine"] or lo["time"]!=hi["time"] or lo["pilot"]!=hi["pilot"]:raise ValueError("incompatible dataset")
    expected=b.specs(lo["pilot"])
    if lo["cases"]!=expected or any(s not in expected for s in hi["cases"]):raise ValueError("unexpected case manifest")
    if a.out.resolve() in (a.data.resolve(),a.other.resolve()):raise ValueError("use new output")
    a.out.mkdir(parents=True,exist_ok=True)
    config={**hi,"cases":expected}
    if (a.out/"manifest.json").exists() and b.manifest(a.out)!=config:raise ValueError("output manifest mismatch")
    b.write(a.out/"manifest.json",config)
    for s in hi["cases"]:
        b.readcase(a.other,s);audited_native(a.other,s)
        dest=a.out/s["case"]
        if not dest.exists():shutil.copytree(a.other/s["case"],dest)
        else:b.readcase(a.out,s);audited_native(a.out,s)
    a.coarse=lo["coarse"];a.fine=hi["fine"];a.tfinal=lo["time"][-1];a.pilot=lo["pilot"];a.ids=None
    b.dataset(a)
def prior_solve(G,B,num,lam,prior):
    residual={k:B[k]-G[k]@prior[k] for k in G}
    delta=b.solve(G,residual,num,lam)
    return {k:prior[k]+delta[k] for k in G}
def fit(a):
    hi=b.check_manifest(a.data);lo,oldfit,oldw=b.fitted(argparse.Namespace(data=a.other,fit=a.fit))
    if hi["cases"]!=lo["cases"] or hi["coarse"]!=lo["coarse"] or hi["fine"]!=2*lo["fine"] or hi["time"]!=lo["time"]:raise ValueError("matched complete datasets required")
    train=[s for s in hi["cases"] if s["split"]=="train"];val=[s for s in hi["cases"] if s["split"]=="val"]
    if not train or not val:raise ValueError("missing train/val")
    model="nonlinear";prior=oldw[model];G,B,num=b.fit_gram(a.data,train,model,a)
    a.out.mkdir(parents=True,exist_ok=True);rows=[];selected={}
    for name in ("original128","direct256","transfer256"):
        cand=[]
        for lam in ((0.,) if name=="original128" else b.LAM):
            w=prior if name=="original128" else b.solve(G,B,num,lam) if name=="direct256" else prior_solve(G,B,num,lam,prior)
            scores=[]
            for s in val:
                met=b.offline(b.readcase(a.data,s),w,model,a.stride);scores.append(met["balanced_closure_mse"])
                rows.append(dict(model=name,lambda_ridge=lam,case=s["case"],**met))
            cand.append((float(np.mean(scores)),lam,w))
        score,lam,w=min(cand,key=lambda x:x[0]);p=a.out/(name+".npz");np.savez(p,**w)
        selected[name]=dict(lambda_ridge=lam,val_objective=score,weights_sha256=b.digest(p))
        print("FIT",name,lam,score,flush=True)
    save(a.out,rows,"validation_sweep.csv")
    b.write(a.out/"fit.json",dict(version=VERSION,training_manifest_sha256=b.digest(a.data/"manifest.json"),original_fit_sha256=b.digest(a.fit/"fit.json"),coarse=hi["coarse"],fine=hi["fine"],time=hi["time"],selected=selected,training_ids=[s["case"] for s in train],validation_ids=[s["case"] for s in val],case_hashes={s["case"]:json.loads((a.data/s["case"]/"audit.json").read_text())["target_sha256"] for s in hi["cases"]},note="Transfer is prior-centred ridge, not a learned exact hierarchical increment. Offline validation only."))
def fresh_specs():
    out=[]
    # Same physical parameter ranges as X6B, independent seed and new IDs.
    for i in range(8):
        rng=np.random.default_rng(2026121900+i)
        out.append(dict(case=f"fresh_{i:02d}",split="test",terrain=b.NAMES[i%4],eta=float(rng.uniform(1.15,1.65)),amp=float(rng.uniform(.18,.48)),radius=float(rng.uniform(.38,.68)),xc=float(rng.uniform(-.4,.4)),yc=float(rng.uniform(-.4,.4)),bed_amp=float(rng.uniform(.12,.30)),bx=float(rng.uniform(-.65,.65)),by=float(rng.uniform(-.65,.65)),sx=float(rng.uniform(.30,.60)),sy=float(rng.uniform(.30,.60)),angle=float(rng.uniform(-np.pi,np.pi))))
    return out
def prospective(a):
    # Reuse original generator; separate manifest and no training on these cases.
    if a.ids:raise ValueError("generate complete fresh set")
    a.pilot=False
    old=b.specs
    try:b.specs=lambda pilot:fresh_specs();b.dataset(a)
    finally:b.specs=old
def evaluate(a):
    m=b.check_manifest(a.data);f=json.loads((a.fit/"fit.json").read_text())
    if f["version"]!=VERSION or m["coarse"]!=f["coarse"] or m["fine"]!=f["fine"] or m["time"]!=f["time"]:raise ValueError("incompatible fitted model")
    fresh=m["cases"]==fresh_specs()
    if not fresh and b.digest(a.data/"manifest.json")!=f["training_manifest_sha256"]:raise ValueError("unknown evaluation dataset")
    if fresh and (set(f["training_ids"]+f["validation_ids"]) & {s["case"] for s in m["cases"]}):raise ValueError("split overlap")
    w={}
    for name,item in f["selected"].items():
        p=a.fit/(name+".npz")
        if b.digest(p)!=item["weights_sha256"]:raise ValueError("weight hash mismatch")
        w[name]=b.load(p)
    rows=[];off=[]
    for s in select(m,a):
        if s["split"]=="train":raise ValueError("evaluation restricted to validation/test")
        z=b.readcase(a.data,s);r=z["reference"];bed=z["bathymetry"];ts=z["time"]
        if not fresh and f["case_hashes"][s["case"]]!=b.digest(a.data/s["case"]/"targets.npz"):raise ValueError("evaluation data changed")
        folder=a.out/s["case"];folder.mkdir(parents=True,exist_ok=True);preds={}
        for name in ("baseline",*w):
            try:
                if name=="baseline":q,st,hist=fv.integrate(r[0],bed,ts,"hll2")
                else:
                    off.append(dict(case=s["case"],model=name,**b.offline(z,w[name],"nonlinear",a.stride)))
                    q,st,hist=b.evolve(r[0],bed,ts,w[name],"nonlinear")
                if st["relative_mass_defect"]>1e-10:raise ValueError("mass audit failed")
                row=dict(case=s["case"],split=s["split"],terrain=s["terrain"],model=name,status="completed",**st,**b.measure(q,r,bed,s,ts))
                preds[name]=q;save(folder,hist,name+"_mass.csv")
            except (FloatingPointError,RuntimeError) as e:row=dict(case=s["case"],split=s["split"],terrain=s["terrain"],model=name,status="failed",reason=str(e))
            rows.append(row);save(a.out,rows,"rollout_metrics.csv");save(a.out,off,"offline_metrics.csv")
            print("EVAL",s["case"],name,row["status"],flush=True)
        np.savez_compressed(folder/"fields.npz",reference=r,bathymetry=bed,time=ts,**preds)
        if not a.no_plots:b.plots(folder,z,preds,s,"Restricted HLL2 "+str(m["fine"]))
    if not rows:raise ValueError("no selected cases")
    b.write(a.out/"summary.json",dict(attempted=len(rows),completed=sum(x["status"]=="completed" for x in rows),fresh=fresh,fit_sha256=b.digest(a.fit/"fit.json"),rows=rows))
def compare(a):
    m=b.check_manifest(a.data);refdata=b.check_manifest(a.reference_data or a.data);pm=b.manifest(a.other)
    if pm["data_sha256"]!=b.digest((a.reference_data or a.data)/"manifest.json"):raise ValueError("PyClaw manifest mismatch")
    rows=[]
    for s in select(m,a):
        if s not in refdata["cases"]:raise ValueError("reference physical case mismatch")
        z=b.load(a.fit/s["case"]/"fields.npz");rr=b.load(a.other/s["case"]/f"n{pm['fine']}.npz");lo=b.load(a.other/s["case"]/f"n{m['coarse']}.npz")
        for v in (rr,lo):
            for k in ("time","bathymetry"):
                if not np.allclose(v[k],z[k],rtol=0,atol=1e-8 if k=="time" else 1e-12):raise ValueError("reference grid mismatch")
            if not np.allclose(v["reference"][0],z["reference"][0],rtol=0,atol=1e-12):raise ValueError("initial mismatch")
        preds={"PyClaw coarse":lo["reference"],"Fine HLL2":z["reference"]}
        preds.update({k:v for k,v in z.items() if k not in ("reference","bathymetry","time")})
        for name,q in preds.items():rows.append(dict(case=s["case"],terrain=s["terrain"],model=name,**b.measure(q,rr["reference"],z["bathymetry"],s,z["time"])))
        folder=a.out/s["case"];folder.mkdir(parents=True,exist_ok=True)
        if not a.no_plots:b.plots(folder,rr,preds,s,"Restricted PyClaw "+str(pm["fine"]))
    if not rows:raise ValueError("no selected cases")
    save(a.out,rows,"independent_metrics.csv");b.write(a.out/"summary.json",dict(rows=rows))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",required=True,choices=("self-test","ablate","equilibrium","hierarchy","extend","fit","prospective","evaluate","compare"))
    for k in ("out","data","other","fit","reference-data"):p.add_argument("--"+k,type=Path,required=k=="out")
    p.add_argument("--splits",nargs="+",choices=("train","val","test"),default=["val","test"]);p.add_argument("--ids",nargs="+")
    p.add_argument("--stride",type=int,default=2);p.add_argument("--samples",type=int,default=512)
    p.add_argument("--coarse",type=int,default=64);p.add_argument("--fine",type=int,default=256);p.add_argument("--tfinal",type=float,default=1.)
    p.add_argument("--no-plots",action="store_true")
    a=p.parse_args()
    if min(a.stride,a.samples,a.tfinal)<=0:p.error("positive stride/samples/tfinal")
    needed={"self-test":(),"prospective":(),"ablate":("data","fit"),"equilibrium":("data","fit"),"hierarchy":("data","other"),"extend":("data","other"),"fit":("data","other","fit"),"evaluate":("data","fit"),"compare":("data","other","fit")}[a.mode]
    if any(getattr(a,k) is None for k in needed):p.error("missing required paths: "+str(needed))
    if any(a.out.resolve()==getattr(a,k).resolve() for k in needed):p.error("output cannot overwrite input")
    a.out.mkdir(parents=True,exist_ok=True)
    globals()[a.mode.replace("-","")](a)
if __name__=="__main__":main()
