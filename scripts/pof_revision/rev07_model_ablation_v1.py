#!/usr/bin/env python3
"""REV07 checkpoint inventory, historical prediction audit and matched Geometry-U-FNO reruns.
Run from repo root. Never writes to checkpoint or historical results directories.
Candidate architecture compatibility is provisional until historical training configuration is verified.
"""
import argparse, csv, hashlib, json, re, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np

ROOT=Path(".")
FINAL_HASH="f210ce52d4f0ad924078ac8e05581acc977683e2454e68de7db049baba864213"
MODELS={
 "geometry_baseline":("checkpoints/geometry_wb_bed_pi/geometry_ufno/res64/lamwb_0p1/seed0/best",1000),
 "lambda_pde01_bed07_wb01":("checkpoints/lambda_sweep_64/screen3_1000/pde_0p01__bed_0p7__wb_0p1/seed0/best",1000),
 "rollout005":("checkpoints/rollout_stable/geometry_ufno/res64/K2_lamroll_0p05_lamhf_0/seed0/best",180),
 "submitted":("checkpoints/rollout_stable/geometry_ufno/res64/K2_lamroll_0p1_lamhf_0/seed0/best",180),
}
RADIAL=["D1_center_flat","D2_shift_flat","E1_center_gaussian","E2_shift_ridge"]
ID=[f"id_{i:02d}" for i in range(6)]
def sha(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""): h.update(block)
    return h.hexdigest()
def dump(path,x): path.write_text(json.dumps(x,indent=2,allow_nan=False))
def csvout(path,rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",newline="") as f:
        if fields:
            w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
def readcsv(path):
    with path.open(newline="") as f:return list(csv.DictReader(f))
def scalar_rel(a,b):
    a=np.asarray(a,np.float64); b=np.asarray(b,np.float64)
    den=np.linalg.norm(b.ravel())
    return float(np.linalg.norm(a.ravel())/den) if den>1e-14 else None
def scores(q,r,b):
    q=np.asarray(q,np.float64);r=np.asarray(r,np.float64)
    eq=np.zeros_like(r[0]);eq[...,0]=1.5-b
    return dict(rel_l2=scalar_rel(q-r,r),final_rel_l2=scalar_rel(q[-1]-r[-1],r[-1]),
       perturbation_rel_l2=scalar_rel(q-r,r-eq),dynamic_rel_l2=scalar_rel(q-r,r-r[0]),
       h_rel_l2=scalar_rel(q[...,0]-r[...,0],r[...,0]),
       hu_rel_l2=scalar_rel(q[...,1]-r[...,1],r[...,1]),hv_rel_l2=scalar_rel(q[...,2]-r[...,2],r[...,2]),
       mass_rel_change=float((q[-1,...,0].sum()-q[0,...,0].sum())/q[0,...,0].sum()),
       min_depth=float(q[...,0].min()))
def relevant(path):
    s=path.as_posix()
    return any(v in s for v in ("bathy_cfo","bathy_pi","bathy_bed","geometry_wb_bed_pi","geometry_ufno","lambda_sweep_64","rollout_stable","final_resolution_study","final_project","final_cfo_vs_geometry_ufno","mode_ablation_64","ann_baseline"))
def inventory(a):
    import h5py
    ck=[]
    for meta in sorted(Path("checkpoints").rglob("_CHECKPOINT_METADATA")):
        step=meta.parent
        if not relevant(step) or "best" not in step.parts or not step.name.isdigit():continue
        size=sum(p.stat().st_size for p in step.rglob("*") if p.is_file())
        ck.append(dict(path=str(step),step=int(step.name),storage_bytes=size,metadata_sha256=sha(meta)))
    csvout(a.out/"checkpoints.csv",ck)
    candidates=[dict(model=k,checkpoint=v[0],step=v[1],exists=(Path(v[0])/str(v[1])).is_dir(),
                     architecture="GeometryUFNO2d proposed fixed constructor; confirm historical config") for k,v in MODELS.items()]
    csvout(a.out/"rerun_candidates.csv",candidates)
    config=[]; saved=[]; timing=[]
    for root in (Path("results"),Path("checkpoints"),Path("logs")):
        if not root.exists():continue
        for p in sorted(root.rglob("*")):
            if not p.is_file() or "pof_revision" in p.parts or (not relevant(p) and root!=Path("logs")):continue
            name=p.name.lower()
            if name in ("test_pred.npy","test_prediction.npy","test_true.npy","test_bathymetry.npy","training_summary.npz","metrics.npz"):
                try:
                    if p.suffix==".npy":
                        ar=np.load(p,mmap_mode="r",allow_pickle=False); info={"shape":list(ar.shape),"dtype":str(ar.dtype)}
                    else:
                        with np.load(p,allow_pickle=False) as f:
                            info={"keys":list(f.files),"scalars":{}}
                            for key in f.files:
                                try:
                                    x=f[key]
                                    if x.size==1 and x.dtype.kind in "biufSU":
                                        v=x.item()
                                        if isinstance(v,(float,np.floating)) and not np.isfinite(v):continue
                                        if isinstance(v,bytes):v=v.decode(errors="replace")
                                        info["scalars"][key]=v
                                except (ValueError,TypeError):pass
                    saved.append(dict(path=str(p),**info))
                except Exception as e:saved.append(dict(path=str(p),error=str(e)))
            if p.suffix.lower() in (".txt",".json",".yaml",".yml",".csv") and any(s in name for s in ("configuration","config","provenance","training_summary","table_00_model","timing")) and p.stat().st_size<=150000:
                config.append(dict(path=str(p),sha256=sha(p),text=p.read_text(errors="replace")))
            if p.suffix.lower() in (".log",".txt",".json") and (p.suffix==".log" or any(s in name for s in ("train","timing","summary"))):
                if p.stat().st_size<=20_000_000:
                    matches=[l[:1000] for l in p.read_text(errors="replace").splitlines() if re.search(r"elapsed|wall.?time|training.?time|total.?time|seconds|duration",l,re.I)]
                    if matches:timing.append(dict(path=str(p),lines=matches[-30:]))
    dump(a.out/"configuration_records.json",config)
    dump(a.out/"saved_array_inventory.json",saved)
    dump(a.out/"timing_candidates.json",timing)
    datasets=[]
    for p in sorted(Path("data/shallow_water_bathy").glob("*.h5")):
        with h5py.File(p,"r") as f:
            groups={}
            for name,g in f.items():
                if isinstance(g,h5py.Group):
                    groups[name]={k:list(v.shape) for k,v in g.items() if isinstance(v,h5py.Dataset)}
            datasets.append(dict(path=str(p),groups=groups,size_bytes=p.stat().st_size))
    dump(a.out/"datasets.json",datasets)
    dump(a.out/"summary.json",dict(checkpoints=len(ck),configs=len(config),saved_arrays=len(saved),timing_candidates=len(timing),
         note="Path names are hints only. Verify architecture, training data, losses, initialization, seed and integrator from actual records. No training time inferred."))
def historical(a):
    """Score only complete ID-shaped saved arrays. Full truth and bed match is stronger evidence than initial state alone."""
    import h5py
    with h5py.File(a.dataset,"r") as f:
        g=f["test_id"];ref=np.asarray(g["q"],np.float64); b=np.asarray(g["bathymetry"],np.float64)
        if b.ndim==4 and b.shape[-1]==1:b=b[...,0]
        ts=np.asarray(g["time"],np.float64)
    if ref.ndim!=5 or ref.shape[2:]!=(64,64,3) or not np.allclose(ts,np.arange(ref.shape[1])*.02,rtol=0,atol=1e-7):raise ValueError("ID protocol mismatch")
    rows=[];audit=[]
    for p in sorted(Path("results").rglob("test_pred*.npy")):
        if "pof_revision" in p.parts or not relevant(p) or "smoke" in str(p):continue
        item=dict(path=str(p))
        try:
            q=np.load(p,mmap_mode="r",allow_pickle=False)
            if q.shape!=ref.shape:raise ValueError(f"shape {q.shape} != {ref.shape}")
            if not np.isfinite(q).all() or q[...,0].min()<=0:raise ValueError("nonfinite/nonpositive prediction")
            # Match distinct initial states to the actual ID split; no positional assumption.
            distances=np.array([[np.max(np.abs(q[i,0]-ref[j,0])) for j in range(len(ref))] for i in range(len(q))])
            match=distances.argmin(axis=1)
            if len(set(match))!=len(ref) or np.max(distances[np.arange(len(q)),match])>2e-6 or np.any((distances<=2e-6).sum(axis=1)!=1):
                raise ValueError("initial states do not uniquely match the ID split")
            truth=p.parent/"test_true.npy"; bed=p.parent/"test_bathymetry.npy"
            verified_truth=False;verified_bed=False
            if truth.exists():
                t=np.load(truth,mmap_mode="r",allow_pickle=False)
                if t.shape!=ref.shape or not np.allclose(t,ref[match],rtol=0,atol=2e-6):raise ValueError("saved truth mismatch")
                verified_truth=True
            if bed.exists():
                x=np.load(bed,mmap_mode="r",allow_pickle=False)
                if x.ndim==4 and x.shape[-1]==1:x=x[...,0]
                if x.shape!=b.shape or not np.allclose(x,b[match],rtol=0,atol=2e-6):raise ValueError("saved bed mismatch")
                verified_bed=True
            status="truth_and_bed_matched" if verified_truth and verified_bed else "initial_matched_provisional"
            item.update(status=status,truth_matched=verified_truth,bed_matched=verified_bed,permutation=match.tolist(),sha256=sha(p))
            for i,j in enumerate(match):
                rows.append(dict(path=str(p),case=f"id_{j:02d}",status=status,**scores(q[i],ref[j],b[j])))
        except Exception as e:item.update(status="excluded",reason=str(e))
        audit.append(item)
    csvout(a.out/"historical_id_metrics.csv",rows);dump(a.out/"historical_audit.json",audit)
    dump(a.out/"summary.json",dict(predictions_examined=len(audit),scored=len({r["path"] for r in rows}),rows=len(rows),
        dataset_sha256=sha(a.dataset),note="Historical inference settings are not controlled. Initial-only matches do not verify terrain, checkpoint identity, or time metadata. Not causal loss ablations."))
def rerun(a):
    import rev02h_linearized_operator_v1 as h
    h.bootstrap()
    import jax,jax.numpy as jnp
    import rev02_equilibrium as base
    import rev03_canonical_benchmarks_v1 as c
    import rev04_integrator_comparison_v1 as r
    import rev03de_radial_bathymetry_v1 as de
    if jax.default_backend()!=a.backend or jax.__version__!="0.9.0" or jax.config.read("jax_enable_x64"):
        raise RuntimeError("Use cfo-metal313 JAX 0.9.0 Float32 and requested backend")
    path,step=MODELS[a.model];path=Path(path)
    model,params,info=base.load_model(SimpleNamespace(checkpoint=path,step=step))
    if info["restored_state_step"]!=step:raise RuntimeError("Restored state step mismatch")
    if a.model=="submitted" and info["parameter_sha256"]!=FINAL_HASH:raise RuntimeError("Submitted fingerprint mismatch")
    if info["parameter_count"]!=9992147 or info["parameter_dtypes"]!=["float32"]:raise RuntimeError("Unexpected parameter layout")
    dump(a.out/"configuration.json",dict(model=a.model,checkpoint=info,backend=a.backend,substeps=4,integrator="rk4",output_dt=.02,
       tfinal=a.tfinal,architecture_status="verified submitted" if a.model=="submitted" else "compatible parameter restore; historical configuration requires independent confirmation",
       dataset_sha256=sha(a.dataset)))
    def raw(q,t,b):
        return model.apply({"params":params},q[None],jnp.full((1,),t,dtype=jnp.float32),b[None,...,None])[0]
    integrate=c.build(raw,jax,jnp,4)["original"]
    ts=c.times(a.tfinal,.02); rows=[]
    for case in a.cases:
        if case in RADIAL:
            rp=a.radial/case/"reference.npz"; refhash=sha(rp)
            if refhash!=json.loads((a.radial/"summary.json").read_text())["reference_hashes"][case]:raise ValueError("Radial reference fingerprint mismatch")
            x,b,q0=de.initial(case,64)
            with np.load(rp,allow_pickle=False) as f:
                if not (np.array_equal(f["initial"],q0) and np.array_equal(f["bathymetry"],b) and np.array_equal(f["x"],x) and np.allclose(f["time"][:len(ts)],ts,rtol=0,atol=1e-12)):raise ValueError("Radial reference input mismatch")
                ref=f["pyclaw_n256"][:len(ts)];pc=f["pyclaw_n64"][:len(ts)]
            label="restricted_PyClaw256"
        else:
            x,b,q0,ref,pc,label,refhash=r.load_case(a,case,ts)
        q,stats=c.integrate(integrate,q0,b,c.eq_for(b,1.5),ts,jax,jnp)
        row=dict(model=a.model,case=case,reference=label,reference_sha256=refhash,**stats)
        if stats["status"]=="completed":
            row.update(scores(q,ref,b))
            row["rel_l2_vs_pyclaw64"]=scalar_rel(q-pc,pc)
            if case in RADIAL:row.update(de.features(q,b,case))
        np.savez_compressed(a.out/(case+".npz"),prediction=q,time=ts[:len(q)],reference=ref[:len(q)],bathymetry=b,initial=q0,x=x,y=x)
        rows.append(row);csvout(a.out/"metrics.csv",rows);print(case,stats["status"],row.get("rel_l2"),flush=True)
    dump(a.out/"summary.json",dict(completed=sum(x["status"]=="completed" for x in rows),requested=len(rows),rows=rows))
def aggregate(a):
    dirs={"direct":a.revision/"REV06A2_direct128_full_v1","canonical":a.revision/"REV06B2_canonical128_full_v1",
          "canonical_unet":a.revision/"REV07C_unet128_full_v1","canonical_geometry":a.revision/"REV07C_geometry128_full_v1"}
    rows=[]; common=None; hashes=None
    for variant,folder in dirs.items():
        meta=json.loads((folder/"summary.json").read_text())
        if meta["checkpoint_sha256"]!=FINAL_HASH or meta["resolution"]!=128 or meta["input"]!="native" or meta["substeps"]!=4 or meta["tfinal"]!=1 or meta["variant"]!=variant or meta["backend"]!="mps":raise ValueError("Protocol mismatch "+variant)
        if hashes is None:hashes=meta["reference_hashes"]
        elif hashes!=meta["reference_hashes"]:raise ValueError("Reference fingerprint mismatch "+variant)
        metrics=readcsv(folder/"metrics.csv"); g=readcsv(folder/"generator_consistency.csv")
        for case in RADIAL:
            rr=[r for r in metrics if r["case"]==case and r["method"]=="direct_"+variant and r["status"]=="completed"]
            gg=[r for r in g if r["case"]==case]
            if len(rr)!=1 or len(gg)!=3:raise ValueError("Missing/duplicate metrics "+variant+" "+case)
            m=rr[0]; cs=json.loads((folder/case/"consistency.json").read_text())
            rows.append(dict(variant=variant,case=case,rel_l2=float(m["rel_l2"]),
                perturbation_rel_l2=float(m["perturbation_rel_l2"]),subcell_detail_rel_l2=float(m["subcell_detail_rel_l2"]),
                generator_rel_l2=float(np.mean([float(x["relative_l2"]) for x in gg])),
                rollout_rel_l2=cs["rollout_restriction_rel_l2"],rollout_perturbation_rel_l2=cs["rollout_restriction_perturbation_rel_l2"]))
    csvout(a.out/"branch_cases.csv",rows)
    keys=["rel_l2","perturbation_rel_l2","subcell_detail_rel_l2","generator_rel_l2","rollout_rel_l2","rollout_perturbation_rel_l2"]
    means=[dict(variant=v,**{k:float(np.mean([r[k] for r in rows if r["variant"]==v])) for k in keys}) for v in dirs]
    csvout(a.out/"branch_means.csv",means)
    effects=[]
    for case in RADIAL:
        m={r["variant"]:r for r in rows if r["case"]==case}
        for k in keys:
            D,U,G,B=[m[v][k] for v in ("direct","canonical_unet","canonical_geometry","canonical")]
            effects.append(dict(case=case,metric=k,unet_only_change=U-D,geometry_only_change=G-D,both_change=B-D,
                                interaction=B-U-G+D,unet_average_effect=.5*((U-D)+(B-G)),geometry_average_effect=.5*((G-D)+(B-U))))
    csvout(a.out/"branch_factorial_effects.csv",effects)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout="constrained")
    for ax,k,title in zip(axes,["rel_l2","generator_rel_l2","rollout_perturbation_rel_l2"],["Physical error","Generator discrepancy","Rollout perturbation discrepancy"]):
        ax.bar(["Direct","U-Net","Geometry","Both"],[100*r[k] for r in means]);ax.set_ylabel("Relative L2 (%)");ax.set_title(title);ax.tick_params(axis="x",rotation=25)
    fig.savefig(a.out/"branch_ablation.png",dpi=220);fig.savefig(a.out/"branch_ablation.pdf");plt.close(fig)
    # Preserve historical and freshly matched metrics separately; do not pool unlike reference regimes.
    matched=[]
    for v in MODELS:
        path=a.revision/"REV07B_runs_v1"/v/"metrics.csv"
        if path.exists():
            conf=json.loads((path.parent/"configuration.json").read_text())
            if conf["substeps"]!=4 or conf["tfinal"]!=1 or conf["backend"]!="mps":raise ValueError("Rerun protocol mismatch "+v)
            for row in readcsv(path):matched.append(dict(**row,parameter_sha256=conf["checkpoint"]["parameter_sha256"],architecture_status=conf["architecture_status"]))
    bycase={}
    for row in matched:
        key=row["case"]
        signature=(row["reference"],row["reference_sha256"])
        if key in bycase and bycase[key]!=signature:raise ValueError("Matched model reference mismatch "+key)
        bycase[key]=signature
    csvout(a.out/"matched_model_cases.csv",matched)
    model_means=[]
    for v in MODELS:
        for group,cases in (("original_ID",ID),("new_radial",RADIAL)):
            sel=[r for r in matched if r["model"]==v and r["case"] in cases and r["status"]=="completed"]
            if len(sel)!=len(cases) or {r["case"] for r in sel}!=set(cases):continue
            model_means.append(dict(model=v,group=group,count=len(sel),parameter_sha256=sel[0]["parameter_sha256"],
                architecture_status=sel[0]["architecture_status"],
                **{k:float(np.mean([float(r[k]) for r in sel])) for k in ("rel_l2","perturbation_rel_l2","dynamic_rel_l2","rel_l2_vs_pyclaw64")}))
    csvout(a.out/"matched_model_means.csv",model_means)
    dump(a.out/"summary.json",dict(branch_cases=len(rows),branch_means=means,matched_rows=len(matched),
         note="Factorial effects are signed changes (negative means reduced error), not statistical significance. No new training; candidate model provenance remains conditional."))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=["inventory","historical","rerun","aggregate"],required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--dataset",type=Path,default=Path("data/shallow_water_bathy/swe_bathy_64_id.h5"))
    p.add_argument("--revision",type=Path,default=Path("results/pof_revision"))
    p.add_argument("--radial",type=Path,default=Path("results/pof_revision/REV03DE_reference_full_v1"))
    p.add_argument("--canonical",type=Path,default=Path("results/pof_revision/REV03_reference_full_v1"))
    p.add_argument("--backend",choices=["cpu","mps"],default="mps")
    p.add_argument("--model",choices=list(MODELS),default="submitted")
    p.add_argument("--cases",nargs="+",choices=ID+RADIAL,default=ID+RADIAL)
    p.add_argument("--tfinal",type=float,default=1.)
    a=p.parse_args()
    if len(set(a.cases))!=len(a.cases) or not 0<a.tfinal<=1:p.error("Invalid cases/time")
    a.out.mkdir(parents=True,exist_ok=False)
    globals()[a.mode](a)
if __name__=="__main__":main()
