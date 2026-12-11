#!/usr/bin/env python3
"""C6E: frozen Bathy-CFO vs submitted Geo-CFO and REV02 corrections.
Run from project root, in cfo-metal313 with JAX_PLATFORMS=cpu.
No training, tuning, source patching, or numerical reference generation.
Teacher-forced vector fields are compared at identical physical states/times;
reference time derivatives are snapshot-based estimates, not exact RHS values.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse, csv, hashlib, json, os, sys, time, statistics, subprocess
import numpy as np
import rev09x6c6_cfo_benchmark_v1 as c6

VERSION='REV09X6C6E_vectorfield_v1'
MODELS=('bathy_cfo','geo_cfo','wb_geo_cfo','tc_geo_cfo')
GEO_KEYS={'geo_cfo':'original','wb_geo_cfo':'fixed','tc_geo_cfo':'tc_cfo'}
BASE=Path('checkpoints/final_resolution_study/bathy_cfo/res64/seed0/best')
BASE_META={'_CHECKPOINT_METADATA':'f0c93866c7e48e069d11c7bb731b727f8ab542e1a07268de9f4e22f19dd8ecff','default/_METADATA':'5d829b2a446d1aacb4ef9d2df356c9537f3d75ed82d8e87a98e305770ad0e4cb','default/manifest.ocdbt':'d59b0d1d366cd6f874def3a2e871c56efcab273ec157f09b67cf4eaecc68b288','default/ocdbt.process_0/manifest.ocdbt':'d503f03a7aa792fec4b0015d8b18baea45eb9f8b3eec8de59177da44096df70a'}
DX=5/64

def norm(x): return float(np.linalg.norm(np.asarray(x,np.float64).ravel()))
def stats(y,r):
    y,r=np.asarray(y,np.float64),np.asarray(r,np.float64)
    if y.shape!=r.shape or not np.isfinite(y).all() or not np.isfinite(r).all(): raise ValueError('invalid vector field arrays')
    yn,rn=norm(y),norm(r); en=norm(y-r)
    return dict(rel_l2=en/rn if rn>1e-12 else None,rmse=float(np.sqrt(np.mean((y-r)**2))),max_abs_error=float(np.max(abs(y-r))),pred_norm=yn,ref_norm=rn,error_norm=en,cosine=float(np.clip(np.sum(y*r)/(yn*rn),-1,1)) if min(yn,rn)>1e-12 else None,gain=yn/rn if rn>1e-12 else None)

def eq_state(b):
    eq=np.zeros((*b.shape,3),np.float32);eq[...,0]=np.float32(1.5)-b
    if eq[...,0].min()<=0:raise ValueError('non-wet anchor')
    return eq

def check_case(q,b,t):
    q=np.asarray(q,np.float64); b=np.asarray(b,np.float64).squeeze(); t=np.asarray(t,np.float64).reshape(-1)
    if q.shape!=(51,64,64,3) or b.shape!=(64,64) or t.shape!=(51,) or not np.allclose(t,np.linspace(0,1,51),atol=1e-7,rtol=0):raise ValueError(f'grid/time mismatch {q.shape} {b.shape} {t.shape}')
    if not np.isfinite(q).all() or not np.isfinite(b).all() or q[...,0].min()<=0:raise ValueError('invalid reference')
    return q,b,t

def temporal(q,k,order=4):
    if order==4:return (q[k-2]-8*q[k-1]+8*q[k+1]-q[k+2])/(12*.02)
    return (q[k+1]-q[k-1])/(2*.02)

def source(q,b):
    bx,by=np.gradient(b,DX,DX,edge_order=2)
    return np.stack((np.zeros_like(b),-q[...,0]*bx,-q[...,0]*by),axis=-1)

def flux_rhs(q,b):
    # Diagnostic ONLY: collocated centered derivative of continuum SWE fluxes.
    # Not the well-balanced nonlinear solver, and not a ground truth at shocks.
    h,m,n=np.moveaxis(q,-1,0);fx=np.stack((m,m*m/h+.5*h*h,m*n/h),-1);fy=np.stack((n,m*n/h,n*n/h+.5*h*h),-1)
    return -np.gradient(fx,DX,axis=0,edge_order=2)-np.gradient(fy,DX,axis=1,edge_order=2)+source(q,b)

def parameter_hash(params,jax):
    leaves,tree=jax.tree_util.tree_flatten(params);h=hashlib.sha256(str(tree).encode())
    for leaf in leaves:
        a=np.ascontiguousarray(np.asarray(jax.device_get(leaf)));h.update(str(a.shape).encode());h.update(str(a.dtype).encode());h.update(a.tobytes())
    return h.hexdigest(),int(sum(x.size for x in leaves)),int(sum(x.size*x.dtype.itemsize for x in leaves))

def load_model(a):
    import rev02h_linearized_operator_v1 as h
    h.bootstrap()
    import jax,jax.numpy as jnp
    import rev02i2_tc_cfo_v1 as i2
    import rev02_equilibrium as base
    if jax.default_backend()!='cpu' or jax.__version__!='0.9.0' or jax.config.read('jax_enable_x64'):raise RuntimeError('expected JAX 0.9.0 CPU Float32')
    tic=time.perf_counter()
    if a.model=='bathy_cfo':
        meta=a.bathy_checkpoint/'bathy_cfo/900/_CHECKPOINT_METADATA'
        for path,expected in BASE_META.items():
            item=meta.parent/path
            if not item.is_file() or c6.sha(item)!=expected:raise ValueError('Bathy-CFO checkpoint metadata does not match C6 audit: '+str(item))
        # Archived original suite constructs the same FNO2d model with raw bed input.
        from cfo import ContinuousFlowOperator
        from models.factory import build_model
        import optax
        from flax.training.train_state import TrainState
        from utils.checkpoints import load_train_state
        shape=(64,64,3);net=build_model("FNO2d",shape,use_condition=True)
        method=ContinuousFlowOperator(model=net,input_shape=shape,gamma=1e-5,spline_type="quintic",use_condition=True,condition_shape=(64,64,1))
        rng=jax.random.PRNGKey(0)
        x=jnp.ones((1,)+tuple(method.input_shape),dtype=jnp.float32)
        t=jnp.ones((1,),dtype=jnp.float32)
        cond=jnp.ones((1,)+tuple(method.condition_shape),dtype=jnp.float32)
        variables=method.model.init(rng,x,t,cond)
        tx=optax.adam(learning_rate=1e-4,b1=.9,b2=.99)
        target=TrainState.create(
            apply_fn=method.model.apply,
            params=variables['params'],
            tx=tx
        )
        state=load_train_state(target,ckpt_dir=str(a.bathy_checkpoint.resolve()),prefix='bathy_cfo',step=900,max_to_keep=1)
        net,params=method.model,state.params
        key='original';info=dict(checkpoint=str(meta.parent),checkpoint_metadata_sha256=c6.sha(meta),restored_state_step=int(np.asarray(state.step)),architecture='FNO2d, raw bathymetry; historical CFO adaptation, not exact Hou et al. U-Net reproduction')
    else:
        net,params,raw=base.load_model(SimpleNamespace(checkpoint=a.geo_checkpoint or base.DEFAULT_CKPT,step=180))
        if raw['parameter_sha256']!=i2.HASH:raise ValueError('submitted Geo-CFO parameter mismatch')
        if a.prior and c6.read(a.prior/'configuration.json')['checkpoint_sha256']!=raw['parameter_sha256']:raise ValueError('prior checkpoint mismatch')
        key=GEO_KEYS[a.model];info=dict(checkpoint_sha256=raw['parameter_sha256'],architecture='submitted Geometry-U-FNO, frozen REV02I2 variants')
    # i2.build's raw() calls the same model.apply(q,t,b) API as original CFO.
    fields,steps=i2.build(net,params,jax,jnp,4)
    ph,n,nb=parameter_hash(params,jax)
    info.update(model=a.model,parameter_tree_sha256=ph,parameter_count=n,parameter_bytes=nb,setup_seconds=time.perf_counter()-tic,backend=jax.default_backend(),jax_version=jax.__version__,anchor_eta=1.5,substeps=4,**c6.sysinfo())
    def raw(q,t,b):return net.apply({'params':params},q[None],jnp.full((1,),t,dtype=jnp.float32),b[None,...,None])[0]
    f=fields[key]
    @jax.jit
    def evaluate(q,t,b,e):return f(q-e,t,b,e)
    @jax.jit
    def tangent(d,t,b,e):return jax.jvp(lambda v:f(v,t,b,e),(jnp.zeros_like(e),),(d,))[1]
    @jax.jit
    def decompose(q,t,b,e):
        v=q-e;n0,jv=jax.jvp(lambda u:raw(u,t,b),(e,),(v,));fv=i2.fv_rhs(v,e[...,0],jnp);nq=raw(q,t,b)
        return nq,n0,jv,fv,nq-n0-jv
    return SimpleNamespace(jax=jax,jnp=jnp,step=steps[key],field=evaluate,tangent=tangent,parts=decompose,info=info)

def run_rollout(ctx,q0,b,times):
    e=eq_state(b.astype(np.float32));j=ctx.jnp;bj=j.asarray(b,np.float32);ej=j.asarray(e);v=j.asarray(q0-e,np.float32)
    ctx.jax.block_until_ready((bj,ej,v));frames=[np.asarray(v,np.float64)+e];tic=time.perf_counter();reason=None
    if np.max(abs(frames[0]-q0))>1e-6:raise ValueError('initial Float32 conversion mismatch')
    for t,tn in zip(times[:-1],times[1:]):
        v=ctx.step(v,j.float32(t),j.float32(tn-t),bj,ej);q=np.asarray(ctx.jax.device_get(v),np.float64)+e
        if not np.isfinite(q).all() or q[...,0].min()<=0 or np.max(abs(q))>100:
            reason='inadmissible saved output';break
        frames.append(q)
    return np.stack(frames),dict(status='completed' if reason is None else 'failed',reason=reason,last_time=float(times[len(frames)-1]),seconds=time.perf_counter()-tic)

def rollout_scores(q,r,b,eta):
    eq=np.zeros_like(r[0]);eq[...,0]=eta-b
    mass=q[...,0].sum((1,2));out=dict(full_rel_l2=stats(q,r)['rel_l2'],perturbation_rel_l2=stats(q-eq,r-eq)['rel_l2'],final_velocity_rel_l2=stats(q[-1,...,1:]/q[-1,...,0,None],r[-1,...,1:]/r[-1,...,0,None])['rel_l2'],max_relative_mass_change=float(np.max(abs(mass-mass[0]))/abs(mass[0])))
    return out

def f_eval(ctx,q,t,b):
    j=ctx.jnp;bb=np.asarray(b,np.float32);e=eq_state(bb)
    return np.asarray(ctx.jax.device_get(ctx.field(j.asarray(q,np.float32),j.float32(t),j.asarray(bb),j.asarray(e))),np.float64)

def measure_fields(ctx,case,q,b,times,folder):
    rows=[];arrays={};parts=[];j=ctx.jnp;bb=np.asarray(b,np.float32);eq=eq_state(bb)
    for k in (5,15,25,35,45):
        t=float(times[k]);state=q[k];pred=f_eval(ctx,state,t,b)
        # One fixed physical state for every model and every compared bed.
        refs={'reference_dt4':temporal(q,k,4),'reference_dt2':temporal(q,k,2),'centered_swe_rhs':flux_rhs(state,b)}
        for name,r in refs.items():
            for ch,sl in [('all',slice(None)),('h',0),('hu',1),('hv',2)]:
                for region,sel in [('full',slice(None)),('interior',slice(2,-2))]:
                    rows.append(dict(case=case,model=ctx.info['model'],time=t,diagnostic=name,channel=ch,region=region,**stats(pred[sel,sel,sl],r[sel,sel,sl])))
        rows.append(dict(case=case,model=ctx.info['model'],time=t,diagnostic='reference_derivative_sensitivity',channel='all',region='full',**stats(refs['reference_dt2'],refs['reference_dt4'])))
        # Fixed-state counterfactual. Recompute each bed's prescribed anchor for corrected methods.
        flat=f_eval(ctx,state,t,np.zeros_like(b));delta=pred-flat;ref=source(state,b)
        for ch,sl in [('momentum',slice(1,3)),('h',0),('hu',1),('hv',2)]:
            rows.append(dict(case=case,model=ctx.info['model'],time=t,diagnostic='bed_response',channel=ch,region='interior',**stats(delta[2:-2,2:-2,sl],ref[2:-2,2:-2,sl])))
        arrays[f't{k:02d}_prediction']=pred;arrays[f't{k:02d}_reference_dt4']=refs['reference_dt4'];arrays[f't{k:02d}_centered_swe']=refs['centered_swe_rhs'];arrays[f't{k:02d}_bed_response']=delta;arrays[f't{k:02d}_bed_reference']=ref
        if ctx.info['model']!='bathy_cfo':
            raw,n0,jv,fv,rem=map(lambda x:np.asarray(x,np.float64),ctx.jax.device_get(ctx.parts(j.asarray(state,np.float32),j.float32(t),j.asarray(bb),j.asarray(eq))))
            terms={'raw':raw,'equilibrium_bias':n0,'neural_linear':jv,'physical_linear':fv,'nonlinear_remainder':rem,'tangent_replacement':fv-jv,'wb':raw-n0,'tc':fv+rem}
            for name,term in terms.items():
                parts.append(dict(case=case,time=t,model=ctx.info['model'],term=name,l2_norm=norm(term),max_abs=float(np.max(abs(term)))))
                arrays[f't{k:02d}_{name}']=term
            expected={'geo_cfo':raw,'wb_geo_cfo':raw-n0,'tc_geo_cfo':fv+rem}[ctx.info['model']]
            parts.append(dict(case=case,time=t,model=ctx.info['model'],term='decomposition_reconstruction_error',l2_norm=norm(pred-expected),max_abs=float(np.max(abs(pred-expected)))))
    np.savez_compressed(folder/'vector_fields.npz',**arrays)
    return rows,parts

def tangent_checks(ctx,case,b):
    import rev02i2_tc_cfo_v1 as i2
    j=ctx.jnp;bb=np.asarray(b,np.float32);eq=eq_state(bb);x=-2.5+(np.arange(64)+.5)*DX;X,Y=np.meshgrid(x,x,indexing='ij');r=np.exp(-((X+.35)**2+(Y-.2)**2)/.5**2);rx=-2*(X+.35)/.5**2*r;ry=-2*(Y-.2)/.5**2*r;rows=[]
    for t in (0.,.5,1.):
        zero=f_eval(ctx,eq,t,b);rows.append(dict(case=case,model=ctx.info['model'],time=t,direction='equilibrium',diagnostic='zero_forcing',**stats(zero,np.zeros_like(zero))))
        for c,name in enumerate(('gaussian_h','gaussian_hu','gaussian_hv')):
            d=np.zeros_like(eq);d[...,c]=r;analytic=np.zeros_like(eq,dtype=np.float64)
            if c==0:analytic[...,1]=-eq[...,0]*rx;analytic[...,2]=-eq[...,0]*ry
            elif c==1:analytic[...,0]=-rx
            else:analytic[...,0]=-ry
            got=np.asarray(ctx.jax.device_get(ctx.tangent(j.asarray(d),j.float32(t),j.asarray(bb),j.asarray(eq))),np.float64)
            fv=np.asarray(i2.fv_rhs(j.asarray(d),j.asarray(eq[...,0]),j),np.float64)
            for label,ref in [('prescribed_fv_tangent',fv),('analytic_linearized_swe',analytic)]:
                rows.append(dict(case=case,model=ctx.info['model'],time=t,direction=name,diagnostic=label,**stats(got[2:-2,2:-2],ref[2:-2,2:-2])))
    return rows

def cases(a):
    if a.dataset=='id':
        from utils.bathy_data import load_bathymetry_dataset,require_split
        ds=require_split(load_bathymetry_dataset(a.id_data),'test_id')
        names=[f'id_{k:02d}' for k in range(len(ds['q']))]
        if len(names)!=6:raise ValueError('expected six original ID cases')
        ids=a.ids or names
        if not set(ids)<=set(names):raise ValueError('unknown ID case')
        for name in ids:
            i=names.index(name);q,b,t=check_case(ds['q'][i],ds['bathymetry'][i],ds['time']);yield name,q,b,t,1.5,{'id_h5':c6.sha(a.id_data)},'original_native64_pyclaw'
    else:
        cfg=c6.read(a.prior/'configuration.json');ids=a.ids or cfg['cases']
        for name in ids:
            _,s,q0,b,t,refs,h=c6.context(a,name);q,b,t=check_case(refs[256],b,t);yield name,q,b,t,float(s['eta']),h,'restricted_pyclaw256'

def worker(a):
    ctx=load_model(a);c6.dump(a.out/'configuration.json',dict(version=VERSION,dataset='paired' if a.mode=='paired' else a.dataset,**ctx.info,source_sha256=c6.sha(Path(__file__)),note='ID eta=1.5 normalization; E5/C5 use case eta. All inference anchors fixed eta=1.5. No retuning.'))
    if a.mode=='paired':
        paired(a,ctx);return
    if a.mode=='restore':
        b=np.zeros((64,64));q=eq_state(b);f=f_eval(ctx,q,0.,b);c6.dump(a.out/'summary.json',dict(status='completed',**ctx.info,finite_field=bool(np.isfinite(f).all()),max_abs_field=float(np.max(abs(f)))));return
    rr=[];vf=[];tc=[];pp=[];pairs=[]
    for case,q,b,t,eta,h,reference in cases(a):
        folder=a.out/case;folder.mkdir();row=dict(case=case,model=a.model,dataset=a.dataset,reference=reference,reference_hashes=h,parameter_tree_sha256=ctx.info['parameter_tree_sha256'])
        if a.mode=='equilibrium':
            e=eq_state(b.astype(np.float32)).astype(np.float64);ts=np.linspace(0,20,1001);pred,st=run_rollout(ctx,e,b,ts);dr=np.max(abs(pred-e),axis=(1,2,3));mass=pred[...,0].sum((1,2));row.update(st,max_equilibrium_drift=float(dr.max()),relative_mass_change=float(np.max(abs(mass-mass[0]))/abs(mass[0])),equilibrium_pass=bool(st['status']=='completed' and dr.max()<=1e-7));c6.csvout(folder/'equilibrium_history.csv',[dict(time=float(x),drift=float(y)) for x,y in zip(ts,dr)])
        else:
            pred,st=run_rollout(ctx,q[0],b,t);row.update(st,cold_seconds=st['seconds']);dur=[];repeat_diff=0.
            if st['status']=='completed':
                row.update(rollout_scores(pred,q,b,eta))
                for _ in range(a.repeats):
                    p2,s2=run_rollout(ctx,q[0],b,t)
                    if s2['status']!='completed':raise RuntimeError('warm rollout failed')
                    dur.append(s2['seconds']);repeat_diff=max(repeat_diff,float(np.max(abs(pred-p2))));del p2
                row.update(median_warm_seconds=statistics.median(dur) if dur else None,repeat_max_abs_difference=repeat_diff)
                if a.prior and a.model in GEO_KEYS:
                    archive=a.prior/case/'fields.npz';key='cfo_'+GEO_KEYS[a.model]
                    if archive.is_file():
                        with np.load(archive,allow_pickle=False) as z:
                            if key in z:row['archived_prediction_max_abs_difference']=float(np.max(abs(pred-z[key])))
                if a.mode!='benchmark':np.savez_compressed(folder/'fields.npz',prediction=pred,reference=q,bathymetry=b,time=t)
            # Save rollout status before diagnostics, even if a later diagnostic fails.
            rr.append(row);c6.csvout(a.out/'rollout_metrics.csv',rr)
            if a.mode!='benchmark':
                vr,pr=measure_fields(ctx,case,q,b,t,folder);vf+=vr;pp+=pr;tc+=tangent_checks(ctx,case,b)
                c6.csvout(a.out/'vector_field_metrics.csv',vf);c6.csvout(a.out/'tangent_metrics.csv',tc);c6.csvout(a.out/'decomposition_metrics.csv',pp)
        if a.mode=='equilibrium':rr.append(row);c6.csvout(a.out/'rollout_metrics.csv',rr)
        print('DONE',case,a.model,row['status'],flush=True)
    c6.dump(a.out/'summary.json',dict(version=VERSION,mode=a.mode,model=a.model,dataset=a.dataset,peak_process_rss_mib=c6.rss(),rows=rr))

def paired(a,ctx):
    # Reuse the historical paired-archive reader rather than infer HDF5 structure.
    from rev09x6c6e_paired_reader_v1 import paired_suite
    suite=paired_suite()
    c6.dump(a.out/'paired_reader_provenance.json',suite.provenance)
    selected=a.ids or ['hill_left','hill_center','hill_right','two_hills','rotated_ridge']
    rr=[];vr=[];pr=[]
    for name in selected:
        path=a.gaussian_data if name in suite.GAUSSIAN_CASES else a.ood_data
        if name not in suite.GAUSSIAN_CASES+suite.OOD_CASES:raise ValueError('unknown paired case '+name)
        archive=suite.diag.H5Archive(path)
        try:d=archive.get_pair(name,sample_index=0)
        finally:archive.close()
        q,b,t=check_case(d['terrain_q'],d['b'],d['time']);flat,_,_=check_case(d['flat_q'],np.zeros_like(b),d['time'])
        folder=a.out/name;folder.mkdir();p,s=run_rollout(ctx,q[0],b,t);f,fs=run_rollout(ctx,flat[0],np.zeros_like(b),t)
        row=dict(case=name,model=a.model,dataset='paired',reference='historical paired native64 PyClaw',reference_hashes={'archive':c6.sha(path)},status='completed' if s['status']==fs['status']=='completed' else 'failed',terrain_last_time=s['last_time'],flat_last_time=fs['last_time'],seconds=s['seconds']+fs['seconds'],initial_terrain_flat_state_difference=norm(q[0]-flat[0]))
        if row['status']=='completed':
            row.update(rollout_scores(p,q,b,1.5),terrain_effect_rel_l2=stats(p-f,q-flat)['rel_l2'],terrain_effect_cosine=stats(p-f,q-flat)['cosine'],terrain_effect_gain=stats(p-f,q-flat)['gain']);np.savez_compressed(folder/'fields.npz',terrain_prediction=p,flat_prediction=f,terrain_reference=q,flat_reference=flat,time=t,bathymetry=b)
        rr.append(row);c6.csvout(a.out/'rollout_metrics.csv',rr)
        v,part=measure_fields(ctx,name,q,b,t,folder);vr+=v;pr+=part;c6.csvout(a.out/'vector_field_metrics.csv',vr);c6.csvout(a.out/'decomposition_metrics.csv',pr)
        print('PAIRED',name,a.model,row['status'],flush=True)
    c6.dump(a.out/'summary.json',dict(version=VERSION,mode=a.mode,model=a.model,dataset='paired',peak_process_rss_mib=c6.rss(),rows=rr,note='Trajectory terrain effect uses archived paired initial conditions; fixed-state bed-response diagnostic separately holds q fixed.'))

def report(a):
    sets=[c6.read(p/'summary.json') for p in a.inputs];rows=[r for s in sets for r in s['rows']];seen=set();refs={}
    for r in rows:
        k=(r['dataset'],r['case'],r['model']);rk=k[:2]
        if k in seen:raise ValueError('duplicate model/case')
        seen.add(k)
        if rk in refs and refs[rk]!=r['reference_hashes']:raise ValueError('reference mismatch')
        refs[rk]=r['reference_hashes']
    c6.csvout(a.out/'all_rollouts.csv',rows)
    summary=[]
    for ds in sorted({r['dataset'] for r in rows}):
        group=[r for r in rows if r['dataset']==ds];models=sorted({r['model'] for r in group});common=set.intersection(*[{r['case'] for r in group if r['model']==m and r['status']=='completed'} for m in models])
        for m in models:
            ar=[r for r in group if r['model']==m];ok=[r for r in ar if r['status']=='completed' and r['case'] in common];z=dict(dataset=ds,model=m,attempted=len(ar),completed=sum(r['status']=='completed' for r in ar),common_count=len(ok),common_cases=','.join(sorted(common)))
            for key in ('full_rel_l2','perturbation_rel_l2','final_velocity_rel_l2','median_warm_seconds','max_equilibrium_drift','terrain_effect_rel_l2'):
                vals=[r[key] for r in ok if r.get(key) is not None];z['mean_'+key]=statistics.mean(vals) if vals else None
            summary.append(z)
    c6.csvout(a.out/'paired_rollout_summary.csv',summary)
    improvements=[]
    for z in summary:
        for baseline in ('bathy_cfo','geo_cfo'):
            ref=next((r for r in summary if r['dataset']==z['dataset'] and r['model']==baseline),None)
            if ref is None or ref['model']==z['model']:continue
            for metric in ('full_rel_l2','perturbation_rel_l2','final_velocity_rel_l2','terrain_effect_rel_l2'):
                x,y=ref.get('mean_'+metric),z.get('mean_'+metric)
                if x is not None and x>0 and y is not None:improvements.append(dict(dataset=z['dataset'],baseline=baseline,model=z['model'],metric=metric,common_count=z['common_count'],baseline_error=x,model_error=y,percent_reduction=100*(x-y)/x))
    c6.csvout(a.out/'paired_improvements.csv',improvements)
    c6.csvout(a.out/'process_memory.csv',[dict(dataset=x['dataset'],model=x['model'],mode=x['mode'],peak_process_rss_mib=x.get('peak_process_rss_mib'),note='rollout-only isolated process' if x['mode']=='benchmark' else 'peak over all cases, vector-field and JVP diagnostics; not rollout-only memory') for x in sets])
    for name in ('vector_field_metrics','tangent_metrics','decomposition_metrics'):
        arr=[]
        for p,s in zip(a.inputs,sets):
            path=p/(name+'.csv')
            if path.is_file():
                with path.open() as f:arr.extend(dict(dataset=s['dataset'],**r) for r in csv.DictReader(f))
        c6.csvout(a.out/('all_'+name+'.csv'),arr)
        if name!='vector_field_metrics' and name!='tangent_metrics':continue
        groups={}
        for r in arr:
            key=tuple(r.get(k,'') for k in ('dataset','model','diagnostic','channel','region','direction'));groups.setdefault(key,[]).append(r)
        agg=[]
        for k,g in sorted(groups.items()):
            item=dict(zip(('dataset','model','diagnostic','channel','region','direction'),k));item['samples']=len(g)
            for metric in ('rel_l2','rmse','cosine','gain','max_abs_error'):
                vals=[float(r[metric]) for r in g if r.get(metric,'') not in ('',None)];item['mean_'+metric]=statistics.mean(vals) if vals else None
            agg.append(item)
        c6.csvout(a.out/(name+'_summary.csv'),agg)
    # Real field plots with identical channel-wise limits across methods and reference.
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for ds in sorted({s['dataset'] for s in sets}):
        candidates=[(p,s) for p,s in zip(a.inputs,sets) if s['dataset']==ds and s['mode'] in ('evaluate','paired')];requested=a.plot_case or {'id':'id_00','e5':'prospective_01','c5':'ood_03','paired':'hill_center'}.get(ds)
        arrays={}
        for p,s in candidates:
            f=p/requested/'vector_fields.npz'
            if f.is_file():
                with np.load(f,allow_pickle=False) as z:arrays[s['model']]={k:z[k] for k in z.files if k.startswith('t25_')}
        if not arrays:continue
        first=next(iter(arrays.values()))
        for kind,reference,channels in [('prediction','reference_dt4',range(3)),('bed_response','bed_reference',range(1,3))]:
            values=[('Reference',first['t25_'+reference])]+[(m,arrays[m]['t25_'+kind]) for m in MODELS if m in arrays]
            fig,ax=plt.subplots(len(channels),len(values),figsize=(3*len(values),2.8*len(channels)),squeeze=False,layout='constrained')
            for i,ch in enumerate(channels):
                lim=max(1e-10,max(float(np.max(abs(v[...,ch]))) for _,v in values));im=None
                for j,(m,v) in enumerate(values):
                    im=ax[i,j].imshow(v[...,ch].T,origin='lower',extent=(-2.5,2.5,-2.5,2.5),cmap='RdBu_r',vmin=-lim,vmax=lim);ax[i,j].set_title(m.replace('_',' ') if i==0 else '');ax[i,j].set_xlabel('x');ax[i,j].set_ylabel(('h_t','(hu)_t','(hv)_t')[ch]+' / y' if j==0 else 'y')
                fig.colorbar(im,ax=ax[i,:],shrink=.75)
            fig.suptitle(f'{ds}: {requested}, t=0.5, {kind.replace("_"," ")}')
            for ext in ('png','pdf'):fig.savefig(a.out/f'{ds}_{requested}_{kind}.{ext}',dpi=180)
            plt.close(fig)
        if 'tc_geo_cfo' in arrays:
            z=arrays['tc_geo_cfo']; terms=[('Reference derivative','reference_dt4'),('Submitted field','raw'),('Removed equilibrium bias','equilibrium_bias'),('Tangent replacement','tangent_replacement'),('Retained nonlinear remainder','nonlinear_remainder'),('Corrected field','tc')]
            fig,ax=plt.subplots(3,len(terms),figsize=(17,8),squeeze=False,layout='constrained')
            for ch in range(3):
                lim=max(1e-10,max(float(np.max(abs(z['t25_'+k][...,ch]))) for _,k in terms))
                for j,(title,k) in enumerate(terms):
                    im=ax[ch,j].imshow(z['t25_'+k][...,ch].T,origin='lower',extent=(-2.5,2.5,-2.5,2.5),cmap='RdBu_r',vmin=-lim,vmax=lim);ax[ch,j].set_title(title,fontsize=10) if ch==0 else None;ax[ch,j].set_xlabel('x');ax[ch,j].set_ylabel(('h_t','(hu)_t','(hv)_t')[ch]+' / y' if j==0 else 'y')
                fig.colorbar(im,ax=ax[ch,:],shrink=.75)
            fig.suptitle(f'{ds}: {requested}, t=0.5; TC = raw - equilibrium bias + tangent replacement')
            for ext in ('png','pdf'):fig.savefig(a.out/f'{ds}_{requested}_vector_field_decomposition.{ext}',dpi=180)
            plt.close(fig)
    c6.dump(a.out/'summary.json',dict(version=VERSION,rows=summary,notes=['Accuracy is conditional on common completed cases. Teacher-forced derivatives estimated from saved PyClaw snapshots; centered SWE is a separate diagnostic. Zero reference norms have undefined relative error.']))

def self_test(a):
    x=-2.5+(np.arange(64)+.5)*DX;X,Y=np.meshgrid(x,x,indexing='ij');b=.2*np.exp(-(X**2+Y**2));eq=eq_state(b.astype(np.float32)).astype(np.float64);q=np.stack([eq+(t**3)*np.ones_like(eq) for t in np.linspace(0,1,51)])
    checks={'dt4_cubic':bool(np.max(abs(temporal(q,25)-.75))<1e-12),'flat_source_zero':bool(np.max(abs(source(eq,np.zeros_like(b))))==0),'zero_norm_is_undefined':stats(eq*0,eq*0)['rel_l2'] is None,'identical_metric':stats(eq,eq)['rel_l2']==0,'case_shape':check_case(q,b,np.linspace(0,1,51))[0].shape==(51,64,64,3)}
    c6.dump(a.out/'summary.json',checks);assert all(checks.values());print('SELF TEST PASSED',len(checks))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',required=True,choices=('self-test','restore','evaluate','equilibrium','paired','benchmark','report'));p.add_argument('--dataset',choices=('id','e5','c5'),default='e5');p.add_argument('--model',choices=MODELS);p.add_argument('--bathy-checkpoint',type=Path,default=BASE);p.add_argument('--geo-checkpoint',type=Path);p.add_argument('--data',type=Path);p.add_argument('--pyclaw',type=Path);p.add_argument('--prior',type=Path);p.add_argument('--id-data',type=Path,default=Path('data/shallow_water_bathy/swe_bathy_64_id.h5'));p.add_argument('--gaussian-data',type=Path,default=Path('data/shallow_water_bathy/gaussian_counterfactual_64.h5'));p.add_argument('--ood-data',type=Path,default=Path('data/shallow_water_bathy/swe_bathy_ood_64.h5'));p.add_argument('--ids',nargs='+');p.add_argument('--repeats',type=int,default=0);p.add_argument('--out',type=Path,required=True);p.add_argument('--inputs',type=Path,nargs='+');p.add_argument('--plot-case');a=p.parse_args()
    if a.repeats<0:p.error('nonnegative repeats required')
    if a.mode in ('restore','evaluate','equilibrium','paired','benchmark') and not a.model:p.error('--model required')
    if a.mode in ('evaluate','equilibrium','benchmark') and a.dataset!='id' and not(a.data and a.pyclaw and a.prior):p.error('--data, --pyclaw, --prior required')
    if a.mode=='report' and not a.inputs:p.error('--inputs required')
    if a.out.exists() and any(a.out.iterdir()):p.error('output nonempty; use new suffix')
    a.out.mkdir(parents=True,exist_ok=True)
    {'self-test':self_test,'restore':worker,'evaluate':worker,'equilibrium':worker,'paired':worker,'benchmark':worker,'report':report}[a.mode](a)
if __name__=='__main__':main()
