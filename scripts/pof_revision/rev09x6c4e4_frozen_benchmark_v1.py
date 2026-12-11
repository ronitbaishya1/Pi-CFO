#!/usr/bin/env python3
"""E4: frozen-model common benchmark. No fitting or selection on evaluation cases.
Run fv and cfo separately, then report. Reference data are used only for q(0)
and scoring. CFO uses the original REV02I2 checkpoint and RK4 implementation.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse, csv, json, time, platform, os
import numpy as np
import rev09x6c4e3c3_convex_admissibility_v1 as c3
from rev09x6c4e3c3_convex_admissibility_v1 import e3,b,fv,a6,d,write,table,plt
VERSION='X6C4E4_v1'
# Prespecified, not tuned on fresh or test. Global settings from E3C3.
SUITE=[('hll2_64','baseline','raw'),('direct256','direct256','raw'),
       ('instantaneous','instantaneous','raw'),('frozen_memory','frozen_memory','raw'),
       ('tangent_memory','tangent_memory','raw'),('direct256_global','direct256','global'),
       ('instantaneous_global','instantaneous','global'),('tangent_memory_global','tangent_memory','global')]
METRICS=('full_rel_l2','perturbation_rel_l2','inner_velocity_rel_l2')
CFO=('original','fixed','tc_cfo')

def meta(a,m,f,ids):
    return dict(version=VERSION,mode=a.mode,data_sha256=b.digest(a.data/'manifest.json'),fit_sha256=b.digest(a.fit/'fit.json'),
      pyclaw_sha256=b.digest(a.pyclaw/'manifest.json') if a.pyclaw else None,cases=ids,coarse=m['coarse'],fine=m['fine'],time=m['time'],
      platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,threads={k:os.getenv(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS')},
      source_hashes={x.__name__:b.digest(Path(x.__file__)) for x in (c3,e3,b,fv,a6)},
      global_settings=dict(rho=.5,kappa=1.,hfrac=.1),max_steps=a.max_steps,reference_note='Restricted HLL2 and PyClaw are separate numerical references; neither is exact. No retuning.')

def aligned(v,z,atol=1e-12):
    r=z['reference'];q=np.asarray(v['reference']);
    for k,tol in (('time',1e-8),('bathymetry',atol)):
        if np.shape(v[k])!=np.shape(z[k]) or not np.allclose(v[k],z[k],rtol=0,atol=tol):raise ValueError('reference mismatch '+k)
    if q.shape!=r.shape or not np.isfinite(q).all() or q[...,0].min()<=0 or not np.allclose(q[0],r[0],rtol=0,atol=atol):raise ValueError('reference state/initial mismatch')
    return q

def references(a,m,s,z,pm):
    r=z['reference'];aligned(z,z);refs={'hll2_256':r};pc={}
    if pm:
        for N in (m['coarse'],pm['fine']):
            p=a.pyclaw/s['case']/f'n{N}.npz';v=b.load(p);q=aligned(v,z);rec=[x for x in pm['cases'] if x['case']==s['case'] and x['resolution']==N]
            if len(rec)!=1:raise ValueError('missing/duplicate PyClaw metadata '+s['case'])
            pc[N]=(q,float(rec[0]['seconds']))
        refs['pyclaw_256']=pc[pm['fine']][0]
    return refs,pc

def score(rows,s,tag,q,st,refs,z,timing,grid):
    ts=z['time'];bed=z['bathymetry'];st=dict(st)
    if st['status']=='completed' and (q.shape!=z['reference'].shape or not np.isfinite(q).all() or q[...,0].min()<=0):st.update(status='failed',reason='invalid completed trajectory')
    for ref,r in refs.items():
        if (tag,ref) in (('hll2_256','hll2_256'),('pyclaw_256','pyclaw_256')):continue
        row=dict(case=s['case'],split=s['split'],terrain=s['terrain'],model=tag,reference=ref,native_grid=grid,timing_scope=timing,**st)
        if row['status']=='completed':
            row.update(b.measure(q,r,bed,s,ts));mass=np.sum(q[...,0],axis=(1,2));row['max_relative_mass_change']=float(np.max(abs(mass-mass[0]))/abs(mass[0]))
        rows.append(row)
    return st['status']=='completed'

def fine(a,s,z):
    audit=json.loads((a.data/s['case']/'audit.json').read_text());r=z['reference'];ts=z['time'];N=256
    if not a.replay_fine:
        st={k:audit[k] for k in ('seconds','relative_mass_defect','accepted_steps','rejected_steps','min_stage_depth') if k in audit}
        return r,dict(status='completed',last_time=float(ts[-1]),**st),'archived_fv_solver'
    bed,q0=b.initial(s,N)
    q,st,hist=fv.integrate(q0,bed,ts,'hll2');q=a6.restrict(q,64)
    mismatch=float(np.max(abs(q-r)))
    if mismatch>1e-10:raise ValueError('fine replay mismatch: '+str(mismatch))
    return q,dict(status='completed',last_time=float(ts[-1]),fine_replay_max_error=mismatch,**st),'current_fv_solver'

def fv_case(a,s,z,f,w,refs,pc,folder,rows):
    r=z['reference'];bed=z['bathymetry'];ts=z['time'];preds={}
    for tag,kind,method in SUITE:
        if kind=='baseline':
            t=time.perf_counter()
            try:q,st,hist=fv.integrate(r[0],bed,ts,'hll2');st.update(status='completed',last_time=float(ts[-1]));table(folder/(tag+'_mass.csv'),hist)
            except (FloatingPointError,RuntimeError) as exc:q=r[:1];st=dict(status='failed',reason=str(exc),seconds=time.perf_counter()-t)
            timing='current_fv_solver'
        else:
            dest=folder/tag;dest.mkdir();q,st,_=c3.evolve(r[0],bed,ts,w[kind],kind,f['tau'],method,.5,1.,.1,1.,dest,a.max_steps);timing='current_numpy_closure_solver_with_diagnostics'
        if st['status']=='completed' and st.get('relative_mass_defect',0)>1e-10:st.update(status='failed',reason='mass audit failed')
        if score(rows,s,tag,q,st,refs,z,timing,64):preds[tag]=q
        table(a.out/'metrics.csv',rows);print(s['case'],tag,st['status'],st.get('last_time'),flush=True)
    if pc or a.replay_fine:
        q,st,timing=fine(a,s,z);write(folder/'fine_hll2_timing.json',dict(timing_scope=timing,**st));score(rows,s,'hll2_256',q,st,refs,z,timing,256);preds['hll2_256']=q
    if pc:
        q,sec=pc[64];score(rows,s,'pyclaw_64',q,dict(status='completed',seconds=sec,last_time=float(ts[-1])),refs,z,'archived_pyclaw_solver',64);preds['pyclaw_64']=q
        # Fine PyClaw is a reference, not a zero-error competitor against itself.
        q,sec=pc[256];score(rows,s,'pyclaw_256',q,dict(status='completed',seconds=sec,last_time=float(ts[-1])),refs,z,'archived_pyclaw_solver',256);preds['pyclaw_256']=q
    return preds

def load_cfo(a):
    import rev02h_linearized_operator_v1 as h
    h.bootstrap()
    import jax,jax.numpy as jnp
    import rev02_equilibrium as base
    import rev02i2_tc_cfo_v1 as i2
    if jax.default_backend()!=a.expected_backend or jax.__version__!='0.9.0' or jax.config.read('jax_enable_x64'):raise RuntimeError('expected JAX 0.9.0 Float32 and requested backend')
    model,params,info=base.load_model(SimpleNamespace(checkpoint=a.checkpoint or base.DEFAULT_CKPT,step=180))
    if info['parameter_sha256']!=i2.HASH:raise ValueError('original checkpoint hash mismatch')
    _,steps=i2.build(model,params,jax,jnp,a.substeps)
    return jax,jnp,steps,dict(checkpoint_sha256=info['parameter_sha256'],jax_version=jax.__version__,backend=jax.default_backend(),substeps=a.substeps,anchor='fixed eta=1.5 for all methods',precision='Float32 inference; Float64 scoring')

def cfo_case(a,s,z,refs,folder,rows,ctx):
    jax,jnp,steps,_=ctx;r=z['reference'];ts=z['time'];bed=z['bathymetry'].astype(np.float32);eq=np.zeros_like(r[0],dtype=np.float32);eq[...,0]=np.float32(1.5)-bed
    preds={};bj=jnp.asarray(bed);ej=jnp.asarray(eq);v0=(r[0]-eq).astype(np.float32)
    for method in CFO:
        v=jnp.asarray(v0);frames=[np.asarray(v,dtype=np.float64)+eq];secs=[];status='completed';reason=None
        initerr=float(np.max(abs(frames[0]-r[0])))
        if initerr>1e-6:raise ValueError('CFO initial conversion mismatch')
        for t,tn in zip(ts[:-1],ts[1:]):
            tic=time.perf_counter();v=steps[method](v,jnp.float32(t),jnp.float32(tn-t),bj,ej);q=np.asarray(jax.device_get(v),dtype=np.float64)+eq;secs.append(time.perf_counter()-tic)
            if not np.isfinite(q).all() or q[...,0].min()<=0 or abs(q).max()>100:
                status='failed';reason='invalid output state (nonfinite, nonpositive depth or excessive magnitude)';break
            frames.append(q)
        q=np.stack(frames);st=dict(status=status,last_time=float(ts[len(q)-1]),seconds=float(sum(secs)),first_interval_seconds=float(secs[0]),warm_interval_seconds=float(np.median(secs[1:])) if len(secs)>1 else None,initial_conversion_max_error=initerr,min_output_depth=float(q[...,0].min()))
        if reason:st['reason']=reason
        tag='cfo_'+method
        if score(rows,s,tag,q,st,refs,z,'jax_RK4_intervals_including_possible_first_compile',64):preds[tag]=q
        table(a.out/'metrics.csv',rows);print(s['case'],tag,status,st['last_time'],flush=True)
    return preds

def run(a):
    m,f,w,fresh=e3.check_eval(a)
    if (m['coarse'],m['fine'])!=(64,256):raise ValueError('E4 fixed 64/256 grids')
    cases=[s for s in m['cases'] if s['split'] in a.splits and (not a.ids or s['case'] in a.ids)]
    ids=[s['case'] for s in cases]
    if not ids or (a.ids and set(ids)!=set(a.ids)):raise ValueError('no cases or missing requested IDs')
    pm=b.manifest(a.pyclaw) if a.pyclaw else None
    if pm and (pm['data_sha256']!=b.digest(a.data/'manifest.json') or pm['fine']!=256):raise ValueError('PyClaw manifest mismatch')
    cfg=meta(a,m,f,ids);cfg['dataset_role']='previously inspected fresh holdout' if fresh else 'original validation/test; test_01 is development diagnostic';cfg['reference_file_hashes']={}
    ctx=load_cfo(a) if a.mode=='cfo' else None
    if ctx:cfg.update(ctx[-1])
    write(a.out/'configuration.json',cfg);rows=[]
    for s in cases:
        z=e3.read_checked(a.data,s,f,fresh);refs,pc=references(a,m,s,z,pm);folder=a.out/s['case'];folder.mkdir()
        cfg['reference_file_hashes'][s['case']]={'targets':b.digest(a.data/s['case']/'targets.npz')}
        if pm:cfg['reference_file_hashes'][s['case']].update({f'pyclaw_{N}':b.digest(a.pyclaw/s['case']/f'n{N}.npz') for N in pc})
        preds=fv_case(a,s,z,f,w,refs,pc,folder,rows) if a.mode=='fv' else cfo_case(a,s,z,refs,folder,rows,ctx)
        table(a.out/'metrics.csv',rows);write(a.out/'configuration.json',cfg)
        if not a.no_fields:np.savez_compressed(folder/'fields.npz',time=z['time'],bathymetry=z['bathymetry'],**{'ref_'+k:v for k,v in refs.items()},**preds)
        if not a.no_plots and preds:
            key='pyclaw_256' if pm else 'hll2_256';vis={k:v for k,v in preds.items() if k!=key};b.plots(folder,dict(reference=refs[key],bathymetry=z['bathymetry']),vis,s,key+' restricted')
    write(a.out/'summary.json',dict(version=VERSION,rows=rows,configuration=cfg))

def average(rows,k):
    vals=[float(r[k]) for r in rows if r.get(k) not in (None,'') and np.isfinite(float(r[k]))];return float(np.mean(vals)) if vals else None

def summarize(rows):
    out=[]
    for ref in sorted({r['reference'] for r in rows}):
        rr=[r for r in rows if r['reference']==ref];models=list(dict.fromkeys(r['model'] for r in rr));ids=sorted({r['case'] for r in rr});by={(r['case'],r['model']):r for r in rr}
        if len(by)!=len(rr):raise ValueError('duplicate case/model/reference')
        if any((c,k) not in by for c in ids for k in models):raise ValueError('incomplete benchmark matrix; do not silently drop cases')
        common=[c for c in ids if all(by[c,k]['status']=='completed' for k in models)]
        for k in models:
            rs=[by[c,k] for c in ids];ok=[r for r in rs if r['status']=='completed'];pair=[c for c in ids if (c,'hll2_64') in by and by[c,k]['status']==by[c,'hll2_64']['status']=='completed'];rec=dict(reference=ref,model=k,attempted=len(rs),completed=len(ok),common_count=len(common),common_ids=';'.join(common),baseline_pair_count=len(pair),baseline_pair_ids=';'.join(pair),timing_scope=rs[0]['timing_scope'])
            for met in (*METRICS,'seconds','flux_retained_fraction','relative_mass_defect','max_relative_mass_change'):
                rec['completed_mean_'+met]=average(ok,met);rec['common_mean_'+met]=average([by[c,k] for c in common],met)
            for met in METRICS:
                pairs=[c for c in pair if by[c,k].get(met) not in (None,'') and by[c,'hll2_64'].get(met) not in (None,'')];x=average([by[c,k] for c in pairs],met);y=average([by[c,'hll2_64'] for c in pairs],met);rec['paired_count_'+met]=len(pairs);rec['paired_model_'+met]=x;rec['paired_baseline_'+met]=y;rec['paired_reduction_'+met]=1-x/y if x is not None and y not in (None,0) else None
            out.append(rec)
    return out

def paired_original(rows):
    output=[]
    for ref in sorted({r['reference'] for r in rows}):
        rr=[r for r in rows if r['reference']==ref];by={(r['case'],r['model']):r for r in rr};ids=sorted({r['case'] for r in rr})
        if not any(r['model']=='cfo_original' for r in rr):continue
        for model in dict.fromkeys(r['model'] for r in rr):
            pair=[c for c in ids if (c,model) in by and (c,'cfo_original') in by and by[c,model]['status']==by[c,'cfo_original']['status']=='completed']
            for met in METRICS:
                valid=[c for c in pair if by[c,model].get(met) not in (None,'') and by[c,'cfo_original'].get(met) not in (None,'')]
                x=average([by[c,model] for c in valid],met);y=average([by[c,'cfo_original'] for c in valid],met)
                output.append(dict(reference=ref,model=model,metric=met,paired_count=len(valid),paired_ids=';'.join(valid),original_mean=y,model_mean=x,relative_error_reduction=1-x/y if x is not None and y not in (None,0) else None))
    return output

def report(a):
    rows=[];cfgs=[]
    for root in a.inputs:
        cfg=json.loads((root/'configuration.json').read_text());summary=json.loads((root/'summary.json').read_text());cfgs.append(cfg);rows+=summary['rows']
    base=cfgs[0]
    for cfg in cfgs:
        for k in ('version','data_sha256','fit_sha256','pyclaw_sha256','cases','reference_file_hashes','time'):
            if cfg[k]!=base[k]:raise ValueError('cannot combine mismatched runs: '+k)
    rec=summarize(rows);table(a.out/'all_metrics.csv',rows);table(a.out/'paired_summary.csv',rec);table(a.out/'paired_vs_original_cfo.csv',paired_original(rows));table(a.out/'failures.csv',[r for r in rows if r['status']!='completed']);write(a.out/'summary.json',dict(version=VERSION,configurations=cfgs,rows=rec,note='No averaging failed predictions. Timings from archived PyClaw and JAX compile-inclusive runs are not directly comparable.'))
    for ref in sorted({r['reference'] for r in rec}):
        r=[v for v in rec if v['reference']==ref];labels=[v['model'] for v in r];fig,ax=plt.subplots(figsize=(10,4),layout='constrained');ax.bar(labels,[x['completed']/x['attempted']*100 for x in r]);ax.set(ylabel='Completed trajectories (%)',ylim=(0,105));ax.tick_params(axis='x',rotation=50,labelsize=8);d.save(fig,a.out,ref+'_completion')
        if r[0]['common_count']:
            fig,ax=plt.subplots(figsize=(10,4),layout='constrained');ax.bar(labels,[100*x['common_mean_perturbation_rel_l2'] if x['common_mean_perturbation_rel_l2'] is not None else np.nan for x in r]);ax.set(ylabel='Common-case perturbation error (%)');ax.tick_params(axis='x',rotation=50,labelsize=8);d.save(fig,a.out,ref+'_common_error')
            fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
            for x in r:
                v=x['common_mean_seconds'];err=x['common_mean_perturbation_rel_l2']
                if v and err is not None:ax.scatter(v,100*err);ax.annotate(x['model'],(v,100*err),fontsize=7)
            ax.set(xscale='log',xlabel='Mean recorded seconds (mixed timing scopes)',ylabel='Common-case perturbation error (%)',title='Descriptive only — see timing_scope');d.save(fig,a.out,ref+'_recorded_cost')
    print('REPORT',len(rows),'reference-model-case rows',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=('fv','cfo','report'),required=True);p.add_argument('--data',type=Path);p.add_argument('--fit',type=Path);p.add_argument('--pyclaw',type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--inputs',type=Path,nargs='+');p.add_argument('--splits',nargs='+',choices=('val','test'),default=['test']);p.add_argument('--ids',nargs='+');p.add_argument('--max-steps',type=int,default=20000);p.add_argument('--replay-fine',action='store_true');p.add_argument('--no-plots',action='store_true');p.add_argument('--no-fields',action='store_true');p.add_argument('--checkpoint',type=Path);p.add_argument('--expected-backend',choices=('cpu','mps'),default='cpu');p.add_argument('--substeps',type=int,default=4);a=p.parse_args()
    if a.mode=='report' and not a.inputs:p.error('--inputs required')
    if a.mode!='report' and not(a.data and a.fit):p.error('--data and --fit required')
    if a.max_steps<1 or a.substeps<4:p.error('invalid step budget/substeps')
    for path in [a.data,a.fit,a.pyclaw,*(a.inputs or [])]:
        if path and (a.out.resolve()==path.resolve() or path.resolve() in a.out.resolve().parents):p.error('output inside input')
    if a.out.exists() and any(a.out.iterdir()):p.error('output not empty; choose new suffix')
    a.out.mkdir(parents=True,exist_ok=True);report(a) if a.mode=='report' else run(a)
if __name__=='__main__':main()
