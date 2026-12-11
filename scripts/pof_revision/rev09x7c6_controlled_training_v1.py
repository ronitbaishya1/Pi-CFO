#!/usr/bin/env python3
"""Matched Geo-CFO base-training cost and finite-budget fine-grid comparison.
Run from repository root. Does not edit historical source or checkpoints.
"""
import argparse, ast, csv, hashlib, json, os, statistics, subprocess, sys, time
from pathlib import Path
import numpy as np

VERSION='REV09X7C6_v1'
SOURCE='scripts/train_geometry_wb_bathy_bed_pi_cfo.py'
SOURCE_SHA='f3f55100283515c86c9803a4d105e0960272dcb18baad98c1ab3db24ea9f2455'
SPLITS=('train','eval','test_id')

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False,default=str)+'\n')
def read(p): return json.loads(Path(p).read_text())
def csvwrite(p,rows):
    with Path(p).open('w',newline='') as f:
        if rows:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
        else: f.write('status\n')
def fresh(p):
    p=Path(p).resolve()
    if p.exists() and any(p.iterdir()):raise RuntimeError('Use a new output folder: '+str(p))
    p.mkdir(parents=True,exist_ok=True);return p
def data_path(n):return Path(f'data/shallow_water_bathy/swe_bathy_{n}_id.h5').resolve()
def restrict(x):
    x=np.asarray(x,dtype=np.float64); n=x.shape[-2]
    return x.reshape(*x.shape[:-3],n//2,2,n//2,2,x.shape[-1]).mean(axis=(-4,-2))
def prolong(x):
    x=np.asarray(x); n=x.shape[-2]; pos=np.clip((np.arange(2*n)+.5)/2-.5,0,n-1);i=pos.astype(int);j=np.minimum(i+1,n-1);w=pos-i
    s=[1]*x.ndim;s[-3]=2*n; w1=w.reshape(s); z=np.take(x,i,axis=-3)*(1-w1)+np.take(x,j,axis=-3)*w1
    s=[1]*x.ndim;s[-2]=2*n;w2=w.reshape(s);return np.take(z,i,axis=-2)*(1-w2)+np.take(z,j,axis=-2)*w2
def rel(a,b):
    a=np.asarray(a,np.float64);b=np.asarray(b,np.float64);d=np.linalg.norm(b.ravel());return float(np.linalg.norm(a.ravel())/d) if d>1e-14 else None

def audit(a):
    import h5py
    out=fresh(a.out); rows=[]; cross=[]; keys={}; hashes={str(n):sha(data_path(n)) for n in (64,128)}
    with h5py.File(data_path(64),'r') as f, h5py.File(data_path(128),'r') as g:
        for k in ('x_min','x_max','y_min','y_max','gravity','eta_inside','eta_outside'):
            if f.attrs[k]!=g.attrs[k]: raise ValueError('Different physical setting: '+k)
        for s in SPLITS:
            p,q=f[s],g[s]; n=len(p['q']); assert n==len(q['q'])
            for k in ('terrain_parameters','dam_radius','time'):
                if not np.array_equal(p[k][:],q[k][:]):raise ValueError('Unmatched '+s+'/'+k)
            keys[s]=[np.r_[p['terrain_parameters'][i],p['dam_radius'][i]] for i in range(n)]
            for i in range(n):
                b=p['bathymetry'][i];bf=g[s]['bathymetry'][i]; x=p['q'][i,0];y=g[s]['q'][i,0];
                assert x.shape==(64,64,3) and y.shape==(128,128,3)
                if not all(np.isfinite(v).all() for v in (b,bf,x,y)):raise ValueError('Nonfinite initial data')
                rows.append(dict(split=s,index=i,bed_restriction_abs_max=float(abs(b-restrict(bf)).max()),initial_restriction_abs_max=float(abs(x-restrict(y)).max()),initial_restriction_rel_l2=rel(x-restrict(y),restrict(y)),min_depth64=float(x[...,0].min()),min_depth128=float(y[...,0].min())))
        for i,s in enumerate(SPLITS):
            for t in SPLITS[i+1:]:
                for j,x in enumerate(keys[s]):
                    for k,y in enumerate(keys[t]):
                        if np.allclose(x,y,rtol=1e-7,atol=1e-7):cross.append(dict(split_a=s,index_a=j,split_b=t,index_b=k))
    csvwrite(out/'initial_restriction.csv',rows);csvwrite(out/'parameter_overlap.csv',cross)
    dump(out/'summary.json',dict(version=VERSION,matched_parameter_arrays=True,dataset_sha256=hashes,parameter_overlap_count=len(cross),cases=len(rows),note='Parameter overlap is a leakage warning, not a complete identity proof. Native initial states need not be exact cell-average restrictions.'))
    if cross: raise RuntimeError('Cross-split physical parameter overlap detected; inspect audit before training')
    print('MATCHED DATA AUDIT PASSED',len(rows),flush=True)

class Instrument(ast.NodeTransformer):
    def __init__(self):self.count={}
    def visit_Call(self,node):
        self.generic_visit(node)
        name=node.func.id if isinstance(node.func,ast.Name) else ''
        labels={'train_step_jit':'optimizer','prepare_training_batch':'batch_prepare','evaluate_rollout':'validation','save_train_state':'checkpoint_call','next':'batch_fetch'}
        if name not in labels:return node
        label=labels[name]
        if name=='evaluate_rollout' and node.lineno>1450:label='final_test'
        self.count[label]=self.count.get(label,0)+1
        return ast.copy_location(ast.Call(func=ast.Name(id='__profile_call',ctx=ast.Load()),args=[ast.Constant(label),node.func,*node.args],keywords=node.keywords),node)

def instrument(source):
    if sha(source)!=SOURCE_SHA:raise RuntimeError('Training source differs from audited pilot; do not patch blindly: '+str(source))
    tree=ast.parse(source.read_text());main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main'); visitor=Instrument();
    # Do not instrument nested loss/JIT definitions: instrument top-level main statements only.
    main.body=[visitor.visit(n) if not isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)) else n for n in main.body]
    assert visitor.count=={'batch_fetch':1,'batch_prepare':1,'optimizer':1,'validation':2,'checkpoint_call':2,'final_test':1},visitor.count
    main.body.extend(ast.parse('__export_best(best_state, args, best_epoch, parameter_count)').body)
    return compile(ast.fix_missing_locations(tree),str(source),'exec'),visitor.count

def child(a):
    import jax
    from flax import serialization
    out=a.out.resolve(); source=Path(SOURCE).resolve(); code,counts=instrument(source)
    events=out/'events.jsonl'; count={}
    def prof(label,fn,*args,**kwargs):
        start=time.perf_counter(); result=fn(*args,**kwargs)
        # JAX is asynchronous; wait for all returned device arrays, including updated state.
        if label in ('optimizer','batch_prepare','validation','final_test'):
            for x in jax.tree_util.tree_leaves(result):
                if hasattr(x,'block_until_ready'):x.block_until_ready()
        sec=time.perf_counter()-start;count[label]=count.get(label,0)+1
        row=dict(phase=label,call=count[label],seconds=sec)
        if label=='optimizer':row['total_loss']=float(result[1]);row['finite_loss']=bool(np.isfinite(row['total_loss']));row['total_loss']=row['total_loss'] if row['finite_loss'] else None
        with events.open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        print('PROFILE',row,flush=True)
        if label=='optimizer' and not row['finite_loss']:raise RuntimeError('Nonfinite training loss')
        return result
    def export(state,args,epoch,parameter_count):
        p=out/'best_params.msgpack';p.write_bytes(serialization.to_bytes(jax.device_get(state.params)))
        dump(out/'best_model.json',dict(best_update=int(epoch),parameter_count=int(parameter_count),args=vars(args),parameter_file_sha256=sha(p),backend=jax.default_backend(),jax_version=jax.__version__))
    sys.argv=[str(source),*a.training_args];sys.path.insert(0,str(source.parent));sys.path.insert(0,str(source.parent.parent));
    exec(code,{'__name__':'__main__','__file__':str(source),'__profile_call':prof,'__export_best':export})

def train(a):
    out=fresh(a.out); source=Path(SOURCE).resolve();_,counts=instrument(source); audit_summary=read(a.audit/'summary.json')
    if audit_summary['parameter_overlap_count'] or not audit_summary['matched_parameter_arrays']:raise RuntimeError('Dataset audit not accepted')
    dataset=data_path(a.resolution);digest=sha(dataset)
    if digest!=audit_summary['dataset_sha256'][str(a.resolution)]:raise RuntimeError('Dataset changed after audit')
    if a.updates<3 or a.eval_interval<1 or a.updates%a.eval_interval:raise ValueError('Need >=3 updates and eval interval dividing update count')
    if os.environ.get('JAX_PLATFORMS')!='cpu':raise RuntimeError('Set JAX_PLATFORMS=cpu for matched benchmark')
    args=['--dataset-path',str(dataset),'--architecture','geometry_ufno','--epochs',str(a.updates),'--eval-interval',str(a.eval_interval),'--batch-size','1','--spline-batch-size','2','--seed','0','--lr','1e-5','--modes1','12','--modes2','12','--width','64','--num-blocks','4','--num-u-blocks','2','--geometry-width','16','--geometry-depth','2','--lambda-pde','0.01','--lambda-bed','0.70','--lambda-wb','0.10','--gamma','1e-5','--wb-eta0','1.5','--gravity','1','--steps-per-segment','4','--ckpt-dir',str(out/'checkpoints'),'--results-dir',str(out/'training_results')]
    cfg=dict(version=VERSION,resolution=a.resolution,updates=a.updates,eval_interval=a.eval_interval,dataset_sha256=digest,source_sha256=sha(source),instrumentation_counts=counts,command=args,environment=dict(python=sys.version,executable=sys.executable,conda=os.environ.get('CONDA_DEFAULT_ENV'),threads={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS')}))
    dump(out/'configuration.json',cfg); print('TRAINING LOG',out/'training.log',flush=True)
    t=time.perf_counter()
    with (out/'training.log').open('wb') as log:
        p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'_child','--out',str(out),'--',*args],stdout=log,stderr=subprocess.STDOUT)
        try:_,status,usage=os.wait4(p.pid,0)
        except KeyboardInterrupt:p.terminate();_,status,usage=os.wait4(p.pid,0)
        p.returncode=os.waitstatus_to_exitcode(status)
    elapsed=time.perf_counter()-t; rss=usage.ru_maxrss/(2**20) if sys.platform=='darwin' else usage.ru_maxrss/1024
    events=[json.loads(x) for x in (out/'events.jsonl').read_text().splitlines()] if (out/'events.jsonl').exists() else []
    csvwrite(out/'phase_timings.csv',events);up=[x['seconds'] for x in events if x['phase']=='optimizer']; totals={k:sum(x['seconds'] for x in events if x['phase']==k) for k in {x['phase'] for x in events}}
    ok=p.returncode==0 and len(up)==a.updates and (out/'best_model.json').is_file() and (out/'training_results/metrics.npz').is_file()
    result=dict(**cfg,completed=ok,exit_code=p.returncode,wall_seconds=elapsed,peak_host_RSS_MiB=rss,first_optimizer_seconds=up[0] if up else None,warm_optimizer_median_seconds=statistics.median(up[1:]) if len(up)>1 else None,warm_optimizer_mean_seconds=statistics.mean(up[1:]) if len(up)>1 else None,phase_totals_seconds=totals,unattributed_seconds=elapsed-sum(totals.values()),note='First optimizer call includes compilation; later calls may also recompile. Checkpoint time measures original save call, not independent disk flush. Unattributed includes startup, output serialization, teardown. Timing adds explicit JAX synchronization.')
    if ok:
        with np.load(out/'training_results/metrics.npz',allow_pickle=False) as z:
            result.update(best_update=int(z['best_epoch']),validation_l2=float(z['best_validation_l2']),native_test_l2=float(z['test_relative_l2']))
    dump(out/'measurement.json',result);print('TRAINING COMPLETE' if ok else 'TRAINING FAILED',out,flush=True)
    if not ok:raise SystemExit(1)

def compare(a):
    import h5py, jax, jax.numpy as jnp
    from flax import serialization
    sys.path.insert(0,str(Path.cwd()));from models.geometry_ufno import GeometryUFNO2d
    out=fresh(a.out);runs={64:a.coarse,128:a.fine}; meta={n:read(p/'best_model.json') for n,p in runs.items()};m={n:read(p/'measurement.json') for n,p in runs.items()}
    if any(not x['completed'] for x in m.values()) or m[64]['updates']!=m[128]['updates'] or m[64]['eval_interval']!=m[128]['eval_interval'] or m[64]['environment']!=m[128]['environment']:raise ValueError('Incompatible training protocols')
    for n,p in runs.items():
        if m[n]['resolution']!=n or sha(data_path(n))!=m[n]['dataset_sha256'] or sha(p/'best_params.msgpack')!=meta[n]['parameter_file_sha256']:raise ValueError('Training artifact mismatch')
    for k in ('architecture','modes1','modes2','width','num_blocks','num_u_blocks','geometry_width','geometry_depth','seed','lr','lambda_pde','lambda_bed','lambda_wb','epochs','eval_interval','batch_size','spline_batch_size'):
        if meta[64]['args'][k]!=meta[128]['args'][k]:raise ValueError('Different training argument '+k)
    def make(n,target,canonical=False):
        v=meta[n]['args']; kw={k:v[k] for k in ('modes1','modes2','width','num_blocks','num_u_blocks','geometry_width','geometry_depth')};kw.update(num_channels=3,dx=5/target,dy=5/target,use_time=True)
        if canonical:kw.update(canonical_geometry_resolution=64,canonical_unet_resolution=64,canonical_downsample_mode='area',canonical_upsample_mode='linear',canonical_native_blend=0.,source_resolution_filter=None)
        model=GeometryUFNO2d(**kw);params=serialization.msgpack_restore((runs[n]/'best_params.msgpack').read_bytes());params=jax.tree_util.tree_map(jnp.asarray,params)
        def field(q,t,b):return model.apply({'params':params},q[None],jnp.reshape(t,(1,)),b[None])[0]
        @jax.jit
        def step(q,t,dt,b):
            h=dt/4
            def sub(i,x):
                tt=t+i*h;k1=field(x,tt,b);k2=field(x+h*k1/2,tt+h/2,b);k3=field(x+h*k2/2,tt+h/2,b);k4=field(x+h*k3,tt+h,b);return x+h*(k1+2*k2+2*k3+k4)/6
            return jax.lax.fori_loop(0,4,sub,q)
        return step
    variants={'coarse_native':make(64,64),'coarse_direct128':make(64,128),'coarse_canonical128':make(64,128,True),'fine_native128':make(128,128)}
    def rollout(fn,q0,b,t):
        q=jnp.asarray(q0,jnp.float32);bb=jnp.asarray(b,jnp.float32);pred=[np.asarray(q)];start=time.perf_counter()
        for k in range(len(t)-1):
            q=fn(q,jnp.float32(t[k]),jnp.float32(t[k+1]-t[k]),bb);x=np.asarray(q)
            if not np.isfinite(x).all() or x[...,0].min()<=0:return None,time.perf_counter()-start,k+1
            pred.append(x)
        return np.stack(pred),time.perf_counter()-start,len(t)-1
    rows=[]
    with h5py.File(data_path(64),'r') as f,h5py.File(data_path(128),'r') as g:
        p,q=f['test_id'],g['test_id'];t=q['time'][:];assert np.array_equal(t,p['time'][:]);assert len(p['q'])==len(q['q'])
        for i in range(len(q['q'])):
            if a.ids and i not in a.ids:continue
            r=q['q'][i];b=q['bathymetry'][i];r64=p['q'][i];b64=p['bathymetry'][i];eq=np.zeros_like(r[0]);eq[...,0]=1.5-b[...,0]
            preds={};cost={};failure={}
            for name,fn in variants.items():
                native=name=='coarse_native';z,sec,k=rollout(fn,r64[0] if native else r[0],b64 if native else b,t);preds[name]=z;cost[name]=sec;failure[name]=k;print('CASE',i,name,'completed' if z is not None else 'failed',flush=True)
            preds['coarse_linear128']=prolong(preds['coarse_native']) if preds['coarse_native'] is not None else None
            preds['pyclaw_linear128']=prolong(r64)
            for name,z in preds.items():
                if name=='coarse_native':continue
                rr=dict(case=i,method=name,status='completed' if z is not None else 'failed',seconds=cost.get(name),last_interval=failure.get(name),input='lifted coarse native' if 'linear' in name else 'native fine')
                if z is not None:rr.update(full_rel_l2=rel(z-r,r),perturbation_rel_l2=rel(z-r,r-eq),initial_rel_l2=rel(z[0]-r[0],r[0]),final_rel_l2=rel(z[-1]-r[-1],r[-1]))
                rows.append(rr)
            csvwrite(out/'comparison.csv',rows)
    dump(out/'summary.json',dict(version=VERSION,updates=m[64]['updates'],best_updates={str(n):meta[n]['best_update'] for n in runs},backend=jax.default_backend(),reference='native 128 ID PyClaw',note='Base training only; finite-budget checkpoints, not converged or original submitted model. Timing includes first JIT call. Linear baselines use native coarse initial state. RK4 positivity checked at saved output times.'))

def report(a):
    out=fresh(a.out); m=[read(p/'measurement.json') for p in a.inputs];rows=[]
    for x in m:
        r={k:x.get(k) for k in ('resolution','updates','eval_interval','completed','wall_seconds','peak_host_RSS_MiB','first_optimizer_seconds','warm_optimizer_median_seconds','warm_optimizer_mean_seconds','best_update','validation_l2','native_test_l2','unattributed_seconds')};r.update({k+'_seconds':v for k,v in x['phase_totals_seconds'].items()});rows.append(r)
    csvwrite(out/'training_summary.csv',rows); result=dict(version=VERSION,training=rows)
    if a.comparison:
        with (a.comparison/'comparison.csv').open() as f: rr=list(csv.DictReader(f))
        ids=sorted({r['case'] for r in rr});methods=sorted({r['method'] for r in rr});common=[i for i in ids if all(any(r['case']==i and r['method']==k and r['status']=='completed' for r in rr) for k in methods)];s=[]
        for k in methods:
            good=[r for r in rr if r['method']==k and r['case'] in common];s.append(dict(method=k,attempted=sum(r['method']==k for r in rr),completed=sum(r['method']==k and r['status']=='completed' for r in rr),common_cases=len(good),**{v:statistics.mean(float(r[v]) for r in good) if good else None for v in ('full_rel_l2','perturbation_rel_l2','initial_rel_l2','final_rel_l2')}))
        csvwrite(out/'accuracy_summary.csv',s);result['accuracy']=s
    dump(out/'summary.json',result)

def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='mode',required=True)
    q=s.add_parser('audit');q.add_argument('--out',type=Path,required=True);q.set_defaults(fn=audit)
    q=s.add_parser('train');q.add_argument('--out',type=Path,required=True);q.add_argument('--audit',type=Path,required=True);q.add_argument('--resolution',type=int,choices=(64,128),required=True);q.add_argument('--updates',type=int,default=20);q.add_argument('--eval-interval',type=int,default=10);q.set_defaults(fn=train)
    q=s.add_parser('_child');q.add_argument('--out',type=Path,required=True);q.add_argument('training_args',nargs=argparse.REMAINDER);q.set_defaults(fn=child)
    q=s.add_parser('compare');q.add_argument('--out',type=Path,required=True);q.add_argument('--coarse',type=Path,required=True);q.add_argument('--fine',type=Path,required=True);q.add_argument('--ids',type=int,nargs='+');q.set_defaults(fn=compare)
    q=s.add_parser('report');q.add_argument('--out',type=Path,required=True);q.add_argument('--inputs',type=Path,nargs='+',required=True);q.add_argument('--comparison',type=Path);q.set_defaults(fn=report)
    a=p.parse_args();
    if a.mode=='_child' and a.training_args and a.training_args[0]=='--':a.training_args.pop(0)
    a.fn(a)
if __name__=='__main__':main()
