#!/usr/bin/env python3
"""C6 CFO-centered audit and CPU benchmark. No training or model changes.
Run from CFO_official-main; each case/model runs in a fresh child process.
CFO reuses E4's frozen checkpoint and REV02I2 steps. PyClaw reuses E5 generator.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse, csv, hashlib, json, os, platform, resource, statistics, subprocess, sys, time

VERSION='REV09X6C6_CFO_v1'
CASES=['prospective_00','prospective_01','prospective_02','prospective_03']
CFO_MODELS=['original','fixed','tc_cfo']
PC_MODELS=['pyclaw_64','pyclaw_256']
ROOT=Path.cwd()

def read(p): return json.loads(Path(p).read_text())
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()
def csvout(p,rows):
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w',newline='') as f:
        if keys:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def rss():
    v=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return v/(1024**2) if sys.platform=='darwin' else v/1024

def sysinfo():
    import numpy as np
    def sysctl(key):
        try:return subprocess.check_output(['sysctl','-n',key],text=True,stderr=subprocess.DEVNULL).strip() if sys.platform=='darwin' else None
        except (OSError,subprocess.SubprocessError):return None
    return dict(platform=platform.platform(),machine=platform.machine(),hardware_model=sysctl('hw.model'),cpu_brand=sysctl('machdep.cpu.brand_string'),physical_memory_bytes=sysctl('hw.memsize'),python=platform.python_version(),numpy=np.__version__,executable=sys.executable,threads={k:os.getenv(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS','JAX_PLATFORMS')},peak_rss_definition='Maximum host process resident set, MiB; includes imports, setup, warmup and retained output. Not GPU allocation.')

def audit(a):
    rows=[]; cfgs=[]; code=[]
    for top in ('scripts','experiments','models','utils','checkpoints','results'):
        root=ROOT/top
        if not root.exists():continue
        for base,dirs,files in os.walk(root):
            bp=Path(base);dirs[:]=[d for d in dirs if d not in {'.git','__pycache__','.venv','venv'} and not (top=='results' and d=='pof_revision')]
            for name in files:
                p=bp/name; low=name.lower(); rel=str(p.relative_to(ROOT)); size=p.stat().st_size
                if p.suffix=='.py' and any(k in rel.lower() for k in ('bathy','cfo','geometry','ufno','swe')):
                    code.append(dict(path=rel,bytes=size,sha256=sha(p)))
                if top in ('results','checkpoints') and (low.endswith(('.msgpack','.ckpt','.safetensors')) or low in ('_checkpoint_metadata','_metadata','checkpoint','manifest.ocdbt')):
                    rows.append(dict(path=rel,bytes=size,sha256=sha(p) if size<=100_000_000 else 'not hashed: large file'))
                if top in ('results','checkpoints') and size<2_000_000 and (low in ('run_config.json','config.json','configuration.json','metrics.json','summary.json','training_log.json','train_log.json','history.json','metrics.csv','history.csv','training_history.csv','training_log.csv','train_log.csv') or 'timing' in low or 'memory' in low):
                    cfgs.append(dict(path=rel,bytes=size,sha256=sha(p)))
    # Record older reviewer performance artifacts without traversing large field archives.
    r=ROOT/'results/pof_revision'
    if r.exists():
        for folder in sorted(r.glob('REV05*'))+sorted(r.glob('REV06*'))+sorted(r.glob('REV07*')):
            for p in folder.glob('*'):
                if p.is_file() and p.suffix in ('.json','.csv') and p.stat().st_size<2_000_000:
                    cfgs.append(dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size,sha256=sha(p)))
    csvout(a.out/'checkpoint_inventory.csv',rows);csvout(a.out/'run_evidence_inventory.csv',cfgs);csvout(a.out/'source_inventory.csv',code)
    # Copy text configs/CSV for provenance (not large fields/checkpoints). Restrict to targeted runs and sizes.
    evidence=a.out/'evidence';evidence.mkdir();copied=[]
    for x in cfgs:
        p=ROOT/x['path']; low=x['path'].lower()
        if not any(k in low for k in ('bathy','cfo','geometry','ufno','rev05','rev06','rev07')):continue
        if p.stat().st_size>512_000:continue
        dest=evidence/x['path'];dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes());copied.append(x['path'])
    selected_names={'train_bathy_cfo.py','plot_final_cfo_vs_geometry_ufno.py','plot_wb_bed_diagnostics.py','evaluate_bathy_models.py','bathy_training.py','bathy_data.py','unet.py','unet2d.py','unet_2d.py','fno.py','geometry_ufno.py','run_bathy_cfo_ann.py','train_cfo.py','evaluate_cfo.py'}
    for p in [ROOT/'cfo.py',ROOT/'train.py',ROOT/'bathy_cfo.py',*[ROOT/r['path'] for r in code if Path(r['path']).name.lower() in selected_names]]:
        if p.is_file() and p.stat().st_size<512_000:
            dest=evidence/p.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes());copied.append(str(p.relative_to(ROOT)))
    dump(a.out/'summary.json',dict(version=VERSION,checkpoints=len(rows),source_files=len(code),evidence_files=copied,note='Inventory only. A checkpoint name is not proof of its architecture, loss, training split or epoch. Verify configuration and restore implementation before claiming a matched baseline.'))
    print('AUDIT',len(rows),'checkpoint entries;',len(copied),'evidence files')

def context(a,case):
    import numpy as np
    cfg=read(a.prior/'configuration.json'); m=read(a.data/'manifest.json');pm=read(a.pyclaw/'manifest.json')
    if cfg['data_sha256']!=sha(a.data/'manifest.json') or cfg['pyclaw_sha256']!=sha(a.pyclaw/'manifest.json'):raise ValueError('E5 reference manifest mismatch')
    if (m['coarse'],m['fine'])!=(64,256) or case not in cfg['cases']:raise ValueError('wrong grid/case')
    s=next(x for x in m['cases'] if x['case']==case);p=a.data/case/'targets.npz';h=cfg['reference_file_hashes'][case]
    if h['targets']!=sha(p):raise ValueError('target changed')
    with np.load(p,allow_pickle=False) as z: q0=z['reference'][0].copy();bed=z['bathymetry'].copy();ts=z['time'].copy()
    refs={}
    for n in (64,256):
        p=a.pyclaw/case/f'n{n}.npz'
        if h[f'pyclaw_{n}']!=sha(p):raise ValueError('PyClaw reference changed')
        with np.load(p,allow_pickle=False) as z:
            if not np.allclose(z['time'],ts,atol=1e-8,rtol=0) or not np.allclose(z['bathymetry'],bed,atol=1e-12,rtol=0) or not np.allclose(z['reference'][0],q0,atol=1e-12,rtol=0):raise ValueError('reference alignment')
            refs[n]=z['reference'].copy()
    if len(ts)!=51 or not np.allclose(ts,np.linspace(0,1,51),rtol=0,atol=1e-10):raise ValueError('unexpected time grid')
    return cfg,s,q0,bed,ts,refs,h

def metrics(q,ref,bed,s):
    import numpy as np
    eq=np.zeros_like(ref[0]);eq[...,0]=s['eta']-bed
    def rel(x,y):return float(np.linalg.norm(x-y)/np.linalg.norm(y)) if np.linalg.norm(y)>0 else None
    return dict(full_rel_l2=rel(q,ref),perturbation_rel_l2=rel(q-eq,ref-eq),final_velocity_rel_l2=rel(q[-1,...,1:]/q[-1,...,0,None],ref[-1,...,1:]/ref[-1,...,0,None]))

def worker(a):
    import numpy as np
    cfg,s,q0,bed,ts,refs,h=context(a,a.case);row=dict(version=VERSION,case=a.case,model=a.model,reference_hashes=h,**sysinfo());start=time.perf_counter()
    if a.model in CFO_MODELS:
        import rev02h_linearized_operator_v1 as hmod
        hmod.bootstrap()
        import jax,jax.numpy as jnp
        import rev02_equilibrium as base
        import rev02i2_tc_cfo_v1 as i2
        if jax.default_backend()!='cpu' or jax.__version__!='0.9.0' or jax.config.read('jax_enable_x64'):raise ValueError('expected CPU JAX 0.9.0 Float32')
        net,params,raw_info=base.load_model(SimpleNamespace(checkpoint=a.checkpoint or base.DEFAULT_CKPT,step=180))
        if raw_info['parameter_sha256']!=cfg['checkpoint_sha256'] or raw_info['parameter_sha256']!=i2.HASH:raise ValueError('checkpoint mismatch E5')
        _,steps=i2.build(net,params,jax,jnp,4)
        leaves=jax.tree_util.tree_leaves(params)
        info=dict(checkpoint_sha256=raw_info['parameter_sha256'],jax_version=jax.__version__,backend=jax.default_backend(),substeps=4,native_grid=64,parameter_count=int(sum(x.size for x in leaves)),parameter_bytes=int(sum(x.size*x.dtype.itemsize for x in leaves)),anchor='fixed eta=1.5',precision='Float32')
        row.update(info);b32=bed.astype(np.float32);eq=np.zeros_like(q0,dtype=np.float32);eq[...,0]=np.float32(1.5)-b32
        bj=jnp.asarray(b32);ej=jnp.asarray(eq);v0=jnp.asarray((q0-eq).astype(np.float32));step=steps[a.model]
        # Explicitly synchronize inputs before timing. Each trajectory starts from identical v0.
        jax.block_until_ready((bj,ej,v0))
        def run():
            v=v0;frames=[np.asarray(jax.device_get(v),dtype=np.float64)+eq]
            for t,tn in zip(ts[:-1],ts[1:]):
                v=step(v,jnp.float32(t),jnp.float32(tn-t),bj,ej)
                q=np.asarray(jax.device_get(v),dtype=np.float64)+eq
                if not np.isfinite(q).all() or q[...,0].min()<=0 or abs(q).max()>100:raise RuntimeError(f'inadmissible CFO output at {tn}')
                frames.append(q)
            return np.stack(frames)
        row['output_interval']=.02;row['timing_scope']='complete rollout with output transfer and assembly; cold includes first JIT; warm excludes first rollout'
    else:
        import rev02f_pyclaw_reference as pc
        import rev09x6b_closure_learning_v1 as b
        import rev09x6a_closure_oracle_v1 as a6
        n=int(a.model.split('_')[-1]);bn,qn=b.initial(s,n)
        stride=1 if n==64 else 4; requested=np.arange((len(ts)-1)*stride+1)*(.02/stride)
        if not np.allclose(a6.restrict(qn,64),q0,atol=1e-12,rtol=0):raise ValueError('PyClaw regenerated initial mismatch')
        if not np.allclose(a6.restrict(bn[...,None],64)[...,0],bed,atol=1e-12,rtol=0):raise ValueError('PyClaw regenerated bed mismatch')
        def run():
            q,tt,sec,settings=pc.run(bn,qn,requested)
            if not np.allclose(tt[::stride],ts,atol=1e-8,rtol=0):raise ValueError('output grid mismatch')
            return a6.restrict(q[::stride],64)
        row.update(output_interval=.02/stride,native_grid=n,timing_scope='complete PyClaw call with setup, outputs, host arrays and restriction; fine uses archived 0.005 output interval')
    row['setup_seconds']=time.perf_counter()-start
    tic=time.perf_counter();first=run();row['cold_seconds']=time.perf_counter()-tic
    durations=[];maxdiff=0.
    for _ in range(a.repeats):
        tic=time.perf_counter();q=run();durations.append(time.perf_counter()-tic)
        maxdiff=max(maxdiff,float(np.max(abs(q-first))))
        del q
    row['peak_process_rss_mib']=rss()
    row.update(status='completed',warm_seconds=durations,median_warm_seconds=statistics.median(durations),min_warm_seconds=min(durations),max_warm_seconds=max(durations),repeat_max_abs_difference=maxdiff,**metrics(first,refs[256],bed,s))
    # Compare to prior outputs, never substitute archive values for timings.
    if a.model in CFO_MODELS:
        p=a.prior/a.case/'fields.npz'
        if p.is_file():
            with np.load(p,allow_pickle=False) as z:old=z['cfo_'+a.model]
            row['archived_prediction_max_abs_difference']=float(np.max(abs(first-old)))
        else:row['archived_prediction_max_abs_difference']=None
    else:row['archived_prediction_max_abs_difference']=float(np.max(abs(first-refs[int(a.model.split('_')[-1])])))
    dump(a.out,row);print('BENCHMARK',a.case,a.model,row['median_warm_seconds'],flush=True)

def benchmark(a):
    rows=[];models=CFO_MODELS if a.mode=='cfo' else PC_MODELS
    for case in a.ids:
        for model in models:
            p=a.out/f'{case}_{model}.json'
            cmd=[sys.executable,str(Path(__file__).resolve()),'--mode','worker','--data',str(a.data),'--pyclaw',str(a.pyclaw),'--prior',str(a.prior),'--case',case,'--model',model,'--repeats',str(a.repeats),'--out',str(p)]
            if a.checkpoint:cmd+=['--checkpoint',str(a.checkpoint)]
            with (a.out/f'{case}_{model}.log').open('w') as log:
                status=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=False).returncode
            if status or not p.is_file():rows.append(dict(case=case,model=model,status='failed',returncode=status,reason='see child log'));print('FAILED',case,model,flush=True)
            else:rows.append(read(p));print('DONE',case,model,flush=True)
            csvout(a.out/'timings.csv',rows);dump(a.out/'summary.json',dict(version=VERSION,rows=rows,cases=a.ids,models=models,repeats=a.repeats,environment=sysinfo()))

def report(a):
    runs=[read(p/'summary.json') for p in a.inputs];rows=[r for x in runs for r in x['rows']]
    if any(x['cases']!=runs[0]['cases'] or x['repeats']!=runs[0]['repeats'] for x in runs):raise ValueError('case/repetition mismatch')
    if len({(r['case'],r['model']) for r in rows})!=len(rows):raise ValueError('duplicate case/model')
    hashes={}
    for r in rows:
        if r['status']=='completed':
            if r['case'] in hashes and hashes[r['case']]!=r['reference_hashes']:raise ValueError('reference mismatch')
            hashes[r['case']]=r['reference_hashes']
    csvout(a.out/'all_timings.csv',rows);summary=[]
    for model in dict.fromkeys(r['model'] for r in rows):
        rr=[r for r in rows if r['model']==model];ok=[r for r in rr if r['status']=='completed'];out=dict(model=model,attempted=len(rr),completed=len(ok))
        for k in ('median_warm_seconds','cold_seconds','setup_seconds','peak_process_rss_mib','full_rel_l2','perturbation_rel_l2','final_velocity_rel_l2','archived_prediction_max_abs_difference','parameter_count','parameter_bytes'):
            vals=[r[k] for r in ok if r.get(k) is not None];out['mean_'+k]=statistics.mean(vals) if vals else None
        summary.append(out)
    csvout(a.out/'performance_summary.csv',summary);dump(a.out/'summary.json',dict(version=VERSION,rows=summary,notes=['Compare CPU runs on same machine, but Python environments and precision may differ.','Fine PyClaw uses denser output schedule to reproduce E5.','Host peak RSS includes cold and warm runs; not GPU allocator usage.','No training-time estimate is inferred from inference.']))
    try:
        import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
        for r in summary:
            if r['completed']==r['attempted'] and r['mean_perturbation_rel_l2'] is not None:
                x=r['mean_median_warm_seconds'];y=100*r['mean_perturbation_rel_l2'];ax.scatter(x,y);ax.annotate(r['model'],(x,y),xytext=(4,5),textcoords='offset points')
        ax.set(xscale='log',xlabel='Mean of per-case median warm rollout time (s)',ylabel='Mean perturbation error (%)');ax.grid(alpha=.2)
        for ext in ('pdf','png'):fig.savefig(a.out/f'accuracy_cost.{ext}',dpi=200)
        plt.close(fig)
    except ImportError:pass

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',required=True,choices=('audit','cfo','pyclaw','worker','report'));p.add_argument('--out',type=Path,required=True);p.add_argument('--data',type=Path);p.add_argument('--pyclaw',type=Path);p.add_argument('--prior',type=Path);p.add_argument('--checkpoint',type=Path);p.add_argument('--ids',nargs='+',default=CASES);p.add_argument('--repeats',type=int,default=3);p.add_argument('--case');p.add_argument('--model',choices=CFO_MODELS+PC_MODELS);p.add_argument('--inputs',type=Path,nargs='+');a=p.parse_args()
    if a.repeats<1:p.error('positive repeat count')
    if a.mode in ('worker','cfo','pyclaw') and not(a.data and a.pyclaw and a.prior):p.error('data, pyclaw and prior required')
    if a.mode=='worker':
        if not a.case or not a.model:p.error('case and model required')
        worker(a);return
    if a.out.exists() and any(a.out.iterdir()):p.error('output nonempty: choose new suffix')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.mode=='report' and not a.inputs:p.error('inputs required')
    {'audit':audit,'cfo':benchmark,'pyclaw':benchmark,'report':report}[a.mode](a)
if __name__=='__main__':main()
