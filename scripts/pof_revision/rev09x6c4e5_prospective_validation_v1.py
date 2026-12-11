#!/usr/bin/env python3
"""E5 prospective radial validation, with fixed models and a pre-run protocol.
Place beside E4 and all earlier scripts. No fitting. Existing solver functions
are reused; E4's manifest gate is extended in-process only to this exact plan.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse, json
import numpy as np
import rev09x6c4e4_frozen_benchmark_v1 as e4
from rev09x6c4e4_frozen_benchmark_v1 import c3,e3,b,fv,a6,write,table
VERSION='X6C4E5_v1'
SEED=2026122800
SUITE=[('hll2_64','baseline','raw'),('direct256','direct256','raw'),
       ('instantaneous','instantaneous','raw'),('tangent_memory','tangent_memory','raw'),
       ('direct256_global','direct256','global'),('tangent_memory_global','tangent_memory','global')]
SOURCES=(e4,c3,c3.old,e3,e3.c4,e3.c4.c,b,fv,a6,e4.d)

def read(path): return json.loads(path.read_text())
def sources(): return {x.__name__:b.digest(Path(x.__file__)) for x in SOURCES}|{'E5':b.digest(Path(__file__))}
def specs():
    out=[]
    for i in range(8):
        rng=np.random.default_rng(SEED+i)
        out.append(dict(case=f'prospective_{i:02d}',split='test',terrain=b.NAMES[i%4],
            eta=float(rng.uniform(1.15,1.65)),amp=float(rng.uniform(.18,.48)),radius=float(rng.uniform(.38,.68)),
            xc=float(rng.uniform(-.4,.4)),yc=float(rng.uniform(-.4,.4)),bed_amp=float(rng.uniform(.12,.30)),
            bx=float(rng.uniform(-.65,.65)),by=float(rng.uniform(-.65,.65)),sx=float(rng.uniform(.30,.60)),
            sy=float(rng.uniform(.30,.60)),angle=float(rng.uniform(-np.pi,np.pi))))
    return out

def fingerprint(s):
    # Compare actual physical parameters; ignore IDs and unused flat-bed parameters.
    keys=['terrain','eta','amp','radius','xc','yc']
    if s['terrain']!='flat':keys+=['bed_amp','bx','by','sx','sy','angle']
    return tuple(round(s[k],12) if isinstance(s[k],float) else s[k] for k in keys)

def same_specs(x,y):
    return len(x)==len(y) and all(a.keys()==z.keys() and all(
        abs(a[k]-z[k])<=1e-12 if isinstance(a[k],(float,int)) and isinstance(z[k],(float,int)) else a[k]==z[k]
        for k in a) for a,z in zip(x,y))

def weights(fit):
    f,w=e3.load_new(fit)
    return f,w,{p.name:b.digest(p) for p in [fit/'fit.json',*[fit/(k+'.npz') for k in e3.MODELS[1:]]]}

def plan(a):
    f,w,hashes=weights(a.fit);old=b.check_manifest(a.old_data);fresh=b.check_manifest(a.old_fresh)
    if b.digest(a.old_data/'manifest.json')!=f['training_manifest_sha256']:raise ValueError('original dataset mismatch')
    if not same_specs(fresh['cases'],e3.c4.c.fresh_specs()):raise ValueError('old fresh dataset mismatch')
    new=specs();prior=old['cases']+fresh['cases']
    if set(s['case'] for s in new)&set(s['case'] for s in prior):raise ValueError('ID overlap')
    if set(map(fingerprint,new))&set(map(fingerprint,prior)):raise ValueError('physical parameter overlap')
    if len(set(map(fingerprint,new)))!=len(new):raise ValueError('duplicate prospective cases')
    if (f['coarse'],f['fine'])!=(64,256) or f['time']!=old['time']:raise ValueError('unexpected fit protocol')
    p=dict(version=VERSION,seed=SEED,cases=new,coarse=64,fine=256,time=f['time'],
        prior_manifest_hashes={'original':b.digest(a.old_data/'manifest.json'),'fresh':b.digest(a.old_fresh/'manifest.json')},
        weights=hashes,source_hashes=sources(),suite=[list(x) for x in SUITE],cfo=list(e4.CFO),
        rho=.5,kappa=1.,hfrac=.1,tau=f['tau'],max_steps=20000,substeps=4,
        equilibrium=dict(terrains=list(b.NAMES),etas=[1.,1.5,2.],tfinal=20.,models=['baseline','direct256'],methods=['raw','global'],tol=1e-10),
        note='Predeclared prospective radial test. Same parameter ranges, no selection or retraining. Save this plan before generating references.')
    write(a.out/'protocol.json',p);print('FROZEN PROTOCOL',b.digest(a.out/'protocol.json'),flush=True)

def check(a):
    p=read(a.protocol);f,w,hashes=weights(a.fit)
    if p['version']!=VERSION or p['source_hashes']!=sources() or p['weights']!=hashes:raise ValueError('protocol/source/weight mismatch')
    if p['suite']!=[list(x) for x in SUITE] or p['cfo']!=list(e4.CFO) or p['seed']!=SEED or not same_specs(p['cases'],specs()):raise ValueError('protocol design changed')
    if (p['coarse'],p['fine'],p['time'])!=(f['coarse'],f['fine'],f['time']):raise ValueError('protocol grid or time mismatch')
    if (p['rho'],p['kappa'],p['hfrac'],p['tau'],p['max_steps'],p['substeps'])!=(.5,1.,.1,f['tau'],20000,4):raise ValueError('changed numerical settings')
    return p,f,w

def dataset_gate(a,p,f,w):
    m=b.check_manifest(a.data)
    if m['cases']!=p['cases'] or (m['coarse'],m['fine'],m['time'])!=(p['coarse'],p['fine'],p['time']):raise ValueError('not the frozen prospective manifest')
    if set(f['training_ids']+f['validation_ids'])&{s['case'] for s in m['cases']}:raise ValueError('training overlap')
    prior_hashes=set(f['case_hashes'].values())
    for s in m['cases']:
        audit=read(a.data/s['case']/'audit.json');target=a.data/s['case']/'targets.npz'
        if audit['target_sha256']!=b.digest(target) or audit['target_sha256'] in prior_hashes:raise ValueError('target hash mismatch/overlap '+s['case'])
    return m,f,w,True

def generate(a,p):
    old=b.specs
    try:
        b.specs=lambda pilot:p['cases']
        b.dataset(SimpleNamespace(out=a.out,coarse=64,fine=256,tfinal=p['time'][-1],pilot=False,ids=None))
    finally:b.specs=old
    write(a.out/'prospective_protocol.json',p)

def pyclaw(a,p,f,w):
    dataset_gate(a,p,f,w)
    b.pyclawref(SimpleNamespace(data=a.data,out=a.out,splits=['test'],ids=None,fine=256))
    write(a.out/'prospective_protocol.json',p)

def evaluate(a,p,f,w):
    dataset_gate(a,p,f,w)
    old_check=e3.check_eval;old_suite=e4.SUITE
    try:
        e3.check_eval=lambda x:dataset_gate(x,p,f,w);e4.SUITE=SUITE
        args=SimpleNamespace(mode=a.mode,data=a.data,fit=a.fit,pyclaw=a.pyclaw,out=a.out,splits=['test'],ids=a.ids,
            max_steps=p['max_steps'],replay_fine=False,no_plots=a.no_plots,no_fields=False,checkpoint=a.checkpoint,
            expected_backend='cpu',substeps=p['substeps'])
        e4.run(args)
    finally:e3.check_eval=old_check;e4.SUITE=old_suite
    cfg=read(a.out/'configuration.json');cfg.update(dataset_role='prospective radial holdout; smoke subset if ids supplied',prospective_protocol_sha256=b.digest(a.protocol))
    write(a.out/'configuration.json',cfg);s=read(a.out/'summary.json');s['configuration']=cfg;write(a.out/'summary.json',s)

def equilibrium(a,p,f,w):
    dataset_gate(a,p,f,w)
    old=e3.check_eval
    try:
        e3.check_eval=lambda x:dataset_gate(x,p,f,w)
        eq=p['equilibrium'];args=SimpleNamespace(data=a.data,fit=a.fit,out=a.out,terrains=eq['terrains'],etas=eq['etas'],
            models=eq['models'],methods=eq['methods'],tfinal=eq['tfinal'],rho=p['rho'],kappas=[p['kappa']],gammas=[1.],hfrac=p['hfrac'],max_steps=p['max_steps'])
        c3.equilibrium(args)
    finally:e3.check_eval=old
    write(a.out/'prospective_protocol.json',p)

def report(a,p):
    for r in a.inputs:
        c=read(r/'configuration.json')
        if c.get('prospective_protocol_sha256')!=b.digest(a.protocol) or c['cases']!=[s['case'] for s in p['cases']]:raise ValueError('report requires full frozen case matrix')
    e4.report(SimpleNamespace(inputs=a.inputs,out=a.out));write(a.out/'prospective_protocol.json',p)
    rows=read(a.out/'summary.json')['rows'];primary=[r for r in rows if r['reference']=='pyclaw_256' and r['model'] in ('hll2_64','direct256','direct256_global','cfo_original','cfo_tc_cfo','pyclaw_64','hll2_256')]
    table(a.out/'primary_summary.csv',primary)
    # All case errors remain available in E4-style all_metrics.csv; no failed cases imputed.
    print('PROSPECTIVE REPORT COMPLETE',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--mode',required=True,choices=['plan','generate','pyclaw','fv','cfo','equilibrium','report']);parser.add_argument('--out',type=Path,required=True);parser.add_argument('--fit',type=Path,required=True);parser.add_argument('--protocol',type=Path);parser.add_argument('--old-data',type=Path);parser.add_argument('--old-fresh',type=Path);parser.add_argument('--data',type=Path);parser.add_argument('--pyclaw',type=Path);parser.add_argument('--checkpoint',type=Path);parser.add_argument('--inputs',type=Path,nargs='+');parser.add_argument('--ids',nargs='+');parser.add_argument('--no-plots',action='store_true');a=parser.parse_args()
    if a.mode=='plan' and not(a.old_data and a.old_fresh):parser.error('plan requires old-data and old-fresh')
    if a.mode!='plan' and not a.protocol:parser.error('protocol required')
    if a.mode in ('pyclaw','fv','cfo','equilibrium') and not a.data:parser.error('data required')
    if a.mode in ('fv','cfo') and not a.pyclaw:parser.error('independent PyClaw references required')
    if a.mode=='report' and not a.inputs:parser.error('inputs required')
    if a.ids and (a.mode not in ('fv','cfo') or len(a.ids)!=1):parser.error('only one-case FV/CFO smoke subsets allowed')
    for path in [a.fit,a.old_data,a.old_fresh,a.data,a.pyclaw,a.protocol,*(a.inputs or [])]:
        if path and (path.resolve()==a.out.resolve() or path.resolve() in a.out.resolve().parents):parser.error('output inside input')
    if a.out.exists() and any(a.out.iterdir()) and a.mode!='generate':parser.error('output nonempty; use new suffix')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.mode=='plan':plan(a);return
    p,f,w=check(a)
    if a.mode=='generate':generate(a,p)
    elif a.mode=='pyclaw':pyclaw(a,p,f,w)
    elif a.mode in ('fv','cfo'):evaluate(a,p,f,w)
    elif a.mode=='equilibrium':equilibrium(a,p,f,w)
    else:report(a,p)
if __name__=='__main__':main()
