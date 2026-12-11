#!/usr/bin/env python3
"""C5: predeclared matched shape/momentum generalization tests. No training.
Uses E4 frozen rollout code and existing HLL2/PyClaw reference solvers.
Targets here are reference-only (no closure training labels). Radial propagation
metrics are deliberately replaced with shape-independent metrics.
"""
from pathlib import Path
from types import SimpleNamespace
from contextlib import contextmanager
import argparse, json
import numpy as np
import rev09x6c4e5_prospective_validation_v1 as e5
from rev09x6c4e5_prospective_validation_v1 import e4,e3,b,fv,a6,write,table
VERSION='X6C5_v1'
SUITE=[('hll2_64','baseline','raw'),('direct256','direct256','raw'),('direct256_global','direct256','global'),('tangent_memory','tangent_memory','raw')]
METRICS=('full_rel_l2','perturbation_rel_l2','inner_velocity_rel_l2','final_velocity_rel_l2','momentum_rel_l2','surface_perturbation_rel_l2')
ORIG_INITIAL=b.initial

def read(p):return json.loads(p.read_text())
def specs():
    # Explicit design, not optimized using any outcome. Area-preserving aspect ratio 2.25.
    out=[]
    for g,terrain in enumerate(('gaussian','ridge')):
        base=dict(split='test',terrain=terrain,eta=(1.42,1.58)[g],amp=(.32,.38)[g],radius=(.50,.56)[g],xc=(-.22,.24)[g],yc=(.18,-.16)[g],bed_amp=(.21,.26)[g],bx=(.30,-.35)[g],by=(-.25,.26)[g],sx=(.42,.37)[g],sy=(.51,.55)[g],angle=(.34,-.71)[g])
        for j in range(4):
            ellipse=j>=2;moving=j%2==1
            out.append(dict(base,case=f'ood_{g*4+j:02d}',shape='ellipse' if ellipse else 'circle',moving=moving,aspect=2.25 if ellipse else 1.,shape_angle=(.61,-.53)[g],momentum_peak=(.14,.16)[g] if moving else 0.,momentum_width=.60,momentum_angle=(.45,2.20)[g]))
    return out

def initial(s,n):
    # Reuse the exact archived cell-average terrain representation. Replace only the IC.
    bed,q=ORIG_INITIAL(s,n)
    N=2048
    if N%n:raise ValueError('unaligned grid')
    x=-2.5+(np.arange(N)+.5)*5/N;X=x[:,None]-s['xc'];Y=x[None,:]-s['yc']
    def avg(z):return z.reshape(n,N//n,n,N//n).mean((1,3),dtype=np.float64)
    if s['shape']=='ellipse':
        c=np.cos(s['shape_angle']);d=np.sin(s['shape_angle']);A=s['radius']*np.sqrt(s['aspect']);B=s['radius']/np.sqrt(s['aspect'])
        xx=c*X+d*Y;yy=-d*X+c*Y
        q[...,0]=s['eta']-bed+s['amp']*avg((xx/A)**2+(yy/B)**2<=1.)
    if s['moving']:
        envelope=avg(np.exp(-.5*(X*X+Y*Y)/s['momentum_width']**2))
        q[...,1]=s['momentum_peak']*np.cos(s['momentum_angle'])*envelope
        q[...,2]=s['momentum_peak']*np.sin(s['momentum_angle'])*envelope
    fv.check(q);return bed,q

def source_hashes():
    return e5.sources()|{'C5':b.digest(Path(__file__))}

def plan(a):
    old=read(a.e5_protocol);f,w,hashes=e5.weights(a.fit)
    if old['version']!=e5.VERSION or old['weights']!=hashes:raise ValueError('E5 weights changed')
    if old['source_hashes']!=e5.sources():raise ValueError('E5 sources changed; audit before proceeding')
    if (old['coarse'],old['fine'],old['rho'],old['kappa'],old['hfrac'],old['substeps'])!=(64,256,.5,1.,.1,4):raise ValueError('unexpected E5 protocol')
    if (old['coarse'],old['fine'],old['time'])!=(f['coarse'],f['fine'],f['time']):raise ValueError('time/grid changed')
    p=dict(version=VERSION,e5_protocol_sha256=b.digest(a.e5_protocol),weights=hashes,source_hashes=source_hashes(),cases=specs(),coarse=64,fine=256,time=old['time'],suite=[list(v) for v in SUITE],cfo=list(e4.CFO),metrics=list(METRICS),rho=.5,kappa=1.,hfrac=.1,substeps=4,max_steps=old['max_steps'],tau=f['tau'],note='Two terrain blocks with matched circle/ellipse and rest/moving comparisons. No tuning; fully wet, not a wet/dry test.')
    write(a.out/'protocol.json',p);print('FROZEN C5 PROTOCOL',b.digest(a.out/'protocol.json'),flush=True)

def check(a):
    p=read(a.protocol);f,w,hashes=e5.weights(a.fit)
    if p['version']!=VERSION or p['source_hashes']!=source_hashes() or p['weights']!=hashes:raise ValueError('protocol/source/weight mismatch')
    if not e5.same_specs(p['cases'],specs()) or p['suite']!=[list(v) for v in SUITE] or p['cfo']!=list(e4.CFO) or p['metrics']!=list(METRICS):raise ValueError('changed benchmark design')
    if (p['coarse'],p['fine'],p['time'],p['rho'],p['kappa'],p['hfrac'],p['substeps'],p['max_steps'],p['tau'])!=(64,256,f['time'],.5,1.,.1,4,20000,f['tau']):raise ValueError('changed numerical settings')
    return p,f,w

def initial_audit(s,bc,qc,bf,qf):
    err=float(max(np.max(abs(a6.restrict(bf[...,None],64)[...,0]-bc)),np.max(abs(a6.restrict(qf,64)-qc))))
    if err>1e-12:raise ValueError('initial restriction mismatch')
    if bool(np.any(qc[...,1:]!=0))!=s['moving']:raise ValueError('initial momentum mismatch')
    dx=5/64;gx,gy=np.gradient(bc,dx,dx)
    return dict(case=s['case'],terrain=s['terrain'],shape=s['shape'],moving=s['moving'],initial_restriction_max=err,initial_min_depth=float(qc[...,0].min()),initial_max_speed=float(np.linalg.norm(qc[...,1:]/qc[...,0,None],axis=-1).max()),excess_water_volume=float(np.sum(qc[...,0]+bc-s['eta'])*dx*dx),analytic_excess_volume=float(s['amp']*np.pi*s['radius']**2),max_bed_height=float(bc.max()),max_discrete_bed_slope=float(np.hypot(gx,gy).max()))

def selftest(a,p):
    rows=[]
    for s in p['cases']:
        bc,qc=initial(s,64);bf,qf=initial(s,256);rows.append(initial_audit(s,bc,qc,bf,qf))
    for i in (0,4):
        r=rows[i:i+4];vol=np.array([z['excess_water_volume'] for z in r]);
        if np.ptp(vol)/vol[0]>0.002:raise ValueError('matched-volume error exceeds 0.2%')
        if r[0]['initial_max_speed']!=0 or r[2]['initial_max_speed']!=0:raise ValueError('rest controls failed')
    table(a.out/'initial_checks.csv',rows);write(a.out/'summary.json',dict(status='passed',rows=rows));print('INITIAL CHECKS PASSED',len(rows),flush=True)

def generate(a,p):
    # Preserve E4-compatible manifest and audit layout, but do not compute training labels.
    m=dict(version=b.VERSION,coarse=64,fine=256,time=p['time'],pilot=False,cases=p['cases'],backbone_sha256=b.digest(Path(fv.__file__)),closure_sha256=b.digest(Path(a6.__file__)),purpose='C5 reference-only; no training labels',protocol_sha256=b.digest(a.protocol))
    mp=a.out/'manifest.json'
    if mp.exists() and read(mp)!=m:raise ValueError('existing manifest mismatch')
    write(mp,m);ts=np.asarray(p['time']);rows=[]
    for s in p['cases']:
        dest=a.out/s['case'];dest.mkdir(exist_ok=True);target=dest/'targets.npz';native=dest/'native.npz';audit=dest/'audit.json'
        if audit.exists():
            rec=read(audit)
            if rec['target_sha256']!=b.digest(target) or rec['native_sha256']!=b.digest(native):raise ValueError('resume hash mismatch')
        else:
            bc,qc=initial(s,64);bf,qf=initial(s,256);rec=initial_audit(s,bc,qc,bf,qf)
            q,st,hist=fv.integrate(qf,bf,ts,'hll2');ref=a6.restrict(q,64)
            if st['relative_mass_defect']>1e-10 or not np.allclose(ref[0],qc,atol=1e-12,rtol=0):raise ValueError('reference audit failed')
            np.savez_compressed(target,reference=ref,bathymetry=bc,time=ts);np.savez_compressed(native,prediction=q,bathymetry=bf,time=ts)
            table(dest/'mass.csv',hist);rec.update(st,target_sha256=b.digest(target),native_sha256=b.digest(native));write(audit,rec)
        rows.append(rec);table(a.out/'dataset_metrics.csv',rows);print('DATA',s['case'],flush=True)
    write(a.out/'summary.json',dict(status='completed',count=len(rows),rows=rows));write(a.out/'ood_protocol.json',p)

def gate(a,p,f,w):
    m=b.check_manifest(a.data)
    if m['cases']!=p['cases'] or m['protocol_sha256']!=b.digest(a.protocol) or (m['coarse'],m['fine'],m['time'])!=(64,256,p['time']):raise ValueError('C5 dataset mismatch')
    for s in m['cases']:
        folder=a.data/s['case'];z=read(folder/'audit.json');h=b.digest(folder/'targets.npz')
        if h!=z['target_sha256'] or h in set(f['case_hashes'].values()):raise ValueError('target hash mismatch/overlap')
    return m,f,w,True

def pyclaw(a,p,f,w):
    gate(a,p,f,w)
    old=b.initial
    try:
        b.initial=initial;b.pyclawref(SimpleNamespace(data=a.data,out=a.out,splits=['test'],ids=None,fine=256))
    finally:b.initial=old
    m=read(a.out/'manifest.json')
    for rec in m['cases']:
        dest=a.out/rec['case']/f"n{rec['resolution']}.npz";rec['sha256']=b.digest(dest)
        e4.aligned(b.load(dest),b.load(a.data/rec['case']/'targets.npz'))
    write(a.out/'manifest.json',m);write(a.out/'ood_protocol.json',p)

def measure(q,r,bed,s,ts):
    # Same global state/perturbation definitions as E5. Inner circle is a fixed
    # equivalent-radius ROI, not a radial propagation diagnostic for ellipses.
    n=len(bed);x=-2.5+(np.arange(n)+.5)*5/n;X,Y=np.meshgrid(x,x,indexing='ij');mask=np.hypot(X-s['xc'],Y-s['yc'])<=s['radius']
    u=q[-1,...,1:]/q[-1,...,0,None];v=r[-1,...,1:]/r[-1,...,0,None]
    norm=b.norm;ratio=e4.d.ratio
    return dict(full_rel_l2=b.rel(q,r),perturbation_rel_l2=ratio(norm(q-r),norm(r-b.eq(bed,s['eta']))),inner_velocity_rel_l2=b.rel(u[mask],v[mask]),final_velocity_rel_l2=b.rel(u,v),momentum_rel_l2=b.rel(q[...,1:],r[...,1:]),surface_perturbation_rel_l2=ratio(norm(q[...,0]-r[...,0]),norm(r[...,0]+bed-s['eta'])))

def evaluate(a,p,f,w):
    gate(a,p,f,w);pm=read(a.pyclaw/'manifest.json')
    if pm['data_sha256']!=b.digest(a.data/'manifest.json') or read(a.pyclaw/'ood_protocol.json')!=p:raise ValueError('PyClaw protocol mismatch')
    for s in p['cases']:
        for N in (64,256):
            rec=[r for r in pm['cases'] if r['case']==s['case'] and r['resolution']==N]
            if len(rec)!=1 or rec[0]['sha256']!=b.digest(a.pyclaw/s['case']/f'n{N}.npz'):raise ValueError('PyClaw hash mismatch')
    old_check=e3.check_eval;old_suite=e4.SUITE;old_measure=b.measure
    try:
        e3.check_eval=lambda x:gate(x,p,f,w);e4.SUITE=SUITE;b.measure=measure
        e4.run(SimpleNamespace(mode=a.mode,data=a.data,fit=a.fit,pyclaw=a.pyclaw,out=a.out,splits=['test'],ids=a.ids,max_steps=p['max_steps'],replay_fine=False,no_plots=True,no_fields=False,checkpoint=a.checkpoint,expected_backend='cpu',substeps=4))
    finally:e3.check_eval=old_check;e4.SUITE=old_suite;b.measure=old_measure
    cfg=read(a.out/'configuration.json');cfg.update(dataset_role='C5 matched shape/momentum generalization; no tuning',ood_protocol_sha256=b.digest(a.protocol),metric_definitions=list(METRICS));write(a.out/'configuration.json',cfg);s=read(a.out/'summary.json');s['configuration']=cfg;write(a.out/'summary.json',s)

def report(a,p):
    from matplotlib import pyplot as plt
    byspec={s['case']:s for s in p['cases']};rows=[]
    for root in a.inputs:
        cfg=read(root/'configuration.json')
        if cfg.get('ood_protocol_sha256')!=b.digest(a.protocol) or cfg['cases']!=list(byspec):raise ValueError('report requires complete C5 case matrix')
        rows+=read(root/'summary.json')['rows']
    old=e4.METRICS
    try:e4.METRICS=METRICS;e4.report(SimpleNamespace(inputs=a.inputs,out=a.out))
    finally:e4.METRICS=old
    # Per-condition group averages, including completion counts; pair comparisons
    # computed only for jointly completed cases. Two terrain blocks per group.
    groups=[]
    for ref in ('hll2_256','pyclaw_256'):
        rr=[r for r in rows if r['reference']==ref];modelnames=list(dict.fromkeys(r['model'] for r in rr));idx={(r['case'],r['model']):r for r in rr}
        for shape in ('circle','ellipse'):
            for moving in (False,True):
                ids=[s['case'] for s in p['cases'] if s['shape']==shape and s['moving']==moving]
                for model in modelnames:
                    z=[idx[c,model] for c in ids];ok=[r for r in z if r['status']=='completed'];rec=dict(reference=ref,shape=shape,moving=moving,model=model,attempted=len(z),completed=len(ok))
                    for k in METRICS:
                        pair=[c for c in ids if idx[c,model]['status']==idx[c,'hll2_64']['status']=='completed' and idx[c,model].get(k) is not None and idx[c,'hll2_64'].get(k) is not None];x=e4.average([idx[c,model] for c in pair],k);y=e4.average([idx[c,'hll2_64'] for c in pair],k);rec['mean_'+k]=e4.average(ok,k);rec['paired_count_'+k]=len(pair);rec['paired_reduction_'+k]=1-x/y if x is not None and y not in (None,0) else None
                    groups.append(rec)
    table(a.out/'condition_summary.csv',groups);write(a.out/'ood_protocol.json',p)
    # Common color scales across methods for the same case and variable.
    for s in p['cases']:
        case=s['case'];fields={}
        for root in a.inputs:fields.update(b.load(root/case/'fields.npz'))
        keys=[k for k in ('ref_pyclaw_256','cfo_original','cfo_tc_cfo','hll2_64','direct256','direct256_global','tangent_memory','pyclaw_64') if k in fields];bed=fields['bathymetry'];folder=a.out/case;folder.mkdir(exist_ok=True)
        for frame,label in [(0,'initial'),(-1,'final')]:
            eta=[fields[k][frame,...,0]+bed-s['eta'] for k in keys];speed=[np.linalg.norm(fields[k][frame,...,1:]/fields[k][frame,...,0,None],axis=-1) for k in keys]
            for arr,name in ((eta,'surface_perturbation'),(speed,'speed')):
                fig,axs=plt.subplots(2,4,figsize=(10,5.4),layout='constrained');vmax=max(1e-12,max(float(abs(v).max()) for v in arr));active=[]
                for ax in axs.flat:ax.set_visible(False)
                for ax,k,v in zip(axs.flat,keys,arr):
                    ax.set_visible(True);active.append(ax);im=ax.imshow(v.T,origin='lower',extent=(-2.5,2.5,-2.5,2.5),cmap='RdBu_r' if name.startswith('surface') else 'viridis',vmin=-vmax if name.startswith('surface') else 0,vmax=vmax);ax.set(title=k,xlabel='x',ylabel='y');ax.set_aspect('equal')
                fig.colorbar(im,ax=active,shrink=.8,label=name.replace('_',' '));e4.d.save(fig,folder,f'{label}_{name}')
    print('C5 REPORT COMPLETE',flush=True)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode',required=True,choices=('plan','self-test','generate','pyclaw','fv','cfo','report'));parser.add_argument('--out',type=Path,required=True);parser.add_argument('--fit',type=Path,required=True);parser.add_argument('--e5-protocol',type=Path);parser.add_argument('--protocol',type=Path);parser.add_argument('--data',type=Path);parser.add_argument('--pyclaw',type=Path);parser.add_argument('--inputs',nargs='+',type=Path);parser.add_argument('--ids',nargs='+');parser.add_argument('--checkpoint',type=Path);a=parser.parse_args()
    if a.mode=='plan' and not a.e5_protocol:parser.error('--e5-protocol required')
    if a.mode!='plan' and not a.protocol:parser.error('--protocol required')
    if a.mode in ('pyclaw','fv','cfo') and not a.data:parser.error('--data required')
    if a.mode in ('fv','cfo') and not a.pyclaw:parser.error('--pyclaw required')
    if a.mode=='report' and (not a.inputs or len(a.inputs)!=2):parser.error('two complete FV/CFO inputs required')
    if a.ids and (a.mode not in ('fv','cfo') or len(a.ids)!=1):parser.error('one-case smoke only')
    for path in [a.fit,a.e5_protocol,a.protocol,a.data,a.pyclaw,*(a.inputs or [])]:
        if path and (a.out.resolve()==path.resolve() or path.resolve() in a.out.resolve().parents):parser.error('output inside input')
    if a.out.exists() and any(a.out.iterdir()) and a.mode!='generate':parser.error('output nonempty; use new suffix')
    a.out.mkdir(parents=True,exist_ok=True)
    if a.mode=='plan':plan(a);return
    p,f,w=check(a)
    if a.mode=='self-test':selftest(a,p)
    elif a.mode=='generate':generate(a,p)
    elif a.mode=='pyclaw':pyclaw(a,p,f,w)
    elif a.mode in ('fv','cfo'):evaluate(a,p,f,w)
    else:report(a,p)
if __name__=='__main__':main()
