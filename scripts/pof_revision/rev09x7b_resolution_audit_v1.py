#!/usr/bin/env python3
"""Read-only audit of REV03/06/07 resolution evidence. No checkpoint changes or training.
Run from repository root; --results can also point to an archived evidence directory.
All error columns are fractions unless explicitly named otherwise.
"""
import argparse, csv, hashlib, json, math, re, shutil, statistics
from pathlib import Path
import numpy as np

CASES=['D1_center_flat','D2_shift_flat','E1_center_gaussian','E2_shift_ridge']
HASH='f210ce52d4f0ad924078ac8e05581acc977683e2454e68de7db049baba864213'
RUNS=[('REV06A2_direct128_full_v1',128,'direct'),('REV06B2_canonical128_full_v1',128,'canonical'),('REV07C_unet128_full_v1',128,'canonical_unet'),('REV07C_geometry128_full_v1',128,'canonical_geometry'),('REV06A2_direct256_full_v1',256,'direct'),('REV09X7B2_canonical256_v1',256,'canonical')]
BASE=['cfo64_constant','cfo64_linear','pyclaw64_constant','pyclaw64_linear','pyclaw_native']
METRICS=['rel_l2','perturbation_rel_l2','subcell_detail_rel_l2','initial_rel_l2','dynamic_rel_l2','final_rel_l2']

def read(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def js(p):return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()
def dump(p,obj):p.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
def write(p,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with p.open('w',newline='') as f:
        if keys:
            w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def val(x):
    try:
        v=float(x);return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None
def mean(rows,k):
    v=[val(r.get(k)) for r in rows];v=[x for x in v if x is not None];return statistics.mean(v) if v else None

def scan(root,out):
    rows=[]
    ck=root/'checkpoints'
    if ck.is_dir():
        for p in sorted(ck.rglob('_CHECKPOINT_METADATA')):
            name=p.relative_to(root).as_posix()
            if re.search(r'(?:^|[/_\-])(?:res(?:olution)?[_\-]?|n[_\-]?)?(128|256|512)(?:[/_\-]|$)',name,re.I):
                rows.append(dict(path=name,metadata_sha256=sha(p),step=p.parent.name,provenance='path candidate only; training resolution not established'))
    write(out/'fine_checkpoint_candidates.csv',rows)
    ds=[]
    for p in sorted((root/'data').rglob('*.h5')) if (root/'data').exists() else []:
        if re.search(r'(128|256|512)',p.name):ds.append(dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size))
    write(out/'fine_dataset_candidates.csv',ds)
    evidence=[]
    for folder in (root/'results',root/'scripts',root/'experiments'):
        if not folder.exists():continue
        for p in sorted(folder.rglob('*')):
            if not p.is_file() or p.suffix.lower() not in ('.json','.csv','.txt','.yaml','.yml','.py','.log'):continue
            if p.stat().st_size>2000000:continue
            if not re.search(r'(128|256|512|resolution|convergence)',p.name+' '+p.parent.name,re.I):continue
            if 'REV09X7B' in str(p):continue
            if re.search(r'(config|provenance|train|history|time|metric|summary|convergence|refinement)',p.name,re.I):
                evidence.append(dict(path=p.relative_to(root).as_posix(),bytes=p.stat().st_size,sha256=sha(p)))
    write(out/'fine_training_evidence_inventory.csv',evidence)
    return len(rows),len(ds),len(evidence)

def copy_evidence(p,out):
    d=out/'evidence'/p.parent.name;d.mkdir(parents=True,exist_ok=True);shutil.copy2(p,d/p.name)

def collect(results,out):
    rows=[]; timings=[]; comm=[]; cf=[]; coverage=[]; reference={}; base_seen={}; baseline_count={}; run_rows={}; protocols={}
    for name,n,variant in RUNS:
        d=results/name
        if not (d/'summary.json').is_file() or not (d/'metrics.csv').is_file():
            coverage.append(dict(run=name,resolution=n,variant=variant,status='missing'));continue
        s=js(d/'summary.json')
        if s['checkpoint_sha256']!=HASH or s['resolution']!=n or s['variant']!=variant or s['input']!='native' or s['substeps']!=4 or s['output_dt']!=.02 or s['tfinal']!=1.:
            raise ValueError('Protocol mismatch '+name)
        hashes=s['reference_hashes']; rr=read(d/'metrics.csv'); seen=set(); selected=[]
        for r in rr:
            case=r['case'];method=r['method'];key=(case,method)
            if key in seen or case not in CASES or int(r['resolution'])!=n or r['input']!='native' or r['variant']!=variant:raise ValueError('Invalid/duplicate row '+name+str(key))
            seen.add(key)
            h=hashes[case]
            if h['restriction_error']>1e-12:raise ValueError('Restriction mismatch')
            for k,v in [((case,256),h['n256']),((case,n),h['native'])]:
                if k in reference and reference[k]!=v:raise ValueError('Reference hash mismatch '+str(k))
                reference[k]=v
            z=dict(run=name,backend=s['backend'],reference256_sha256=h['n256'],native_sha256=h['native'],**r)
            if method in BASE:
                k=(n,case,method)
                if k in base_seen:
                    for m in METRICS:
                        a,b=val(z.get(m)),val(base_seen[k].get(m))
                        if a is None or b is None:
                            if a!=b:raise ValueError('Missing baseline mismatch '+str(k))
                        elif not math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-8):raise ValueError('Baseline mismatch '+str(k)+m)
                    continue
                base_seen[k]=z
            elif method!='direct_'+variant:raise ValueError('Unexpected method '+method)
            else:selected.append(z)
            rows.append(z)
        run_rows[(n,variant)]=selected
        protocols[(n,variant)]=s['backend']
        missing=[case for case in CASES if (case,'direct_'+variant) not in seen]
        coverage.append(dict(run=name,resolution=n,variant=variant,status='partial' if missing else s['status'],backend=s['backend'],attempted=len(selected),completed=sum(r['status']=='completed' for r in selected),missing_cases=';'.join(missing)))
        for fname,dest in [('timing.csv',timings),('generator_consistency.csv',comm),('counterfactual.csv',cf)]:
            p=d/fname
            if p.is_file():dest.extend(dict(run=name,backend=s['backend'],**r) for r in read(p))
        for fn in ('summary.json','metrics.csv','timing.csv','generator_consistency.csv','counterfactual.csv','self_test.json'):
            if (d/fn).is_file():copy_evidence(d/fn,out)
    write(out/'coverage.csv',coverage);write(out/'resolution_case_metrics.csv',rows);write(out/'timing_cases.csv',timings);write(out/'generator_consistency.csv',comm);write(out/'counterfactual.csv',cf)
    summary=[];paired=[]
    for n in (128,256):
        methods=sorted({r['method'] for r in rows if int(r['resolution'])==n})
        for method in methods:
            rr=[r for r in rows if int(r['resolution'])==n and r['method']==method];ok=[r for r in rr if r['status']=='completed']
            summary.append(dict(resolution=n,method=method,attempted=len(rr),completed=len(ok),expected=len(CASES),cases=';'.join(r['case'] for r in ok),**{k:mean(ok,k) for k in METRICS},reference_identity=(n==256 and method=='pyclaw_native')))
            if method.startswith('direct_'):
                for base in ('direct_direct','cfo64_linear','pyclaw64_linear'):
                    if method==base:continue
                    by={r['case']:r for r in rows if int(r['resolution'])==n and r['method']==base and r['status']=='completed'}
                    matched=[r for r in ok if r['case'] in by]
                    for k in METRICS[:3]:
                        pairs=[(r,by[r['case']]) for r in matched if val(r.get(k)) is not None and val(by[r['case']].get(k)) is not None]
                        a=mean([p[0] for p in pairs],k);b=mean([p[1] for p in pairs],k)
                        paired.append(dict(resolution=n,method=method,baseline=base,metric=k,n_pairs=len(pairs),cases=';'.join(p[0]['case'] for p in pairs),method_mean=a,baseline_mean=b,error_reduction_pct=100*(b-a)/b if a is not None and b is not None and b>0 else None))
    write(out/'resolution_summary.csv',summary);write(out/'paired_improvements.csv',paired)
    timing_summary=[]
    for n,variant in run_rows:
        rr=[r for r in timings if int(r['resolution'])==n and r['variant']==variant and r['status']=='completed']
        timing_summary.append(dict(resolution=n,variant=variant,backend=protocols[(n,variant)],completed=len(rr),mean_total_interval_seconds=mean(rr,'total_interval_seconds'),mean_median_warm_interval_seconds=mean(rr,'median_warm_interval_seconds'),max_process_rss_gib=max([val(r.get('peak_rss_after_gib')) or 0 for r in rr],default=None)))
    write(out/'timing_summary.csv',timing_summary)
    # Lifted-input experiment is deliberately kept separate from native fine inputs.
    lifted=results/'REV06C2_lifted128_v1'; lr=[]
    if (lifted/'summary.json').is_file() and (lifted/'metrics.csv').is_file():
        ls=js(lifted/'summary.json')
        if ls['checkpoint_sha256']!=HASH or ls['resolution']!=128 or ls['variant']!='direct' or ls['input']!='lifted' or ls['substeps']!=4 or ls['output_dt']!=.02 or ls['tfinal']!=1.:raise ValueError('Lifted protocol mismatch')
        native={r['case']:r for r in run_rows.get((128,'direct'),[])}
        for r in read(lifted/'metrics.csv'):
            if r['method']!='direct_direct':continue
            case=r['case'];h=ls['reference_hashes'][case]
            if reference.get((case,256))!=h['n256'] or reference.get((case,128))!=h['native']:raise ValueError('Lifted reference mismatch')
            if case not in native:continue
            b=native[case]
            lr.append(dict(case=case,lifted_status=r['status'],native_status=b['status'],lifted_backend=ls['backend'],native_backend=b['backend'],**{f'{prefix}_{k}':val(row.get(k)) for prefix,row in [('native',b),('lifted',r)] for k in METRICS}))
        for fn in ('summary.json','metrics.csv','timing.csv','generator_consistency.csv'):
            if (lifted/fn).is_file():copy_evidence(lifted/fn,out)
    write(out/'lifted_input_control.csv',lr)
    return summary,coverage

def convergence(results,out):
    canonical=results/'REV03_reference_full_v1'; radial=results/'REV03DE_reference_full_v1'; found=[]
    for d,names in [(canonical,['reference_metrics.csv','convergence.csv','summary.json']),(radial,['reference_metrics.csv','refinement.csv','summary.json'])]:
        for name in names:
            p=d/name
            if p.is_file():copy_evidence(p,out);found.append(str(p))
    rows=[];missing=[];native64=[]
    coarse=results/'REV03DE_MPS_full_v1'
    for case in CASES:
        p=radial/case/'reference.npz'
        if not p.is_file():missing.append(case);continue
        s=js(radial/'summary.json')
        if sha(p)!=s['reference_hashes'][case]:raise ValueError('Radial reference hash mismatch '+case)
        with np.load(p,allow_pickle=False) as f:
            q=[np.asarray(f[f'pyclaw_n{n}'],dtype=np.float64) for n in (64,128,256)]; b=np.asarray(f['bathymetry'],dtype=np.float64);t=f['time']
            if any(x.shape!=(51,64,64,3) or not np.isfinite(x).all() for x in q) or not np.allclose(t,np.linspace(0,1,51),rtol=0,atol=1e-12):raise ValueError('Bad reference '+case)
        eq=np.zeros_like(q[0][0]);eq[...,0]=1.5-b
        norm=lambda a:float(np.linalg.norm(a.ravel()))
        d1=norm(q[0]-q[1]);d2=norm(q[1]-q[2]);den=norm(q[2]);pert=norm(q[2]-eq)
        rows.append(dict(case=case,comparison_grid=64,d64_128=d1,d128_256=d2,relative_d64_128=d1/den if den else None,relative_d128_256=d2/den if den else None,perturbation_d64_128=d1/pert if pert else None,perturbation_d128_256=d2/pert if pert else None,observed_self_convergence_order=math.log2(d1/d2) if d1>0 and d2>0 else None,reference_sha256=sha(p)))
        cp=coarse/case/'fields.npz'
        if cp.is_file() and (coarse/'configuration.json').is_file():
            config=js(coarse/'configuration.json')
            if config['checkpoint_sha256']!=HASH or config['substeps']!=4 or config['reference_hashes'][case]!=sha(p):raise ValueError('Native 64 provenance mismatch')
            with np.load(cp,allow_pickle=False) as f:
                pred=np.asarray(f['original'],dtype=np.float64)
                if pred.shape!=q[2].shape or not np.isfinite(pred).all() or not np.array_equal(f['time'],t) or not np.array_equal(f['pyclaw_n256'],q[2]) or not np.array_equal(f['bathymetry'],b):raise ValueError('Native 64 fields mismatch')
            native64.append(dict(case=case,resolution=64,method='native_cfo',rel_l2=norm(pred-q[2])/den,perturbation_rel_l2=norm(pred-q[2])/pert if pert else None,reference_sha256=sha(p)))
    write(out/'common_grid_refinement.csv',rows);write(out/'native64_metrics.csv',native64)
    return dict(copied=found,common_grid_cases=len(rows),missing_common_grid_cases=missing,note='Self-convergence on a common 64 grid; not proof that 256 is exact or asymptotic.')

def plots(out,summary):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    labels={'direct_direct':'Direct CFO','direct_canonical':'Canonical both','direct_canonical_unet':'Canonical U-Net','direct_canonical_geometry':'Canonical geometry','cfo64_linear':'Interpolated CFO','pyclaw64_linear':'Interpolated PyClaw','pyclaw_native':'Native PyClaw'}
    for metric in ('perturbation_rel_l2','subcell_detail_rel_l2'):
        fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
        for n,ax in zip((128,256),axs):
            rr=[r for r in summary if r['resolution']==n and r['method'] in labels and r['completed']==len(CASES) and not r['reference_identity'] and r[metric] is not None]
            ax.barh([labels[r['method']] for r in rr],[100*r[metric] for r in rr]);ax.set_title(f'{n} x {n} (four cases)');ax.set_xlabel('Relative error (%)');ax.invert_yaxis();ax.grid(axis='x',alpha=.2)
        for ext in ('png','pdf'):fig.savefig(out/f'{metric}.{ext}',dpi=200)
        plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=Path('.'));p.add_argument('--results',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--no-plots',action='store_true');a=p.parse_args();root=a.root.resolve();results=a.results or root/'results/pof_revision';a.out.mkdir(parents=True,exist_ok=False)
    nck,nds,nev=scan(root,a.out);summary,coverage=collect(results,a.out);conv=convergence(results,a.out)
    if not a.no_plots:plots(a.out,summary)
    dump(a.out/'summary.json',dict(fine_checkpoint_path_candidates=nck,fine_dataset_candidates=nds,fine_training_evidence_files=nev,coverage=coverage,convergence=conv,notes=['Fine checkpoint paths do not establish training resolution. No new training performed.','Native PyClaw 256 is the reference itself; zero error is identity.','Historical timing includes first interval and is not a matched interpolation or training-time measurement.','Comparisons use identical reference hashes and successful paired cases; missing cases are recorded.']))
    print('AUDIT COMPLETE',len(summary),'method summaries;',nck,'fine checkpoint path candidates;',conv['common_grid_cases'],'common-grid refinement cases')
if __name__=='__main__':main()
