#!/usr/bin/env python3
"""REV09X7D3C: reproducible manuscript tables. Read-only on research inputs.
Default: verify archived CSVs, then check all 88 saved ID/E5/C5 trajectories
and derive channelwise absolute errors. --summary-only skips raw trajectories
and clearly marks that limitation. No JAX, solver, training or restoration.
"""
from pathlib import Path
import argparse,csv,hashlib,json,math,statistics as st
SOURCES = {'vf': {'path': 'results/pof_revision/REV09X6C6E9_main_report_v1/vector_field_metrics_summary.csv',
        'sha256': '19e60c9933af819c18e6976f89ed5f3b273543933be214d557d1624d9ed44355',
        'archive': 'REV09X6C6E_comparative_results_v1.zip'},
 'roll': {'path': 'results/pof_revision/REV09X6C6E9_main_report_v1/paired_rollout_summary.csv',
          'sha256': '4100d63fb1871149923631c5e7ad568e0ed740fdd51d5734569440993b1fd0fb',
          'archive': 'REV09X6C6E_comparative_results_v1.zip'},
 'tangent': {'path': 'results/pof_revision/REV09X6C6E9_main_report_v1/all_tangent_metrics.csv',
             'sha256': '877701ae657b096ff908192af9717e7baa6ea1180968c6a2911eddb764a02e39',
             'archive': 'REV09X6C6E_comparative_results_v1.zip'},
 'eq': {'path': 'results/pof_revision/REV09X6C6E9_equilibrium_report_v1/all_rollouts.csv',
        'sha256': 'cc91cf9c579e3caeec59aceacfe362964b8a3b8c188e133e7626f3ba94b730ab',
        'archive': 'REV09X6C6E_comparative_results_v1.zip'},
 'grad': {'path': 'results/pof_revision/REV09X7A7_report_v1/gradient_metrics_summary.csv',
          'sha256': '4d585299f07abda6dd085cec325149ef8561c844bb46dfd1059a5317110ac3a8',
          'archive': 'REV09X7A_comparative_results_v1.zip'},
 'gradroll': {'path': 'results/pof_revision/REV09X7A7_report_v1/rollout_metrics_summary.csv',
              'sha256': 'ba9644b9ffba28de07dcac02a98685453073811634b521c12e89a2218f59696b',
              'archive': 'REV09X7A_comparative_results_v1.zip'},
 'res': {'path': 'results/pof_revision/REV09X7B3_final_report_v1/resolution_summary.csv',
         'sha256': 'ef79cb17205ef172c825f613f8a99bc79e394bdc653cb02bd9d340b71764a3c0',
         'archive': 'REV09X7B_comparative_results_v1.zip'},
 'gen': {'path': 'results/pof_revision/REV09X7B3_final_report_v1/generator_consistency.csv',
         'sha256': 'a22cdf654ef80e4c78477ebf38a7bbf22fa357712028ab219fe53890f378a668',
         'archive': 'REV09X7B_comparative_results_v1.zip'},
 'refine': {'path': 'results/pof_revision/REV09X7B3_final_report_v1/common_grid_refinement.csv',
            'sha256': '7ee13d8275b3095b4fdb85f7be9359e409e802e17ae2f5fe5fc93f05a73ecab3',
            'archive': 'REV09X7B_comparative_results_v1.zip'},
 'analytic': {'path': 'results/pof_revision/REV09X7B3_final_report_v1/evidence/REV03_reference_full_v1/reference_metrics.csv',
              'sha256': '29a9fa5df9e203c0c82fbba8d62c0f958aaa6cc7be11d67f27afb27b61142549',
              'archive': 'REV09X7B_comparative_results_v1.zip'},
 'train': {'path': 'results/pof_revision/REV09X7C7D_report_v1/training_summary.csv',
           'sha256': '4f29f77aac3ed1946bcf83ebcfa05962adf7cb5439c5ec13166dd705e10d46c3',
           'archive': 'REV09X7C7_comparative_results_v1.zip'},
 'accuracy': {'path': 'results/pof_revision/REV09X7C7D_report_v1/accuracy_summary.csv',
              'sha256': '1f976e19b326e347017a5bd5a6ac47bab859c0598db83085ec9fd5528fcf76ef',
              'archive': 'REV09X7C7_comparative_results_v1.zip'},
 'perf': {'path': 'results/pof_revision/REV09X6C6D_report_v1/performance_summary.csv',
          'sha256': 'dcfb52f1823407f38b7d5727047d50da5bd3010df2ec77c4bfd628a5391f9ab4',
          'archive': 'REV09X6C6_performance_results_v1.zip'},
 'bathyperf': {'path': 'results/pof_revision/REV09X6C6E9_performance_report_v1/paired_rollout_summary.csv',
               'sha256': '83377ddae759bfcb39b4b7d5a548b9d1944c5f69f6a6d57742d0b5d11383b1f6',
               'archive': 'REV09X6C6E_comparative_results_v1.zip'},
 'bathyram': {'path': 'results/pof_revision/REV09X6C6E9_performance_report_v1/process_memory.csv',
              'sha256': 'da62c8aa8753912c694151aa4e74b363a531cd22d7a974efe55b9c53fb7d5ce4',
              'archive': 'REV09X6C6E_comparative_results_v1.zip'},
 'raw_roll': {'path': 'results/pof_revision/REV09X6C6E9_main_report_v1/all_rollouts.csv',
              'archive': 'REV09X6C6E_comparative_results_v1.zip',
              'sha256': '576672459c30ca889d8460cb065f8d4c3c02c54d5392872bfa408cbc2c6ca558'},
 'pilot': {'path': 'results/pof_revision/REV09X7C5_pilot_report_v1/training_measurements.csv',
           'archive': 'REV09X7C_comparative_results_v1.zip',
           'sha256': 'eaaef0c822c5492c0fea83ec4e1ac75060e02b2783b5c55f12a12bb71d3b95cb'}}
MODELS={'bathy_cfo':'Bathy-CFO','geo_cfo':'Geo-CFO','wb_geo_cfo':'WB-Geo-CFO','tc_geo_cfo':'TC-Geo-CFO'}
DATA={'id':('ID',6,'REV09X6C6E2_ID'),'e5':('E5',8,'REV09X6C6E3_E5'),'c5':('C5',8,'REV09X6C6E4_C5')}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def csvout(p,rs):
    if not rs:raise ValueError('Empty table '+str(p))
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
def read(p):
    with p.open(newline='',encoding='utf-8') as f:return list(csv.DictReader(f))
def select(rs,**kw):return [r for r in rs if all(r[k]==str(v) for k,v in kw.items())]
def one(rs,**kw):
    out=select(rs,**kw)
    if len(out)!=1:raise ValueError(f'Nonunique {kw}: {len(out)}')
    return out[0]
def num(r,k):
    x=float(r[k]);assert math.isfinite(x),(k,r);return x
def avg(rs,k):return st.mean(num(r,k) for r in rs if r[k]!='')
def pct(r,k):return 100*num(r,k)
def esc(s):
    trans={'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}
    return ''.join(trans.get(c,c) for c in str(s))
def fmt(v):
    if isinstance(v,float):return f'{v:.4g}' if (v!=0 and (abs(v)<.01 or abs(v)>=10000)) else f'{v:.4f}' if abs(v)<1 else f'{v:.3f}'
    return str(v)

def write_table(out,stem,rows,caption,keys,inventory):
    csvout(out/(stem+'.csv'),rows)
    cols=list(rows[0]);align='l'*min(2,len(cols))+'r'*max(0,len(cols)-2)
    # AIP/REVTeX wide tables; booktabs package needed. No automatic resizing.
    lines=[r'\begin{table*}[t]',r'\caption{'+esc(caption)+'}',r'\label{tab:'+stem+'}',r'\centering',r'\small',r'\begin{tabular}{'+align+'}',r'\toprule',' & '.join(esc(c) for c in cols)+r' \\',r'\midrule']
    lines.extend(' & '.join(esc(fmt(r[c])) for c in cols)+r' \\' for r in rows)
    lines.extend([r'\bottomrule',r'\end{tabular}',r'\end{table*}',''])
    (out/(stem+'.tex')).write_text('\n'.join(lines),encoding='utf-8')
    inventory.append(dict(table=stem,rows=len(rows),sources=keys,caption=caption))

def absolute(repo,rr,out,manifest):
    import numpy as np
    cases=[];refs={}; checks=[]
    for d,(label,n,prefix) in DATA.items():
        selected=select(rr,dataset=d)
        if len(selected)!=n*4 or any(r['status']!='completed' for r in selected):raise ValueError('Incomplete common set '+d)
        for r in selected:
            m=r['model'];case=r['case'];f=repo/'results/pof_revision'/f'{prefix}_{m}_v1'/case/'fields.npz'
            if not f.is_file():raise FileNotFoundError(f)
            manifest.append(dict(path=str(f.relative_to(repo)),sha256=sha(f),archived_sha256='',status='LOCAL_HASH_RECORDED'))
            with np.load(f,allow_pickle=False) as z:
                q=z['reference'];pred=z['prediction'];t=z['time'];b=z['bathymetry']
            if q.shape!=(51,64,64,3) or pred.shape!=q.shape or b.shape!=(64,64) or not np.isfinite(q).all() or not np.isfinite(pred).all() or not np.isfinite(b).all():raise ValueError('Invalid arrays '+str(f))
            if not np.allclose(t,np.linspace(0,1,51),rtol=0,atol=1e-7):raise ValueError('Time mismatch '+str(f))
            if min(q[...,0].min(),pred[...,0].min())<=0:raise ValueError('Nonpositive depth '+str(f))
            sig=tuple(hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for x in (q,b,t))
            if (d,case) in refs and refs[d,case]!=sig:raise ValueError('Common reference mismatch '+case)
            refs[d,case]=sig
            err=pred.astype(np.float64)-q.astype(np.float64);den=float(np.linalg.norm(q.astype(np.float64).ravel()));v=float(np.linalg.norm(err.ravel()))/den;exp=num(r,'full_rel_l2')
            if not math.isclose(v,exp,rel_tol=2e-5,abs_tol=2e-8):raise ValueError(f'Error mismatch {f}: {v} vs {exp}')
            checks.append(dict(dataset=d,case=case,model=m,recalculated=v,archived=exp,status='PASS'))
            for j,ch in enumerate(('h','hu','hv')):
                e=err[...,j];cases.append(dict(dataset=d,case=case,model=m,channel=ch,mae=float(np.mean(np.abs(e))),rmse=float(np.sqrt(np.mean(e*e))),max_abs=float(np.max(np.abs(e)))))
    csvout(out/'absolute_case_metrics.csv',cases);csvout(out/'absolute_array_checks.csv',checks)
    rows=[]
    for d,(label,n,_) in DATA.items():
        for m,name in MODELS.items():
            for ch in ('h','hu','hv'):
                rs=[r for r in cases if r['dataset']==d and r['model']==m and r['channel']==ch]
                assert len(rs)==n
                rows.append({'Dataset':label,'Model':name,'Channel':ch,'Cases':n,'Mean MAE':st.mean(r['mae'] for r in rs),'Mean RMSE':st.mean(r['rmse'] for r in rs),'Max abs.':max(r['max_abs'] for r in rs)})
    return rows,len(checks)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path('.'));p.add_argument('--out',type=Path,required=True);p.add_argument('--summary-only',action='store_true');a=p.parse_args();repo=a.repo.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    inv=[];manifest=[];s={}; count=0
    (out/'summary.json').write_text(json.dumps({'completed':False,'note':'Run has not completed.'},indent=2))
    for k,v in SOURCES.items():
        f=repo/v['path'];got=sha(f)
        if got!=v['sha256']:raise ValueError('Archive fingerprint mismatch '+str(f))
        manifest.append(dict(path=v['path'],sha256=got,archived_sha256=v['sha256'],status='ARCHIVE_MATCH'));s[k]=read(f)
    def emit(stem,rs,cap,keys):write_table(out,stem,rs,cap,keys,inv)
    rows=[]
    for d,(label,n,_) in DATA.items():
        for m,name in MODELS.items():
            r=one(s['roll'],dataset=d,model=m);assert int(r['common_count'])==n
            rows.append({'Dataset':label,'Model':name,'Cases':n,'State (%)':pct(r,'mean_full_rel_l2'),'Perturb. (%)':pct(r,'mean_perturbation_rel_l2'),'Final vel. (%)':pct(r,'mean_final_velocity_rel_l2')})
    emit('T01_trajectory',rows,'Mean relative L2 trajectory and final velocity errors. ID uses native 64-grid references; E5/C5 use restricted 256-grid PyClaw references. C5 includes six OOD cases and two controls. Denominators differ by metric.',['roll'])
    rows=[]
    for d,(label,n,_) in DATA.items():
        for m,name in MODELS.items():
            v=one(s['vf'],dataset=d,model=m,diagnostic='reference_dt4',channel='all',region='full');b=one(s['vf'],dataset=d,model=m,diagnostic='bed_response',channel='momentum',region='interior')
            rows.append({'Dataset':label,'Model':name,'Field (%)':pct(v,'mean_rel_l2'),'Field RMSE':num(v,'mean_rmse'),'Bed (%)':pct(b,'mean_rel_l2'),'Bed RMSE':num(b,'mean_rmse')})
    emit('T02_vector_field',rows,'Mean case-time instantaneous vector-field error (fourth-order temporal snapshot derivative, full domain) and fixed-state momentum bed-response error (interior). RMSE is absolute in the numerical units of the corresponding diagnostic; five times per case.',['vf'])
    rows=[]
    for m,name in MODELS.items():
        r=one(s['roll'],dataset='paired',model=m);rows.append({'Model':name,'Cases':int(r['common_count']),'Terrain effect (%)':pct(r,'mean_terrain_effect_rel_l2')})
    emit('T03_terrain_effect',rows,'Paired terrain-minus-flat trajectory response; initial states differ according to the archived experiment. Not the fixed-state bed response.',['roll'])
    rows=[]
    for m,name in MODELS.items():
        eq=one(s['eq'],model=m);t=select(s['tangent'],model=m,diagnostic='analytic_linearized_swe')
        rows.append({'Model':name,'Status':eq['status'],'Last time':num(eq,'last_time'),'Max drift':num(eq,'max_equilibrium_drift'),'Tangent (%)':100*avg(t,'rel_l2'),'Tangent n':sum(r['rel_l2']!='' for r in t)})
    emit('T04_equilibrium_tangent',rows,'Lake-at-rest test on prospective_01 to time 20 (or last valid output); analytic tangent error averaged over finite sampled Gaussian-direction records. Zero drift refers to the prescribed tested equilibrium, not a general stability proof.',['eq','tangent'])
    rows=[]
    for v,label in [('native_fd','FD'),('spline','Spline'),('zero_grad','Zero gradients')]:
        g=one(s['grad'],dataset='e5',model='geo_cfo',variant=v,reference='analytic_cell_average',region='interior');i=one(s['gradroll'],dataset='id',model='geo_cfo',variant=v);e=one(s['gradroll'],dataset='e5',model='geo_cfo',variant=v)
        rows.append({'Input variant':label,'Grad. (%)':pct(g,'mean_rel_l2'),'Gradient n':int(g['n_rel_l2']),'ID pert. (%)':pct(i,'mean_perturbation_rel_l2'),'E5 pert. (%)':pct(e,'mean_perturbation_rel_l2')})
    emit('T05_geometry_gradients',rows,'Frozen-model gradient feature replacement; E5 interior gradient errors relative to analytic cell averages (nonzero references only). Not a retrained architecture ablation.',['grad','gradroll'])
    rows=[]
    for n in (128,256):
        for m,label,v in [('direct_direct','Direct','direct'),('direct_canonical','Canonical','canonical'),('cfo64_linear','Coarse linear',None)]:
            r=one(s['res'],resolution=n,method=m);rows.append({'Grid':n,'Method':label,'Cases':int(r['completed']),'State (%)':pct(r,'rel_l2'),'Perturb. (%)':pct(r,'perturbation_rel_l2'),'Subcell (%)':pct(r,'subcell_detail_rel_l2'),'Comm. (%)':100*avg(select(s['gen'],resolution=n,variant=v),'relative_l2') if v else '--'})
    emit('T06_resolution_transfer',rows,'Original submitted checkpoint (X7B), four common cases at each resolution. Commutator is the mean restrict/evaluate discrepancy; no commutator reported for interpolation. Interpolation uses native coarse initial states.',['res','gen'])
    rows=[]
    for n in (64,128,256):
        for case,label in [('smooth_simple_wave','Smooth wave'),('wet_dam_break','Wet dam break')]:
            r=one(s['analytic'],case=case,resolution=n,method='pyclaw');rows.append({'Grid':n,'Benchmark':label,'State (%)':pct(r,'rel_l2'),'Depth MAE':num(r,'depth_mae'),'Depth max abs.':num(r,'depth_max_abs'),'Mom. RMSE':num(r,'momentum_rmse')})
    emit('T07_reference_benchmarks',rows,'Analytical reference benchmarks for PyClaw. Absolute errors are in the numerical units of the physical variables.',['analytic'])
    rows=[{'Case':r['case'],'64-128 (%)':pct(r,'relative_d64_128'),'128-256 (%)':pct(r,'relative_d128_256'),'Pert. 64-128 (%)':pct(r,'perturbation_d64_128'),'Pert. 128-256 (%)':pct(r,'perturbation_d128_256'),'Observed order':num(r,'observed_self_convergence_order')} for r in s['refine']]
    emit('T08_reference_refinement',rows,'Successive numerical grid differences on the common 64-grid. The 256-grid numerical solution is not exact; observed order is a diagnostic, not an asymptotic convergence proof.',['refine'])
    rows=[]
    for m,name in [('bathy_cfo','Bathy-CFO'),('original','Geo-CFO'),('fixed','WB-Geo-CFO'),('tc_cfo','TC-Geo-CFO'),('pyclaw_64','PyClaw 64'),('pyclaw_256','PyClaw 256')]:
        if m=='bathy_cfo':r=one(s['bathyperf'],model=m,dataset='e5');ram=avg(select(s['bathyram'],model=m),'peak_process_rss_mib');source='X6C6E9'
        else:r=one(s['perf'],model=m);ram=num(r,'mean_peak_process_rss_mib');source='X6C6D'
        rows.append({'Model':name,'Source':source,'Cases':int(r['completed']),'Warm (s)':num(r,'mean_median_warm_seconds'),'Host RSS (GiB)':ram/1024})
    emit('T09_inference_cost',rows,'CPU warm-rollout benchmarks on four E5 cases; Bathy-CFO timing and process-memory scope differ slightly from the other runs. Mean of per-case peak host RSS, not GPU allocation. PyClaw grids are not matched-accuracy speed comparisons.',['perf','bathyperf','bathyram'])
    rows=[]
    for n in (64,128):
        r=one(s['train'],resolution=n);assert r['completed']=='True' and int(r['updates'])==1000
        rows.append({'Grid':n,'Updates':int(r['updates']),'Wall (min)':num(r,'wall_seconds')/60,'Warm update (s)':num(r,'warm_optimizer_median_seconds'),'Host RSS (GiB)':num(r,'peak_host_RSS_MiB')/1024,'Val. (%)':pct(r,'validation_l2')})
    emit('T10_matched_training',rows,'New X7C7 base-training runs: single seed, identical budget, validation every 200 updates. Not historical two-stage training duration; convergence not established.',['train'])
    rows=[]
    for m,label in [('coarse_direct128','Coarse direct'),('coarse_canonical128','Coarse canonical'),('coarse_linear128','Coarse linear'),('fine_native128','Fine trained'),('pyclaw_linear128','PyClaw linear')]:
        r=one(s['accuracy'],method=m);rows.append({'Method':label,'Cases':int(r['common_cases']),'State (%)':pct(r,'full_rel_l2'),'Perturb. (%)':pct(r,'perturbation_rel_l2'),'Initial (%)':pct(r,'initial_rel_l2'),'Final (%)':pct(r,'final_rel_l2')})
    emit('T11_matched_accuracy',rows,'New X7C7 models on the same six native 128-grid numerical test trajectories. Interpolation starts with native coarse initial states; neither training curve demonstrably converged.',['accuracy'])
    rows=[]
    for r in s['pilot']:
        rows.append({'Stage':r['stage'],'Grid':int(r['resolution']),'Updates':int(r['requested_epochs']),'Wall (s)':num(r,'wall_seconds'),'Host RSS (GiB)':num(r,'peak_host_process_RSS_MiB')/1024})
    emit('T12_training_pilots',rows,'Two-update training pilots with unequal evaluation schedules across architectures; these are end-to-end measurements, not comparable converged training durations or historical costs.',['pilot'])
    if not a.summary_only:
        ab,count=absolute(repo,s['raw_roll'],out,manifest)
        # Split absolute errors by channel so the tables stay narrow.
        for ch in ('h','hu','hv'):
            rows=[{k:v for k,v in r.items() if k!='Channel'} for r in ab if r['Channel']==ch]
            emit('T13_absolute_'+ch,rows,f'Absolute trajectory errors for {ch} over all 51 output times and 64-grid cells. MAE and RMSE computed per case, then averaged across cases; max absolute is the largest pointwise error across cases. Numerical units, not percentages. Same references and complete case sets as T01.',['raw_roll','local fields.npz'])
    csvout(out/'source_manifest.csv',manifest)
    (out/'table_inventory.json').write_text(json.dumps(inv,indent=2)+'\n')
    (out/'captions.txt').write_text('\n\n'.join(x['table']+'\n'+x['caption'] for x in inv)+'\n')
    (out/'all_tables.tex').write_text('% Requires \\usepackage{booktabs}; select individual tables for the manuscript.\n'+'\n'.join((out/(x['table']+'.tex')).read_text() for x in inv))
    result={'completed':True,'tables':len(inv),'archived_csvs_verified':len(SOURCES),'absolute_trajectory_checks':count,'absolute_errors_included':not a.summary_only,'scope':'Summary-only: absolute trajectory errors omitted' if a.summary_only else 'Raw arrays locally hashed and scalar errors verified; no solver reruns'}
    (out/'summary.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
