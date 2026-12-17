#!/usr/bin/env python3
"""REV09X7D3: numerical summary figures from fingerprinted experimental evidence.
No training, simulation or checkpoint restoration. Requires NumPy and Matplotlib.
Run from repository root. Refuses to plot if an input is missing or has changed.
"""
import argparse, csv, hashlib, json, math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

SOURCES = {'vf': {'path': 'results/pof_revision/REV09X6C6E9_main_report_v1/vector_field_metrics_summary.csv', 'sha256': '19e60c9933af819c18e6976f89ed5f3b273543933be214d557d1624d9ed44355', 'archive': 'REV09X6C6E_comparative_results_v1.zip'}, 'roll': {'path': 'results/pof_revision/REV09X6C6E9_main_report_v1/paired_rollout_summary.csv', 'sha256': '4100d63fb1871149923631c5e7ad568e0ed740fdd51d5734569440993b1fd0fb', 'archive': 'REV09X6C6E_comparative_results_v1.zip'}, 'tangent': {'path': 'results/pof_revision/REV09X6C6E9_main_report_v1/all_tangent_metrics.csv', 'sha256': '877701ae657b096ff908192af9717e7baa6ea1180968c6a2911eddb764a02e39', 'archive': 'REV09X6C6E_comparative_results_v1.zip'}, 'eq': {'path': 'results/pof_revision/REV09X6C6E9_equilibrium_report_v1/all_rollouts.csv', 'sha256': 'cc91cf9c579e3caeec59aceacfe362964b8a3b8c188e133e7626f3ba94b730ab', 'archive': 'REV09X6C6E_comparative_results_v1.zip'}, 'eq_bathy_cfo': {'path': 'results/pof_revision/REV09X6C6E7_EQ_bathy_cfo_v1/prospective_01/equilibrium_history.csv', 'sha256': 'b388c35411d4dd6e99d627384fc85be158710b0ec378f3a536eb5d4f1aea456b', 'archive': 'REV09X6C6E_stability_performance_v1.zip'}, 'eq_geo_cfo': {'path': 'results/pof_revision/REV09X6C6E7_EQ_geo_cfo_v1/prospective_01/equilibrium_history.csv', 'sha256': '2e6ff939b0af7b92a5aa9d0affd86d8a6fda9796c6f9cef4f295a271245502c5', 'archive': 'REV09X6C6E_stability_performance_v1.zip'}, 'eq_wb_geo_cfo': {'path': 'results/pof_revision/REV09X6C6E7_EQ_wb_geo_cfo_v1/prospective_01/equilibrium_history.csv', 'sha256': '80bf542ba487426c1900510abd51d32e3e9899685c8722cb77fa3a9106675687', 'archive': 'REV09X6C6E_stability_performance_v1.zip'}, 'eq_tc_geo_cfo': {'path': 'results/pof_revision/REV09X6C6E7_EQ_tc_geo_cfo_v1/prospective_01/equilibrium_history.csv', 'sha256': '80bf542ba487426c1900510abd51d32e3e9899685c8722cb77fa3a9106675687', 'archive': 'REV09X6C6E_stability_performance_v1.zip'}, 'grad': {'path': 'results/pof_revision/REV09X7A7_report_v1/gradient_metrics_summary.csv', 'sha256': '4d585299f07abda6dd085cec325149ef8561c844bb46dfd1059a5317110ac3a8', 'archive': 'REV09X7A_comparative_results_v1.zip'}, 'gradroll': {'path': 'results/pof_revision/REV09X7A7_report_v1/rollout_metrics_summary.csv', 'sha256': 'ba9644b9ffba28de07dcac02a98685453073811634b521c12e89a2218f59696b', 'archive': 'REV09X7A_comparative_results_v1.zip'}, 'res': {'path': 'results/pof_revision/REV09X7B3_final_report_v1/resolution_summary.csv', 'sha256': 'ef79cb17205ef172c825f613f8a99bc79e394bdc653cb02bd9d340b71764a3c0', 'archive': 'REV09X7B_comparative_results_v1.zip'}, 'gen': {'path': 'results/pof_revision/REV09X7B3_final_report_v1/generator_consistency.csv', 'sha256': 'a22cdf654ef80e4c78477ebf38a7bbf22fa357712028ab219fe53890f378a668', 'archive': 'REV09X7B_comparative_results_v1.zip'}, 'refine': {'path': 'results/pof_revision/REV09X7B3_final_report_v1/common_grid_refinement.csv', 'sha256': '7ee13d8275b3095b4fdb85f7be9359e409e802e17ae2f5fe5fc93f05a73ecab3', 'archive': 'REV09X7B_comparative_results_v1.zip'}, 'analytic': {'path': 'results/pof_revision/REV09X7B3_final_report_v1/evidence/REV03_reference_full_v1/reference_metrics.csv', 'sha256': '29a9fa5df9e203c0c82fbba8d62c0f958aaa6cc7be11d67f27afb27b61142549', 'archive': 'REV09X7B_comparative_results_v1.zip'}, 'train': {'path': 'results/pof_revision/REV09X7C7D_report_v1/training_summary.csv', 'sha256': '4f29f77aac3ed1946bcf83ebcfa05962adf7cb5439c5ec13166dd705e10d46c3', 'archive': 'REV09X7C7_comparative_results_v1.zip'}, 'accuracy': {'path': 'results/pof_revision/REV09X7C7D_report_v1/accuracy_summary.csv', 'sha256': '1f976e19b326e347017a5bd5a6ac47bab859c0598db83085ec9fd5528fcf76ef', 'archive': 'REV09X7C7_comparative_results_v1.zip'}, 'history64': {'path': 'results/pof_revision/REV09X7C7A_train64_v1/training_results/metrics.npz', 'sha256': 'ba5408027e38582d1cd1e74281a80928ed0a848508c0befc36bab702de1bbaeb', 'archive': 'REV09X7C7_training_results_v1.zip'}, 'history128': {'path': 'results/pof_revision/REV09X7C7B_train128_v1/training_results/metrics.npz', 'sha256': 'df9ba10ab43211f4c423ad3a6b9818fdeec7e1fe14023ffc5ee722e1f9faa019', 'archive': 'REV09X7C7_training_results_v1.zip'}, 'perf': {'path': 'results/pof_revision/REV09X6C6D_report_v1/performance_summary.csv', 'sha256': 'dcfb52f1823407f38b7d5727047d50da5bd3010df2ec77c4bfd628a5391f9ab4', 'archive': 'REV09X6C6_performance_results_v1.zip'}, 'bathyperf': {'path': 'results/pof_revision/REV09X6C6E9_performance_report_v1/paired_rollout_summary.csv', 'sha256': '83377ddae759bfcb39b4b7d5a548b9d1944c5f69f6a6d57742d0b5d11383b1f6', 'archive': 'REV09X6C6E_comparative_results_v1.zip'}, 'bathyram': {'path': 'results/pof_revision/REV09X6C6E9_performance_report_v1/process_memory.csv', 'sha256': 'da62c8aa8753912c694151aa4e74b363a531cd22d7a974efe55b9c53fb7d5ce4', 'archive': 'REV09X6C6E_comparative_results_v1.zip'}}

MODELS=['bathy_cfo','geo_cfo','wb_geo_cfo','tc_geo_cfo']
LABELS=['Bathy-CFO','Geo-CFO','WB-Geo-CFO','TC-Geo-CFO']
COLORS=['#777777','#0072B2','#009E73','#D55E00']
DS=['id','e5','c5']; DLAB=['ID (6)','E5 (8)','C5 (8)']
plt.rcParams.update({'font.size':9,'axes.labelsize':9,'axes.titlesize':10,'legend.fontsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'savefig.facecolor':'white'})

def rows(key):
    with paths[key].open(newline='') as f:return list(csv.DictReader(f))
def select(rs,**kw):return [r for r in rs if all(str(r[k])==str(v) for k,v in kw.items())]
def one(rs,metric,**kw):
    rr=select(rs,**kw)
    if len(rr)!=1:raise ValueError(f'Expected one row for {kw}, got {len(rr)}')
    x=float(rr[0][metric]); assert math.isfinite(x); return x

def mean(rs,metric,**kw):
    rr=select(rs,**kw); v=[float(r[metric]) for r in rr if r[metric]!=''];assert v and np.isfinite(v).all();return float(np.mean(v))

def panels(n=2,width=7.2,height=3.0):
    fig,axs=plt.subplots(1,n,figsize=(width,height),layout='constrained',squeeze=False)
    return fig,axs[0]
def grid(ax):ax.grid(axis='y',alpha=.22);ax.set_axisbelow(True)
def grouped(ax,groups,series,values,colors,ylabel,title):
    x=np.arange(len(groups)); w=.8/len(series)
    for i,(label,v,c) in enumerate(zip(series,values,colors)):
        ax.bar(x+(i-(len(series)-1)/2)*w,v,width=w*.91,label=label,color=c,edgecolor='white',linewidth=.3)
    ax.set_xticks(x,groups);ax.set_ylabel(ylabel);ax.set_title(title,loc='left');grid(ax)
def bars(ax,labels,vals,colors,ylabel,title,fmt=None):
    b=ax.bar(np.arange(len(vals)),vals,color=colors,width=.68);ax.set_xticks(np.arange(len(vals)),labels);ax.set_ylabel(ylabel);ax.set_title(title,loc='left');grid(ax)
    if fmt:ax.bar_label(b,labels=[format(v,fmt) for v in vals],padding=2,fontsize=7);ax.margins(y=.2)
    return b

def save(fig,stem,keys,caption):
    for ext in ['pdf','png','svg']:
        fig.savefig(out/f'{stem}.{ext}',dpi=300)
    plt.close(fig)
    inventory.append({'figure':stem,'sources':keys,'caption':caption})

def plot_all():
    vf=rows('vf'); roll=rows('roll'); tangent=rows('tangent')
    # 1: geometry response and instantaneous field. Fixed-state momentum only.
    fig,ax=panels(2,height=3.2)
    for a,diag,ch,reg,title in [(ax[0],'reference_dt4','all','full','(a) Instantaneous vector field'),(ax[1],'bed_response','momentum','interior','(b) Fixed-state bed response')]:
        grouped(a,DLAB,LABELS,[[100*one(vf,'mean_rel_l2',dataset=d,model=m,diagnostic=diag,channel=ch,region=reg) for d in DS] for m in MODELS],COLORS,'Mean relative $L_2$ error (%)',title)
    ax[0].set_ylim(0, ax[0].get_ylim()[1]*1.24); ax[0].legend(ncol=2,loc='upper left',frameon=False)
    save(fig,'01_vectorfield_geometry',['vf'],'Instantaneous vector-field error (fourth-order temporal reference derivative, full domain) and fixed-state bed-response momentum error (interior). ID: six cases; E5 and C5: eight each; five sampled times per case. C5 includes six OOD and two controls. Means are over case-time records; reference protocols differ across datasets.')
    # 2: counterfactual and regime dependence. All four models, no omitted cases.
    fig,ax=panels(3,width=7.6,height=3.1)
    for a,col,title in [(ax[0],'mean_full_rel_l2','(a) Full state'),(ax[1],'mean_perturbation_rel_l2','(b) Perturbation')]:
        grouped(a,DLAB,LABELS,[[100*one(roll,col,dataset=d,model=m) for d in DS] for m in MODELS],COLORS,'Mean error (%)',title)
    bars(ax[2],['Bathy','Geo','WB','TC'],[100*one(roll,'mean_terrain_effect_rel_l2',dataset='paired',model=m) for m in MODELS],COLORS,'Mean error (%)','(c) Paired terrain effect','.1f')
    ax[0].legend(ncol=1,frameon=False,fontsize=7)
    save(fig,'02_regime_and_terrain',['roll'],'Mean trajectory errors on ID, E5 and C5 (common successful cases) and terrain-minus-flat trajectory response error for five matched terrain configurations. Full-state and perturbation errors have distinct denominators. ID is strongly disturbed; E5/C5 are smaller disturbances. Regime and dataset/reference effects are not isolated by this comparison.')
    # 3: exact-zero histories on a linear/symlog scale; failed run is never extended.
    eq=rows('eq');fig,ax=panels(2,height=3.1)
    for i,m in enumerate(MODELS):
        r=rows('eq_'+m);t=np.array([float(x['time']) for x in r]);d=np.array([float(x['drift']) for x in r]);last=one(eq,'last_time',model=m)
        mask=t<=last+1e-9;t=t[mask];d=d[mask];assert len(t) and np.isfinite(d).all()
        ax[0].plot(t,d,label=LABELS[i],color=COLORS[i],lw=1.5,ls='--' if m=='wb_geo_cfo' else '-')
        if select(eq,model=m)[0]['status']!='completed':ax[0].plot(t[-1],d[-1],marker='x',color=COLORS[i],ms=7);ax[0].annotate('stopped', (t[-1],d[-1]),xytext=(-34,9),textcoords='offset points',fontsize=7)
    ax[0].set(xlabel='Time',ylabel='Maximum absolute state drift');ax[0].set_title('(a) Lake at rest',loc='left');ax[0].axvline(1,color='k',ls=':',lw=.8);ax[0].legend(frameon=False,fontsize=7);grid(ax[0])
    # Mean over all finite sampled tangent records, not an equal-dataset mean.
    vals=[100*mean(tangent,'rel_l2',model=m,diagnostic='analytic_linearized_swe') for m in MODELS]
    bars(ax[1],['Bathy','Geo','WB','TC'],vals,COLORS,'Mean relative $L_2$ error (%)','(b) Analytic physical tangent','.2f')
    save(fig,'03_equilibrium_tangent',['eq','tangent']+['eq_'+m for m in MODELS],'Lake-at-rest test on prospective_01 through t=20; raw Geo-CFO stops at the reported last valid time, WB and TC overlap at zero. Linear vertical scale preserves exact zeros. Vertical dotted line marks training horizon t=1. Analytic tangent error averaged over finite records across ID/E5/C5, sampled times and three Gaussian directions. The prescribed FV tangent is a distinct reference from the analytic tangent.')
    # 4: frozen gradient sensitivity.
    g=rows('grad');gr=rows('gradroll');variants=['native_fd','spline','zero_grad']; labs=['FD','Spline','Zero grad.'];cs=['#0072B2','#009E73','#CC79A7']
    fig,ax=panels(2,height=3)
    vals=[100*one(g,'mean_rel_l2',dataset='e5',model='geo_cfo',variant=v,reference='analytic_cell_average',region='interior') for v in variants]
    bars(ax[0],labs,vals,cs,'Gradient relative $L_2$ error (%)','(a) Gradient accuracy');ax[0].set_yscale('log');ax[0].set_ylim(.001,400)
    for i,val in enumerate(vals):ax[0].annotate(f'{val:.4g}',(i,val),xytext=(0,3),textcoords='offset points',ha='center',fontsize=7)
    grouped(ax[1],['ID','E5'],labs,[[100*one(gr,'mean_perturbation_rel_l2',dataset=d,model='geo_cfo',variant=v) for d in ['id','e5']] for v in variants],cs,'Mean perturbation error (%)','(b) Frozen-model rollout');ax[1].legend(frameon=False,loc='upper left')
    save(fig,'04_geometry_derivative',['grad','gradroll'],'Interior bathymetry-gradient error relative to analytic cell averages (E5, six nonzero-reference cases); trajectory perturbation error for frozen-model input replacements (ID six, E5 eight). No independently retrained encoder ablation is implied.')
    # 5: original checkpoint resolution consistency vs actual error.
    res=rows('res');gen=rows('gen');n=[128,256];rlabels=['128²','256²'];methods=['direct_direct','direct_canonical','cfo64_linear'];ml=['Direct','Canonical','Coarse linear'];mc=['#0072B2','#009E73','#777777']
    fig,ax=panels(3,width=7.6,height=3.15)
    grouped(ax[0],rlabels,ml[:2],[[100*mean(gen,'relative_l2',resolution=i,variant=v) for i in n] for v in ['direct','canonical']],mc[:2],'Mean discrepancy (%)','(a) Generator commutator')
    for a,metric,title in [(ax[1],'perturbation_rel_l2','(b) Perturbation error'),(ax[2],'subcell_detail_rel_l2','(c) Subcell detail error')]:
        grouped(a,rlabels,ml,[[100*one(res,metric,resolution=i,method=m) for i in n] for m in methods],mc,'Mean error (%)',title)
    ax[2].set_ylim(0, ax[2].get_ylim()[1]*1.26); ax[2].legend(frameon=False,fontsize=7,loc='upper left')
    save(fig,'05_resolution_consistency',['res','gen'],'Original submitted checkpoint, four matched cases per target resolution. Generator commutator measures restrict-after-evaluate versus evaluate-after-restrict (mean over sampled case-times); prediction metrics compare to the numerical references of X7B. Canonical branches improve consistency but interpolation retains lower error for these cases.')
    # 6: reference convergence and common-grid self convergence.
    r=rows('analytic');ref=rows('refine');fig,ax=panels(2,height=3.05)
    for case,label,c in [('smooth_simple_wave','Smooth wave','#0072B2'),('wet_dam_break','Wet dam break','#D55E00')]:
        ns=[64,128,256];ax[0].plot(ns,[100*one(r,'rel_l2',case=case,resolution=i,method='pyclaw') for i in ns],'-o',label=label,color=c)
    ax[0].set(yscale='log',xlabel='Grid resolution',ylabel='Full-state error (%)',xticks=[64,128,256]);ax[0].set_title('(a) Analytic benchmarks',loc='left');ax[0].legend(frameon=False);grid(ax[0])
    for row in ref:ax[1].plot([0,1],[100*float(row['relative_d64_128']),100*float(row['relative_d128_256'])],'-o',alpha=.6,label=row['case'].replace('_',' '))
    ax[1].set_xticks([0,1],['64 vs 128','128 vs 256']);ax[1].set_ylabel('Relative difference (%)');ax[1].set_title('(b) Common 64² grid',loc='left');ax[1].legend(frameon=False,fontsize=6.5);grid(ax[1])
    save(fig,'06_reference_convergence',['analytic','refine'],'Analytic benchmark full-state errors for the numerical solver and relative differences of successive resolutions on a common 64² grid for four cases. The 256² numerical reference is not an exact solution; no asymptotic convergence claim is made for the variable-bottom configurations.')
    # 7: measured training costs (matched base budget).
    tr=rows('train');fig,ax=panels(3,width=7.5,height=2.95)
    for a,metric,factor,title,unit,fmt in [(ax[0],'wall_seconds',1/60,'(a) End-to-end','Minutes','.2f'),(ax[1],'warm_optimizer_median_seconds',1,'(b) Warm update','Seconds','.3f'),(ax[2],'peak_host_RSS_MiB',1/1024,'(c) Peak host RSS','GiB','.2f')]:
        bars(a,['64²','128²'],[factor*one(tr,metric,resolution=i) for i in [64,128]],['#0072B2','#D55E00'],unit,title,fmt)
    save(fig,'07_training_cost',['train'],'New 1,000-update matched CPU base-training runs, validation every 200 updates. End-to-end time includes initialization, optimization, validation and final testing. Warm-update timing excludes the first optimizer call; memory is peak host process RSS, not GPU allocation. Historical two-stage duration is unavailable.')
    # 8: validation histories and matched-budget accuracy.
    acc=rows('accuracy');fig,ax=panels(2,width=7.5,height=3.2)
    for n,c in [(64,'#0072B2'),(128,'#D55E00')]:
        with np.load(paths['history'+str(n)],allow_pickle=False) as z:
            ep=z['validation_epochs'];va=z['validation_l2'];assert np.array_equal(ep,[200,400,600,800,1000]);assert np.isfinite(va).all();ax[0].plot(ep,100*va,'-o',color=c,label=f'{n}²')
    ax[0].set(xlabel='Optimizer update',ylabel='Validation error (%)');ax[0].set_title('(a) Learning histories',loc='left');ax[0].legend(frameon=False);grid(ax[0])
    methods=['coarse_direct128','coarse_canonical128','coarse_linear128','fine_native128','pyclaw_linear128']; labels=['Direct','Canonical','Coarse linear','Fine trained','PyClaw linear']
    vals=[100*one(acc,'full_rel_l2',method=m) for m in methods];bars(ax[1],labels,vals,['#0072B2','#009E73','#777777','#D55E00','#999999'],'Mean full-state error (%)','(b) Common 128² reference','.2f');ax[1].tick_params(axis='x',rotation=35)
    save(fig,'08_matched_budget_accuracy',['accuracy','history64','history128'],'New matched-budget base-training models, not the historical submitted weights. Validation continues to improve at update 1,000. Six common 128² test trajectories; direct methods use native fine initial conditions, interpolation starts on independently discretized coarse initial conditions. No converged fine-grid superiority claim.')
    # 9: inference measurements, separate source protocol for Bathy-CFO.
    p=rows('perf');bp=rows('bathyperf');br=rows('bathyram');fig,ax=panels(2,width=7.5,height=3.15)
    pkeys=['original','fixed','tc_cfo','pyclaw_64','pyclaw_256'];names=['Bathy','Geo','WB','TC','PyClaw 64²','PyClaw 256²'];colors=COLORS+['#444444','#AAAAAA']
    tm=[one(bp,'mean_median_warm_seconds',model='bathy_cfo',dataset='e5')]+[one(p,'mean_median_warm_seconds',model=m) for m in pkeys]
    ram=[mean(br,'peak_process_rss_mib',model='bathy_cfo')/1024]+[one(p,'mean_peak_process_rss_mib',model=m)/1024 for m in pkeys]
    bars(ax[0],names,tm,colors,'Seconds','(a) Warm rollout time');ax[0].set_yscale('log');bars(ax[1],names,ram,colors,'GiB','(b) Mean peak host RSS')
    for a in ax:a.tick_params(axis='x',rotation=35)
    save(fig,'09_inference_cost',['perf','bathyperf','bathyram'],'CPU warm-rollout benchmarks over four E5 cases. Geo/WB/TC and PyClaw from X6C6D, Bathy from X6C6E9; measured scopes differ slightly and should be identified in the manuscript. Memory is mean per-case peak host process RSS. PyClaw 256² uses a finer grid, not a matched-accuracy speed comparison.')

def main():
    global paths,out,inventory
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--repo',type=Path,default=Path('.'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();repo=a.repo.resolve();out=a.out.resolve();paths={};inventory=[]
    errors=[]
    for key,s in SOURCES.items():
        path=repo/s['path'];paths[key]=path
        if not path.is_file():errors.append(f'MISSING: {s["path"]}')
        elif hashlib.sha256(path.read_bytes()).hexdigest()!=s['sha256']:errors.append(f'HASH MISMATCH: {s["path"]}')
    if errors:raise SystemExit('\n'.join(errors))
    out.mkdir(parents=True,exist_ok=True);plot_all()
    (out/'figure_inventory.json').write_text(json.dumps(inventory,indent=2)+'\n')
    with (out/'source_manifest.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['key','path','sha256','archive']);w.writeheader();w.writerows([{'key':k,**v} for k,v in SOURCES.items()])
    (out/'captions.txt').write_text('\n\n'.join(x['figure']+'\n'+x['caption'] for x in inventory)+'\n')
    (out/'summary.json').write_text(json.dumps({'completed':True,'source_files_verified':len(paths),'figures':len(inventory),'formats':['pdf','png','svg'],'scope':'Quantitative summaries only; spatial field panels and reviewer mapping remain separate.'},indent=2)+'\n')
    print((out/'summary.json').read_text()); print('OUTPUT:',out)
if __name__=='__main__':main()
