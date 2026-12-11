#!/usr/bin/env python3
"""Retrospective temporal alignment; no inference or extrapolation."""
import argparse,json
from pathlib import Path
import numpy as np
import rev09x_propagation_diagnostics_v1 as d
import matplotlib.pyplot as plt
CAL=('D1_center_flat','E1_center_gaussian'); TEST=('D2_shift_flat','E2_shift_ridge')
METHODS=('original','fixed_eta1p5'); ALPHAS=np.round(np.linspace(.4,1.,61),8)
def load_case(root,refs,case,config):
    p=root/case/'fields.npz';rp=refs/case/'reference.npz'
    if d.sha(rp)!=config['reference_hashes'][case]:raise ValueError('reference hash mismatch '+case)
    with np.load(p,allow_pickle=False) as z:a={k:z[k] for k in z.files}
    with np.load(rp,allow_pickle=False) as z:
        for k in ('time','x','y','bathymetry','initial','pyclaw_n64','pyclaw_n128','pyclaw_n256'):
            if not np.array_equal(a[k],z[k]):raise ValueError('reference mismatch '+k)
    t=a['time'];assert np.allclose(t,np.arange(51)*.02,rtol=0,atol=1e-10)
    for m in (*METHODS,'pyclaw_n256','pyclaw_n64'):
        q=a[m].astype(float);assert q.shape==(51,64,64,3) and np.isfinite(q).all() and q[...,0].min()>0
        assert np.allclose(q[0],a['initial'],atol=1e-7,rtol=0)
        if m in METHODS:assert np.array_equal(a[m+'_time'],t)
        a[m]=q
    return a
def interp(q,t,s):
    if min(s)<t[0]-1e-12 or max(s)>t[-1]+1e-12:raise ValueError('no extrapolation')
    k=np.clip(np.searchsorted(t,s,side='right')-1,0,len(t)-2);w=((s-t[k])/(t[k+1]-t[k])).reshape((-1,)+(1,)*(q.ndim-1))
    return (1-w)*q[k]+w*q[k+1]
def norm(a):return float(np.sqrt(np.sum(a*a,dtype=np.float64)))
def score(q,r,base):
    z=q[1:]-r[1:];return .5*((norm(z[...,0])/base[0])**2+(norm(z[...,1:])/base[1])**2)
def prof(q,b,x,y,center):
    pq=d.polar(q,x,y,center);pb=d.polar(b[None,...,None],x,y,center)[0,...,0];mr,_=d.decompose(pq[...,1:],np.cos(d.TH),np.sin(d.TH))
    return (pq[...,0]+pb).mean(2),(mr/pq[...,0]).mean(2),mr.mean(2)
def features(q,r,a,case):
    x,y,b=a['x'],a['y'],a['bathymetry'];center=d.CASES[case];X,Y=np.meshgrid(x,y,indexing='ij');mask=np.hypot(X-center[0],Y-center[1])<=.6
    uv=q[-1,...,1:]/q[-1,...,0,None];rv=r[-1,...,1:]/r[-1,...,0,None]
    eta,ur,mr=prof(q[-1:],b,x,y,center);er,ev,es=d.peak(eta[0]-1.5,d.R>=.6);re,ru,rm=prof(r[-1:],b,x,y,center);rr,_,rs=d.peak(re[0]-1.5,d.R>=.6)
    return dict(full_rel_l2=d.ratio(norm(q-r),norm(r)),perturbation_rel_l2=d.ratio(norm(q-r),norm(r-np.stack([1.5-b,np.zeros_like(b),np.zeros_like(b)],-1))),inner_velocity_rel_l2=d.ratio(norm((uv-rv)[mask]),norm(rv[mask])),inner_velocity_cosine=d.ratio(float(np.sum(uv[mask]*rv[mask])),norm(uv[mask])*norm(rv[mask])),peak_radius=er,reference_peak_radius=rr,peak_status=es,reference_peak_status=rs,inner_radial_min=float(ur[0,d.R<=.6].min()),reference_inner_radial_min=float(ru[0,d.R<=.6].min()),reversal_radius=d.reversal(ur[0]),reference_reversal_radius=d.reversal(ru[0]))
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--input',type=Path,default=Path('results/pof_revision/REV03DE_MPS_full_v1'));p.add_argument('--references',type=Path,default=Path('results/pof_revision/REV03DE_reference_full_v1'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    cfg=json.loads((a.input/'configuration.json').read_text());assert cfg['checkpoint_sha256']==d.EXPECTED
    tt=np.linspace(0,1,51);assert np.max(abs(interp(2*tt[:,None]+1,tt,tt*.67)[:,0]-(2*tt*.67+1)))<1e-12
    data={c:load_case(a.input,a.references,c,cfg) for c in (*CAL,*TEST)};rows=[];fits={};scores={};bases={}
    for case,z in data.items():
        r=z['pyclaw_n256'];t=z['time'];base=(norm(r[1:,...,0]-(1.5-z['bathymetry'])),norm(r[1:,...,1:]));bases[case]=base
        for alpha in ALPHAS:
            target=interp(r,t,alpha*t)
            for m in METHODS:
                sc=score(z[m],target,base);scores[case,m,float(alpha)]=sc;rows.append(dict(case=case,method=m,split='calibration' if case in CAL else 'transfer',alpha=float(alpha),balanced_mse=sc))
    for m in METHODS:fits[m]=float(min(ALPHAS,key=lambda a:np.mean([scores[c,m,float(a)] for c in CAL])))
    d.csvout(a.out/'alpha_sweep.csv',rows);result=[]
    for case,z in data.items():
        t=z['time'];r=z['pyclaw_n256'];b=z['bathymetry'];center=d.CASES[case];folder=a.out/case;folder.mkdir(exist_ok=True)
        for m in METHODS:
            alpha=fits[m];target=interp(r,t,alpha*t);q=z[m];base=bases[case]
            for kind,ref,aa in [('same_time',r,1.),('frozen_alignment',target,alpha)]:result.append(dict(case=case,method=m,split='calibration' if case in CAL else 'transfer',comparison=kind,alpha=aa,balanced_mse=score(q,ref,base),**features(q,ref,z,case)))
            best=float(min(ALPHAS,key=lambda a:scores[case,m,float(a)]));result.append(dict(case=case,method=m,split='calibration' if case in CAL else 'transfer',comparison='oracle_diagnostic',alpha=best,balanced_mse=scores[case,m,best]))
            fig,axs=plt.subplots(1,3,figsize=(9,3),layout='constrained')
            for qq,label,style in [(r,'Reference t=1','-'),(target,f'Reference t={alpha:.2f}',':'),(q,'CFO t=1','--')]:
                for ax,v,yl in zip(axs,prof(qq[-1:],b,z['x'],z['y'],center),['Free surface','Radial velocity','Radial momentum']):ax.plot(d.R,v[0],style,label=label);ax.set(xlabel='Radius',ylabel=yl);ax.grid(alpha=.2)
            axs[0].legend(fontsize=7);d.save(fig,folder,m+'_aligned_profiles')
        print(case,'completed',flush=True)
    d.csvout(a.out/'alignment_metrics.csv',result)
    # Terrain response from paired flat/nonflat histories; one frozen alpha per model.
    cf=[]
    for flat,terrain in [(CAL[0],CAL[1]),(TEST[0],TEST[1])]:
        f,z=data[flat],data[terrain];t=z['time']
        assert np.array_equal(t,f['time'])
        def effect(qf,qz):return (qz-qz[0])-(qf-qf[0])
        ref=effect(f['pyclaw_n256'],z['pyclaw_n256'])
        for m in METHODS:
            pred=effect(f[m],z[m])
            for kind,alpha in [('same_time',1.),('frozen_alignment',fits[m])]:
                r=interp(ref,t,alpha*t);err=norm(pred-r)
                cf.append(dict(pair=terrain,method=m,comparison=kind,alpha=alpha,relative_l2=d.ratio(err,norm(r)),fixed_denominator_relative_l2=d.ratio(err,norm(ref)),cosine=d.ratio(float(np.sum(pred*r)),norm(pred)*norm(r))))
    d.csvout(a.out/'counterfactual_alignment.csv',cf)
    fig,axs=plt.subplots(1,2,figsize=(7.1,3),layout='constrained')
    for ax,m in zip(axs,METHODS):
        for c in (*CAL,*TEST):ax.plot(ALPHAS,[scores[c,m,float(x)] for x in ALPHAS],ls='-' if c in CAL else '--',label=c)
        ax.axvline(fits[m],color='black',ls=':');ax.set(xlabel='alpha',ylabel='Balanced MSE',title=m);ax.legend(fontsize=6)
    d.save(fig,a.out,'alignment_sweep');d.dump(a.out/'summary.json',dict(pass_check=True,frozen_alpha=fits,calibration=list(CAL),retrospective_transfer=list(TEST),note='Earlier reference times only. Fixed same-time perturbation and momentum norms for fitting. Not a physical correction or prospective validation.',source_config_sha256=d.sha(a.input/'configuration.json')))
if __name__=='__main__':main()
