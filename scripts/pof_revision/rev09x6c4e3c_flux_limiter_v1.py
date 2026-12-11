#!/usr/bin/env python3
"""REV09X6C4E3C1/C2: replay original SSPRK3, audit local failures, then limit
learned face fluxes using donor-cell depth budgets at every Euler substage.
No retraining. Source remains unchanged and must have zero mass component.
This is a conditional wet-depth bound, not an invariant-domain/entropy proof.
"""
from pathlib import Path
import argparse, json, time, csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import rev09x6c4e3_frozen_tangent_memory_v1 as e3
b,fv,a6,d=e3.b,e3.fv,e3.a6,e3.d
VERSION='X6C4E3C_v1'


def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,np.generic): return clean(x.item())
    if isinstance(x,float) and not np.isfinite(x): return None
    return x

def write(p,x): p.write_text(json.dumps(clean(x),indent=2,allow_nan=False)+'\n')
def table(p,rows):
    if rows: d.csvout(p,[clean(r) for r in rows])
def stats_state(q):
    if not np.isfinite(q).all():return dict(depth_min=None,velocity_max=None,state_max=None)
    h=q[...,0];uv=np.divide(abs(q[...,1:]),h[...,None],out=np.full_like(q[...,1:],np.inf),where=h[...,None]>0)
    return dict(depth_min=float(h.min()),velocity_max=float(uv.max()),state_max=float(abs(q).max()))
def check(q,label,envelope=True):
    if not np.isfinite(q).all():raise FloatingPointError(label+': nonfinite state')
    if q[...,0].min()<=fv.FLOOR:raise FloatingPointError(label+': depth floor')
    if envelope:
        if abs(q).max()>100:raise FloatingPointError(label+': state magnitude > 100')
        if abs(q[...,1:]/q[...,0,None]).max()>50:raise FloatingPointError(label+': velocity component > 50')

def limit_flux(base,fx,fy,src,dt,dx,rho):
    """base = physical-only Euler state, signed mass flux positive along axes.
    Ignore incoming correction when computing each donor's removal budget.
    Boundary faces have one internal cell; external donor is unconstrained.
    Same alpha scales all 3 components of each shared face flux.
    """
    h=base[...,0]
    if not np.isfinite(base).all() or h.min()<=2*fv.FLOOR:raise FloatingPointError('physical Euler depth not admissible for limiter')
    if not np.isfinite(fx).all() or not np.isfinite(fy).all() or not np.isfinite(src).all():raise FloatingPointError('nonfinite learned flux/source')
    if np.max(abs(src[...,0]))!=0:raise ValueError('nonzero learned mass source; proof not applicable')
    x,y=fx[...,0],fy[...,0];target=np.maximum(rho*h,2*fv.FLOOR)
    loss=dt/dx*(np.maximum(x[1:],0)+np.maximum(-x[:-1],0)+np.maximum(y[:,1:],0)+np.maximum(-y[:,:-1],0))
    avail=h-target
    r=np.ones_like(h);mask=loss>avail
    r[mask]=np.maximum(0.,(1-1e-12)*avail[mask]/loss[mask])
    ax=np.ones_like(x);ay=np.ones_like(y)
    ax[1:]=np.where(x[1:]>0,r,ax[1:]);ax[:-1]=np.where(x[:-1]<0,r,ax[:-1])
    ay[:,1:]=np.where(y[:,1:]>0,r,ay[:,1:]);ay[:,:-1]=np.where(y[:,:-1]<0,r,ay[:,:-1])
    lx=fx*ax[...,None];ly=fy*ay[...,None]
    updated=base+dt*(-a6.div(lx,ly,dx)+src)
    if (updated[...,0]-target).min() < -1e-12*max(1.,float(h.max())):raise FloatingPointError('limited Euler depth bound violated')
    return lx,ly,ax,ay,target

class Audit:
    def __init__(self,folder,enabled=True):
        self.folder=folder;self.enabled=enabled;self.rows=[];self.rejections=[];self.accepts=[];self.maps=None;self.first=None;self.worst=None;self.best_depth=np.inf;self.last_reject=None;self.first_state_reject=None
    def stage(self,meta,q,m,k,fx,fy,src,dt,dx,ax,ay,target,raw,base,euler):
        if not self.enabled:return
        z=stats_state(raw);v=stats_state(euler);finite=np.isfinite(raw[...,0]).all();i,j=np.unravel_index(np.argmin(raw[...,0]),raw.shape[:2]) if finite else (0,0)
        vel=np.divide(abs(raw[...,1:]),raw[...,0,None],out=np.full_like(raw[...,1:],np.inf),where=raw[...,0,None]>0)
        vi,vj,vc=np.unravel_index(np.argmax(vel),vel.shape) if np.isfinite(raw).all() else (0,0,0)
        row=dict(**meta,raw_depth_min=z['depth_min'],raw_velocity_max=z['velocity_max'],raw_state_max=z['state_max'],physical_depth_min=float(base[...,0].min()),corrected_euler_depth_min=v['depth_min'],corrected_euler_velocity_max=v['velocity_max'],i=int(i),j=int(j),x=float(-2.5+(i+.5)*dx),y=float(-2.5+(j+.5)*dx),velocity_i=int(vi),velocity_j=int(vj),velocity_component=int(vc),old_depth=float(q[i,j,0]),physical_depth=float(base[i,j,0]),raw_depth=float(raw[i,j,0]),physical_depth_rate=float(k[i,j,0]),learned_depth_rate=float(-a6.div(fx,fy,dx)[i,j,0]),source_depth_rate=float(src[i,j,0]),flux_left=float(fx[i,j,0]),flux_right=float(fx[i+1,j,0]),flux_bottom=float(fy[i,j,0]),flux_top=float(fy[i,j+1,0]),alpha_min=float(min(ax.min(),ay.min())),limited_fraction=float((np.count_nonzero(ax<1)+np.count_nonzero(ay<1))/(ax.size+ay.size)),target_min=float(target.min()) if target is not None else None)
        self.rows.append(row)
        self.maps=dict(q=q.copy(),memory=m.copy(),physical_euler=base.copy(),raw_euler=raw.copy(),corrected_euler=euler.copy(),raw_fx=fx.copy(),raw_fy=fy.copy(),source=src.copy(),alpha_x=ax.copy(),alpha_y=ay.copy(),time=np.array(meta['time']),dt=np.array(dt),stage=np.array(meta['stage']))
        if finite and row['raw_depth_min']<self.best_depth:self.best_depth=row['raw_depth_min'];self.worst=self.maps
    def candidate(self,q,m):
        if not self.enabled or self.maps is None:return
        self.maps['rk_candidate']=q.copy();self.maps['rk_memory']=m.copy()
        self.rows[-1].update({'rk_'+k:v for k,v in stats_state(q).items()})
        self.rows[-1].update({'rk_memory_'+k:v for k,v in stats_state(m).items()})
    def rejected(self,meta,reason):
        if not self.enabled:return
        row=dict(**meta,reason=reason)
        if self.maps is not None:
            row['last_evaluated_stage']=int(self.maps['stage']);row.update({'rk_'+k:v for k,v in stats_state(self.maps.get('rk_candidate',self.maps['corrected_euler'])).items()})
        self.rejections.append(row);self.last_reject=self.maps
        if self.first is None:self.first=self.maps
        if 'CFL' not in reason and self.first_state_reject is None:self.first_state_reject=self.maps
    def flush(self):
        if not self.enabled:return
        table(self.folder/'stage_audit.csv',self.rows);table(self.folder/'rejections.csv',self.rejections);table(self.folder/'accepted_steps.csv',self.accepts)
        for name,z in [('first_rejection',self.first),('last_rejection',self.last_reject),('first_non_cfl_rejection',self.first_state_reject),('worst_raw_depth',self.worst)]:
            if z is None:continue
            np.savez_compressed(self.folder/(name+'.npz'),**z)
            fig,axs=plt.subplots(1,3,figsize=(12,4),layout='constrained')
            for ax,k in zip(axs,['physical_euler','raw_euler','corrected_euler']):
                im=ax.imshow(z[k][...,0].T,origin='lower',extent=(-2.5,2.5,-2.5,2.5));fig.colorbar(im,ax=ax,shrink=.7);ax.set(title=k,xlabel='x',ylabel='y')
            d.save(fig,self.folder,name)
            if 'rk_candidate' in z:
                qq=z['rk_candidate'];h=qq[...,0];v=np.divide(np.max(abs(qq[...,1:]),axis=-1),h,out=np.full_like(h,np.nan),where=h>0)
                fig,axs=plt.subplots(1,2,figsize=(8,4),layout='constrained')
                for ax,data,label in zip(axs,[h,v],['Actual RK candidate depth','Actual RK candidate max |velocity component|']):
                    im=ax.imshow(data.T,origin='lower',extent=(-2.5,2.5,-2.5,2.5));fig.colorbar(im,ax=ax,shrink=.75);ax.set(title=label,xlabel='x',ylabel='y')
                d.save(fig,self.folder,name+'_rk')
        if self.accepts:
            fig,axs=plt.subplots(1,2,figsize=(9,4),layout='constrained');t=[r['time'] for r in self.accepts]
            axs[0].plot(t,[r['depth_min'] for r in self.accepts]);axs[0].set(xlabel='Time',ylabel='Min depth');axs[1].semilogy(t,[r['dt'] for r in self.accepts]);axs[1].set(xlabel='Time',ylabel='Accepted dt');d.save(fig,self.folder,'depth_dt_history')

def evolve(q0,bed,ts,w,kind,tau,rho=None,audit=None):
    # rho=None is exact raw E3 replay (same stages, checks and CFL arithmetic).
    q=q0.copy();mem=q.copy();feat=e3.Features(bed,q0);dx=5/len(bed);m0=fv.mass(q,dx);budget=0.;frames=[q.copy()];hist=[]
    accepted=rejected=0;minimum=float(q[...,0].min());maxdef=maxcfl=0.;t=float(ts[0]);start=time.perf_counter();active=kind in (*e3.NEW,'joint_memory');alpha_min=1.;limited_sum=0.;face_count=0;stage_count=0;min_margin=np.inf
    last_reason='';last_dt=None
    def summary():return dict(seconds=time.perf_counter()-start,accepted_steps=accepted,rejected_steps=rejected,min_stage_depth=minimum,max_stage_cfl=maxcfl,relative_mass_defect=maxdef/abs(m0),last_time=t,last_dt=last_dt,last_rejection_reason=last_reason,min_alpha=alpha_min,limited_face_fraction=limited_sum/max(1,face_count),accepted_euler_stages=stage_count,min_accepted_euler_depth_margin=min_margin if np.isfinite(min_margin) else None)
    def stage(q,m):
        check(q,'stage input');k,f,s=fv.rhs(q,bed,dx,'hll2')
        if active:check(m,'memory input',False)
        if kind=='baseline':
            n=len(bed);corr=np.zeros_like(q);fx=np.zeros((n+1,n,3));fy=np.zeros((n,n+1,3));src=np.zeros_like(q)
        else:corr,fx,fy,src=e3.predict(q,m,feat,w,kind)
        if not np.isfinite(corr).all():raise FloatingPointError('nonfinite correction')
        return k,corr,fx,fy,src,(q-m)/tau if active else np.zeros_like(m),f,s
    def euler(q,m,st,dt,meta):
        k,c,fx,fy,src,l,f,s=st;base=q+dt*k;raw=q+dt*(k+c);target=None
        ax=np.ones(fx.shape[:2]);ay=np.ones(fy.shape[:2]);lx,ly=fx,fy
        if rho is not None and kind!='baseline':
            lx,ly,ax,ay,target=limit_flux(base,fx,fy,src,dt,dx,rho);rhs=k-a6.div(lx,ly,dx)+src
            # Preserve original arithmetic when limiter is inactive.
            if np.all(ax==1) and np.all(ay==1):rhs=k+c
        else:rhs=k+c
        eq=q+dt*rhs
        if audit:audit.stage(meta,q,m,k,fx,fy,src,dt,dx,ax,ay,target,raw,base,eq)
        if target is not None and eq[...,0].min()<=fv.FLOOR:raise FloatingPointError('limited Euler depth floor')
        margin=float((eq[...,0]-target).min()) if target is not None else np.inf
        return rhs,l,f+a6.outflow(lx,ly,dx),s,(float(min(ax.min(),ay.min())),int(np.count_nonzero(ax<1)+np.count_nonzero(ay<1)),ax.size+ay.size,margin)
    try:
        for target in ts[1:]:
            while t<target-1e-13:
                st1=stage(q,mem);dt=min(target-t,tau,fv.CFL/max(st1[-1],1e-14))
                for attempt in range(24):
                    meta=dict(time=t,dt=dt,step=accepted,attempt=attempt);last_dt=float(dt)
                    if audit:audit.maps=None
                    try:
                        k1,l1,f1,s1,a1=euler(q,mem,st1,dt,dict(**meta,stage=1));q1=q+dt*k1;m1=mem+dt*l1
                        if audit:audit.candidate(q1,m1)
                        st2=stage(q1,m1)
                        k2,l2,f2,s2,a2=euler(q1,m1,st2,dt,dict(**meta,stage=2));q2=q+.25*((q1-q)+dt*k2);m2=mem+.25*((m1-mem)+dt*l2)
                        if audit:audit.candidate(q2,m2)
                        st3=stage(q2,m2)
                        k3,l3,f3,s3,a3=euler(q2,m2,st3,dt,dict(**meta,stage=3));qn=q+2/3*((q2-q)+dt*k3);mn=mem+2/3*((m2-mem)+dt*l3)
                        if audit:audit.candidate(qn,mn)
                        # Match original final check ordering for raw replay.
                        check(qn,'final water',False)
                        if active:check(mn,'final memory',False)
                        check(qn,'final water')
                        cfl=dt*max(s1,s2,s3)
                        if cfl>fv.CFL*(1+1e-12):raise FloatingPointError('stage CFL')
                        break
                    except FloatingPointError as exc:
                        last_reason=str(exc);rejected+=1
                        if audit:audit.rejected(meta,last_reason)
                        dt*=.5
                else:raise RuntimeError('rejection limit')
                if dt<1e-10 or accepted>=20000:raise RuntimeError('step limit')
                budget+=dt*(f1/6+f2/6+2*f3/3);q,mem=qn,mn;t+=dt;accepted+=1
                minimum=min(minimum,float(q1[...,0].min()),float(q2[...,0].min()),float(q[...,0].min()));maxdef=max(maxdef,abs(fv.mass(q,dx)-m0+budget));maxcfl=max(maxcfl,cfl)
                for aa,ll,nn,margin in (a1,a2,a3):alpha_min=min(alpha_min,aa);limited_sum+=ll;face_count+=nn;stage_count+=1;min_margin=min(min_margin,margin)
                if audit and audit.enabled:audit.accepts.append(dict(time=t,dt=dt,depth_min=float(q[...,0].min()),velocity_max=float(abs(q[...,1:]/q[...,0,None]).max()),alpha_min=min(a1[0],a2[0],a3[0])))
            t=float(target);frames.append(q.copy());hist.append(dict(time=t,mass=fv.mass(q,dx),integrated_outflow=budget,mass_defect=fv.mass(q,dx)-m0+budget))
    except (FloatingPointError,RuntimeError) as exc:return np.stack(frames),dict(status='failed',reason=str(exc),**summary()),hist
    return np.stack(frames),dict(status='completed',**summary()),hist

def self_test(a):
    rng=np.random.default_rng(24);rows=[]
    for n in (8,64):
        dx=5/n;dt=.01;base=np.zeros((n,n,3));base[...,0]=rng.uniform(.3,2,(n,n));fx=rng.normal(size=(n+1,n,3))*50;fy=rng.normal(size=(n,n+1,3))*50;src=np.zeros_like(base)
        for rho in (.1,.5,.9):
            lx,ly,ax,ay,target=limit_flux(base,fx,fy,src,dt,dx,rho);q=base-dt*a6.div(lx,ly,dx);margin=float((q[...,0]-target).min());defect=abs(fv.mass(q,dx)-fv.mass(base,dx)+dt*a6.outflow(lx,ly,dx));ok=margin>=-1e-12 and defect<1e-10 and min(ax.min(),ay.min())>=0 and max(ax.max(),ay.max())<=1
            rows.append(dict(n=n,rho=rho,check='donor_budget_open_boundaries',margin=margin,mass_defect=defect,pass_check=bool(ok)))
            zx,zy,xx,yy,_=limit_flux(base,fx*0,fy*0,src,dt,dx,rho);rows.append(dict(n=n,rho=rho,check='zero_flux',pass_check=bool(np.all(xx==1) and np.all(yy==1) and np.all(zx==0) and np.all(zy==0))))
    f,w=e3.load_new(a.fit);n=12;dx=5/n;x=-2.5+(np.arange(n)+.5)*dx;X,Y=np.meshgrid(x,x,indexing='ij');bed=.2*np.exp(-X*X-Y*Y);q=b.eq(bed,1.5);ts=np.array([0.,.02,.04]);moving=q.copy();moving[...,0]+=.03*np.exp(-X*X-Y*Y)
    for kind in e3.MODELS:
        for state in (q,moving):
            raw,st,_=evolve(state,bed,ts,w.get(kind),kind,f['tau']);ref,_,_=e3.evolve(state,bed,ts,w.get(kind),kind,f['tau']);err=float(abs(raw-ref).max());rows.append(dict(model=kind,check='raw_replay',error=err,pass_check=bool(st['status']=='completed' and err<1e-12)))
        pred,st,_=evolve(q,bed,ts,w.get(kind),kind,f['tau'],.5);err=float(abs(pred-q).max());rows.append(dict(model=kind,check='limited_equilibrium',error=err,pass_check=bool(st['status']=='completed' and err<1e-10 and st['relative_mass_defect']<1e-10 and st['min_alpha']==1)))
    table(a.out/'checks.csv',rows);ok=all(r['pass_check'] for r in rows);write(a.out/'summary.json',dict(version=VERSION,pass_check=ok,rows=rows));print('SELF TEST', 'PASSED' if ok else 'FAILED');
    if not ok:raise RuntimeError('self test failed')

def evaluate(a):
    m,f,w,fresh=e3.check_eval(a);rows=[];preds_by={}
    cases=[s for s in m['cases'] if s['split'] in a.splits and (not a.ids or s['case'] in a.ids)]
    if not cases:raise ValueError('no selected cases')
    for s in cases:
        z=e3.read_checked(a.data,s,f,fresh);r=z['reference'];bed=z['bathymetry'];ts=z['time'];folder=a.out/s['case'];folder.mkdir();preds={}
        for kind in a.models:
            settings=[None] if kind=='baseline' or a.mode=='diagnose' else ([None] if a.include_raw else [])+a.rhos
            for rho in settings:
                label=kind if rho is None else f'{kind}_rho{rho:g}';dest=folder/label;dest.mkdir();audit=Audit(dest,a.audit or a.mode=='diagnose');q,st,hist=evolve(r[0],bed,ts,w.get(kind),kind,f['tau'],rho,audit if audit.enabled else None);audit.flush();table(dest/'mass.csv',hist)
                row=dict(case=s['case'],split=s['split'],terrain=s['terrain'],model=kind,variant=label,rho=rho,**st)
                if st['status']=='completed':
                    row.update(b.measure(q,r,bed,s,ts));preds[label]=q
                    if st['relative_mass_defect']>1e-10:row['status']='failed';row['reason']='mass audit failed';preds.pop(label)
                if audit.rejections:
                    from collections import Counter
                    row['rejection_counts']=json.dumps(dict(Counter(x['reason'] for x in audit.rejections)),sort_keys=True)
                rows.append(row);table(a.out/'rollout_metrics.csv',rows);print(s['case'],label,row['status'],row['last_time'],row['min_stage_depth'],row['min_alpha'],flush=True)
        np.savez_compressed(folder/'fields.npz',reference=r,bathymetry=bed,time=ts,**preds)
        if not a.no_plots and preds:b.plots(folder,z,preds,s,'Restricted HLL2 256')
    variants=list(dict.fromkeys(r['variant'] for r in rows));by={(r['case'],r['variant']):r for r in rows};ids=[s['case'] for s in cases];common=[c for c in ids if all(by[c,k]['status']=='completed' for k in variants)];summary=[];metrics=('full_rel_l2','perturbation_rel_l2','inner_velocity_rel_l2')
    for v in variants:
        rr=[r for r in rows if r['variant']==v];ok=[r for r in rr if r['status']=='completed'];rec=dict(variant=v,attempted=len(rr),completed=len(ok),common_complete=len(common),mean_completion_time=float(np.mean([r['last_time'] for r in rr])),min_alpha=min(r['min_alpha'] for r in rr),mean_limited_face_fraction=float(np.mean([r['limited_face_fraction'] for r in rr])))
        for k in metrics:
            for name,group in [('completed',ok),('common',[by[c,v] for c in common])]:
                vs=[r[k] for r in group if r.get(k) is not None];rec[name+'_mean_'+k]=float(np.mean(vs)) if vs else None
        summary.append(rec)
    table(a.out/'paired_summary.csv',summary);write(a.out/'summary.json',dict(version=VERSION,fit_sha256=b.digest(a.fit/'fit.json'),mode=a.mode,attempted=len(rows),completed=sum(r['status']=='completed' for r in rows),common_complete_cases=common,rows=rows,note='Completed-only means are not comparable when cases differ; no test tuning. Limiter statistics count accepted Euler stages only.'))
    # Compact comparative figures; completion and errors separated.
    fig,axs=plt.subplots(1,2,figsize=(max(9,len(variants)*.65),4),layout='constrained');axs[0].bar(variants,[r['completed'] for r in summary]);axs[0].set(ylabel='Completed cases',ylim=(0,len(ids)+.1));axs[1].bar(variants,[100*r['mean_limited_face_fraction'] for r in summary]);axs[1].set(ylabel='Limited faces (% of accepted stage faces)')
    for ax in axs:ax.tick_params(axis='x',rotation=60,labelsize=8)
    d.save(fig,a.out,'completion_limiter')
    if common and all(r['common_mean_perturbation_rel_l2'] is not None for r in summary):
        fig,ax=plt.subplots(figsize=(max(7,len(variants)*.65),4),layout='constrained');ax.bar(variants,[100*r['common_mean_perturbation_rel_l2'] for r in summary]);ax.set(ylabel='Common-case perturbation error (%)');ax.tick_params(axis='x',rotation=60,labelsize=8);d.save(fig,a.out,'paired_error')

def equilibrium(a):
    m,f,w,_=e3.check_eval(a);rows=[];ts=np.linspace(0,a.tfinal,round(a.tfinal/.1)+1)
    for terrain in a.terrains:
        s=next(s for s in m['cases'] if s['terrain']==terrain);bed,_=b.initial(s,m['coarse'])
        for eta in a.etas:
            q0=b.eq(bed,eta)
            for kind in a.models:
                for rho in ([None] if kind=='baseline' else a.rhos):
                    q,st,hist=evolve(q0,bed,ts,w.get(kind),kind,f['tau'],rho);drift=np.max(abs(q-q0),axis=(1,2,3));peak=float(drift.max());row=dict(terrain=terrain,eta=eta,model=kind,rho=rho,peak_drift=peak,pass_check=bool(st['status']=='completed' and peak<=1e-10 and st['relative_mass_defect']<=1e-10),**st);rows.append(row);tag=f'{terrain}_eta{eta:g}_{kind}_rho{rho}';table(a.out/(tag+'_trace.csv'),[dict(time=float(t),drift=float(v)) for t,v in zip(ts,drift)]);table(a.out/'equilibrium_metrics.csv',rows);print(tag,row['pass_check'],peak,flush=True)
    write(a.out/'summary.json',dict(version=VERSION,attempted=len(rows),passed=sum(r['pass_check'] for r in rows),rows=rows))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',required=True,choices=['self-test','diagnose','evaluate','equilibrium']);p.add_argument('--data',type=Path);p.add_argument('--fit',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--models',nargs='+',choices=e3.MODELS,default=list(e3.MODELS));p.add_argument('--rhos',nargs='+',type=float,default=[.1,.5,.9]);p.add_argument('--splits',nargs='+',choices=['val','test'],default=['val']);p.add_argument('--ids',nargs='+');p.add_argument('--include-raw',action='store_true');p.add_argument('--audit',action='store_true');p.add_argument('--no-plots',action='store_true');p.add_argument('--terrains',nargs='+',choices=b.NAMES,default=['gaussian']);p.add_argument('--etas',nargs='+',type=float,default=[1.5,2.]);p.add_argument('--tfinal',type=float,default=20.)
    a=p.parse_args()
    if a.mode!='self-test' and a.data is None:p.error('--data required')
    if any(not 0<=v<1 for v in a.rhos) or len(set(a.rhos))!=len(a.rhos):p.error('unique rho in [0,1) required')
    if len(set(a.models))!=len(a.models) or a.tfinal<=0:p.error('invalid arguments')
    for path in (a.data,a.fit):
        if path and (a.out.resolve()==path.resolve() or path.resolve() in a.out.resolve().parents):p.error('output must not be input/nested under input')
    if a.out.exists() and any(a.out.iterdir()):p.error('output directory not empty: use a new suffix')
    a.out.mkdir(parents=True,exist_ok=True);write(a.out/'configuration.json',dict(version=VERSION,**{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}))
    if a.mode=='self-test':self_test(a)
    elif a.mode=='equilibrium':equilibrium(a)
    else:evaluate(a)
if __name__=='__main__':main()
