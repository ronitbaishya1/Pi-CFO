#!/usr/bin/env python3
"""REV09X6C4E3C3: global/local convex correction of wet-bed learned SWE fluxes.
Uses immutable E3 weights. Guarantees conditional on admissible physical Euler
states; no entropy or general stability theorem. Local convex decomposition uses
four signed face increments and a fifth source increment. No state clipping.
"""
from pathlib import Path
import argparse, itertools, time
from collections import Counter
import numpy as np
import rev09x6c4e3c_flux_limiter_v1 as old
from rev09x6c4e3c_flux_limiter_v1 import e3,b,fv,a6,d,write,table,plt
VERSION='X6C4E3C3_v1'
METHODS=('raw','depth','global','local','localcap')

def speed(q): return np.linalg.norm(q[...,1:],axis=-1)/q[...,0]
def bounds(q0,kappa,hfrac):
    return float(np.max(speed(q0))+kappa*np.sqrt(fv.G*np.max(q0[...,0]))),max(2*fv.FLOOR,hfrac*float(q0[...,0].min()))
def margin(q,H,U):
    return q[...,0]-H,U*q[...,0]-np.linalg.norm(q[...,1:],axis=-1)
def valid(q,H,U):
    a,c=margin(q,H,U);return np.isfinite(q).all() and a.min()>=-2e-12 and c.min()>=-2e-12

def line_alpha(base,dq,H,U):
    """Largest feasible fraction along each independent line, to bisection tolerance.
    All base states must be feasible. Convexity implies a single admissible interval.
    """
    if not valid(base,H,U): raise FloatingPointError('physical Euler outside fixed admissibility envelope')
    if not np.isfinite(dq).all():raise FloatingPointError('nonfinite proposed increment')
    a,c=margin(base+dq,H,U);bad=(a<0)|(c<0)
    ans=np.ones(base.shape[:2]);
    if not np.any(bad):return ans
    q=base[bad];v=dq[bad];hh=np.broadcast_to(H,ans.shape)[bad];lo=np.zeros(len(q));hi=np.ones(len(q))
    for _ in range(36):
        mid=(lo+hi)*.5;z=q+mid[:,None]*v
        ok=(z[:,0]>=hh)&(np.linalg.norm(z[:,1:],axis=-1)<=U*z[:,0]);lo=np.where(ok,mid,lo);hi=np.where(ok,hi,mid)
    ans[bad]=lo*(1-1e-10);return ans

def face_max(h,axis):
    a=np.moveaxis(h,axis,0);return np.moveaxis(np.concatenate((a[:1],np.maximum(a[:-1],a[1:]),a[-1:])),0,axis)
def mag_cap(q,fx,fy,src,dx,gamma):
    """Common scalar per face, based on characteristic h*c and h*c*c scales.
    Source momentum scale g*h^2/dx. Scales are heuristic, not physical maxima.
    """
    def face(f,axis):
        h=face_max(q[...,0],axis);c=np.sqrt(fv.G*h)
        r=np.maximum(abs(f[...,0])/(h*c),np.linalg.norm(f[...,1:],axis=-1)/(h*c*c));return np.minimum(1.,gamma/np.maximum(r,1e-300))
    ax=face(fx,0);ay=face(fy,1);h=q[...,0];rs=np.linalg.norm(src[...,1:],axis=-1)/(fv.G*h*h/dx);az=np.minimum(1.,gamma/np.maximum(rs,1e-300));return ax,ay,az

def limit(base,q,fx,fy,src,dt,dx,rho,U,hmin,method,gamma=1.):
    if not all(np.isfinite(x).all() for x in (base,fx,fy,src)):raise FloatingPointError('nonfinite Euler or correction')
    if np.any(src[...,0]!=0):raise ValueError('mass source must be zero')
    H=np.maximum(rho*base[...,0],hmin)
    if not valid(base,H,U):raise FloatingPointError('physical Euler outside fixed admissibility envelope')
    ax=np.ones(fx.shape[:2]);ay=np.ones(fy.shape[:2]);az=np.ones(base.shape[:2]);
    if method=='localcap':ax,ay,az=mag_cap(q,fx,fy,src,dx,gamma)
    x=fx*ax[...,None];y=fy*ay[...,None];z=src*az[...,None]
    delta=dt*(-a6.div(x,y,dx)+z)
    if not valid(base+delta,H,U):
        if method=='global':
            a=float(line_alpha(base,delta,H,U).min());ax*=a;ay*=a;az*=a
        else:
            # base + sum of five increments = mean(base + 5*increment_k).
            # Each component is independently constrained to the convex set.
            # Face coefficient is the minimum allowed by both adjacent cells.
            s=5*dt/dx
            left=line_alpha(base,s*x[:-1],H,U);right=line_alpha(base,-s*x[1:],H,U)
            bottom=line_alpha(base,s*y[:,:-1],H,U);top=line_alpha(base,-s*y[:,1:],H,U)
            ax[0]*=left[0];ax[-1]*=right[-1];ax[1:-1]*=np.minimum(right[:-1],left[1:])
            ay[:,0]*=bottom[:,0];ay[:,-1]*=top[:,-1];ay[:,1:-1]*=np.minimum(top[:,:-1],bottom[:,1:])
            az*=line_alpha(base,5*dt*z,H,U)
    lx=fx*ax[...,None];ly=fy*ay[...,None];ls=src*az[...,None]
    out=base+dt*(-a6.div(lx,ly,dx)+ls)
    if not valid(out,H,U):raise FloatingPointError('convex Euler bound verification failed')
    return lx,ly,ls,ax,ay,az,H

def evolve(q0,bed,ts,w,kind,tau,method='local',rho=.5,kappa=1.,hfrac=.1,gamma=1.,folder=None,max_steps=20000):
    q=q0.copy();mem=q.copy();feat=e3.Features(bed,q0);dx=5/len(bed);m0=fv.mass(q,dx);budget=0.;frames=[q.copy()];hist=[];attempts=[]
    active=kind in (*e3.NEW,'joint_memory');U,hmin=bounds(q0,kappa,hfrac);joint=method in ('global','local','localcap') and kind!='baseline'
    accepted=rejected=0;minimum=float(q[...,0].min());vmax=float(speed(q).max());maxdef=maxcfl=0.;t=float(ts[0]);start=time.perf_counter();last_reason='';last_dt=None
    am=sm=1.;nlim=nface=nslim=nsource=0;dm=vm=np.inf;flux_total=flux_kept=src_total=src_kept=0.;global_steps=0;stage_count=0
    hscale=float(q0[...,0].max());cscale=np.sqrt(fv.G*hscale);fs=np.array([hscale*cscale,hscale*cscale*cscale,hscale*cscale*cscale]);ss=fs/dx
    def state_check(q,label):
        old.check(q,label)
        if joint and not valid(q,hmin,U):raise FloatingPointError(label+': fixed admissibility envelope')
    def stage(q,m):
        state_check(q,'stage input');k,f,s=fv.rhs(q,bed,dx,'hll2')
        if active:old.check(m,'memory input',False)
        if kind=='baseline':
            n=len(bed);c=np.zeros_like(q);fx=np.zeros((n+1,n,3));fy=np.zeros((n,n+1,3));src=np.zeros_like(q)
        else:c,fx,fy,src=e3.predict(q,m,feat,w,kind)
        if not np.isfinite(c).all():raise FloatingPointError('nonfinite correction')
        return k,c,fx,fy,src,(q-m)/tau if active else np.zeros_like(m),f,s
    def euler(q,m,st,dt):
        k,c,fx,fy,src,l,f,s=st;base=q+dt*k;ax=np.ones(fx.shape[:2]);ay=np.ones(fy.shape[:2]);az=np.ones(q.shape[:2]);lx,ly,ls=fx,fy,src;H=None
        if kind!='baseline' and method=='depth':lx,ly,ax,ay,H=old.limit_flux(base,fx,fy,src,dt,dx,rho)
        elif joint:lx,ly,ls,ax,ay,az,H=limit(base,q,fx,fy,src,dt,dx,rho,U,hmin,method,gamma)
        unchanged=np.all(ax==1) and np.all(ay==1) and np.all(az==1)
        rhs=k+c if unchanged else k-a6.div(lx,ly,dx)+ls
        out=q+dt*rhs
        if joint and not valid(out,H,U):raise FloatingPointError('actual Euler bound failed')
        if method=='depth' and H is not None and out[...,0].min()<=fv.FLOOR:raise FloatingPointError('limited Euler depth floor')
        a=float((out[...,0]-H).min()) if H is not None else np.inf
        v=float((U*out[...,0]-np.linalg.norm(out[...,1:],axis=-1)).min()) if joint else np.inf
        # Time-integrated nondimensional L1 correction sizes, not net divergence.
        rawflux=dt*(np.sum(abs(fx/fs))+np.sum(abs(fy/fs)));keptflux=dt*(np.sum(abs(lx/fs))+np.sum(abs(ly/fs)))
        rawsrc=dt*np.sum(abs(src/ss));keptsrc=dt*np.sum(abs(ls/ss))
        info=(float(min(ax.min(),ay.min())),float(az.min()),int(np.count_nonzero(ax<1)+np.count_nonzero(ay<1)),ax.size+ay.size,int(np.count_nonzero(az<1)),az.size,a,v,float(rawflux),float(keptflux),float(rawsrc),float(keptsrc),float(out[...,0].min()),float(speed(out).max()) if out[...,0].min()>0 else np.inf)
        return rhs,l,f+a6.outflow(lx,ly,dx),s,info
    def summary():
        return dict(status='completed',seconds=time.perf_counter()-start,accepted_steps=accepted,rejected_steps=rejected,last_time=t,last_dt=last_dt,last_rejection_reason=last_reason,min_stage_depth=minimum,max_stage_speed=vmax,max_stage_cfl=maxcfl,relative_mass_defect=maxdef/abs(m0),velocity_bound=U if joint else None,fixed_depth_floor=hmin if joint else None,min_alpha=am,min_source_alpha=sm,limited_face_fraction=nlim/max(1,nface),limited_source_fraction=nslim/max(1,nsource),limited_stage_fraction=global_steps/max(1,stage_count),flux_retained_fraction=flux_kept/flux_total if flux_total>0 else None,source_retained_fraction=src_kept/src_total if src_total>0 else None,min_accepted_euler_depth_margin=dm,min_accepted_euler_velocity_margin=vm,rejection_counts=dict(Counter(a['reason'] for a in attempts)))
    reason=None
    try:
        state_check(q,'initial state')
        for target in ts[1:]:
            while t<target-1e-13:
                st1=stage(q,mem);dt=min(target-t,tau,fv.CFL/max(st1[-1],1e-14))
                for attempt in range(24):
                    last_dt=float(dt)
                    try:
                        k1,l1,f1,s1,a1=euler(q,mem,st1,dt);q1=q+dt*k1;m1=mem+dt*l1
                        st2=stage(q1,m1);k2,l2,f2,s2,a2=euler(q1,m1,st2,dt);q2=q+.25*((q1-q)+dt*k2);m2=mem+.25*((m1-mem)+dt*l2)
                        st3=stage(q2,m2);k3,l3,f3,s3,a3=euler(q2,m2,st3,dt);qn=q+2/3*((q2-q)+dt*k3);mn=mem+2/3*((m2-mem)+dt*l3)
                        state_check(qn,'final water')
                        if active:old.check(mn,'final memory',False)
                        cfl=dt*max(s1,s2,s3)
                        if cfl>fv.CFL*(1+1e-12):raise FloatingPointError('stage CFL')
                        break
                    except FloatingPointError as exc:
                        last_reason=str(exc);attempts.append(dict(time=t,step=accepted,attempt=attempt,dt=dt,reason=last_reason));rejected+=1;dt*=.5
                else:raise RuntimeError('rejection limit')
                if dt<1e-10:raise RuntimeError('minimum time step reached')
                if accepted>=max_steps:raise RuntimeError('accepted-step budget reached')
                budget+=dt*(f1/6+f2/6+2*f3/3);q,mem=qn,mn;t+=dt;accepted+=1
                minimum=min(minimum,float(q1[...,0].min()),float(q2[...,0].min()),float(q[...,0].min()));vmax=max(vmax,float(speed(q1).max()),float(speed(q2).max()),float(speed(q).max()));maxdef=max(maxdef,abs(fv.mass(q,dx)-m0+budget));maxcfl=max(maxcfl,cfl)
                for weight,info in zip((1/6,1/6,2/3),(a1,a2,a3)):
                    aa,zz,nl,nf,ns,nt,md,mv,fr,fk,sr,sk,eh,ev=info;am=min(am,aa);sm=min(sm,zz);nlim+=nl;nface+=nf;nslim+=ns;nsource+=nt;dm=min(dm,md);vm=min(vm,mv);flux_total+=weight*fr;flux_kept+=weight*fk;src_total+=weight*sr;src_kept+=weight*sk;global_steps+=int(nl>0 or ns>0);stage_count+=1
                    if joint:minimum=min(minimum,eh);vmax=max(vmax,ev)
            t=float(target);frames.append(q.copy());hist.append(dict(time=t,mass=fv.mass(q,dx),integrated_outflow=budget,mass_defect=fv.mass(q,dx)-m0+budget,depth_min=float(q[...,0].min()),speed_max=float(speed(q).max()),min_alpha=am,min_source_alpha=sm,flux_retained_fraction=flux_kept/flux_total if flux_total else None,source_retained_fraction=src_kept/src_total if src_total else None))
    except (FloatingPointError,RuntimeError) as exc:reason=str(exc)
    st=summary()
    if reason:st.update(status='failed',reason=reason)
    if folder:
        table(folder/'mass.csv',hist);table(folder/'rejections.csv',attempts);np.savez_compressed(folder/'last_state.npz',q=q,memory=mem,time=t,bathymetry=bed)
    return np.stack(frames),st,hist

def self_test(a):
    rng=np.random.default_rng(361);rows=[]
    def record(name,ok,**extra):rows.append(dict(check=name,pass_check=bool(ok),**extra))
    for n in (8,64):
        dx=5/n;dt=.012;q=np.zeros((n,n,3));q[...,0]=rng.uniform(.4,2,(n,n));q[...,1:]=rng.normal(0,.03,(n,n,2))*q[...,0,None];U=1.;H=.15
        fx=rng.normal(size=(n+1,n,3))*40;fy=rng.normal(size=(n,n+1,3))*40;src=rng.normal(size=q.shape)*100;src[...,0]=0
        for method in ('global','local','localcap'):
            x,y,z,ax,ay,az,hh=limit(q,q,fx,fy,src,dt,dx,.5,U,H,method,.5);v=q+dt*(-a6.div(x,y,dx)+z);dm,vm=margin(v,hh,U);defect=abs(fv.mass(v,dx)-fv.mass(q,dx)+dt*a6.outflow(x,y,dx));record('random_open_boundaries',valid(v,hh,U) and defect<1e-10 and all(t.min()>=0 and t.max()<=1 for t in (ax,ay,az)),n=n,method=method,depth_margin=float(dm.min()),velocity_margin=float(vm.min()),mass_defect=defect)
            x,y,z,ax,ay,az,hh=limit(q,q,fx*0,fy*0,src*0,dt,dx,.5,U,H,method,.5);record('zero_correction',np.all(ax==1) and np.all(ay==1) and np.all(az==1),n=n,method=method)
            x,y,z,ax,ay,az,hh=limit(q,q,fx*0,fy*0,src,dt,dx,.5,U,H,method,.5);v=q+dt*z;record('source_only',valid(v,hh,U) and np.any(az<1) and (method=='global' or (np.all(ax==1) and np.all(ay==1))),n=n,method=method)
            x,y,z,ax,ay,az,hh=limit(q,q,fx*1e-7,fy*1e-7,src*1e-7,dt,dx,.5,U,H,method,.5);record('inactive_identity',np.all(ax==1) and np.all(ay==1) and np.all(az==1),n=n,method=method)
        try:limit(q,q,fx,fy,src,dt,dx,.5,1e-9,H,'local');ok=False
        except FloatingPointError:ok=True
        record('reject_inadmissible_physical_state',ok,n=n)
    f,w=e3.load_new(a.fit);n=12;xx=-2.5+(np.arange(n)+.5)*5/n;X,Y=np.meshgrid(xx,xx,indexing='ij');bed=.2*np.exp(-X*X-Y*Y);q=b.eq(bed,1.5);moving=q.copy();moving[...,0]+=.03*np.exp(-X*X-Y*Y);ts=np.array([0.,.02,.04])
    for kind in e3.MODELS:
        raw,st,_=evolve(moving,bed,ts,w.get(kind),kind,f['tau'],'raw');ref,refst,_=old.evolve(moving,bed,ts,w.get(kind),kind,f['tau']);err=float(abs(raw-ref).max());record('raw_replay',st['status']==refst['status']=='completed' and err<1e-12,model=kind,error=err)
        for method in ('global','local','localcap'):
            v,st,_=evolve(q,bed,ts,w.get(kind),kind,f['tau'],method);err=float(abs(v-q).max());record('equilibrium',st['status']=='completed' and err<1e-10 and st['relative_mass_defect']<1e-10 and st['min_alpha']==st['min_source_alpha']==1,model=kind,method=method,error=err)
    table(a.out/'checks.csv',rows);ok=all(r['pass_check'] for r in rows);write(a.out/'summary.json',dict(version=VERSION,pass_check=ok,checks=len(rows),rows=rows));print('SELF TEST', 'PASSED' if ok else 'FAILED',len(rows),flush=True)
    if not ok:raise RuntimeError('self-test failed')

def variants(a,kind):
    if kind=='baseline':yield 'raw',a.kappas[0],a.gammas[0],kind;return
    for method in a.methods:
        for k in (a.kappas if method in ('global','local','localcap') else a.kappas[:1]):
            for g in (a.gammas if method=='localcap' else a.gammas[:1]):
                tag=f'{kind}_{method}'+(f'_k{k:g}' if method in ('global','local','localcap') else '')+(f'_g{g:g}' if method=='localcap' else '')
                yield method,k,g,tag

def evaluate(a):
    m,f,w,fresh=e3.check_eval(a);rows=[];cases=[s for s in m['cases'] if s['split'] in a.splits and (not a.ids or s['case'] in a.ids)]
    if not cases:raise ValueError('no cases selected')
    for s in cases:
        z=e3.read_checked(a.data,s,f,fresh);r=z['reference'];bed=z['bathymetry'];ts=z['time'];folder=a.out/s['case'];folder.mkdir();preds={}
        for kind in a.models:
            for method,k,g,tag in variants(a,kind):
                dest=folder/tag;dest.mkdir();q,st,_=evolve(r[0],bed,ts,w.get(kind),kind,f['tau'],method,a.rho,k,a.hfrac,g,dest,a.max_steps)
                row=dict(case=s['case'],split=s['split'],terrain=s['terrain'],model=kind,method=method,variant=tag,kappa=k if method in ('global','local','localcap') else None,gamma=g if method=='localcap' else None,rho=a.rho,**st)
                if st['status']=='completed':
                    if st['relative_mass_defect']>1e-10:row.update(status='failed',reason='mass audit failed')
                    else:row.update(b.measure(q,r,bed,s,ts));preds[tag]=q
                rows.append(row);table(a.out/'rollout_metrics.csv',rows);print(s['case'],tag,row['status'],row['last_time'],row['min_stage_depth'],row['max_stage_speed'],row['flux_retained_fraction'],flush=True)
        if not a.no_fields:np.savez_compressed(folder/'fields.npz',reference=r,bathymetry=bed,time=ts,**preds)
        if not a.no_plots and preds:b.plots(folder,z,preds,s,'Restricted HLL2 256')
    tags=list(dict.fromkeys(x['variant'] for x in rows));by={(r['case'],r['variant']):r for r in rows};ids=[s['case'] for s in cases];common=[i for i in ids if all(by[i,k]['status']=='completed' for k in tags)];rec=[]
    def mean(rr,k):
        v=[x[k] for x in rr if x.get(k) is not None and np.isfinite(x[k])];return float(np.mean(v)) if v else None
    for tag in tags:
        rr=[r for r in rows if r['variant']==tag];ok=[r for r in rr if r['status']=='completed'];basepaired=[r for r in ok if (r['case'],'baseline') in by and by[r['case'],'baseline']['status']=='completed']
        row=dict(variant=tag,attempted=len(rr),completed=len(ok),common_complete=len(common),baseline_pair_count=len(basepaired),mean_completion_time=mean(rr,'last_time'))
        for k in ('full_rel_l2','perturbation_rel_l2','inner_velocity_rel_l2','flux_retained_fraction','source_retained_fraction','limited_face_fraction','limited_source_fraction','seconds','max_stage_speed'):
            row['completed_mean_'+k]=mean(ok,k);row['common_mean_'+k]=mean([by[i,tag] for i in common],k)
        row['paired_baseline_perturbation_rel_l2']=mean([by[r['case'],'baseline'] for r in basepaired],'perturbation_rel_l2');row['paired_model_perturbation_rel_l2']=mean(basepaired,'perturbation_rel_l2');rec.append(row)
    table(a.out/'paired_summary.csv',rec);write(a.out/'summary.json',dict(version=VERSION,fit_sha256=b.digest(a.fit/'fit.json'),attempted=len(rows),completed=sum(r['status']=='completed' for r in rows),common_complete_cases=common,rows=rows,note='Known test_01 is diagnostic, not unseen. Compare errors on common or explicitly paired cases. Retention uses time-weighted nondimensional flux/source L1 sizes.'))
    fig,axs=plt.subplots(2,1,figsize=(max(10,.58*len(tags)),8),layout='constrained');axs[0].bar(tags,[r['completed'] for r in rec]);axs[0].set(ylabel='Completed cases');axs[1].bar(tags,[100*r['completed_mean_flux_retained_fraction'] if r['completed_mean_flux_retained_fraction'] is not None else np.nan for r in rec]);axs[1].set(ylabel='Completed-case flux retained (%)',ylim=(0,105))
    for ax in axs:ax.tick_params(axis='x',rotation=65,labelsize=8)
    d.save(fig,a.out,'completion_retention')
    if common:
        fig,ax=plt.subplots(figsize=(max(10,.58*len(tags)),5),layout='constrained');ax.bar(tags,[100*r['common_mean_perturbation_rel_l2'] if r['common_mean_perturbation_rel_l2'] is not None else np.nan for r in rec]);ax.set(ylabel='Common-case perturbation error (%)');ax.tick_params(axis='x',rotation=65,labelsize=8);d.save(fig,a.out,'paired_error')

def equilibrium(a):
    m,f,w,_=e3.check_eval(a);rows=[];ts=np.linspace(0,a.tfinal,max(1,round(a.tfinal/.1))+1)
    for terrain,eta in itertools.product(a.terrains,a.etas):
        s=next(s for s in m['cases'] if s['terrain']==terrain);bed,_=b.initial(s,m['coarse']);q0=b.eq(bed,eta)
        for kind in a.models:
            for method,k,g,tag in variants(a,kind):
                dest=a.out/f'{terrain}_eta{eta:g}_{tag}';dest.mkdir();q,st,_=evolve(q0,bed,ts,w.get(kind),kind,f['tau'],method,a.rho,k,a.hfrac,g,dest,a.max_steps);drift=np.max(abs(q-q0),axis=(1,2,3));peak=float(drift.max());ok=st['status']=='completed' and peak<=1e-10 and st['relative_mass_defect']<=1e-10;row=dict(terrain=terrain,eta=eta,variant=tag,model=kind,method=method,peak_drift=peak,pass_check=bool(ok),**st);rows.append(row);table(dest/'trace.csv',[dict(time=float(t),drift=float(v)) for t,v in zip(ts,drift)]);table(a.out/'equilibrium_metrics.csv',rows);print(dest.name,ok,peak,flush=True)
    write(a.out/'summary.json',dict(version=VERSION,attempted=len(rows),passed=sum(r['pass_check'] for r in rows),rows=rows))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',required=True,choices=['self-test','evaluate','equilibrium']);p.add_argument('--data',type=Path);p.add_argument('--fit',required=True,type=Path);p.add_argument('--out',required=True,type=Path);p.add_argument('--models',nargs='+',choices=e3.MODELS,default=['baseline','direct256','instantaneous','frozen_memory','tangent_memory']);p.add_argument('--methods',nargs='+',choices=METHODS,default=['global','local']);p.add_argument('--kappas',nargs='+',type=float,default=[.5,1.,2.]);p.add_argument('--gammas',nargs='+',type=float,default=[.5,1.]);p.add_argument('--rho',type=float,default=.5);p.add_argument('--hfrac',type=float,default=.1);p.add_argument('--splits',nargs='+',choices=['val','test'],default=['val']);p.add_argument('--ids',nargs='+');p.add_argument('--terrains',nargs='+',choices=b.NAMES,default=['gaussian']);p.add_argument('--etas',nargs='+',type=float,default=[1.5,2.]);p.add_argument('--tfinal',type=float,default=20);p.add_argument('--no-plots',action='store_true');p.add_argument('--no-fields',action='store_true');p.add_argument('--max-steps',type=int,default=20000);a=p.parse_args()
    if a.mode!='self-test' and a.data is None:p.error('--data required')
    if a.max_steps<1:p.error('max-steps must be positive')
    if not 0<=a.rho<1 or not 0<a.hfrac<1 or not all(np.isfinite(x) and x>0 for x in (*a.kappas,*a.gammas,*a.etas,a.tfinal)):p.error('invalid parameter')
    for v in (a.kappas,a.gammas,a.models,a.methods,a.etas,a.terrains):
        if len(set(v))!=len(v):p.error('duplicate argument')
    for path in (a.data,a.fit):
        if path and (a.out.resolve()==path.resolve() or path.resolve() in a.out.resolve().parents):p.error('output must not be inside input')
    if a.out.exists() and any(a.out.iterdir()):p.error('output directory not empty; choose new suffix')
    a.out.mkdir(parents=True,exist_ok=True);write(a.out/'configuration.json',dict(version=VERSION,**{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()}));globals()[a.mode.replace('-','_')](a)
if __name__=='__main__':main()
