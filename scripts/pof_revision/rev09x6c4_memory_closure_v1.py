#!/usr/bin/env python3
"""REV09X6C4: controlled causal exponential-memory face closure.
Requires unchanged X6B/X6A/X5 scripts. Train on X6C3A, choose on validation only.
No fine/reference states enter autonomous time integration except initial condition.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import rev09x6b_closure_learning_v1 as b
import rev09x6c_scale_refined_learning_v1 as c
import matplotlib.pyplot as plt
fv, a6, d = b.fv, b.a6, b.d
VERSION = 'X6C4_v1'
TAUS = (0.02, 0.05, 0.10, 0.20)
MODELS = ('baseline', 'direct256', 'instantaneous', 'memory', 'memory_reset')

def save(out, rows, name):
    if rows: d.csvout(out/name, rows)

def read_fit(path, manifest, data):
    f=json.loads((path/'fit.json').read_text())
    if f['version']!='X6C_v1' or f['training_manifest_sha256']!=b.digest(data/'manifest.json'):
        raise ValueError('X6C3B fit/manifest mismatch')
    if (manifest['coarse'],manifest['fine'])!=(64,256): raise ValueError('expected 64/256 data')
    p=path/'direct256.npz'
    if b.digest(p)!=f['selected']['direct256']['weights_sha256']: raise ValueError('direct256 hash mismatch')
    return f,b.load(p)

def memory_path(q, ts, tau):
    # Exact exponential filter for piecewise-linear observed q over past intervals.
    # At t_i only q_0,...,q_i enter m_i. Never look ahead.
    m=q[0].copy(); out=[m.copy()]
    for i in range(1,len(ts)):
        r=float((ts[i]-ts[i-1])/tau)
        a=-np.expm1(-r); w=1-a/r
        m=(1-a)*m+(a-w)*q[i-1]+w*q[i]
        out.append(m.copy())
    return np.stack(out)

def features(q,m,bed,axis,history):
    x=b.features(q,bed,axis,'face','nonlinear')
    if not history: return x
    z=b.features(m,bed,axis,'face','nonlinear')
    return np.concatenate((x,x-z),axis=-1)

def prediction(q,m,bed,w,history):
    ff=[]; src=np.zeros_like(q)
    for axis in (0,1):
        z=features(q,m,bed,axis,history)@w['face']
        ff.append(np.swapaxes(z[..., [0,axis+1,2-axis]],0,axis))
        s=b.features(q,bed,axis,'source','nonlinear')@w['source']
        src[...,axis+1]=np.swapaxes(s[...,0],0,axis)
    return -a6.div(*ff,5/len(bed))+src,ff[0],ff[1],src

def fit_gram(data,specs,tau,stride,samples):
    # Identical random face samples for every candidate, including instantaneous.
    rng=np.random.default_rng(61209); G=B=None; count=0
    for spec in specs:
        z=b.readcase(data,spec); q=z['reference']; bed=z['bathymetry']
        mem=memory_path(q,z['time'],tau) if tau else q
        for i in range(0,len(q),stride):
            for axis in (0,1):
                X=features(q[i],mem[i],bed,axis,tau is not None)
                Y=b.targets(z,i,axis,'face')
                X=X.reshape(-1,X.shape[-1]);Y=Y.reshape(-1,3)
                ids=rng.choice(len(X),min(samples,len(X)),replace=False);X=X[ids];Y=Y[ids]
                if G is None: G=np.zeros((X.shape[1],X.shape[1]));B=np.zeros((X.shape[1],3))
                G+=X.T@X; B+=X.T@Y; count+=len(X)
    if not count: raise ValueError('empty training set')
    return {'face':G},{'face':B},{'face':count}

def offline(z,w,tau,stride,reset=False):
    q=z['reference']; bed=z['bathymetry']; ts=z['time']
    mem=memory_path(q,ts,tau) if tau and not reset else q
    se=np.zeros(3); den=np.zeros(3); fe=np.zeros(3); fd=np.zeros(3)
    for i in range(0,len(q),stride):
        p,fx,fy,_=prediction(q[i],mem[i],bed,w,tau is not None)
        y=z['closure'][i];se+=np.sum((p-y)**2,(0,1));den+=np.sum(y*y,(0,1))
        for f,k in ((fx,'flux_x'),(fy,'flux_y')):
            y=z[k][i];fe+=np.sum((f-y)**2,(0,1));fd+=np.sum(y*y,(0,1))
    return dict(balanced_closure_mse=float(np.mean(se/np.maximum(den,1e-24))),
                closure_rel_l2=b.d.ratio(float(np.sqrt(se.sum())),float(np.sqrt(den.sum()))),
                **{f'closure_{k}':b.d.ratio(float(np.sqrt(se[i])),float(np.sqrt(den[i]))) for i,k in enumerate(('h','hu','hv'))},
                face_rel_l2=b.d.ratio(float(np.sqrt(fe.sum())),float(np.sqrt(fd.sum()))))

def fit(a):
    m=b.check_manifest(a.data);old,prior=read_fit(a.previous,m,a.data)
    train=[s for s in m['cases'] if s['split']=='train'];val=[s for s in m['cases'] if s['split']=='val']
    if not train or not val: raise ValueError('need train and val')
    if set(old['training_ids'])!={s['case'] for s in train} or set(old['validation_ids'])!={s['case'] for s in val}: raise ValueError('split mismatch')
    for s in m['cases']:
        if b.digest(a.data/s['case']/'targets.npz')!=old['case_hashes'][s['case']]: raise ValueError('dataset changed')
    # fixed source; instantaneous and memory branches use same sampled targets and ridge grid.
    rows=[];selected={}
    for name,taus in [('instantaneous',(None,)),('memory',TAUS)]:
        best=None
        for tau in taus:
            G,B,n=fit_gram(a.data,train,tau,a.stride,a.samples)
            for lam in b.LAM:
                w=b.solve(G,B,n,lam);w['source']=prior['source'].copy();score=[]
                for s in val:
                    met=offline(b.readcase(a.data,s),w,tau,a.stride)
                    score.append(met['balanced_closure_mse']);rows.append(dict(model=name,tau=tau,lambda_ridge=lam,case=s['case'],**met))
                value=float(np.mean(score));print('FIT',name,tau,lam,value,flush=True)
                if best is None or value<best[0]: best=(value,tau,lam,w)
            save(a.out,rows,'validation_sweep.csv')
        value,tau,lam,w=best;p=a.out/(name+'.npz');np.savez(p,**w)
        selected[name]=dict(tau=tau,lambda_ridge=lam,val_objective=value,weights_sha256=b.digest(p))
    np.savez(a.out/'direct256.npz',**prior)
    b.write(a.out/'fit.json',dict(version=VERSION,training_manifest_sha256=b.digest(a.data/'manifest.json'),
         previous_fit_sha256=b.digest(a.previous/'fit.json'),direct256_sha256=b.digest(a.out/'direct256.npz'),
         source_fixed=True,selected=selected,training_ids=old['training_ids'],validation_ids=old['validation_ids'],
         case_hashes=old['case_hashes'],time=m['time'],coarse=m['coarse'],fine=m['fine'],stride=a.stride,samples=a.samples,
         note='Selection by validation offline objective only; no rollout or test selection.'))

def load_fit(a,m):
    f=json.loads((a.fit/'fit.json').read_text())
    if f['version']!=VERSION or (m['coarse'],m['fine'],m['time'])!=(f['coarse'],f['fine'],f['time']): raise ValueError('fit/data mismatch')
    w={}
    for name in ('direct256','instantaneous','memory'):
        p=a.fit/(name+'.npz');expected=f['direct256_sha256'] if name=='direct256' else f['selected'][name]['weights_sha256']
        if b.digest(p)!=expected: raise ValueError('weight hash mismatch')
        w[name]=b.load(p)
    return f,w

class RolloutFailure(RuntimeError):
    def __init__(self,reason,stats,hist):
        super().__init__(reason);self.stats=stats;self.hist=hist

def evolve(q0,bed,ts,w,tau,cap,reset=False):
    # All learned-model runs use the same max dt cap. Memory ODE integrated with same SSPRK3 stages.
    q=q0.copy();m=q.copy();dx=5/len(bed);m0=fv.mass(q,dx);budget=0.;frames=[q.copy()];hist=[]
    accepted=rejected=0;minimum=float(q[...,0].min());maxdef=maxcfl=0.;t=float(ts[0]);start=time.perf_counter()
    def stats():
        return dict(seconds=time.perf_counter()-start,accepted_steps=accepted,rejected_steps=rejected,
          min_stage_depth=minimum,max_stage_cfl=maxcfl,relative_mass_defect=maxdef/m0,last_time=t)
    def stage(q,m):
        fv.check(q)
        if np.max(abs(q))>100 or np.max(abs(q[...,1:]/q[...,0,None]))>50: raise FloatingPointError('outside prototype admissibility envelope')
        k,f,s=fv.rhs(q,bed,dx,'hll2')
        if w is None: corr=0.;out=0.
        else:
            if tau and not reset: fv.check(m)
            corr,fx,fy,_=prediction(q,q if reset or not tau else m,bed,w,tau is not None);out=a6.outflow(fx,fy,dx)
            if not np.isfinite(corr).all(): raise FloatingPointError('nonfinite correction')
        return k+corr,(q-m)/tau if tau and not reset else np.zeros_like(m),f+out,s
    try:
        for target in ts[1:]:
            while t<target-1e-13:
                k1,l1,f1,s1=stage(q,m);dt=min(target-t,cap,fv.CFL/max(s1,1e-14))
                for _ in range(24):
                    try:
                        q1=q+dt*k1;m1=m+dt*l1;k2,l2,f2,s2=stage(q1,m1)
                        q2=q+.25*((q1-q)+dt*k2);m2=m+.25*((m1-m)+dt*l2);k3,l3,f3,s3=stage(q2,m2)
                        qn=q+2/3*((q2-q)+dt*k3);mn=m+2/3*((m2-m)+dt*l3);fv.check(qn)
                        if tau and not reset: fv.check(mn)
                        if np.max(abs(qn))>100 or np.max(abs(qn[...,1:]/qn[...,0,None]))>50: raise FloatingPointError('outside prototype admissibility envelope')
                        cfl=dt*max(s1,s2,s3)
                        if cfl>fv.CFL*(1+1e-12): raise FloatingPointError('stage CFL')
                        break
                    except FloatingPointError: dt*=.5;rejected+=1
                else: raise RuntimeError('rejection limit')
                if dt<1e-10 or accepted>20000: raise RuntimeError('step limit')
                budget+=dt*(f1/6+f2/6+2*f3/3);q,m=qn,mn;t+=dt;accepted+=1
                minimum=min(minimum,float(q1[...,0].min()),float(q2[...,0].min()),float(q[...,0].min()))
                maxdef=max(maxdef,abs(fv.mass(q,dx)-m0+budget));maxcfl=max(maxcfl,cfl)
            t=float(target);frames.append(q.copy());hist.append(dict(time=t,mass=fv.mass(q,dx),integrated_outflow=budget,mass_defect=fv.mass(q,dx)-m0+budget))
    except (FloatingPointError,RuntimeError) as e: raise RolloutFailure(str(e),stats(),hist) from e
    return np.stack(frames),stats(),hist

def evaluate(a):
    m=b.check_manifest(a.data);f,w=load_fit(a,m);tau=f['selected']['memory']['tau']
    fresh=m['cases']==c.fresh_specs()
    if not fresh and b.digest(a.data/'manifest.json')!=f['training_manifest_sha256']: raise ValueError('unknown evaluation manifest')
    if fresh and set(f['training_ids']+f['validation_ids'])&{s['case'] for s in m['cases']}: raise ValueError('split overlap')
    rows=[];off=[]
    for spec in m['cases']:
        if spec['split'] not in a.splits or (a.ids and spec['case'] not in a.ids): continue
        if not fresh and b.digest(a.data/spec['case']/'targets.npz')!=f['case_hashes'][spec['case']]: raise ValueError('target hash mismatch')
        z=b.readcase(a.data,spec);r=z['reference'];bed=z['bathymetry'];ts=z['time'];preds={}
        folder=a.out/spec['case'];folder.mkdir(parents=True,exist_ok=True)
        for name in MODELS:
            weight=w.get('memory' if name=='memory_reset' else name);tt=tau if name.startswith('memory') else None
            base=dict(case=spec['case'],split=spec['split'],terrain=spec['terrain'],model=name)
            if weight is not None: off.append(dict(**base,**offline(z,weight,tt,a.stride,name=='memory_reset')))
            try:
                q,st,hist=evolve(r[0],bed,ts,weight,tt,tau,reset=name=='memory_reset')
                if st['relative_mass_defect']>1e-10: raise RolloutFailure('mass audit failed',st,hist)
                row=dict(**base,status='completed',**st,**b.measure(q,r,bed,spec,ts));preds[name]=q
            except RolloutFailure as e: row=dict(**base,status='failed',reason=str(e),**e.stats);hist=e.hist
            save(folder,hist,name+'_mass.csv');rows.append(row);save(a.out,rows,'rollout_metrics.csv');save(a.out,off,'offline_metrics.csv')
            print('EVAL',spec['case'],name,row['status'],row.get('last_time'),flush=True)
        np.savez_compressed(folder/'fields.npz',reference=r,bathymetry=bed,time=ts,**preds)
        if not a.no_plots: b.plots(folder,z,preds,spec,'Restricted HLL2 256')
    if not rows: raise ValueError('no selected cases')
    b.write(a.out/'summary.json',dict(version=VERSION,fresh=fresh,attempted=len(rows),completed=sum(x['status']=='completed' for x in rows),tau=tau,fit_sha256=b.digest(a.fit/'fit.json'),rows=rows))
    plot_summary(a.out,rows,off)

def plot_summary(out,rows,off):
    labels=MODELS; metrics=('perturbation_rel_l2','inner_velocity_rel_l2')
    # Plot paired complete cases only; report failures separately, not silently excluded.
    cases=sorted({x['case'] for x in rows});by={(x['case'],x['model']):x for x in rows}
    paired=[i for i in cases if all(by.get((i,k),{}).get('status')=='completed' for k in labels)]
    agg=[]
    for k in labels:
        rr=[x for x in rows if x['model']==k];ok=[x for x in rr if x['status']=='completed']
        item=dict(model=k,attempted=len(rr),completed=len(ok),paired_cases=len(paired))
        for m in metrics:
            v=[by[i,k][m] for i in paired if by[i,k].get(m) is not None]
            item['paired_mean_'+m]=float(np.mean(v)) if v else None
        agg.append(item)
    save(out,agg,'paired_summary.csv')
    fig,ax=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for j,m in enumerate(metrics):
        for k in labels:
            v=[100*by[i,k][m] for i in paired if by[i,k].get(m) is not None];ax[j].plot([k]*len(v),v,'o',alpha=.55)
        ax[j].set_ylabel(m.replace('_',' ')+' (%)');ax[j].tick_params(axis='x',rotation=30);ax[j].grid(alpha=.2)
    fig.suptitle(f'Paired successful cases: {len(paired)}/{len(cases)}');d.save(fig,out,'04_paired_errors')
    fig,ax=plt.subplots(figsize=(7,4),layout='constrained');ax.bar(labels,[x['completed'] for x in agg],label='completed');ax.bar(labels,[x['attempted']-x['completed'] for x in agg],bottom=[x['completed'] for x in agg],label='failed');ax.tick_params(axis='x',rotation=25);ax.set_ylabel('Rollouts');ax.legend();d.save(fig,out,'05_completion')
    if off:
        fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
        for k in labels[1:]:
            rr=[x['balanced_closure_mse'] for x in off if x['model']==k];ax.plot([k]*len(rr),rr,'o',alpha=.6)
        ax.set_ylabel('Balanced closure MSE');ax.tick_params(axis='x',rotation=25);ax.grid(alpha=.2);d.save(fig,out,'06_offline_closure')

def equilibrium(a):
    m=b.check_manifest(a.data);f,w=load_fit(a,m);tau=f['selected']['memory']['tau'];rows=[]
    ts=np.arange(round(a.tfinal/.1)+1)*.1
    if not np.isclose(ts[-1],a.tfinal):raise ValueError('tfinal must be multiple of .1')
    for terrain in b.NAMES:
        s=next(v for v in m['cases'] if v['terrain']==terrain);bed,_=b.initial(s,m['coarse'])
        for eta in (1.,1.5,2.):
            q0=b.eq(bed,eta);p,*_=prediction(q0,q0,bed,w['memory'],True)
            if np.max(abs(p))!=0: raise ValueError('nonzero equilibrium correction')
            q,st,hist=evolve(q0,bed,ts,w['memory'],tau,tau);drift=float(np.max(abs(q-q0)))
            rows.append(dict(terrain=terrain,eta=eta,drift=drift,**st));save(a.out,rows,'equilibrium_metrics.csv')
            if drift>1e-10 or st['relative_mass_defect']>1e-10: raise ValueError('equilibrium failed')
            print('EQ',terrain,eta,drift,flush=True)
    b.write(a.out/'summary.json',dict(completed=len(rows),rows=rows))

def self_test(a):
    n=12;x=np.linspace(-2,2,n);X,Y=np.meshgrid(x,x,indexing='ij');bed=.2*np.exp(-X*X-Y*Y);q=b.eq(bed,1.5)
    base=b.weights_zero(n,'nonlinear',np.random.default_rng(11));w={'face':np.concatenate([base['face'],np.zeros_like(base['face'])]),'source':base['source']}
    p,*_=prediction(q,q,bed,w,True);assert np.max(abs(p))==0
    q[...,0]+=.02*np.sin(X);q[...,1]=.01*np.cos(Y);m=q.copy();m[...,0]+=.01*np.sin(Y)
    p,fx,fy,_=prediction(q,m,bed,w,True);old,*_=b.predict(q,bed,base,'nonlinear');assert np.max(abs(p-old))<1e-12
    w['face'][len(base['face']):]=np.random.default_rng(9).normal(size=base['face'].shape)*.001
    p,fx,fy,_=prediction(q,m,bed,w,True);mass=abs(p[...,0].sum()*(5/n)**2+a6.outflow(fx,fy,5/n));assert mass<1e-10
    ts=np.arange(4)*.02;arr=np.stack([q+i*.001 for i in range(4)]);mem=memory_path(arr,ts,.05);changed=arr.copy();changed[3]+=1
    assert np.array_equal(mem[:3],memory_path(changed,ts,.05)[:3]);assert np.array_equal(mem[0],q)
    # Check zero learned correction vs numerical baseline on the identical cap.
    zero={k:np.zeros_like(v) for k,v in w.items()};pred,st,_=evolve(q,bed,ts,zero,.05,.05);ref,_,_=evolve(q,bed,ts,None,None,.05)
    error=float(np.max(abs(pred-ref)));assert error<1e-12 and st['relative_mass_defect']<1e-10
    # Constant equilibrium memory should remain constant in a real autonomous rollout.
    eq=b.eq(bed,1.5);pred,st,_=evolve(eq,bed,ts,w,.05,.05);drift=float(np.max(abs(pred-eq)));assert drift<1e-10
    # Check zero-memory weights reduce to the existing X6B integrator on a short trajectory.
    qnew,_,_=evolve(q,bed,ts,base,None,1.);qold,_,_=b.evolve(q,bed,ts,base,'nonlinear');diff=float(np.max(abs(qnew-qold)));assert diff<1e-11
    b.write(a.out/'self_test.json',dict(pass_check=True,causality=True,zero_memory_reduction=True,mass_error=float(mass),zero_closure_rollout_error=error,equilibrium_drift=drift,existing_integrator_error=diff));print('SELF TEST PASSED',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',required=True,choices=('self-test','fit','evaluate','equilibrium'))
    for k in ('data','previous','fit','out'):p.add_argument('--'+k,type=Path,required=k=='out')
    p.add_argument('--splits',nargs='+',choices=('val','test'),default=['val','test']);p.add_argument('--ids',nargs='+')
    p.add_argument('--stride',type=int,default=2);p.add_argument('--samples',type=int,default=512);p.add_argument('--tfinal',type=float,default=20.);p.add_argument('--no-plots',action='store_true')
    a=p.parse_args();needed={'self-test':(), 'fit':('data','previous'),'evaluate':('data','fit'),'equilibrium':('data','fit')}[a.mode]
    if any(getattr(a,k) is None for k in needed):p.error('missing required inputs '+str(needed))
    if any(a.out.resolve()==getattr(a,k).resolve() for k in needed):p.error('output cannot overwrite input')
    if min(a.stride,a.samples,a.tfinal)<=0:p.error('positive stride, samples and tfinal required')
    a.out.mkdir(parents=True,exist_ok=True);globals()[a.mode.replace('-','_')](a)
if __name__=='__main__':main()
