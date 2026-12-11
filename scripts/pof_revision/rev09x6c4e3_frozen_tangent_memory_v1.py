#!/usr/bin/env python3
"""REV09X6C4E3A/B: frozen instantaneous residual and tangent-free memory.
Uses X6C4B data and coefficients unchanged; training/selection on train/val only.
E3B removes the first variation at face-feature level, not cellwise damping.
"""
from pathlib import Path
import argparse, json, time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import rev09x6c4_memory_closure_v1 as c4
b,fv,a6,d=c4.b,c4.fv,c4.a6,c4.d
VERSION='X6C4E3_v1'
MODELS=('baseline','direct256','instantaneous','joint_memory','frozen_memory','tangent_memory')
NEW=MODELS[-2:]

def save(out,name,rows):
    if rows: d.csvout(out/name,rows)
def face(z):
    p=np.pad(z,[(1,1)]+[(0,0)]*(z.ndim-1),mode='edge');return p[:-1],p[1:]
def face_base(w):
    wp,wn=b.shifts(w,0);tp,tn=b.shifts(w,1)
    l,r=face(w);sl,sr=face(wn-2*w+wp);tl,tr=face(.5*(tn-tp))
    return np.concatenate((.5*(l+r),r-l,.5*(sl+sr),.5*(tl+tr)),-1)

class Features:
    def __init__(self,bed,q0):
        self.bed=bed;self.eta=float(np.mean(q0[...,0]+bed));self.h0=b.eq(bed,self.eta)[...,0]
        self.geom=[]
        for axis in (0,1):
            h0=np.swapaxes(self.h0,0,axis);g=np.swapaxes(bed,0,axis)
            hl,hr=face(h0);gl,gr=face(g)
            self.geom.append((h0,.5*(hl+hr),gr-gl,.5*(gl+gr)))
    def remainder(self,q,axis,F=None):
        # Algebraic Taylor remainder of the original 84 face features.
        # Surface-deviation contribution is linear (the original 1e-13
        # roundoff deadband is retained consistently); velocity remainder
        # p/h-p/h0 is evaluated as p*(h0-h)/(h*h0) to avoid cancellation.
        if F is None:F=b.features(q,self.bed,axis,'face','nonlinear')
        u=np.swapaxes(q,0,axis);h=u[...,0];h0,hf,dg,gm=self.geom[axis]
        dh=h-h0;velrem=-u[...,1:]*dh[...,None]/(h*h0)[...,None]
        wr=np.stack((np.zeros_like(h),velrem[...,axis],velrem[...,1-axis]),-1)
        r=face_base(wr);dl,dr=face(dh);df=.5*(dl+dr)
        k=r.shape[-1]
        return np.concatenate((r,r*(hf-1.4)[...,None]+F[...,:k]*df[...,None],
                               r*dg[...,None],r*gm[...,None],F[...,4*k:]),-1)
    def history(self,q,m,axis,kind,F=None):
        if F is None:F=b.features(q,self.bed,axis,'face','nonlinear')
        M=b.features(m,self.bed,axis,'face','nonlinear')
        if kind=='frozen_memory':return F-M
        if kind=='tangent_memory':return self.remainder(q,axis,F)-self.remainder(m,axis,M)
        raise ValueError(kind)

def predict(q,m,feat,w,kind):
    if kind=='baseline':
        n=len(feat.bed);return np.zeros_like(q),np.zeros((n+1,n,3)),np.zeros((n,n+1,3)),np.zeros_like(q)
    if kind=='joint_memory':return c4.prediction(q,m,feat.bed,w,True)
    if kind in ('direct256','instantaneous'):return b.predict(q,feat.bed,w,'nonlinear')
    ff=[];src=np.zeros_like(q)
    for axis in (0,1):
        F=b.features(q,feat.bed,axis,'face','nonlinear')
        flux=F@w['face']+feat.history(q,m,axis,kind,F)@w['memory']
        ff.append(np.swapaxes(flux[..., [0,axis+1,2-axis]],0,axis))
        s=b.features(q,feat.bed,axis,'source','nonlinear')@w['source']
        src[...,axis+1]=np.swapaxes(s[...,0],0,axis)
    return -a6.div(*ff,5/len(feat.bed))+src,*ff,src

def load_old(path):
    f=json.loads((path/'fit.json').read_text())
    if f['version']!=c4.VERSION:raise ValueError('expected X6C4B fit')
    w={}
    for name in ('direct256','instantaneous','memory'):
        p=path/(name+'.npz');h=f['direct256_sha256'] if name=='direct256' else f['selected'][name]['weights_sha256']
        if b.digest(p)!=h:raise ValueError('old weight hash mismatch: '+name)
        w['joint_memory' if name=='memory' else name]=b.load(p)
    return f,w

def check_training(data,f,m):
    if b.digest(data/'manifest.json')!=f['training_manifest_sha256']:raise ValueError('training manifest mismatch')
    for split,key in [('train','training_ids'),('val','validation_ids')]:
        if {s['case'] for s in m['cases'] if s['split']==split}!=set(f[key]):raise ValueError('split mismatch')
def read_checked(data,s,f,fresh=False):
    p=data/s['case']/'targets.npz'
    if not fresh and b.digest(p)!=f['case_hashes'][s['case']]:raise ValueError('original target hash mismatch: '+s['case'])
    return b.readcase(data,s)

def grams(data,specs,f,base,tau,stride,samples):
    # Same train trajectories, same sampled rows, same targets for A/B.
    rng=np.random.default_rng(61209);G={};B={};count={}
    for s in specs:
        z=read_checked(data,s,f);q=z['reference'];feat=Features(z['bathymetry'],q[0]);mem=c4.memory_path(q,z['time'],tau)
        for i in range(0,len(q),stride):
            for axis in (0,1):
                F=b.features(q[i],feat.bed,axis,'face','nonlinear')
                Y=(b.targets(z,i,axis,'face')-F@base['face']).reshape(-1,3)
                ids=rng.choice(len(Y),min(samples,len(Y)),replace=False);Y=Y[ids]
                for kind in NEW:
                    X=feat.history(q[i],mem[i],axis,kind,F).reshape(-1,F.shape[-1])[ids]
                    if kind not in G:G[kind]=np.zeros((X.shape[1],X.shape[1]));B[kind]=np.zeros((X.shape[1],3));count[kind]=0
                    G[kind]+=X.T@X;B[kind]+=X.T@Y;count[kind]+=len(X)
        print('GRAM',s['case'],flush=True)
    return G,B,count

def offline(z,w,kind,tau,stride):
    q=z['reference'];feat=Features(z['bathymetry'],q[0]);mem=c4.memory_path(q,z['time'],tau) if kind in (*NEW,'joint_memory') else q
    se=np.zeros(3);den=np.zeros(3);fe=np.zeros(3);fd=np.zeros(3)
    for i in range(0,len(q),stride):
        p,fx,fy,_=predict(q[i],mem[i],feat,w,kind);y=z['closure'][i]
        se+=np.sum((p-y)**2,(0,1));den+=np.sum(y*y,(0,1))
        for x,k in ((fx,'flux_x'),(fy,'flux_y')):
            y=z[k][i];fe+=np.sum((x-y)**2,(0,1));fd+=np.sum(y*y,(0,1))
    return dict(balanced_closure_mse=float(np.mean(se/np.maximum(den,1e-24))),
                closure_rel_l2=b.d.ratio(float(np.sqrt(se.sum())),float(np.sqrt(den.sum()))),
                face_rel_l2=b.d.ratio(float(np.sqrt(fe.sum())),float(np.sqrt(fd.sum()))))

def fit(a):
    m=b.check_manifest(a.data);f,old=load_old(a.previous);check_training(a.data,f,m)
    if (a.stride,a.samples)!=(f['stride'],f['samples']):raise ValueError('use original stride and samples for matched comparison')
    train=[s for s in m['cases'] if s['split']=='train'];val=[s for s in m['cases'] if s['split']=='val']
    tau=f['selected']['memory']['tau'];base=old['instantaneous'];G,B,N=grams(a.data,train,f,base,tau,a.stride,a.samples)
    rows=[];selected={};candidates={}
    for kind in NEW:
        for lam in b.LAM:
            wm=b.solve({'face':G[kind]},{'face':B[kind]},{'face':N[kind]},lam)['face']
            candidates[kind,lam]=dict(face=base['face'].copy(),source=base['source'].copy(),memory=wm)
    for s in val:
        z=read_checked(a.data,s,f)
        for (kind,lam),w in candidates.items():
            met=offline(z,w,kind,tau,a.stride);rows.append(dict(model=kind,lambda_ridge=lam,case=s['case'],**met));print('FIT',kind,lam,s['case'],met['balanced_closure_mse'],flush=True)
        save(a.out,'validation_sweep.csv',rows)
    for kind in NEW:
        scores={lam:float(np.mean([r['balanced_closure_mse'] for r in rows if r['model']==kind and r['lambda_ridge']==lam])) for lam in b.LAM}
        lam=min(scores,key=scores.get);p=a.out/(kind+'.npz');np.savez(p,**candidates[kind,lam]);selected[kind]=dict(lambda_ridge=lam,val_objective=scores[lam],weights_sha256=b.digest(p),memory_weight_norm=float(np.linalg.norm(candidates[kind,lam]['memory'])))
    # Copy immutable baseline weights with provenance; verify byte-identical arrays when loading.
    oldhash={}
    for kind,w in old.items():
        p=a.out/(kind+'.npz');np.savez(p,**w);oldhash[kind]=b.digest(p)
    b.write(a.out/'fit.json',dict(version=VERSION,previous_fit_sha256=b.digest(a.previous/'fit.json'),training_manifest_sha256=f['training_manifest_sha256'],training_ids=f['training_ids'],validation_ids=f['validation_ids'],case_hashes=f['case_hashes'],coarse=m['coarse'],fine=m['fine'],time=m['time'],tau=tau,stride=a.stride,samples=a.samples,selected=selected,old_weights=oldhash,equilibrium_anchor='initial mean free surface',note='Frozen face and source; memory residual fitted to face targets. Lambda selected per model using validation closure objective only. No test data used.'))
    fig,ax=plt.subplots(figsize=(6,4),layout='constrained')
    for kind in NEW:
        ax.plot(list(b.LAM),[np.mean([r['balanced_closure_mse'] for r in rows if r['model']==kind and r['lambda_ridge']==lam]) for lam in b.LAM],'-o',label=kind)
    ax.set(xscale='log',xlabel='Ridge parameter',ylabel='Validation balanced closure MSE');ax.legend();ax.grid(alpha=.2);d.save(fig,a.out,'01_validation_ridge')

def load_new(path):
    f=json.loads((path/'fit.json').read_text())
    if f['version']!=VERSION:raise ValueError('wrong fit version')
    w={}
    for kind in MODELS[1:]:
        p=path/(kind+'.npz');expected=f['selected'][kind]['weights_sha256'] if kind in NEW else f['old_weights'][kind]
        if b.digest(p)!=expected:raise ValueError('weight hash mismatch: '+kind)
        w[kind]=b.load(p)
    for kind in NEW:
        for k in ('face','source'):
            if not np.array_equal(w[kind][k],w['instantaneous'][k]):raise ValueError('frozen coefficients changed')
    return f,w

def evolve(q0,bed,ts,w,kind,tau,cap=None,anchor=None):
    # Same SSPRK3 scheme, stage checks and boundary mass accounting as C4.
    q=q0.copy();mem=q.copy();feat=Features(bed,q0 if anchor is None else anchor);dx=5/len(bed);m0=fv.mass(q,dx)
    budget=0.;frames=[q.copy()];hist=[];accepted=rejected=0;minimum=float(q[...,0].min());maxdef=maxcfl=0.;t=float(ts[0]);start=time.perf_counter()
    active=kind in (*NEW,'joint_memory');cap=tau if cap is None else min(cap,tau)
    def stats():return dict(seconds=time.perf_counter()-start,accepted_steps=accepted,rejected_steps=rejected,min_stage_depth=minimum,max_stage_cfl=maxcfl,relative_mass_defect=maxdef/abs(m0),last_time=t)
    def stage(q,m):
        fv.check(q)
        if np.max(abs(q))>100 or np.max(abs(q[...,1:]/q[...,0,None]))>50:raise FloatingPointError('outside prototype admissibility envelope')
        k,f,s=fv.rhs(q,bed,dx,'hll2')
        if kind!='baseline':
            if active:fv.check(m)
            corr,fx,fy,_=predict(q,m,feat,w,kind)
            if not np.isfinite(corr).all():raise FloatingPointError('nonfinite correction')
            k=k+corr;f+=a6.outflow(fx,fy,dx)
        return k,(q-m)/tau if active else np.zeros_like(m),f,s
    try:
        for target in ts[1:]:
            while t<target-1e-13:
                k1,l1,f1,s1=stage(q,mem);dt=min(target-t,cap,fv.CFL/max(s1,1e-14))
                for _ in range(24):
                    try:
                        q1=q+dt*k1;m1=mem+dt*l1;k2,l2,f2,s2=stage(q1,m1)
                        q2=q+.25*((q1-q)+dt*k2);m2=mem+.25*((m1-mem)+dt*l2);k3,l3,f3,s3=stage(q2,m2)
                        qn=q+2/3*((q2-q)+dt*k3);mn=mem+2/3*((m2-mem)+dt*l3);fv.check(qn)
                        if active:fv.check(mn)
                        if np.max(abs(qn))>100 or np.max(abs(qn[...,1:]/qn[...,0,None]))>50:raise FloatingPointError('outside prototype admissibility envelope')
                        cfl=dt*max(s1,s2,s3)
                        if cfl>fv.CFL*(1+1e-12):raise FloatingPointError('stage CFL')
                        break
                    except FloatingPointError:dt*=.5;rejected+=1
                else:raise RuntimeError('rejection limit')
                if dt<1e-10 or accepted>=20000:raise RuntimeError('step limit')
                budget+=dt*(f1/6+f2/6+2*f3/3);q,mem=qn,mn;t+=dt;accepted+=1
                minimum=min(minimum,float(q1[...,0].min()),float(q2[...,0].min()),float(q[...,0].min()));maxdef=max(maxdef,abs(fv.mass(q,dx)-m0+budget));maxcfl=max(maxcfl,cfl)
            t=float(target);frames.append(q.copy());hist.append(dict(time=t,mass=fv.mass(q,dx),integrated_outflow=budget,mass_defect=fv.mass(q,dx)-m0+budget))
    except (FloatingPointError,RuntimeError) as e:raise c4.RolloutFailure(str(e),stats(),hist) from e
    return np.stack(frames),stats(),hist

def check_eval(a):
    m=b.check_manifest(a.data);f,w=load_new(a.fit)
    fresh=m['cases']==c4.c.fresh_specs()
    if not fresh and b.digest(a.data/'manifest.json')!=f['training_manifest_sha256']:raise ValueError('unknown evaluation manifest')
    if fresh and set(f['training_ids']+f['validation_ids'])&{s['case'] for s in m['cases']}:raise ValueError('split overlap')
    if (m['coarse'],m['fine'],m['time'])!=(f['coarse'],f['fine'],f['time']):raise ValueError('fit/evaluation settings mismatch')
    return m,f,w,fresh

def evaluate(a):
    m,f,w,fresh=check_eval(a);rows=[];off=[]
    for s in m['cases']:
        if s['split'] not in a.splits or (a.ids and s['case'] not in a.ids):continue
        z=read_checked(a.data,s,f,fresh);r=z['reference'];bed=z['bathymetry'];ts=z['time'];preds={};folder=a.out/s['case'];folder.mkdir(exist_ok=True)
        for kind in a.models:
            meta=dict(case=s['case'],split=s['split'],terrain=s['terrain'],model=kind);weight=w.get(kind)
            if kind!='baseline':off.append(dict(**meta,**offline(z,weight,kind,f['tau'],a.stride)))
            try:
                q,st,hist=evolve(r[0],bed,ts,weight,kind,f['tau'])
                if st['relative_mass_defect']>1e-10:raise c4.RolloutFailure('mass audit failed',st,hist)
                row=dict(**meta,status='completed',**st,**b.measure(q,r,bed,s,ts));preds[kind]=q
            except c4.RolloutFailure as e:row=dict(**meta,status='failed',reason=str(e),**e.stats);hist=e.hist
            rows.append(row);save(folder,kind+'_mass.csv',hist);save(a.out,'rollout_metrics.csv',rows);save(a.out,'offline_metrics.csv',off);print('EVAL',s['case'],kind,row['status'],row.get('last_time'),flush=True)
        np.savez_compressed(folder/'fields.npz',reference=r,bathymetry=bed,time=ts,**preds)
        if not a.no_plots:b.plots(folder,z,preds,s,'Restricted HLL2 256')
    if not rows:raise ValueError('no selected cases')
    paired=[];by={(r['case'],r['model']):r for r in rows};cases=sorted({r['case'] for r in rows});common=[c for c in cases if all(by[c,k]['status']=='completed' for k in a.models)]
    metrics=('full_rel_l2','perturbation_rel_l2','inner_velocity_rel_l2')
    for k in a.models:
        rr=[r for r in rows if r['model']==k];rec=dict(model=k,attempted=len(rr),completed=sum(r['status']=='completed' for r in rr),paired_cases=len(common))
        for j in metrics:
            v=[by[c,k][j] for c in common if by[c,k].get(j) is not None];rec['paired_mean_'+j]=float(np.mean(v)) if v else None
        paired.append(rec)
    save(a.out,'paired_summary.csv',paired);b.write(a.out/'summary.json',dict(version=VERSION,attempted=len(rows),completed=sum(r['status']=='completed' for r in rows),common_cases=common,fit_sha256=b.digest(a.fit/'fit.json'),rows=rows))
    fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    for ax,j in zip(axs,metrics[1:]):
        for k in a.models:
            v=[100*by[c,k][j] for c in common if by[c,k].get(j) is not None];ax.plot([k]*len(v),v,'o');ax.set_ylabel(j+' (%)');ax.tick_params(axis='x',rotation=30);ax.grid(alpha=.2)
    fig.suptitle(f'Common complete cases: {len(common)}/{len(cases)}');d.save(fig,a.out,'04_paired_errors')
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained');ax.bar(a.models,[r['completed'] for r in paired],label='completed');ax.bar(a.models,[r['attempted']-r['completed'] for r in paired],bottom=[r['completed'] for r in paired],label='failed');ax.tick_params(axis='x',rotation=30);ax.legend();d.save(fig,a.out,'05_completion')
    if off:
        fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
        for k in a.models:
            v=[r['balanced_closure_mse'] for r in off if r['model']==k]
            if v:ax.plot([k]*len(v),v,'o')
        ax.set_ylabel('Balanced closure MSE');ax.tick_params(axis='x',rotation=30);ax.grid(alpha=.2);d.save(fig,a.out,'06_offline_closure')

def stability(a):
    m,f,w,_=check_eval(a);tau=f['tau'];rows=[];ts=np.linspace(0,a.tfinal,round(a.tfinal/.1)+1)
    if not np.isclose(ts[1]-ts[0],.1):raise ValueError('tfinal must be positive multiple of .1')
    for terrain in a.terrains:
        s=next(s for s in m['cases'] if s['terrain']==terrain);bed,_=b.initial(s,m['coarse']);n=len(bed);dx=5/n;x=-2.5+(np.arange(n)+.5)*dx;X,Y=np.meshgrid(x,x,indexing='ij')
        for eta in a.etas:
            eq=b.eq(bed,eta);H=np.stack((np.full_like(bed,fv.G),1/eq[...,0],1/eq[...,0]),-1);cap=.95*min(tau,fv.CFL/fv.rhs(eq,bed,dx,'hll2')[2])*a.dt_factor
            for direction in a.directions:
                v=np.zeros_like(eq)
                if direction=='smooth':v[...,0]=np.sin(2*np.pi*X/5)*np.cos(4*np.pi*Y/5)
                elif direction=='highfreq':v[...,1]=np.cos(2*np.pi*(n//3)*X/5)*np.cos(2*np.pi*(n//3)*Y/5)
                if direction!='equilibrium':v[...,0]-=v[...,0].mean();v/=np.max(abs(v))
                energy=lambda z:.5*dx**2*np.sum(H*z*z,axis=(-3,-2,-1))
                fig,ax=plt.subplots(figsize=(7,4),layout='constrained')
                for kind in a.models:
                    meta=dict(terrain=terrain,eta=eta,model=kind,direction=direction,dt_factor=a.dt_factor,case=s['case']);trace=[];stage='equilibrium' if direction=='equilibrium' else 'plus'
                    try:
                        if direction=='equilibrium':
                            q,st,h=evolve(eq,bed,ts,w.get(kind),kind,tau,cap,eq);drift=np.max(abs(q-eq),axis=(1,2,3));val=float(drift.max());passed=bool(val<=1e-10 and st['relative_mass_defect']<=1e-10)
                            trace=[dict(time=float(t),drift=float(y)) for t,y in zip(ts,drift)];row=dict(**meta,status='completed',pass_check=passed,peak_drift=val,**st);y=drift
                        else:
                            qp,sp,hp=evolve(eq+a.epsilon*v,bed,ts,w.get(kind),kind,tau,cap,eq);stage='minus'
                            qm,sm,hm=evolve(eq-a.epsilon*v,bed,ts,w.get(kind),kind,tau,cap,eq);z=(qp-qm)/(2*a.epsilon);ratio=energy(z)/energy(z[0]);amp=np.sqrt(ratio);y=amp
                            trace=[dict(time=float(t),energy_ratio=float(e),amplitude_ratio=float(h)) for t,e,h in zip(ts,ratio,amp)];row=dict(**meta,status='completed',peak_amplitude=float(amp.max()),final_amplitude=float(amp[-1]),peak_energy_ratio=float(ratio.max()),relative_mass_defect=max(sp['relative_mass_defect'],sm['relative_mass_defect']),seconds=sp['seconds']+sm['seconds'],last_time=min(sp['last_time'],sm['last_time']),accepted_steps=sp['accepted_steps']+sm['accepted_steps'],rejected_steps=sp['rejected_steps']+sm['rejected_steps'])
                        ax.plot(ts,np.maximum(y,1e-18),label=kind)
                    except c4.RolloutFailure as e:row=dict(**meta,status='failed',failed_branch=stage,reason=str(e),**e.stats)
                    tag=f'{terrain}_eta{eta:g}_{direction}_{kind}';save(a.out,tag+'_trace.csv',trace);rows.append(row);save(a.out,'stability_metrics.csv',rows);print('STABILITY',tag,row['status'],row.get('peak_drift',row.get('peak_amplitude')),flush=True)
                if ax.lines:ax.legend(fontsize=8)
                ax.set(yscale='log',xlabel='Time',ylabel='Equilibrium drift' if direction=='equilibrium' else 'Paired water-energy amplitude ratio',title=f'{terrain}, eta={eta:g}, {direction}');ax.grid(alpha=.2);d.save(fig,a.out,f'{terrain}_eta{eta:g}_{direction}')
    b.write(a.out/'summary.json',dict(version=VERSION,attempted=len(rows),completed=sum(r['status']=='completed' for r in rows),rows=rows,note='Paired independent adaptive integrations at common output times; same cap and fixed initial equilibrium anchor. Not a stability theorem.'))

def self_test(a):
    f,old=load_old(a.previous);base=old['instantaneous'];tau=f['selected']['memory']['tau'];rng=np.random.default_rng(42);rows=[]
    for n in (12,64):
        x=-2.5+(np.arange(n)+.5)*5/n;X,Y=np.meshgrid(x,x,indexing='ij');bed=.2*np.exp(-X*X-Y*Y);eq=b.eq(bed,1.5);feat=Features(bed,eq);v=rng.normal(size=eq.shape);u=rng.normal(size=eq.shape);v/=abs(v).max();u/=abs(u).max()
        w=dict(**base,memory=old['joint_memory']['face'][len(base['face']):].copy());zero=dict(**base,memory=np.zeros_like(w['memory']))
        q=eq+.03*v;m=eq+.02*u;ref=b.predict(q,bed,base,'nonlinear');errors=[]
        for kind in NEW:
            p=predict(q,m,feat,w,kind);zz=predict(q,m,feat,zero,kind);reset=predict(q,q,feat,w,kind);ee=predict(eq,eq,feat,w,kind);mass=abs(p[0][...,0].sum()*(5/n)**2+a6.outflow(p[1],p[2],5/n));same=max(abs(x-y).max() for x,y in zip(zz,ref));same_reset=max(abs(x-y).max() for x,y in zip(reset,ref));source=float(abs(p[3]-ref[3]).max())
            tr=[]
            for eps in (1e-4,1e-5,1e-6):
                z=feat.history(eq+eps*v,eq+eps*u,0,kind);tr.append(float(np.linalg.norm(z)))
            order=float(np.log10(tr[0]/tr[1]));order2=float(np.log10(tr[1]/tr[2]));pass_check=max(mass,same,same_reset,source,max(abs(x).max() for x in ee))<1e-10 and (min(order,order2)>1.95 if kind=='tangent_memory' else .95<order<1.05 and .95<order2<1.05)
            rows.append(dict(n=n,model=kind,mass_error=float(mass),zero_memory_reduction=float(same),reset_reduction=float(same_reset),source_error=source,eq_max=float(max(abs(x).max() for x in ee)),observed_feature_order_1=order,observed_feature_order_2=order2,pass_check=bool(pass_check)))
        if n==12:
            ts=np.arange(4)*.02;refq,_,_=c4.evolve(q,bed,ts,base,None,tau)
            for kind in NEW:
                qq,st,_=evolve(q,bed,ts,zero,kind,tau);err=float(abs(qq-refq).max());rows.append(dict(n=n,model=kind,rollout_reduction=err,mass_error=st['relative_mass_defect'],pass_check=bool(err<1e-11 and st['relative_mass_defect']<1e-10)))
            for kind,oldkind,tt in [('baseline','baseline',None),('joint_memory','joint_memory',tau)]:
                weight=old.get(oldkind);qq,_,_=evolve(q,bed,ts,weight,kind,tau);refq,_,_=c4.evolve(q,bed,ts,weight,tt,tau);err=float(abs(qq-refq).max());rows.append(dict(n=n,model=kind,rollout_reduction=err,pass_check=bool(err<1e-11)))
    save(a.out,'checks.csv',rows);ok=all(r['pass_check'] for r in rows);b.write(a.out/'summary.json',dict(version=VERSION,pass_check=ok,rows=rows,note='Original fitted weights used for verification; memory weights not refitted here.'))
    if not ok:raise ValueError('self-test failed; inspect checks.csv')
    print('SELF TEST PASSED',flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',required=True,choices=('self-test','fit','evaluate','stability'))
    for k in ('data','previous','fit','out'):p.add_argument('--'+k,type=Path,required=k=='out')
    p.add_argument('--stride',type=int,default=2);p.add_argument('--samples',type=int,default=512);p.add_argument('--splits',nargs='+',choices=('val','test'),default=['val']);p.add_argument('--ids',nargs='+');p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS));p.add_argument('--terrains',nargs='+',choices=b.NAMES,default=['gaussian']);p.add_argument('--etas',nargs='+',type=float,default=[1.5]);p.add_argument('--directions',nargs='+',choices=('equilibrium','smooth','highfreq'),default=['equilibrium','smooth']);p.add_argument('--tfinal',type=float,default=20.);p.add_argument('--epsilon',type=float,default=1e-8);p.add_argument('--dt-factor',type=float,default=1.);p.add_argument('--no-plots',action='store_true')
    a=p.parse_args();needed={'self-test':('previous',),'fit':('data','previous'),'evaluate':('data','fit'),'stability':('data','fit')}[a.mode]
    if any(getattr(a,k) is None for k in needed):p.error('missing required inputs '+str(needed))
    if min(a.stride,a.samples,a.tfinal,a.epsilon,a.dt_factor)<=0 or a.dt_factor>1:p.error('invalid numerical settings')
    if any(a.out.resolve()==getattr(a,k).resolve() or getattr(a,k).resolve() in a.out.resolve().parents for k in needed):p.error('output cannot be input or nested under input')
    if a.out.exists() and any(a.out.iterdir()):p.error('output directory not empty; use new folder to avoid stale results')
    a.out.mkdir(parents=True,exist_ok=True);globals()[a.mode.replace('-','_')](a)
if __name__=='__main__':main()
