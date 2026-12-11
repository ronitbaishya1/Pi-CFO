"""REV-02F: frozen PI-CFO equilibrium subtraction, matched baseline comparisons.
Place beside rev02_equilibrium.py. No training, clipping, or checkpoint writes.
"""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
from types import SimpleNamespace
import os
os.environ.setdefault('JAX_PLATFORMS','cpu')
os.environ.setdefault('JAX_ENABLE_X64','false')
import rev02_equilibrium as base
import jax
import jax.numpy as jnp
import numpy as np
import h5py
import matplotlib.pyplot as plt

ROOT=base.ROOT
EXPECTED='f210ce52d4f0ad924078ac8e05581acc977683e2454e68de7db049baba864213'
METHODS=('original','subtract_fixed','subtract_mean')

def args_parse():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',required=True,choices=['profile','field','equilibrium','perturb','id','counterfactual'])
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--checkpoint',type=Path,default=base.DEFAULT_CKPT)
    p.add_argument('--step',type=int,default=180)
    p.add_argument('--dataset',type=Path,default=base.DEFAULT_DATA)
    p.add_argument('--counterfactual-data',type=Path,default=ROOT/'data/shallow_water_bathy/gaussian_counterfactual_64.h5')
    p.add_argument('--references',type=Path)
    p.add_argument('--cases',nargs='+',choices=base.TERRAIN_NAMES,default=['gaussian'])
    p.add_argument('--eta',nargs='+',type=float,default=[1.5])
    p.add_argument('--eps',nargs='+',type=float,default=[1e-4,1e-3,1e-2,1e-1])
    p.add_argument('--methods',nargs='+',choices=METHODS,default=['original','subtract_fixed'])
    p.add_argument('--reference-eta',type=float,default=1.5)
    p.add_argument('--samples',type=int,default=6)
    p.add_argument('--tfinal',type=float,default=1.)
    p.add_argument('--output-dt',type=float,default=.02)
    p.add_argument('--substeps',type=int,default=4)
    p.add_argument('--progress-every',type=int,default=50)
    p.add_argument('--max-abs-state',type=float,default=100.)
    p.add_argument('--allow-different-checkpoint',action='store_true')
    a=p.parse_args()
    if min(a.substeps,a.samples,a.progress_every)<1 or a.output_dt<=0 or a.tfinal<=0: p.error('Positive numerical settings required')
    if len(set(a.methods))!=len(a.methods) or len(set(a.cases))!=len(a.cases) or len(set(a.eta))!=len(a.eta): p.error('Duplicate cases/methods/elevations')
    if a.mode=='perturb' and a.references is None: p.error('--references is required for perturb mode')
    return a

def finite(v): return base.finite_number(v)
def dump(p,d): base.dump(p,d)
def csv(p,r): base.csv_write(p,r)
def sync(v): return base.sync(v)

def make_ops(model,params,substeps,correct):
    def raw(q,t,b):
        return model.apply({'params':params},q,jnp.full((q.shape[0],),t,dtype=jnp.float32),b)
    def velocity(q,t,b,eq):
        v=raw(q,t,b)
        return v-raw(eq,t,b) if correct else v
    @jax.jit
    def field(q,t,b,eq): return velocity(q,t,b,eq)
    @jax.jit
    def interval(q,t,dt,b,eq):
        h=dt/substeps
        def body(i,z):
            ti=t+i*h
            k1=velocity(z,ti,b,eq)
            k2=velocity(z+.5*h*k1,ti+.5*h,b,eq)
            k3=velocity(z+.5*h*k2,ti+.5*h,b,eq)
            k4=velocity(z+h*k3,ti+h,b,eq)
            return z+h/6.*(k1+2*k2+2*k3+k4)
        return jax.lax.fori_loop(0,substeps,body,q)
    return field,interval

def ref_state(q0,b,method,eta):
    if method=='subtract_mean': eta=float(np.mean(q0[...,0].astype(np.float64)+b.astype(np.float64)))
    e=np.zeros_like(q0,dtype=np.float32); e[...,0]=np.float32(eta)-b
    if method!='original' and e[...,0].min()<=0: raise ValueError('Reference equilibrium not fully wet')
    return jnp.asarray(e[None]),float(eta)

def times_grid(a):
    n=round(a.tfinal/a.output_dt)
    if n<1 or not np.isclose(n*a.output_dt,a.tfinal): raise ValueError('tfinal must be multiple of output-dt')
    return np.arange(n+1,dtype=np.float64)*a.output_dt

def simulate(a,ops,method,q0,b,times,eta,folder,reference=None,perturb_scale=None,stationary=False):
    folder.mkdir(parents=True,exist_ok=False)
    q0=np.asarray(q0,dtype=np.float32); b=np.asarray(b,dtype=np.float32).reshape(base.N,base.N)
    if not np.isfinite(q0).all() or q0[...,0].min()<=0: raise ValueError('Invalid initial state')
    # Exact equilibrium experiments must use the prescribed elevation, not the mean variant.
    eq,eta_used=ref_state(q0,b,method,eta)
    q=jnp.asarray(q0[None]); bed=jnp.asarray(b[None,...,None]); _,interval=ops[method!='original']
    m0=float(q0[...,0].astype(np.float64).sum()*base.DX*base.DY)
    history=[]; states=[]; seconds=[]; status='completed'; first=None; started=time.perf_counter()
    def record(p,k,sec):
        r=base.measure(p,b,eta,m0,float(times[k]),sec)
        d=p.astype(np.float64)-q0.astype(np.float64)
        r['max_state_change']=finite(np.max(np.abs(d)))
        if reference is not None:
            e=p.astype(np.float64)-reference[k].astype(np.float64)
            r['reference_rmse']=finite(np.sqrt(np.mean(e*e)))
            r['reference_eta_rmse']=finite(np.sqrt(np.mean(e[...,0]**2)))
            r['reference_momentum_rmse']=finite(np.sqrt(np.mean(e[...,1:]**2)))
            if perturb_scale is not None:
                r['eta_rmse_over_initial_amplitude']=finite(np.sqrt(np.mean(e[...,0]**2))/perturb_scale)
                r['momentum_rmse_over_initial_amplitude']=finite(np.sqrt(np.mean(e[...,1:]**2))/perturb_scale)
        history.append(r)
        return r
    record(q0,0,0.); states.append(q0.copy())
    for k in range(1,len(times)):
        tic=time.perf_counter()
        q=interval(q,jnp.float32(times[k-1]),jnp.float32(times[k]-times[k-1]),bed,eq)
        p=sync(q)[0]; sec=time.perf_counter()-tic
        if first is None: first=sec
        else: seconds.append(sec)
        r=record(p,k,sec)
        if not r['finite']: status='nonfinite'; break
        if r['min_depth']<=0: status='nonpositive_depth'; break
        if r['state_max_abs']>a.max_abs_state: status='blowup_guard'; break
        states.append(p.copy())
        if k%a.progress_every==0 or k==len(times)-1:
            print(f'{folder.name}: {k}/{len(times)-1}, t={times[k]:g}, hmin={r["min_depth"]:.5g}, elapsed={time.perf_counter()-started:.1f}s',flush=True)
            csv(folder/'history.csv',history)
    csv(folder/'history.csv',history)
    pred=np.asarray(states,dtype=np.float32); tvalid=times[:len(pred)]
    # Long equilibria need only selected spatial fields; full histories remain in CSV.
    if stationary:
        ix=sorted({0,len(pred)-1}|{int(np.argmin(np.abs(tvalid-t))) for t in (1,5,10,20,50) if t<=tvalid[-1]})
    else: ix=list(range(len(pred)))
    np.savez_compressed(folder/'fields.npz',prediction=pred[ix],time=tvalid[ix],bathymetry=b,initial=q0,reference_eta=eta_used,**({'reference':reference[:len(pred)][ix]} if reference is not None else {}))
    def largest(key): return max((r[key] for r in history if r.get(key) is not None),default=None)
    s=dict(method=method,status=status,reference_eta=eta_used,requested_tfinal=float(times[-1]),last_valid_time=float(tvalid[-1]),last_attempt_time=history[-1]['time'],max_state_change=largest('max_state_change'),max_eta_error=largest('eta_linf'),max_momentum=largest('momentum_linf'),max_mass_drift=largest('mass_rel_drift'),min_depth=min((r['min_depth'] for r in history if r['min_depth'] is not None),default=None),first_interval_seconds=first,median_warm_interval_seconds=float(np.median(seconds)) if seconds else None,wall_seconds=time.perf_counter()-started,attempted_network_evaluations=(len(history)-1)*a.substeps*4*(1 if method=='original' else 2))
    s['bitwise_stationary']=bool(stationary and status=='completed' and np.array_equal(pred,np.broadcast_to(q0,pred.shape))) if stationary else None
    if reference is not None:
        r=reference[:len(pred)].astype(np.float64); d=pred.astype(np.float64)-r
        def rel(x,y): return float(np.sqrt(np.mean(y*y))/(np.sqrt(np.mean(x*x))+1e-8))
        s.update(rel_l2_valid_prefix=rel(r,d),rel_l2_full=rel(r,d) if status=='completed' else None, h_rel_l2_full=rel(r[...,0],d[...,0]) if status=='completed' else None,hu_rel_l2_full=rel(r[...,1],d[...,1]) if status=='completed' else None,hv_rel_l2_full=rel(r[...,2],d[...,2]) if status=='completed' else None,final_reference_rmse=finite(np.sqrt(np.mean(d[-1]**2))),final_mass_drift=history[len(pred)-1]['mass_rel_drift'])
        if perturb_scale is not None:
            # Perturbation-scale errors, not masked by the O(1) equilibrium depth.
            equilibrium64=np.stack([float(eta)-b.astype(np.float64),np.zeros_like(b,dtype=np.float64),np.zeros_like(b,dtype=np.float64)],axis=-1)
            p_ref=r-equilibrium64
            s.update(perturbation_relative_l2_valid_prefix=rel(p_ref,d),eta_rmse_over_amplitude=finite(np.sqrt(np.mean(d[...,0]**2))/perturb_scale),momentum_rmse_over_amplitude=finite(np.sqrt(np.mean(d[...,1:]**2))/perturb_scale))
    dump(folder/'summary.json',s)
    fig,axs=plt.subplots(2,2,figsize=(10,7)); keys=['eta_linf','momentum_linf','mass_rel_drift','min_depth']
    if reference is not None: keys=['reference_eta_rmse','reference_momentum_rmse','mass_rel_drift','min_depth']
    for ax,key in zip(axs.flat,keys):
        ax.plot([r['time'] for r in history],[r.get(key) for r in history]); ax.set(xlabel='Time',ylabel=key.replace('_',' ')); ax.grid(alpha=.25)
    fig.suptitle(f'{folder.name}: {status}'); base.savefig(fig,folder,'history')
    return s,history,pred

def compare_plot(out,name,records,keys):
    fig,axs=plt.subplots(1,len(keys),figsize=(5*len(keys),4),squeeze=False)
    for ax,key in zip(axs.flat,keys):
        for label,h in records:
            ax.plot([r['time'] for r in h],[r.get(key,np.nan) if r.get(key) is not None else np.nan for r in h],label=label)
        ax.set(xlabel='Time',ylabel=key.replace('_',' ')); ax.grid(alpha=.25); ax.legend(fontsize=8)
    base.savefig(fig,out,name)

def spatial_compare(out,name,preds,ref,b):
    labels=list(preds); common=min([len(ref)]+[len(preds[k]) for k in labels])-1
    if common<0:return
    fields=[ref[common,...,0]+b]+[preds[k][common,...,0]+b for k in labels]
    errors=[p[common,...,0]-ref[common,...,0] for p in preds.values()]
    lo=min(float(x.min()) for x in fields); hi=max(float(x.max()) for x in fields); hi=max(hi,lo+1e-8)
    lim=max([1e-12]+[float(np.abs(x).max()) for x in errors])
    fig,axs=plt.subplots(2,len(fields),figsize=(4*len(fields),7),squeeze=False,constrained_layout=True)
    for ax,v,l in zip(axs[0],fields,['Reference']+labels):
        im=ax.imshow(v.T,origin='lower',extent=(-2.5,2.5,-2.5,2.5),vmin=lo,vmax=hi); ax.set_title(l)
    fig.colorbar(im,ax=axs[0].tolist(),shrink=.8,label='Free surface')
    axs[1,0].axis('off')
    for ax,e in zip(axs[1,1:],errors): im=ax.imshow(e.T,origin='lower',extent=(-2.5,2.5,-2.5,2.5),cmap='RdBu_r',vmin=-lim,vmax=lim)
    fig.colorbar(im,ax=axs[1,1:].tolist(),shrink=.8,label='Free-surface error')
    fig.suptitle(f'{name}: common valid frame {common}')
    fig.savefig(out/(name+'.png'),dpi=220,bbox_inches='tight'); fig.savefig(out/(name+'.pdf'),bbox_inches='tight'); plt.close(fig)

def main():
    a=args_parse(); out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    jax.config.update('jax_enable_x64',False)
    # Reuse the exact architecture/restoration verified by REV-02.
    data=base.read_test(SimpleNamespace(dataset=a.dataset,samples=a.samples,mode='reproduce' if a.mode=='id' else 'field'))
    model,params,info=base.load_model(a)
    if info['parameter_sha256']!=EXPECTED and not a.allow_different_checkpoint: raise RuntimeError('Parameter fingerprint differs from the submitted REV-02 checkpoint')
    dump(out/'configuration.json',{**info,'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()},'jax':jax.__version__,'devices':[str(x) for x in jax.devices()],'precision':'float32','correction':'N(t,q,b)-N(t,qeq,b), fixed reference, absolute time at every stage'})
    ops={c:make_ops(model,params,a.substeps,c) for c in (False,True)}
    cases=base.terrain_cases(data[3],data[4],data[1][0]); rows=[]
    if a.mode=='profile':
        q0=np.asarray(data[0][0,0]); b0=data[1][0,...,0]; q=jnp.asarray(q0[None]); b=jnp.asarray(b0[None,...,None]); eq,_=ref_state(q0,b0,'subtract_fixed',a.reference_eta)
        for m in a.methods:
            f,iv=ops[m!='original']; durations=[]; fields=[]
            for k in range(7):
                tic=time.perf_counter(); y=sync(f(q,jnp.float32(.25),b,eq)); fields.append(time.perf_counter()-tic)
                tic=time.perf_counter(); z=sync(iv(q,jnp.float32(.25),jnp.float32(a.output_dt),b,eq)); durations.append(time.perf_counter()-tic)
            if not np.isfinite(y).all() or not np.isfinite(z).all(): raise RuntimeError('Nonfinite backend output')
            np.savez_compressed(out/f'{m}_probe.npz',field=y,interval=z)
            rows.append(dict(method=m,first_field_seconds=fields[0],median_field_seconds=float(np.median(fields[1:])),first_interval_seconds=durations[0],median_interval_seconds=float(np.median(durations[1:]))))
        fig,ax=plt.subplots(figsize=(7,4)); xx=np.arange(len(rows)); ax.bar(xx,[r['median_interval_seconds'] for r in rows]); ax.set_xticks(xx,[r['method'] for r in rows]); ax.set_ylabel('Median warmed-up seconds per interval'); base.savefig(fig,out,'profile_timing')
    elif a.mode=='field':
        for name in a.cases:
            for eta in a.eta:
                q,b=base.equilibrium(cases[name],eta)
                for t in base.TIMES:
                    for m in a.methods:
                        v=sync(ops[m!='original'][0](q,jnp.float32(t),b,q))[0]
                        rows.append(dict(terrain=name,eta=eta,time=t,method=m,max_abs=finite(np.abs(v).max()),rms=finite(np.sqrt(np.mean(v.astype(np.float64)**2))),finite=bool(np.isfinite(v).all()),exact_zero=bool(np.all(v==0))))
        for eta in a.eta:
            fig,ax=plt.subplots(figsize=(9,5))
            for name in a.cases:
                for m in a.methods:
                    r=[x for x in rows if x['eta']==eta and x['terrain']==name and x['method']==m]; ax.semilogy([x['time'] for x in r],[max(x['max_abs'],1e-18) if x['max_abs'] is not None else np.nan for x in r],label=f'{name}: {m}')
            ax.set(xlabel='Absolute time',ylabel='Max vector-field error (zero plotted at 1e-18)'); ax.legend(fontsize=7,ncol=2); ax.grid(alpha=.25); base.savefig(fig,out,f'field_eta{eta:g}')
    elif a.mode in ('equilibrium','perturb'):
        if a.mode=='equilibrium' and 'subtract_mean' in a.methods: raise ValueError('Use subtract_fixed for prescribed equilibrium tests')
        for name in a.cases:
            for eta in a.eta:
                for eps in ([0.] if a.mode=='equilibrium' else a.eps):
                    b=cases[name]; q0=sync(base.equilibrium(b,eta)[0])[0]; times=times_grid(a); ref=None
                    if a.mode=='perturb':
                        path=a.references/f'{name}_eta{eta:g}_eps{eps:g}.npz'
                        with np.load(path) as f:
                            ref=f['reference']; q0=f['initial'].astype(np.float32); bfile=f['bathymetry']; tt=f['time']
                        if not np.array_equal(b,bfile.astype(np.float32)) or not np.allclose(tt,times,atol=1e-7,rtol=0) or ref.shape!=(len(times),64,64,3) or not np.array_equal(ref[0].astype(np.float32),q0): raise ValueError(f'Reference mismatch: {path}')
                    tag=f'{name}_eta{eta:g}_eps{eps:g}'; histories=[]; preds={}
                    for m in a.methods:
                        s,h,p=simulate(a,ops,m,q0,b,times,eta,out/f'{tag}_{m}',ref,eps if eps else None,stationary=a.mode=='equilibrium'); rows.append(dict(case=tag,**s)); histories.append((m,h)); preds[m]=p; csv(out/'metrics.csv',rows)
                    compare_plot(out,tag+'_comparison',histories,['eta_linf','momentum_linf','min_depth'] if ref is None else ['reference_eta_rmse','reference_momentum_rmse','min_depth'])
                    if ref is not None: spatial_compare(out,tag+'_fields',preds,ref,b)
                    else:
                        common=min(len(p) for p in preds.values()); exact=np.broadcast_to(q0,(common,)+q0.shape); spatial_compare(out,tag+'_fields',preds,exact,b)
    else:
        if a.mode=='id':
            q,b,t,_,_,_=data; entries=[(f'id_{i:02d}',q[i],b[i,...,0],t[i]) for i in range(len(q))]
        else:
            with h5py.File(a.counterfactual_data,'r') as f:
                t=np.asarray(f['time'],dtype=np.float64); entries=[(name,np.asarray(f['cases'][name]['q']),np.asarray(f['cases'][name]['bathymetry'])[...,0],t) for name in ('flat','hill_left','hill_center','hill_right')]
        predictions={}; refs={}; cfrows=[]
        for name,ref,b,t in entries:
            if ref.shape[1:]!=(64,64,3) or not np.isclose(t[0],0) or not np.isclose(t[-1],1) or not np.all(np.diff(t)>0): raise ValueError('Unexpected reference trajectory layout')
            preds={}; histories=[]; refs[name]=ref.astype(np.float64)
            for m in a.methods:
                s,h,p=simulate(a,ops,m,ref[0],b,t,a.reference_eta,out/f'{name}_{m}',ref); rows.append(dict(case=name,**s)); histories.append((m,h)); preds[m]=p; predictions[(name,m)]=p; csv(out/'metrics.csv',rows)
            compare_plot(out,name+'_comparison',histories,['reference_eta_rmse','reference_momentum_rmse','mass_rel_drift']); spatial_compare(out,name+'_fields',preds,ref,b)
        if a.mode=='counterfactual':
            for name in refs:
                if name=='flat':continue
                d=refs[name]-refs['flat']
                for m in a.methods:
                    p=predictions[(name,m)]; f=predictions[('flat',m)]; n=min(len(p),len(f),len(d)); delta=p[:n].astype(np.float64)-f[:n].astype(np.float64); e=delta-d[:n]; den=np.linalg.norm(d[:n]); dm=d[:n,...,1:]; em=e[...,1:]
                    cfrows.append(dict(case=name,method=m,valid_frames=n,full_trajectory=n==len(d),terrain_effect_rel_l2_valid_prefix=float(np.linalg.norm(e)/(den+1e-12)),momentum_effect_rel_l2_valid_prefix=float(np.linalg.norm(em)/(np.linalg.norm(dm)+1e-12))))
            csv(out/'terrain_effect.csv',cfrows)
            # Hold q and t fixed, change only b. Use identical reference elevation in both queries.
            from utils.physics_swe_bathy import well_balanced_bed_source
            direct=[]; flatbed=entries[0][2]
            for name,ref,b,t in entries[1:]:
                for k in [0,len(t)//2,len(t)-1]:
                    q0=ref[k]; q=jnp.asarray(q0[None]); bed=jnp.asarray(b[None,...,None]); zero=jnp.asarray(flatbed[None,...,None]); tt=jnp.float32(t[k]);
                    sx,sy=well_balanced_bed_source(q,bed,dx=base.DX,dy=base.DY,g=1.); sx0,sy0=well_balanced_bed_source(q,zero,dx=base.DX,dy=base.DY,g=1.); physical=-np.stack([sync(sx-sx0),sync(sy-sy0)],axis=-1)[0]
                    for m in a.methods:
                        eq,eta_used=ref_state(q0,b,m,a.reference_eta); eq0,_=ref_state(q0,flatbed,'subtract_fixed',eta_used); f,_=ops[m!='original']; response=(sync(f(q,tt,bed,eq))-sync(f(q,tt,zero,eq0)))[0,1:-1,1:-1,1:]; norm=float(np.linalg.norm(physical)); error=float(np.linalg.norm(response-physical)/(norm+1e-12)); direct.append(dict(case=name,time=float(t[k]),method=m,reference_eta=eta_used,direct_condition_relative_l2=error,response_gain=float(np.linalg.norm(response)/(norm+1e-12))))
            csv(out/'direct_condition.csv',direct)
            fig,ax=plt.subplots(figsize=(8,4)); names=[x for x in refs if x!='flat']; xx=np.arange(len(names)); width=.8/len(a.methods)
            for i,m in enumerate(a.methods): ax.bar(xx+(i-(len(a.methods)-1)/2)*width,[next(r['terrain_effect_rel_l2_valid_prefix'] if r['full_trajectory'] else np.nan for r in cfrows if r['case']==n and r['method']==m) for n in names],width,label=m)
            ax.set_xticks(xx,names); ax.set_ylabel('Full trajectory terrain-effect relative L2'); ax.legend(); base.savefig(fig,out,'terrain_effect_comparison')
    csv(out/'metrics.csv',rows)
    summary={'mode':a.mode,'rows':len(rows),'methods':a.methods}
    if a.mode=='field': summary['by_method']={m:{'tests':sum(r['method']==m for r in rows),'exact_zero':sum(r['method']==m and r['exact_zero'] for r in rows),'max_abs':max((r['max_abs'] for r in rows if r['method']==m and r['max_abs'] is not None),default=None)} for m in a.methods}
    elif a.mode=='profile': summary['timings']=rows
    else:
        summary['by_method']={m:{'completed':sum(r['method']==m and r['status']=='completed' for r in rows),'total':sum(r['method']==m for r in rows),'mean_full_rel_l2_completed_only':float(np.mean(v)) if (v:=[r['rel_l2_full'] for r in rows if r['method']==m and r.get('rel_l2_full') is not None]) else None} for m in a.methods}
        summary['note']='Completed-only error means are not comparable if completion counts differ; inspect paired cases and full histories.'
    dump(out/'summary.json',summary); print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__': main()
