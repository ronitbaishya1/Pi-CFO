#!/usr/bin/env python3
"""REV-02H7: paired PyClaw reference and frozen-checkpoint tangent rollouts.
Place beside rev02_equilibrium.py, rev02f_pyclaw_reference.py and
rev02h_linearized_operator_v1.py. No training, checkpoint writes, pandas or TF.
Reference mode: swegen. Rollout mode: cfo-metal313 (CPU or MPS).
"""
from __future__ import annotations
import argparse, csv, json, time, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
HASH='f210ce52d4f0ad924078ac8e05581acc977683e2454e68de7db049baba864213'
CHANNELS=('h','hu','hv')
METHODS=('fixed_pair','tangent_time','tangent_frozen')

def dump(path,obj): path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')
def csvout(path,rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)
def norm(x): return float(np.linalg.norm(np.asarray(x,dtype=np.float64).ravel()))
def ratio(a,b): return a/b if b>1e-14 else None
def metrics(a,b):
    a=np.asarray(a,dtype=np.float64); b=np.asarray(b,dtype=np.float64)
    na,nb=norm(a),norm(b)
    return dict(rel_l2=ratio(norm(a-b),nb),cosine=float(np.clip(np.vdot(a.ravel(),b.ravel()).real/(na*nb),-1,1)) if na*nb>1e-28 else None,norm_ratio=ratio(na,nb),rmse=float(np.sqrt(np.mean((a-b)**2))),max_abs=float(np.max(np.abs(a-b))))
def energy(v,eq,dx,dy):
    v=np.asarray(v,dtype=np.float64); h=eq[...,0].astype(np.float64)
    return .5*(v[...,0]**2+(v[...,1]**2+v[...,2]**2)/h).sum(axis=(-2,-1))*dx*dy

def radius(v,eq,x,y):
    X,Y=np.meshgrid(x,y,indexing='ij'); h=eq[...,0].astype(np.float64)
    r2=(X+.75)**2+(Y-.30)**2
    v=np.asarray(v,dtype=np.float64)
    w=v[...,0]**2+(v[...,1]**2+v[...,2]**2)/h
    den=w.sum(axis=(-2,-1)); return np.sqrt(np.divide((w*r2).sum(axis=(-2,-1)),den,out=np.zeros_like(den),where=den>0))
def tag(case,eps): return f'{case}_eps{eps:g}'
def timegrid(tfinal,dt):
    n=round(tfinal/dt)
    if n<1 or not np.isclose(n*dt,tfinal,atol=1e-12,rtol=0): raise ValueError('tfinal must be a positive integer multiple of dt')
    return np.arange(n+1,dtype=np.float64)*dt

def pair_initial(eq,v,eps):
    # Match the submitted Float32 initial-condition convention. Track the
    # actual rounded direction so that t=0 mismatch is not mislabeled as dynamics.
    qp=(eq+np.float32(eps)*v).astype(np.float32)
    qm=(eq-np.float32(eps)*v).astype(np.float32)
    if min(qp[...,0].min(),qm[...,0].min())<=0: raise ValueError('Not fully wet')
    vi=(qp.astype(np.float64)-qm.astype(np.float64))/(2*eps)
    return qp,qm,vi

def reference(a,out):
    import h5py
    from rev02f_pyclaw_reference import run,terrains
    with h5py.File(a.dataset,'r') as f:
        x=np.asarray(f['x'],dtype=np.float64); y=np.asarray(f['y'],dtype=np.float64)
        held=np.asarray(f['test_id']['bathymetry'][0,...,0],dtype=np.float32)
    if x.shape!=(64,) or y.shape!=(64,) or not np.allclose(x,-2.5+(np.arange(64)+.5)*5/64,atol=1e-12,rtol=0) or not np.array_equal(x,y): raise ValueError('Unexpected 64-grid coordinates')
    beds=terrains(x,y,held); X,Y=np.meshgrid(x,y,indexing='ij')
    pulse=np.exp(-.5*(((X+.75)/.30)**2+((Y-.30)/.30)**2)); pulse/=pulse.max()
    v=np.zeros((64,64,3),np.float32); v[...,0]=pulse.astype(np.float32)
    fine_times=timegrid(a.tfinal,a.reference_dt); times=timegrid(a.tfinal,a.output_dt)
    stride=round(a.output_dt/a.reference_dt)
    if stride<1 or not np.isclose(stride*a.reference_dt,a.output_dt): raise ValueError('reference-dt must divide output-dt')
    if not np.allclose(fine_times[::stride],times,atol=1e-10,rtol=0): raise ValueError('Time alignment failed')
    rows=[]; amp=[]
    for case in a.cases:
        b=beds[case]; eq=np.zeros_like(v); eq[...,0]=np.float32(a.eta)-b
        zero,_,sec0,set0=run(b,eq,fine_times); zero=zero[::stride].copy()
        # Exact represented equilibrium is not necessarily exact in Float64.
        # The unperturbed numerical solution records this roundoff drift.
        zerr=norm(zero-eq.astype(np.float64)); previous=None
        for eps in sorted(a.eps,reverse=True):
            qp,qm,vi=pair_initial(eq,v,eps)
            plus,_,sp,settingsp=run(b,qp,fine_times); minus,_,sm,settingsm=run(b,qm,fine_times)
            plus=plus[::stride].copy(); minus=minus[::stride].copy()
            tangent=(plus-minus)/(2*eps)
            center=(plus+minus)/2-zero
            dplus=(plus-zero)/eps; dminus=(zero-minus)/eps
            name=tag(case,eps); folder=out/name; folder.mkdir()
            np.savez_compressed(folder/'reference.npz',time=times,x=x,y=y,bathymetry=b,equilibrium=eq,direction=v,initial_plus=qp,initial_minus=qm,realized_direction=vi,plus=plus,minus=minus,zero=zero,tangent=tangent)
            row=dict(case=case,epsilon=eps,initial_direction_roundoff=metrics(vi,v)['rel_l2'],initial_midpoint_offset_max=float(np.max(np.abs((qp.astype(np.float64)+qm.astype(np.float64))/2-eq))),zero_drift_max=float(np.max(np.abs(zero-eq))),zero_drift_relative_to_signal=ratio(zerr,eps*norm(tangent)),one_sided_response_difference=metrics(dplus,dminus)['rel_l2'],even_response_relative=ratio(norm(center),eps*norm(tangent)),min_depth=float(min(plus[...,0].min(),minus[...,0].min(),zero[...,0].min())),plus_seconds=sp,minus_seconds=sm,zero_seconds=sec0,settings_plus=settingsp,settings_minus=settingsm,settings_zero=set0)
            dump(folder/'summary.json',row); rows.append(row)
            if previous is not None:
                eprev,tprev=previous
                amp.append(dict(case=case,larger_epsilon=eprev,smaller_epsilon=eps,**metrics(tprev,tangent)))
            previous=(eps,tangent)
            print(f'{name}: initial direction mismatch={row["initial_direction_roundoff"]:.3e}; one-sided difference={row["one_sided_response_difference"]:.3e}',flush=True)
            csvout(out/'reference_metrics.csv',rows); csvout(out/'amplitude_sensitivity.csv',amp)
    dump(out/'summary.json',dict(status='completed',mode='reference',cases=a.cases,eps=a.eps,eta=a.eta,tfinal=a.tfinal,output_dt=a.output_dt,reference_dt=a.reference_dt,rows=rows,amplitude_sensitivity=amp,note='Paired finite-amplitude numerical directional response, not guaranteed differentiable due to MC limiter. Reference output cadence is not prescribed internal dt. Float32 initial arrays; Float64 solver.'))

def integrate(interval,initial,b,eq,times,jax,jnp,physical_state=False):
    q=jnp.asarray(initial[None],dtype=jnp.float32); states=[np.asarray(jax.device_get(q))[0].copy()]; secs=[]
    for i in range(len(times)-1):
        tic=time.perf_counter(); q=interval(q,jnp.float32(times[i]),jnp.float32(times[i+1]-times[i]),b,eq)
        host=np.asarray(jax.device_get(q))[0].copy(); secs.append(time.perf_counter()-tic)
        if not np.isfinite(host).all() or np.max(np.abs(host))>1e5 or (physical_state and host[...,0].min()<=0): raise RuntimeError(f'Invalid rollout state at t={times[i+1]}')
        states.append(host)
    return np.stack(states),dict(first_interval_seconds=secs[0],median_subsequent_interval_seconds=float(np.median(secs[1:])) if len(secs)>1 else None,total_interval_seconds=sum(secs))

def make_intervals(model,params,substeps,jax,jnp):
    def raw(q,t,b): return model.apply({'params':params},q,jnp.full((q.shape[0],),t,dtype=jnp.float32),b)
    def nonlinear(q,t,b,eq): return raw(q,t,b)-raw(eq,t,b)
    def tangent(q,t,b,eq): return jax.jvp(lambda z:raw(z,t,b),(eq,),(q,))[1]
    def frozen(q,t,b,eq): return tangent(q,jnp.float32(0),b,eq)
    def build(rhs):
        @jax.jit
        def interval(q,t,dt,b,eq):
            h=dt/substeps
            def body(i,z):
                ti=t+i*h
                k1=rhs(z,ti,b,eq); k2=rhs(z+.5*h*k1,ti+.5*h,b,eq)
                k3=rhs(z+.5*h*k2,ti+.5*h,b,eq); k4=rhs(z+h*k3,ti+h,b,eq)
                return z+h/6*(k1+2*k2+2*k3+k4)
            return jax.lax.fori_loop(0,substeps,body,q)
        return interval
    return {k:build(f) for k,f in zip(METHODS,(nonlinear,tangent,frozen))}

def plots(folder,times,fields,eq,x,y,history):
    names=['reference',*METHODS]; labels=['PyClaw paired','Fixed CFO paired','Time-dependent tangent','Frozen tangent']
    fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for name,label in zip(names,labels):
        rr=[r for r in history if r['method']==name]
        for ax,key in zip(axs,('rel_l2','energy_ratio_initial','energy_radius')):
            ax.plot(times,[r[key] for r in rr],label=label)
    for ax,ylabel in zip(axs,('Perturbation relative L2','Energy / initial energy','Energy-weighted radius')):
        ax.set(xlabel='Time',ylabel=ylabel); ax.grid(alpha=.25)
    axs[0].legend(fontsize=8)
    for ext in ('png','pdf'): fig.savefig(folder/f'01_rollout_history.{ext}',dpi=180)
    plt.close(fig)
    fig,axs=plt.subplots(3,4,figsize=(13,9),layout='constrained')
    for i,ch in enumerate(CHANNELS):
        lim=max(1e-9,*[float(np.abs(fields[n][-1,...,i]).max()) for n in names])
        for j,(name,label) in enumerate(zip(names,labels)):
            ax=axs[i,j]; im=ax.imshow(fields[name][-1,...,i].T,origin='lower',extent=(-2.5,2.5,-2.5,2.5),cmap='RdBu_r',vmin=-lim,vmax=lim)
            ax.set_title(f'{label}: {ch}',fontsize=10); ax.set_xlabel('x'); ax.set_ylabel('y')
        fig.colorbar(im,ax=axs[i,:],shrink=.8)
    for ext in ('png','pdf'): fig.savefig(folder/f'02_final_fields.{ext}',dpi=180)
    plt.close(fig)

def rollout(a,out):
    from rev02h_linearized_operator_v1 import bootstrap, EXPECTED
    bootstrap()
    import jax
    import jax.numpy as jnp
    import rev02_equilibrium as base
    if jax.default_backend()!=a.expected_backend or jax.__version__!='0.9.0' or jax.config.read('jax_enable_x64'): raise RuntimeError('Use cfo-metal313, JAX 0.9.0, requested backend and Float32')
    model,params,info=base.load_model(SimpleNamespace(checkpoint=a.checkpoint or base.DEFAULT_CKPT,step=180))
    if info['parameter_sha256']!=HASH or EXPECTED!=HASH: raise RuntimeError('Frozen checkpoint fingerprint mismatch')
    ops=make_intervals(model,params,a.substeps,jax,jnp)
    config=dict(**info,backend=jax.default_backend(),jax_version=jax.__version__,devices=[str(d) for d in jax.devices()],precision='float32',reference_directory=str(a.references.resolve()),cases=a.cases,eps=a.eps,eta=a.eta,tfinal=a.tfinal,output_dt=a.output_dt,substeps=a.substeps,methods=list(METHODS))
    dump(out/'configuration.json',config); rows=[]; amp=[]; prev={}
    times=timegrid(a.tfinal,a.output_dt)
    for case in a.cases:
        for eps in sorted(a.eps,reverse=True):
            name=tag(case,eps); src=a.references/name/'reference.npz'
            with np.load(src,allow_pickle=False) as z: d={k:z[k] for k in z.files}
            nt=len(times)
            if len(d['time'])<nt or not np.allclose(d['time'][:nt],times,atol=1e-10,rtol=0): raise ValueError(f'Reference times mismatch: {src}')
            eq=d['equilibrium']; b=d['bathymetry']; qp=d['initial_plus']; qm=d['initial_minus']; vi=d['realized_direction']
            if eq.shape!=(64,64,3) or b.shape!=(64,64) or eq.dtype!=np.float32 or b.dtype!=np.float32 or not np.array_equal(eq[...,0],np.float32(a.eta)-b): raise ValueError('Reference shape, dtype or equilibrium mismatch')
            if not np.array_equal((qp.astype(np.float64)-qm.astype(np.float64))/(2*eps),vi): raise ValueError('Realized direction mismatch')
            if not np.array_equal(d['plus'][0],qp) or not np.array_equal(d['minus'][0],qm) or not np.array_equal(d['tangent'][0],vi): raise ValueError('Initial reference mismatch')
            if not np.isfinite(d['tangent'][:nt]).all(): raise ValueError('Nonfinite reference')
            eqj=jnp.asarray(eq[None]); bj=jnp.asarray(b[None,...,None]); ref=d['tangent'][:nt]; x,y=d['x'],d['y']; dx=float(x[1]-x[0]); dy=float(y[1]-y[0])
            folder=out/name; folder.mkdir(); history=[]; timers={}
            plus,timers['fixed_plus']=integrate(ops['fixed_pair'],qp,bj,eqj,times,jax,jnp,True)
            minus,timers['fixed_minus']=integrate(ops['fixed_pair'],qm,bj,eqj,times,jax,jnp,True)
            pair=(plus.astype(np.float64)-minus.astype(np.float64))/(2*eps)
            fields={'reference':ref,'fixed_pair':pair}
            for method in METHODS[1:]: fields[method],timers[method]=integrate(ops[method],vi.astype(np.float32),bj,eqj,times,jax,jnp)
            # Compare each one-sided nonlinear trajectory with a linearized
            # trajectory initialized from its own realized one-sided direction.
            # A second integration is required since Float32 rounding makes
            # the positive and negative displacements slightly asymmetric.
            vp0=(qp.astype(np.float64)-eq)/eps; vm0=(eq.astype(np.float64)-qm)/eps
            tp,timers['tangent_plus']=integrate(ops['tangent_time'],vp0.astype(np.float32),bj,eqj,times,jax,jnp)
            tm,timers['tangent_minus']=integrate(ops['tangent_time'],vm0.astype(np.float32),bj,eqj,times,jax,jnp)
            vp=(plus.astype(np.float64)-eq)/eps; vm=(eq.astype(np.float64)-minus.astype(np.float64))/eps
            rem=dict(plus_one_sided_relative=metrics(vp,tp)['rel_l2'],minus_one_sided_relative=metrics(vm,tm)['rel_l2'],paired_relative=metrics(pair,fields['tangent_time'])['rel_l2'],even_nonlinear_relative=ratio(norm((plus.astype(np.float64)+minus.astype(np.float64))/2-eq),eps*norm(pair)),time_dependent_vs_frozen=metrics(fields['tangent_frozen'],fields['tangent_time'])['rel_l2'])
            for method,arr in fields.items():
                en=energy(arr,eq,dx,dy); rad=radius(arr,eq,x,y)
                for i,t in enumerate(times):
                    history.append(dict(method=method,time=float(t),**metrics(arr[i],ref[i]),energy=float(en[i]),energy_ratio_initial=ratio(float(en[i]),float(en[0])),energy_radius=float(rad[i])))
                if method=='reference': continue
                s=metrics(arr,ref); row=dict(case=case,epsilon=eps,method=method,**s,final_rel_l2=metrics(arr[-1],ref[-1])['rel_l2'],final_cosine=metrics(arr[-1],ref[-1])['cosine'],final_energy_ratio=ratio(float(en[-1]),float(energy(ref,eq,dx,dy)[-1])),final_energy_radius=float(rad[-1]),initial_rel_l2=metrics(arr[0],ref[0])['rel_l2'])
                for j,ch in enumerate(CHANNELS): row[ch+'_rel_l2']=metrics(arr[...,j],ref[...,j])['rel_l2']
                row.update(rem); rows.append(row)
                key=(case,method)
                if key in prev:
                    old_eps,old=prev[key]; amp.append(dict(case=case,method=method,larger_epsilon=old_eps,smaller_epsilon=eps,**metrics(old,arr)))
                prev[key]=(eps,arr)
            np.savez_compressed(folder/'fields.npz',time=times,x=x,y=y,bathymetry=b,equilibrium=eq,realized_direction=vi,initial_plus=qp,initial_minus=qm,nonlinear_plus=plus,nonlinear_minus=minus,tangent_plus=tp,tangent_minus=tm,**fields)
            csvout(folder/'history.csv',history); dump(folder/'summary.json',dict(case=case,epsilon=eps,timing=timers,remainder=rem,metrics=[r for r in rows if r['case']==case and r['epsilon']==eps]))
            csvout(out/'metrics.csv',rows); csvout(out/'amplitude_sensitivity.csv',amp)
            plots(folder,times,fields,eq,x,y,history)
            print(f'{name}: paired remainder={rem["paired_relative"]:.4g}; time/frozen difference={rem["time_dependent_vs_frozen"]:.4g}',flush=True)
    report=dict(status='completed',mode='rollout',backend=config['backend'],checkpoint_sha256=HASH,rows=rows,amplitude_sensitivity=amp,note='Tangent responses use JVP about fixed represented equilibrium. Paired nonlinear state integration follows original RK4; Float32 cancellation matters for small eps. Energy radius is a spatial spread diagnostic, not measured wavefront speed. No retraining.')
    if a.compare:
        prior=json.loads((a.compare/'configuration.json').read_text())
        for k in ('parameter_sha256','jax_version','precision','cases','eps','eta','tfinal','output_dt','substeps','methods'):
            if config[k]!=prior[k]: raise ValueError(f'Backend comparison mismatch: {k}')
        if {config['backend'],prior['backend']}!={'cpu','mps'}: raise ValueError('Need CPU and MPS runs')
        compare=[]
        for case in a.cases:
            for eps in a.eps:
                name=tag(case,eps)
                with np.load(out/name/'fields.npz',allow_pickle=False) as aa,np.load(a.compare/name/'fields.npz',allow_pickle=False) as bb:
                    for k in ('time','x','y','bathymetry','equilibrium','realized_direction','initial_plus','initial_minus','reference'):
                        if not np.array_equal(aa[k],bb[k]): raise ValueError(f'Backend input mismatch: {k}')
                    for k in METHODS:
                        gpu,cpu=(aa[k],bb[k]) if config['backend']=='mps' else (bb[k],aa[k])
                        compare.append(dict(case=case,epsilon=eps,method=k,**metrics(gpu,cpu)))
        csvout(out/'cpu_mps_comparison.csv',compare)
        # A looser paired tolerance reflects subtraction of two nearly equal Float32 states.
        ok=all(r['rel_l2'] is not None and r['rel_l2']<=(.02 if r['method']=='fixed_pair' else .001) for r in compare)
        report['backend_comparison']=dict(preliminary_pass=ok,rows=compare,tangent_threshold=.001,paired_threshold=.02)
    dump(out/'summary.json',report)

def selftest():
    eq=np.zeros((64,64,3),np.float32); eq[...,0]=1.5; v=np.zeros_like(eq); v[...,0]=1
    qp,qm,vi=pair_initial(eq,v,.01); assert metrics(vi,v)['rel_l2']<1e-5
    assert metrics(v,v)['rel_l2']==0 and metrics(v,np.zeros_like(v))['rel_l2'] is None
    assert np.isclose(energy(v[None],eq,5/64,5/64)[0],12.5)
    assert len(timegrid(1,.02))==51
    print('H7 numerical helper tests PASSED')
def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test',action='store_true'); p.add_argument('--mode',choices=('reference','rollout')); p.add_argument('--out',type=Path); p.add_argument('--references',type=Path); p.add_argument('--compare',type=Path); p.add_argument('--dataset',type=Path,default=ROOT/'data/shallow_water_bathy/swe_bathy_64_id.h5'); p.add_argument('--checkpoint',type=Path); p.add_argument('--expected-backend',choices=('cpu','mps'),default='cpu'); p.add_argument('--cases',nargs='+',choices=('flat','gaussian','double_gaussian','rotated_ridge','narrow_gaussian','heldout_id'),default=['gaussian']); p.add_argument('--eps',nargs='+',type=float,default=[.001,.01,.1]); p.add_argument('--eta',type=float,default=1.5); p.add_argument('--tfinal',type=float,default=1.); p.add_argument('--output-dt',type=float,default=.02); p.add_argument('--reference-dt',type=float,default=.005); p.add_argument('--substeps',type=int,default=4); a=p.parse_args()
    if a.self_test: selftest(); return
    if not a.mode or a.out is None or (a.mode=='rollout' and a.references is None): p.error('Require mode, out and references for rollout')
    if any(not np.isfinite(e) or e<=0 for e in a.eps) or len(set(a.eps))!=len(a.eps) or len(set(a.cases))!=len(a.cases) or min(a.tfinal,a.output_dt,a.reference_dt,a.substeps)<=0: p.error('Positive unique numerical settings required')
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    (reference if a.mode=='reference' else rollout)(a,out)
    print(f'H7 {a.mode} completed: {out}',flush=True)
if __name__=='__main__': main()
