#!/usr/bin/env python3
"""REV-02I2: frozen-checkpoint tangent-consistent CFO; no retraining.
Place beside REV-02H/H7/I1 scripts in scripts/pof_revision. cfo-metal313.
All integrations use perturbation coordinates v=q-qeq, float32 JAX;
reference comparisons use float64 host arithmetic. FV is an exact algebraic
port of the validated I1 NumPy method, not a new nonlinear SWE solver.
"""
from __future__ import annotations
import argparse, json, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import rev02h7_tangent_rollout_v1 as h7
import rev02h_linearized_operator_v1 as h
import rev02i1_physical_tangent_v1 as i1

HASH=h7.HASH
METHODS=('original','fixed','fv_linear','tc_cfo')
DX=5/64

def fv_rhs(v,h0,jnp,dx=DX,dy=DX):
    """Unbatched (nx,ny,3), cellwise h0. I1 FV flux and extrapolation."""
    out=jnp.zeros_like(v)
    for axis,d in enumerate((dx,dy)):
        a=jnp.moveaxis(v,axis,0)
        s=jnp.concatenate((jnp.zeros_like(a[:1]),.5*(a[2:]-a[:-2]),jnp.zeros_like(a[-1:])),axis=0)
        l=jnp.concatenate((a[:1],a[:-1]+.5*s[:-1],a[-1:]),axis=0)
        r=jnp.concatenate((a[:1],a[1:]-.5*s[1:],a[-1:]),axis=0)
        c=jnp.moveaxis(jnp.sqrt(h0),axis,0)
        cf=jnp.concatenate((c[:1],jnp.maximum(c[:-1],c[1:]),c[-1:]),axis=0)
        avg=.5*(l+r); zero=jnp.zeros_like(avg[...,0])
        acoustic=jnp.stack((avg[...,axis+1],avg[...,0] if axis==0 else zero,avg[...,0] if axis==1 else zero),axis=-1)
        da=jnp.moveaxis((acoustic[1:]-acoustic[:-1])/d,0,axis)
        da=jnp.stack((da[...,0],da[...,1]*h0 if axis==0 else da[...,1],da[...,2]*h0 if axis==1 else da[...,2]),axis=-1)
        diff=-.5*cf[...,None]*(r-l)
        dd=jnp.moveaxis((diff[1:]-diff[:-1])/d,0,axis)
        out=out-da-dd
    return out

def build(model,params,jax,jnp,substeps):
    def raw(q,t,b):
        return model.apply({'params':params},q[None],jnp.full((1,),t,dtype=jnp.float32),b[None,...,None])[0]
    def original(v,t,b,eq): return raw(eq+v,t,b)
    def fixed(v,t,b,eq): return raw(eq+v,t,b)-raw(eq,t,b)
    def fv(v,t,b,eq): return fv_rhs(v,eq[...,0],jnp)
    def tc(v,t,b,eq):
        n0,jv=jax.jvp(lambda q:raw(q,t,b),(eq,),(v,))
        return fv(v,t,b,eq)+(raw(eq+v,t,b)-n0-jv)
    def make_interval(rhs):
        @jax.jit
        def step(v,t,dt,b,eq):
            dt=dt/substeps
            def body(i,z):
                ti=t+i*dt
                k1=rhs(z,ti,b,eq); k2=rhs(z+.5*dt*k1,ti+.5*dt,b,eq)
                k3=rhs(z+.5*dt*k2,ti+.5*dt,b,eq); k4=rhs(z+dt*k3,ti+dt,b,eq)
                return z+dt/6*(k1+2*k2+2*k3+k4)
            return jax.lax.fori_loop(0,substeps,body,v)
        return step
    fields=dict(zip(METHODS,(original,fixed,fv,tc)))
    return fields,{k:make_interval(f) for k,f in fields.items()}

def host(x,jax): return np.asarray(jax.device_get(x)).copy()
def rel(x,y): return h7.metrics(x,y)['rel_l2']
def maxabs(x): return float(np.max(np.abs(x)))

def integrate(step,v0,b,eq,times,jax,jnp):
    v=jnp.asarray(v0,dtype=jnp.float32); states=[host(v,jax)]; secs=[]
    for t,tn in zip(times[:-1],times[1:]):
        tic=time.perf_counter(); v=step(v,jnp.float32(t),jnp.float32(tn-t),b,eq)
        a=host(v,jax); secs.append(time.perf_counter()-tic)
        if not np.isfinite(a).all() or maxabs(a)>100 or np.min(a[...,0]+host(eq,jax)[...,0])<=0:
            raise RuntimeError(f'Invalid fully-wet state at t={tn:g}; no clipping applied')
        states.append(a)
    return np.stack(states),dict(first_interval_seconds=secs[0],median_warm_interval_seconds=float(np.median(secs[1:])) if len(secs)>1 else None,total_interval_seconds=float(sum(secs)))

def load_ref(a,case,eps,times):
    path=a.references/h7.tag(case,eps)/'reference.npz'
    with np.load(path,allow_pickle=False) as z: d={k:z[k] for k in z.files}
    nt=len(times); b=d['bathymetry']; eq=d['equilibrium']; qp=d['initial_plus']; qm=d['initial_minus']
    if eq.shape!=(64,64,3) or b.shape!=(64,64) or eq.dtype!=np.float32 or b.dtype!=np.float32 or not np.array_equal(eq[...,0],np.float32(a.eta)-b) or np.any(eq[...,1:]!=0): raise ValueError(f'Equilibrium mismatch: {path}')
    x=-2.5+(np.arange(64)+.5)*DX
    if not np.allclose(d['x'],x,atol=1e-12,rtol=0) or not np.array_equal(d['x'],d['y']): raise ValueError('Grid mismatch')
    if len(d['time'])<nt or not np.allclose(d['time'][:nt],times,atol=1e-10,rtol=0): raise ValueError('Time mismatch')
    for k in ('plus','minus','zero','tangent'):
        d[k]=d[k][:nt].astype(np.float64)
        if d[k].shape!=(nt,64,64,3) or not np.isfinite(d[k]).all(): raise ValueError(f'Invalid {k}')
    if not np.array_equal(d['plus'][0],qp) or not np.array_equal(d['minus'][0],qm) or not np.array_equal(d['zero'][0],eq) or not np.array_equal(d['tangent'][0],d['realized_direction']): raise ValueError('Reference initial mismatch')
    if not np.array_equal((qp.astype(np.float64)-qm.astype(np.float64))/(2*eps),d['realized_direction']): raise ValueError('Perturbation mismatch')
    return d

def fv_check(jax,jnp):
    rng=np.random.default_rng(4102); rows=[]
    for n in (16,64,128):
        x=-2.5+(np.arange(n)+.5)*5/n; X,Y=np.meshgrid(x,x,indexing='ij')
        for case,b in [('flat',np.zeros_like(X)),('gaussian',.2*np.exp(-.5*((X-.35)**2+(Y+.2)**2)/.45**2))]:
            h0=(1.5-b).astype(np.float32); op=i1.Operator(h0,5/n,5/n,'fv_linear')
            fn=jax.jit(lambda v,hh:fv_rhs(v,hh,jnp,5/n,5/n))
            v=rng.normal(size=(n,n,3)).astype(np.float32); w=rng.normal(size=v.shape).astype(np.float32)
            for name,d in [('random',v),('gaussian',np.stack((np.exp(-((X+.75)**2+(Y-.3)**2)/.18),np.zeros_like(X),np.zeros_like(X)),axis=-1).astype(np.float32)),('constant_h',np.broadcast_to(np.array([1,0,0],np.float32),v.shape).copy()),('zero',np.zeros_like(v))]:
                got=host(fn(jnp.asarray(d),jnp.asarray(h0)),jax); ref=op.rhs(d.astype(np.float64)); err=rel(got,ref)
                rows.append(dict(n=n,terrain=case,direction=name,relative_l2=err,max_abs_difference=maxabs(got-ref),pass_check=bool(err<2e-4 if err is not None else maxabs(got)<1e-6)))
            lin=host(fn(jnp.asarray(v+w),jnp.asarray(h0)),jax)-host(fn(jnp.asarray(v),jnp.asarray(h0)),jax)-host(fn(jnp.asarray(w),jnp.asarray(h0)),jax)
            rows.append(dict(n=n,terrain=case,direction='linearity',relative_l2=h7.norm(lin)/h7.norm(op.rhs((v+w).astype(np.float64))),max_abs_difference=maxabs(lin),pass_check=bool(h7.norm(lin)/h7.norm(op.rhs((v+w).astype(np.float64)))<2e-5)))
    return rows

def audit(a,out,fields,jax,jnp):
    rows=[]; arrays=[]
    for case in a.cases:
        d=load_ref(a,case,a.eps[0],np.array([0.])); eq=jnp.asarray(d['equilibrium']); b=jnp.asarray(d['bathymetry']); zero=jnp.zeros_like(eq)
        bank=h.direction_bank(d['x'],d['y'],'full')
        # Same direction bank as H; full set optionally by --full-audit.
        keys=list(bank) if a.full_audit else ['gaussian_h','gaussian_hu','gaussian_hv','fourier_h_x_k1','fourier_hu_y_k2','constant_h']
        @jax.jit
        def both(v,t,b,eq):
            z=jnp.zeros_like(v)
            f=lambda u:fields['tc_cfo'](u,t,b,eq)
            return jax.jvp(f,(z,),(v,)),fields['fv_linear'](v,t,b,eq)
        zero_fn=jax.jit(fields['tc_cfo'])
        for t in (0.,.5,1.,20.,50.):
            y=host(zero_fn(zero,jnp.float32(t),b,eq),jax); err=maxabs(y)
            rows.append(dict(case=case,time=t,direction='zero_state',relative_l2=None,max_abs_difference=err,pass_check=bool(err<=1e-7)))
        for t in a.audit_times:
            for name in keys:
                v=jnp.asarray(bank[name][0]); (f0,jv),fv=both(v,jnp.float32(t),b,eq)
                jv,fv,f0=host(jv,jax),host(fv,jax),host(f0,jax); err=rel(jv,fv)
                ok=err<2e-4 if err is not None else maxabs(jv-fv)<1e-6
                rows.append(dict(case=case,time=t,direction=name,relative_l2=err,max_abs_difference=maxabs(jv-fv),zero_forcing=maxabs(f0),pass_check=bool(ok and maxabs(f0)<=1e-7)))
                arrays.append((jv,fv))
    h7.csvout(out/'tangent_checks.csv',rows)
    if arrays: np.savez_compressed(out/'tangent_checks.npz',jvp=np.stack([x[0] for x in arrays]),fv=np.stack([x[1] for x in arrays]))
    h7.dump(out/'summary.json',dict(status='completed',pass_check=all(r['pass_check'] for r in rows),rows=rows))
    if not all(r['pass_check'] for r in rows): raise RuntimeError('Tangent audit failed; inspect CSV before rollout')

def plot_case(folder,times,fields,refp,refm,refpair,eq,x,y):
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for method,(p,m,pair) in fields.items():
        ax[0].plot(times,[rel(z,r) for z,r in zip(pair,refpair)],label=method)
        ax[1].plot(times,[rel(z,r) for z,r in zip(p,refp)],label=method)
        ax[2].plot(times,[rel(z,r) for z,r in zip(m,refm)],label=method)
    for a,label in zip(ax,('Paired response relative L2','Positive response relative L2','Negative response relative L2')): a.set(xlabel='Time',ylabel=label); a.grid(alpha=.25)
    ax[0].legend(fontsize=8); fig.savefig(folder/'01_error_history.png',dpi=180); plt.close(fig)
    fig,ax=plt.subplots(1,2,figsize=(9,4),layout='constrained')
    for method,pair in [('PyClaw',refpair)]+[(k,v[2]) for k,v in fields.items()]:
        e=h7.energy(pair,eq,DX,DX); ax[0].plot(times,e/e[0],label=method); ax[1].plot(times,h7.radius(pair,eq,x,y),label=method)
    for a,label in zip(ax,('Energy / initial energy','Energy-weighted radius')): a.set(xlabel='Time',ylabel=label); a.grid(alpha=.25)
    ax[0].legend(fontsize=8); fig.savefig(folder/'02_energy_radius.png',dpi=180); plt.close(fig)
    vals={'PyClaw':refpair,**{k:v[2] for k,v in fields.items()}}
    fig,axs=plt.subplots(3,len(vals),figsize=(3*len(vals),9),layout='constrained',squeeze=False)
    for i,ch in enumerate(h7.CHANNELS):
        lim=max(1e-10,*[maxabs(v[-1,...,i]) for v in vals.values()])
        for j,(name,v) in enumerate(vals.items()):
            im=axs[i,j].imshow(v[-1,...,i].T,origin='lower',extent=(-2.5,2.5,-2.5,2.5),cmap='RdBu_r',vmin=-lim,vmax=lim); axs[i,j].set_title(f'{name}: {ch}',fontsize=9)
        fig.colorbar(im,ax=axs[i,:],shrink=.8)
    fig.savefig(folder/'03_final_paired_fields.png',dpi=180); plt.close(fig)

def rollout(a,out,steps,jax,jnp):
    times=h7.timegrid(a.tfinal,a.output_dt); rows=[]; ablation=[]
    for case in a.cases:
        for eps in a.eps:
            d=load_ref(a,case,eps,times); eq=d['equilibrium']; b=d['bathymetry']; eqj=jnp.asarray(eq); bj=jnp.asarray(b)
            if np.sqrt(eq[...,0]).max()*a.output_dt/a.substeps*2/DX>.8: raise ValueError('FV CFL diagnostic exceeds 0.8; increase substeps')
            vp=(d['initial_plus'].astype(np.float64)-eq).astype(np.float32); vm=(d['initial_minus'].astype(np.float64)-eq).astype(np.float32)
            # Both signed one-sided responses subtract the unperturbed numerical reference.
            rp=(d['plus']-d['zero'])/eps; rm=(d['minus']-d['zero'])/eps; rr=d['tangent']
            fields={}; timers={}; hist=[]; folder=out/h7.tag(case,eps); folder.mkdir()
            for method in a.methods:
                p,pt=integrate(steps[method],vp,bj,eqj,times,jax,jnp); m,mt=integrate(steps[method],vm,bj,eqj,times,jax,jnp)
                p=p.astype(np.float64)/eps; m=m.astype(np.float64)/eps; pair=(p-m)/2; fields[method]=(p,m,pair); timers[method]={'plus':pt,'minus':mt}
                for response,arr,ref in [('positive',p,rp),('negative',m,rm),('paired',pair,rr),('even',(p+m)/2,(rp+rm)/2)]:
                    en=h7.energy(arr,eq,DX,DX); ren=h7.energy(ref,eq,DX,DX)
                    row=dict(case=case,epsilon=eps,method=method,response=response,**h7.metrics(arr,ref),final_rel_l2=rel(arr[-1],ref[-1]),final_cosine=h7.metrics(arr[-1],ref[-1])['cosine'],initial_rel_l2=rel(arr[0],ref[0]),error_over_paired_reference=h7.norm(arr-ref)/h7.norm(rr),final_energy_ratio_to_reference=h7.ratio(float(en[-1]),float(ren[-1])),final_energy_radius=float(h7.radius(arr,eq,d['x'],d['y'])[-1]),median_warm_plus_seconds=pt['median_warm_interval_seconds'],median_warm_minus_seconds=mt['median_warm_interval_seconds'])
                    for i,ch in enumerate(h7.CHANNELS): row[ch+'_rel_l2']=rel(arr[...,i],ref[...,i])
                    rows.append(row)
                    for i,t in enumerate(times): hist.append(dict(method=method,response=response,time=float(t),relative_l2=rel(arr[i],ref[i]),error_over_paired_reference=h7.norm(arr[i]-ref[i])/max(h7.norm(rr[i]),1e-30),energy=float(en[i])))
                print(f'{case} eps={eps:g} {method}: paired={rel(pair,rr):.6g} positive={rel(p,rp):.6g} negative={rel(m,rm):.6g}',flush=True)
            if 'fv_linear' in fields and 'tc_cfo' in fields:
                for k,ref,i in [('positive',rp,0),('negative',rm,1),('paired',rr,2)]:
                    fv,tc=fields['fv_linear'][i],fields['tc_cfo'][i]; ef,et=rel(fv,ref),rel(tc,ref)
                    ablation.append(dict(case=case,epsilon=eps,response=k,fv_error=ef,tc_error=et,tc_minus_fv_error=et-ef,tc_vs_fv_relative=rel(tc,fv)))
            save=dict(time=times,x=d['x'],y=d['y'],bathymetry=b,equilibrium=eq,initial_plus=d['initial_plus'],initial_minus=d['initial_minus'],reference_positive=rp,reference_negative=rm,reference_paired=rr)
            for k,(p,m,pair) in fields.items(): save.update({k+'_positive':p,k+'_negative':m,k+'_paired':pair})
            np.savez_compressed(folder/'fields.npz',**save); h7.csvout(folder/'history.csv',hist); h7.dump(folder/'timing.json',timers)
            if not a.no_plots: plot_case(folder,times,fields,rp,rm,rr,eq,d['x'],d['y'])
            h7.csvout(out/'metrics.csv',rows); h7.csvout(out/'remainder_ablation.csv',ablation)
    report=dict(status='completed',rows=rows,ablation=ablation,note='v-coordinate integration avoids repeated subtraction of stored full states. Original/fixed comparisons here use this same coordinate convention, not bitwise H7 full-state integration. Even response uses error normalized by paired reference as robust metric.')
    if a.compare:
        cfg=json.loads((out/'configuration.json').read_text()); prev=json.loads((a.compare/'configuration.json').read_text())
        for k in ('checkpoint_sha256','jax_version','methods','cases','eps','eta','tfinal','output_dt','substeps'):
            if cfg[k]!=prev[k]: raise ValueError(f'Backend mismatch: {k}')
        if {cfg['backend'],prev['backend']}!={'cpu','mps'}: raise ValueError('Expected CPU and MPS runs')
        checks=[]
        for case in a.cases:
            for eps in a.eps:
                tag=h7.tag(case,eps)
                with np.load(out/tag/'fields.npz') as aa,np.load(a.compare/tag/'fields.npz') as bb:
                    for k in ('time','bathymetry','equilibrium','initial_plus','initial_minus','reference_positive','reference_negative','reference_paired'):
                        if not np.array_equal(aa[k],bb[k]): raise ValueError(f'Backend input mismatch: {k}')
                    for method in a.methods:
                        for sign in ('positive','negative','paired'):
                            k=method+'_'+sign; cpu,gpu=(bb[k],aa[k]) if cfg['backend']=='mps' else (aa[k],bb[k]); e=rel(gpu,cpu)
                            threshold=2e-4 if method=='fv_linear' else .02
                            checks.append(dict(case=case,epsilon=eps,method=method,response=sign,relative_l2=e,threshold=threshold,pass_check=bool(e is not None and e<=threshold)))
        h7.csvout(out/'cpu_mps_comparison.csv',checks); report['backend_comparison_pass']=all(x['pass_check'] for x in checks)
    h7.dump(out/'summary.json',report)
    if report.get('backend_comparison_pass') is False: raise RuntimeError('Backend check failed; inspect CSV')

def equilibrium(a,out,steps,jax,jnp):
    times=h7.timegrid(a.tfinal,a.output_dt); rows=[]
    for case in a.cases:
        d=load_ref(a,case,a.eps[0],np.array([0.])); eq=d['equilibrium']; b=d['bathymetry']
        if np.sqrt(eq[...,0]).max()*a.output_dt/a.substeps*2/DX>.8: raise ValueError('FV CFL diagnostic exceeds 0.8')
        arr,timing=integrate(steps['tc_cfo'],np.zeros_like(eq),jnp.asarray(b),jnp.asarray(eq),times,jax,jnp)
        row=dict(case=case,tfinal=a.tfinal,bitwise_zero=bool(np.all(arr==0)),max_deviation=maxabs(arr),minimum_depth=float(np.min(arr[...,0]+eq[...,0])),**timing); rows.append(row)
        h7.csvout(out/'equilibrium_metrics.csv',rows); np.savez_compressed(out/(case+'_equilibrium.npz'),time=times,perturbation=arr,equilibrium=eq,bathymetry=b)
    h7.dump(out/'summary.json',dict(status='completed',rows=rows,pass_check=all(r['max_deviation']<=1e-7 for r in rows)))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--mode',choices=('fv-check','audit','rollout','equilibrium'),required=True); p.add_argument('--out',required=True,type=Path); p.add_argument('--references',type=Path); p.add_argument('--checkpoint',type=Path); p.add_argument('--expected-backend',choices=('cpu','mps'),default='cpu'); p.add_argument('--cases',nargs='+',choices=('flat','gaussian'),default=['gaussian']); p.add_argument('--eps',nargs='+',type=float,default=[.01]); p.add_argument('--eta',type=float,default=1.5); p.add_argument('--tfinal',type=float,default=1.); p.add_argument('--output-dt',type=float,default=.02); p.add_argument('--substeps',type=int,default=4); p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS)); p.add_argument('--audit-times',nargs='+',type=float,default=[0.,.5,1.]); p.add_argument('--full-audit',action='store_true'); p.add_argument('--no-plots',action='store_true'); p.add_argument('--compare',type=Path); a=p.parse_args()
    if a.mode!='fv-check' and a.references is None: p.error('--references required')
    if min(a.eps)<=0 or min(a.tfinal,a.output_dt,a.substeps)<=0 or len(set(a.methods))!=len(a.methods): p.error('Positive numerical settings and unique methods required')
    h.bootstrap(); import jax; import jax.numpy as jnp
    if jax.default_backend()!=a.expected_backend or jax.__version__!='0.9.0' or jax.config.read('jax_enable_x64'): raise RuntimeError('Use cfo-metal313 JAX 0.9.0 float32 and requested backend')
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    cfg=dict(backend=jax.default_backend(),jax_version=jax.__version__,devices=[str(x) for x in jax.devices()],precision='float32',cases=a.cases,eps=a.eps,eta=a.eta,tfinal=a.tfinal,output_dt=a.output_dt,substeps=a.substeps,methods=a.methods,checkpoint_sha256=None)
    if a.mode=='fv-check':
        rows=fv_check(jax,jnp); h7.csvout(out/'fv_port_checks.csv',rows); h7.dump(out/'configuration.json',cfg); h7.dump(out/'summary.json',dict(status='completed',pass_check=all(r['pass_check'] for r in rows),rows=rows)); print('FV port checks:',all(r['pass_check'] for r in rows));
        if not all(r['pass_check'] for r in rows): raise RuntimeError('FV port check failed')
        return
    import rev02_equilibrium as base
    model,params,info=base.load_model(SimpleNamespace(checkpoint=a.checkpoint or base.DEFAULT_CKPT,step=180))
    if info['parameter_sha256']!=HASH: raise RuntimeError('Checkpoint fingerprint mismatch')
    cfg.update(checkpoint_sha256=HASH,model_info=info); h7.dump(out/'configuration.json',cfg)
    fields,steps=build(model,params,jax,jnp,a.substeps)
    if a.mode=='audit': audit(a,out,fields,jax,jnp)
    elif a.mode=='rollout': rollout(a,out,steps,jax,jnp)
    else: equilibrium(a,out,steps,jax,jnp)
    print(f'I2 {a.mode} completed: {out}',flush=True)

if __name__=='__main__': main()
