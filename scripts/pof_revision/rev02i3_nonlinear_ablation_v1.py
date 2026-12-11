#!/usr/bin/env python3
"""REV02I3A/B: calibration of frozen TC-CFO versus nonlinear physical baseline.
Reference mode uses swegen; other modes use cfo-metal313. No training or checkpoint writes.
Place beside I2 and H7 scripts. Calibration and validation case lists are fixed.
"""
from __future__ import annotations
import argparse, json, hashlib, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import rev02h7_tangent_rollout_v1 as h7

LAMBDAS=(0.,.1,.2,.25,.5,1.)
CAL=[(c,e) for c in ('flat','gaussian') for e in (.01,.1)]
# Different spatial shapes, channels, terrain and amplitudes from calibration.
HOLD={'gaussian_shifted':('gaussian','shifted'), 'flat_momentum':('flat','momentum'),
      'rotated_mixed':('rotated_ridge','mixed'), 'narrow_shifted':('narrow_gaussian','shifted')}
VAL=[(c,e) for c in HOLD for e in (.03,.15,.3)]
DX=5/64

def label(lam): return 'fv_linear' if lam==0 else f'lambda_{lam:g}'
def config_digest(obj): return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def direction(x,y,shape):
    X,Y=np.meshgrid(x,y,indexing='ij'); v=np.zeros((*X.shape,3),np.float32)
    p=np.exp(-.5*(((X-.50)/.40)**2+((Y+.45)/.26)**2)); p/=p.max()
    if shape=='shifted': v[...,0]=p
    elif shape=='momentum': v[...,1]=p
    elif shape=='mixed':
        v[...,0]=p; v[...,1]=.6*p; v[...,2]=-.4*p
    else: raise ValueError(shape)
    return v

def reference(a,out):
    from rev02f_pyclaw_reference import run,terrains
    x=-2.5+(np.arange(64)+.5)*DX; y=x.copy(); beds=terrains(x,y,np.zeros((64,64),np.float32))
    fine=h7.timegrid(1.,.005); ts=h7.timegrid(1.,.02); rows=[]
    for case,(terrain,shape) in HOLD.items():
        b=beds[terrain]; v=direction(x,y,shape); eq=np.zeros_like(v); eq[...,0]=np.float32(1.5)-b
        z,_,sz,_=run(b,eq,fine); z=z[::4].copy()
        for eps in (.03,.15,.3):
            qp,qm,vi=h7.pair_initial(eq,v,eps)
            p,_,sp,_=run(b,qp,fine); m,_,sm,_=run(b,qm,fine); p=p[::4].copy(); m=m[::4].copy(); tangent=(p-m)/(2*eps)
            f=out/h7.tag(case,eps); f.mkdir()
            np.savez_compressed(f/'reference.npz',time=ts,x=x,y=y,bathymetry=b,equilibrium=eq,direction=v,initial_plus=qp,initial_minus=qm,realized_direction=vi,plus=p,minus=m,zero=z,tangent=tangent)
            row=dict(case=case,terrain=terrain,direction=shape,epsilon=eps,min_depth=float(min(p[...,0].min(),m[...,0].min())),zero_drift=float(np.abs(z-eq).max()),plus_seconds=sp,minus_seconds=sm,zero_seconds=sz)
            rows.append(row); h7.dump(f/'summary.json',row); h7.csvout(out/'reference_metrics.csv',rows); print(case,eps,row['min_depth'],flush=True)
    h7.dump(out/'summary.json',dict(status='completed',split='holdout',cases=rows,output_dt=.02,reference_dt=.005,eta=1.5))


def nonlinear_rhs(v,h0,xp,dx=DX,dy=DX):
    """Conservative nonlinear flux difference. Linear reconstruction of cell
    nonlinear fluxes; extrapolated boundary face values. No positivity limiter.
    The existing FV tangent supplies the linear dissipation. Q(0)=DQ(0)=0.
    Returns NaN for nonpositive depth rather than clipping."""
    z,mx,my=v[...,0],v[...,1],v[...,2]; h=h0+z
    safe=xp.where(h>0,h,xp.nan); p=.5*z*z; zz=xp.zeros_like(z)
    fx=xp.stack((zz,mx*mx/safe+p,mx*my/safe),axis=-1)
    fy=xp.stack((zz,mx*my/safe,my*my/safe+p),axis=-1)
    out=xp.zeros_like(v)
    for axis,(f,d) in enumerate(((fx,dx),(fy,dy))):
        a=xp.moveaxis(f,axis,0)
        s=xp.concatenate((xp.zeros_like(a[:1]),.5*(a[2:]-a[:-2]),xp.zeros_like(a[-1:])),axis=0)
        mid=.5*(a[:-1]+.5*s[:-1]+a[1:]-.5*s[1:])
        face=xp.concatenate((a[:1],mid,a[-1:]),axis=0)
        out=out-xp.moveaxis((face[1:]-face[:-1])/d,0,axis)
    return out


def build(model,params,jax,jnp,substeps,i2):
    def raw(q,t,b): return model.apply({'params':params},q[None],jnp.full((1,),t,dtype=jnp.float32),b[None,...,None])[0]
    def lin(v,t,b,eq,lam): return i2.fv_rhs(v,eq[...,0],jnp)
    def physical(v,t,b,eq,lam): return lin(v,t,b,eq,lam)+nonlinear_rhs(v,eq[...,0],jnp)
    def calibrated(v,t,b,eq,lam):
        n0,jv=jax.jvp(lambda q:raw(q,t,b),(eq,),(v,))
        return lin(v,t,b,eq,lam)+lam*(raw(eq+v,t,b)-n0-jv)
    def stepper(rhs):
        @jax.jit
        def interval(v,t,dt,b,eq,lam):
            dt=dt/substeps
            def body(i,z):
                ti=t+i*dt
                k1=rhs(z,ti,b,eq,lam); k2=rhs(z+.5*dt*k1,ti+.5*dt,b,eq,lam)
                k3=rhs(z+.5*dt*k2,ti+.5*dt,b,eq,lam); k4=rhs(z+dt*k3,ti+dt,b,eq,lam)
                return z+dt/6*(k1+2*k2+2*k3+k4)
            return jax.lax.fori_loop(0,substeps,body,v)
        return interval
    return {k:stepper(f) for k,f in [('fv_linear',lin),('fv_nonlinear',physical),('calibrated',calibrated)]}


def self_test(jax,jnp,i2,out):
    n=64; x=-2.5+(np.arange(n)+.5)*DX; X,Y=np.meshgrid(x,x,indexing='ij'); h0=(1.5-.2*np.exp(-((X-.35)**2+(Y+.2)**2)/(.405))).astype(np.float32)
    rng=np.random.default_rng(38); v=(.03*rng.normal(size=(n,n,3))).astype(np.float32)
    z=jnp.zeros_like(jnp.asarray(v)); hh=jnp.asarray(h0); vv=jnp.asarray(v)
    fun=jax.jit(lambda u:nonlinear_rhs(u,hh,jnp)); q=np.asarray(fun(vv)); qnp=nonlinear_rhs(v.astype(np.float64),h0.astype(np.float64),np)
    _,jv=jax.jvp(fun,(z,),(vv,)); a=np.asarray(fun(z)); const=np.zeros_like(v); const[...,0]=.1
    # Flux divergence telescopes to the two outer faces for each dimension.
    d=v.astype(np.float64); zz,mx,my=np.moveaxis(d,-1,0); h=h0+zz
    fx=np.stack((0*zz,mx*mx/h+.5*zz*zz,mx*my/h),-1); fy=np.stack((0*zz,mx*my/h,my*my/h+.5*zz*zz),-1)
    boundary=DX*((fx[-1]-fx[0]).sum(0)+(fy[:,-1]-fy[:,0]).sum(0))
    residual=qnp.sum(axis=(0,1))*DX**2+boundary
    # Interior manufactured smooth field, depth only: Qx=-z*z_x, Qy=-z*z_y.
    errs=[]
    for n in (32,64,128):
        dx=5/n; x=-2.5+(np.arange(n)+.5)*dx; X,Y=np.meshgrid(x,x,indexing='ij'); k=2*np.pi/5
        zz=.1*np.sin(k*X)*np.cos(k*Y); u=np.stack((zz,0*zz,0*zz),-1); exact=np.stack((0*zz,-zz*.1*k*np.cos(k*X)*np.cos(k*Y),zz*.1*k*np.sin(k*X)*np.sin(k*Y)),-1)
        got=nonlinear_rhs(u,np.full_like(zz,1.5),np,dx,dx); errs.append(h7.metrics(got[2:-2,2:-2],exact[2:-2,2:-2])['rel_l2'])
    port=h7.metrics(q,qnp)['rel_l2']; orders=[float(np.log2(errs[i]/errs[i+1])) for i in range(2)]
    checks=dict(port_relative=port,zero_max=float(abs(a).max()),zero_jvp_max=float(abs(np.asarray(jv)).max()),constant_depth_max=float(abs(np.asarray(fun(jnp.asarray(const)))).max()),mass_channel_max=float(abs(q[...,0]).max()),flux_balance_max=float(abs(residual).max()),manufactured_errors=errs,observed_orders=orders)
    passed=bool(port<2e-5 and max(checks[k] for k in ('zero_max','zero_jvp_max','constant_depth_max','mass_channel_max'))<1e-7 and checks['flux_balance_max']<1e-10 and min(orders)>1.7)
    h7.dump(out/'summary.json',dict(pass_check=passed,**checks)); print(json.dumps(checks,indent=2),flush=True)
    if not passed: raise RuntimeError('Nonlinear physical operator self-test failed')


def get_metrics(case,eps,method,p,m,rp,rm,rr,eq,timers):
    rows=[]
    for sign,y,ref in [('positive',p,rp),('negative',m,rm),('paired',(p-m)/2,rr),('even',(p+m)/2,(rp+rm)/2)]:
        row=dict(case=case,epsilon=eps,method=method,response=sign,**h7.metrics(y,ref),final_rel_l2=h7.metrics(y[-1],ref[-1])['rel_l2'],error_over_paired_reference=h7.norm(y-ref)/h7.norm(rr),minimum_depth=float(min((eq[...,0]+eps*p[...,0]).min(),(eq[...,0]+eps*m[...,0]).min())),median_warm_plus_seconds=timers[0]['median_warm_interval_seconds'],median_warm_minus_seconds=timers[1]['median_warm_interval_seconds'])
        for i,c in enumerate(h7.CHANNELS): row[c+'_rel_l2']=h7.metrics(y[...,i],ref[...,i])['rel_l2']
        rows.append(row)
    return rows


def plot(out,rows,methods):
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained'); eps=sorted({r['epsilon'] for r in rows})
    for method in methods:
        for ax,signs,key in [(axs[0],('positive','negative'),'rel_l2'),(axs[1],('even',),'error_over_paired_reference')]:
            values=[]
            for e in eps:
                vals=[r[key] for r in rows if r['method']==method and r['epsilon']==e and r['response'] in signs and r[key] is not None]; values.append(100*np.mean(vals) if vals else np.nan)
            ax.plot(eps,values,'o-',label=method)
    for ax,title in zip(axs,('Mean signed-trajectory error','Even-response error / paired reference')):
        ax.set(xlabel='Perturbation amplitude',ylabel='Relative error (%)',title=title,xscale='log'); ax.grid(alpha=.3); ax.legend(fontsize=8)
    for ext in ('png','pdf'): fig.savefig(out/f'nonlinear_ablation.{ext}',dpi=180)
    plt.close(fig)


def rollout(a,out,jax,jnp,i2):
    import rev02_equilibrium as base
    model,params,info=base.load_model(SimpleNamespace(checkpoint=a.checkpoint or base.DEFAULT_CKPT,step=180))
    if info['parameter_sha256']!=h7.HASH: raise RuntimeError('Checkpoint fingerprint mismatch')
    ts=h7.timegrid(.1 if a.mode=='smoke' else 1.,.02)
    cases=CAL if a.mode=='calibrate' else VAL if a.mode=='validate' else [('gaussian',.01)]
    lambdas=list(LAMBDAS) if a.mode=='calibrate' else [0.,.2,1.] if a.mode=='smoke' else None
    if a.mode=='validate':
        prior=json.loads(a.selection.read_text()); payload=prior['protocol']; selected=float(prior['selected_lambda'])
        if prior['protocol_digest']!=config_digest(payload) or payload!=protocol(a.substeps) or selected not in LAMBDAS: raise ValueError('Calibration protocol mismatch')
        if prior.get('status')!='completed': raise ValueError('Calibration not completed')
        lambdas=sorted(set([0.,selected,1.]))
    methods=[label(l) for l in lambdas]+['fv_nonlinear']; cfg=dict(mode=a.mode,backend=jax.default_backend(),jax_version=jax.__version__,checkpoint_sha256=h7.HASH,protocol=protocol(a.substeps),cases=cases,methods=methods,source=str(a.references.resolve()),tfinal=float(ts[-1]),output_dt=.02)
    h7.dump(out/'configuration.json',cfg)
    steps=build(model,params,jax,jnp,a.substeps,i2); rows=[]; failed=[]
    for case,eps in cases:
        d=i2.load_ref(SimpleNamespace(references=a.references,eta=1.5),case,eps,ts); eq=d['equilibrium']; b=d['bathymetry']; ej=jnp.asarray(eq); bj=jnp.asarray(b)
        if a.mode=='validate' and not np.array_equal(d['direction'],direction(d['x'],d['y'],HOLD[case][1])): raise ValueError(f'Held-out direction mismatch: {case}')
        vp=(d['initial_plus'].astype(np.float64)-eq).astype(np.float32); vm=(d['initial_minus'].astype(np.float64)-eq).astype(np.float32)
        rp=(d['plus']-d['zero'])/eps; rm=(d['minus']-d['zero'])/eps; rr=d['tangent']; f=out/h7.tag(case,eps); f.mkdir()
        save=dict(time=ts,bathymetry=b,equilibrium=eq,x=d['x'],y=d['y'],initial_plus=d['initial_plus'],initial_minus=d['initial_minus'],reference_positive=rp,reference_negative=rm,reference_paired=rr)
        for method in methods:
            lam=0. if method in ('fv_linear','fv_nonlinear') else float(method.split('_')[1]); fn=steps[method if method in ('fv_linear','fv_nonlinear') else 'calibrated']
            step=lambda v,t,dt,b,eq:fn(v,t,dt,b,eq,jnp.float32(lam))
            try:
                p,pt=i2.integrate(step,vp,bj,ej,ts,jax,jnp); m,mt=i2.integrate(step,vm,bj,ej,ts,jax,jnp)
            except RuntimeError as exc:
                failed.append(dict(case=case,epsilon=eps,method=method,error=str(exc))); print('FAILED',failed[-1],flush=True); continue
            p=p.astype(np.float64)/eps; m=m.astype(np.float64)/eps
            rows.extend(get_metrics(case,eps,method,p,m,rp,rm,rr,eq,(pt,mt)))
            save.update({method+'_positive':p.astype(np.float32),method+'_negative':m.astype(np.float32)})
            print(f'{case} {eps:g} {method}: plus={h7.metrics(p,rp)["rel_l2"]:.5g} minus={h7.metrics(m,rm)["rel_l2"]:.5g}',flush=True)
        np.savez_compressed(f/'fields.npz',**save); h7.csvout(out/'metrics.csv',rows); h7.dump(out/'failures.json',failed)
    scores=[]
    for method in methods:
        signed=[r['rel_l2'] for r in rows if r['method']==method and r['response'] in ('positive','negative')]; paired=[r['rel_l2'] for r in rows if r['method']==method and r['response']=='paired']; even=[r['error_over_paired_reference'] for r in rows if r['method']==method and r['response']=='even']; complete=len(signed)==2*len(cases) and all(v is not None for v in signed)
        scores.append(dict(method=method,complete=complete,mean_signed_error=float(np.mean(signed)) if complete else None,mean_paired_error=float(np.mean(paired)) if complete else None,mean_even_error_over_pair=float(np.mean(even)) if complete else None,expected_signed_count=2*len(cases),actual_signed_count=len(signed)))
    h7.csvout(out/'method_scores.csv',scores)
    report=dict(status='completed' if not failed else 'completed_with_failed_trajectories',scores=scores,failures=failed)
    if a.mode=='calibrate':
        eligible=[s for s in scores if s['complete'] and s['method']!='fv_nonlinear']; base_score=next((s for s in eligible if s['method']=='fv_linear'),None)
        if base_score is None: raise RuntimeError('Missing complete FV calibration baseline')
        best=min(eligible,key=lambda s:(s['mean_signed_error'],0 if s['method']=='fv_linear' else float(s['method'].split('_')[1])))
        # Require at least 1% relative improvement over FV to justify using learned correction.
        chosen=best if best['mean_signed_error']<.99*base_score['mean_signed_error'] else base_score
        selected=0. if chosen['method']=='fv_linear' else float(chosen['method'].split('_')[1]); pp=protocol(a.substeps)
        selection=dict(status='completed',selected_lambda=selected,selected_method=chosen['method'],best_unthresholded=best,protocol=pp,protocol_digest=config_digest(pp),calibration_scores=scores)
        h7.dump(out/'selection.json',selection); report['selected_lambda']=selected
    if a.mode=='validate': report['selected_lambda']=selected
    h7.dump(out/'summary.json',report); plot(out,rows,methods); print(json.dumps(report,indent=2),flush=True)


def protocol(substeps):
    return dict(checkpoint=h7.HASH,calibration=[list(z) for z in CAL],validation=[list(z) for z in VAL],lambda_grid=list(LAMBDAS),selection='minimum mean signed relative L2, require >=1% relative gain over FV, tie lower lambda',substeps=substeps,output_dt=.02,tfinal=1.,eta=1.5)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--mode',required=True,choices=('reference','self-test','smoke','calibrate','validate')); p.add_argument('--out',required=True,type=Path); p.add_argument('--references',type=Path); p.add_argument('--selection',type=Path); p.add_argument('--checkpoint',type=Path); p.add_argument('--expected-backend',choices=('cpu','mps'),default='mps'); p.add_argument('--substeps',type=int,default=4); a=p.parse_args()
    if a.mode in ('smoke','calibrate','validate') and a.references is None: p.error('--references required')
    if a.mode=='validate' and a.selection is None: p.error('--selection required')
    if a.substeps<4: p.error('Use at least 4 RK4 substeps for this experiment')
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    if a.mode=='reference': reference(a,out); return
    import rev02h_linearized_operator_v1 as h
    h.bootstrap(); import jax; import jax.numpy as jnp; import rev02i2_tc_cfo_v1 as i2
    if jax.default_backend()!=a.expected_backend or jax.__version__!='0.9.0' or jax.config.read('jax_enable_x64'): raise RuntimeError('Use cfo-metal313 JAX 0.9.0 Float32 and requested backend')
    if a.mode=='self-test': self_test(jax,jnp,i2,out)
    else: rollout(a,out,jax,jnp,i2)
if __name__=='__main__': main()
