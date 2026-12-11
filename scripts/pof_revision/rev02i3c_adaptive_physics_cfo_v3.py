#!/usr/bin/env python3
"""REV02I3C/I4 v3: scale-aware neural endpoint audit; no JVP during rollout.
Reuses I2 FV and I3 nonlinear flux exactly. Requires existing cfo-metal313.
Calibration uses H7 smooth cases and dataset eval; validation uses I3B cases
and dataset test_id. Neither checkpoint nor input data is modified.
"""
from __future__ import annotations
import argparse, hashlib, json, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import rev02h7_tangent_rollout_v1 as h7
import rev02h_linearized_operator_v1 as h
import rev02i2_tc_cfo_v1 as i2
import rev02i3_nonlinear_ablation_v1 as i3

ETA=1.5
DX=5/64
GATES=((.005,.020),(.015,.040),(.040,.080),(.075,.120))
GATE_NAMES=tuple(f'apc_{k+1}' for k in range(len(GATES)))
GATE_MAP=dict(zip(GATE_NAMES,GATES))
CAL=tuple(i3.CAL)
VAL=tuple(i3.VAL)
SUBSTEPS=4

def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()

def filehash(path):
    sha=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''): sha.update(block)
    return sha.hexdigest()

def protocol():
    return dict(checkpoint=h7.HASH,eta=ETA,dx=DX,substeps=SUBSTEPS,output_dt=.02,
                gates={k:list(v) for k,v in GATE_MAP.items()},
                gate_metric='L4 of cellwise Euclidean norm of normalized deviation',
                gate='quintic smootherstep, exact endpoint plateaus',
                cal_smooth=[list(x) for x in CAL],val_smooth=[list(x) for x in VAL],
                cal_dam='eval',val_dam='test_id',
                smooth_mean_ratio_limit=1.10,smooth_each_ratio_limit=1.25,
                dam_mean_ratio_limit=1.05,dam_each_ratio_limit=1.10,
                ranking='minimize max(smooth_mean_ratio, dam_mean_ratio), then sum, then gate index',
                stage_cfl_limit=.8)

def rho4(v,xp):
    z=v[...,0]/ETA; mx=v[...,1]/ETA**1.5; my=v[...,2]/ETA**1.5
    return xp.mean((z*z+mx*mx+my*my)**2)

def gate(v,limits,xp):
    # Avoid singular sqrt derivative at zero. The clamp is only in the
    # diagnostic, not the state; exact physical plateau is far above it.
    rho=xp.sqrt(xp.sqrt(xp.maximum(rho4(v,xp),1e-24)))
    s=xp.clip((rho-limits[0])/(limits[1]-limits[0]),0.,1.)
    # Stable decreasing smootherstep: use polynomial in (1-s).
    w=1-s
    a=w*w*w*(10+w*(-15+6*w))
    return xp.where(s<=0,1.,xp.where(s>=1,0.,xp.clip(a,0.,1.)))

def build(raw,jax,jnp):
    """raw(q,t,b) is the existing frozen network, no derivative in any RHS."""
    def physical(v,t,b,eq):
        return i2.fv_rhs(v,eq[...,0],jnp)+i3.nonlinear_rhs(v,eq[...,0],jnp)
    def neural(v,t,b,eq): return raw(eq+v,t,b)
    def mixed(v,t,b,eq,limits):
        a=gate(v,limits,jnp)
        # Avoid even executing the unused endpoint branch. No JVP here.
        return jax.lax.cond(a>=1.,lambda:physical(v,t,b,eq),
            lambda:jax.lax.cond(a<=0.,lambda:neural(v,t,b,eq),
                lambda:(1-a)*neural(v,t,b,eq)+a*physical(v,t,b,eq)))
    def make_step(method):
        @jax.jit
        def step(v,t,dt,b,eq,limits):
            ds=dt/SUBSTEPS
            def evaluate(z,ti):
                q=eq+z; depth=q[...,0]
                # AppleJAX MPS can lower mixed boolean reductions/bitwise
                # combinations to invalid mps.and operands. Use homogeneous
                # Float32 indicators; compare to a boolean only at lax.cond.
                finite_count=jnp.sum(jnp.where(jnp.abs(q)<jnp.float32(jnp.inf),
                                               jnp.float32(0),jnp.float32(1)))
                finite_ok=jnp.where(finite_count==0.,jnp.float32(1),jnp.float32(0))
                depth_ok=jnp.where(jnp.min(depth)>0.,jnp.float32(1),jnp.float32(0))
                a=gate(z,limits,jnp) if method=='adaptive' else jnp.float32(1 if method=='fv_nonlinear' else 0)
                # CFL guard for the physical branch only. Not a proof of stability.
                hh=jnp.where(depth>0,depth,1.)
                cfl=ds/DX*jnp.max((jnp.abs(q[...,1])+jnp.abs(q[...,2]))/hh+2*jnp.sqrt(hh))
                cfl_ok=jnp.where(a<=0.,jnp.float32(1),
                                 jnp.where(cfl<=.8,jnp.float32(1),jnp.float32(0)))
                valid=(finite_ok*depth_ok*cfl_ok)==1.
                def good():
                    if method=='adaptive': return mixed(z,ti,b,eq,limits)
                    if method=='fv_nonlinear': return physical(z,ti,b,eq)
                    return neural(z,ti,b,eq)
                f=jax.lax.cond(valid,good,lambda:jnp.full_like(z,jnp.nan))
                # alpha sum, physical count, transition count, neural count,
                # active physical CFL sum (max reduced below), stage min depth.
                physical_count=jnp.where(a>=1.,jnp.float32(1),jnp.float32(0))
                neural_count=jnp.where(a<=0.,jnp.float32(1),jnp.float32(0))
                transition_count=jnp.float32(1)-physical_count-neural_count
                stat=jnp.stack((a,physical_count,transition_count,neural_count,
                    jnp.where(a>0,cfl,0.),jnp.min(depth)))
                return f,stat
            def body(i,carry):
                z,agg=carry; ti=t+i*ds
                k1,s1=evaluate(z,ti)
                k2,s2=evaluate(z+.5*ds*k1,ti+.5*ds)
                k3,s3=evaluate(z+.5*ds*k2,ti+.5*ds)
                k4,s4=evaluate(z+ds*k3,ti+ds)
                z=z+ds/6*(k1+2*k2+2*k3+k4)
                ss=jnp.stack((s1,s2,s3,s4))
                agg=jnp.concatenate((agg[:4]+jnp.sum(ss[:,:4],axis=0),
                    jnp.maximum(agg[4],jnp.max(ss[:,4]))[None],
                    jnp.minimum(agg[5],jnp.min(ss[:,5]))[None]))
                return z,agg
            init=jnp.array([0.,0.,0.,0.,0.,jnp.inf],dtype=jnp.float32)
            return jax.lax.fori_loop(0,SUBSTEPS,body,(v,init))
        return step
    return mixed,physical,neural,{m:make_step(m) for m in ('adaptive','original','fv_nonlinear')}

def integrate(step,v0,b,eq,ts,limits,jax,jnp):
    v=jnp.asarray(v0,dtype=jnp.float32); bj=jnp.asarray(b); ej=jnp.asarray(eq)
    lim=jnp.asarray(limits,dtype=jnp.float32)
    vs=[np.asarray(v).copy()]; stats=[]; secs=[]
    for t,tn in zip(ts[:-1],ts[1:]):
        start=time.perf_counter()
        v,st=step(v,jnp.float32(t),jnp.float32(tn-t),bj,ej,lim)
        vv,ss=jax.device_get((v,st)); vv=np.asarray(vv).copy(); ss=np.asarray(ss).copy()
        secs.append(time.perf_counter()-start)
        if not np.isfinite(vv).all() or not np.isfinite(ss).all() or np.min(vv[...,0]+eq[...,0])<=0 or np.max(np.abs(vv))>100:
            raise RuntimeError(f'Invalid state or active-physics CFL guard at t={tn:g}; no clipping')
        vs.append(vv); stats.append(ss)
    st=np.stack(stats); count=len(st)*4*SUBSTEPS
    if not np.allclose(st[:,1:4].sum(),count): raise RuntimeError('Stage count mismatch')
    info=dict(first_interval_seconds=float(secs[0]),median_warm_interval_seconds=float(np.median(secs[1:])) if len(secs)>1 else None,
              total_interval_seconds=float(sum(secs)),stage_count=count,
              alpha_mean=float(st[:,0].sum()/count),
              physical_fraction=float(st[:,1].sum()/count),transition_fraction=float(st[:,2].sum()/count),
              neural_fraction=float(st[:,3].sum()/count),max_active_physics_cfl=float(st[:,4].max()),
              minimum_stage_depth=float(st[:,5].min()))
    return np.stack(vs),st,info

def load_dam(path,split):
    import h5py
    with h5py.File(path,'r') as f:
        if split not in f: raise ValueError(f'Missing {split}; do not substitute test data')
        g=f[split]; q=np.asarray(g['q'],np.float32); b=np.asarray(g['bathymetry'],np.float32)
        ts=np.asarray(g['time'],np.float64); x=np.asarray(f['x'],np.float64); y=np.asarray(f['y'],np.float64)
    if q.ndim!=5 or q.shape[2:]!=(64,64,3) or b.shape!=(len(q),64,64,1): raise ValueError('Unexpected dam dataset shape')
    expected=h7.timegrid(1.,.02)
    if ts.ndim==1: ts=np.broadcast_to(ts,q.shape[:2])
    if ts.shape!=q.shape[:2] or not np.allclose(ts,expected[None],atol=1e-7,rtol=0): raise ValueError('Unexpected dam times')
    centres=-2.5+(np.arange(64)+.5)*DX
    if not np.allclose(x,centres,atol=1e-7,rtol=0) or not np.allclose(y,centres,atol=1e-7,rtol=0): raise ValueError('Dam grid mismatch')
    if not np.isfinite(q).all() or not np.isfinite(b).all() or np.min(q[...,0])<=0: raise ValueError('Dam data not fully wet')
    return q,b[...,0],ts

def eq_for(b):
    eq=np.zeros((*b.shape,3),np.float32); eq[...,0]=np.float32(ETA)-b
    if eq[...,0].min()<=0: raise ValueError('Selected reference elevation not fully wet')
    return eq

def run_case(out,case,eps,kind,ts,b,eq,initials,refs,methods,steps,jax,jnp,rows,failures):
    folder=out/case; folder.mkdir()
    save=dict(time=ts,bathymetry=b,equilibrium=eq)
    for sign,ref in refs.items(): save['reference_'+sign]=ref
    for sign,q0 in initials.items(): save['initial_'+sign]=q0
    for method in methods:
        mode='adaptive' if method in GATE_MAP else method
        limits=GATE_MAP.get(method,GATES[0])
        for sign,q0 in initials.items():
            base=dict(family=kind,case=case,epsilon=eps,method=method,response=sign)
            try:
                v0=(q0.astype(np.float64)-eq).astype(np.float32)
                vs,stage,info=integrate(steps[mode],v0,b,eq,ts,limits,jax,jnp)
                # Reference and predictions use same convention. For smooth cases
                # refs already subtract PyClaw's unperturbed numerical trajectory.
                pred=vs.astype(np.float64)/eps if kind=='smooth' else vs.astype(np.float64)+eq
                ref=refs[sign]
                met=h7.metrics(pred,ref)
                row=dict(**base,status='completed',**met,final_rel_l2=h7.metrics(pred[-1],ref[-1])['rel_l2'],
                         min_depth=float(np.min(vs[...,0].astype(np.float64)+eq[...,0])),
                         mass_rel_change=float((vs[-1,...,0].astype(np.float64)-vs[0,...,0]).sum()/q0[...,0].astype(np.float64).sum()),
                         **info)
                for j,ch in enumerate(h7.CHANNELS): row[ch+'_rel_l2']=h7.metrics(pred[...,j],ref[...,j])['rel_l2']
                # Signed deviations saved at all times; dam full states reconstructed above.
                save[method+'_'+sign]=pred
                save[method+'_'+sign+'_stage_stats']=stage
                print(f'{case} {method} {sign}: error={met["rel_l2"]:.6g}, physical/transition/neural={info["physical_fraction"]:.3f}/{info["transition_fraction"]:.3f}/{info["neural_fraction"]:.3f}',flush=True)
            except RuntimeError as exc:
                row=dict(**base,status='failed',rel_l2=None,error=str(exc)); failures.append(row)
                print('FAILED',row,flush=True)
            rows.append(row)
    np.savez_compressed(folder/'fields.npz',**save)
    h7.csvout(out/'metrics.csv',rows); h7.dump(out/'failures.json',failures)

def score(rows,methods):
    out=[]
    for family in ('smooth','dam'):
        n=len({(r['case'],r['response']) for r in rows if r['family']==family})
        for method in methods:
            rr=[r for r in rows if r['family']==family and r['method']==method]
            if not rr: continue
            done=[r for r in rr if r['status']=='completed' and r.get('rel_l2') is not None]
            complete=len(done)==n
            out.append(dict(family=family,method=method,complete=complete,expected=n,completed=len(done),
                            mean_rel_l2=float(np.mean([r['rel_l2'] for r in done])) if complete else None,
                            max_rel_l2=max(r['rel_l2'] for r in done) if complete else None,
                            mean_warm_interval_seconds=float(np.mean([r['median_warm_interval_seconds'] for r in done])) if complete else None,
                            mean_physical_fraction=float(np.mean([r['physical_fraction'] for r in done])) if complete else None,
                            mean_transition_fraction=float(np.mean([r['transition_fraction'] for r in done])) if complete else None,
                            mean_neural_fraction=float(np.mean([r['neural_fraction'] for r in done])) if complete else None))
    return out

def compare_gate(rows,method):
    ratios={}
    for family,baseline in [('smooth','fv_nonlinear'),('dam','original')]:
        rr={(r['case'],r['response']):r['rel_l2'] for r in rows if r['family']==family and r['method']==method and r['status']=='completed' and r['rel_l2'] is not None}
        bb={(r['case'],r['response']):r['rel_l2'] for r in rows if r['family']==family and r['method']==baseline and r['status']=='completed' and r['rel_l2'] is not None}
        expected={(r['case'],r['response']) for r in rows if r['family']==family}
        if not expected or set(rr)!=expected or set(bb)!=expected or min(bb.values())<=0:
            return dict(method=method,eligible=False,reason='Incomplete or zero baseline')
        ratios[family+'_mean_ratio']=float(sum(rr.values())/sum(bb.values()))
        ratios[family+'_worst_ratio']=float(max(rr[k]/bb[k] for k in expected))
    ok=ratios['smooth_mean_ratio']<=1.10 and ratios['smooth_worst_ratio']<=1.25 and ratios['dam_mean_ratio']<=1.05 and ratios['dam_worst_ratio']<=1.10
    return dict(method=method,eligible=ok,**ratios)

def select(rows):
    checks=[compare_gate(rows,m) for m in GATE_NAMES]
    allowed=[r for r in checks if r['eligible']]
    best=min(allowed,key=lambda r:(max(r['smooth_mean_ratio'],r['dam_mean_ratio']),r['smooth_mean_ratio']+r['dam_mean_ratio'],GATE_NAMES.index(r['method']))) if allowed else None
    return best,checks

def plot(out,scores):
    import matplotlib.pyplot as plt
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for ax,family in zip(axs,('smooth','dam')):
        rr=[r for r in scores if r['family']==family and r['complete']]
        ax.bar([r['method'] for r in rr],[100*r['mean_rel_l2'] for r in rr])
        ax.set(ylabel='Mean relative L2 (%)',title='Smooth signed perturbations' if family=='smooth' else 'Dam-break full states')
        ax.tick_params(axis='x',rotation=35); ax.grid(axis='y',alpha=.3)
    for ext in ('png','pdf'): fig.savefig(out/f'gate_comparison.{ext}',dpi=180)
    plt.close(fig)

# The neural endpoint compares two separately compiled Float32 execution paths.
# Keep an absolute floor for small fields and require a small relative L2 error.
# This is an engineering tolerance, not an exact-equality claim.
NEURAL_ENDPOINT_ATOL = 1e-6
NEURAL_ENDPOINT_RTOL = 1e-5

def neural_endpoint_check(actual,reference):
    a=np.asarray(actual,dtype=np.float64); r=np.asarray(reference,dtype=np.float64)
    finite=bool(np.isfinite(a).all() and np.isfinite(r).all())
    if not finite:
        return dict(far_endpoint_max=None,far_endpoint_reference_max=None,
                    far_endpoint_abs_limit=None,far_endpoint_relative=None,
                    far_endpoint_relative_limit=NEURAL_ENDPOINT_RTOL,
                    far_endpoint_pass=False)
    delta=a-r
    maxerr=float(np.max(np.abs(delta)))
    scale=float(np.max(np.abs(r)))
    limit=NEURAL_ENDPOINT_ATOL+NEURAL_ENDPOINT_RTOL*scale
    nr=float(np.linalg.norm(r.ravel()))
    nd=float(np.linalg.norm(delta.ravel()))
    rel=nd/nr if nr>1e-14 else None
    # Truly zero reference: use the original absolute check only.
    ok=maxerr<=limit and (rel<=NEURAL_ENDPOINT_RTOL if rel is not None
                          else maxerr<=NEURAL_ENDPOINT_ATOL)
    return dict(far_endpoint_max=maxerr,far_endpoint_reference_max=scale,
                far_endpoint_abs_limit=limit,far_endpoint_relative=rel,
                far_endpoint_relative_limit=NEURAL_ENDPOINT_RTOL,
                far_endpoint_pass=bool(ok))

def audit(mixed,physical,neural,jax,jnp,out):
    # Actual model if provided; synthetic for self-test. Endpoint equality
    # plus JVP only during audit (not used by any rollout).
    n=64; x=-2.5+(np.arange(n)+.5)*DX; X,Y=np.meshgrid(x,x,indexing='ij')
    b=(.2*np.exp(-.5*(((X-.35)/.45)**2+((Y+.2)/.45)**2))).astype(np.float32)
    eq=eq_for(b); bj=jnp.asarray(b); ej=jnp.asarray(eq); zero=jnp.zeros_like(ej)
    rng=np.random.default_rng(19); direction=jnp.asarray(rng.normal(size=eq.shape).astype(np.float32))
    rows=[]
    for name,limits in GATE_MAP.items():
        lim=jnp.asarray(limits,jnp.float32)
        # Constant depth directions attain exactly the intended rho values,
        # while the JVP direction independently exercises all channels.
        near=zero.at[...,0].set(ETA*limits[0]*.5)
        mid=zero.at[...,0].set(ETA*(limits[0]+limits[1])*.5)
        far=zero.at[...,0].set(ETA*limits[1]*1.5)
        for t in (0.,.5,1.,20.):
            t=jnp.float32(t)
            f=lambda v:mixed(v,t,bj,ej,lim)
            y0,jv=jax.jvp(f,(zero,),(direction,))
            expected=i2.fv_rhs(direction,ej[...,0],jnp)
            a,bm,c=[float(gate(v,lim,jnp)) for v in (near,mid,far)]
            err=h7.metrics(np.asarray(jv),np.asarray(expected))['rel_l2']
            zero_err=float(np.max(np.abs(np.asarray(y0))))
            near_err=float(np.max(np.abs(np.asarray(f(near)-physical(near,t,bj,ej)))))
            far_check=neural_endpoint_check(f(far),neural(far,t,bj,ej))
            mix_err=float(np.max(np.abs(np.asarray(f(mid)-((1-bm)*neural(mid,t,bj,ej)+bm*physical(mid,t,bj,ej))))))
            checks=dict(gate_weights=bool(a==1 and 0<bm<1 and c==0),
                        equilibrium=bool(zero_err<=1e-7),
                        jvp=bool(err is not None and err<2e-4),
                        physical_endpoint=bool(near_err<=1e-6),
                        neural_endpoint=far_check['far_endpoint_pass'],
                        transition=bool(mix_err<=2e-5))
            rows.append(dict(method=name,time=float(t),alpha_near=a,alpha_transition=bm,alpha_far=c,
                             zero_max=zero_err,jvp_relative=err,near_endpoint_max=near_err,
                             **far_check,transition_max=mix_err,
                             failed_checks=';'.join(k for k,v in checks.items() if not v),
                             pass_check=all(checks.values())))
    h7.csvout(out/'gate_audit.csv',rows)
    passed=all(r['pass_check'] for r in rows)
    h7.dump(out/'audit_summary.json',dict(pass_check=passed,neural_endpoint_atol=NEURAL_ENDPOINT_ATOL,neural_endpoint_rtol=NEURAL_ENDPOINT_RTOL,checks=rows))
    if not passed: raise RuntimeError('Gate audit failed')
    return passed

def dataset_run(a,out,steps,jax,jnp,selected=None):
    smooth=CAL if a.mode=='calibrate' else VAL if a.mode=='validate' else [('gaussian',.01)]
    split='eval' if a.mode in ('calibrate','smoke') else 'test_id'
    dam_q,dam_b,dam_t=load_dam(a.dataset,split)
    if a.mode=='smoke': dam_q,dam_b,dam_t=dam_q[:1],dam_b[:1],dam_t[:1]
    gates=list(GATE_NAMES) if a.mode=='calibrate' else [selected] if a.mode=='validate' else [GATE_NAMES[1]]
    smooth_methods=['original','fv_nonlinear']+gates
    # Do not run the unvalidated smooth nonlinear FV scheme on shock problems.
    dam_methods=['original']+gates
    rows=[]; failures=[]
    ts=h7.timegrid(.1 if a.mode=='smoke' else 1.,.02)
    for case,eps in smooth:
        d=i2.load_ref(SimpleNamespace(references=a.references,eta=ETA),case,eps,ts)
        if a.mode=='validate' and not np.array_equal(d['direction'],i3.direction(d['x'],d['y'],i3.HOLD[case][1])): raise ValueError('Held-out direction mismatch')
        refs={'positive':(d['plus']-d['zero'])/eps,'negative':(d['minus']-d['zero'])/eps}
        init={'positive':d['initial_plus'],'negative':d['initial_minus']}
        run_case(out,'smooth_'+h7.tag(case,eps),eps,'smooth',ts,d['bathymetry'],d['equilibrium'],init,refs,smooth_methods,steps,jax,jnp,rows,failures)
    for k,(q,b,t) in enumerate(zip(dam_q,dam_b,dam_t)):
        nt=len(ts)
        run_case(out,f'dam_{split}_{k:02d}',None,'dam',t[:nt],b,eq_for(b),
                 {'single':q[0]},{'single':q[:nt].astype(np.float64)},dam_methods,steps,jax,jnp,rows,failures)
    scores=score(rows,smooth_methods)
    h7.csvout(out/'method_scores.csv',scores)
    report=dict(status='completed' if not failures else 'completed_with_failures',scores=scores,failures=failures)
    if a.mode=='calibrate':
        best,checks=select(rows); pp=protocol()
        sel=dict(status='selected' if best else 'no_eligible_gate',selected_method=best['method'] if best else None,
                 selected_limits=list(GATE_MAP[best['method']]) if best else None,checks=checks,protocol=pp,
                 protocol_digest=digest(pp),dataset_sha256=filehash(a.dataset),calibration_reference_sha256={
                    h7.tag(c,e):filehash(a.references/h7.tag(c,e)/'reference.npz') for c,e in CAL})
        h7.dump(out/'selection.json',sel); h7.csvout(out/'gate_selection.csv',checks); report['selection']=sel
    if a.mode=='validate':
        report['heldout_gate_check']=compare_gate(rows,selected)
    h7.dump(out/'summary.json',report); plot(out,scores)
    print(json.dumps(report,indent=2),flush=True)

def read_selection(a):
    data=json.loads(a.selection.read_text())
    if data.get('protocol')!=protocol() or data.get('protocol_digest')!=digest(protocol()) or data.get('dataset_sha256')!=filehash(a.dataset):
        raise ValueError('Selection protocol or dataset mismatch')
    m=data.get('selected_method')
    if data.get('status')!='selected' or m not in GATE_MAP or data.get('selected_limits')!=list(GATE_MAP[m]):
        raise ValueError('No eligible calibrated gate; do not tune on test data')
    return m

def equilibrium(a,out,selected,steps,jax,jnp):
    import rev02_equilibrium as base
    x=-2.5+(np.arange(64)+.5)*DX; beds=base.terrain_cases(x,x,np.zeros((64,64,1),np.float32))
    ts=h7.timegrid(20.,.1); rows=[]
    for case in ('flat','gaussian','rotated_ridge','narrow_gaussian'):
        b=beds[case]; eq=eq_for(b)
        v,st,info=integrate(steps['adaptive'],np.zeros_like(eq),b,eq,ts,GATE_MAP[selected],jax,jnp)
        row=dict(case=case,method=selected,bitwise_stationary=bool(np.all(v==0)),max_deviation=float(np.max(np.abs(v))),**info)
        rows.append(row); np.savez_compressed(out/(case+'_equilibrium.npz'),time=ts,equilibrium=eq,bathymetry=b,perturbation=v,stage_stats=st)
    h7.csvout(out/'equilibrium_metrics.csv',rows)
    ok=all(r['bitwise_stationary'] and r['physical_fraction']==1 for r in rows)
    h7.dump(out/'summary.json',dict(pass_check=ok,rows=rows))
    if not ok: raise RuntimeError('Equilibrium check failed')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',required=True,choices=('self-test','smoke','calibrate','validate','equilibrium'))
    p.add_argument('--expected-backend',choices=('cpu','mps'),default='mps')
    p.add_argument('--references',type=Path); p.add_argument('--selection',type=Path)
    p.add_argument('--checkpoint',type=Path); p.add_argument('--dataset',type=Path,
                   default=Path('data/shallow_water_bathy/swe_bathy_64_id.h5'))
    p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    if a.mode in ('smoke','calibrate','validate') and not a.references: p.error('--references required')
    if a.mode in ('validate','equilibrium') and not a.selection: p.error('--selection required')
    h.bootstrap()
    import jax
    import jax.numpy as jnp
    if jax.default_backend()!=a.expected_backend or jax.__version__!='0.9.0' or jax.config.read('jax_enable_x64'):
        raise RuntimeError('Use cfo-metal313 JAX 0.9.0 Float32 and requested backend')
    selected=read_selection(a) if a.mode in ('validate','equilibrium') else None
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    if a.mode=='self-test':
        raw=lambda q,t,b:jnp.float32(.1)*q+jnp.float32(.01)*t
        mixed,physical,neural,steps=build(raw,jax,jnp)
        audit(mixed,physical,neural,jax,jnp,out)
        b=np.zeros((64,64),np.float32); eq=eq_for(b)
        vs,st,info=integrate(steps['adaptive'],np.zeros_like(eq),b,eq,h7.timegrid(.1,.02),GATES[0],jax,jnp)
        ok=bool(np.all(vs==0) and info['physical_fraction']==1)
        h7.dump(out/'summary.json',dict(pass_check=ok,synthetic_model=True,**info))
        if not ok: raise RuntimeError('Synthetic rollout failed')
        return
    import rev02_equilibrium as base
    model,params,info=base.load_model(SimpleNamespace(checkpoint=a.checkpoint or base.DEFAULT_CKPT,step=180))
    if info['parameter_sha256']!=h7.HASH: raise RuntimeError('Checkpoint fingerprint mismatch')
    def raw(q,t,b): return model.apply({'params':params},q[None],jnp.full((1,),t,dtype=jnp.float32),b[None,...,None])[0]
    mixed,physical,neural,steps=build(raw,jax,jnp)
    h7.dump(out/'configuration.json',dict(mode=a.mode,backend=jax.default_backend(),jax_version=jax.__version__,
        checkpoint_sha256=h7.HASH,protocol=protocol(),selected=selected,dataset_sha256=filehash(a.dataset),
        reference_path=str(a.references.resolve()) if a.references else None,
        implementation='v3_scale_aware_neural_endpoint_audit',note='v-coordinate RK4; stage-level validity and active physical CFL guards; no positivity or conservation guarantee; no JVP in rollout'))
    if a.mode=='smoke':
        audit(mixed,physical,neural,jax,jnp,out)
    if a.mode=='equilibrium': equilibrium(a,out,selected,steps,jax,jnp)
    else: dataset_run(a,out,steps,jax,jnp,selected)

if __name__=='__main__': main()
