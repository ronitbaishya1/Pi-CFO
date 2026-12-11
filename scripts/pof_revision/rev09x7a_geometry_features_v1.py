#!/usr/bin/env python3
"""REV09X7A: frozen CFO geometry-feature sensitivity; no training or source edits.
Run from repository root in cfo-metal313. Uses corrected C6E paired reader.
Analytic derivatives for E5 use the original 2048^2 midpoint cell averaging.
Historical paired beds have no assumed analytic form. Their FD and spline
source references are reported separately, not treated as exact truth.
"""
from pathlib import Path
from types import SimpleNamespace
import argparse, hashlib, json, time, statistics
import numpy as np
from scipy.interpolate import RectBivariateSpline
import rev09x6c6_cfo_benchmark_v1 as c6
import rev09x6c6e_cfo_vectorfield_v1 as e

VERSION='REV09X7A_geometry_features_v1'
HASH='f210ce52d4f0ad924078ac8e05581acc977683e2454e68de7db049baba864213'
TREE='41c09c987654adb431fc40cce08c98e2c12fdfb939e61048ba7c1c2e349eeb2e'
DX=5/64
X=-2.5+(np.arange(64)+.5)*DX
VARIANTS=('native_fd','spline','analytic','zero_grad')
MODELS=('geo_cfo','wb_geo_cfo','tc_geo_cfo')
PAIRS=('hill_left','hill_center','hill_right','two_hills','rotated_ridge')


def fd(b,dx=DX,dy=DX):
    # Exact boundary convention of the historical encoder.
    def axis(a,d,k):
        a=np.moveaxis(a,k,0)
        r=np.concatenate(((a[1:2]-a[:1])/d,(a[2:]-a[:-2])/(2*d),(a[-1:]-a[-2:-1])/d),axis=0)
        return np.moveaxis(r,0,k)
    return np.stack((axis(b,dx,0),axis(b,dy,1)),-1)


def spline(b):
    # Interpolate the sampled cell-average field, not a deconvolved point bed.
    s=RectBivariateSpline(X,X,np.asarray(b,np.float64),kx=3,ky=3,s=0)
    return np.stack((s(X,X,dx=1,dy=0),s(X,X,dx=0,dy=1)),-1)


def analytic_bed(s,n=64,N=2048):
    if N%n:raise ValueError('quadrature grid is not aligned')
    x=-2.5+(np.arange(N)+.5)*5/N; xx=x[:,None]; yy=x[None,:]
    def avg(a):return np.broadcast_to(a,(N,N)).reshape(n,N//n,n,N//n).mean((1,3))
    def hill(xc,yc,sx,sy):
        z=np.exp(-.5*((xx-xc)/sx)**2-.5*((yy-yc)/sy)**2)
        return np.stack((avg(z),avg(-(xx-xc)/sx**2*z),avg(-(yy-yc)/sy**2*z)),-1)
    kind=s['terrain']
    if kind=='flat':return np.zeros((n,n,3),np.float64)
    if kind=='gaussian':z=hill(s['bx'],s['by'],s['sx'],s['sy'])
    elif kind=='double':z=.6*hill(s['bx'],s['by'],s['sx'],s['sy'])+.4*hill(-s['bx']+.3,-s['by']-.2,s['sy'],s['sx'])
    elif kind=='ridge':
        c=np.cos(s['angle']);d=np.sin(s['angle']);r=c*(xx-s['bx'])+d*(yy-s['by']);v=np.exp(-.5*(r/s['sx'])**2)
        z=np.stack((avg(v),avg(-c*r/s['sx']**2*v),avg(-d*r/s['sx']**2*v)),-1)
    else:raise ValueError('unknown terrain '+kind)
    return s['bed_amp']*z


def src(q,g):return np.concatenate((np.zeros(q.shape[:-1]+(1,)),-q[...,0,None]*g),axis=-1)

def write_rows(out,roll,vec,grads):
    c6.csvout(out/'rollout_metrics.csv',roll);c6.csvout(out/'vectorfield_metrics.csv',vec);c6.csvout(out/'gradient_metrics.csv',grads)


def case_stream(a):
    if a.dataset=='e5':
        for name,q,b,t,eta,h,ref in e.cases(a):
            # Reconstruct exact smooth bed used by E5 and verify before differentiating.
            m=c6.read(a.data/'manifest.json');s=next(z for z in m['cases'] if z['case']==name)
            z=analytic_bed(s);err=float(np.max(abs(z[...,0]-b)))
            if err>1e-10:raise ValueError(f'analytic bed does not reproduce archived cell averages: {name}, {err}')
            yield name,q,b,t,eta,h,z[...,1:],None,err
    elif a.dataset=='id':
        for name,q,b,t,eta,h,ref in e.cases(a):yield name,q,b,t,eta,h,None,None,None
    else:
        from rev09x6c6e_paired_reader_v1 import paired_suite
        suite=paired_suite();c6.dump(a.out/'paired_reader_provenance.json',suite.provenance)
        for name in a.ids or PAIRS:
            if name not in PAIRS:raise ValueError('unknown paired case '+name)
            p=a.gaussian_data if name in suite.GAUSSIAN_CASES else a.ood_data
            ar=suite.diag.H5Archive(p)
            try:d=ar.get_pair(name,sample_index=0)
            finally:ar.close()
            q,b,t=e.check_case(d['terrain_q'],d['b'],d['time']);flat,_,_=e.check_case(d['flat_q'],np.zeros_like(b),t)
            yield name,q,b,t,1.5,{'archive':c6.sha(p)},None,flat,None


def external_raw(net,params,jax,jnp,ge):
    """Scoped feature substitution during tracing; raw bed still enters lifting.
    The feature tensor is a dynamic JAX argument, never a per-case global.
    No model file or parameter is modified. Not thread safe; use serial calls.
    """
    def raw(q,t,b,feat):
        old=ge.build_geometry_features;calls=[]
        def replacement(geometry,*,dx,dy,include_gradient_magnitude=False):
            if geometry.shape!=(1,64,64,1) or feat.shape[:2]!=(64,64):raise ValueError('unexpected encoder geometry shape')
            if abs(dx-DX)>1e-12 or abs(dy-DX)>1e-12:raise ValueError('encoder spacing differs from physical grid')
            if feat.shape[-1]!=(4 if include_gradient_magnitude else 3):raise ValueError('geometry feature count mismatch')
            calls.append(1)
            return feat[None]
        ge.build_geometry_features=replacement
        try:y=net.apply({'params':params},q[None],jnp.full((1,),t,dtype=jnp.float32),b[None,...,None])[0]
        finally:ge.build_geometry_features=old
        if len(calls)!=1:raise RuntimeError('expected exactly one geometry feature construction, got '+str(len(calls)))
        return y
    return raw


def setup(a):
    import rev02h_linearized_operator_v1 as h
    h.bootstrap()
    import jax,jax.numpy as jnp
    import rev02_equilibrium as base
    import rev02i2_tc_cfo_v1 as i2
    from models import geometry_encoder as ge
    if jax.default_backend()!='cpu' or jax.__version__!='0.9.0' or jax.config.read('jax_enable_x64'):raise ValueError('expected JAX 0.9.0 CPU Float32')
    net,params,info=base.load_model(SimpleNamespace(checkpoint=a.geo_checkpoint or base.DEFAULT_CKPT,step=180))
    ph,n,nb=e.parameter_hash(params,jax)
    if info['parameter_sha256']!=HASH or ph!=TREE:raise ValueError('Geo-CFO fingerprint differs from C6E')
    if abs(float(net.dx)-DX)>1e-12 or abs(float(net.dy)-DX)>1e-12:raise ValueError(f'unexpected checkpoint encoder spacing: {net.dx}, {net.dy}')
    if net.canonical_geometry_resolution not in (None,64):raise ValueError('native 64 geometry required')
    mag=bool(net.include_gradient_magnitude)
    raw=external_raw(net,params,jax,jnp,ge)
    key=e.GEO_KEYS[a.model];fields,steps=i2.build(net,params,jax,jnp,4)
    def rhs(v,t,b,eq,g):
        if key=='original':return raw(eq+v,t,b,g)
        if key=='fixed':return raw(eq+v,t,b,g)-raw(eq,t,b,g)
        n0,jv=jax.jvp(lambda q:raw(q,t,b,g),(eq,),(v,))
        return i2.fv_rhs(v,eq[...,0],jnp)+(raw(eq+v,t,b,g)-n0-jv)
    @jax.jit
    def step(v,t,dt,b,eq,g):
        dt=dt/4
        def body(i,z):
            ti=t+i*dt
            k1=rhs(z,ti,b,eq,g);k2=rhs(z+.5*dt*k1,ti+.5*dt,b,eq,g)
            k3=rhs(z+.5*dt*k2,ti+.5*dt,b,eq,g);k4=rhs(z+dt*k3,ti+dt,b,eq,g)
            return z+dt/6*(k1+2*k2+2*k3+k4)
        return jax.lax.fori_loop(0,4,body,v)
    return SimpleNamespace(jax=jax,jnp=jnp,ge=ge,mag=mag,field_native=jax.jit(fields[key]),step_native=steps[key],field_external=jax.jit(rhs),step_external=step,info=dict(model=a.model,checkpoint_sha256=HASH,parameter_tree_sha256=ph,parameter_count=n,parameter_bytes=nb,encoder_dx=float(net.dx),encoder_dy=float(net.dy),include_gradient_magnitude=mag,geometry_encoder_sha256=c6.sha(Path(ge.__file__)),source_sha256=c6.sha(Path(__file__)),c6e_source_sha256=c6.sha(Path(e.__file__)),**c6.sysinfo()))


def features(ctx,b,kind,g=None):
    j=ctx.jnp;b=j.asarray(b,j.float32)
    if kind=='native_fd':return ctx.ge.build_geometry_features(b[None,...,None],dx=DX,dy=DX,include_gradient_magnitude=ctx.mag)[0]
    gg=j.asarray(g,j.float32);f=[b[...,None],gg]
    if ctx.mag:f.append(j.sqrt(j.sum(gg**2,axis=-1,keepdims=True)+1e-12))
    return j.concatenate(f,axis=-1)


def make_context(ctx,kind,g):
    if kind=='native_fd':st=ctx.step_native
    else:st=lambda v,t,dt,b,eq:ctx.step_external(v,t,dt,b,eq,g)
    return SimpleNamespace(jax=ctx.jax,jnp=ctx.jnp,step=st)


def field(ctx,kind,q,t,b,g):
    j=ctx.jnp;bb=j.asarray(b,j.float32);eq=j.asarray(e.eq_state(np.asarray(b,np.float32)));v=j.asarray(q,j.float32)-eq
    if kind=='native_fd':z=ctx.field_native(v,j.float32(t),bb,eq)
    else:z=ctx.field_external(v,j.float32(t),bb,eq,g)
    return np.asarray(ctx.jax.device_get(z),np.float64)


def verify_identity(ctx,q,b,t,g):
    field_tol=1e-5
    rms_atol=1e-6
    rms_rtol=1e-5
    step_tol=5e-6

    errs=[]
    rms_errs=[]
    rms_limits=[]
    rel_errs=[]

    for k in (0,25,45):
        native=field(ctx,'native_fd',q[k],t[k],b,g)
        injected=field(ctx,'external_fd',q[k],t[k],b,g)

        if not (np.isfinite(native).all() and np.isfinite(injected).all()):
            raise RuntimeError('Nonfinite vector field')

        diff=injected-native
        rms=float(np.sqrt(np.mean(diff**2)))
        scale=float(np.sqrt(np.mean(native**2)))

        errs.append(float(np.max(abs(diff))))
        rms_errs.append(rms)
        rms_limits.append(rms_atol+rms_rtol*scale)

        if scale>1e-12:
            rel_errs.append(rms/scale)

    j=ctx.jnp
    bb=j.asarray(b,j.float32)
    eq=j.asarray(e.eq_state(np.asarray(b,np.float32)))
    v=j.asarray(q[0]-np.asarray(eq),j.float32)

    a=ctx.step_native(
        v,j.float32(t[0]),j.float32(t[1]-t[0]),bb,eq
    )

    z=ctx.step_external(
        v,j.float32(t[0]),j.float32(t[1]-t[0]),bb,eq,g
    )

    aa=np.asarray(a)
    zz=np.asarray(z)

    if not (np.isfinite(aa).all() and np.isfinite(zz).all()):
        raise RuntimeError('Nonfinite RK4 state')

    err=float(np.max(abs(aa-zz)))

    result=dict(
        max_field_difference=max(errs),
        max_first_interval_difference=err,
        max_field_rms_difference=max(rms_errs),
        max_field_rms_limit_ratio=max(
            x/y for x,y in zip(rms_errs,rms_limits)
        ),
        max_field_relative_l2=max(rel_errs) if rel_errs else None,
        field_abs_tolerance=field_tol,
        field_rms_atol=rms_atol,
        field_rms_rtol=rms_rtol,
        interval_abs_tolerance=step_tol
    )

    if (
        max(errs)>field_tol
        or err>step_tol
        or any(x>y for x,y in zip(rms_errs,rms_limits))
    ):
        raise RuntimeError(
            'native/external FD reproduction failed: '+str(result)
        )

    print("IDENTITY CHECK PASSED:", result, flush=True)

    return result


def evaluate(a):
    ctx=setup(a);c6.dump(a.out/'configuration.json',dict(version=VERSION,dataset=a.dataset,variants=a.variants,**ctx.info,note='Frozen features only; analytic = averaged known derivative, spline = interpolant of cell averages; zero_grad is inference-time ablation.'))
    roll=[];vec=[];grads=[];checks=[]
    for case,q,b,t,eta,h,ag,flat,berr in case_stream(a):
        folder=a.out/case;folder.mkdir();gf=features(ctx,b,'native_fd');g0=np.asarray(gf[...,1:3],np.float64);gs=spline(b);gdict={'native_fd':g0,'spline':gs,'zero_grad':np.zeros_like(g0)}
        if ag is not None:gdict['analytic']=ag
        check=dict(case=case,analytic_bed_max_difference=berr,**verify_identity(ctx,q,b,t,gf));checks.append(check);c6.csvout(a.out/'identity_checks.csv',checks)
        for kind,g in gdict.items():
            if kind not in a.variants:continue
            # Scores compare the actual Float32 feature supplied to the model.
            g32=np.asarray(g,np.float32).astype(np.float64)
            for label,target in [('native_fd',g0)]+([('analytic_cell_average',ag)] if ag is not None else []):
                for region,sl in [('full',slice(None)),('interior',slice(2,-2))]:
                    grads.append(dict(case=case,dataset=a.dataset,model=a.model,variant=kind,reference=label,region=region,**e.stats(g32[sl,sl],target[sl,sl])))
        arrays={'bathymetry':b,'native_fd_gradient':g0,'spline_gradient':gs,'reference':q,'time':t}
        if ag is not None:arrays['analytic_gradient']=ag
        for kind in a.variants:
            if kind not in gdict:continue
            g=features(ctx,b,kind,gdict[kind]);fg=features(ctx,np.zeros_like(b),kind,np.zeros_like(g0));local=make_context(ctx,kind,g)
            pred,st=e.run_rollout(local,q[0],b,t);row=dict(case=case,dataset=a.dataset,model=a.model,variant=kind,reference_hashes=h,**st)
            if st['status']=='completed':row.update(e.rollout_scores(pred,q,b,eta));arrays[kind+'_prediction']=pred
            if flat is not None:
                fp,fs=e.run_rollout(make_context(ctx,kind,fg),flat[0],np.zeros_like(b),t);row['flat_status']=fs['status'];row['flat_last_time']=fs['last_time'];row['pair_completed']=st['status']==fs['status']=='completed'
                if row['pair_completed']:row['terrain_effect_rel_l2']=e.stats(pred-fp,q-flat)['rel_l2'];arrays[kind+'_terrain_effect']=pred-fp
            for k in (5,15,25,35,45):
                y=field(ctx,kind,q[k],t[k],b,g);f=field(ctx,kind,q[k],t[k],np.zeros_like(b),fg);delta=y-f
                refs=[('dt4',y,e.temporal(q,k,4)),('dt2',y,e.temporal(q,k,2)),('bed_fd_reference',delta,e.source(q[k],b)),('bed_spline_reference',delta,src(q[k],gs))]
                if ag is not None:refs.append(('bed_analytic_reference',delta,src(q[k],ag)))
                for label,yy,rr in refs:
                    for ch,sl in [('all',slice(None)),('momentum',slice(1,3)),('h',0),('hu',1),('hv',2)]:
                        vec.append(dict(case=case,dataset=a.dataset,model=a.model,variant=kind,time=float(t[k]),diagnostic=label,channel=ch,region='interior',**e.stats(yy[2:-2,2:-2,sl],rr[2:-2,2:-2,sl])))
                    if label in ('dt4','dt2'):vec.append(dict(case=case,dataset=a.dataset,model=a.model,variant=kind,time=float(t[k]),diagnostic=label,channel='all',region='full',**e.stats(yy,rr)))
                if k==25:arrays[kind+'_field']=y;arrays[kind+'_bed_response']=delta
            # Compare native output to the previous C6E archived prediction if present.
            if kind=='native_fd' and a.archived and st['status']=='completed':
                p=a.archived/case/'fields.npz'
                if p.is_file():
                    with np.load(p,allow_pickle=False) as z:
                        key='terrain_prediction' if flat is not None else 'prediction'
                        row['archived_max_abs_difference']=float(np.max(abs(pred-z[key])))
                        if row['archived_max_abs_difference']>5e-6:raise ValueError('C6E native prediction mismatch '+case)
            roll.append(row);write_rows(a.out,roll,vec,grads);print('DONE',case,a.model,kind,row['status'],flush=True)
        arrays['reference_dt4']=e.temporal(q,25,4)
        arrays['bed_reference']=src(q[25],ag) if ag is not None else e.source(q[25],b)
        np.savez_compressed(folder/'fields.npz',**arrays)
        if case in ('prospective_01','hill_center','id_00'):plots(folder,arrays)
    c6.dump(a.out/'summary.json',dict(version=VERSION,configuration=ctx.info,dataset=a.dataset,rows=roll,identity_checks=checks))


def plots(folder,a):
    import matplotlib.pyplot as plt
    v=[x for x in VARIANTS if x+'_bed_response' in a]
    for name,ref in [('field','reference_dt4'),('bed_response','bed_reference')]:
        fields=[a[ref]]+[a[k+'_'+name] for k in v];labels=['Reference']+v
        fig,axs=plt.subplots(3,len(fields),figsize=(3*len(fields),8),layout='constrained',squeeze=False)
        for j,ch in enumerate(('h','hu','hv')):
            lim=max(1e-10,max(float(np.max(abs(f[...,j]))) for f in fields))
            for k,(f,l) in enumerate(zip(fields,labels)):
                ax=axs[j,k];im=ax.imshow(f[...,j].T,origin='lower',extent=(-2.5,2.5,-2.5,2.5),cmap='RdBu_r',vmin=-lim,vmax=lim);ax.set_title(l+' / '+ch);ax.set_xlabel('x');ax.set_ylabel('y')
            fig.colorbar(im,ax=axs[j,:].tolist(),shrink=.8)
        for ext in ('png','pdf'):fig.savefig(folder/f'{name}_comparison.{ext}',dpi=180)
        plt.close(fig)


def report(a):
    import csv
    def read_rows(path):
        with path.open() as f:return list(csv.DictReader(f))
    for filename,keys in [('rollout_metrics.csv',('dataset','model','variant')),('vectorfield_metrics.csv',('dataset','model','variant','diagnostic','channel','region')),('gradient_metrics.csv',('dataset','model','variant','reference','region'))]:
        rows=[]
        for p in a.inputs:
            if not (p/'summary.json').is_file():raise ValueError('incomplete evaluation '+str(p))
            rows+=read_rows(p/filename)
        c6.csvout(a.out/('all_'+filename),rows);groups={}
        id_keys=keys+('case',)+(('time',) if filename=='vectorfield_metrics.csv' else ())
        seen=set()
        for r in rows:
            ident=tuple(r[k] for k in id_keys)
            if ident in seen:raise ValueError('duplicate diagnostic row: '+str(ident))
            seen.add(ident)
            groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
        if filename=='rollout_metrics.csv':
            paired=[]
            for k,rs in groups.items():
                dataset,model,variant=k
                if variant=='native_fd':continue
                base={r['case']:r for r in groups.get((dataset,model,'native_fd'),[])}
                for metric in ('full_rel_l2','perturbation_rel_l2','final_velocity_rel_l2','terrain_effect_rel_l2'):
                    pairs=[]
                    for r in rs:
                        b=base.get(r['case'])
                        if b is None:continue
                        if b['reference_hashes']!=r['reference_hashes']:raise ValueError('reference mismatch '+r['case'])
                        if b['status']==r['status']=='completed' and b.get(metric,'') and r.get(metric,''):
                            pairs.append((float(b[metric]),float(r[metric])))
                    if pairs:
                        v0=statistics.mean(x[0] for x in pairs);v1=statistics.mean(x[1] for x in pairs)
                        paired.append(dict(dataset=dataset,model=model,variant=variant,metric=metric,n_common=len(pairs),native_mean=v0,variant_mean=v1,relative_reduction=(v0-v1)/v0 if v0>1e-12 else None))
            c6.csvout(a.out/'paired_vs_native_fd.csv',paired)
        summary=[]
        for k,rs in groups.items():
            row=dict(zip(keys,k));row['attempted_rows']=len(rs);ok=[r for r in rs if r.get('status','completed')=='completed'];row['completed_rows']=len(ok)
            for metric in ('rel_l2','rmse','cosine','gain','full_rel_l2','perturbation_rel_l2','final_velocity_rel_l2','terrain_effect_rel_l2'):
                vals=[float(r[metric]) for r in ok if r.get(metric,'') not in ('',None)]
                if vals:row['mean_'+metric]=statistics.mean(vals);row['n_'+metric]=len(vals)
            summary.append(row)
        c6.csvout(a.out/filename.replace('.csv','_summary.csv'),summary)
    c6.dump(a.out/'summary.json',dict(version=VERSION,inputs=[str(p) for p in a.inputs],note='Means over available successful rows, counts retained. For failed cases use same-case subsets before claiming paired improvements. Flat zero-reference errors are undefined, not zero. Historical FD/spline targets are numerical proxies.'))


def self_test(a):
    xx,yy=np.meshgrid(X,X,indexing='ij');checks=[]
    def ck(name,val,tol):checks.append(dict(check=name,value=float(val),tolerance=tol,passed=bool(val<=tol)))
    b=2*xx-3*yy;g=np.stack((np.full_like(b,2.),np.full_like(b,-3.)),-1)
    ck('FD linear exact',np.max(abs(fd(b)-g)),1e-12);ck('spline linear exact',np.max(abs(spline(b)-g)),1e-10)
    ck('flat FD',np.max(abs(fd(np.zeros_like(b)))),1e-14);ck('flat spline',np.max(abs(spline(np.zeros_like(b)))),1e-14)
    s=dict(terrain='gaussian',bed_amp=.2,bx=.2,by=-.3,sx=.35,sy=.48,angle=.4);z=analytic_bed(s)
    ck('spline interior derivative relative error',e.stats(spline(z[...,0])[2:-2,2:-2],z[2:-2,2:-2,1:])['rel_l2'],.001)
    ck('analytic restriction consistency',np.max(abs(analytic_bed(s,n=128).reshape(64,2,64,2,3).mean((1,3))-z)),1e-12)
    q=np.ones((64,64,3));ck('geometry source zero depth',np.max(abs(src(q,z[...,1:])[...,0])),0.)
    # Exercise actual scoped external feature substitution with a dummy JAX model;
    # full Flax checkpoint execution is gated by verify_identity in evaluate.
    import jax,jax.numpy as jnp
    def orig(*args,**kwargs):raise RuntimeError('unpatched feature call')
    ge=SimpleNamespace(build_geometry_features=orig)
    class Dummy:
        def apply(self,variables,q,t,b):return ge.build_geometry_features(b,dx=DX,dy=DX)+q
    raw=jax.jit(external_raw(Dummy(),{},jax,jnp,ge));f=jnp.ones((64,64,3));q=jnp.zeros_like(f);bb=jnp.zeros((64,64))
    ck('external features dynamic first call',np.max(abs(np.asarray(raw(q,jnp.float32(0),bb,f))-1)),0.)
    ck('external features dynamic second call',np.max(abs(np.asarray(raw(q,jnp.float32(0),bb,2*f))-2)),0.)
    ck('feature function restored',int(ge.build_geometry_features is not orig),0.)
    c6.csvout(a.out/'checks.csv',checks);c6.dump(a.out/'summary.json',dict(version=VERSION,passed=sum(x['passed'] for x in checks),attempted=len(checks),checks=checks))
    if not all(x['passed'] for x in checks):raise RuntimeError('self-test failure')
    print('SELF TEST PASSED',len(checks))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',required=True,choices=['self-test','evaluate','report']);p.add_argument('--out',type=Path,required=True);p.add_argument('--dataset',choices=['e5','id','paired'],default='e5');p.add_argument('--model',choices=MODELS,default='geo_cfo');p.add_argument('--variants',nargs='+',choices=VARIANTS,default=list(VARIANTS));p.add_argument('--ids',nargs='+');p.add_argument('--inputs',nargs='+',type=Path);p.add_argument('--data',type=Path);p.add_argument('--pyclaw',type=Path);p.add_argument('--prior',type=Path);p.add_argument('--archived',type=Path);p.add_argument('--geo-checkpoint',type=Path);p.add_argument('--id-data',type=Path,default=Path('data/shallow_water_bathy/swe_bathy_64_id.h5'));p.add_argument('--gaussian-data',type=Path,default=Path('data/shallow_water_bathy/gaussian_counterfactual_64.h5'));p.add_argument('--ood-data',type=Path,default=Path('data/shallow_water_bathy/swe_bathy_ood_64.h5'));a=p.parse_args()
    if a.out.exists() and any(a.out.iterdir()):p.error('output folder nonempty; preserve old result and use a new folder')
    if a.mode=='evaluate' and a.dataset=='e5' and not all((a.data,a.pyclaw,a.prior)):p.error('E5 requires --data --pyclaw --prior')
    if a.mode=='report' and not a.inputs:p.error('--inputs required')
    a.out.mkdir(parents=True,exist_ok=True);{'self-test':self_test,'evaluate':evaluate,'report':report}[a.mode](a)

if __name__=='__main__':main()
