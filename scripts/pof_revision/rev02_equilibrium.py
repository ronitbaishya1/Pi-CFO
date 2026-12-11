"""REV-02: restore the submitted 64^2 PI-CFO and audit its equilibrium dynamics.

CPU/float32 inference; no training, checkpoint saving, time clipping by default,
or state correction. Outputs are written to a new directory only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('JAX_ENABLE_X64', 'false')

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax.training.train_state import TrainState
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from models.geometry_ufno import GeometryUFNO2d
from utils.checkpoints import load_train_state

DEFAULT_CKPT = ROOT / 'checkpoints/rollout_stable/geometry_ufno/res64/K2_lamroll_0p1_lamhf_0/seed0/best'
DEFAULT_DATA = ROOT / 'data/shallow_water_bathy/swe_bathy_64_id.h5'
N = 64
DX = DY = 5.0 / N
G = 1.0
CHANNELS = ('h', 'hu', 'hv')
TIMES = (0., .25, .5, .75, 1., 2., 5., 10., 20.)
TERRAIN_NAMES = ('flat', 'gaussian', 'double_gaussian', 'rotated_ridge', 'narrow_gaussian', 'heldout_id')


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['reproduce', 'field', 'rollout'], required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, default=DEFAULT_CKPT, help='Path to existing best manager directory')
    p.add_argument('--step', type=int, default=180)
    p.add_argument('--dataset', type=Path, default=DEFAULT_DATA)
    p.add_argument('--samples', type=int, default=1, help='Number of test_id trajectories for reproduce mode; use 6 for full test split')
    p.add_argument('--cases', nargs='+', choices=TERRAIN_NAMES, default=['gaussian'])
    p.add_argument('--eta', nargs='+', type=float, default=[1.5])
    p.add_argument('--tfinal', type=float, default=1.)
    p.add_argument('--output-dt', type=float, default=.02)
    p.add_argument('--substeps', type=int, default=4)
    p.add_argument('--time-policy', choices=['absolute', 'clamp'], default='absolute', help='Clamp is a separate diagnostic, not the original model')
    p.add_argument('--max-abs-state', type=float, default=100., help='Numerical blow-up guard, not a physical acceptance threshold')
    p.add_argument('--progress-every', type=int, default=25)
    return p.parse_args()


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False), encoding='utf-8')


def csv_write(path, rows):
    if not rows:
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def finite_number(x):
    x = float(x)
    return x if np.isfinite(x) else None


def sync(x):
    return np.asarray(jax.device_get(x))


def load_model(args):
    # Inference architecture verified against the saved experiment_configuration.txt.
    best = args.checkpoint.expanduser().resolve()
    if not (best / str(args.step)).is_dir():
        raise FileNotFoundError(f'Checkpoint step not found: {best / str(args.step)}')
    model = GeometryUFNO2d(num_channels=3, modes1=12, modes2=12,
                         width=64, num_blocks=4, num_u_blocks=2,
                         geometry_width=16, geometry_depth=2,
                         dx=DX, dy=DY, use_time=True)
    # Same target TrainState structure as train.init_cfo_train_state.
    q = jnp.ones((1, N, N, 3), dtype=jnp.float32)
    b = jnp.ones((1, N, N, 1), dtype=jnp.float32)
    t = jnp.ones((1,), dtype=jnp.float32)
    variables = model.init(jax.random.PRNGKey(0), q, t, b)
    target = TrainState.create(apply_fn=model.apply, params=variables['params'],
                               tx=optax.adam(learning_rate=1e-5, b1=.9, b2=.99))
    state = load_train_state(target, str(best.parent), prefix=best.name, step=args.step)
    # Reject unexpected parameter shapes/dtypes instead of proceeding with random weights.
    template = jax.tree_util.tree_leaves(target.params)
    restored = jax.tree_util.tree_leaves(state.params)
    if len(template) != len(restored) or any(a.shape != b.shape for a,b in zip(template,restored)):
        raise RuntimeError('Restored parameter shapes do not match the submitted architecture')
    if any(not np.isfinite(sync(x)).all() for x in restored):
        raise RuntimeError('Nonfinite restored parameters')
    sha = hashlib.sha256()
    for x in restored:
        a = np.ascontiguousarray(sync(x))
        sha.update(str(a.shape).encode()); sha.update(str(a.dtype).encode()); sha.update(a.tobytes())
    info = dict(checkpoint=str(best), checkpoint_step=args.step, restored_state_step=int(sync(state.step)),
                parameter_count=int(sum(x.size for x in restored)), parameter_sha256=sha.hexdigest(),
                parameter_dtypes=sorted(set(str(x.dtype) for x in restored)))
    print('Restored:', json.dumps(info, indent=2), flush=True)
    return model, state.params, info


def make_functions(model, params, substeps, policy):
    # CFO._model_apply calls precisely model.apply({'params': params}, q, t, b).
    def velocity(q, t, b):
        tt = jnp.clip(t, 0., 1.) if policy == 'clamp' else t
        return model.apply({'params': params}, q, jnp.full((q.shape[0],), tt, dtype=jnp.float32), b)

    @jax.jit
    def field(q, t, b):
        return velocity(q, t, b)

    @jax.jit
    def interval(q, t, dt, b):
        h = dt / substeps
        def body(i, qi):
            ti = t + i * h
            k1 = velocity(qi, ti, b)
            k2 = velocity(qi + .5*h*k1, ti + .5*h, b)
            k3 = velocity(qi + .5*h*k2, ti + .5*h, b)
            k4 = velocity(qi + h*k3, ti + h, b)
            return qi + h/6. * (k1 + 2*k2 + 2*k3 + k4)
        return jax.lax.fori_loop(0, substeps, body, q)
    return field, interval


def read_test(args):
    with h5py.File(args.dataset, 'r') as f:
        g = f['test_id']
        k = g['q'].shape[0]
        count = min(args.samples, k) if args.mode == 'reproduce' else 1
        if count < 1: raise ValueError('samples must be positive')
        q = np.asarray(g['q'][:count], dtype=np.float32)
        b = np.asarray(g['bathymetry'][:count], dtype=np.float32)
        t = np.asarray(g['time'], dtype=np.float32)
        if t.ndim == 2: t = t[:count]
        if t.ndim == 1: t = np.broadcast_to(t, q.shape[:2]).copy()
        x = np.asarray(f['x'], dtype=np.float64)
        y = np.asarray(f['y'], dtype=np.float64)
    if q.shape[2:] != (N,N,3) or b.shape[1:] != (N,N,1) or t.shape != q.shape[:2]:
        raise ValueError(f'Unexpected dataset layout: q={q.shape}, b={b.shape}, t={t.shape}')
    if x.shape != (N,) or y.shape != (N,):
        raise ValueError(f'Unexpected grid axes {x.shape}, {y.shape}')
    if not (np.allclose(np.diff(x), DX, atol=1e-6) and np.allclose(np.diff(y), DY, atol=1e-6)):
        raise ValueError('Dataset spacing differs from submitted 5/64 geometry')
    if not np.allclose(t[:,0],0.) or not np.allclose(t[:,-1],1.) or not np.all(np.diff(t,axis=1)>0):
        raise ValueError('Expected original training time interval [0,1]')
    return q,b,t,x,y,k


def savefig(fig, out, stem):
    fig.tight_layout()
    fig.savefig(out/(stem+'.png'), dpi=220, bbox_inches='tight')
    fig.savefig(out/(stem+'.pdf'), bbox_inches='tight')
    plt.close(fig)


def terrain_cases(x,y,heldout):
    X,Y = np.meshgrid(x,y,indexing='ij')
    def hill(A,xc,yc,sx,sy):
        return A*np.exp(-.5*((X-xc)/sx)**2-.5*((Y-yc)/sy)**2)
    return {name: np.asarray(b, dtype=np.float32) for name,b in {
        'flat': np.zeros_like(X),
        'gaussian': hill(.20,.35,-.20,.45,.45),
        'double_gaussian': hill(.15,-.70,.25,.30,.30)+hill(.13,.65,-.25,.35,.35),
        'rotated_ridge': .23*np.exp(-.5*((np.cos(np.pi/4)*X+np.sin(np.pi/4)*Y-.15)/.25)**2),
        'narrow_gaussian': hill(.32,-.25,.40,.20,.24),
        'heldout_id': heldout[...,0],
    }.items()}


def equilibrium(b,eta):
    q=np.zeros((N,N,3),dtype=np.float32)
    q[...,0]=np.float32(eta)-b
    if not np.isfinite(q).all() or q[...,0].min()<=0:
        raise ValueError(f'Not a fully wet equilibrium: eta={eta}')
    return jnp.asarray(q[None]), jnp.asarray(b[None,...,None])


def reproduce(args,out,interval,data):
    q,b,t,_,_,total=data
    rows=[]; curves=[]; first_t=None; elapsed=[]
    for i in range(len(q)):
        state=jnp.asarray(q[i:i+1,0]); bed=jnp.asarray(b[i:i+1]); pred=[sync(state)[0]]
        start=time.perf_counter()
        for k in range(1,q.shape[1]):
            tic=time.perf_counter()
            state=interval(state,jnp.float32(t[i,k-1]),jnp.float32(t[i,k]-t[i,k-1]),bed)
            p=sync(state)[0]
            sec=time.perf_counter()-tic
            if first_t is None: first_t=sec
            else: elapsed.append(sec)
            if not np.isfinite(p).all(): raise RuntimeError(f'Nonfinite state in sample {i}, interval {k}')
            pred.append(p)
        pred=np.asarray(pred,dtype=np.float64); ref=q[i].astype(np.float64)
        err=pred-ref
        rel=lambda a,d: float(np.sqrt(np.mean(d*d))/(np.sqrt(np.mean(a*a))+1e-8))
        row={'sample':i,'rel_l2':rel(ref,err),'rmse':float(np.sqrt(np.mean(err*err))),
             'h_rel_l2':rel(ref[...,0],err[...,0]),'hu_rel_l2':rel(ref[...,1],err[...,1]),'hv_rel_l2':rel(ref[...,2],err[...,2]),
             'final_mass_drift':float(abs(pred[-1,...,0].sum()-pred[0,...,0].sum())/abs(pred[0,...,0].sum())),
             'wall_seconds':time.perf_counter()-start}
        rows.append(row)
        curve=np.sqrt(np.mean(err*err,axis=(1,2,3)))/(np.sqrt(np.mean(ref*ref,axis=(1,2,3)))+1e-8)
        curves.append(curve)
        print('Reproduction sample',i,row,flush=True); csv_write(out/'reproduction.csv',rows)
        if i==0:
            np.savez_compressed(out/'sample0_fields.npz', prediction=pred.astype(np.float32), reference=q[i], bathymetry=b[i], time=t[i])
            fig,axs=plt.subplots(1,3,figsize=(11,3.7)); p=pred[-1,...,0]; r=ref[-1,...,0]; lo=min(p.min(),r.min()); hi=max(p.max(),r.max())
            for ax,a,title in zip(axs,[r,p,p-r],['PyClaw h','CFO h','CFO − PyClaw']):
                im=ax.imshow(a.T,origin='lower',extent=(-2.5,2.5,-2.5,2.5),**({'vmin':lo,'vmax':hi} if title!='CFO − PyClaw' else {'cmap':'RdBu_r','vmin':-max(abs(a).max(),1e-12),'vmax':max(abs(a).max(),1e-12)})); ax.set_title(title); fig.colorbar(im,ax=ax,shrink=.75)
            savefig(fig,out,'02A_final_depth_comparison')
    fig,ax=plt.subplots(figsize=(7,4));
    for i,c in enumerate(curves): ax.plot(t[i],c,label=f'Test {i}')
    ax.set(xlabel='Time',ylabel='Relative state L2 error'); ax.grid(alpha=.3); ax.legend(); savefig(fig,out,'02A_reproduction_error')
    mean=float(np.mean([r['rel_l2'] for r in rows])); full=len(q)==total
    summary={'samples_run':len(q),'test_split_size':total,'mean_per_trajectory_rel_l2':mean,
             'mean_final_mass_drift':float(np.mean([r['final_mass_drift'] for r in rows])),
             'preprint_reported_rel_l2':.015235,'preprint_reported_mass_drift':.001076,
             'full_split_difference_from_reported_rel_l2':mean-.015235 if full else None,
             'first_interval_seconds_including_compilation':first_t,
             'median_warm_interval_seconds':float(np.median(elapsed)) if elapsed else None,
             'note':'Only full test split is comparable to the manuscript; check exact original aggregation and data before declaring reproduction. Timing is CPU diagnostic, not final benchmark.'}
    dump(out/'summary.json',summary); print(json.dumps(summary,indent=2),flush=True)


def field_test(args,out,field,cases):
    rows=[]
    for name in args.cases:
        for eta in args.eta:
            q,b=equilibrium(cases[name],eta)
            for t in TIMES:
                tic=time.perf_counter(); v=sync(field(q,jnp.float32(t),b))[0]; sec=time.perf_counter()-tic
                interior=v[1:-1,1:-1]; border=np.ones(v.shape[:2],bool); border[1:-1,1:-1]=False
                row={'terrain':name,'eta':eta,'time':t,'in_training_time':t<=1.,'finite':bool(np.isfinite(v).all()),
                     'max_abs':finite_number(np.max(np.abs(v))),'rms':finite_number(np.sqrt(np.mean(v.astype(np.float64)**2))),
                     'interior_max_abs':finite_number(np.max(np.abs(interior))), 'boundary_max_abs':finite_number(np.max(np.abs(v[border]))),
                     **{f'{c}_max_abs':finite_number(np.max(np.abs(v[...,i]))) for i,c in enumerate(CHANNELS)},
                     'instant_mass_rate':finite_number(v[...,0].astype(np.float64).sum()*DX*DY),'seconds':sec}
                rows.append(row); csv_write(out/'equilibrium_vector_field.csv',rows)
                print(name,eta,t,row['max_abs'],flush=True)
                if eta==args.eta[0] and t in (0.,1.,20.):
                    np.savez_compressed(out/f'field_{name}_eta{eta:g}_t{t:g}.npz',velocity=v,bathymetry=cases[name],state=sync(q)[0])
    for eta in args.eta:
        fig,ax=plt.subplots(figsize=(8,4.7))
        for name in args.cases:
            rr=[r for r in rows if r['terrain']==name and r['eta']==eta]
            ax.semilogy([r['time'] for r in rr],[max(r['max_abs'],1e-18) if r['max_abs'] is not None else np.nan for r in rr],'o-',label=name)
        ax.axvline(1,color='k',ls='--',lw=1,label='Training time limit'); ax.set(xlabel='Absolute time',ylabel='Max |learned vector field|'); ax.grid(alpha=.3); ax.legend(fontsize=8); savefig(fig,out,f'02B_field_eta{eta:g}')
    def max_finite(rr):
        v=[r['max_abs'] for r in rr if r['max_abs'] is not None]; return max(v) if v else None
    summary={'cases':len(rows),'nonfinite_cases':sum(not r['finite'] for r in rows),
             'max_in_training_time':max_finite([r for r in rows if r['time']<=1]),
             'max_outside_training_time':max_finite([r for r in rows if r['time']>1]),
             'exact_equilibrium_observed_on_all_samples':all(r['max_abs']==0. for r in rows),
             'note':'Fixed-state evaluations only. Nonzero values show the sampled equilibrium is not exactly stationary; finite tests cannot prove exact preservation.'}
    dump(out/'summary.json',summary); print(json.dumps(summary,indent=2),flush=True)


def measure(q,b,eta,m0,t,sec):
    z=q.astype(np.float64); h=z[...,0]; mom=z[...,1:]; eta_err=h+b.astype(np.float64)-eta
    return {'time':float(t),'eta_linf':finite_number(np.max(np.abs(eta_err))), 'eta_rms':finite_number(np.sqrt(np.mean(eta_err**2))),
            'momentum_linf':finite_number(np.sqrt(np.sum(mom*mom,axis=-1)).max()),
            'mass_rel_drift':finite_number(abs(h.sum()*DX*DY-m0)/abs(m0)),
            'min_depth':finite_number(h.min()),'kinetic_energy':finite_number(.5*np.sum(np.sum(mom*mom,axis=-1)/h)*DX*DY) if np.all(h>0) else None,
            'state_max_abs':finite_number(np.abs(z).max()),'finite':bool(np.isfinite(z).all()),'interval_seconds':sec}


def rollout(args,out,interval,cases):
    if args.tfinal<=0 or args.output_dt<=0: raise ValueError('Positive tfinal and output-dt required')
    n=int(round(args.tfinal/args.output_dt))
    if n<1 or not np.isclose(n*args.output_dt,args.tfinal): raise ValueError('tfinal must be a multiple of output-dt')
    summaries=[]
    for name in args.cases:
        for eta in args.eta:
            q,b=equilibrium(cases[name],eta); bed=cases[name]; initial=sync(q)[0]; m0=initial[...,0].astype(np.float64).sum()*DX*DY
            case=out/f'{name}_eta{eta:g}'; case.mkdir()
            rows=[measure(initial,bed,eta,m0,0.,0.)]; snapshots=[initial]; snap_times=[0.]; csv_write(case/'history.csv',rows)
            last_valid=initial; status='completed'; timings=[]; first=None; tic_all=time.perf_counter()
            # Save snapshots at 0, 0.25, 0.5, 1, 2, 5, 10, 20 and final (nearest output index).
            wanted={int(round(x/args.output_dt)) for x in (0,.25,.5,1,2,5,10,20,args.tfinal) if x<=args.tfinal}
            for i in range(1,n+1):
                tic=time.perf_counter(); q=interval(q,jnp.float32((i-1)*args.output_dt),jnp.float32(args.output_dt),b); p=sync(q)[0]; sec=time.perf_counter()-tic
                if first is None: first=sec
                else: timings.append(sec)
                r=measure(p,bed,eta,m0,i*args.output_dt,sec); rows.append(r)
                if not r['finite']: status='nonfinite'; break
                if r['min_depth']<=0: status='nonpositive_depth'; break
                if r['state_max_abs']>args.max_abs_state: status='blowup_guard'; break
                last_valid=p
                if i in wanted: snapshots.append(p.copy()); snap_times.append(i*args.output_dt)
                if i%args.progress_every==0 or i==n:
                    print(f'{name} eta={eta:g} {i}/{n} t={i*args.output_dt:g} eta_error={r["eta_linf"]:.4e} momentum={r["momentum_linf"]:.4e} elapsed={time.perf_counter()-tic_all:.1f}s',flush=True)
                    csv_write(case/'history.csv',rows)
            csv_write(case/'history.csv',rows)
            last_t=rows[-1]['time'] if status=='completed' else rows[-2]['time']
            if snap_times[-1]!=last_t: snapshots.append(last_valid); snap_times.append(last_t)
            np.savez_compressed(case/'snapshots.npz',states=np.asarray(snapshots),times=snap_times,bathymetry=bed,eta=eta)
            fig,axs=plt.subplots(2,2,figsize=(10,7)); tt=[r['time'] for r in rows]
            for ax,key,label in zip(axs.flat,['eta_linf','momentum_linf','mass_rel_drift','min_depth'],['Max free-surface error','Max momentum magnitude','Relative mass drift','Minimum water depth']):
                yy=[r[key] if r[key] is not None else np.nan for r in rows]
                if key!='min_depth': ax.semilogy(tt,np.maximum(yy,1e-18))
                else: ax.plot(tt,yy)
                if args.tfinal>1: ax.axvline(1,color='k',ls='--',lw=1)
                ax.set(xlabel='Time',ylabel=label); ax.grid(alpha=.25)
            fig.suptitle(f'{name}, eta={eta:g} — {status}'); savefig(fig,case,'02C_equilibrium_history')
            fig,axs=plt.subplots(1,3,figsize=(11,3.7)); e0=initial[...,0].astype(np.float64)+bed-eta; ef=last_valid[...,0].astype(np.float64)+bed-eta; lim=max(abs(e0).max(),abs(ef).max(),1e-12)
            for ax,a,title in zip(axs,[bed,e0,ef],['Bathymetry','Initial free-surface error',f'Error at t={last_t:g}']):
                im=ax.imshow(a.T,origin='lower',extent=(-2.5,2.5,-2.5,2.5),**({'cmap':'terrain'} if title=='Bathymetry' else {'cmap':'RdBu_r','vmin':-lim,'vmax':lim})); ax.set_title(title); fig.colorbar(im,ax=ax,shrink=.75)
            savefig(fig,case,'02C_equilibrium_fields')
            summary={'terrain':name,'eta':eta,'status':status,'requested_tfinal':args.tfinal,'last_attempt_time':rows[-1]['time'],'last_valid_time':last_t,
                     'max_eta_error':max(r['eta_linf'] for r in rows if r['eta_linf'] is not None),
                     'max_momentum':max(r['momentum_linf'] for r in rows if r['momentum_linf'] is not None),
                     'max_mass_drift':max(r['mass_rel_drift'] for r in rows if r['mass_rel_drift'] is not None),
                     'min_depth':min(r['min_depth'] for r in rows if r['min_depth'] is not None),
                     'first_interval_seconds':first,'median_warm_interval_seconds':float(np.median(timings)) if timings else None,
                     'wall_seconds':time.perf_counter()-tic_all,'attempted_vector_field_evaluations':(len(rows)-1)*args.substeps*4}
            dump(case/'summary.json',summary); summaries.append(summary); csv_write(out/'rollout_summary.csv',summaries); print(json.dumps(summary,indent=2),flush=True)
    dump(out/'summary.json',{'cases':summaries,'note':'Analytic fully wet lake-at-rest is the exact steady reference. A completed run does not imply equilibrium preservation. No depth clipping, state projection or time resetting performed unless separately labelled clamp diagnostic.'})


def main():
    args=arguments()
    if args.substeps<1 or args.progress_every<1 or args.samples<1 or args.max_abs_state<=0: raise ValueError('Invalid numerical options')
    if args.mode=='reproduce' and args.time_policy!='absolute': raise ValueError('Reproduction requires absolute time')
    jax.config.update('jax_enable_x64',False)
    plt.rcParams.update({'font.size':11,'pdf.fonttype':42})
    out=args.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    print('Devices:',jax.devices(), 'Float64 enabled:',jax.config.read('jax_enable_x64'),flush=True)
    data=read_test(args)
    model,params,info=load_model(args)
    dump(out/'configuration.json',{**info,'arguments':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                                    'grid':[N,N],'dx':DX,'dy':DY,'gravity':G,'jax_version':jax.__version__,'devices':[str(x) for x in jax.devices()], 'precision':'float32'})
    field,interval=make_functions(model,params,args.substeps,args.time_policy)
    cases=terrain_cases(data[3],data[4],data[1][0])
    if args.mode=='reproduce': reproduce(args,out,interval,data)
    elif args.mode=='field': field_test(args,out,field,cases)
    else: rollout(args,out,interval,cases)
    print('Outputs:',out,flush=True)

if __name__=='__main__':
    main()
