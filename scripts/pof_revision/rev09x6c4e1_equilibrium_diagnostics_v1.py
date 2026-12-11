#!/usr/bin/env python3
"""REV09X6C4E1: audit fitted memory equilibrium without changing solver or tolerance.
Place beside rev09x6c4_memory_closure_v1.py. No retraining, no reference forcing.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import rev09x6c4_memory_closure_v1 as c4

b, fv, a6 = c4.b, c4.fv, c4.a6
TOL = 1e-10
MODELS = ('baseline', 'direct256', 'instantaneous', 'memory', 'memory_reset')


def maximum(x):
    return float(np.max(np.abs(x)))


def save(out, rows, name):
    if rows:
        c4.save(out, rows, name)


def run(out, bed, eq, ts, weights, tau, terrain, eta, model, eps=0.):
    q0 = eq.copy()
    if eps:
        # Deterministic spatial perturbation, no reference data and no clipping.
        x = -2.5 + (np.arange(len(bed)) + .5)*5/len(bed)
        X, Y = np.meshgrid(x, x, indexing='ij')
        z = np.sin(2*np.pi*X/5)*np.cos(4*np.pi*Y/5)
        z -= z.mean()
        q0[...,0] += eps*z/maximum(z)
    w = weights.get('memory' if model == 'memory_reset' else model)
    tt = tau if model.startswith('memory') else None
    reset = model == 'memory_reset'
    k, f, _ = fv.rhs(q0, bed, 5/len(bed), 'hll2')
    if w is None:
        corr = np.zeros_like(q0); outflow = 0.
    else:
        corr, fx, fy, _ = c4.prediction(q0, q0, bed, w, tt is not None)
        outflow = a6.outflow(fx, fy, 5/len(bed))
    row = dict(terrain=terrain, eta=eta, model=model, perturbation=eps,
               initial_fv_rhs_max=maximum(k), initial_closure_rhs_max=maximum(corr),
               initial_total_rhs_max=maximum(k+corr), initial_boundary_outflow=f+outflow,
               tolerance=TOL)
    try:
        q, st, hist = c4.evolve(q0, bed, ts, w, tt, tau, reset=reset)
        drift = np.max(np.abs(q-eq), axis=(1,2,3))
        initial = float(drift[0])
        row.update(st)
        row.update(max_equilibrium_drift=float(drift.max()), final_equilibrium_drift=float(drift[-1]),
                   max_depth_drift=maximum(q[...,0]-eq[...,0]),
                   max_momentum=maximum(q[...,1:]),
                   amplification=float(drift.max()/initial) if initial>0 else None,
                   first_drift_over_tol=float(ts[np.flatnonzero(drift>TOL)[0]]) if np.any(drift>TOL) else None)
        mass_ok=st['relative_mass_defect']<=TOL
        drift_ok=float(drift.max())<=TOL
        row.update(status=('perturbed_completed' if mass_ok else 'mass_failed') if eps else ('passed' if mass_ok and drift_ok else 'failed'),
                   reason='; '.join(s for s, bad in [('mass defect exceeds tolerance',not mass_ok),('equilibrium drift exceeds tolerance',not eps and not drift_ok)] if bad))
        trace=[]
        for i,t in enumerate(ts):
            r=dict(time=float(t),equilibrium_drift=float(drift[i]),depth_drift=maximum(q[i,...,0]-eq[...,0]),momentum_max=maximum(q[i,...,1:]))
            if i: r.update(hist[i-1])
            trace.append(r)
        tag=f'{terrain}_eta{eta:g}_{model}_eps{eps:g}'
        save(out,trace,tag+'_trace.csv')
    except c4.RolloutFailure as e:
        row.update(e.stats,status='integration_failed',reason=str(e))
        tag=f'{terrain}_eta{eta:g}_{model}_eps{eps:g}'
        save(out,e.hist,tag+'_partial_mass.csv')
    print('EQ AUDIT', terrain, eta, model, 'eps=',eps, row['status'],
          'drift=',row.get('max_equilibrium_drift'), 'mass=',row.get('relative_mass_defect'),
          'reason=',row['reason'],flush=True)
    return row


def audit(a, manifest, f, weights):
    tau=float(f['selected']['memory']['tau'])
    if not np.isfinite(tau) or tau<=0: raise ValueError('invalid memory timescale')
    ts=np.arange(round(a.tfinal/.1)+1)*.1
    if not np.isclose(ts[-1],a.tfinal): raise ValueError('tfinal must be multiple of .1')
    rows=[]
    def record(*args,**kwargs):
        row=run(a.out,*args,**kwargs);rows.append(row)
        save(a.out,rows,'equilibrium_diagnostics.csv')
        eqrows=[r for r in rows if r['perturbation']==0]
        memrows=[r for r in eqrows if r['model']=='memory']
        b.write(a.out/'summary.json',dict(version='X6C4E1_v1',tau=tau,tfinal=a.tfinal,tolerance=TOL,
              terrains=a.terrains,etas=a.etas,fit_sha256=b.digest(a.fit/'fit.json') if a.fit else None,
              memory_attempted=len(memrows),memory_passed=sum(r['status']=='passed' for r in memrows),rows=rows))
        return row
    for terrain in a.terrains:
        s=next(v for v in manifest['cases'] if v['terrain']==terrain)
        bed,_=b.initial(s,manifest['coarse'])
        for eta in a.etas:
            eq=b.eq(bed,eta)
            r=record(bed,eq,ts,weights,tau,terrain,eta,'memory')
            if a.controls=='all' or (a.controls=='failed' and r['status']!='passed'):
                for model in MODELS:
                    if model!='memory': record(bed,eq,ts,weights,tau,terrain,eta,model)
                if not a.no_perturb:
                    for model in ('baseline','instantaneous','memory','memory_reset'):
                        record(bed,eq,ts,weights,tau,terrain,eta,model,eps=1e-8)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True);p.add_argument('--fit',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--terrains',nargs='+',choices=b.NAMES,default=list(b.NAMES));p.add_argument('--etas',nargs='+',type=float,default=[1.,1.5,2.])
    p.add_argument('--tfinal',type=float,default=20.);p.add_argument('--controls',choices=('failed','all','none'),default='failed');p.add_argument('--no-perturb',action='store_true')
    a=p.parse_args()
    if a.tfinal<=0: p.error('positive tfinal required')
    if a.out.resolve() in (a.data.resolve(),a.fit.resolve()): p.error('output cannot overwrite inputs')
    manifest=b.check_manifest(a.data);f,w=c4.load_fit(a,manifest)
    if b.digest(a.data/'manifest.json')!=f['training_manifest_sha256']: raise ValueError('training manifest mismatch')
    a.out.mkdir(parents=True,exist_ok=True)
    audit(a,manifest,f,w)
    print('AUDIT COMPLETE: inspect statuses in',a.out/'summary.json',flush=True)

if __name__=='__main__': main()
