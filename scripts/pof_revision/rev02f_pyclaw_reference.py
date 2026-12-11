"""Generate matched PyClaw references for fully wet, small equilibrium perturbations.
Run in swegen; imports the existing generator's Riemann parameter configuration.
The 64^2 reference is a matched numerical reference, not a converged exact solution.
"""
from __future__ import annotations
import argparse, csv, json, sys, time
from pathlib import Path
import numpy as np
import h5py
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from scripts.generate_swe_bathy import configure_riemann_problem_data
from clawpack import pyclaw, riemann

def terrains(x,y,heldout):
    X,Y=np.meshgrid(x,y,indexing='ij')
    def hill(A,xc,yc,sx,sy): return A*np.exp(-.5*((X-xc)/sx)**2-.5*((Y-yc)/sy)**2)
    return {k:np.asarray(v,dtype=np.float32) for k,v in {'flat':np.zeros_like(X),'gaussian':hill(.20,.35,-.20,.45,.45),'double_gaussian':hill(.15,-.70,.25,.30,.30)+hill(.13,.65,-.25,.35,.35),'rotated_ridge':.23*np.exp(-.5*((np.cos(np.pi/4)*X+np.sin(np.pi/4)*Y-.15)/.25)**2),'narrow_gaussian':hill(.32,-.25,.40,.20,.24),'heldout_id':heldout}.items()}

def run(b,q0,times):
    rp=riemann.shallow_bathymetry_fwave_2D
    solver=pyclaw.ClawSolver2D(rp); solver.fwave=True; solver.limiters=pyclaw.limiters.tvd.MC; solver.dimensional_split=True
    for axis in range(2):
        solver.bc_lower[axis]=solver.bc_upper[axis]=pyclaw.BC.extrap
        solver.aux_bc_lower[axis]=solver.aux_bc_upper[axis]=pyclaw.BC.extrap
    domain=pyclaw.Domain([pyclaw.Dimension(-2.5,2.5,b.shape[0],name='x'),pyclaw.Dimension(-2.5,2.5,b.shape[1],name='y')]); state=pyclaw.State(domain,3,1)
    configure_riemann_problem_data(state=state,riemann_solver=rp,gravity=1.,dry_tolerance=1e-6,sea_level=0.)
    state.aux[0,:,:]=b.astype(np.float64); state.q[:,:,:]=np.moveaxis(q0.astype(np.float64),-1,0)
    claw=pyclaw.Controller(); claw.solver=solver; claw.solution=pyclaw.Solution(state,domain); claw.tfinal=float(times[-1]); claw.num_output_times=len(times)-1; claw.keep_copy=True; claw.output_format=None
    start=time.perf_counter(); status=claw.run(); elapsed=time.perf_counter()-start
    if len(claw.frames)!=len(times): raise RuntimeError(f'Unexpected frame count: {len(claw.frames)}; status={status}')
    tt=np.array([float(f.state.t) for f in claw.frames]); ref=np.stack([np.moveaxis(np.asarray(f.state.q,dtype=np.float64),0,-1) for f in claw.frames])
    if not np.allclose(tt,times,atol=1e-8,rtol=0) or not np.array_equal(ref[0],q0.astype(np.float64)): raise RuntimeError('Initial state or output times changed')
    if not np.isfinite(ref).all() or ref[...,0].min()<=0: raise RuntimeError('Invalid reference state')
    return ref,tt,elapsed,{'cfl_desired':float(solver.cfl_desired),'cfl_max':float(solver.cfl_max),'order':int(solver.order),'status':str(status)}

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',required=True,type=Path); p.add_argument('--dataset',type=Path,default=ROOT/'data/shallow_water_bathy/swe_bathy_64_id.h5'); p.add_argument('--cases',nargs='+',default=['gaussian'],choices=['flat','gaussian','double_gaussian','rotated_ridge','narrow_gaussian','heldout_id']); p.add_argument('--eta',nargs='+',type=float,default=[1.5]); p.add_argument('--eps',nargs='+',type=float,default=[1e-4,1e-3,1e-2,1e-1]); p.add_argument('--tfinal',type=float,default=1.); p.add_argument('--output-dt',type=float,default=.02); a=p.parse_args()
    n=round(a.tfinal/a.output_dt) if a.output_dt>0 else 0
    if n<1 or not np.isclose(n*a.output_dt,a.tfinal) or any(e<=0 for e in a.eps): p.error('Positive eps and tfinal multiple of output-dt required')
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False); times=np.arange(n+1)*a.output_dt
    with h5py.File(a.dataset,'r') as f:
        x=np.asarray(f['x'],dtype=np.float64); y=np.asarray(f['y'],dtype=np.float64); heldout=np.asarray(f['test_id']['bathymetry'][0,...,0],dtype=np.float32)
    if x.shape!=(64,) or y.shape!=(64,) or not np.allclose(np.diff(x),5/64) or not np.allclose(np.diff(y),5/64): raise ValueError('Expected 64^2 grid')
    X,Y=np.meshgrid(x,y,indexing='ij'); pulse=np.exp(-.5*(((X+.75)/.30)**2+((Y-.30)/.30)**2)); pulse/=pulse.max(); beds=terrains(x,y,heldout); rows=[]
    for name in a.cases:
        b=beds[name]
        for eta in a.eta:
            for eps in a.eps:
                q0=np.zeros((64,64,3),np.float32); q0[...,0]=np.float32(eta)-b+np.asarray(eps*pulse,dtype=np.float32)
                if q0[...,0].min()<=0: raise ValueError('Initial state not fully wet')
                ref,tt,elapsed,settings=run(b,q0,times); tag=f'{name}_eta{eta:g}_eps{eps:g}'
                np.savez_compressed(out/(tag+'.npz'),reference=ref,time=tt,initial=q0,bathymetry=b,pulse=pulse,eta=eta,epsilon=eps)
                rows.append(dict(case=tag,wall_seconds=elapsed,min_depth=float(ref[...,0].min()),initial_max_perturbation=float(np.max(np.abs(q0[...,0].astype(np.float64)+b-eta))),**settings)); print(rows[-1],flush=True)
                with (out/'reference_metrics.csv').open('w',newline='') as f:
                    w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out/'summary.json').write_text(json.dumps({'cases':rows,'reference':'Classic PyClaw f-wave, MC, dimensional split, extrapolation, Float64; same float32 initial arrays as CFO; matched 64^2 reference, not grid-converged','pulse':'unit sampled peak Gaussian at (-0.75,0.30), sigma=0.30, zero initial momentum'},indent=2))
if __name__=='__main__': main()
