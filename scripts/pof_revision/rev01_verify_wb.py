"""REV-01: test the existing fully wet interior SWE residual (not neural rollouts)."""
from __future__ import annotations
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault('JAX_PLATFORMS', 'cpu')
os.environ.setdefault('JAX_ENABLE_X64', 'true')
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
L = 5.0
G = 1.0
GRIDS = [(32,32),(64,64),(128,128),(256,256),(32,64)]
LEVELS = [1.0,1.5,2.0]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def grid(nx, ny):
    dx, dy = L/nx, L/ny
    x = -L/2+(np.arange(nx)+0.5)*dx
    y = -L/2+(np.arange(ny)+0.5)*dy
    X,Y = np.meshgrid(x,y,indexing='ij')
    return X,Y,dx,dy


def terrains(terrain,X,Y):
    P=terrain.TerrainParameters
    configs={
        'gaussian':P(kind='gaussian',amplitude=.20,x_center=.35,y_center=-.20,sigma_x=.45,sigma_y=.45),
        'double_gaussian':P(kind='double_gaussian',amplitude=.15,x_center=-.70,y_center=.25,sigma_x=.30,sigma_y=.30,
                            second_amplitude=.13,second_x_center=.65,second_y_center=-.25,second_sigma_x=.35,second_sigma_y=.35),
        'rotated_ridge':P(kind='ridge',amplitude=.23,x_center=.15,y_center=np.pi/4,sigma_x=.25,sigma_y=1.),
        'narrow_gaussian':P(kind='narrow_gaussian',amplitude=.32,x_center=-.25,y_center=.40,sigma_x=.20,sigma_y=.24)}
    return {'flat':np.zeros_like(X), **{k:terrain.make_bathymetry(X,Y,v) for k,v in configs.items()}}


def naive_residual(physics,q,qt,b,dx,dy):
    fx,fy=physics.swe_bathy_fluxes(q,g=G)
    h=q[:,1:-1,1:-1,0]
    b=b[...,0]
    bx=(b[:,2:,1:-1]-b[:,:-2,1:-1])/(2*dx)
    by=(b[:,1:-1,2:]-b[:,1:-1,:-2])/(2*dy)
    src=jnp.stack([jnp.zeros_like(h),G*h*bx,G*h*by],axis=-1)
    return qt[:,1:-1,1:-1,:]+physics.ddx_center(fx,dx)+physics.ddy_center(fy,dy)+src


def maxabs(a):
    return float(np.max(np.abs(a)))


def rms(a):
    return float(np.sqrt(np.mean(np.asarray(a,dtype=np.float64)**2)))


def momentum(a):
    a=np.asarray(a,dtype=np.float64)
    return np.hypot(a[...,1],a[...,2])


def equilibrium(physics,nx,ny,name,b_np,eta0,dx,dy,dtype):
    b=jnp.asarray(b_np[None,...,None],dtype=dtype)
    q=physics.lake_at_rest_state(b,eta0=eta0)
    if np.dtype(q.dtype)!=np.dtype(dtype):
        raise RuntimeError(f'Expected {dtype}, got {q.dtype}')
    qt=jnp.zeros_like(q)
    h=np.asarray(q[...,0])
    if np.min(h)<=0:
        raise ValueError('Test requires fully wet states')
    wb=np.asarray(physics.swe_bathy_residual(q,qt,b,dx=dx,dy=dy,g=G))
    nv=np.asarray(naive_residual(physics,q,qt,b,dx,dy))
    eta=q[...,0]+b[...,0]
    hxbar=.5*(q[:,2:,1:-1,0]+q[:,:-2,1:-1,0])
    hybar=.5*(q[:,1:-1,2:,0]+q[:,1:-1,:-2,0])
    ix=np.asarray(G*hxbar*(eta[:,2:,1:-1]-eta[:,:-2,1:-1])/(2*dx))
    iy=np.asarray(G*hybar*(eta[:,1:-1,2:]-eta[:,1:-1,:-2])/(2*dy))
    identity=max(maxabs(wb[...,1]-ix),maxabs(wb[...,2]-iy))
    tol=32*np.finfo(dtype).eps*max(1.,G*float(np.max(h))**2)/min(dx,dy)
    wm,nm=maxabs(wb),maxabs(nv)
    mass=maxabs(wb[...,0])
    passed=bool(np.isfinite(wb).all() and np.isfinite(nv).all() and wm<=tol and identity<=tol and mass==0.)
    row=dict(terrain=name,nx=nx,ny=ny,dx=dx,dy=dy,eta0=eta0,precision=np.dtype(dtype).name,
             min_depth=float(np.min(h)),eta_initial_error=maxabs(np.asarray(eta)-eta0),
             naive_max_abs=nm,wb_max_abs=wm,naive_rms=rms(nv),wb_rms=rms(wb),
             naive_momentum_max=float(momentum(nv).max()),wb_momentum_max=float(momentum(wb).max()),
             wb_mass_residual_max=mass,identity_error=identity,roundoff_tolerance=float(tol),passed=passed)
    print(f'{nx:3d}x{ny:<3d} {name:18s} eta={eta0:.1f} {np.dtype(dtype).name:7s} naive={nm:.3e} WB={wm:.3e} {"PASS" if passed else "FAIL"}',flush=True)
    return row,nv,wb


def smooth(physics,n):
    X,Y,dx,dy=grid(n,n)
    k=2*np.pi/L
    h=1.5+.10*np.sin(k*X)*np.cos(k*Y)
    b=.20+.07*np.cos(k*X)*np.sin(k*Y)
    hx=.10*k*np.cos(k*X)*np.cos(k*Y)
    hy=-.10*k*np.sin(k*X)*np.sin(k*Y)
    bx=-.07*k*np.sin(k*X)*np.sin(k*Y)
    by=.07*k*np.cos(k*X)*np.cos(k*Y)
    z=np.zeros_like(h)
    q=jnp.asarray(np.stack([h,z,z],axis=-1)[None],dtype=jnp.float64)
    bathy=jnp.asarray(b[None,...,None],dtype=jnp.float64)
    qt=jnp.zeros_like(q)
    exact=np.stack([z,G*h*(hx+bx),G*h*(hy+by)],axis=-1)[None,1:-1,1:-1,:]
    wb=np.asarray(physics.swe_bathy_residual(q,qt,bathy,dx=dx,dy=dy,g=G))[...,1:]-exact[...,1:]
    nv=np.asarray(naive_residual(physics,q,qt,bathy,dx,dy))[...,1:]-exact[...,1:]
    return dict(nx=n,dx=dx,wb_l2_error=rms(wb),naive_l2_error=rms(nv),wb_linf_error=maxabs(wb),naive_linf_error=maxabs(nv))


def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def save(fig,out,name):
    fig.savefig(out/f'{name}.png',dpi=300,bbox_inches='tight')
    fig.savefig(out/f'{name}.pdf',bbox_inches='tight')
    plt.close(fig)


def plots(rows,convergence,example,out):
    plt.rcParams.update({'font.size':12,'axes.labelsize':12,'axes.titlesize':13,'legend.fontsize':10,'pdf.fonttype':42})
    grids=[32,64,128,256]
    fig,ax=plt.subplots(figsize=(8,5))
    for precision,ls in [('float32','--'),('float64','-')]:
        for key,label,mark in [('naive_max_abs','Conventional','o'),('wb_max_abs','Balanced','s')]:
            values=[max(r[key] for r in rows if r['nx']==r['ny']==n and r['precision']==precision and r['terrain']!='flat') for n in grids]
            ax.loglog(grids,np.maximum(values,1e-18),marker=mark,linestyle=ls,label=f'{label} ({precision})')
    ax.set(xlabel='Grid resolution N',ylabel='Maximum absolute residual',title='Lake-at-rest residual verification')
    ax.set_xticks(grids); ax.set_xticklabels(list(map(str,grids))); ax.grid(True,which='both',alpha=.25); ax.legend()
    save(fig,out,'01_equilibrium_residual_vs_resolution')
    nv,wb,dx,dy=example
    fields=[momentum(nv)[0],momentum(wb)[0]]
    vmax=max(float(f.max()) for f in fields) or 1e-30
    fig,axs=plt.subplots(1,2,figsize=(10,4.5),constrained_layout=True)
    for ax,f,label in zip(axs,fields,['Conventional source','Well-balanced source']):
        im=ax.imshow(f.T,origin='lower',extent=[-2.5+dx,2.5-dx,-2.5+dy,2.5-dy],vmin=0,vmax=vmax,cmap='viridis')
        ax.set(xlabel='x',ylabel='y',title=f'{label}\nmax = {f.max():.3e}')
    fig.colorbar(im,ax=axs.tolist(),label='Momentum residual magnitude',shrink=.85)
    save(fig,out,'02_gaussian_residual_fields')
    fig,ax=plt.subplots(figsize=(7.5,5))
    dx=np.array([r['dx'] for r in convergence]); wb=np.array([r['wb_l2_error'] for r in convergence]); nv=np.array([r['naive_l2_error'] for r in convergence])
    ax.loglog(dx,wb,'o-',label='Well-balanced residual'); ax.loglog(dx,nv,'s-',label='Conventional residual'); ax.loglog(dx,wb[0]*(dx/dx[0])**2,'k--',label='Second-order reference')
    ax.set(xlabel='Grid spacing',ylabel='RMS momentum residual error',title='Manufactured smooth-state consistency'); ax.grid(True,which='both',alpha=.25); ax.legend()
    save(fig,out,'03_smooth_state_convergence')


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    physics_path=ROOT/'utils/physics_swe_bathy.py'; terrain_path=ROOT/'utils/bathymetry.py'
    if not physics_path.is_file() or not terrain_path.is_file():
        p.error(f'Expected project root at {ROOT}. Place script in scripts/pof_revision/.')
    physics=load_module('pof_existing_physics',physics_path); terrain=load_module('pof_existing_bathymetry',terrain_path)
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    print('REV-01 — devices:',jax.devices(),'x64:',jax.config.read('jax_enable_x64'),flush=True)
    rows=[]; example=None
    for nx,ny in GRIDS:
        X,Y,dx,dy=grid(nx,ny)
        for name,b in terrains(terrain,X,Y).items():
            for eta in LEVELS:
                for dtype in [np.float32,np.float64]:
                    row,nv,wb=equilibrium(physics,nx,ny,name,b,eta,dx,dy,dtype); rows.append(row)
                    if (nx,ny,name,eta,dtype)==(64,64,'gaussian',1.5,np.float64):
                        example=(nv,wb,dx,dy)
    write_csv(out/'equilibrium_verification.csv',rows)
    conv=[smooth(physics,n) for n in [32,64,128,256]]
    for i,r in enumerate(conv):
        for prefix in ['wb','naive']:
            r[f'{prefix}_observed_order']=None if i==0 else float(np.log(conv[i-1][f'{prefix}_l2_error']/r[f'{prefix}_l2_error'])/np.log(conv[i-1]['dx']/r['dx']))
    write_csv(out/'smooth_consistency.csv',conv)
    failed=[r for r in rows if not r['passed']]
    order=conv[-1]['wb_observed_order']; consistency=bool(np.isfinite(order) and 1.8<=order<=2.2)
    summary=dict(total_equilibrium_tests=len(rows),passed_equilibrium_tests=len(rows)-len(failed),failed_equilibrium_tests=len(failed),
                 float64_max_wb_residual=max(r['wb_max_abs'] for r in rows if r['precision']=='float64'),
                 float32_max_wb_residual=max(r['wb_max_abs'] for r in rows if r['precision']=='float32'),
                 max_naive_residual=max(r['naive_max_abs'] for r in rows),final_wb_convergence_order=order,
                 final_naive_convergence_order=conv[-1]['naive_observed_order'],smooth_consistency_pass=consistency,
                 overall_pass=not failed and consistency,failed_cases=failed,
                 source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in [physics_path,terrain_path]},
                 scope='Fully wet lake-at-rest interior residual and smooth zero-momentum spatial consistency; no neural rollout or boundary conservation guarantee.')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    plots(rows,conv,example,out)
    print(json.dumps(summary,indent=2),'\nResults:',out,flush=True)
    return 0 if summary['overall_pass'] else 1


if __name__=='__main__':
    sys.exit(main())
