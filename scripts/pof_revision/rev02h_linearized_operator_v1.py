#!/usr/bin/env python3
"""REV-02H H1-H6: frozen Geometry-U-FNO tangent audit; no training.
Use existing cfo-metal313 with JAX_PLATFORMS=cpu or mps.  CPU is authoritative
until MPS JVP is validated. All numerical metrics are calculated on host in
float64; network and AD remain float32. No pandas or TensorFlow needed.
"""
from __future__ import annotations
import argparse, csv, importlib.machinery, json, os, sys, time, types
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
EXPECTED='f210ce52d4f0ad924078ac8e05581acc977683e2454e68de7db049baba864213'
CHANNELS=('h','hu','hv')

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False),encoding='utf-8')

def write_csv(path,rows):
    if not rows: return
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)

def norm(a): return float(np.linalg.norm(np.asarray(a,dtype=np.float64).ravel()))

def stats(y,r):
    y=np.asarray(y,dtype=np.float64); r=np.asarray(r,dtype=np.float64)
    yn,rn=norm(y),norm(r); en=norm(y-r)
    return dict(rel_l2=en/rn if rn>1e-12 else None,
                cosine=float(np.clip(np.vdot(y.ravel(),r.ravel()).real/(yn*rn),-1,1)) if min(yn,rn)>1e-12 else None,
                norm_ratio=yn/rn if rn>1e-12 else None,
                rmse=float(np.sqrt(np.mean((y-r)**2))),max_abs=float(np.max(np.abs(y-r))),
                neural_norm=yn,reference_norm=rn)

def direction_bank(x,y,mode):
    X,Y=np.meshgrid(x,y,indexing='ij'); z=np.zeros_like(X)
    bank={}
    def add(name,ch,p,px,py,kind,k=0):
        scale=np.max(np.abs(p)); p=p/scale; px=px/scale; py=py/scale
        v=np.zeros((*p.shape,3)); vx=v.copy(); vy=v.copy()
        v[...,ch]=p; vx[...,ch]=px; vy[...,ch]=py
        bank[name]=(v.astype(np.float32),vx,vy,kind,k,ch)
    pulse=np.exp(-.5*(((X+.75)/.30)**2+((Y-.30)/.30)**2))
    for ch in range(3):
        add('gaussian_'+CHANNELS[ch],ch,pulse,-(X+.75)/.30**2*pulse,-(Y-.30)/.30**2*pulse,'gaussian')
    if mode=='smoke':
        k=2*np.pi/5
        add('fourier_h_x_k1',0,np.sin(k*X),k*np.cos(k*X),z,'fourier',1)
        return bank
    for k in (1,2,4,8):
        w=2*np.pi*k/5
        # Independent depth and longitudinal/transverse momentum directions.
        for axis in ('x','y'):
            s=np.sin(w*(X if axis=='x' else Y)); c=w*np.cos(w*(X if axis=='x' else Y))
            for ch in range(3):
                add(f'fourier_{CHANNELS[ch]}_{axis}_k{k}',ch,s,c if axis=='x' else z,c if axis=='y' else z,'fourier',k)
    add('constant_h',0,np.ones_like(X),z,z,'null')
    return bank

def references(v,vx,vy,h0,dx,dy):
    """Continuum tangent sampled on cells; discrete WB tangent on interior.
    Ideal lake-at-rest: differentiate pressure/source combined form from REV-01.
    Boundary closure is intentionally not inferred from the interior stencil.
    """
    v=np.asarray(v,dtype=np.float64); h0=np.asarray(h0,dtype=np.float64)
    exact=np.stack([-vx[...,1]-vy[...,2],-h0*vx[...,0],-h0*vy[...,0]],axis=-1)
    ddx=(v[2:,1:-1,:]-v[:-2,1:-1,:])/(2*dx)
    ddy=(v[1:-1,2:,:]-v[1:-1,:-2,:])/(2*dy)
    hx=.5*(h0[2:,1:-1]+h0[:-2,1:-1]); hy=.5*(h0[1:-1,2:]+h0[1:-1,:-2])
    discrete=np.stack([-ddx[...,1]-ddy[...,2],-hx*ddx[...,0],-hy*ddy[...,0]],axis=-1)
    return exact,discrete

def bootstrap():
    sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(Path(__file__).resolve().parent))
    if 'utils' not in sys.modules:
        u=types.ModuleType('utils'); u.__package__='utils'; u.__path__=[str(ROOT/'utils')]
        u.__file__=str(ROOT/'utils/__init__.py'); u.__spec__=importlib.machinery.ModuleSpec('utils',loader=None,is_package=True)
        u.__spec__.submodule_search_locations=u.__path__; sys.modules['utils']=u

def plots(out,rows,arrays):
    selected=[r for r in rows if r['terrain']=='gaussian' and r['direction']=='gaussian_h']
    if not selected: selected=[r for r in rows if r['direction']=='gaussian_h']
    if selected:
        r=selected[0]; i=r['array_index']; y=arrays['jvp'][i]; ref=arrays['analytic'][i]
        fig,axs=plt.subplots(3,3,figsize=(12,10),layout='constrained')
        for j,ch in enumerate(CHANNELS):
            lim=max(float(np.max(np.abs(ref[...,j]))),float(np.max(np.abs(y[...,j]))),1e-8)
            err=y[...,j]-ref[...,j]; el=max(float(np.max(np.abs(err))),1e-8)
            for col,(val,title,l) in enumerate(((ref[...,j],'Physical',lim),(y[...,j],'Neural JVP',lim),(err,'Difference',el))):
                ax=axs[j,col]; im=ax.imshow(val.T,origin='lower',extent=(-2.5,2.5,-2.5,2.5),cmap='RdBu_r',vmin=-l,vmax=l)
                ax.set_title(f'{title}: {ch}'); ax.set_xlabel('x'); ax.set_ylabel('y'); fig.colorbar(im,ax=ax,shrink=.8)
        fig.suptitle(f"{r['terrain']}, {r['direction']}, t={r['time']:g}, eta={r['eta']:g}")
        for ext in ('png','pdf'): fig.savefig(out/f'01_gaussian_operator_fields.{ext}',dpi=220)
        plt.close(fig)
    fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
    for terrain in sorted(set(r['terrain'] for r in rows)):
        rr=[r for r in rows if r['terrain']==terrain and r['kind']=='fourier' and r['interior_discrete_rel_l2'] is not None]
        ks=sorted(set(r['wavenumber'] for r in rr))
        if ks:
            axs[0].plot(ks,[np.median([r['interior_discrete_rel_l2'] for r in rr if r['wavenumber']==k]) for k in ks],marker='o',label=terrain)
            vals=[[r['interior_discrete_cosine'] for r in rr if r['wavenumber']==k and r['interior_discrete_cosine'] is not None] for k in ks]
            axs[1].plot(ks,[np.median(v) if v else np.nan for v in vals],marker='o',label=terrain)
    for ax,label in zip(axs,('Median relative L2','Median cosine similarity')):
        ax.set(xlabel='Fourier mode number',ylabel=label); ax.grid(alpha=.25)
        if ax.lines: ax.legend(fontsize=8)
    for ext in ('png','pdf'): fig.savefig(out/f'02_fourier_consistency.{ext}',dpi=220)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    for terrain in sorted(set(r['terrain'] for r in rows)):
        rr=[r for r in rows if r['terrain']==terrain and r['direction']=='gaussian_h' and r['eta']==rows[0]['eta']]
        rr.sort(key=lambda r:r['time'])
        if rr: ax.plot([r['time'] for r in rr],[r['interior_discrete_rel_l2'] for r in rr],marker='o',label=terrain)
    ax.set(xlabel='Time input',ylabel='Interior JVP relative L2',title='Gaussian depth direction: time-dependent consistency'); ax.grid(alpha=.25)
    if ax.lines: ax.legend(fontsize=8)
    for ext in ('png','pdf'): fig.savefig(out/f'03_time_consistency.{ext}',dpi=220)
    plt.close(fig)

def compare(out,other,rows,arrays,config):
    prior=json.loads((other/'configuration.json').read_text())
    for key in ('parameter_sha256','jax_version','precision','cases','eta','times','mode','directions','fd_steps','boundary_width'):
        if config[key]!=prior[key]: raise ValueError(f'Comparison configuration mismatch: {key}')
    if {prior['backend'],config['backend']}!={'cpu','mps'}: raise ValueError('Comparison requires CPU and MPS')
    with np.load(other/'operator_fields.npz',allow_pickle=False) as z:
        for key in ('direction','equilibrium','bathymetry','analytic','discrete'):
            if not np.array_equal(z[key],arrays[key]): raise ValueError(f'Input/reference mismatch: {key}')
        result=[]
        for i,r in enumerate(rows):
            cpu=z['jvp'][i] if prior['backend']=='cpu' else arrays['jvp'][i]
            gpu=arrays['jvp'][i] if config['backend']=='mps' else z['jvp'][i]
            s=stats(gpu,cpu); result.append(dict(array_index=i,terrain=r['terrain'],direction=r['direction'],eta=r['eta'],time=r['time'],**s))
    write_csv(out/'cpu_mps_jvp_comparison.csv',result)
    max_rel=max((r['rel_l2'] for r in result if r['rel_l2'] is not None),default=None)
    max_abs=max(r['max_abs'] for r in result)
    report=dict(max_relative_l2=max_rel,max_absolute_difference=max_abs,preliminary_pass=bool(max_rel is not None and max_rel<=1e-3 and all(r['rel_l2'] is not None or r['max_abs']<=1e-5 for r in result)),note='Engineering tolerance for sampled JVPs only; not proof of backend equivalence for training or long rollouts.')
    dump(out/'cpu_mps_jvp_comparison.json',report); return report

def self_test():
    # No repository, model or Apple backend required for these numerical checks.
    x=-2.5+(np.arange(64)+.5)*5/64
    bank=direction_bank(x,x,'full'); h0=np.full((64,64),1.5)
    for v,vx,vy,kind,k,ch in bank.values():
        ex,di=references(v,vx,vy,h0,5/64,5/64)
        assert ex.shape==(64,64,3) and di.shape==(62,62,3)
        assert np.isfinite(di).all()
    v,vx,vy,*_=bank['fourier_h_x_k1']; ex,di=references(v,vx,vy,h0,5/64,5/64)
    assert stats(di,ex[1:-1,1:-1])['rel_l2']<.002
    assert np.max(np.abs(di[...,0]))==0 and np.max(np.abs(di[...,2]))==0
    assert stats(np.ones(3),np.zeros(3))['rel_l2'] is None
    print('Physical stencil, direction bank and null-reference checks PASSED')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true'); p.add_argument('--mode',choices=('smoke','full'),default='smoke')
    p.add_argument('--expected-backend',choices=('cpu','mps'),default='cpu'); p.add_argument('--out',type=Path)
    p.add_argument('--checkpoint',type=Path); p.add_argument('--dataset',type=Path); p.add_argument('--step',type=int,default=180)
    p.add_argument('--cases',nargs='+',default=['flat','gaussian']); p.add_argument('--eta',nargs='+',type=float,default=[1.5]); p.add_argument('--times',nargs='+',type=float,default=[0.,.5,1.])
    p.add_argument('--fd-steps',nargs='+',type=float,default=[.01,.003,.001,.0003,.0001]); p.add_argument('--boundary-width',type=int,default=4)
    p.add_argument('--compare',type=Path); a=p.parse_args()
    if a.self_test: self_test(); return
    if a.out is None: p.error('--out is required')
    if not 1<=a.boundary_width<32 or any(e<=0 or not np.isfinite(e) for e in a.fd_steps): p.error('Invalid boundary width or finite difference steps')
    if any(not np.isfinite(t) for t in a.times+a.eta) or any(len(set(v))!=len(v) for v in (a.cases,a.eta,a.times,a.fd_steps)): p.error('Use finite unique cases/settings')
    if os.environ.get('JAX_PLATFORMS')!=a.expected_backend: p.error('Set JAX_PLATFORMS to --expected-backend before launch')
    os.environ.setdefault('JAX_ENABLE_X64','false'); bootstrap()
    import jax
    import jax.numpy as jnp
    import rev02_equilibrium as base
    if jax.default_backend()!=a.expected_backend or jax.config.read('jax_enable_x64'): raise RuntimeError('Incorrect backend or precision')
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    def host(z): return np.asarray(jax.device_get(z))
    qdata,bdata,_,x,y,_=base.read_test(SimpleNamespace(dataset=a.dataset or base.DEFAULT_DATA,samples=1,mode='field'))
    beds=base.terrain_cases(x,y,bdata[0]); del qdata,bdata
    if any(c not in beds for c in a.cases): raise ValueError(f'Available terrains: {list(beds)}')
    model,params,info=base.load_model(SimpleNamespace(checkpoint=a.checkpoint or base.DEFAULT_CKPT,step=a.step))
    if info['parameter_sha256']!=EXPECTED: raise RuntimeError('Frozen checkpoint fingerprint mismatch')
    bank=direction_bank(x,y,a.mode)
    config=dict(**info,backend=jax.default_backend(),jax_version=jax.__version__,devices=[str(d) for d in jax.devices()],precision='float32',mode=a.mode,cases=a.cases,eta=a.eta,times=a.times,fd_steps=a.fd_steps,boundary_width=a.boundary_width,directions=list(bank),physical_reference='Analytic continuum and ideal centered well-balanced interior tangent, g=1; no physical boundary closure inferred.')
    dump(out/'configuration.json',config)
    def raw(q,t,b): return model.apply({'params':params},q,jnp.full((q.shape[0],),t,dtype=jnp.float32),b)
    rawjit=jax.jit(raw)
    @jax.jit
    def tangent(eq,t,b,v): return jax.jvp(lambda q:raw(q,t,b),(eq,),(v,))[1]
    rows=[]; fdrows=[]; fields={k:[] for k in ('jvp','direction','analytic','discrete','equilibrium','bathymetry')}
    interior=np.zeros((64,64),bool); w=a.boundary_width; interior[w:-w,w:-w]=True; rim=~interior
    t0=time.perf_counter()
    for terrain in a.cases:
        for eta in a.eta:
            eq,b=base.equilibrium(beds[terrain],eta); eqhost=host(eq)[0]; bhost=host(b)[0,...,0]
            # Use represented depth for comparison with the ideal physical tangent.
            for t in a.times:
                tj=jnp.float32(t); f0=host(rawjit(eq,tj,b))[0].astype(np.float64)
                for name,(v,vx,vy,kind,k,ch) in bank.items():
                    vj=jnp.asarray(v[None]); tic=time.perf_counter(); j=host(tangent(eq,tj,b,vj))[0]; elapsed=time.perf_counter()-tic
                    if not np.isfinite(j).all(): raise RuntimeError(f'Nonfinite JVP: {terrain}, {eta}, {t}, {name}')
                    ex,di=references(v,vx,vy,eqhost[...,0],base.DX,base.DY)
                    i=len(rows); row=dict(array_index=i,terrain=terrain,eta=eta,time=t,direction=name,kind=kind,wavenumber=k,input_channel=CHANNELS[ch],jvp_seconds_including_possible_compile=elapsed,equilibrium_forcing_max=float(np.max(np.abs(f0))))
                    # For stencil comparison use all valid interior cells, and a deeper interior separately.
                    groups={'interior_discrete':(j[1:-1,1:-1],di),'deep_interior_analytic':(j[interior],ex[interior]),'boundary_ring_analytic':(j[rim],ex[rim]),'interior_analytic':(j[1:-1,1:-1],ex[1:-1,1:-1]),'stencil_vs_analytic':(di,ex[1:-1,1:-1])}
                    for key,(yy,rr) in groups.items(): row.update({key+'_'+m:value for m,value in stats(yy,rr).items()})
                    for c,label in enumerate(CHANNELS):
                        ss=stats(j[1:-1,1:-1,c],di[...,c]); row.update({label+'_'+m:value for m,value in ss.items()})
                        row[label+'_neural_rms']=float(np.sqrt(np.mean(j[1:-1,1:-1,c].astype(np.float64)**2)))
                    # H1: independently validate AD by centered differences. Full sweep for smoke;
                    # in full mode sample Gaussian directions at first time for each terrain/elevation.
                    errs=[]
                    if a.mode=='smoke' or (kind=='gaussian' and t==a.times[0]):
                        for eps in a.fd_steps:
                            delta=jnp.float32(eps)*vj
                            plus=host(rawjit(eq+delta,tj,b))[0].astype(np.float64); minus=host(rawjit(eq-delta,tj,b))[0].astype(np.float64)
                            fd=(plus-minus)/(2*eps); forward=(plus-f0)/eps; backward=(f0-minus)/eps
                            s=stats(fd,j); one=stats(forward,backward)
                            fdrows.append(dict(array_index=i,terrain=terrain,eta=eta,time=t,direction=name,epsilon=eps,**s,one_sided_relative_difference=one['rel_l2']))
                            if s['rel_l2'] is not None: errs.append((s['rel_l2'],eps))
                    row['best_fd_relative_l2']=min(errs)[0] if errs else None; row['best_fd_epsilon']=min(errs)[1] if errs else None
                    rows.append(row)
                    for key,value in zip(fields,(j,v,ex,di,eqhost,bhost)): fields[key].append(value)
                print(f'{terrain} eta={eta:g} t={t:g}: {len(rows)} directions complete; elapsed={time.perf_counter()-t0:.1f}s',flush=True)
                write_csv(out/'operator_metrics.csv',rows); write_csv(out/'jvp_fd_checks.csv',fdrows)
    arrays={k:np.stack(v) for k,v in fields.items()}; np.savez_compressed(out/'operator_fields.npz',**arrays)
    fd_checked=[r for r in rows if r['best_fd_relative_l2'] is not None]; max_fd=max((r['best_fd_relative_l2'] for r in fd_checked),default=None)
    selected=[r['interior_discrete_rel_l2'] for r in rows if r['interior_discrete_rel_l2'] is not None]
    report=dict(status='completed',backend=config['backend'],directions_evaluated=len(rows),fd_checked_directions=len(fd_checked),max_best_fd_relative_l2=max_fd,fd_preliminary_pass=bool(max_fd is not None and max_fd<=.01),median_interior_discrete_relative_l2=float(np.median(selected)) if selected else None,elapsed_seconds=time.perf_counter()-t0,checkpoint_sha256=EXPECTED,note='FD threshold 1% is an engineering screen, not a proof of smoothness; inspect one-sided differences. Null reference channels use absolute errors, not relative ratios. Boundary analytic comparison is diagnostic only; no extrapolation BC consistency claim.')
    if a.compare: report['cpu_mps_comparison']=compare(out,a.compare.resolve(),rows,arrays,config)
    dump(out/'summary.json',report); plots(out,rows,arrays); print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__': main()
