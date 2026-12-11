#!/usr/bin/env python3
"""REV-02I1: standalone linearized SWE validation. NumPy Float64, no model.
Place in scripts/pof_revision. Uses existing H7 reference.npz files unchanged.
All three operators are linear for fixed equilibrium depth. Extrapolation is
implemented with boundary face states equal to adjacent cell states.
"""
from __future__ import annotations
import argparse, csv, json, time
from pathlib import Path
import numpy as np

METHODS=('central','fv_linear','energy_compatible')
G=1.0

def norm(a): return float(np.linalg.norm(np.asarray(a).ravel()))
def rel(a,b):
    n=norm(b); return norm(a-b)/n if n>1e-14 else None

def rms(a): return float(np.sqrt(np.mean(np.asarray(a)**2)))
def cosine(a,b):
    den=norm(a)*norm(b)
    return float(np.clip(np.sum(a*b)/den,-1,1)) if den>1e-28 else None

def dump(p,d): p.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf-8')
def csvout(p,rows):
    if not rows: return
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader(); w.writerows(rows)

def grid(tfinal,dt):
    if dt<=0 or tfinal<=0: raise ValueError('Positive time settings required')
    n=round(tfinal/dt)
    if n<1 or not np.isclose(n*dt,tfinal,rtol=0,atol=1e-12): raise ValueError('tfinal must be divisible by output-dt')
    return np.arange(n+1,dtype=np.float64)*dt

def face_states(v,axis,reconstruct=False):
    """Return left/right states on all faces, including extrapolated ends."""
    a=np.moveaxis(v,axis,0)
    if reconstruct:
        slope=np.zeros_like(a)
        slope[1:-1]=0.5*(a[2:]-a[:-2])
        left=a[:-1]+.5*slope[:-1]; right=a[1:]-.5*slope[1:]
    else: left=a[:-1]; right=a[1:]
    l=np.concatenate((a[:1],left,a[-1:]),axis=0)
    r=np.concatenate((a[:1],right,a[-1:]),axis=0)
    return l,r

def central_diff(v,axis,dx):
    a=np.moveaxis(v,axis,0)
    ext=np.concatenate((a[:1],a,a[-1:]),axis=0)
    return np.moveaxis((ext[2:]-ext[:-2])/(2*dx),0,axis)

def curvature_penalty(w,axis):
    """K^T K w, K = undivided second difference on interior cells only."""
    a=np.moveaxis(w,axis,0)
    d=a[:-2]-2*a[1:-1]+a[2:]
    z=np.zeros_like(a); z[:-2]+=d; z[1:-1]-=2*d; z[2:]+=d
    return np.moveaxis(z,0,axis),float(np.sum(d*d))

class Operator:
    def __init__(self,h,dx,dy,method,ko=1/16):
        self.h=np.asarray(h,dtype=np.float64); self.dx=dx; self.dy=dy
        if method not in METHODS or self.h.ndim!=2 or min(self.h.shape)<3 or np.min(self.h)<=0 or ko<0: raise ValueError('Invalid operator setup')
        self.method=method; self.ko=ko
        self.c=np.sqrt(G*self.h); self.cmax=float(self.c.max())
        self.sqrtH=np.stack((np.full_like(self.h,np.sqrt(G)),1/np.sqrt(self.h),1/np.sqrt(self.h)),axis=-1)
        self.face_c=[]
        for axis in (0,1):
            c=np.moveaxis(self.c,axis,0)
            self.face_c.append(np.concatenate((c[:1],np.maximum(c[:-1],c[1:]),c[-1:]),axis=0))
    def central(self,v):
        x=central_diff(v,0,self.dx); y=central_diff(v,1,self.dy)
        return np.stack((-x[...,1]-y[...,2],-G*self.h*x[...,0],-G*self.h*y[...,0]),axis=-1)
    def boundary_rates(self,v):
        # Outward physical boundary flux (cell-centre values extrapolated to faces).
        h,mx,my=np.moveaxis(v,-1,0)
        mass=-self.dy*np.sum(mx[-1]-mx[0])-self.dx*np.sum(my[:,-1]-my[:,0])
        energy=-G*(self.dy*np.sum(h[-1]*mx[-1]-h[0]*mx[0])+self.dx*np.sum(h[:,-1]*my[:,-1]-h[:,0]*my[:,0]))
        return float(mass),float(energy)
    def rhs(self,v,with_rates=False):
        if self.method=='fv_linear':
            out=np.zeros_like(v)
            for axis,d in enumerate((self.dx,self.dy)):
                l,r=face_states(v,axis,True); avg=(l+r)*.5
                # Split linearized pressure gradient: multiply its flux divergence
                # by cell h0, avoiding an erroneous d(h0*delta_h)/dx term.
                acoustic=np.zeros_like(avg)
                acoustic[...,0]=avg[...,axis+1]; acoustic[...,axis+1]=avg[...,0]
                diffusion=-.5*self.face_c[axis][...,None]*(r-l)
                d_ac=np.moveaxis(np.diff(acoustic,axis=0)/d,0,axis)
                d_ac[...,axis+1]*=G*self.h
                d_diff=np.moveaxis(np.diff(diffusion,axis=0)/d,0,axis)
                out-=d_ac+d_diff
            diss=0.0  # not an asserted energy identity for this method
        else:
            out=self.central(v); diss=0.0
            if self.method=='energy_compatible':
                w=self.sqrtH*v
                for axis,d in enumerate((self.dx,self.dy)):
                    k=self.ko*self.cmax/d
                    pen,sq=curvature_penalty(w,axis)
                    out-=k*pen/self.sqrtH
                    if with_rates: diss+=k*sq*self.dx*self.dy
        if with_rates:
            mass,eflux=self.boundary_rates(v)
            return out,np.array([mass,eflux,diss],dtype=np.float64)
        return out
    def energy(self,v): return .5*float(np.sum((self.sqrtH*v)**2))*self.dx*self.dy
    def mass(self,v): return float(np.sum(v[...,0]))*self.dx*self.dy
    def energy_derivative(self,v,dv): return float(np.sum((self.sqrtH**2)*v*dv))*self.dx*self.dy


def integrate(op,v0,times,substeps,budget=True):
    v=np.asarray(v0,dtype=np.float64).copy(); states=[v.copy()]; E=[op.energy(v)]; M=[op.mass(v)]; B=[np.zeros(3)]; cum=np.zeros(3); timings=[]
    for i in range(len(times)-1):
        dt=float(times[i+1]-times[i])/substeps
        # Conservative diagnostic guard, not a proof of stability.
        cfl=op.cmax*dt*(1/op.dx+1/op.dy)
        if cfl>0.8+1e-12: raise ValueError(f'CFL diagnostic {cfl:g}>0.8; increase substeps')
        tic=time.perf_counter()
        for _ in range(substeps):
            if budget:
                k1,b1=op.rhs(v,True); k2,b2=op.rhs(v+.5*dt*k1,True); k3,b3=op.rhs(v+.5*dt*k2,True); k4,b4=op.rhs(v+dt*k3,True)
                cum+=dt/6*(b1+2*b2+2*b3+b4)
            else:
                k1=op.rhs(v); k2=op.rhs(v+.5*dt*k1); k3=op.rhs(v+.5*dt*k2); k4=op.rhs(v+dt*k3)
            v+=dt/6*(k1+2*k2+2*k3+k4)
        timings.append(time.perf_counter()-tic)
        if not np.isfinite(v).all() or np.max(np.abs(v))>1e5: raise RuntimeError(f'Unstable state at t={times[i+1]}')
        states.append(v.copy()); E.append(op.energy(v)); M.append(op.mass(v)); B.append(cum.copy())
    return np.stack(states),np.asarray(E),np.asarray(M),np.stack(B),dict(integration_seconds=float(sum(timings)),median_interval_seconds=float(np.median(timings)),internal_dt=float((times[1]-times[0])/substeps),substeps=substeps,max_cfl_diagnostic=op.cmax*float(np.max(np.diff(times)))/substeps*(1/op.dx+1/op.dy))


def reference(root,case,eps,times,eta):
    path=root/f'{case}_eps{eps:g}'/'reference.npz'
    with np.load(path,allow_pickle=False) as z: d={k:z[k] for k in ('time','x','y','bathymetry','equilibrium','realized_direction','tangent')}
    n=len(times)
    if len(d['time'])<n or not np.allclose(d['time'][:n],times,atol=1e-10,rtol=0): raise ValueError(f'Reference time mismatch: {path}')
    x,y=d['x'],d['y']; eq=d['equilibrium'].astype(np.float64); b=d['bathymetry'].astype(np.float64)
    if x.shape!=(64,) or y.shape!=(64,) or eq.shape!=(64,64,3) or b.shape!=(64,64): raise ValueError('Unexpected reference grid')
    if not np.allclose(x,-2.5+(np.arange(64)+.5)*5/64,atol=1e-12,rtol=0) or not np.array_equal(x,y): raise ValueError('Unexpected coordinates')
    if not np.allclose(eq[...,0]+b,eta,atol=2e-7,rtol=0) or np.any(eq[...,1:]!=0): raise ValueError('Equilibrium mismatch')
    v=d['realized_direction'].astype(np.float64); ref=d['tangent'][:n].astype(np.float64)
    if ref.shape!=(n,64,64,3) or v.shape!=(64,64,3) or not np.array_equal(ref[0],v) or not np.isfinite(ref).all(): raise ValueError('Reference shape/initial direction mismatch')
    return x,y,b,eq,v,ref

def energy_ref(a,op): return .5*np.sum((a*op.sqrtH[None])**2,axis=(1,2,3))*op.dx*op.dy

def radius(a,op,x,y):
    X,Y=np.meshgrid(x,y,indexing='ij'); w=np.sum((a*op.sqrtH[None])**2,axis=-1); r2=(X+.75)**2+(Y-.30)**2
    den=w.sum(axis=(1,2)); return np.sqrt(np.divide((w*r2).sum(axis=(1,2)),den,out=np.zeros_like(den),where=den>0))

def compare(arr,ref):
    r=dict(rel_l2=rel(arr,ref),final_rel_l2=rel(arr[-1],ref[-1]),cosine=cosine(arr,ref),final_cosine=cosine(arr[-1],ref[-1]),initial_rel_l2=rel(arr[0],ref[0]))
    for i,k in enumerate(('h','hu','hv')): r[k+'_rel_l2']=rel(arr[...,i],ref[...,i])
    return r

def plot_case(folder,times,arrays,op,x,y):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ref=arrays['reference']; fig,axs=plt.subplots(1,3,figsize=(13,4),layout='constrained')
    for name,a in arrays.items():
        en=energy_ref(a,op); axs[0].plot(times,[rel(z,r) for z,r in zip(a,ref)],label=name); axs[1].plot(times,en/en[0],label=name); axs[2].plot(times,radius(a,op,x,y),label=name)
    for ax,label in zip(axs,['Perturbation relative L2','Energy / initial energy','Energy radius']): ax.set(xlabel='Time',ylabel=label); ax.grid(alpha=.25)
    axs[0].legend(fontsize=8)
    for ext in ('png','pdf'): fig.savefig(folder/f'01_history.{ext}',dpi=180)
    plt.close(fig)
    fig,axs=plt.subplots(3,len(arrays),figsize=(3.3*len(arrays),9),layout='constrained',squeeze=False)
    for j,ch in enumerate(('h','hu','hv')):
        lim=max(1e-12,*[float(np.abs(a[-1,...,j]).max()) for a in arrays.values()])
        for k,(name,a) in enumerate(arrays.items()):
            ax=axs[j,k]; im=ax.imshow(a[-1,...,j].T,extent=(-2.5,2.5,-2.5,2.5),origin='lower',cmap='RdBu_r',vmin=-lim,vmax=lim); ax.set_title(f'{name}: {ch}',fontsize=10); ax.set(xlabel='x',ylabel='y')
        fig.colorbar(im,ax=axs[j,:],shrink=.8)
    for ext in ('png','pdf'): fig.savefig(folder/f'02_final_fields.{ext}',dpi=180)
    plt.close(fig)


def run_reference(a,out,temporal=False):
    times=grid(a.tfinal,a.output_dt); rows=[]; cons=[]
    for case in a.cases:
        for eps in a.eps:
            x,y,b,eq,v,ref=reference(a.references,case,eps,times,a.eta); dx=float(x[1]-x[0]); dy=float(y[1]-y[0]); folder=out/f'{case}_eps{eps:g}'; folder.mkdir(); arrays={'reference':ref}; history=[]
            if a.neural_results:
                with np.load(a.neural_results/f'{case}_eps{eps:g}'/'fields.npz',allow_pickle=False) as z:
                    for key,expected in [('time',times),('reference',ref)]:
                        if not np.array_equal(z[key][:len(times)],expected): raise ValueError(f'H7 neural comparison mismatch: {key}')
                    for key in ('fixed_pair','tangent_time','tangent_frozen'): arrays[key]=z[key][:len(times)].astype(np.float64)
            for method in a.methods:
                op=Operator(eq[...,0],dx,dy,method,a.ko); prev=None
                for s in (sorted(a.substep_sweep) if temporal else [a.substeps]):
                    arr,en,mass,budget,timing=integrate(op,v,times,s)
                    eerr=en-en[0]-budget[:,1]+budget[:,2]; merr=mass-mass[0]-budget[:,0]
                    row=dict(case=case,epsilon=eps,method=method,**timing,**compare(arr,ref),final_energy_ratio_to_reference=float(en[-1]/energy_ref(ref,op)[-1]),final_energy_ratio_initial=float(en[-1]/en[0]),final_radius=float(radius(arr,op,x,y)[-1]),mass_budget_residual_max=float(np.max(np.abs(merr))),energy_budget_residual_relative_max=float(np.max(np.abs(eerr))/en[0]) if method!='fv_linear' else None,integrated_boundary_energy_change=float(budget[-1,1]),integrated_dissipation=float(budget[-1,2]) if method!='fv_linear' else None)
                    rows.append(row)
                    if prev is not None: cons.append(dict(case=case,epsilon=eps,method=method,coarse_substeps=prev[0],fine_substeps=s,**compare(prev[1],arr)))
                    prev=(s,arr)
                    name=f'{method}_s{s}' if temporal else method
                    arrays[name]=arr
                    rad=radius(arr,op,x,y)
                    for i,t in enumerate(times): history.append(dict(method=method,substeps=s,time=float(t),rel_l2=rel(arr[i],ref[i]),cosine=cosine(arr[i],ref[i]),energy=float(en[i]),energy_ratio_initial=float(en[i]/en[0]),energy_radius=float(rad[i]),mass=float(mass[i]),mass_budget_residual=float(merr[i]),energy_budget_residual=float(eerr[i]) if method!='fv_linear' else None))
                    print(f'{case} eps={eps:g} {method} s={s}: error={row["rel_l2"]:.6f}, energy ratio={row["final_energy_ratio_initial"]:.5f}',flush=True)
            if not temporal:
                # Record directly comparable neural baselines without rerunning them.
                for method in ('fixed_pair','tangent_time','tangent_frozen'):
                    if method in arrays: rows.append(dict(case=case,epsilon=eps,method=method,source='existing H7 fields',**compare(arrays[method],ref)))
                # Plot physical methods only; neural fields retained for comparison.
                plot_case(folder,times,{k:arrays[k] for k in ('reference',*a.methods)},op,x,y)
            else:
                plot_case(folder,times,{'reference':ref,**{f'{m}_s{max(a.substep_sweep)}':arrays[f'{m}_s{max(a.substep_sweep)}'] for m in a.methods}},op,x,y)
            np.savez_compressed(folder/'fields.npz',time=times,x=x,y=y,bathymetry=b,equilibrium=eq,realized_direction=v,**arrays)
            csvout(folder/'history.csv',history); csvout(out/'metrics.csv',rows); csvout(out/'adjacent_step_comparison.csv',cons)
    if temporal:
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
        for case in a.cases:
            for eps in a.eps:
                for method in a.methods:
                    rr=sorted([r for r in rows if r['case']==case and r['epsilon']==eps and r['method']==method],key=lambda r:r['internal_dt']); ax.plot([r['internal_dt'] for r in rr],[r['rel_l2'] for r in rr],marker='o',label=f'{case} {eps:g} {method}')
        ax.set(xscale='log',xlabel='RK4 internal dt',ylabel='Perturbation relative L2 vs PyClaw'); ax.grid(alpha=.25); ax.legend(fontsize=8)
        for ext in ('png','pdf'): fig.savefig(out/f'temporal_refinement.{ext}',dpi=180)
        plt.close(fig)
    return dict(rows=rows,adjacent_step_comparison=cons)


def restrict(a):
    nt,n,m,k=a.shape
    if n%2 or m%2: raise ValueError('Even nested grids required')
    return a.reshape(nt,n//2,2,m//2,2,k).mean(axis=(2,4))

def analytic_setup(case,n,eta):
    x=-2.5+(np.arange(n)+.5)*5/n; X,Y=np.meshgrid(x,x,indexing='ij')
    b=np.zeros_like(X) if case=='flat' else .2*np.exp(-.5*((X-.35)/.45)**2-.5*((Y+.2)/.45)**2)
    # Continuous unit peak, unlike independently normalized sampled peaks.
    pulse=np.exp(-.5*((X+.75)/.30)**2-.5*((Y-.30)/.30)**2)
    v=np.stack((pulse,np.zeros_like(pulse),np.zeros_like(pulse)),axis=-1)
    return x,b,v,eta-b

def spatial(a,out):
    times=grid(a.tfinal,a.output_dt); rows=[]; pair=[]
    for case in a.cases:
        for method in a.methods:
            previous=None
            for n in a.resolutions:
                x,b,v,h=analytic_setup(case,n,a.eta); op=Operator(h,5/n,5/n,method,a.ko)
                s=a.substeps*(n//a.resolutions[0]); arr,en,mass,bu,ti=integrate(op,v,times,s)
                rows.append(dict(case=case,method=method,resolution=n,dx=5/n,**ti,final_energy_ratio=float(en[-1]/en[0]),mass_budget_residual_max=float(np.max(np.abs(mass-mass[0]-bu[:,0])))))
                if previous:
                    n0,q0=previous; rr=restrict(arr); m=compare(q0,rr)
                    pair.append(dict(case=case,method=method,coarse_resolution=n0,fine_resolution=n,**m,initial_projection_rel_l2=rel(q0[0],rr[0])))
                # Save only initial/final full fields to keep archives compact; metrics use all times.
                folder=out/f'{case}_{method}_N{n}'; folder.mkdir(); np.savez_compressed(folder/'fields_endpoints.npz',x=x,bathymetry=b,initial=arr[0],final=arr[-1],time=times,energy=en,mass=mass)
                previous=(n,arr); print(f'{case} {method} N={n}: {ti["integration_seconds"]:.3f}s',flush=True)
            del previous,arr
    csvout(out/'per_grid_metrics.csv',rows); csvout(out/'spatial_comparison.csv',pair)
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(8,5),layout='constrained')
    for case in a.cases:
        for method in a.methods:
            rr=[r for r in pair if r['case']==case and r['method']==method]; ax.plot([r['fine_resolution'] for r in rr],[r['rel_l2'] for r in rr],marker='o',label=f'{case} {method}')
    ax.set(xlabel='Fine grid (compared to preceding grid)',ylabel='Space-time perturbation relative L2',yscale='log'); ax.grid(alpha=.25); ax.legend(fontsize=8)
    for ext in ('png','pdf'): fig.savefig(out/f'spatial_refinement.{ext}',dpi=180)
    plt.close(fig)
    return dict(rows=rows,pairwise=pair,spatial_note='Independent analytic initial data; continuous Gaussian peak fixed across grids; initial restriction mismatch reported. Not an exact-solution convergence proof.')


def selftest(out=None):
    rng=np.random.default_rng(42); n=64; x,b,v,h=analytic_setup('gaussian',n,1.5); a=rng.normal(size=v.shape); c=rng.normal(size=v.shape); rows=[]
    for method in METHODS:
        op=Operator(h,5/n,5/n,method)
        lin=rel(op.rhs(1.2*a-.7*c),1.2*op.rhs(a)-.7*op.rhs(c)); assert lin<1e-12
        z=np.zeros_like(v); const=z.copy(); const[...,0]=1
        assert np.max(np.abs(op.rhs(z)))==0 and np.max(np.abs(op.rhs(const)))<1e-12
        dv,rate=op.rhs(a,True); massres=abs(op.mass(dv)-rate[0]); assert massres<1e-10
        eres=abs(op.energy_derivative(a,dv)-rate[1]+rate[2]) if method!='fv_linear' else None
        if eres is not None: assert eres<1e-9
        X,Y=np.meshgrid(x,x,indexing='ij'); k=2*np.pi/5; wave=np.zeros_like(v); wave[...,0]=np.sin(k*X); exact=np.zeros_like(v); exact[...,1]=-G*h*k*np.cos(k*X)
        interior=(slice(4,-4),slice(4,-4)); err=rel(op.rhs(wave)[interior],exact[interior]); assert err<.02
        rows.append(dict(method=method,linearity_relative_error=lin,zero_rhs_max=0.,constant_depth_rhs_max=float(np.max(np.abs(op.rhs(const)))),mass_rate_residual=massres,energy_rate_residual=eres,smooth_interior_mode_error=err))
    print(json.dumps(rows,indent=2)); print('I1 mathematical self-tests PASSED')
    if out: out.mkdir(parents=True,exist_ok=False); dump(out/'summary.json',dict(status='passed',rows=rows)); csvout(out/'operator_checks.csv',rows)


def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--self-test',action='store_true'); p.add_argument('--mode',choices=('rollout','temporal','spatial')); p.add_argument('--out',type=Path); p.add_argument('--references',type=Path,default=Path('results/pof_revision/REV02H7_PyClaw_refs_v1')); p.add_argument('--neural-results',type=Path); p.add_argument('--cases',nargs='+',choices=('flat','gaussian'),default=['flat','gaussian']); p.add_argument('--eps',nargs='+',type=float,default=[.001,.01,.1]); p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS)); p.add_argument('--eta',type=float,default=1.5); p.add_argument('--tfinal',type=float,default=1.); p.add_argument('--output-dt',type=float,default=.02); p.add_argument('--substeps',type=int,default=4); p.add_argument('--substep-sweep',nargs='+',type=int,default=[1,2,4,8]); p.add_argument('--resolutions',nargs='+',type=int,default=[64,128,256]); p.add_argument('--ko',type=float,default=1/16); a=p.parse_args()
    if a.self_test: selftest(a.out); return
    if a.mode is None or a.out is None: p.error('Specify --mode and --out')
    if not all(np.isfinite(z) for z in (*a.eps,a.ko,a.eta,a.tfinal,a.output_dt)) or min(a.eps)<=0 or min(a.substeps,*a.substep_sweep)<=0 or a.ko<0 or a.eta<=.2: p.error('Invalid numerical parameters')
    for vals in (a.cases,a.methods,a.eps,a.substep_sweep):
        if len(set(vals))!=len(vals): p.error('Duplicate experiment parameters')
    if a.mode=='spatial' and (len(a.resolutions)<2 or a.resolutions[0]<8 or any(y!=2*x for x,y in zip(a.resolutions,a.resolutions[1:]))): p.error('Use nested doubled grids')
    out=a.out.resolve(); out.mkdir(parents=True,exist_ok=False)
    config=dict(mode=a.mode,methods=a.methods,cases=a.cases,eps=a.eps,eta=a.eta,tfinal=a.tfinal,output_dt=a.output_dt,substeps=a.substeps,substep_sweep=a.substep_sweep,resolutions=a.resolutions,ko_coefficient=a.ko,precision='float64',gravity=G,boundary='Extrapolated edge states; not identical to the PyClaw Riemann/limiter closure',reference=str(a.references),note='Linear operators for fixed depth; FV pressure gradient split with cell h0; energy-compatible method uses H-weighted K^T K dissipation, not exact energy conservation. No neural checkpoint loaded.')
    dump(out/'configuration.json',config)
    result=spatial(a,out) if a.mode=='spatial' else run_reference(a,out,a.mode=='temporal')
    dump(out/'summary.json',dict(status='completed',**config,**result)); print(f'I1 {a.mode} complete: {out}',flush=True)
if __name__=='__main__': main()
