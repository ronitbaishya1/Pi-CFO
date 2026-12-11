#!/usr/bin/env python3
"""REV09X6C4E2: frozen-limiter spectra and actual HLL2 perturbation tests.
No refitting, no reference trajectories, no changes to prior scripts.
Requires NumPy, SciPy, Matplotlib and the existing revision modules.
"""
import argparse, csv, json, time, warnings
from pathlib import Path
import numpy as np
from scipy.sparse.linalg import LinearOperator, eigs, ArpackNoConvergence
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import rev09x6c4_memory_closure_v1 as c4
b, fv, a6 = c4.b, c4.fv, c4.a6
MODELS = c4.MODELS
VERSION = 'X6C4E2_v1'


def write(p, rows):
    if not rows: return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with p.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def dump(p, obj):
    p.write_text(json.dumps(obj, indent=2, allow_nan=False))


def pad(z): return np.pad(z, [(1,1)]+[(0,0)]*(z.ndim-1), mode='edge')


def slope(p, mode):
    s = np.zeros_like(p)
    if mode == 'minmod': s[1:-1] = fv.minmod(p[1:-1]-p[:-2], p[2:]-p[1:-1])
    elif mode == 'centered': s[1:-1] = .5*(p[2:]-p[:-2])
    elif mode != 'zero': raise ValueError(mode)
    return s


class Tangent:
    def __init__(self, bed, eta, weights, model, tau):
        self.bed, self.eq, self.tau = bed, b.eq(bed,eta), tau
        self.n, self.dx = len(bed), 5/len(bed)
        self.h = self.eq[...,0]; self.model = model; self.memory = model == 'memory'
        self.w = weights.get('memory' if model == 'memory_reset' else model)
        self.shape = self.eq.shape; self.size = self.eq.size*(2 if self.memory else 1)
        self.geom = []
        for axis in (0,1):
            g=np.swapaxes(bed,0,axis); h=np.swapaxes(self.h,0,axis)
            p=pad(g); s=slope(p,'minmod'); bl=p[:-1]+.5*s[:-1]; br=p[1:]-.5*s[1:]
            a=eta-np.maximum(bl,br); hl=eta-bl; hr=eta-br
            if a.min()<=fv.FLOOR: raise ValueError('not fully wet reconstructed faces')
            gp,gn=b.shifts(g,0); hp=pad(h); gg=pad(g)
            self.geom.append(dict(h=h,g=g, a=a,c=np.sqrt(fv.G*a),hl=hl,hr=hr,
               bed_delta=s[1:-1],face_geom=(.5*(hp[:-1]+hp[1:]),gg[1:]-gg[:-1],.5*(gg[:-1]+gg[1:])),
               cell_geom=(h,.5*(gn-gp),g),src_factors=(gn-gp,gn-2*g+gp)))
        self.dt0 = min(tau, fv.CFL/fv.rhs(self.eq,bed,self.dx,'hll2')[2])
        # Water energy norm: twice quadratic perturbation energy (cell area cancels in ratios).
        self.H = np.stack((np.full_like(self.h,fv.G),1/self.h,1/self.h),-1)

    def fv_tangent(self,v,mode):
        out=np.zeros_like(v)
        for axis,z in enumerate(self.geom):
            u=np.swapaxes(v,0,axis); a=z['a']; c=z['c']; h=z['h']
            p=pad(np.concatenate((u[...,0,None],u[...,1:]/h[...,None]),-1)); s=slope(p,mode)
            l=p[:-1]+.5*s[:-1]; r=p[1:]-.5*s[1:]
            f=np.empty_like(l)
            f[...,0]=.5*a*(l[...,axis+1]+r[...,axis+1])-.5*c*(r[...,0]-l[...,0])
            f[...,1:]=-.5*(c*a)[...,None]*(r[...,1:]-l[...,1:])
            f[...,axis+1]+=.5*fv.G*a*(l[...,0]+r[...,0])
            fm=f.copy(); fp=f.copy()
            fm[...,axis+1]+=fv.G*(z['hl']-a)*l[...,0]
            fp[...,axis+1]+=fv.G*(z['hr']-a)*r[...,0]
            k=-(fm[1:]-fp[:-1])/self.dx
            k[...,axis+1]-=fv.G*u[...,0]*z['bed_delta']/self.dx
            out+=np.swapaxes(k,0,axis)
        return out

    def phi(self,v,axis,kind):
        z=self.geom[axis]; u=np.swapaxes(v,0,axis)
        w=np.stack((u[...,0]-v[...,0].mean(),u[...,axis+1]/z['h'],u[...,2-axis]/z['h']),-1)
        wp,wn=b.shifts(w,0); wtp,wtn=b.shifts(w,1)
        if kind=='face':
            p=pad(w); l,r=p[:-1],p[1:]; second=pad(wn-2*w+wp); tan=pad(.5*(wtn-wtp))
            base=np.concatenate((.5*(l+r),r-l,.5*(second[:-1]+second[1:]),.5*(tan[:-1]+tan[1:])), -1)
            geom=z['face_geom']
        else:
            base=np.concatenate((w,.5*(wn-wp),wn-2*w+wp,.5*(wtn-wtp)),-1); geom=z['cell_geom']
        # The final three nonlinear feature blocks are quadratic or higher at equilibrium.
        phi=np.concatenate((base,base*(geom[0]-1.4)[...,None],base*geom[1][...,None],base*geom[2][...,None],np.zeros_like(base),np.zeros_like(base),np.zeros_like(base)),-1)
        if kind=='source': phi=np.concatenate(tuple(phi*g[...,None] for g in z['src_factors']),-1)
        return phi

    def closure_tangent(self,v,m=None):
        if self.w is None: return np.zeros_like(v)
        ff=[]; src=np.zeros_like(v)
        for axis in (0,1):
            x=self.phi(v,axis,'face'); W=self.w['face']; n=x.shape[-1]
            f=x@W[:n]
            if self.memory: f+=(x-self.phi(m,axis,'face'))@W[n:]
            ff.append(np.swapaxes(f[..., [0,axis+1,2-axis]],0,axis))
            src[...,axis+1]=np.swapaxes((self.phi(v,axis,'source')@self.w['source'])[...,0],0,axis)
        return -a6.div(*ff,self.dx)+src

    def action(self,x,mode):
        v=x[:self.eq.size].reshape(self.shape); m=x[self.eq.size:].reshape(self.shape) if self.memory else None
        k=self.fv_tangent(v,mode)+self.closure_tangent(v,m)
        return np.concatenate((k.ravel(),((v-m)/self.tau).ravel())) if self.memory else k.ravel()

    def rhs(self,q,m):
        k,_,speed=fv.rhs(q,self.bed,self.dx,'hll2')
        if self.w is not None:
            if self.memory: fv.check(m)
            k+=c4.prediction(q,m if self.memory else q,self.bed,self.w,self.model.startswith('memory'))[0]
        return k, (q-m)/self.tau if self.memory else np.zeros_like(m), speed

    def pack(self,q,m):
        return np.concatenate((q.ravel(),m.ravel())) if self.memory else q.ravel()

    def full_rhs(self,x):
        q=x[:self.eq.size].reshape(self.shape); m=x[self.eq.size:].reshape(self.shape) if self.memory else q
        k,l,_=self.rhs(q,m); return self.pack(k,l)

    def energy(self,v): return .5*self.dx**2*float(np.sum(self.H*v*v))

    def eig_operator(self,mode):
        # Complex matvec via real actions, also valid for residual checks.
        def mv(x):
            if np.iscomplexobj(x): return self.action(x.real,mode)+1j*self.action(x.imag,mode)
            return self.action(x,mode)
        return LinearOperator((self.size,self.size),matvec=mv,dtype=np.float64)


def rel(x,y): return float(np.linalg.norm(x-y)/max(np.linalg.norm(y),1e-30))


def verify(T, rng):
    x=rng.standard_normal(T.size); x/=np.max(abs(x)); eq=T.pack(T.eq,T.eq)
    exact=T.action(x,'minmod'); rows=[]
    for eps in (1e-4,1e-5,1e-6,1e-7,1e-8):
        fd=(T.full_rhs(eq+eps*x)-T.full_rhs(eq-eps*x))/(2*eps)
        rows.append(dict(epsilon=eps,relative_directional_error=rel(fd,exact),max_abs_error=float(abs(fd-exact).max())))
    # Actual directional minmod response is homogeneous, not necessarily additive.
    y=rng.standard_normal(T.size); y/=np.max(abs(y))
    nonadd=rel(T.action(x+y,'minmod'),T.action(x,'minmod')+T.action(y,'minmod'))
    linear={mode:rel(T.action(x+y,mode),T.action(x,mode)+T.action(y,mode)) for mode in ('zero','centered')}
    return rows, dict(best_relative_error=min(r['relative_directional_error'] for r in rows),minmod_nonadditivity=nonadd,
         zero_linearity=linear['zero'],centered_linearity=linear['centered'],pass_check=min(r['relative_directional_error'] for r in rows)<2e-3 and max(linear.values())<1e-10)


def spectra(T,mode,a,which):
    op=T.eig_operator(mode); start=time.perf_counter(); rng=np.random.default_rng(a.seed)
    vals=[]; vecs=None; status='converged'; msg=''
    try:
        vals,vecs=eigs(op,k=a.k,which=which,ncv=min(T.size,max(a.ncv,2*a.k+1)),tol=a.eig_tol,maxiter=a.maxiter,v0=rng.standard_normal(T.size))
    except ArpackNoConvergence as e:
        vals,vecs=e.eigenvalues,e.eigenvectors; status='partial' if len(vals) else 'not_converged'; msg=str(e)
    rows=[]
    for j in np.argsort(np.real(vals))[::-1]:
        z=vals[j]; v=vecs[:,j]; Av=op@v
        residual=float(np.linalg.norm(Av-z*v)/max(np.linalg.norm(Av),abs(z)*np.linalg.norm(v),1e-30))
        rr=dict(real=float(z.real),imag=float(z.imag),relative_residual=residual,accepted=bool(residual<=a.residual_tol))
        for fac in a.dt_factors:
            x=T.dt0*fac*z; rr[f'ssprk3_abs_factor_{fac:g}']=float(abs(1+x+x*x/2+x*x*x/6))
        rows.append(rr)
    good=[r for r in rows if r['accepted']]
    info=dict(status=status,message=msg,requested=a.k,returned=len(rows),accepted=len(good),
         largest_accepted_real=max((r['real'] for r in good),default=None),positive_accepted=sum(r['real']>1e-6 for r in good),
         dt_base=T.dt0,seconds=time.perf_counter()-start,**{f'max_ssprk3_abs_factor_{fac:g}':max((r[f'ssprk3_abs_factor_{fac:g}'] for r in good),default=None) for fac in a.dt_factors})
    return rows,info


def direction(T,kind,seed):
    x=-2.5+(np.arange(T.n)+.5)*T.dx; X,Y=np.meshgrid(x,x,indexing='ij'); v=np.zeros_like(T.eq)
    if kind=='smooth': v[...,0]=np.sin(2*np.pi*X/5)*np.cos(4*np.pi*Y/5)
    elif kind=='highfreq': v[...,1]=np.cos(2*np.pi*(T.n//3)*X/5)*np.cos(2*np.pi*(T.n//3)*Y/5)
    elif kind=='random': v=np.random.default_rng(seed).standard_normal(v.shape)
    else: raise ValueError(kind)
    v[...,0]-=v[...,0].mean(); v/=np.max(abs(v)); return v


def step(T,q,m,dt):
    k,l,s1=T.rhs(q,m); q1=q+dt*k; m1=m+dt*l
    k,l,s2=T.rhs(q1,m1); q2=q+.25*((q1-q)+dt*k); m2=m+.25*((m1-m)+dt*l)
    k,l,s3=T.rhs(q2,m2); qn=q+2/3*((q2-q)+dt*k); mn=m+2/3*((m2-m)+dt*l)
    fv.check(qn)
    if T.memory: fv.check(mn)
    if dt*max(s1,s2,s3)>fv.CFL*(1+1e-10): raise FloatingPointError('stage CFL exceeded in fixed-step probe')
    if np.max(abs(qn))>100 or np.max(abs(qn[...,1:]/qn[...,0,None]))>50: raise FloatingPointError('outside admissibility envelope')
    return qn,mn


def probe(T,kind,fac,a):
    v=direction(T,kind,a.seed); eps=a.epsilon; qp=T.eq+eps*v; qm=T.eq-eps*v; mp=qp.copy(); mm=qm.copy()
    E0=T.energy((qp-qm)/(2*eps)); t=0.; dt=.95*T.dt0*fac; nt=int(np.ceil(a.tfinal/dt)); dt=a.tfinal/nt
    initK=T.fv_tangent(v,'minmod')+T.closure_tangent(v,v if T.memory else None)
    rate=T.dx**2*float(np.sum(T.H*v*initK))/E0
    rows=[]; status='completed'; msg=''; start=time.perf_counter()
    def record():
        u=(qp-qm)/(2*eps); mid=.5*(qp+qm)-T.eq
        mmode=(mp-mm)/(2*eps); en=T.energy(u)
        rows.append(dict(time=t,water_energy_ratio=en/E0,water_amplitude_ratio=float(np.sqrt(en/E0)),
          memory_energy_ratio=T.energy(mmode)/E0 if T.memory else None,
          max_water_perturbation_ratio=float(abs(u).max()),midpoint_drift=float(abs(mid).max()),
          water_mass_perturbation=float(T.dx**2*np.sum(u[...,0]))))
    record(); every=max(1,int(np.ceil(nt/200)))
    for j in range(nt):
        try:
            p=step(T,qp,mp,dt); m=step(T,qm,mm,dt)
        except (FloatingPointError,OverflowError,ValueError) as e:
            status='failed';msg=str(e);break
        qp,mp=p;qm,mm=m;t=(j+1)*dt
        if (j+1)%every==0 or j+1==nt:record()
        if np.max(abs(qp-qm))/(2*eps)>a.max_amplification:
            status='amplification_limit';msg='large perturbation no longer near equilibrium';break
    if rows[-1]['time']!=t:record()
    return rows,dict(status=status,reason=msg,dt=dt,steps_attempted=j+1,last_time=t,epsilon=eps,
        initial_relative_energy_rate=rate,peak_water_energy_ratio=max(r['water_energy_ratio'] for r in rows),
        peak_water_amplitude_ratio=max(r['water_amplitude_ratio'] for r in rows),
        final_water_amplitude_ratio=rows[-1]['water_amplitude_ratio'],seconds=time.perf_counter()-start)


def savefig(fig,out,name):
    for ext in ('png','pdf'):fig.savefig(out/(name+'.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)


def plots(out,mode,rows):
    if not rows:return
    if mode=='spectrum':
        for key in sorted(set((r['terrain'],r['eta'],r['n'],r['limiter']) for r in rows)):
            fig,ax=plt.subplots(figsize=(6.7,4.5)); subset=[r for r in rows if (r['terrain'],r['eta'],r['n'],r['limiter'])==key and r['accepted']]
            for model in MODELS:
                z=[r for r in subset if r['model']==model]
                if z:ax.scatter([r['real'] for r in z],[r['imag'] for r in z],label=model,s=23,alpha=.8)
            ax.axvline(0,color='k',ls='--',lw=.8);ax.set(xlabel='Real eigenvalue part',ylabel='Imaginary eigenvalue part',title=f'{key[0]}, eta={key[1]:g}, N={key[2]}, {key[3]} reconstruction');ax.grid(alpha=.2)
            if subset:ax.legend(fontsize=8)
            savefig(fig,out,f'spectrum_{key[0]}_eta{key[1]:g}_n{key[2]}_{key[3]}')
    elif mode=='probe':
        for key in sorted(set((r['terrain'],r['eta'],r['n'],r['direction'],r['dt_factor']) for r in rows)):
            fig,ax=plt.subplots(figsize=(6.7,4.5)); subset=[r for r in rows if (r['terrain'],r['eta'],r['n'],r['direction'],r['dt_factor'])==key]
            for model in MODELS:
                z=[r for r in subset if r['model']==model]
                if z:ax.semilogy([r['time'] for r in z],[max(r['water_amplitude_ratio'],1e-15) for r in z],label=model)
            ax.axhline(1,color='k',ls='--',lw=.8);ax.set(xlabel='Time',ylabel='Water energy-norm amplitude ratio',title=f'{key[0]}, eta={key[1]:g}, N={key[2]}, {key[3]}, dt factor={key[4]:g}');ax.grid(alpha=.2);ax.legend(fontsize=8)
            savefig(fig,out,f'growth_{key[0]}_eta{key[1]:g}_n{key[2]}_{key[3]}_dt{key[4]:g}')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',required=True,choices=('verify','spectrum','probe'));p.add_argument('--data',required=True,type=Path);p.add_argument('--fit',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    p.add_argument('--terrains',nargs='+',choices=b.NAMES,default=['gaussian']);p.add_argument('--etas',nargs='+',type=float,default=[1.5]);p.add_argument('--resolutions',nargs='+',type=int,default=[64]);p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS));p.add_argument('--limiters',nargs='+',choices=('zero','centered'),default=['zero','centered']);p.add_argument('--directions',nargs='+',choices=('smooth','highfreq','random'),default=['smooth','highfreq']);p.add_argument('--dt-factors',nargs='+',type=float,default=[1.,.5,.25]);p.add_argument('--tfinal',type=float,default=2.);p.add_argument('--epsilon',type=float,default=1e-8);p.add_argument('--max-amplification',type=float,default=1e5);p.add_argument('--seed',type=int,default=61210);p.add_argument('--which',nargs='+',choices=('LR','LM'),default=['LR']);p.add_argument('--k',type=int,default=6);p.add_argument('--ncv',type=int,default=32);p.add_argument('--maxiter',type=int,default=100);p.add_argument('--eig-tol',type=float,default=1e-7);p.add_argument('--residual-tol',type=float,default=1e-5)
    a=p.parse_args()
    if min(a.resolutions)<4 or any(2048%n for n in a.resolutions) or min(a.etas)<=0 or a.epsilon<=0 or a.tfinal<=0 or not all(0<x<=1 for x in a.dt_factors) or a.k<1 or a.maxiter<1: p.error('invalid settings; grid must divide 2048, dt factors in (0,1]')
    if a.out.resolve() in (a.data.resolve(),a.fit.resolve()):p.error('cannot overwrite inputs')
    manifest=b.check_manifest(a.data); f,w=c4.load_fit(a,manifest)
    if b.digest(a.data/'manifest.json')!=f['training_manifest_sha256']:raise ValueError('training manifest hash mismatch')
    tau=float(f['selected']['memory']['tau']); a.out.mkdir(parents=True,exist_ok=True)
    config={k:str(v) if isinstance(v,Path) else v for k,v in vars(a).items()};config.update(version=VERSION,tau=tau,manifest_sha256=b.digest(a.data/'manifest.json'),fit_sha256=b.digest(a.fit/'fit.json'),source_sha256={Path(m.__file__).name:b.digest(Path(m.__file__)) for m in (c4,b,fv,a6)})
    cp=a.out/'configuration.json'
    if cp.exists() and json.loads(cp.read_text())!=config:raise ValueError('existing output has different configuration; choose new out')
    dump(cp,config); details=[]; summaries=[]; rng=np.random.default_rng(a.seed)
    for terrain in a.terrains:
        spec=next(s for s in manifest['cases'] if s['terrain']==terrain)
        for n in a.resolutions:
            bed,_=b.initial(spec,n)
            for eta in a.etas:
                for model in a.models:
                    T=Tangent(bed,eta,w,model,tau); tag=dict(terrain=terrain,eta=eta,n=n,model=model,case=spec['case'])
                    print('RUN',a.mode,tag,flush=True)
                    if a.mode=='verify':
                        rr,ss=verify(T,rng); details.extend(dict(**tag,**r) for r in rr);summaries.append(dict(**tag,**ss))
                    elif a.mode=='spectrum':
                        for limiter in a.limiters:
                            for which in a.which:
                                rr,ss=spectra(T,limiter,a,which); details.extend(dict(**tag,limiter=limiter,which=which,**r) for r in rr);summaries.append(dict(**tag,limiter=limiter,which=which,**ss));print('SPECTRUM',limiter,which,ss,flush=True)
                    else:
                        for kind in a.directions:
                            for fac in a.dt_factors:
                                rr,ss=probe(T,kind,fac,a);details.extend(dict(**tag,direction=kind,dt_factor=fac,**r) for r in rr);summaries.append(dict(**tag,direction=kind,dt_factor=fac,**ss));print('PROBE',kind,fac,ss,flush=True)
                    write(a.out/'details.csv',details);write(a.out/'summary.csv',summaries);dump(a.out/'summary.json',dict(version=VERSION,mode=a.mode,rows=summaries,notes=['Spectra are frozen-reconstruction surrogates, not eigenvalues of nonsmooth HLL2.','No converged positive eigenvalue does not prove stability.','Actual probes use paired nonlinear SSPRK3 trajectories and fixed step sizes; water energy excludes memory and is not a closed-boundary conservation identity.','Fitted coefficients are reused unchanged at all grids; non-64 grids are diagnostic, not calibrated models.']))
    plots(a.out,a.mode,details)
    if a.mode=='verify' and not all(r['pass_check'] for r in summaries): raise SystemExit('TANGENT VERIFICATION FAILED: see summary.csv')
    print('COMPLETE',a.out,flush=True)

if __name__=='__main__':main()
