#!/usr/bin/env python3
"""Wet-bed hydrostatic reconstruction FV, HLL/Rusanov, SSPRK3, adaptive CFL.
No JAX or training. Audusse-type hydrostatic reconstruction with limited linear
eta, bed and velocity reconstruction and centred cell bed source. Extrapolation
boundaries. Only fully wet cell states tested; not a wet/dry or entropy proof.
"""
import argparse,json,time
from pathlib import Path
import numpy as np
import rev03_canonical_benchmarks_v1 as c
import rev03de_radial_bathymetry_v1 as rad
import rev09x4b_temporal_alignment_v1 as al
import rev09x_propagation_diagnostics_v1 as d
import matplotlib.pyplot as plt
G=1.; FLOOR=1e-10; CFL=.35
METHODS={'hll1':(1,'hll'),'hll2':(2,'hll'),'rusanov2':(2,'rusanov')}

def minmod(a,b):return np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),0.)
def check(q):
    if not np.isfinite(q).all() or q[...,0].min()<=FLOOR:raise FloatingPointError('invalid wet cell state')
def flux(h,u,v,axis):
    q=np.stack([h,h*u,h*v],-1);f=q*(u if axis==0 else v)[...,None];f[...,axis+1]+=.5*G*h*h
    return q,f

def directional(q,b,dx,axis,order,kind):
    # Work in (normal,tangent,channel); transverse axis is unchanged.
    z=np.swapaxes(q,0,axis);bed=np.swapaxes(b,0,axis);h=z[...,0];u=z[...,1]/h;v=z[...,2]/h
    w=np.stack([h+bed,bed,u,v],-1);p=np.pad(w,((1,1),(0,0),(0,0)),mode='edge')
    s=np.zeros_like(p)
    if order==2:
        s[1:-1]=minmod(p[1:-1]-p[:-2],p[2:]-p[1:-1])
        # Scale all slopes if reconstructed depth would be too small. No cell clipping.
        dh=s[1:-1,...,0]-s[1:-1,...,1]
        fac=np.minimum(1.,np.divide(2*(h-FLOOR),abs(dh),out=np.full_like(h,np.inf),where=abs(dh)>0));s[1:-1]*=fac[...,None]
    L=p[:-1]+.5*s[:-1];R=p[1:]-.5*s[1:]
    hl=L[...,0]-L[...,1];hr=R[...,0]-R[...,1];bstar=np.maximum(L[...,1],R[...,1]);a=np.maximum(0.,L[...,0]-bstar);e=np.maximum(0.,R[...,0]-bstar)
    ql,fl=flux(a,L[...,2],L[...,3],axis);qr,fr=flux(e,R[...,2],R[...,3],axis)
    ul=L[...,axis+2];ur=R[...,axis+2];cl=np.sqrt(G*a);cr=np.sqrt(G*e)
    if kind=='hll':
        sl=np.minimum(0,np.minimum(ul-cl,ur-cr));sr=np.maximum(0,np.maximum(ul+cl,ur+cr));den=sr-sl
        f=np.divide(sr[...,None]*fl-sl[...,None]*fr+(sl*sr)[...,None]*(qr-ql),den[...,None],out=np.zeros_like(fl),where=den[...,None]>0)
        speed=float(np.max(np.maximum(-sl,sr)))
    else:
        amax=np.maximum(abs(ul)+cl,abs(ur)+cr);f=.5*(fl+fr-amax[...,None]*(qr-ql));speed=float(amax.max())
    # Left and right cells receive the same mass flux, distinct pressure corrections.
    fm=f.copy();fp=f.copy();fm[...,axis+1]+=.5*G*(hl*hl-a*a);fp[...,axis+1]+=.5*G*(hr*hr-e*e)
    rhs=-(fm[1:]-fp[:-1])/dx
    # Within-cell source for linearly reconstructed bed (zero for first order).
    wl=p[1:-1]-.5*s[1:-1];wr=p[1:-1]+.5*s[1:-1];hlc=wl[...,0]-wl[...,1];hrc=wr[...,0]-wr[...,1]
    rhs[...,axis+1]-=G*.5*(hlc+hrc)*(wr[...,1]-wl[...,1])/dx
    outflow=float(dx*np.sum(f[-1,...,0]-f[0,...,0]))
    return np.swapaxes(rhs,0,axis),outflow,speed

def rhs(q,b,dx,method):
    check(q);order,kind=METHODS[method];fx,bx,sx=directional(q,b,dx,0,order,kind);fy,by,sy=directional(q,b,dx,1,order,kind)
    return fx+fy,bx+by,(sx+sy)/dx

def mass(q,dx):return float(q[...,0].sum()*dx*dx)
def integrate(q0,b,ts,method,cfl=CFL):
    q=q0.astype(float).copy();b=b.astype(float);dx=5/len(b);check(q);frames=[q.copy()];m0=mass(q,dx);budget=0.;nsteps=rejects=0;min_depth=float(q[...,0].min());max_defect=max_cfl=0.;t=float(ts[0]);start=time.perf_counter();history=[]
    for target in ts[1:]:
        while t<target-1e-13:
            k1,f1,s1=rhs(q,b,dx,method);dt=min(target-t,cfl/max(s1,1e-14));accepted=False
            for _ in range(24):
                try:
                    q1=q+dt*k1;check(q1);k2,f2,s2=rhs(q1,b,dx,method)
                    q2=q+.25*((q1-q)+dt*k2);check(q2);k3,f3,s3=rhs(q2,b,dx,method)
                    qn=q+(2/3)*((q2-q)+dt*k3);check(qn)
                    stage_cfl=dt*max(s1,s2,s3)
                    if stage_cfl>cfl*(1+1e-12):raise FloatingPointError('stage CFL exceeded')
                    accepted=True;break
                except FloatingPointError:dt*=.5;rejects+=1
            if not accepted or dt<1e-13:raise RuntimeError('step rejection limit')
            budget+=dt*(f1/6+f2/6+2*f3/3);q=qn;t+=dt;nsteps+=1
            min_depth=min(min_depth,float(q1[...,0].min()),float(q2[...,0].min()),float(q[...,0].min()));max_cfl=max(max_cfl,stage_cfl);max_defect=max(max_defect,abs(mass(q,dx)-m0+budget))
        t=float(target);frames.append(q.copy());history.append(dict(time=t,mass=mass(q,dx),integrated_outflow=budget,mass_defect=mass(q,dx)-m0+budget))
    return np.stack(frames),dict(seconds=time.perf_counter()-start,accepted_steps=nsteps,rejected_steps=rejects,min_stage_depth=min_depth,max_stage_cfl=max_cfl,max_mass_defect=max_defect,relative_mass_defect=max_defect/m0,net_boundary_mass_outflow=budget,relative_mass_change=(mass(q,dx)-m0)/m0),history

def self_test():
    x=-2.5+(np.arange(64)+.5)*5/64;X,Y=np.meshgrid(x,x,indexing='ij');rows=[]
    for m in METHODS:
        for b in [np.zeros_like(X),.2*np.exp(-X*X-Y*Y),.23*np.exp(-((X+Y)/.5)**2),.2*(X>0)]:
            for eta in [1.,1.5,2.]:
                q=np.zeros((64,64,3));q[...,0]=eta-b;k,f,s=rhs(q,b,5/64,m);err=float(abs(k).max());assert err<1e-11 and abs(f)<1e-13
                rows.append(dict(method=m,eta=eta,rhs_max=err))
        b=.2*np.exp(-X*X-Y*Y);q=np.stack([1.5-b+.05*np.sin(X),.05*np.cos(Y),.03*np.sin(X)],-1);k,f,s=rhs(q,b,5/64,m);defect=abs(float(k[...,0].sum()*(5/64)**2)+f);assert defect<1e-11
        pred,stats,_=integrate(q,b,np.linspace(0,.1,6),m);assert stats['relative_mass_defect']<1e-12 and stats['min_stage_depth']>0
        # Flat uniform flow and transposed x/y operator covariance.
        q=np.broadcast_to(np.array([1.5,.15,-.07]),(64,64,3)).copy();k,_,_=rhs(q,np.zeros_like(b),5/64,m);assert abs(k).max()<1e-12
        q=np.stack([1.5-b+.03*np.sin(X),.04*np.cos(Y),.01*np.sin(X)],-1);k,_,_=rhs(q,b,5/64,m);kt,_,_=rhs(q.transpose(1,0,2)[...,[0,2,1]],b.T,5/64,m);assert np.max(abs(k-kt.transpose(1,0,2)[...,[0,2,1]]))<1e-12
    return dict(pass_check=True,equilibrium_checks=len(rows),max_equilibrium_rhs=max(r['rhs_max'] for r in rows),checks=rows,mass_balance_and_axis_swap='passed')

def plots(folder,z,p,case,method):
    b,x,y=z['bathymetry'],z['x'],z['y'];r=z['pyclaw_n256'];X,Y=np.meshgrid(x,y,indexing='ij');qq=[r,z['original'],z['fixed_eta1p5'],p];labels=['Restricted PyClaw 256²','Submitted PI-CFO','Fixed equilibrium',method+' physical FV'];h=[a[-1,...,0]+b for a in qq];lo=min(a.min() for a in h);hi=max(a.max() for a in h)
    fig=plt.figure(figsize=(10,7),layout='constrained');axs=[]
    for j,a in enumerate(h):
        ax=fig.add_subplot(2,2,j+1,projection='3d');axs.append(ax);im=ax.plot_surface(X,Y,a,cmap='viridis',vmin=lo,vmax=hi,linewidth=0,rcount=64,ccount=64);ax.plot_surface(X,Y,b,cmap='terrain',alpha=.55,linewidth=0);ax.set(zlim=(min(0,b.min()),hi+.03),xlabel='x',ylabel='y',title=labels[j]);ax.view_init(26,-55)
    fig.colorbar(im,ax=axs,shrink=.65,label='Free surface');d.save(fig,folder,'01_surfaces')
    fig,axs=plt.subplots(2,2,figsize=(7.1,6.4),layout='constrained');uv=[a[-1,...,1:]/a[-1,...,0,None] for a in qq];sp=[np.linalg.norm(a,axis=-1) for a in uv];lim=max(a.max() for a in sp);s=3
    for ax,a,v,l in zip(axs.ravel(),sp,uv,labels):
        im=ax.pcolormesh(X,Y,a,vmin=0,vmax=lim,shading='nearest');ax.quiver(X[::s,::s],Y[::s,::s],v[::s,::s,0],v[::s,::s,1],scale=1.5,scale_units='xy',angles='xy',color='white',width=.003);ax.set_aspect('equal');ax.set(xlabel='x',ylabel='y',title=l)
    fig.colorbar(im,ax=axs.ravel().tolist(),label='Speed');d.save(fig,folder,'02_velocity_maps')
    fig,axs=plt.subplots(1,3,figsize=(9,3),layout='constrained')
    for a,l in zip(qq,labels):
        for ax,val,yl in zip(axs,al.prof(a[-1:],b,x,y,d.CASES[case]),['Free surface','Radial velocity','Radial momentum']):ax.plot(d.R,val[0],label=l);ax.set(xlabel='Radius',ylabel=yl);ax.grid(alpha=.2)
    axs[0].legend(fontsize=6);d.save(fig,folder,'03_radial_profiles')

def radial_metrics(q,z,case):
    r=z['pyclaw_n256'];out=al.features(q,r,z,case);eta,ur,mr=al.prof(q,z['bathymetry'],z['x'],z['y'],d.CASES[case]);rev=[float(t) for t,v in zip(z['time'],ur) if d.reversal(v) is not None];out['first_detected_reversal_time']=rev[0] if rev else None
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--mode',choices=['self-test','equilibrium','canonical','radial'],required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--input',type=Path,default=Path('results/pof_revision/REV03DE_MPS_full_v1'));p.add_argument('--references',type=Path,default=Path('results/pof_revision/REV03DE_reference_full_v1'));p.add_argument('--canonical',type=Path,default=Path('results/pof_revision/REV03_reference_full_v1'));p.add_argument('--methods',nargs='+',choices=METHODS,default=list(METHODS));p.add_argument('--cases',nargs='+');p.add_argument('--resolutions',nargs='+',type=int,choices=[64,128,256],default=[64]);p.add_argument('--tfinal',type=float,default=1.);p.add_argument('--no-plots',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    checks=self_test();d.dump(a.out/'self_test.json',checks)
    if a.mode=='self-test':print(json.dumps(checks,indent=2));return
    ts=c.times(a.tfinal,.02);rows=[]
    if a.mode=='radial':
        cfg=json.loads((a.input/'configuration.json').read_text());assert cfg['checkpoint_sha256']==d.EXPECTED
        cases=a.cases or list(rad.CASES)
    elif a.mode=='canonical':cases=a.cases or ['smooth_simple_wave','wet_dam_break']
    else:cases=a.cases or ['lake_gaussian_eta1p5','lake_gaussian_eta1p0','lake_ridge_eta1p5']
    for case in cases:
        for n in a.resolutions:
            native_verified=False
            if a.mode=='radial':
                z=al.load_case(a.input,a.references,case,cfg);z={k:(v[:len(ts)] if k in ['time','pyclaw_n64','pyclaw_n128','pyclaw_n256','original','fixed_eta1p5'] else v) for k,v in z.items()};assert len(ts)<=51
                if n==64:x,b,q0=z['x'],z['bathymetry'],z['initial']
                else:
                    # Use native reference initial states, verify deterministic reconstruction and restriction.
                    x,b,q0=rad.initial(case,n);native=a.references/case/f'native_n{n}.npz'
                    if native.is_file():
                        with np.load(native,allow_pickle=False) as g:
                            for k,v in [('x',x),('bathymetry',b),('initial',q0)]:assert np.array_equal(g[k],v),k
                            assert np.allclose(rad.restrict(g['reference'][:len(ts)],64),z[f'pyclaw_n{n}'],rtol=0,atol=1e-12)
                        native_verified=True
                    assert np.allclose(rad.restrict(q0,64),z['initial'],rtol=0,atol=1e-7)
            elif a.mode=='equilibrium':
                x,b,eta=c.bed_eta(case,n);b=b.astype(float);q0=np.zeros((n,n,3));q0[...,0]=eta-b
            else:
                x,b,eta,ref=c.exact(case,n,ts);q0=ref[0].astype(np.float32)
                if n==64:
                    with np.load(a.canonical/case/'n64/reference.npz',allow_pickle=False) as g:
                        assert np.array_equal(g['initial'],q0) and np.array_equal(g['bathymetry'],b) and np.allclose(g['exact'][:len(ts)],ref,rtol=0,atol=1e-12)
            for m in a.methods:
                folder=a.out/case/f'n{n}'/m;folder.mkdir(parents=True,exist_ok=True)
                q,stats,hist=integrate(q0,b,ts,m);assert stats['relative_mass_defect']<1e-10
                row=dict(case=case,resolution=n,method=m,**stats)
                if a.mode=='radial':
                    pc=rad.restrict(q,64);row.update(radial_metrics(pc,z,case));row['native_fine_initial_verified']=native_verified;row['common_reference_sha256']=cfg['reference_hashes'][case];np.savez_compressed(folder/'fields.npz',time=ts,x=x,y=x,bathymetry=b,initial=q0,prediction=q,prediction64=pc)
                    if not a.no_plots:plots(folder,z,pc,case,m)
                elif a.mode=='equilibrium':
                    row.update(max_depth_drift=float(abs(q[...,0]-q0[...,0]).max()),max_momentum=float(abs(q[...,1:]).max()));assert max(row['max_depth_drift'],row['max_momentum'])<1e-10
                else:
                    row.update(c.measure(q,ref,ref[0],case));c.add_features(row,q,ref,x,ts,case);np.savez_compressed(folder/'fields.npz',time=ts,x=x,y=x,bathymetry=b,initial=q0,prediction=q,exact=ref)
                    if not a.no_plots:c.plots(folder,case,x,ts,ref,{m:q})
                d.csvout(folder/'mass_history.csv',hist);rows.append(row);d.csvout(a.out/'metrics.csv',rows);print(case,n,m,row.get('full_rel_l2',row.get('rel_l2',row.get('max_depth_drift'))),flush=True)
    conv=[]
    if a.mode=='canonical':
        for case in cases:
            for m in a.methods:
                rr=sorted([z for z in rows if z['case']==case and z['method']==m],key=lambda z:z['resolution'])
                for lo,hi in zip(rr[:-1],rr[1:]):
                    for key in ['rel_l2','depth_mae','perturbation_rel_l2']:
                        if lo.get(key) and hi.get(key):conv.append(dict(case=case,method=m,metric=key,coarse=lo['resolution'],fine=hi['resolution'],observed_order=float(np.log(lo[key]/hi[key])/np.log(hi['resolution']/lo['resolution']))))
        d.csvout(a.out/'convergence.csv',conv)
    if a.mode=='radial':
        for case in cases:
            for m in a.methods:
                rr=sorted([z for z in rows if z['case']==case and z['method']==m],key=lambda z:z['resolution'])
                for lo,hi in zip(rr[:-1],rr[1:]):
                    with np.load(a.out/case/f"n{lo['resolution']}"/m/'fields.npz',allow_pickle=False) as l, np.load(a.out/case/f"n{hi['resolution']}"/m/'fields.npz',allow_pickle=False) as h:
                        ql=l['prediction64'];qh=h['prediction64']
                        conv.append(dict(case=case,method=m,coarse=lo['resolution'],fine=hi['resolution'],common_grid=64,relative_difference=al.norm(ql-qh)/al.norm(qh),coarse_error_to_ref=lo['full_rel_l2'],fine_error_to_ref=hi['full_rel_l2']))
        d.csvout(a.out/'common_grid_refinement.csv',conv)
    d.dump(a.out/'summary.json',dict(status='completed',mode=a.mode,completed=len(rows),cfl=CFL,precision='float64',boundary='extrapolation',integrator='SSPRK3',note='Independent wet-bed physical backbone. Runtime single run, no neural training; radial errors common 64 grid against restricted PyClaw 256.',rows=rows))
if __name__=='__main__':main()
