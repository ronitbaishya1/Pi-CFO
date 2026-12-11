#!/usr/bin/env python3
"""REV09X6A: exact semi-discrete HLL2 closure extraction and reference-driven oracle.
Run from repo root. No training. Uses saved native HLL2 trajectories, not PyClaw
finite differences as generator labels. Fully wet, extrapolation boundaries.
The oracle uses reference information at future stage times; not deployable.
"""
import argparse, json, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import rev09x5_wb_fv_backbone_v1 as fv
import rev03de_radial_bathymetry_v1 as rad
import rev09x_propagation_diagnostics_v1 as d
import rev09x4b_temporal_alignment_v1 as al
G=fv.G
FLOOR=fv.FLOOR
minmod=fv.minmod
flux=fv.flux
def directional_parts(q,b,dx,axis,order,kind):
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
    source=((fp-f)[:-1]-(fm-f)[1:])/dx
    # Within-cell source for linearly reconstructed bed (zero for first order).
    wl=p[1:-1]-.5*s[1:-1];wr=p[1:-1]+.5*s[1:-1];hlc=wl[...,0]-wl[...,1];hrc=wr[...,0]-wr[...,1]
    source[...,axis+1]-=G*.5*(hlc+hrc)*(wr[...,1]-wl[...,1])/dx
    outflow=float(dx*np.sum(f[-1,...,0]-f[0,...,0]))
    return np.swapaxes(f,0,axis),np.swapaxes(source,0,axis)

def div(fx,fy,dx):
    return (fx[1:]-fx[:-1]+fy[:,1:]-fy[:,:-1])/dx
def outflow(fx,fy,dx):
    return float(dx*(np.sum(fx[-1,:,0]-fx[0,:,0])+np.sum(fy[:,-1,0]-fy[:,0,0])))
def norm(z):return float(np.linalg.norm(np.asarray(z).ravel()))
def rel(a,b):return d.ratio(norm(a-b),norm(b))
def restrict(q,n):return rad.restrict(q,n)
def face_restrict(f,n,axis):
    # Aligned normal faces, averaging only transverse subfaces.
    z=np.swapaxes(f,0,axis)
    N=z.shape[1];r=N//n
    if N%n or z.shape!=(N+1,N,3):raise ValueError("unaligned face grid")
    return np.swapaxes(z[::r].reshape(n+1,n,r,3).mean(2),0,axis)
def parts(q,b):
    fv.check(q);dx=5/len(b)
    fx,sx=directional_parts(q,b,dx,0,2,'hll')
    fy,sy=directional_parts(q,b,dx,1,2,'hll')
    s=sx+sy;k=-div(fx,fy,dx)+s
    ref,flow,_=fv.rhs(q,b,dx,'hll2')
    err=float(np.max(abs(k-ref)))
    if err>1e-10 or abs(outflow(fx,fy,dx)-flow)>1e-10:
        raise ValueError(f'backbone decomposition mismatch {err}')
    return k,fx,fy,s,err
def closure(q,b,n):
    dx=5/n;qh=restrict(q,n);bh=restrict(b[...,None],n)[...,0]
    k,fx,fy,s,e=parts(q,b);kc,cx,cy,sc,ec=parts(qh,bh)
    fk=restrict(k,n)
    fdx=face_restrict(fx,n,0)-cx;fdy=face_restrict(fy,n,1)-cy
    ds=restrict(s,n)-sc
    cf=-div(fdx,fdy,dx);total=fk-kc;out=outflow(fdx,fdy,dx)
    defect=float(np.max(abs(total-cf-ds)))
    mass=float(abs(total[...,0].sum()*dx**2+out))
    commute=float(np.max(abs(restrict(div(fx,fy,5/len(b)),n)-div(face_restrict(fx,n,0),face_restrict(fy,n,1),dx))))
    if max(defect,mass,commute,np.max(abs(ds[...,0])))>1e-10:
        raise ValueError('closure identity failed')
    return dict(q=qh,bed=bh,fine_rhs=fk,coarse_rhs=kc,delta_fx=fdx,delta_fy=fdy,delta_source=ds,
                flux_rhs=cf,closure=total,closure_outflow=out,identity_max=defect,mass_defect=mass,
                commute_max=commute,backbone_max=max(e,ec))
def self_test():
    n=16;N=32;x=-2.5+(np.arange(N)+.5)*5/N;X,Y=np.meshgrid(x,x,indexing='ij')
    beds=[np.zeros_like(X),.2*np.exp(-X*X-Y*Y),.23*np.exp(-((X+Y)/.5)**2),.2*(X>0)]
    rows=[]
    for i,b in enumerate(beds):
        for eta in [1.,1.5,2.]:
            q=np.stack([eta-b,np.zeros_like(b),np.zeros_like(b)],-1)
            z=closure(q,b,n)
            assert np.max(abs(z['closure']))<1e-10
            rows.append(dict(bed=i,eta=eta,total_max=float(np.max(abs(z['closure']))),
                             flux_max=float(np.max(abs(z['flux_rhs']))),source_max=float(np.max(abs(z['delta_source'])))))
        q=np.stack([1.5-b+.1*np.sin(X),.08*np.cos(Y),.04*np.sin(X)],-1)
        z=closure(q,b,n)
        if i==0:assert np.max(abs(z['delta_source']))<1e-12
    # Arbitrary face field commutation, including nonzero boundary flux.
    rng=np.random.default_rng(11);fx=rng.normal(size=(N+1,N,3));fy=rng.normal(size=(N,N+1,3))
    err=np.max(abs(restrict(div(fx,fy,5/N),n)-div(face_restrict(fx,n,0),face_restrict(fy,n,1),5/n)))
    assert err<1e-10
    # Independent reference-driven time integrator, zero closure agrees with original.
    q0=restrict(q,n);b0=restrict(b[...,None],n)[...,0];ts=np.arange(6)*.02
    ref,_,_=fv.integrate(q0,b0,ts,'hll2')
    z=dict(time=ts,reference=ref,bathymetry=b0,flux_rhs=np.zeros_like(ref),
           delta_source=np.zeros_like(ref),closure_outflow=np.zeros(len(ts)))
    pred,stats,_=oracle(z,'full')
    er=float(np.max(abs(ref-pred)));assert er<1e-11 and stats['relative_mass_defect']<1e-12
    return dict(pass_check=True,equilibrium_checks=len(rows),equilibrium=rows,
                face_commutation_max=float(err),zero_forcing_rollout_max=er)
def sha(p):return d.sha(p)
def load(p):
    with np.load(p,allow_pickle=False) as f:return {k:f[k] for k in f.files}
def load_native(a,case,N):
    p=a.fine_root/case/f'n{N}'/'hll2'/'fields.npz'
    if not p.is_file():raise FileNotFoundError(f'Missing native HLL2 trajectory: {p}')
    z=load(p);t=z['time'];q=z['prediction'];b=z['bathymetry'];x=z['x']
    if q.shape!=(len(t),N,N,3) or b.shape!=(N,N) or not np.allclose(t,np.arange(51)*.02,atol=1e-10,rtol=0):
        raise ValueError('unexpected native field layout or time grid')
    for k in ('x','y'):
        if not np.allclose(z[k],-2.5+(np.arange(N)+.5)*5/N,rtol=0,atol=1e-12):raise ValueError('grid mismatch')
    xr,br,qr=rad.initial(case,N)
    if not np.array_equal(br,b) or not np.array_equal(qr,z['initial']) or not np.array_equal(q[0],qr):
        raise ValueError('native initial or bed mismatch')
    if not np.allclose(restrict(q,64),z['prediction64'],atol=1e-12,rtol=0):raise ValueError('saved restriction mismatch')
    fv.check(q)
    return p,z
def extract(q,b,t,n):
    vals=[closure(v,b,n) for v in q]
    keys=('q','fine_rhs','coarse_rhs','delta_fx','delta_fy','delta_source','flux_rhs','closure','closure_outflow')
    a={k:np.stack([z[k] for z in vals]) for k in keys}
    a['reference']=a.pop('q');a['bathymetry']=vals[0]['bed'];a['time']=t
    audit={k:max(z[k] for z in vals) for k in ('identity_max','mass_defect','commute_max','backbone_max')}
    rows=[]
    for i,z in enumerate(vals):
        r=dict(time=float(t[i]),**{k:float(z[k]) for k in audit},closure_outflow=z['closure_outflow'])
        for j,channel in enumerate(('h','hu','hv')):
            c=z['closure'][...,j];f=z['flux_rhs'][...,j];s=z['delta_source'][...,j];base=z['fine_rhs'][...,j]
            for key,arr in [('closure',c),('flux',f),('source',s),('fine_rhs',base)]:
                r[f'{channel}_{key}_rms']=float(np.sqrt(np.mean(arr*arr)))
            r[f'{channel}_closure_to_fine_rhs']=d.ratio(norm(c),norm(base))
            r[f'{channel}_flux_only_relative_miss']=d.ratio(norm(s),norm(c))
        rows.append(r)
    cadence=[]
    # Diagnostic only: sampled time derivative is not exact semi-discrete RHS.
    for stride in (1,2):
        ii=np.arange(stride,len(t)-stride)
        fd=(a['reference'][ii+stride]-a['reference'][ii-stride])/(t[ii+stride]-t[ii-stride])[:,None,None,None]
        for j,ch in enumerate(('h','hu','hv')):
            cadence.append(dict(stride=stride,channel=ch,relative_to_rhs=rel(fd[...,j],a['fine_rhs'][ii,...,j]),
                                relative_to_closure=d.ratio(norm(fd[...,j]-a['fine_rhs'][ii,...,j]),norm(a['closure'][ii,...,j]))))
    return a,audit,rows,cadence
def oracle(z,method):
    tgrid=z['time'];b=z['bathymetry'];q=z['reference'][0].copy();dx=5/len(b)
    force=z['flux_rhs'] if method=='flux_only' else z['flux_rhs']+z['delta_source']
    if method=='baseline':force=np.zeros_like(force)
    boundary=z['closure_outflow'] if method!='baseline' else np.zeros(len(tgrid))
    def stage(q,t):
        k,f,s=fv.rhs(q,b,dx,'hll2')
        j=int(np.clip(np.searchsorted(tgrid,t,side='right')-1,0,len(tgrid)-2))
        w=float(np.clip((t-tgrid[j])/(tgrid[j+1]-tgrid[j]),0,1))
        return k+(1-w)*force[j]+w*force[j+1],f+(1-w)*boundary[j]+w*boundary[j+1],s
    m0=fv.mass(q,dx);budget=0.;t=float(tgrid[0]);frames=[q.copy()]
    hist=[];accepted=rejected=0;minimum=float(q[...,0].min());maxdef=0.;maxcfl=0.;start=time.perf_counter()
    for target in tgrid[1:]:
        while t<target-1e-13:
            k1,f1,s1=stage(q,t);dt=min(target-t,fv.CFL/max(s1,1e-14))
            for i in range(24):
                try:
                    q1=q+dt*k1;fv.check(q1);k2,f2,s2=stage(q1,t+dt)
                    q2=q+.25*((q1-q)+dt*k2);fv.check(q2);k3,f3,s3=stage(q2,t+.5*dt)
                    qn=q+(2/3)*((q2-q)+dt*k3);fv.check(qn)
                    cfl=dt*max(s1,s2,s3)
                    if cfl>fv.CFL*(1+1e-12):raise FloatingPointError('stage CFL')
                    break
                except FloatingPointError:
                    dt*=.5;rejected+=1
            else:raise RuntimeError('oracle rejection limit')
            if dt<1e-13:raise RuntimeError('step too small')
            budget+=dt*(f1/6+f2/6+2*f3/3);q=qn;t+=dt;accepted+=1
            minimum=min(minimum,float(q1[...,0].min()),float(q2[...,0].min()),float(q[...,0].min()))
            maxcfl=max(maxcfl,cfl);maxdef=max(maxdef,abs(fv.mass(q,dx)-m0+budget))
        t=float(target);frames.append(q.copy())
        hist.append(dict(time=t,mass=fv.mass(q,dx),integrated_outflow=budget,mass_defect=fv.mass(q,dx)-m0+budget))
    stats=dict(seconds=time.perf_counter()-start,accepted_steps=accepted,rejected_steps=rejected,
               min_stage_depth=minimum,max_stage_cfl=maxcfl,relative_mass_defect=maxdef/m0)
    if stats['relative_mass_defect']>1e-10:raise ValueError('mass budget failed')
    return np.stack(frames),stats,hist
def target_plots(folder,z):
    t=z['time'];names=['closure','flux_rhs','delta_source'];labels=['Total closure','Flux divergence correction','Bed/source correction']
    j=int(np.argmin(abs(t-.8)))
    fig,axs=plt.subplots(3,3,figsize=(8,7),layout='constrained')
    for i,ch in enumerate(['h','hu','hv']):
        lim=max(float(np.max(abs(z[k][j,...,i]))) for k in names);lim=max(lim,1e-14)
        for a,k,l in zip(axs[i],names,labels):
            im=a.imshow(z[k][j,...,i].T,origin='lower',extent=(-2.5,2.5,-2.5,2.5),cmap='RdBu_r',vmin=-lim,vmax=lim)
            a.set(xlabel='x',ylabel=ch+' / y')
            if i==0:a.set_title(l,fontsize=9)
        fig.colorbar(im,ax=axs[i].tolist(),shrink=.75)
    fig.suptitle(f'HLL2 fine-to-coarse closure at t={t[j]:.2f}')
    d.save(fig,folder,'01_closure_maps')
    fig,axs=plt.subplots(1,3,figsize=(9,3),layout='constrained')
    for i,a in enumerate(axs):
        for k,l in zip(names,labels):
            a.plot(t,np.sqrt(np.mean(z[k][...,i]**2,axis=(1,2))),label=l)
        a.set(xlabel='Time',ylabel=['Mass RHS RMS','x-momentum RHS RMS','y-momentum RHS RMS'][i]);a.grid(alpha=.2)
    axs[0].legend(fontsize=6);d.save(fig,folder,'02_closure_history')
def oracle_plots(folder,z,old,preds,case):
    x=old['x'];X,Y=np.meshgrid(x,x,indexing='ij');b=z['bathymetry']
    qq=[old['pyclaw_n256'],z['reference'],old['original'],preds['baseline'],preds['flux_only'],preds['full']]
    labels=['PyClaw 256² restricted','Fine HLL2 restricted','Submitted CFO','Matched coarse HLL2','Flux-only oracle','Full closure oracle']
    h=[q[-1,...,0]+b for q in qq];lo=min(a.min() for a in h);hi=max(a.max() for a in h)
    fig=plt.figure(figsize=(12,7),layout='constrained');axs=[]
    for j,(v,l) in enumerate(zip(h,labels)):
        ax=fig.add_subplot(2,3,j+1,projection='3d');axs.append(ax)
        im=ax.plot_surface(X,Y,v,cmap='viridis',vmin=lo,vmax=hi,rcount=64,ccount=64,linewidth=0)
        ax.plot_surface(X,Y,b,cmap='terrain',alpha=.5,linewidth=0)
        ax.set(xlabel='x',ylabel='y',zlim=(min(0,b.min()),hi+.03),title=l);ax.view_init(26,-55)
    fig.colorbar(im,ax=axs,shrink=.6,label='Free surface');d.save(fig,folder,'03_oracle_surfaces')
    uv=[q[-1,...,1:]/q[-1,...,0,None] for q in qq];speeds=[np.linalg.norm(v,axis=-1) for v in uv]
    lim=max(v.max() for v in speeds);fig,axs=plt.subplots(2,3,figsize=(9,6),layout='constrained')
    for a,u,v,l in zip(axs.ravel(),uv,speeds,labels):
        im=a.pcolormesh(X,Y,v,vmin=0,vmax=lim,shading='nearest')
        sl=slice(None,None,3);a.quiver(X[sl,sl],Y[sl,sl],u[sl,sl,0],u[sl,sl,1],scale=1.5,scale_units='xy',angles='xy',color='white',width=.003)
        a.set_aspect('equal');a.set(xlabel='x',ylabel='y',title=l)
    fig.colorbar(im,ax=axs.ravel().tolist(),label='Speed');d.save(fig,folder,'04_oracle_velocity')
    fig,axs=plt.subplots(1,3,figsize=(10,3.5),layout='constrained')
    for q,l in zip(qq,labels):
        for a,v,yl in zip(axs,al.prof(q[-1:],b,x,x,d.CASES[case]),['Free surface','Radial velocity','Radial momentum']):
            a.plot(d.R,v[0],label=l);a.set(xlabel='Radius',ylabel=yl);a.grid(alpha=.2)
    axs[0].legend(fontsize=6);d.save(fig,folder,'05_oracle_radial_profiles')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=['self-test','extract','all'],required=True)
    p.add_argument('--fine-root',type=Path,default=Path('results/pof_revision/REV09X5G_radial_refinement_v1'))
    p.add_argument('--input',type=Path,default=Path('results/pof_revision/REV03DE_MPS_full_v1'))
    p.add_argument('--references',type=Path,default=Path('results/pof_revision/REV03DE_reference_full_v1'))
    p.add_argument('--cases',nargs='+',choices=list(rad.CASES),default=['D1_center_flat','E2_shift_ridge'])
    p.add_argument('--fine-resolutions',nargs='+',type=int,choices=[128,256],default=[128,256])
    p.add_argument('--out',type=Path,required=True);p.add_argument('--no-plots',action='store_true')
    a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    checks=self_test();d.dump(a.out/'self_test.json',checks)
    if a.mode=='self-test':print(json.dumps(checks,indent=2));return
    cfg=json.loads((a.input/'configuration.json').read_text())
    if cfg['checkpoint_sha256']!=d.EXPECTED:raise ValueError('original CFO provenance mismatch')
    summary=[];metrics=[];all_rows=[];all_cadence=[];scale_rows=[]
    for case in a.cases:
        old=al.load_case(a.input,a.references,case,cfg)
        extracted={}
        for N in a.fine_resolutions:
            path,f=load_native(a,case,N);folder=a.out/case/f'n{N}_to64';folder.mkdir(parents=True,exist_ok=True)
            z,audit,rows,cadence=extract(f['prediction'],f['bathymetry'].astype(float),f['time'],64)
            if not np.allclose(z['reference'][0],old['initial'],rtol=0,atol=1e-7) or not np.allclose(z['bathymetry'],old['bathymetry'],rtol=0,atol=1e-7):
                raise ValueError('coarse representation mismatch')
            if not np.allclose(z['time'],old['time'],rtol=0,atol=1e-10):raise ValueError('time mismatch')
            np.savez_compressed(folder/'targets.npz',**z)
            meta=dict(case=case,fine_resolution=N,coarse_resolution=64,source=str(path),source_sha256=sha(path),
                      reference_sha256=cfg['reference_hashes'][case],backbone_sha256=sha(Path(fv.__file__)),**audit)
            d.dump(folder/'audit.json',meta);summary.append(meta);extracted[N]=z
            d.csvout(folder/'closure_history.csv',rows);d.csvout(folder/'cadence.csv',cadence)
            all_rows.extend(dict(case=case,fine_resolution=N,**r) for r in rows)
            all_cadence.extend(dict(case=case,fine_resolution=N,**r) for r in cadence)
            if not a.no_plots:target_plots(folder,z)
            if a.mode=='all':
                preds={}
                for method in ['baseline','flux_only','full']:
                    q,stats,hist=oracle(z,method);preds[method]=q
                    d.csvout(folder/(method+'_mass_history.csv'),hist)
                    record=dict(case=case,fine_resolution=N,method=method,**stats)
                    for label,r in [('fine_hll2',z['reference']),('pyclaw',old['pyclaw_n256'])]:
                        for k,v in al.features(q,r,old,case).items():record[label+'_'+k]=v
                    _,ur,_=al.prof(q,z['bathymetry'],old['x'],old['y'],d.CASES[case])
                    onset=[float(tt) for tt,v in zip(z['time'],ur) if d.reversal(v) is not None]
                    record['first_detected_reversal_time']=onset[0] if onset else None
                    metrics.append(record);d.csvout(a.out/'oracle_metrics.csv',metrics)
                    print(case,N,method,record['fine_hll2_full_rel_l2'],flush=True)
                np.savez_compressed(folder/'oracle_fields.npz',time=z['time'],bathymetry=z['bathymetry'],reference=z['reference'],**preds)
                if not a.no_plots:oracle_plots(folder,z,old,preds,case)
            d.csvout(a.out/'all_closure_history.csv',all_rows);d.csvout(a.out/'all_cadence.csv',all_cadence)
            d.dump(a.out/'summary.json',dict(status='in_progress',audits=summary,oracle_rows=metrics))
        if 128 in extracted and 256 in extracted:
            lo,hi=extracted[128],extracted[256]
            for k in ['reference','closure','flux_rhs','delta_source']:
                for j,ch in enumerate(['h','hu','hv']):
                    scale_rows.append(dict(case=case,quantity=k,channel=ch,relative_difference=rel(lo[k][...,j],hi[k][...,j])))
    if scale_rows:d.csvout(a.out/'fine_scale_sensitivity.csv',scale_rows)
    d.dump(a.out/'summary.json',dict(status='completed',audits=summary,oracle_rows=metrics,
        note='Reference-driven forcing, linearly interpolated in time; not a predictive model or guaranteed upper bound. Fine reference is HLL2, independent PyClaw used only for evaluation. Flux-only may break lake-at-rest on nonflat beds.'))
if __name__=='__main__':main()
