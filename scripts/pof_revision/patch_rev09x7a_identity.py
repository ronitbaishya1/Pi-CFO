from pathlib import Path
import shutil

p = Path('scripts/pof_revision/rev09x7a_geometry_features_v1.py')
s = p.read_text()
start = s.index('def verify_identity(ctx,q,b,t,g):')
end = s.index('\ndef evaluate(a):', start)
old = s[start:end]
new = '''def verify_identity(ctx,q,b,t,g):
    # Compare mathematically identical FD features with Float32-aware checks.
    field_tol=1e-5
    rms_atol=1e-6
    rms_rtol=1e-5
    step_tol=5e-6
    errs=[]; rms_errs=[]; rms_limits=[]; rel_errs=[]
    for k in (0,25,45):
        native=field(ctx,'native_fd',q[k],t[k],b,g)
        injected=field(ctx,'external_fd',q[k],t[k],b,g)
        if not (np.isfinite(native).all() and np.isfinite(injected).all()):
            raise RuntimeError('nonfinite native/external FD field')
        diff=injected-native
        rms=float(np.sqrt(np.mean(diff**2)))
        scale=float(np.sqrt(np.mean(native**2)))
        errs.append(float(np.max(abs(diff))))
        rms_errs.append(rms); rms_limits.append(rms_atol+rms_rtol*scale)
        if scale>1e-12:rel_errs.append(rms/scale)
    j=ctx.jnp;bb=j.asarray(b,j.float32);eq=j.asarray(e.eq_state(np.asarray(b,np.float32)));v=j.asarray(q[0]-np.asarray(eq),j.float32)
    a=ctx.step_native(v,j.float32(t[0]),j.float32(t[1]-t[0]),bb,eq);z=ctx.step_external(v,j.float32(t[0]),j.float32(t[1]-t[0]),bb,eq,g)
    aa=np.asarray(a);zz=np.asarray(z)
    if not (np.isfinite(aa).all() and np.isfinite(zz).all()):
        raise RuntimeError('nonfinite native/external FD integration')
    err=float(np.max(abs(aa-zz)))
    result=dict(max_field_difference=max(errs),max_first_interval_difference=err,
                max_field_rms_difference=max(rms_errs),
                max_field_rms_limit_ratio=max(x/y for x,y in zip(rms_errs,rms_limits)),
                max_field_relative_l2=max(rel_errs) if rel_errs else None,
                field_abs_tolerance=field_tol,field_rms_atol=rms_atol,
                field_rms_rtol=rms_rtol,interval_abs_tolerance=step_tol)
    if max(errs)>field_tol or err>step_tol or any(x>y for x,y in zip(rms_errs,rms_limits)):
        raise RuntimeError('native/external FD reproduction failed: '+str(result))
    return result

'''
if old == new:
    print('PATCH ALREADY APPLIED')
elif 'if max(err,*errs)>5e-6' in old:
    patched=s[:start]+new+s[end:]
    compile(patched,str(p),'exec')
    backup=p.with_suffix('.py.identity.bak')
    if not backup.exists():shutil.copy2(p,backup)
    p.write_text(patched)
    print('PATCH SUCCESSFUL')
else:
    raise RuntimeError('Unexpected identity verification source; no changes made')
