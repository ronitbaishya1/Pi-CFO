#!/usr/bin/env python3
"""Read-only historical evidence audit and isolated training-process measurement."""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

VERSION = 'REV09X7C_v1'
STAGES = {
    'geometry': 'scripts/train_geometry_wb_bathy_bed_pi_cfo.py',
    'rollout': 'scripts/finetune_rollout_geometry_ufno.py',
    'bathy': 'scripts/train_bathy_cfo.py',
}
HIST = {
    'results/final_resolution_comparison/64_vs_zero128_vs_128/final_resolution_metrics.csv': '501cb3b61a29a8ee2fa58123d8e9a36386d9e2fcb62ac8152efeb605e27fdc6d',
    'results/final_resolution_comparison/zero_shot_64_to_128/experiment_configuration.txt': '18b396e14aa9dba36c0bb6961f56b5ab83a6545b3c5801df6eadf911afdca314',
}
PERF = [
    'results/pof_revision/REV05E_summary_v1/summary.json',
    'results/pof_revision/REV09X6C6D_report_v1/performance_summary.csv',
    'results/pof_revision/REV09X6C6E9_performance_report_v1/all_rollouts.csv',
    'results/pof_revision/REV09X6C6E9_performance_report_v1/process_memory.csv',
    'results/pof_revision/REV09X7B3_final_report_v1/resolution_summary.csv',
    'results/pof_revision/REV09X7B3_final_report_v1/timing_summary.csv',
]
TIME_RE = re.compile(r'training[_ ](?:time|seconds|duration)|(?:total|elapsed|wall)[_ ](?:time|seconds|duration)|(?:peak|max(?:imum)?)[_ ](?:rss|memory|ram|resident)|epoch[_ ](?:time|seconds|duration)|\b(?:it/s|s/it)\b',re.I)
SECRET_RE = re.compile(r'api[_ -]?key|access[_ -]?token|password|secret|authorization|wandb[_ -]?api',re.I)
FINE_RE = re.compile(r'(?:res|resolution|grid|n)[_-]?(?:128|256)(?!\d)|(?:^|[/_\-])(?:128|256)(?:[/_\-]|$)',re.I)

def dump(p, x):
    p.write_text(json.dumps(x,indent=2,allow_nan=False,default=str)+'\n')

def write_csv(p, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row)) or ['status']
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def now(): return datetime.now(timezone.utc).isoformat()

def root_check(root):
    if not (root/'scripts').is_dir() or not (root/'results').is_dir():
        raise SystemExit('Run from the CFO repository root (scripts/ and results/ must exist).')

def fresh(p):
    p.mkdir(parents=True,exist_ok=False)

def system_info():
    from importlib.metadata import version, PackageNotFoundError
    packages={}
    for name in ('jax','jaxlib','jax-metal','jax-mps','flax','optax','orbax-checkpoint','tensorflow','tensorflow-macos','numpy','h5py','scipy'):
        try: packages[name]=version(name)
        except PackageNotFoundError: packages[name]=None
    return dict(python=sys.version,executable=sys.executable,platform=platform.platform(),machine=platform.machine(),processor=platform.processor(),conda_env=os.environ.get('CONDA_DEFAULT_ENV'),requested_jax_platforms=os.environ.get('JAX_PLATFORMS'),packages=packages,threads={k:os.environ.get(k) for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','MKL_NUM_THREADS')})

def audit(a):
    root=a.root.resolve(); root_check(root); fresh(a.out)
    out=a.out.resolve(); inventory=[]; times=[]; historical=[]; datasets=[]; checkpoints=[]
    def save(p, category, copy=True):
        if not p.is_file() or p.is_symlink(): return
        rel=p.relative_to(root); size=p.stat().st_size
        if size>8*1024**2: return
        key=str(rel); digest=sha(p)
        row=dict(path=key,category=category,bytes=size,sha256=digest,copied=False)
        if copy:
            # Avoid exporting credentials from historical text logs/configs.
            try: raw=p.read_text(errors='replace')
            except OSError: raw=''
            if not SECRET_RE.search(raw):
                dest=out/'evidence'/rel; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(p,dest); row['copied']=True
        inventory.append(row)
        if p.suffix.lower() in ('.txt','.log','.out','.json','.csv','.md','.sh'):
            for i,line in enumerate(p.read_text(errors='replace').splitlines(),1):
                if TIME_RE.search(line) and not SECRET_RE.search(line) and len(line)<=1000:
                    times.append(dict(path=key,line=i,text=line.strip(),status='candidate_only_not_verified_training_duration'))
        return row
    for rel, expected in HIST.items():
        p=root/rel; row=save(p,'historical_resolution')
        historical.append(dict(path=rel,exists=p.is_file(),matches_X7B_hash=bool(row and row['sha256']==expected),sha256=row['sha256'] if row else '',copied=bool(row and row['copied'])))
    for rel in [*PERF,*STAGES.values(),'train.py','utils/bathy_training.py','utils/bathy_data.py']:
        save(root/rel,'source_or_previous_performance')
    for base in (root/'results',root/'logs',root/'training_logs'):
        if not base.is_dir():continue
        for p in sorted(base.rglob('*')):
            if not p.is_file() or p.is_symlink() or out in p.parents:continue
            rel=p.relative_to(root); key=str(rel).lower()
            if 'pof_revision' in rel.parts or 'wandb' in rel.parts:continue
            if not any(x in key for x in ('geometry','rollout','bathy_cfo','final_resolution','train','lambda_sweep')):continue
            if str(rel) in HIST:continue
            if p.suffix.lower() in ('.csv','.json','.txt','.log','.out','.yaml','.yml','.sh'):
                save(p,'historical_training_or_resolution')
            elif p.suffix.lower() in ('.npy','.npz') and any(x in p.name.lower() for x in ('loss','history','epoch','metric','timing')):
                # Inventory only; no object-array loading or exporting large numerical arrays.
                inventory.append(dict(path=str(rel),category='historical_array',bytes=p.stat().st_size,sha256=sha(p) if p.stat().st_size<=8*1024**2 else '',copied=False))
    ck=root/'checkpoints'
    if ck.is_dir():
        for p in sorted(ck.rglob('_CHECKPOINT_METADATA')):
            rel=str(p.relative_to(root)); lower=rel.lower()
            if not (FINE_RE.search(rel) or any(x in lower for x in ('rollout_stable','geometry_wb_bed_pi','final_resolution_study/bathy_cfo'))):continue
            checkpoints.append(dict(path=rel,step_directory=p.parent.name,fine_path_candidate=bool(FINE_RE.search(rel)),sha256=sha(p),note='Metadata only; path does not prove training resolution or restoreability'))
    data=root/'data/shallow_water_bathy'
    for p in sorted(data.glob('*.h5')):
        if not re.search(r'(64|128|256)',p.name):continue
        row=dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,layout={},attributes={})
        try:
            import h5py
            with h5py.File(p,'r') as f:
                row['attributes']={str(k):str(v)[:500] for k,v in f.attrs.items() if not SECRET_RE.search(str(k))}
                def visit(n,o):
                    if isinstance(o,h5py.Dataset):row['layout'][n]=dict(shape=list(o.shape),dtype=str(o.dtype))
                f.visititems(visit)
        except Exception as e:row['error']=str(e)
        datasets.append(row)
    write_csv(out/'evidence_inventory.csv',inventory)
    write_csv(out/'duration_candidates.csv',times,['path','line','text','status'])
    write_csv(out/'historical_resolution_check.csv',historical)
    write_csv(out/'checkpoint_candidates.csv',checkpoints,['path','step_directory','fine_path_candidate','sha256','note'])
    dump(out/'dataset_layouts.json',datasets)
    dump(out/'environment.json',system_info())
    dump(out/'summary.json',dict(version=VERSION,created=now(),evidence_count=len(inventory),duration_candidate_count=len(times),fine_checkpoint_candidates=sum(x['fine_path_candidate'] for x in checkpoints),historical=historical,dataset_count=len(datasets),note='Candidate durations and checkpoint directory names are not validated training provenance. File timestamps are not training durations. Dataset layout alone does not prove matched trajectories.'))
    print('AUDIT COMPLETE:',out,'duration candidates:',len(times),'fine checkpoint paths:',sum(x['fine_path_candidate'] for x in checkpoints))

def measure(a):
    root=a.root.resolve();root_check(root);out=a.out.resolve();script=root/STAGES[a.stage]
    if not script.is_file():raise SystemExit(f'Missing training entry point: {script}')
    args=list(a.training_args)
    if args and args[0]=='--':args.pop(0)
    if any(x.split('=',1)[0] in ('--ckpt-dir','--results-dir','--use-wandb','--dry-run') for x in args):raise SystemExit('Output directories are controlled by the wrapper; dry-run/W&B not allowed.')
    def value(k):
        if args.count(k)!=1 or args.index(k)+1>=len(args):raise SystemExit(f'Supply exactly one {k} VALUE explicitly.')
        return args[args.index(k)+1]
    epochs=int(value('--epochs'));dataset=(root/value('--dataset-path')).resolve()
    if epochs<1 or not dataset.is_file():raise SystemExit('Invalid epochs or missing dataset.')
    if a.scope=='pilot' and epochs>5:raise SystemExit('Pilot capped at five epochs.')
    if a.stage=='rollout':
        base=(root/value('--base-ckpt-dir')).resolve()
        if not base.is_dir():raise SystemExit('Base checkpoint directory missing.')
    if not hasattr(os,'wait4'):raise SystemExit('This timing mode requires macOS/Linux wait4.')
    fresh(out)
    cmd=[sys.executable,'-u',str(script),*args,'--ckpt-dir',str(out/'checkpoints'),'--results-dir',str(out/'training_results')]
    config=dict(version=VERSION,scope=a.scope,stage=a.stage,resolution=a.resolution,requested_epochs=epochs,dataset=str(dataset),dataset_bytes=dataset.stat().st_size,source_sha256=sha(script),command=cmd,environment=system_info(),started=now(),note='Separate reproduction/pilot, not original historical training. Wall time includes import/setup, training, validation, checkpoint I/O and any final evaluation performed by entry point.')
    dump(out/'configuration.json',config)
    print('TRAINING LOG:',out/'training.log',flush=True)
    t=time.perf_counter()
    with (out/'training.log').open('wb') as log:
        p=subprocess.Popen(cmd,cwd=root,stdout=log,stderr=subprocess.STDOUT)
        try: _,status,usage=os.wait4(p.pid,0)
        except KeyboardInterrupt:
            try:p.terminate()
            except ProcessLookupError:pass
            _,status,usage=os.wait4(p.pid,0)
        p.returncode=os.waitstatus_to_exitcode(status)
    elapsed=time.perf_counter()-t
    rss_bytes=usage.ru_maxrss if sys.platform=='darwin' else usage.ru_maxrss*1024
    result=dict(**config,finished=now(),exit_code=p.returncode,completed=p.returncode==0,wall_seconds=elapsed,peak_host_process_RSS_MiB=rss_bytes/2**20,user_cpu_seconds=usage.ru_utime,system_cpu_seconds=usage.ru_stime,rss_note='OS high-water RSS of training child; not dedicated GPU memory or summed concurrent subprocess RAM.',log='training.log')
    dump(out/'measurement.json',result)
    print(json.dumps({k:result[k] for k in ('completed','exit_code','wall_seconds','peak_host_process_RSS_MiB')},indent=2),flush=True)
    if p.returncode:raise SystemExit(1)

def report(a):
    fresh(a.out);rows=[]
    for p in a.inputs:
        f=p/'measurement.json' if p.is_dir() else p
        if not f.is_file():raise SystemExit(f'Missing measurement: {f}')
        d=json.loads(f.read_text());r={k:d.get(k) for k in ('scope','stage','resolution','requested_epochs','completed','exit_code','wall_seconds','peak_host_process_RSS_MiB','source_sha256','dataset')};r['path']=str(f);r['backend_requested']=d.get('environment',{}).get('requested_jax_platforms');rows.append(r)
    write_csv(a.out/'training_measurements.csv',rows)
    dump(a.out/'summary.json',dict(version=VERSION,measurements=rows,note='Do not extrapolate pilot durations to historical full training. Compare full training only after checking matched architecture, split, training schedule and validation protocol.'))
    print('REPORT COMPLETE',a.out)

def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='mode',required=True)
    q=sub.add_parser('audit');q.add_argument('--root',type=Path,default=Path.cwd());q.add_argument('--out',type=Path,required=True);q.set_defaults(fn=audit)
    q=sub.add_parser('measure');q.add_argument('--root',type=Path,default=Path.cwd());q.add_argument('--out',type=Path,required=True);q.add_argument('--stage',choices=STAGES,required=True);q.add_argument('--scope',choices=('pilot','full_reproduction'),required=True);q.add_argument('--resolution',type=int,choices=(64,128,256),required=True);q.add_argument('training_args',nargs=argparse.REMAINDER);q.set_defaults(fn=measure)
    q=sub.add_parser('report');q.add_argument('--inputs',type=Path,nargs='+',required=True);q.add_argument('--out',type=Path,required=True);q.set_defaults(fn=report)
    a=p.parse_args();a.fn(a)
if __name__=='__main__':main()
