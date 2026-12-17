#!/usr/bin/env python3
"""Read-only evidence recovery; no simulation or model import."""
import argparse,csv,hashlib,json,re,shutil,subprocess
from pathlib import Path
import numpy as np
import h5py
p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,default=Path('.'));p.add_argument('--out',type=Path,required=True);a=p.parse_args();root=a.repo.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(name,rows,fields):
 with (out/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
rows=[];datasets=[]
for n in (64,128):
 path=root/f'data/shallow_water_bathy/swe_bathy_{n}_id.h5'
 if not path.is_file():datasets.append({'path':str(path.relative_to(root)),'status':'MISSING'});continue
 with h5py.File(path,'r') as f:
  x=np.asarray(f['x']);y=np.asarray(f['y']);dx=float(np.mean(np.diff(x)));dy=float(np.mean(np.diff(y)))
  for split in ('train','eval','test_id'):
   g=f[split];params=np.asarray(g['terrain_parameters']);rad=np.asarray(g['dam_radius']);beds=g['bathymetry'];q=g['q'];t=np.asarray(g['time'])
   if params.ndim!=2 or params.shape[1]!=11 or len(params)!=len(beds):raise ValueError(f'Unexpected parameter schema: {path} {split}')
   if not np.all(params[:,0]==0):raise ValueError('Expected Gaussian ID terrain kind 0')
   for i,pv in enumerate(params):
    b=np.asarray(beds[i]).squeeze().astype(float)
    if b.shape!=(len(x),len(y)):raise ValueError(f'Unexpected bed shape {b.shape}')
    gx,gy=np.gradient(b,dx,dy,edge_order=1)
    r={'resolution':n,'split':split,'case':i,'A':float(pv[1]),'xc':float(pv[2]),'yc':float(pv[3]),'sigma_x':float(pv[4]),'sigma_y':float(pv[5]),'dam_radius':float(np.ravel(rad[i])[0]),'sampled_max_b':float(b.max()),'sampled_max_slope':float(np.hypot(gx,gy).max()),'min_initial_depth':float(np.asarray(q[i,0])[...,0].min())}
    rows.append(r)
   datasets.append({'path':str(path.relative_to(root)),'split':split,'status':'PRESENT','cases':len(beds),'snapshots':len(t),'dx':dx,'dy':dy,'time_start':float(t[0]),'time_end':float(t[-1]),'output_dt':float(np.mean(np.diff(t)))})
cols=['resolution','split','case','A','xc','yc','sigma_x','sigma_y','dam_radius','sampled_max_b','sampled_max_slope','min_initial_depth'];write('id_terrain_cases.csv',rows,cols)
summary=[]
for n in (64,128):
 for split in ('train','eval','test_id'):
  group=[r for r in rows if r['resolution']==n and r['split']==split]
  if group:
   for col in cols[3:]:summary.append({'resolution':n,'split':split,'cases':len(group),'quantity':col,'min':min(r[col] for r in group),'max':max(r[col] for r in group)})
write('id_terrain_ranges.csv',summary,['resolution','split','cases','quantity','min','max'])
# Discover relevant earlier records. Copy small text evidence only; candidates are not conclusions.
pat=re.compile(r'ssprk|ssp[-_ ]?rk|runge[-_ ]?kutta|integrator|time.step|cfl_desired|cfl_max|clawpack.version|pyclaw.version',re.I)
roots=[root/'results/pof_revision',root/'scripts/pof_revision',root/'results/rk4_sweep_64']
found=[];copied=[];total=0
for base in roots:
 if not base.exists():continue
 for f in sorted(base.rglob('*')):
  if not f.is_file() or f.is_symlink() or f.suffix.lower() not in {'.csv','.json','.jsonl','.txt','.log','.py','.md'}:continue
  rel=f.relative_to(root);s=str(rel)
  if any(x.startswith('REV09') or x.startswith('rev09') or x=='checkpoints' or x=='evidence' for x in rel.parts):continue
  if f.stat().st_size>2*1024**2:continue
  content=f.read_text(errors='replace');hits=[(i,line.strip()[:300]) for i,line in enumerate(content.splitlines(),1) if pat.search(line)]
  relevant=bool(hits) or bool(pat.search(f.name))
  if not relevant:continue
  found.append({'path':s,'bytes':f.stat().st_size,'sha256':sha(f),'match_count':len(hits),'first_matches':json.dumps(hits[:6])})
  if total+f.stat().st_size<=20*1024**2:
   dst=out/'candidate_evidence'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dst);total+=f.stat().st_size;copied.append(s)
write('integrator_and_solver_candidates.csv',found,['path','bytes','sha256','match_count','first_matches'])
# Targeted historical settings, rather than treating current defaults as historical run settings.
paths=['results/rollout_stable/geometry_ufno/res64/K2_lamroll_0p1_rk4_4/final_suite/experiment_configuration.txt','results/final_resolution_comparison/zero_shot_64_to_128/experiment_configuration.txt','results/pof_revision/REV09X6C6D_report_v1/performance_summary.csv','results/pof_revision/REV09X6C4E5C_pyclaw_v1/pyclaw_metrics.csv','results/pof_revision/REV09X6C5C_pyclaw_v1/pyclaw_metrics.csv','results/physics_grounded/geometry_space/geometry_feature_table.csv']
records=[]
for s in paths:
 f=root/s;rec={'path':s,'status':'PRESENT' if f.is_file() else 'MISSING'}
 if f.is_file():
  rec['sha256']=sha(f);dst=out/'historical_evidence'/s;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(f,dst)
 records.append(rec)
report={'dataset_records':datasets,'id_terrain_cases':len(rows),'candidate_files':len(found),'candidate_files_copied':len(copied),'candidate_copy_bytes':total,'historical_records':records,'limitations':['Candidate keyword matches require manual verification; they do not establish a completed SSPRK3 experiment.','Sampled slope uses numpy.gradient, first-order edge differences; it is not the analytical maximum.','Current solver environment must be recorded separately from historical run metadata.','No source code or experimental data modified.']}
(out/'summary.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
