"""REV-00: read-only inventory of local PI-CFO source, data and checkpoints."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import h5py

ROOT = Path(__file__).resolve().parents[2]


def command(args):
    try:
        p = subprocess.run(args, cwd=ROOT, capture_output=True, text=True, check=False)
        return dict(returncode=p.returncode, stdout=p.stdout.strip(), stderr=p.stderr.strip())
    except OSError as exc:
        return {'error': str(exc)}


def version(name):
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return 'NOT INSTALLED'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def attrs(obj):
    result = {}
    for k, v in obj.attrs.items():
        try:
            if hasattr(v, 'tolist'):
                v = v.tolist()
            result[str(k)] = str(v)[:2000]
        except Exception:
            result[str(k)] = '<unreadable>'
    return result


def hdf5_info(path):
    result = dict(path=str(path.relative_to(ROOT)), size_bytes=path.stat().st_size,
                  datasets=[], groups=[])
    try:
        with h5py.File(path, 'r') as f:
            result['attributes'] = attrs(f)
            def visit(name, obj):
                if isinstance(obj, h5py.Dataset):
                    item = dict(name=name, shape=list(obj.shape) if obj.shape is not None else None,
                                dtype=str(obj.dtype), attributes=attrs(obj))
                    result['datasets'].append(item)
                elif isinstance(obj, h5py.Group):
                    result['groups'].append(dict(name=name, attributes=attrs(obj)))
            f.visititems(visit)
    except Exception as exc:
        result['error'] = str(exc)
    return result


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    if not (ROOT / 'utils' / 'physics_swe_bathy.py').is_file():
        p.error(f'Expected PI-CFO project root at {ROOT}. Place script in scripts/pof_revision/.')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(timestamp=datetime.now().astimezone().isoformat(), project_root=str(ROOT),
                  system=dict(platform=platform.platform(), machine=platform.machine(),
                              python=sys.version, python_executable=sys.executable,
                              conda_env=os.getenv('CONDA_DEFAULT_ENV'),
                              jax_platforms=os.getenv('JAX_PLATFORMS'),
                              jax_enable_x64=os.getenv('JAX_ENABLE_X64'),
                              logical_cpu_count=os.cpu_count(),
                              physical_memory=command(['sysctl', '-n', 'hw.memsize'])),
                  git={}, packages={}, source_files=[], datasets=[],
                  checkpoint_directories=[], checkpoint_metadata=[])
    print('REV-00 — PI-CFO audit:', ROOT, flush=True)
    for key, cmd in {'branch':['git','branch','--show-current'],
                     'commit':['git','rev-parse','HEAD'],
                     'status':['git','status','--short'],
                     'recent_commits':['git','log','-10','--oneline']}.items():
        report['git'][key] = command(cmd)
    # No remote URLs or patch contents in the shareable audit.
    # Keep any separate REV00_backup directory private.
    (out/'tracked_files.txt').write_text(command(['git','ls-files']).get('stdout','')+'\n')
    (out/'tracked_working_changes_stat.txt').write_text(command(['git','diff','--stat','HEAD']).get('stdout','')+'\n')
    for name in ['jax','jaxlib','flax','optax','orbax-checkpoint','numpy','scipy','h5py',
                 'matplotlib','tensorflow','tensorflow-macos','clawpack']:
        report['packages'][name] = version(name)
    try:
        import jax
        report['system']['jax_devices'] = [str(d) for d in jax.devices()]
        report['system']['jax_x64'] = bool(jax.config.read('jax_enable_x64'))
    except Exception as exc:
        report['system']['jax_error'] = str(exc)
    paths = ['cfo.py','train.py','wb_bathy_bed_pi_cfo.py','utils/physics_swe_bathy.py',
             'utils/bathymetry.py','utils/bathy_data.py','utils/integrators.py','utils/checkpoints.py',
             'utils/splines.py','models/geometry_encoder.py','models/geometry_ufno.py',
             'scripts/generate_swe_bathy.py','scripts/train_wb_bathy_bed_pi_cfo.py',
             'scripts/train_geometry_wb_bathy_bed_pi_cfo.py','scripts/finetune_rollout_geometry_ufno.py']
    for name in paths:
        path = ROOT / name
        entry = dict(path=name, exists=path.is_file())
        if path.is_file():
            entry['sha256'] = sha256(path)
            committed = subprocess.run(['git','show',f'HEAD:{name}'],cwd=ROOT,capture_output=True)
            if committed.returncode == 0:
                entry['head_sha256'] = hashlib.sha256(committed.stdout).hexdigest()
                entry['matches_head'] = entry['head_sha256'] == entry['sha256']
        report['source_files'].append(entry)
    base = ROOT/'data'
    if base.exists():
        for path in sorted(set(base.rglob('*.h5')) | set(base.rglob('*.hdf5'))):
            print('Dataset:', path.relative_to(ROOT), flush=True)
            report['datasets'].append(hdf5_info(path))
    base = ROOT/'checkpoints'
    if base.exists():
        for current, dirs, files in os.walk(base):
            dirs.sort()
            current = Path(current)
            report['checkpoint_directories'].append(str(current.relative_to(ROOT)))
            for filename in sorted(files):
                path = current/filename
                if path.suffix.lower() in {'.json','.yaml','.yml','.csv','.txt'} or filename.startswith(('_CHECKPOINT','_METADATA')):
                    try:
                        report['checkpoint_metadata'].append(dict(path=str(path.relative_to(ROOT)), size_bytes=path.stat().st_size))
                    except OSError:
                        pass
    existing = []
    for folder in ['results','results_old_300','outputs','figures','experiments','logs','tests']:
        base = ROOT/folder
        if not base.exists():
            continue
        for current, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d != 'pof_revision')
            for filename in sorted(files):
                path = Path(current)/filename
                if path.suffix.lower() in {'.json','.csv','.npz','.png','.pdf','.txt','.log','.yaml','.py','.npy'}:
                    existing.append(str(path.relative_to(ROOT)))
    (out/'existing_results.txt').write_text('\n'.join(sorted(existing))+'\n')
    (out/'checkpoint_paths.txt').write_text('\n'.join(sorted(report['checkpoint_directories']))+'\n')
    write_json(out/'audit.json', report)
    summary = dict(branch=report['git']['branch'].get('stdout'), commit=report['git']['commit'].get('stdout'),
                   datasets_found=len(report['datasets']), dataset_read_errors=[d['path'] for d in report['datasets'] if 'error' in d],
                   checkpoint_directories_found=len(report['checkpoint_directories']), existing_result_files=len(existing),
                   missing_source_files=[x['path'] for x in report['source_files'] if not x['exists']],
                   modified_source_files=[x['path'] for x in report['source_files'] if x.get('matches_head') is False],
                   jax_error=report['system'].get('jax_error'))
    write_json(out/'summary.json', summary)
    print(json.dumps(summary, indent=2), '\nOutput:', out)


if __name__ == '__main__':
    main()
