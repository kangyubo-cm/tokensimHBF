#!/usr/bin/env python3
"""Create a complete local source/data/experiment snapshot; no Git mutation or publishing."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
SKIP = {'.git', '.venv', '__pycache__', '.pytest_cache', '.mpl', '.claude', '.codex', '.agents'}
SCOPES = ['tokensim-hbf', 'tokensim-main', 'validation', 'datasets', 'tools/aiconfigurator', 'results',
          '对原tokensim和branch的纠误.md']


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def build(dest):
    if dest.exists():
        raise SystemExit(f'Refusing to overwrite {dest}')
    dest.mkdir(parents=True)
    for scope in SCOPES:
        source, target = ROOT/scope, dest/scope
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, symlinks=False,
                            ignore=lambda d,names: [n for n in names if n in SKIP or n.endswith(('.pyc','.egg-info')) or (n == 'downloads' and Path(d) == ROOT/'tokensim-hbf/docs/release')])
        else:
            shutil.copy2(source, target)
    for name in ['lab.py', 'README.md', 'requirements-cpu.lock', 'SERVER.md']:
        shutil.copy2(ROOT/'delivery'/name, dest/name)
    shutil.copytree(ROOT/'delivery', dest/'delivery', ignore=shutil.ignore_patterns('__pycache__'))
    inventory = []
    for folder, category in [('validation/realhw/sim','historical_simulation_or_diagnostic'),
                             ('validation/realhw/runs','real_hardware_artifact'),
                             ('validation/runs','regression_or_capability_test'),
                             ('validation/realhw/collected','operator_measurement')]:
        for p in sorted((dest/folder).iterdir()):
            if p.name.startswith('.'):
                continue
            status = category
            if p.name == 'diverse_ragged_20260924': status = 'CURRENT_v6_main_campaign'
            elif p.name == 'diverse_ragged_recheck_20260924': status = 'CURRENT_v6_thinking_repeat'
            elif p.name == 'wave_partition_20260924': status = 'REJECTED_v4_coverage_regression'
            files = [q for q in p.rglob('*') if q.is_file()] if p.is_dir() else [p]
            inventory.append(dict(path=str(p.relative_to(dest)), classification=status, files=len(files), bytes=sum(q.stat().st_size for q in files)))
    order={'current':0,'candidate':1,'delivery':2,'operator_measurement':3,'real_hardware':4,'historical':5}
    def group(cls):
        c=cls.lower()
        if c.startswith('current'): return 'current'
        if c.startswith('new') or 'rejected' in c or c.startswith('regression'): return 'candidate'
        if c.startswith('delivery'): return 'delivery'
        if c.startswith('real_hardware'): return 'real_hardware'
        if c.startswith('operator'): return 'operator_measurement'
        return 'historical'
    rows=[dict(path=r['path'],group=group(r['classification']),classification=r['classification'],bytes=r['bytes']) for r in inventory]
    rows.sort(key=lambda r:(order[r['group']],r['path']))
    with (dest/'EXPERIMENTS.csv').open('w', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['path','group','classification','bytes']);writer.writeheader();writer.writerows(rows)
    import collections
    counts=collections.Counter(r['group'] for r in rows)
    dump(dest/'EXPERIMENTS.json',dict(schema='hbf-experiments-summary-v2',
        note='全量逐条清单见 EXPERIMENTS.csv（path,group,classification,bytes）；本文件只给分组汇总与当前有效条目。',
        counts_by_group=dict(counts),total_entries=len(rows),total_bytes=sum(r['bytes'] for r in rows),
        current_and_candidate=[{k:r[k] for k in ('path','classification','bytes')} for r in rows if r['group'] in ('current','candidate')],
        historical=dict(count=counts['historical'],bytes=sum(r['bytes'] for r in rows if r['group']=='historical'))))
    git = subprocess.run(['git','status','--porcelain=v1'],cwd=ROOT/'tokensim-hbf',capture_output=True,text=True,check=True)
    dump(dest/'PROVENANCE.json',dict(created_utc=datetime.now(timezone.utc).isoformat(),
          project='tokensimHBF', source='working-tree snapshot; includes uncommitted changes',
          upstream_hbf='0b8d75184f404ab95b69dc0e003ad5623946db0d', upstream_main='a94554a0bc10053da4d6306008fee3d982280f1c',
          included_scopes=SCOPES, excluded=sorted(SKIP),
          external_requirements=['Qwen3-8B model weights and CUDA/vLLM runtime only for fresh GPU measurement'],
          licensing='Local research handoff. Preserve included third-party notices; no new project license is asserted.',
          git_status=git.stdout.splitlines()))
    dump(dest/'ENVIRONMENT.json',dict(python=sys.version, packages={d.metadata['Name']:d.version for d in importlib.metadata.distributions()}))
    subprocess.run([sys.executable,str(dest/'lab.py'),'results','--out',str(dest/'acceptance')],check=True)
    print('BUILT',dest,flush=True)


def seal(dest):
    # Call only after new experiment records and verification outputs are final.
    files = sorted(p for p in dest.rglob('*') if p.is_file() and p.name!='SHA256SUMS'
                   and not any(part in SKIP for part in p.relative_to(dest).parts))
    with (dest/'SHA256SUMS').open('w') as out:
        for p in files:
            with p.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
            out.write(f'{digest}  {p.relative_to(dest)}\n')
    archive = dest.with_name(dest.name + '.tar.gz')
    if archive.exists(): raise SystemExit(f'Refusing to overwrite {archive}')
    with tarfile.open(archive,'w:gz',compresslevel=2) as tar:
        for p in [*files,dest/'SHA256SUMS']:
            tar.add(p,arcname=str(Path(dest.name)/p.relative_to(dest)),recursive=False)
    with archive.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
    archive.with_name(archive.name+'.sha256').write_text(f'{digest}  {archive.name}\n')
    print(json.dumps(dict(files=len(files),bytes=sum(p.stat().st_size for p in files),archive=str(archive),archive_bytes=archive.stat().st_size),ensure_ascii=False),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('mode',choices=['build','seal']);ap.add_argument('destination',type=Path)
    a=ap.parse_args(); (build if a.mode=='build' else seal)(a.destination.resolve())
