"""Freeze and preserve only proven obsolete/duplicate case trees before retiring them."""
import os,json,time,signal,hashlib,tarfile,subprocess,shutil
from pathlib import Path
D=Path('/home/kyb/HBFidea/diagnostics/process_cleanup_20261003');A=Path('/mnt/n0n1/kyb/tokensimHBF_hbm_first_repair_20261002/completed/process_cleanup_20261003');A.mkdir(parents=True,exist_ok=True)
snapshot=json.loads((D/'LAB_PROCESS_SNAPSHOT.json').read_text());rows=snapshot['rows'];old=json.loads((D/'OBSOLETE_CANDIDATES.json').read_text())
oldrepos=set(old['repos'])|{'/home/kyb/HBFidea/releases/discovery_k3_final_frozen_8fc2e33'}
selected=[r for r in rows if r['state']=='T' and r['bindings'].get('repo') in oldrepos]
# The one live LAB loser is a same-science duplicate. Protect its parent and children.
loser=1532193;allrows={r['pid']:r for r in rows};group={loser}
while True:
 extra={r['pid'] for r in rows if r['ppid'] in group}
 if extra<=group:break
 group|=extra
selected.extend(r for r in rows if r['pid'] in group and r not in selected)
def live(r):
 p=Path('/proc')/str(r['pid'])
 try:
  if p.stat().st_uid!=os.getuid():raise ValueError('UID changed')
  st=p.joinpath('stat').read_text().split(') ')[1].split()
  if int(st[19])!=r['start_ticks']:raise ValueError('PID reused')
  return st[0]
 except FileNotFoundError:return None
for r in selected:
 if live(r) not in [None,'Z']:os.kill(r['pid'],signal.SIGSTOP)
outputs=set(old['outputs'])
for r in selected:
 out=r['bindings'].get('output')
 if out:
  p=Path(out)
  # Keep complete parent output, not a partial shard alone.
  if '/shards/' in out:p=Path(out.split('/shards/',1)[0])
  outputs.add(str(p))
repos=set(r['bindings']['repo'] for r in selected if 'repo' in r['bindings'])
files=set();extras=D/'source_bundles';extras.mkdir(exist_ok=True)
for i,repo in enumerate(sorted(repos)):
 bundle=extras/('code-'+str(i)+'.bundle')
 if not bundle.exists():subprocess.run(['git','bundle','create',str(bundle),'HEAD'],cwd=repo,check=True,stdout=subprocess.DEVNULL)
 files.add(bundle)
for out in outputs:
 p=Path(out).resolve()
 if not str(p).startswith('/home/kyb/HBFidea/'):raise ValueError('output outside project')
 files.update(f for f in p.rglob('*') if f.is_file())
 for f in p.rglob('case.json'):
  c=json.loads(f.read_text())
  for value in [c.get('trace',{}).get('plan_file'),c.get('model',{}).get('profile_file')]+[c.get('runtime',{}).get(k+'_file') for k in ['model_psla','cluster','memory_system_profile']]:
   if value and Path(value).is_file():files.add(Path(value))
  accel=c.get('runtime',{}).get('cpu_acceleration',{})
  for value in [accel.get('binary_file'),accel.get('wave_executor',{}).get('binary_file')]:
   if value and Path(value).is_file():files.add(Path(value))
record={'user_authorized_cleanup':True,'obsolete_invalid_hbm_first_cases':sorted(old['outputs']),'live_duplicate_retired':'M3-A3-coder LAB; higher-progress HPC retained','processes':selected,'output_roots':sorted(outputs),'files':len(files),'all_existing_disk_science_streams_included':True,'invalid_or_duplicate_partial_not_formal_success':True}
manifest=D/'LAB_RETIREMENT_MANIFEST.json';manifest.write_text(json.dumps(record,indent=2)+'\n');files.add(manifest)
arc=A/'lab_obsolete_and_duplicate_all_files.tar.gz';tmp=arc.with_suffix('.partial');entries={}
with tarfile.open(tmp,'w:gz',compresslevel=1) as tar:
 for p in sorted(files):
  h=hashlib.sha256()
  with p.open('rb') as f:
   for b in iter(lambda:f.read(8388608),b''):h.update(b)
  name=str(p).lstrip('/');entries[name]=h.hexdigest();tar.add(p,arcname=name,recursive=False)
# Check archived bytes against the captured source digest before any process ends.
with tarfile.open(tmp,'r:gz') as tar:
 for m in tar.getmembers():
  if not m.isfile():continue
  h=hashlib.sha256();f=tar.extractfile(m)
  for b in iter(lambda:f.read(8388608),b''):h.update(b)
  if h.hexdigest()!=entries[m.name]:raise ValueError('archive file mismatch '+m.name)
tmp.replace(arc);sha=hashlib.sha256(arc.read_bytes()).hexdigest()
(D/'LAB_ARCHIVE_READY.json').write_text(json.dumps({'archive':str(arc),'sha256':sha,'bytes':arc.stat().st_size,'entries_verified':len(entries),'retirement_manifest':str(manifest)},indent=2)+'\n')
print(json.dumps({'archive':str(arc),'sha256':sha,'bytes':arc.stat().st_size,'entries_verified':len(entries),'paused_selected_count':len(selected)}),flush=True)
