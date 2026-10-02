from pathlib import Path
import os,json,signal,time,subprocess,hashlib,shutil,datetime
R=Path('/home/kyb/HBFidea');Q=R/'campaigns/hbf_p1_static_v1/failover16_20260930';D=R/'diagnostics/coder_compact_migration_20261001'
STAMP=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
BACK=Path('/mnt/n0n1/kyb/tokensimHBF_final56_20260929')/('coder_compact_migration_'+STAMP);BACK.mkdir()
def read(p):return json.loads(Path(p).read_text())
def save(p,o):
 p=Path(p);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(o,indent=2)+'\n');os.replace(t,p)
def identity(pid):
 p=Path('/proc')/str(pid);st=(p/'stat').read_text().rsplit(')',1)[1].split();return {'pid':pid,'start':st[19],'uid':p.stat().st_uid,'cmd':(p/'cmdline').read_bytes().replace(b'\0',b' ').decode()}
def same(x):
 try:return identity(x['pid'])==x
 except OSError:return False
def live(x):
 if not same(x):return False
 return (Path('/proc')/str(x['pid'])/'stat').read_text().rsplit(')',1)[1].split()[0]!='Z'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def snapshot(kind,targets):
 rows=[]
 for t in targets:
  src=Path(t['output']);dest=BACK/kind/t['logical'].replace('/','_');shutil.copytree(src,dest)
  for p in sorted(src.rglob('*')):
   if not p.is_file():continue
   q=dest/p.relative_to(src);a=sha(p);assert a==sha(q),str(p);rows.append({'case':t['logical'],'source':str(p),'copy':str(q.relative_to(BACK)),'sha256':a,'bytes':p.stat().st_size})
  for p in t['catalog_files']:
   p=Path(p)
   if not p.exists():continue
   q=BACK/kind/'host_catalog'/t['logical'].replace('/','_')/p.relative_to('/mnt/n0n1/kyb');q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q);a=sha(p);assert a==sha(q);rows.append({'case':t['logical'],'source':str(p),'copy':str(q.relative_to(BACK)),'sha256':a,'bytes':p.stat().st_size})
 save(BACK/(kind+'_FILES_SHA256.json'),{'files':rows});return {'files':len(rows),'bytes':sum(x['bytes'] for x in rows)}
controller=int((Q/'dispatcher.pid').read_text());assert 'failover16_20260930/dispatcher.py' in identity(controller)['cmd'];os.kill(controller,signal.SIGTERM)
for _ in range(100):
 try:
  if (Path('/proc')/str(controller)/'stat').read_text().rsplit(')',1)[1].split()[0]=='Z':break
 except OSError:break
 time.sleep(.1)
else:raise RuntimeError('controller did not exit; no workers affected')
state=read(Q/'state.json');manifest=read(Q/'manifest.json');targets=[]
children={}
for l in subprocess.check_output(['ps','-eo','pid,ppid'],text=True).splitlines()[1:]:
 p,pp=map(int,l.split());children.setdefault(pp,[]).append(p)
def tree(pid):return [pid]+[x for p in children.get(pid,[]) for x in tree(p)]
for logical,pid,file in [('M6/A1/coder',3868826,'m6_compact_cases_v1/M6_A1_coder.json'),('M5/A1/coder',3888535,'m5_ssd_compact_cases_v1/coder.json')]:
 oldkey,e=next((k,e) for k,e in state['entries'].items() if e.get('state')=='running' and e.get('pid')==pid and e.get('logical_case')==logical)
 out=Path(e['output']);case=read(out/'case.json');newfile=Q.parent/file;new=read(newfile);assert new['serving']==case['serving'] and new['trace']==case['trace'] and new['architecture']==case['architecture'] and new['model']==case['model']
 assert new['runtime']['compact_logical_blocks']['enabled'];assert new['code']['commit'] in ['20fc7e4439e9509f8728311d34491db0484f8ca9','680fb5266ba2172cda94f91718ca23e0fa85aaaa']
 assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=new['code']['root'],text=True).strip()==new['code']['commit']
 obj={k:v for k,v in new.items() if k!='configuration_sha256'};assert hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()==new['configuration_sha256']
 ids=[identity(p) for p in tree(pid)]
 assert all(x['uid']==os.getuid() and str(out) in x['cmd'] for x in ids)
 catalog=Path(case['runtime'].get('host_template_storage',{}).get('root','/nonexistent'));files=set()
 for x in ids:
  for fd in (Path('/proc')/str(x['pid'])/'fd').iterdir():
   try:
    p=Path(os.readlink(fd))
    if p.is_absolute() and p.is_file() and catalog in p.parents:
     files.add(str(p))
     for suf in ['-wal','-shm']:
      if Path(str(p)+suf).is_file():files.add(str(p)+suf)
   except OSError:pass
 targets.append({'logical':logical,'old_key':oldkey,'old_entry':e,'ids':ids,'output':str(out),'catalog_files':sorted(files),'target_file':str(newfile),'target':new,'produced_fraction':read(out/'progress.json')['produced_output_tokens']/case['trace']['output_tokens']})
receipt={'human_authorization':'允许两项迁移，保留全部旧输出','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'backup':str(BACK),'targets':[{k:v for k,v in t.items() if k!='target'} for t in targets]};save(D/'APPROVAL_RECEIPT.json',receipt)
for t in targets:
 for x in t['ids']:
  if same(x):os.kill(x['pid'],signal.SIGSTOP)
time.sleep(.3)
for t in targets:
 for x in t['ids']:
  assert same(x) and (Path('/proc')/str(x['pid'])/'stat').read_text().rsplit(')',1)[1].split()[0]=='T'
save(D/'progress.json',{'phase':'all_selected_stopped_for_consistent_backup','backup':str(BACK)})
before=snapshot('before_stop',targets);save(D/'progress.json',{'phase':'before_stop_backup_verified','backup':str(BACK),'receipt':before})
for t in targets:
 for x in t['ids']:
  if same(x):os.kill(x['pid'],signal.SIGINT);os.kill(x['pid'],signal.SIGCONT)
for _ in range(200):
 if not any(live(x) for t in targets for x in t['ids']):break
 time.sleep(.1)
for sig,seconds in [(signal.SIGTERM,10),(signal.SIGKILL,1)]:
 for t in targets:
  for x in t['ids']:
   if live(x):os.kill(x['pid'],sig)
 limit=time.monotonic()+seconds
 while time.monotonic()<limit and any(live(x) for t in targets for x in t['ids']):time.sleep(.1)
assert not any(live(x) for t in targets for x in t['ids'])
after=snapshot('after_exit',targets)
for t in targets:
 e=state['entries'][t['old_key']];e.update(state='user_migrated_compact_host',reason='explicit two-coder permission; full outputs preserved; fresh whole-trace attempt',finished=datetime.datetime.now(datetime.timezone.utc).isoformat(),migration_backup=str(BACK))
 new=t['target'];old=t['old_entry'];entry={**{k:v for k,v in old.items() if k in ['logical_case','model','arch','trace','gate','science_equal']},'case_id':new['case_id'],'case_file':t['target_file'],'configuration_sha256':new['configuration_sha256'],'code_commit':new['code']['commit'],'host_slots':8,'reservation_gib':24,'user_authorization':str(D/'APPROVAL_RECEIPT.json')}
 assert not any(x['case_id']==entry['case_id'] for x in manifest['cases']);assert not (Q/'results'/entry['case_id']).exists();manifest['cases'].append(entry)
state.setdefault('policy_changes',[]).append({'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'action':'user-approved two coder migration; preserve full before/after bytes; no partial splicing','targets':[t['logical'] for t in targets]})
save(Q/'manifest.json',manifest);save(Q/'state.json',state)
receipt.update(before_stop=before,after_exit=after,all_selected_processes_ended=True,all_other_science_processes_preserved=True,new_cases=[t['target']['case_id'] for t in targets]);save(D/'FINAL_RECEIPT.json',receipt);save(BACK/'FINAL_RECEIPT.json',receipt)
log=(Q/'dispatcher.log').open('ab');p=subprocess.Popen([str(R/'envs/hbf_arch_v1_cpu310/bin/python'),str(Q/'dispatcher.py')],stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True);(Q/'dispatcher.pid').write_text(str(p.pid));save(D/'progress.json',{'phase':'migration_complete','dispatcher_pid':p.pid,'before':before,'after':after,'backup':str(BACK)})
print(json.dumps({'dispatcher_pid':p.pid,'backup':str(BACK),'before':before,'after':after,'actual_old_output_pct':{t['logical']:100*t['produced_fraction'] for t in targets}},indent=2))
