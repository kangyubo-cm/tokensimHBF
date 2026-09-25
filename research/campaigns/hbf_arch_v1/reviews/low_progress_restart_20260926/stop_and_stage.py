from pathlib import Path
import os,json,subprocess,sqlite3,time,signal,tarfile,hashlib,bisect
R=Path('/home/kyb/HBFidea/campaigns/hbf_arch_v1'); O=R/'reports/cpu_restart_20260926';O.mkdir(exist_ok=True)
def read(p):return json.loads(Path(p).read_text())
def write(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')
def rows():
 c=sqlite3.connect('file:'+str(R/'queue/tasks.sqlite3')+'?mode=ro',uri=True);c.row_factory=sqlite3.Row;v={x['run_key']:dict(x) for x in c.execute('select * from tasks_v2')};c.close();return v
B=R/'tmp/restart_cpu_bundles';B.mkdir(exist_ok=True)
with tarfile.open(R/'tmp/restart_cpu_bundles.tar') as t:
 for m in t.getmembers():
  assert m.isfile() and '/' not in m.name and '..' not in m.name
  (B/m.name).write_bytes(t.extractfile(m).read())
mapping=read(B/'manifest.json')
for item in mapping:
 old=R/'releases'/item['old'];new=R/'releases'/item['new'];b=B/item['bundle']
 assert hashlib.sha256(b.read_bytes()).hexdigest()==item['bundle_sha256']
 if not new.exists():
  subprocess.run(['git','-C',str(old),'fetch',str(b),'HEAD'],check=True,capture_output=True)
  subprocess.run(['git','-C',str(old),'worktree','add','--detach',str(new),item['new']],check=True,capture_output=True)
 assert subprocess.check_output(['git','-C',str(new),'rev-parse','HEAD'],text=True).strip()==item['new']
 assert not subprocess.check_output(['git','-C',str(new),'status','--porcelain'],text=True).strip()
print('ACCELERATION_RELEASES_STAGED',len(mapping),flush=True)
# A bounded control handoff prevents freed slots starting replacements before bindings are ready.
subprocess.run(['systemctl','--user','stop','hbf-arch-autonomous.service'],check=True,timeout=55)
q=read(R/'queue/dispatcher_status.json')
for _ in range(50):
 if not Path('/proc/'+str(q['pid'])).exists():break
 time.sleep(.2)
else:raise RuntimeError('old controller has not exited')
state=rows();decisions=read(R/'reports/LOW_PROGRESS_CPU_SWITCH_DECISIONS.json');selected=[];preserved=[];cache={}
def matches(row):
 p=Path('/proc/'+str(row['pid']))
 try:
  tail=(p/'stat').read_text().rsplit(')',1)[1].split();cmd=(p/'cmdline').read_bytes().replace(b'\x00',b' ').decode()
  return int(tail[19])==row['pid_start_ticks'] and p.stat().st_uid==row['uid']==os.getuid() and 'research.hbf_campaign.run_case' in cmd and row['output_dir'] in cmd
 except FileNotFoundError:return False
for d in decisions['workers']:
 row=state[d['run_key']];p=Path(row['output_dir'])
 if d['decision']!='replace_low_progress' or row['state']!='running' or (p/'event_counts.json').exists() or not matches(row):
  preserved.append(row);continue
 assert all(row[k]==d[k] for k in ['pid','pid_start_ticks','uid','attempt','output_dir','code_commit'])
 case=read(p/'manifest.json')['case'];fn=case['trace']['plan_file']
 if fn not in cache:
  ts=[];outs=[0]
  for line in open(fn):
   a=json.loads(line);ts.append(a['timestamp']);outs.append(outs[-1]+a['output_length'])
  cache[fn]=(ts,outs)
 ts,outs=cache[fn];now=read(p/'progress.json');n=bisect.bisect_right(ts,now['sim_time_s']);upper=max(n/len(ts),outs[n]/outs[-1])
 if upper>=.25:preserved.append(row);continue
 selected.append({**row,'progress_before_stop':now,'request_upper_bound':n/len(ts),'output_upper_bound':outs[n]/outs[-1]})
other=[v for v in state.values() if v['state']=='running' and v['run_key'] not in {x['run_key'] for x in selected}]
write(O/'selection.json',{'selected':selected,'preserved':other,'threshold':.25,'authorization':'User explicitly requests stop low-progress running B200 cases and switch to acceleration; preserve near-half cases','captured_epoch_s':time.time()})
# Signal only the exact selected scientific processes, never other jobs.
fds=[]
for row in selected:
 assert matches(row)
 fd=os.pidfd_open(row['pid']);assert matches(row);signal.pidfd_send_signal(fd,signal.SIGTERM);fds.append((row,fd))
time.sleep(10)
forced=0
for row,fd in fds:
 if matches(row):signal.pidfd_send_signal(fd,signal.SIGKILL);forced+=1
 os.close(fd)
for _ in range(50):
 living=[x['pid'] for x in selected if matches(x)]
 if not living:break
 time.sleep(.2)
assert not living,living
for row in other:assert matches(row),row['case_id']
write(O/'stopped.json',{'stopped_count':len(selected),'forced_after_grace':forced,'preserved_count':len(other),'stopped_epoch_s':time.time(),'old_outputs_retained':True})
print(json.dumps({'stopped':len(selected),'preserved':len(other),'forced_after_grace':forced,'outputs_retained':True}),flush=True)
