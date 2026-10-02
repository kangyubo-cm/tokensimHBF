"""One bounded read-only snapshot of this account on an allocated compute node."""
import os,json,socket,time
from pathlib import Path
rows=[];uid=os.getuid()
for p in Path('/proc').iterdir():
    if not p.name.isdigit():continue
    try:
        if p.stat().st_uid!=uid:continue
        st=(p/'stat').read_text();end=st.rfind(')');fields=st[end+2:].split()
        cmd=(p/'cmdline').read_bytes().decode(errors='replace').split('\0');is_sim='research.hbf_campaign.static_p1.run' in cmd
        role='account_process';casefile=None;out=None;repo=None
        if is_sim:
            casefile=cmd[cmd.index('--case')+1] if '--case' in cmd else None
            out=cmd[cmd.index('--output')+1] if '--output' in cmd else None
            repo=cmd[cmd.index('--repo')+1] if '--repo' in cmd else None
            role='simulator'
        elif any('/HBFidea' in arg for arg in cmd):role='project_control'
        item={'pid':int(p.name),'ppid':int(fields[1]),'state':fields[0],'comm':st[st.find('(')+1:end],'cpu_ticks':int(fields[11])+int(fields[12]),'rss_kib':int(fields[21])*os.sysconf('SC_PAGE_SIZE')//1024,'role':role}
        if is_sim:
            item.update(case_file=casefile,output=out,repo=repo)
            try:
                c=json.loads(Path(casefile).read_text());host=c['runtime'].get('host_execution',{});mode=host.get('mode','single');item.update(case_id=c['case_id'],host_mode=mode,code_commit=c['code']['commit'])
                data={k:c.get(k) for k in ['model','architecture','fabric','serving','policy','recording']};data['trace_identity']={k:c['trace'].get(k) for k in ['plan_sha256','request_count','input_tokens','output_tokens','target_qps_node']}
                item['science_config']=data
                root=Path(out);progress=root/'progress.json';status=root/'status.json'
                if progress.exists():item['progress']=json.loads(progress.read_text());item['progress_age_s']=time.time()-progress.stat().st_mtime
                if status.exists():item['runtime_pid']=json.loads(status.read_text()).get('pid')
            except Exception as e:item['metadata_read_error']=type(e).__name__
        if fields[0]=='Z' or role!='account_process':rows.append(item)
    except (FileNotFoundError,ProcessLookupError,PermissionError):pass
print(json.dumps({'node':socket.gethostname(),'time':time.time(),'processes':rows,'zombie_count':sum(x['state']=='Z' for x in rows),'read_only':True}))
