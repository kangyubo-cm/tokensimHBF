import sys,json,time,signal,statistics,contextlib,traceback
from pathlib import Path
BASE=Path('/home/kyb/HBFidea/manager/route_reuse_backport');sys.path[:0]=[str(BASE),str(BASE/'tokensim-hbf')]
from research.hbf_campaign.run_case import case_argv
import benchmark
ROOT=Path(__file__).parent
mid,arch,q=sys.argv[1],sys.argv[2],int(sys.argv[3]);label=f'{mid}_{arch}_q{q}';dest=ROOT/label;dest.mkdir(exist_ok=False)
case=json.loads((ROOT/f'{mid}_{arch}_case.json').read_text());case['serving']['target_qps_node']=q;case['trace']['plan_file']=str(ROOT/f'traceB_mid8_q{q}.jsonl');case['trace']['request_count']=8
requests=[json.loads(l) for l in open(case['trace']['plan_file'])];totalout=sum(x['output_length'] for x in requests)
steps=[];finals=[];arrival=[];events={};live=0;maxlive=0;tokenout=0
cpu=time.process_time();wall=time.perf_counter();phase='running';error=None
class Budget(Exception):pass
def timeout(*a):raise Budget('180 CPU-second diagnostic limit')
def sink(e):
 global live,maxlive,tokenout
 kind=e['event_type'];events[kind]=events.get(kind,0)+1;p=e['payload']
 if kind=='request_arrival':arrival.append({'id':p['id'],'arrival_s':p['arrival_s']});live+=1;maxlive=max(maxlive,live)
 if kind=='request_final':finals.append(p.copy());live-=1
 if kind=='step' and p.get('output_count_authoritative',True):
  tokenout+=p.get('produced_output_tokens',0);scheduled=p['scheduled_requests'];decode=[x for x in scheduled if x['generated_tokens']>0 and not x.get('recomputing')];prefill=[x for x in scheduled if x['generated_tokens']==0 or x.get('recomputing')]
  steps.append({'t':p['t'],'end':p['step_end_s'],'running':len(scheduled),'decode':len(decode),'prefill':len(prefill),'waiting':p['waiting'],'output_tokens':p.get('produced_output_tokens',0),'worker':p['worker']})
signal.signal(signal.SIGPROF,timeout);signal.setitimer(signal.ITIMER_PROF,180)
try:
 argv=case_argv(case,dest/'engine');args=benchmark.build_parser().parse_args(argv)
 with (dest/'log.txt').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):benchmark.main(args,campaign_event_sink=sink)
 phase='completed'
except Budget as ex:phase='diagnostic_budget_reached';error=str(ex)
except Exception as ex:phase='failed';error=repr(ex);(dest/'exception.txt').write_text(traceback.format_exc())
finally:signal.setitimer(signal.ITIMER_PROF,0)
decodes=[s['decode'] for s in steps if s['decode']];allbatch=[s['running'] for s in steps]
metrics={'model':mid,'architecture':arch,'qps_reference_full_trace':q,'state':phase,'error':error,'cpu_s':time.process_time()-cpu,'wall_s':time.perf_counter()-wall,'requests':8,'requested_input_tokens':sum(x['input_length'] for x in requests),'requested_output_tokens':totalout,'arrived':len(arrival),'completed':sum(x.get('status')=='succeeded' for x in finals),'produced_output_tokens':tokenout,'steps':len(steps),'mean_step_batch':statistics.mean(allbatch) if allbatch else None,'mean_decode_batch':statistics.mean(decodes) if decodes else None,'max_step_batch':max(allbatch,default=0),'max_inflight_node':maxlive,'max_waiting_per_replica':max((s['waiting'] for s in steps),default=0),'first_arrival_s':requests[0]['timestamp'],'last_arrival_s':requests[-1]['timestamp'],'last_step_end_s':max((s['end'] for s in steps),default=None),'recording':'lightweight diagnostic sink; no formal full parquet logging','code_commit':case['code']['commit']}
if phase=='completed':
 assert len(finals)==8 and metrics['completed']==8 and tokenout==totalout,metrics
 assert len(arrival)==8 and all(abs(a['arrival_s']-b['timestamp'])<1e-8 for a,b in zip(arrival,requests))
 metrics['completed_output_tokens']=sum(x['produced_output_tokens'] for x in finals)
 metrics['mean_e2e_s']=statistics.mean(x['e2e_s'] for x in finals)
 metrics['mean_ttft_s']=statistics.mean(x['ttft_s'] for x in finals)
(dest/'summary.json').write_text(json.dumps(metrics,indent=2)+'\n');(dest/'steps.json').write_text(json.dumps(steps)+'\n');(dest/'requests.json').write_text(json.dumps(finals)+'\n')
print(json.dumps(metrics),flush=True)
