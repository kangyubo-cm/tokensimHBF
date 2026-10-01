"""Run an original-model static-P1 case with compact output and explicit checks."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
os.environ.update(TOKENSIM_STATIC_QUEUE0='1',TOKENSIM_LAZY_FABRIC='1',TOKENSIM_PERIODIC_UNITS='1',TOKENSIM_EFFECT_CACHE_ENTRIES='2048')
import sys,json,time,resource,traceback,argparse,contextlib,math,subprocess
from pathlib import Path
from .common import read,atomic,sha,utc
from .writer import CompactWriter

def configure_cpu_acceleration(case, repo):
    acceleration=case['runtime'].get('cpu_acceleration',{})
    enabled=bool(acceleration.get('enabled',False))
    os.environ['TOKENSIM_CPU_LAYOUTS']='1' if enabled else '0'
    os.environ['TOKENSIM_CPU_KERNELS']='1' if enabled else '0'
    # Optional executor must be bound in the case, never inherited from a shell.
    wave = acceleration.get('wave_executor', {})
    wave_enabled = bool(wave.get('enabled', False))
    os.environ['TOKENSIM_COMPILED_WAVES'] = '1' if wave_enabled else '0'
    os.environ['TOKENSIM_CPU_SERVICE_PACKETS'] = '0'
    if wave_enabled:
        if not enabled:raise ValueError('compiled wave executor requires native cache helpers')
        if sha(wave['binary_file']) != wave['binary_sha256']:raise ValueError('wave executor binary mismatch')
        if sha(repo/'tokensim-hbf/TokenSim/hardware/_wave_executor.cpp') != wave['source_sha256']:raise ValueError('wave executor source mismatch')
    if enabled:
        if case['model']['id'] not in ['M1','M3','M7','M8']:raise ValueError('native campaign scope is M1/M3/M7/M8')
        if sha(acceleration['binary_file'])!=acceleration['binary_sha256']:raise ValueError('native CPU binary mismatch')
        if sha(repo/'tokensim-hbf/TokenSim/hardware/_cpu_kernels.c')!=acceleration['source_sha256']:raise ValueError('native CPU source mismatch')
    os.environ['TOKENSIM_PRIMARY_REF_CACHE']='1' if case['runtime'].get('primary_ref_cache',{}).get('enabled',False) else '0'
    return enabled, acceleration


def run(case_file,output,repo,smoke=False):
    repo=Path(repo).resolve();case=read(case_file);output=Path(output)
    host=case['runtime'].get('host_execution',{})
    if host.get('mode')=='dp_bundle':
        from .dp_bundle import run_bundle
        return run_bundle(case_file,output,repo,smoke)
    shard_rank=host.get('dp_rank') if host.get('mode')=='dp_shard' else None
    if output.exists():raise FileExistsError('frozen attempt already exists')
    output.mkdir(parents=True);writer=CompactWriter(output,window_s=case['recording']['window_s'])
    start=time.perf_counter();state='failed';reason=None;result={}
    atomic(output/'case.json',case);atomic(output/'status.json',{'state':'running','started_utc':utc(),'pid':os.getpid(),'case_id':case['case_id']})
    try:
        if subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip()!=case['code']['commit']:raise ValueError('code commit mismatch')
        enabled, acceleration = configure_cpu_acceleration(case, repo)
        compact=case['runtime'].get('compact_logical_blocks',{})
        os.environ['TOKENSIM_COMPACT_LOGICAL_BLOCKS']='1' if compact.get('enabled') else '0'
        if compact.get('enabled') and sha(repo/'tokensim-hbf/TokenSim/llm/llm_request.py')!=compact['source_sha256']:
            raise ValueError('compact logical-block source mismatch')
        fork_gc=case['runtime'].get('host_fork_gc',{})
        os.environ['TOKENSIM_HOST_FORK_GC_FREEZE']='1' if fork_gc.get('enabled') else '0'
        if fork_gc.get('enabled') and sha(repo/'tokensim-hbf/TokenSim/hardware/host_fork_gc.py')!=fork_gc['source_sha256']:
            raise ValueError('host fork-GC source mismatch')
        compiled = case["runtime"].get("compiled_memory_modules", {})
        expected_modules = {"memory_fabric", "campaign_memory", "hybrid_moe_memory", "dense_attention_memory"}
        if compiled.get("enabled", False):
            if compiled.get("kind") != "cython_exact_python_objects_v1" or set(compiled.get("modules", {})) != expected_modules:
                raise ValueError("unbound compiled memory module set")
            for name, binding in compiled["modules"].items():
                if sha(repo/"tokensim-hbf/TokenSim/hardware"/(name+".py")) != binding["source_sha256"]:
                    raise ValueError("compiled memory source mismatch: "+name)
                if sha(binding["binary_file"]) != binding["binary_sha256"]:
                    raise ValueError("compiled memory binary mismatch: "+name)
        elif any((repo/"tokensim-hbf/TokenSim/hardware").glob("campaign_memory.*.so")):
            raise ValueError("compiled memory modules require explicit case binding")
        rankexec=case['runtime'].get('rank_process_executor',{})
        if rankexec.get('enabled',False):
            if (case['model']['id'] not in ['M7','M8'] or case['model']['tp']!=8
                    or case['model']['dp']!=1 or case['serving']['prefix_cache']):
                raise ValueError('rank-process diagnostic scope is prefix-off M7/M8 TP8xDP1')
            if rankexec.get('kind')!='tp8_rank_process_sharedpool_exact_v1':
                raise ValueError('unsupported rank-process executor')
            if sha(repo/'tokensim-hbf/TokenSim/hardware/rank_processes.py')!=rankexec['source_sha256']:
                raise ValueError('rank-process source mismatch')
            cpus=[int(x) for x in rankexec['host_cpus']]
            if len(cpus)!=8 or len(set(cpus))!=8: raise ValueError('eight distinct rank CPUs required')
            os.environ['TOKENSIM_RANK_PROCESSES']='1'
            os.environ['TOKENSIM_RANK_CPUS']=','.join(map(str,cpus))
        else:
            os.environ['TOKENSIM_RANK_PROCESSES']='0'
            os.environ['TOKENSIM_RANK_CPUS']=''

        if sha(case['trace']['plan_file'])!=case['trace']['plan_sha256']:raise ValueError('plan mismatch')
        if case['model']['id'] not in ['M1','M2','M3','M4','M5','M6','M7','M8'] or case['architecture']['id'] not in ['A1','A2','A3']:raise ValueError('case outside authorized P1')
        if case['serving']['prefix_cache'] or case['serving']['target_qps_node']!=4:raise ValueError('incorrect prefix/QPS')
        if case['runtime']['latency_backend']!='analytical':raise ValueError('original GPU backend required')
        for key in ['model_psla','cluster','memory_system_profile']:
            if sha(case['runtime'][key+'_file'])!=case['runtime'][key+'_sha256']:raise ValueError(key+' identity mismatch')
        if sha(case['model']['profile_file'])!=case['model']['profile_sha256']:raise ValueError('model YAML mismatch')
        profile=read(case['runtime']['memory_system_profile_file'])
        for key,value in [('gc_status','not_modeled'),('extra_gc_write_amplification',1.0),('prefetch_policy','none'),('plane_mapping','synthetic_round_robin')]:
            if profile[key]!=value:raise ValueError('disallowed memory policy '+key)
        sys.path[:0]=[str(repo),str(repo/'tokensim-hbf')]
        from tqdm import tqdm
        tqdm.monitor_interval=0
        import benchmark
        from .argv import case_argv
        args=benchmark.build_parser().parse_args(case_argv(case,output/'unused_engine_output'))
        if smoke:args.request_count=host.get('source_request_count',case['smoke_expected']['request_count'])
        os.chdir(repo/'tokensim-hbf')
        args.verbose='none';expected=case['smoke_expected'] if smoke else case['trace']
        shard_source=None;old_source=benchmark.LLMSource
        if shard_rank is not None:
            from .dp_partition import ShardSource,request_rank
            if case['model']['id'] not in ['M1','M3'] or case['model']['dp']!=4 or case['model']['tp']!=2:raise ValueError('unvalidated DP shard model geometry')
            if case['fabric']['spec'].get('dp_synchronization') is not False:raise ValueError('DP synchronization prevents independent partitioning')
            source_count=host['source_request_count']
            if not smoke and source_count!=case['trace']['request_count']:raise ValueError('formal source trace may not be shortened')
            if args.request_count!=source_count:raise ValueError('shard input count mismatch')
            expected=host['expected']
            shard_source=ShardSource(old_source,writer,shard_rank,case['model']['dp'],expected)
            benchmark.LLMSource=shard_source.source
        old=benchmark.check_results
        def collect(args,requests,engine,model_config,cluster,duration,request_count,prefill_lens,decode_lens,simulator_wall_time):
            if shard_rank is not None:
                requests=[q for q in requests if request_rank(q,case['model']['dp'])==shard_rank]
                request_count=len(requests);prefill_lens=[q.prefill_len for q in requests];decode_lens=[q.decode_len for q in requests]
            if any(not q.is_done for q in requests):raise RuntimeError('unfinished requests')
            if any(q.generation_idx!=q.decode_len for q in requests):raise RuntimeError('output length mismatch')
            if sum(q.prefill_len for q in requests)!=expected['input_tokens'] or sum(q.decode_len for q in requests)!=expected['output_tokens']:raise RuntimeError('trace totals mismatch')
            if request_count!=expected['request_count']:raise RuntimeError('request count mismatch')
            workers=[]
            for w in engine.workers:
                if shard_rank is not None and w.dp_rank!=shard_rank:continue
                mem=w.memory_system
                if mem is None:raise RuntimeError('original finite memory model not attached')
                snap=mem.snapshot();fabric=mem.fabric
                fabric_view = dict(
                    mode="original_exact_bulk_idle_memo_static_queue0",
                    queue0_calls=fabric.static_queue0_calls,
                    barrier_wait_s=fabric.static_queue0_barrier_wait_s,
                    memo_entries=len(fabric._effects),memo_limit=fabric._effect_limit,
                    idle_template_hits=fabric.template_hit_count,
                    idle_template_misses=fabric.template_miss_count,
                    periodic_units=fabric.periodic_unit_count)
                child_view = getattr(mem, "_host_fabric_view", None)
                if child_view is not None:
                    for key in fabric_view:
                        if key != "mode":
                            fabric_view[key] = child_view[key]
                if not fabric.static_queue0 or not fabric.lazy:raise RuntimeError('static fast fabric not enabled')
                if mem.profile.gc_status!='not_modeled':raise RuntimeError('GC entered model')
                if case['architecture']['id']=='A1':
                    if mem.profile.mode!='hbm_ssd' or mem.backing_tier!='ssd' or mem.profile.share_primary_entry:raise RuntimeError('incorrect A1 SSD/PCIe/HBM path')
                    if w.cache_config.weight_tier!='ssd':raise RuntimeError('A1 backing weights not on SSD')
                cap=(mem.profile.controller_sram_bytes_per_stack if mem.profile.mode=='hbf_sram' else mem.profile.hbm_cache_bytes_per_stack)
                peaks=list(mem.near_occupancy_peak_bytes_per_stack)
                if any(x>cap+1 for x in peaks):raise RuntimeError('near-memory capacity invariant failed')
                if w.cache_config.prefix_caching:raise RuntimeError('prefix enabled')
                workers.append({'rank':w.global_rank,'replica':w.dp_rank,'model_id':w.model_spec.model_id,
                    'cache_config':w.cache_config.to_dict(),'residency_ledger':mem.residency_ledger(w.global_rank),
                    'memory_counters':snap,'near_occupancy_peak_bytes_per_stack':peaks,
                    'fabric':fabric_view,
                    'cpu_implementation':{'native_enabled':mem._cpu_kernels is not None,'layout_enabled':mem._cpu_layouts_enabled,'cache_batches':mem._cpu_cache_batches,'resident_kv_batches':mem._cpu_kv_batches,'compiled_waves':mem._compiled_waves is not None,'compiled_wave_hits':mem._compiled_wave_hits,'compiled_wave_misses':mem._compiled_wave_misses},
                    'cache_removals':sum(c.removed_entries for c in mem.caches),'cache_removed_bytes':sum(c.removed_bytes for c in mem.caches)})
            totals={}
            for w in workers:
                for k,v in w['memory_counters'].items():
                    if isinstance(v,(int,float)) and not isinstance(v,bool):totals[k]=totals.get(k,0)+v
            if case['model']['id']=='M4' and any(totals.get(k,0)!=0 for k in ['logical_kv_read_bytes','logical_kv_write_bytes']):raise RuntimeError('GDN2 acquired KV traffic')
            if case['model']['id'] in ['M1','M2','M3']:
                for key in ['logical_state_read_bytes','logical_state_write_bytes','logical_kv_read_bytes','logical_expert_weight_read_bytes']:
                    if totals.get(key,0)<=0:raise RuntimeError('missing '+key)
            if case['architecture']['id']=='A2' and any(w['cache_config'].get('weight_tier')=='primary' for w in workers):raise RuntimeError('A2 weights incorrectly primary')
            forbidden=[name for name in sys.modules if name in ['hbf_micro.policies','hbf_micro.gc_service','hbf_micro.system_backend','hbf_micro.service']]
            if forbidden:raise RuntimeError('phase2 modules imported:'+str(forbidden))
            threads=int(next(x.split()[1] for x in Path('/proc/self/status').read_text().splitlines() if x.startswith('Threads:')))
            if threads!=1:raise RuntimeError(f'worker has {threads} threads')
            if enabled and not all(w['cpu_implementation']['native_enabled'] and w['cpu_implementation']['layout_enabled'] for w in workers):raise RuntimeError('requested native acceleration not active')
            result.update(cpu_acceleration=acceleration,requests=request_count,input_tokens=sum(prefill_lens),output_tokens=sum(decode_lens),virtual_duration_s=duration,
                          simulation_wall_s=simulator_wall_time,workers=workers,node_counter_sum=totals,
                          gc={'latency':None,'reclamation':'not_modeled/accounting_only','gc_waf':None,'wear_lifetime':None,'physical_NAND_invalidations':None},
                          storage={'backing':'ssd' if case['architecture']['id']=='A1' else 'hbf','physical_page_counter_scope':'page-rounded SSD interface IO; NAND internals not_modeled' if case['architecture']['id']=='A1' else 'HBF page accounting'},
                          policy={'name':'existing_finite_hbm_lru_ssd_backing' if case['architecture']['id']=='A1' else 'existing_static_round_robin_plane_striped','runtime_rebalance':False,'hot_plane_offload':False,'lifetime_packing':False},
                          related_work_modules_loaded=forbidden,worker_threads=threads,retained_step_rows=sum(len(w.step_log) for w in engine.workers))
            if result['retained_step_rows']:raise RuntimeError('unbounded step logging enabled')
            if case['architecture']['id']=='A1':
                if not {'ssd_controller_ops','ssd_media_bus','pcie5_x16_upstream','hbm_array','hbm_cache'}<=writer.resource_kinds:raise RuntimeError('missing SSD/PCIe/HBM telemetry')
                if 'hbf_media_bus' in writer.resource_kinds:raise RuntimeError('A1 incorrectly used HBF media')
        benchmark.check_results=collect
        try:
            with (output/'run.log').open('w') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):benchmark.main(args,campaign_event_sink=shard_source or writer)
        finally:
            benchmark.check_results=old
            benchmark.LLMSource=old_source
        state='succeeded'
    except BaseException as e:
        reason=type(e).__name__+': '+str(e)
        (output/'error.txt').write_text(traceback.format_exc())
    finally:
        streams=writer.close();result['stream_checks']=streams
        if state=='succeeded' and (streams['arrived']!=result['requests'] or streams['finalized']!=result['requests'] or streams['produced_output_tokens']!=result['output_tokens'] or streams['failures']):
            state='failed';reason='stream request/token consistency failure'
        result.update(case_id=case['case_id'],scope=(f'smoke{case["smoke_expected"]["request_count"]}_full_lengths' if smoke else 'formal_full_official_trace') if shard_rank is None else 'independent_dp_shard_of_complete_source',state=state,reason=reason,
                      wall_s=time.perf_counter()-start,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,completed_utc=utc())
        atomic(output/'summary.json',result)
        atomic(output/'status.json',{'state':state,'reason':reason,'case_id':case['case_id'],'completed_utc':utc()})
    return 0 if state=='succeeded' else 1

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--output',required=True);p.add_argument('--repo',required=True);p.add_argument('--smoke',action='store_true');a=p.parse_args();raise SystemExit(run(a.case,a.output,a.repo,a.smoke))
