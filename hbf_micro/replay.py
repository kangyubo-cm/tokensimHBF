"""Bounded semantic window replay with reference policy and explicit receipts."""
from dataclasses import asdict
from collections import Counter
import math
from .interfaces import Operation
from .policies import PolicyConfig,prepare_policy_trace
from .simulator import HBFMicroSimulator

def replay_window(config,operations,initial_objects,*,policy='naive',gc_enabled=True,initial_versions=None,write_buffer_bytes=4096,writeback_window_s=0):
    raw=list(operations)
    if len(raw)>10000:raise ValueError('detailed replay is limited to a key window, never a production trace')
    compiled,aliases,policy_stats=prepare_policy_trace(raw,PolicyConfig(policy,write_buffer_bytes,writeback_window_s),config.geometry.page_bytes)
    sim=HBFMicroSimulator(config,mapping=policy,gc_enabled=gc_enabled)
    for obj,size in initial_objects.items():sim.preload(obj,size,(initial_versions or {}).get(obj,0))
    result=sim.run(compiled);by_id={x.op_id:x for x in result.operations}
    receipts=[{'op_id':x.op_id,'physical_receipt':aliases.get(x.op_id,x.op_id),'completed_at_s':by_id[aliases.get(x.op_id,x.op_id)].completed_at_s,'logical_read_bytes':x.size if x.operation==Operation.READ else 0,'logical_write_bytes':x.size if x.operation==Operation.WRITE else 0} for x in raw]
    # Distinguish layout lower bound, occupied tR bins, and elapsed read-span.
    reads={c['command_id']:c for c in result.physical_commands if c['operation']=='read_page' and c['cause']=='host'}
    grouped={}
    parent_groups={x.op_id:x.access_group_id or x.op_id for x in compiled}
    for e in result.events:
        if e['resource'].endswith('/array') and e['command_id'] in reads:
            c=reads[e['command_id']];grouped.setdefault(parent_groups[c['parent_op_id']],[]).append(e)
    waves={}
    for group,events in grouped.items():
        first=min(e['started_s'] for e in events);end=max(e['ended_s'] for e in events);tr=config.timing.read_s
        ideal=max(1,math.ceil(len(events)/config.geometry.plane_count))
        bins=len({math.floor((e['started_s']-first)/tr+1e-8) for e in events})
        waves[group]={'occupied_tR_bins':bins,'ideal_fully_parallel_bins':ideal,'occupied_bin_amplification':bins/ideal,
                      'elapsed_read_span_in_tR':(end-first)/tr,'definition':'tR-width time bins anchored at first array read; elapsed span also includes idle/interference gaps'}
    return {'detailed':result.to_dict(),'semantic_receipts':receipts,'policy':asdict(PolicyConfig(policy,write_buffer_bytes,writeback_window_s)),
            'policy_stats':policy_stats,'read_waves':waves,'scope':'bounded_detailed_window_not_full_serving_replay',
            'not_modeled':['full_FlashAccel_or_HBFlex_reproduction','real_device_calibration']}
