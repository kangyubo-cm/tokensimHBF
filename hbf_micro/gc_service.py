"""Constant-space GC accounting with detailed-copy/erase service calibration.

Victim live fraction is a declared workload/policy assumption, not inferred
from average bandwidth. Per-block wear cannot be reconstructed from a scalar
model and remains not_modeled in the fast path.
"""
from pathlib import Path
from dataclasses import replace
import math,json
from .geometry import Geometry,PageAddress,BlockAddress
from .media import MediaCommand,MediaOperation,MediaEngine
from .sweep import device

def calibrate_curve(path):
    rows=[];pages=512;page=4096
    config=replace(device(1),geometry=Geometry(1,1,1,2,pages,page),gc_copy_buffer_scope="stack")
    for live in [0,128,256,384]:
        commands=[];deps=()
        initial=[PageAddress(0,0,0,0,i) for i in range(pages)]
        for i in range(live):
            copy=f'copy{i}';read=copy+':read';write=copy+':program'
            commands.append(MediaCommand(read,MediaOperation.READ,initial[i],depends_on=deps,cause='gc',copy_id=copy))
            commands.append(MediaCommand(write,MediaOperation.PROGRAM,PageAddress(0,0,0,1,i),depends_on=(read,),cause='gc',copy_id=copy));deps=(write,)
        commands.append(MediaCommand('erase',MediaOperation.ERASE,BlockAddress(0,0,0,0),depends_on=deps,cause='gc'))
        e=MediaEngine(config).run(commands,preloaded=initial)
        rows.append({'live_pages':live,'latency_s':e.loop.now,'copy_program_bytes':e.stats.gc_program_bytes,'copy_read_bytes':e.stats.gc_read_bytes,'erases':e.stats.erase_operations})
    out={'page_bytes':page,'pages_per_block':pages,'rows':rows,'status':'detailed_micro_copy_erase_curve_not_real_hardware',
         'assumptions':['1ms erase latency','one blocking copy buffer per stack','victim live fraction supplied externally'],
         'not_modeled':['learned_steady_state_victim_distribution','wear_leveling','per_block_fast_wear']}
    Path(path).write_text(json.dumps(out,indent=2)+'\n');return out

class FastGC:
    def __init__(self,curve,capacity_bytes,initial_programmed_bytes,*,stacks,victim_live_fraction):
        self.data=json.loads(Path(curve).read_text());self.capacity=int(capacity_bytes)
        self.block=self.data['page_bytes']*self.data['pages_per_block']
        self.free=self.capacity-math.ceil(initial_programmed_bytes/self.block)*self.block
        if self.free<0:raise ValueError('initial programmed image exceeds physical capacity')
        self.initial_occupied=self.capacity-self.free
        self.stacks=stacks
        self.live_pages=math.ceil(victim_live_fraction*self.data['pages_per_block'])
        rows=self.data['rows'];hi=next((r for r in rows if r['live_pages']>=self.live_pages),None)
        if hi is None:raise ValueError('victim live fraction outside detailed curve support')
        lo=max((r for r in rows if r['live_pages']<=self.live_pages),key=lambda r:r['live_pages'])
        f=0 if hi==lo else (self.live_pages-lo['live_pages'])/(hi['live_pages']-lo['live_pages'])
        self.latency=lo['latency_s']*(1-f)+hi['latency_s']*f
        self.copy_per_block=self.live_pages*self.data['page_bytes'];self.reclaim=self.block-self.copy_per_block
        self.host=0;self.foreground=0;self.gc_copy=0;self.erases=0;self.service_s=0
    def write(self,logical_bytes,program_bytes):
        if program_bytes<logical_bytes or program_bytes%self.data['page_bytes']:raise ValueError('physical programs must cover logical writes and whole pages')
        needed=max(0,program_bytes-self.free)
        cycles=math.ceil(needed/self.reclaim) if needed else 0
        self.free+=cycles*self.reclaim-program_bytes
        self.host+=logical_bytes;self.foreground+=program_bytes;self.gc_copy+=cycles*self.copy_per_block;self.erases+=cycles
        latency=math.ceil(cycles/self.stacks)*self.latency if cycles else 0.0
        self.service_s+=latency
        return latency
    def stats(self):
        return {'status':'coarse_GC_under_explicit_victim_live_fraction_assumption','host_write_bytes':self.host,'foreground_program_bytes':self.foreground,
            'gc_read_bytes':self.gc_copy,'gc_program_bytes':self.gc_copy,'physical_program_bytes':self.foreground+self.gc_copy,'erases':self.erases,
            'erase_bytes':self.erases*self.block,'initial_occupied_bytes':self.initial_occupied,'free_erased_bytes':self.free,
            'remaining_programmed_bytes':self.capacity-self.free,'total_waf':(self.foreground+self.gc_copy)/self.host if self.host else None,
            'controller_scope':'one_copy_buffer_per_stack_striped_GC_waves_reference','gc_service_s':self.service_s,'per_block_wear':None,'victim_live_pages':self.live_pages,'not_modeled':['fast_per_block_wear','actual_policy_specific_steady_state_victim_distribution']}
