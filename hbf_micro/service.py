"""Bounded, provenance-carrying interpolation. Never calls detailed simulation."""
from dataclasses import dataclass, asdict
from functools import lru_cache
from itertools import product
from bisect import bisect_left
import hashlib,json,math
from pathlib import Path

AXES=("size_pages","active_planes","load_skew","write_fraction","queue")

@dataclass(frozen=True)
class ServiceQuery:
    operation: str
    size: int
    active_planes: int
    load_skew: float
    write_fraction: float
    queue: int
    policy: str

class OutOfDomain(ValueError):pass

@lru_cache(maxsize=4)
def _shared_table(path,mtime_ns,size):
    data=Path(path).read_bytes();parsed=json.loads(data)
    lookup={(r['policy'],r['operation'],*(r[k] for k in AXES)):r for r in parsed['rows']}
    return hashlib.sha256(data).hexdigest(),parsed,lookup

class ServiceTable:
    def __init__(self, path, *, cache_size=8192):
        path=Path(path).resolve();st=path.stat()
        self.sha256,self.data,self.lookup=_shared_table(str(path),st.st_mtime_ns,st.st_size)
        self.page_bytes=self.data['page_bytes'];self.axes=self.data['axes']
        self._estimate=lru_cache(maxsize=cache_size)(self._uncached)
        self.query_count=0

    def query(self, q, *, allow_large_tiling=True):
        if q.operation not in {'read','write'} or q.size<=0:raise ValueError('positive read/write query required')
        if not 1<=q.load_skew<=max(self.axes['load_skew']) or not 0<=q.write_fraction<=1:
            raise OutOfDomain('load skew or write fraction outside support')
        if type(q.queue) is not int or not 0<=q.queue<=max(self.axes['queue']):
            raise OutOfDomain('queue is an integer in the sampled range')
        self.query_count+=1
        n=math.ceil(q.size/self.page_bytes)
        # Requests are discrete. Fractional program counts and fractional
        # worst-plane waves are not physical interpolation coordinates.
        q=ServiceQuery(q.operation,q.size,q.active_planes,
                       math.ceil(n/max(1,math.ceil(n/q.load_skew))),
                       (int(q.queue*q.write_fraction+0.5)/q.queue if q.queue else 0),q.queue,q.policy)
        curves=self.data.get('write_wave_curves',{})
        key=f"{q.policy}:{q.active_planes}"
        if q.operation=='write' and q.queue==0 and key in curves:
            c=curves[key];planes=c['parallel_planes'];waves,last=divmod(n-1,planes)
            value=c['first_page_s']+waves*c['wave_period_s']+last*c['within_wave_page_s']
            return {'latency_s':value,'status':'micro_calibrated_integer_program_waves','error_bound':None,'wear':None,'gc_waf':None,
                    'not_modeled':['concurrent_background_interference_in_this_curve','steady_state_GC_in_service_curve']}
        limit=max(self.axes['size_pages'])
        if n>limit:
            if not allow_large_tiling:raise OutOfDomain('transfer exceeds fitted size range')
            tiles,tail=divmod(n,limit)
            full=self._estimate(q.policy,q.operation,limit,q.active_planes,q.load_skew,q.write_fraction,q.queue)
            # Serial service quanta; external queue charged once. No per-page loop.
            empty=self._estimate(q.policy,q.operation,limit,q.active_planes,q.load_skew,q.write_fraction,0)
            latency=full['latency_s']+(tiles-1)*empty['latency_s']
            if tail:latency+=self._estimate(q.policy,q.operation,tail,q.active_planes,q.load_skew,q.write_fraction,0)['latency_s']
            return {'latency_s':latency,'status':'compositional_serial_tiling','tiles':tiles+bool(tail),
                    'error_bound':None,'wear':None,'gc_waf':None,'not_modeled':['cross_quantum_overlap','long_run_GC_and_wear_from_small_table']}
        return dict(self._estimate(q.policy,q.operation,n,q.active_planes,q.load_skew,q.write_fraction,q.queue))

    def _uncached(self, policy,operation,*values):
        brackets=[]
        for name,value in zip(AXES,values):
            grid=self.axes[name]
            if not math.isfinite(value) or value<grid[0] or value>grid[-1]:
                raise OutOfDomain(f'{name}={value} outside [{grid[0]},{grid[-1]}]')
            j=bisect_left(grid,value)
            if grid[j]==value:brackets.append([(value,1.0)]);continue
            lo,hi=grid[j-1:j+1]
            # Timing interpolation uses linear page counts; hardware width is
            # also interpolated only inside the measured sweep support.
            f=(value-lo)/(hi-lo);brackets.append([(lo,1-f),(hi,f)])
        latency=0.0
        for combo in product(*brackets):
            key=(policy,operation,*(x[0] for x in combo))
            if key not in self.lookup:raise OutOfDomain('unsupported policy or missing table corner')
            weight=math.prod(x[1] for x in combo)
            latency+=weight*self.lookup[key]['latency_s']
        return {'latency_s':latency,'status':'interpolated_micro_reference', 'error_bound':None,
                'wear':None,'gc_waf':None,'not_modeled':['long_run_GC_and_wear_from_small_table']}

    def stats(self):return {'queries':self.query_count,'cache':self._estimate.cache_info()._asdict(),'detailed_replay_calls':0,'table_sha256':self.sha256}
