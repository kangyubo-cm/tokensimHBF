"""Native/default-tuple/physical-page compatibility without physics changes."""
import unittest, random, dataclasses
import numpy as np
from tests.test_memory_fabric import _fabric
from TokenSim.hardware import _fabric_scheduler
from TokenSim.hardware.ssd_media import SSDMedia
from TokenSim.hardware.memory_fabric import MemoryFabric

def fabric(ssd=False):
    f=_fabric(stacks=2,slot_bytes=2<<20)
    f.enable_idle_templates=False
    if ssd:
        f.media=[SSDMedia(f"ssd-{i}",4096,512,14e9,6.75e9,80e-6,40e-6,
                          read_iops=2700000,write_iops=600000,mixed_iops=1049000,
                          io_coalesce_bytes=131072)for i in range(2)]
        f._resource_list=list(f._resources().values())
    return f

class NativeFormsTest(unittest.TestCase):
    def compare(self, fast, slow):
        self.assertEqual(fast.keys(),slow.keys())
        for k,v in fast.items():
            b=slow[k]
            if isinstance(v,float):self.assertAlmostEqual(v,b,delta=max(1e-12,abs(b)*1e-11))
            elif isinstance(v,dict):self.compare(v,b)
            elif isinstance(v,(list,tuple)):
                self.assertEqual(len(v),len(b))
                for x,y in zip(v,b):
                    if isinstance(x,dict):self.compare(x,y)
                    elif isinstance(x,float):self.assertAlmostEqual(x,y,delta=max(1e-12,abs(y)*1e-11))
                    else:self.assertEqual(x,y)
            else:self.assertEqual(v,b)
    def test_default_options_and_page_overrides_match_all_resources(self):
        rng=random.Random(413)
        for ssd in [False,True]:
            for fields in [4,5,6,7]:
                for override in [False,True]:
                    if fields<6 and override:continue
                    fast,slow=fabric(ssd),fabric(ssd)
                    for step in range(4):
                        ready=.1*step
                        requests=[]
                        for i in range(16):
                            size=rng.choice([0,13,4096,8193,32000,128001])
                            row=(i%2,"read"if i%3 else"write",size,ready)
                            if fields>=5:row+= (None,)
                            if fields>=6:
                                physical=((size+4095)//4096+int(override and size>0))*4096 if override else None
                                row+=(physical,)
                            if fields==7:row+=("contiguous",)
                            requests.append(row)
                        actual=_fabric_scheduler.schedule(fast,requests)
                        self.assertIsNotNone(actual)
                        expected=slow._exact_transfer_many(requests,aggregate=True)
                        for a,b in zip(actual,expected):self.compare(dataclasses.asdict(a),dataclasses.asdict(b))
                        for name,resource in fast._resources().items():
                            other=slow._resources()[name]
                            for field in ["available_s","last_ready_s","busy_s","queue_wait_s","logical_bytes","physical_bytes","reservations"]:
                                self.compare({field:getattr(resource,field)},{field:getattr(other,field)})
                        for a,b in zip(fast.media,slow.media):
                            self.assertEqual(a.next_plane,b.next_plane)
                            np.testing.assert_array_equal(a.plane_available_s,b.plane_available_s)
                            np.testing.assert_array_equal(a.plane_busy_s,b.plane_busy_s)
    def test_unsupported_plane_or_oversized_physical_falls_back_without_mutation(self):
        for item in [(0,"read",4096,0.,7,None),(0,"read",4096,0.,None,4<<20),
                     (0,"read",4096,0.,None,4096,"selected")]:
            f=fabric();before=[m.plane_available_s.copy()for m in f.media]
            self.assertIsNone(_fabric_scheduler.schedule(f,[item]))
            for m,a in zip(f.media,before):np.testing.assert_array_equal(m.plane_available_s,a)
            self.assertTrue(all(x.reservations==0 for x in f._resources().values()))

if __name__=="__main__":unittest.main()
