"""Tiny deterministic smoke example, never a production serving benchmark."""
import argparse,json
from dataclasses import asdict
from .geometry import Geometry
from .media import DeviceConfig,MediaTiming
from .simulator import HBFMicroSimulator
from .interfaces import MemoryOp,Operation

p=argparse.ArgumentParser();p.add_argument("--output");args=p.parse_args()
g=Geometry(1,1,1,2,4,4096)
c=DeviceConfig(g,MediaTiming(4e-6,75e-6,1e-3,latch_copy_s=0.0),assumptions=("toy_geometry","erase1ms_test_assumption","idealized_external_path","zero_latch_copy_explicit_test_assumption"))
s=HBFMicroSimulator(c,gc_enabled=True);s.preload("state",4*4096)
ops=[MemoryOp(0,"toy","decode",0,"gdn","recurrent_state",Operation.WRITE,"state",i*4096,4096,"fp32",0,f"write{i}",object_version=i+1) for i in range(2)]
result=s.run(ops)
value={"purpose":"invariant_demo_not_hardware_prediction",**result.to_dict()}
if args.output:
    from pathlib import Path
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(value,indent=2)+"\n")
print(json.dumps({"purpose":value["purpose"],"completed_operations":len(result.operations),"stats":result.stats,"wear":result.wear},indent=2))
