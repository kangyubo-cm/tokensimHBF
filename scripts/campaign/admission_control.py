"""Pause or resume only new campaign admissions; never signals a worker."""
from __future__ import annotations
import argparse,json,os,time
from pathlib import Path

def read(path: Path):
    if path.exists():
        value=json.loads(path.read_text())
        if value.get("schema_version")!="hbf-admission-control-v1":
            raise ValueError("wrong admission control schema")
        return value
    return {"schema_version":"hbf-admission-control-v1",
            "allow_new_starts":True}


def write(path: Path, value: dict):
    temporary=path.with_suffix(path.suffix+".tmp")
    if temporary.exists():raise FileExistsError(temporary)
    with temporary.open("w",encoding="utf-8") as handle:
        json.dump(value,handle,indent=2,ensure_ascii=False,allow_nan=False)
        handle.write("\n");handle.flush();os.fsync(handle.fileno())
    os.replace(temporary,path)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("status","pause","resume"))
    parser.add_argument("--campaign-root",type=Path,
                        default=Path("/home/kyb/HBFidea/campaigns/hbf_arch_v1"))
    args=parser.parse_args()
    root=args.campaign_root.resolve(strict=True)
    if not root.is_relative_to(Path("/home/kyb/HBFidea")):
        raise ValueError("campaign must stay under project home")
    path=root/"queue/admission_control.json"
    state=read(path)
    if args.command=="pause":
        state.update(allow_new_starts=False,updated_epoch_s=time.time(),
                     reason="operator_paused_new_starts",updated_uid=os.getuid())
        write(path,state)
    elif args.command=="resume":
        state.update(allow_new_starts=True,
                     updated_epoch_s=time.time(),reason="operator_resumed_new_starts",
                     updated_uid=os.getuid())
        write(path,state)
    print(json.dumps({"file":str(path),"state":state,
                      "effective_new_starts":bool(state["allow_new_starts"])}))
if __name__=="__main__":main()
