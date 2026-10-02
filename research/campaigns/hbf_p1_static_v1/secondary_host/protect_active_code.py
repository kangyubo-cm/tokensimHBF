"""Preserve exact active executor trees, native binaries and dirty source patches."""
import datetime,hashlib,json,os,pathlib,subprocess
PROJECT=pathlib.Path("/home/kyb/HBFidea")
DEST=pathlib.Path("/mnt/n0n1/kyb/tokensimHBF_final56_20260929/active_code_20260930")
SOURCES={"m5_dp2_native":PROJECT/"m5_formal_accel_v1/repo",
         "m78_rankproc":PROJECT/"releases/m78_rankproc_a3_v1"}
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(4194304),b""):h.update(b)
    return h.hexdigest()
def main():
    os.nice(19)
    DEST.mkdir(parents=True,exist_ok=False)
    records={}
    for name,source in SOURCES.items():
        source=source.resolve()
        assert source.is_relative_to(PROJECT) and source.is_dir()
        target=DEST/name
        target.mkdir()
        subprocess.run(["rsync","-a","--exclude=.git","--exclude=__pycache__",str(source)+"/",str(target)+"/"],check=True)
        for label,args in [("head",["rev-parse","HEAD"]),("status",["status","--porcelain"]),("patch",["diff","--binary","HEAD"])]:
            data=subprocess.check_output(["git","-C",str(source),*args])
            (DEST/(name+"."+label+".txt")).write_bytes(data)
        files={}
        for p in sorted(target.rglob("*")):
            if p.is_symlink():
                files[str(p.relative_to(target))]={"symlink":os.readlink(p)}
                continue
            if not p.is_file():continue
            rel=p.relative_to(target)
            original=source/rel
            assert p.stat().st_size==original.stat().st_size
            digest=sha(p)
            assert digest==sha(original),str(rel)
            files[str(rel)]={"bytes":p.stat().st_size,"sha256":digest}
        records[name]={"source":str(source),"copy":str(target),"files":files}
    receipt={"created_utc":datetime.datetime.now(datetime.timezone.utc).isoformat(),
             "scope":"Complete executor source/data/native files, excluding Git metadata and generated Python bytecode only",
             "trees":records}
    (DEST/"receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(json.dumps({"saved":str(DEST),"trees":{k:len(v["files"]) for k,v in records.items()}}),flush=True)
if __name__=="__main__":main()
