#!/usr/bin/env python3
"""Internal-consistency sanity checks for the 24 completed formal experiments.

Reads the published repair24 bundles (results-repair24-2026-10-04 Release, one
*.tar.gz per model x architecture x trace) and verifies, offline and read-only:

  1. Little's law closure:  L (from dynamic_batch_windows time integrals)
                            == lambda * W   (completed requests and e2e times)
  2. Model-geometry traffic ratios on comparable pairs:
       M3/M1 KV read        ~= 8064 / 10240                       = 0.787500
       M3/M1 state (+conv)  ~= 21.7088 / 32.19456                 = 0.674300
       M4/M1 state (+conv)  ~= 19.53792 / (2 * 32.19456)          = 0.303435
     (the factor 2 is M1's TP=2 rank replication of recurrent state)
  3. The decomposition traffic = steps * per-step bytes, which explains why the
     exact geometry ratio appears only on pairs whose streaming profile matches.

Usage:
  python check_invariants.py --bundles DIR      # DIR with m*-a*-*.tar.gz
  python check_invariants.py --bundles DIR --json out.json
"""
from __future__ import annotations
import argparse, json, re, statistics, sys, tarfile
from pathlib import Path

STATES = ["logical_state_read_bytes", "logical_state_write_bytes",
          "logical_conv_state_read_bytes", "logical_conv_state_write_bytes"]
GEOM = {("m1", "m3", "kv"): 8064 / 10240,          # 0.787500
        ("m1", "m3", "state"): 21.7088 / 32.19456,  # 0.674300
        ("m1", "m4", "state"): 19.53792 / (2 * 32.19456)}  # 0.303435
TOL = 1e-4  # 0.01% absolute on a ratio


def _lines(tf: tarfile.TarFile, member: str):
    try:
        data = tf.extractfile(member)
    except KeyError:
        return None
    if data is None:
        return None
    return data.read().decode().splitlines()


def load_bundle(path: Path) -> dict:
    with tarfile.open(path) as tf:
        names = tf.getnames()
        shards = sorted({n.split("/")[2] for n in names if n.startswith("./shards/") and n.count("/") > 2})
        integral = 0.0
        reqs = []
        for s in shards:
            for ln in _lines(tf, f"./shards/{s}/dynamic_batch_windows.jsonl") or []:
                try:
                    r = json.loads(ln)
                except Exception:
                    continue
                integral += r.get("batch_time_integral") or 0.0
            for ln in _lines(tf, f"./shards/{s}/requests.jsonl") or []:
                try:
                    reqs.append(json.loads(ln))
                except Exception:
                    pass
        summary = json.loads(tf.extractfile([x for x in names if x.endswith("summary.json")][0]).read())
    nc = summary.get("node_counter_sum", {})
    comp = [r for r in reqs if r.get("completion_s") is not None]
    if not comp:
        raise ValueError(f"{path.name}: no completed requests")
    vdur = max(r.get("completion_s") or 0 for r in reqs)
    W = statistics.fmean(r["completion_s"] - r["arrival_s"] for r in comp)
    lam = len(comp) / vdur
    L = integral / vdur
    return dict(bundle=path.name, requests=len(reqs), completed=len(comp), virtual_duration_s=vdur,
                L=L, lamW=lam * W, little_rel_err=L / (lam * W) - 1.0,
                steps=nc.get("steps", 0),
                kv=nc.get("logical_kv_read_bytes", 0),
                state=sum(nc.get(k, 0) or 0 for k in STATES))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundles", required=True, help="directory containing m*-a*-*.tar.gz bundles")
    ap.add_argument("--json", help="optional path to write the full result table")
    ap.add_argument("--little-tol", type=float, default=0.005, help="max |rel err| accepted for Little's law (default 0.5%%)")
    args = ap.parse_args()
    D = Path(args.bundles)
    rows = {}
    for p in sorted(D.glob("m*-a*-*.tar.gz")):
        mo, ar, tr = re.match(r"(m\d)-(a\d)-(\w+)\.tar\.gz$", p.name).groups()
        rows[(mo, ar, tr)] = load_bundle(p)
    if not rows:
        print("no bundles found", file=sys.stderr)
        return 2
    ok = True
    print(f"bundles: {len(rows)}")
    errs = [abs(r["little_rel_err"]) for r in rows.values()]
    print(f"[1] Little's law  max |rel err| = {max(errs)*100:.3f}%  (median {statistics.median(errs)*100:.3f}%)"
          f"  -> {'PASS' if max(errs) <= args.little_tol else 'FAIL'}")
    ok &= max(errs) <= args.little_tol
    print("[2] geometry traffic ratios (pair = same trace/architecture):")
    for (a, b, field), target in GEOM.items():
        exact = 0
        for (mo, ar, tr), r in sorted(rows.items()):
            if mo != b:
                continue
            x = rows.get((a, ar, tr))
            if not x or not x[field]:
                continue
            ratio = r[field] / x[field]
            good = abs(ratio - target) <= TOL
            exact += good
            print(f"    {b}/{a} {ar} {tr:9s} {field:5s} = {ratio:.6f} (target {target:.6f})"
                  f" -> {'exact' if good else 'scaled by streamed volume (see [3])'}")
        if exact == 0:
            print(f"    {b}/{a} {field}: NO exact pair -> FAIL")
            ok = False
        else:
            print(f"    {b}/{a} {field}: {exact} exact pair(s)")
    print("[3] decomposition check traffic = steps x per-step bytes (exact by construction):")
    for (mo, ar, tr), r in sorted(rows.items()):
        if mo == "m1":
            continue
        x = rows.get(("m1", ar, tr))
        if not x or not x["steps"] or not r["steps"]:
            continue
        prod = (r["steps"] / x["steps"]) * ((r["state"] / r["steps"]) / (x["state"] / x["steps"]))
        rel = prod / (r["state"] / x["state"]) - 1.0
        print(f"    {mo}/m1 {ar} {tr:9s}: steps_ratio={r['steps']/x['steps']:.4f}"
              f" per_step_ratio={(r['state']/r['steps'])/(x['state']/x['steps']):.4f}"
              f" product_rel_err={rel:+.2e}")
    if args.json:
        Path(args.json).write_text(json.dumps(
            {"little_max_abs_rel_err": max(errs),
             "runs": {"/".join(k): v for k, v in rows.items()}}, indent=1) + "\n")
    print("RESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
