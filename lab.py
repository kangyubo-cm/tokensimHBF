#!/usr/bin/env python3
"""tokensimHBF experiment entry point. No command silently launches GPU work."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
if ROOT.name == 'delivery':
    ROOT = ROOT.parent
REPO = ROOT / 'tokensim-hbf'
REALHW = ROOT / 'validation/realhw'
CURRENT = REALHW / 'sim/diverse_ragged_20260924'
sys.path.insert(0, str(REALHW))


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')


def run(command, cwd=ROOT, log=None):
    env = dict(os.environ, PYTHONWARNINGS='ignore', MPLCONFIGDIR=str(ROOT / 'outputs/.mpl'))
    if log:
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('w') as f:
            proc = subprocess.run(command, cwd=cwd, env=env, stdout=f, stderr=subprocess.STDOUT)
        print(f'exit {proc.returncode}: {log.relative_to(ROOT) if log.is_relative_to(ROOT) else log}', flush=True)
    else:
        proc = subprocess.run(command, cwd=cwd, env=env)
    return proc.returncode


def fresh(path):
    if path.exists():
        raise SystemExit(f'Output already exists; choose --out with a new path: {path}')
    path.mkdir(parents=True)


def results(out, strict=False):
    from compare_real_sim import load, summarize, assess, METRICS, STATS
    from check_replay import check
    from runtime_evidence import capacity_alignment, capacity_from_log
    summary = json.loads((CURRENT / 'summary.json').read_text())
    verified, rows, failures = {}, [], []
    for name, saved in summary.items():
        real_dir = REALHW / 'runs/qwen3-8b' / name
        sim_dir = CURRENT / name
        real = load(real_dir / 'real.jsonl')
        sim_files = list(sim_dir.glob('requests_*.jsonl'))
        if len(sim_files) != 1:
            raise ValueError(f'{name}: expected one raw simulation result, got {len(sim_files)}')
        report = summarize(real, load(sim_files[0]))
        replay = check(load(REALHW / 'plans' / (name + '.jsonl')), real)
        report['plan_integrity'] = replay
        if not replay['passed']:
            report['sample_integrity']['passed'] = False
        capacity_file = real_dir / 'runtime_capacity.json'
        capacity = (json.loads(capacity_file.read_text()) if capacity_file.exists()
                    else capacity_from_log(real_dir / 'vllm_server.log'))
        raw = json.loads(next(sim_dir.glob('result_*.json')).read_text())
        report['runtime_capacity_alignment'] = capacity_alignment(capacity, raw)
        report['acceptance'] = assess(report)
        for metric, stats in [(m, STATS) for m in METRICS] + [('output_tok_per_s', ['value'])]:
            for stat in stats:
                entry = report[metric] if stat == 'value' else report[metric][stat]
                old = saved[metric] if stat == 'value' else saved[metric][stat]
                for key in ['real', 'sim', 'rel_err']:
                    if entry[key] != old[key]:
                        raise ValueError(f'{name}/{metric}/{stat}: raw data disagrees with stored summary')
                passed = entry['rel_err'] is not None and abs(entry['rel_err']) <= .05
                row = dict(scenario=name, metric=metric, statistic=stat, real=entry['real'], sim=entry['sim'],
                           delta=entry['sim']-entry['real'], error_percent=100*entry['rel_err'], passed=passed)
                rows.append(row)
                if not passed:
                    failures.append(row)
        verified[name] = report
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / 'summary.json', verified)
    for filename, data in [('all-metrics.csv', rows), ('failed-metrics.csv', failures)]:
        with (out / filename).open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(data)
    counts = dict(scenarios=len(verified), matched=sum(v['matched'] for v in verified.values()),
                  planned=sum(v['plan_integrity']['planned'] for v in verified.values()),
                  numerical_checks=len(rows), numerical_passed=sum(r['passed'] for r in rows),
                  mean_checks=40, mean_passed=sum(r['passed'] for r in rows if r['statistic'] in ['mean','value']),
                  strict_scenarios_passed=sum(v['acceptance']['passed'] for v in verified.values()),
                  incomplete_scenarios=[k for k,v in verified.items() if not v['plan_integrity']['passed']],
                  raw_matches_saved_summary=True,
                  accuracy_passed=all(v['acceptance']['passed'] for v in verified.values()))
    write_json(out / 'verification.json', counts)
    print(json.dumps(counts, ensure_ascii=False, indent=2))
    return 2 if strict and not counts['accuracy_passed'] else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='command', required=True)
    sub.add_parser('verify-files', help='check every delivered file against its SHA256 manifest')
    p = sub.add_parser('results', help='recompute all 160 checks from saved raw real and sim requests')
    p.add_argument('--strict', action='store_true', help='exit 2 for any >5% metric or incomplete sample')
    p.add_argument('--out', type=Path, default=ROOT/'outputs/results-check')
    p = sub.add_parser('test', help='run simulator and experiment-tool unit tests on CPU')
    p.add_argument('--out', type=Path, default=ROOT/'outputs/tests')
    p = sub.add_parser('smoke', help='run four documented simulator examples on CPU')
    p.add_argument('--out', type=Path, default=ROOT/'outputs/smoke')
    p = sub.add_parser('parity', help='rerun eight upstream-main differential cases on CPU')
    p.add_argument('--out', type=Path, default=ROOT/'outputs/parity')
    p = sub.add_parser('reproduce', help='rerun the ten final simulations on CPU; never refit calibration')
    p.add_argument('--out', type=Path, default=ROOT/'outputs/reproduction')
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--plans', nargs='+')
    p.add_argument('--strict', action='store_true')
    p = sub.add_parser('simulate', help='pass custom arguments through to benchmark.py; paths are repo-relative')
    p.add_argument('args', nargs=argparse.REMAINDER)
    args = ap.parse_args()
    if args.command == 'verify-files':
        manifest = ROOT / 'SHA256SUMS'
        if not manifest.exists():
            raise SystemExit('Run this command in the built bundle.')
        bad, count = [], 0
        for line in manifest.read_text().splitlines():
            digest, name = line.split('  ', 1); path = ROOT/name; count += 1
            actual = None
            if path.is_file():
                with path.open('rb') as source:
                    actual = hashlib.file_digest(source, 'sha256').hexdigest()
            if actual != digest:
                bad.append(name)
        print(json.dumps(dict(files=count, failed=bad, passed=not bad)))
        return int(bool(bad))
    if args.command == 'results':
        return results(args.out.resolve(), args.strict)
    if args.command == 'simulate':
        extra = args.args[1:] if args.args[:1] == ['--'] else args.args
        return run([sys.executable, 'benchmark.py', *extra], REPO)
    out = args.out.resolve(); fresh(out)
    if args.command == 'test':
        status = [run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], REPO, out/'simulator.log'),
                  run([sys.executable, '-m', 'unittest', 'discover', '-s', str(REALHW), '-p', 'test_*.py', '-v'],
                      ROOT, out/'experiment-tools.log')]
        write_json(out/'status.json', {'exit_codes': status, 'passed': not any(status)})
        return int(any(status))
    if args.command == 'smoke':
        specs = json.loads((ROOT/'validation/runs/release_docs_20260924/smoke_results.json').read_text())
        statuses = {}
        for name, spec in specs.items():
            cmd = [sys.executable, *spec['command'][1:]]
            cmd[cmd.index('--results_path')+1] = str(out/name)
            rc = run(cmd, REPO, out/(name+'.log'))
            files = list((out/name).glob('requests_*.jsonl'))
            count = sum(1 for line in files[0].read_text().splitlines() if line) if len(files)==1 else 0
            statuses[name] = dict(returncode=rc, requests=count, passed=rc==0 and count==20)
        write_json(out/'status.json', statuses)
        return int(not all(s['passed'] for s in statuses.values()))
    if args.command == 'parity':
        status = run([sys.executable, str(ROOT/'validation/run_cases.py'), str(REPO), str(out/'cases'), 'main'],
                     ROOT, out/'run.log')
        if not status:
            status = run([sys.executable, str(ROOT/'validation/compare.py'), str(ROOT/'validation/golden/main'),
                          str(out/'cases'), '--ignore-added'], ROOT, out/'compare.log')
        return status
    if args.command == 'reproduce':
        spec = json.loads((CURRENT/'evaluation.json').read_text())
        command = [sys.executable, str(REALHW/'evaluate.py'), '--real-root', str(REALHW/'runs/qwen3-8b'),
                   '--variant', 'delivery-reproduction', '--out-root', str(out/'sim'), '--cluster', spec['cluster'],
                   '--model', spec['model'], '--arrival-mode', 'observed', '--jobs', str(args.jobs)]
        if args.plans:
            command += ['--plans', *args.plans]
        if args.strict:
            command += ['--require-pass']
        return run([*command, '--', *spec['sim_args']], ROOT, out/'run.log')


if __name__ == '__main__':
    raise SystemExit(main())
