#!/usr/bin/env python3
"""Validate a saved real replay against every request in its input plan."""
import argparse
import json
import math
from pathlib import Path


def check(plan, rows):
    errors = []
    by_id = {}
    for row in rows:
        key = row.get('id')
        if type(key) is not int or key in by_id:
            errors.append(f'invalid or duplicate id: {key}')
        by_id[key] = row
    expected = set(range(len(plan)))
    if not plan or set(by_id) != expected:
        errors.append('request IDs do not exactly cover the nonempty plan')
    for i, request in enumerate(plan):
        row = by_id.get(i)
        if row is None:
            continue
        if row.get('error'):
            errors.append(f'{i}: {row["error"]}')
        for source, target in [('input_length', 'prefill_len'), ('output_length', 'decode_len'),
                               ('output_length', 'completion_tokens')]:
            if row.get(target) != request[source]:
                errors.append(f'{i}: {target} mismatch')
        for field in ('ttft', 'tpot', 'e2e'):
            v = row.get(field)
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
                errors.append(f'{i}: invalid {field}')
    return {'passed': not errors, 'planned': len(plan), 'recorded': len(rows), 'errors': errors}


def load(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('plan')
    ap.add_argument('real')
    args = ap.parse_args()
    report = check(load(args.plan), load(args.real))
    print(json.dumps(report, ensure_ascii=False))
    raise SystemExit(0 if report['passed'] else 2)
