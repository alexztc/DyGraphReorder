#!/usr/bin/env python3
"""Audit a completed 006 run without repeating performance measurements."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

out = Path(sys.argv[1]).resolve()
assert (out / 'status.txt').read_text().strip() == 'exit_code=0'
rows = list(csv.DictReader((out / 'measurements.csv').open()))
assert len(rows) == 28
samples = 0
for r in rows:
    label = f"{r['dataset']}_{r['phase']}_t{r['thread_count']}_r{r['repetition']}"
    text = (out / (label + '.log')).read_text()
    assert 'VALIDATION,PASS,' in text
    methods = ('row', 'hier') if r['phase'] == 'screen' else ('row', 'stale', 'fresh')
    if r['phase'] == 'screen':
        assert float(r['max_normalized_error']) == 0
    if r['phase'] == 'confirm_initial':
        assert 'ZERO_UPDATE_CONTROL,PASS,identical_partitions' in text
    for method in methods:
        values = [float(line.split(',')[3]) for line in text.splitlines()
                  if line.startswith('SAMPLE,' + method + ',')]
        assert len(values) == 10
        assert abs(statistics.mean(values) - float(r[method + '_mean_ms'])) < 1e-8
        samples += len(values)
hashes = json.loads((out / 'hashes.json').read_text())
for path, expected in hashes.items():
    assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == expected, path
commands = [json.loads(line) for line in (out / 'commands.jsonl').read_text().splitlines()]
expected = {x['label']: x['expected_exit_code'] for x in commands if 'argv' in x}
completed = [x for x in commands if 'exit_code' in x]
assert len(completed) == len(expected)
assert all(x['exit_code'] == expected[x['label']] for x in completed)
repo = Path(__file__).resolve().parents[2] / 'clusterwise-spgemm'
assert subprocess.check_output(['git', 'diff'], cwd=repo).decode() == (out / 'source_diff.log').read_text()
audit = dict(status='PASS', processes=len(rows), kernel_samples=samples,
             verified_hashes=len(hashes), completed_commands=len(completed),
             upstream_tracked_diff_unchanged=True)
(out / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
print(json.dumps(audit, indent=2))
