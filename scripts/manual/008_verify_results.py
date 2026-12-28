#!/usr/bin/env python3
"""Audit a completed two-dataset run without rerunning kernels."""
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

out=Path(sys.argv[1]).resolve()
assert (out/'status.txt').read_text().strip()=='exit_code=0'
assert json.loads((out/'failures.json').read_text())==[]
rows=list(csv.DictReader((out/'measurements.csv').open()))
assert len(rows)==24
count=0; controls=0
for r in rows:
    label=f"{r['dataset']}_{r['phase']}_t{r['thread_count']}_r{r['repetition']}"
    text=(out/f'{label}.log').read_text()
    assert 'VALIDATION,PASS,full_entrywise_after_row_mapping' in text
    if r['phase']=='confirm_initial':
        assert 'ZERO_UPDATE_CONTROL,PASS,identical_partitions' in text
        controls+=1
    for method in ('row','stale','fresh'):
        samples=[float(l.split(',')[3]) for l in text.splitlines() if l.startswith('SAMPLE,'+method+',')]
        assert len(samples)==10
        assert abs(statistics.mean(samples)-float(r[method+'_mean_ms']))<1e-8
        count+=len(samples)
hashes=json.loads((out/'hashes.json').read_text())
for name,value in hashes.items():
    with Path(name).open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==value,name
commands=[json.loads(l) for l in (out/'commands.jsonl').read_text().splitlines()]
expected={x['label']:x['expected_exit_code'] for x in commands if 'argv' in x}
completed=[x for x in commands if 'exit_code' in x]
assert len(completed)==len(expected)
assert all(x['exit_code']==expected[x['label']] for x in completed)
repo=Path(__file__).resolve().parents[2]/'clusterwise-spgemm'
assert subprocess.check_output(['git','diff'],cwd=repo).decode()==(out/'source_diff.log').read_text()
result=dict(status='PASS',performance_processes=len(rows),kernel_samples=count,
            zero_update_controls=controls,verified_hashes=len(hashes),completed_commands=len(completed))
(out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
