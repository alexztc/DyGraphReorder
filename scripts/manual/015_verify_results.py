#!/usr/bin/env python3
"""Independent record and raw-to-snapshot verification after a 015 run."""
import csv
import hashlib
import json
from pathlib import Path
import statistics as st
import sys
import numpy as np

out=Path(sys.argv[1]).resolve()
assert (out/'status.txt').read_text().strip()=='exit_code=0'
rows=list(csv.DictReader((out/'measurements.csv').open()))
assert len(rows)==6
samples=0
for r in rows:
    label=f"{r['snapshot']}_r{r['repetition']}"
    text=(out/f'{label}.log').read_text()
    assert 'VALIDATION,PASS,exact_row_reordered_and_cluster' in text
    assert float(r['threads'])==1
    for method in ('row','reordered_row','cluster'):
        values=[float(l.split(',')[3]) for l in text.splitlines() if l.startswith('SAMPLE,'+method+',')]
        assert len(values)==10 and abs(st.mean(values)-float(r[method+'_mean_ms']))<1e-8
        samples+=len(values)
hashes=json.loads((out/'hashes.json').read_text())
for name,expected in hashes.items():
    with Path(name).open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==expected,name
commands=[json.loads(l) for l in (out/'commands.jsonl').read_text().splitlines()]
expected={x['label']:x['expected_exit_code'] for x in commands if 'argv' in x}
completed=[x for x in commands if 'exit_code' in x]
assert len(expected)==len(completed)
assert all(x['exit_code']==expected[x['label']] for x in completed)
manifest=json.loads((out/'manifest.json').read_text())
with Path(manifest['raw']).open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()==manifest['raw_sha256']
a=np.loadtxt(manifest['raw'],skiprows=1,delimiter=',',usecols=(0,1,2),dtype=np.int64)
u=np.unique(a[:,1]);v=np.unique(a[:,2]);cutoff=int(np.sort(a[:,0])[len(a)//2])
assert cutoff==manifest['t0']
workload=[]
for tag,mask in [('A0',a[:,0]<=cutoff),('Af',np.ones(len(a),dtype=bool))]:
    expected_keys=np.unique((np.searchsorted(u,a[mask,1]).astype(np.uint64)<<32)|np.searchsorted(v,a[mask,2]).astype(np.uint64))
    path=out/f'{tag}.mtx'
    with path.open() as f:
        assert next(f).strip()=='%%MatrixMarket matrix coordinate pattern general'
        shape=tuple(map(int,next(f).split()))
    assert shape==(len(u),len(v),len(expected_keys))
    xy=np.loadtxt(path,skiprows=2,dtype=np.uint64)
    actual_keys=((xy[:,0]-1)<<32)|(xy[:,1]-1)
    assert np.array_equal(actual_keys,expected_keys),tag
    degree=np.bincount((expected_keys&((1<<32)-1)).astype(np.int64),minlength=len(v))
    products=int(np.dot(degree.astype(np.int64),degree.astype(np.int64)))
    output_nnz=int(float(next(r['nnz_C'] for r in rows if r['snapshot']==tag)))
    workload.append(dict(snapshot=tag,scalar_products=products,output_nnz=output_nnz,
        scalar_products_per_output_nnz=products/output_nnz,
        output_CSR_bytes=8*(len(u)+1)+16*output_nnz,
        rhs_CSR_bytes=8*(len(v)+1)+16*len(expected_keys)))
binary_hashes={}
for name in ('ablation','candidates'):
    with (out/name).open('rb') as f:binary_hashes[name]=hashlib.file_digest(f,'sha256').hexdigest()
result=dict(status='PASS',performance_processes=6,kernel_samples=samples,
    exact_output_checks=6,raw_to_snapshot_checks=2,verified_file_hashes=len(hashes),
    verified_commands=len(completed),binary_sha256=binary_hashes)
(out/'verification.json').write_text(json.dumps(result,indent=2)+'\n')
(out/'workload_analysis.json').write_text(json.dumps(workload,indent=2)+'\n')
print(json.dumps(result,indent=2))
