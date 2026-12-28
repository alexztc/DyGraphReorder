#!/usr/bin/env python3
"""Diagnose epsilon input dropping separately from static performance screen."""
import difflib
import hashlib
import json
import shutil
import sys
from pathlib import Path
import run_dynamic_point as base

ROOT,REPO,OUT=base.ROOT,base.REPO,base.OUT
source=Path(sys.argv[2]).resolve()
for name in ('diagnose_small_values.py','run_dynamic_point.py','static_corrected.cpp','dynamic_point.cpp'):
    shutil.copy2(ROOT/'scripts/manual'/name,OUT/name)
(OUT/'source_run.txt').write_text(str(source)+'\n')
matrix=ROOT/'data/sc25/processed/mac_econ_fwd500/mac_econ_fwd500.mtx'
small=[]
with matrix.open() as f:
    data=(line for line in f if not line.startswith('%'))
    next(data)
    for line in data:
        u,v,value=line.split()
        loaded=float(value)+1.0
        if 0<abs(loaded)<1e-6:
            small.append(dict(row_1based=int(u),col_1based=int(v),loaded_value=loaded))
(OUT/'small_inputs.json').write_text(json.dumps(dict(matrix=str(matrix),
    sha256=hashlib.sha256(matrix.read_bytes()).hexdigest(),count=len(small),entries=small),indent=2)+'\n')
base.run(['bash','-c','date -u; hostname; uptime; g++ --version; git rev-parse HEAD'],'environment')
tbb=REPO/'third_party/oneapi-tbb-2021.11.0'
for variant in ('copy_fix_only','exact_zero'):
    folder=OUT/variant
    shutil.copytree(source/'corrected_source',folder)
    header=folder/'hash_mult_vlengthcluster.h'
    if variant=='exact_zero':
        before=header.read_text()
        start=before.index('inline void hash_numeric_vlcluster_V1')
        token='if (fabs(t_aval - 0.0f) >= eps)'
        tail=before[start:]
        assert tail.count(token)==1
        after=before[:start]+tail.replace(token,'if (t_aval != 0.0)')
        header.write_text(after)
        (OUT/'exact_zero.patch').write_text(''.join(difflib.unified_diff(
            before.splitlines(True),after.splitlines(True),fromfile='copy_fix_only/header',tofile='exact_zero/header')))
    helper=OUT/f'{variant}_helper.cpp'
    helper.write_text((OUT/'dynamic_point.cpp').read_text().replace(
        '../../clusterwise-spgemm/sample/HierarchicalClusterSpGEMM.cpp',str(folder/'sample/HierarchicalClusterSpGEMM.cpp')))
    harness=OUT/f'{variant}.cpp'
    harness.write_text((OUT/'static_corrected.cpp').read_text().replace('#include "dynamic_point.cpp"',f'#include "{helper}"'))
    binary=OUT/f'{variant}_test'
    base.run(['g++','-O3','-g','-std=gnu++17','-fopenmp','-mavx2','-Wno-deprecated-declarations',
        '-DTBB','-DHW_EXE','-I'+str(tbb/'include'),'-I'+str(REPO/'GTgraph/sprng2.0-lite/include'),
        harness,'-o',binary,*[REPO/f'GTgraph/R-MAT/{x}.o' for x in ('graph','utils','init','globals')],
        '-L'+str(REPO/'GTgraph/sprng2.0-lite/lib'),'-lsprng','-lm',
        '-L'+str(tbb/'lib/intel64/gcc4.8'),'-Wl,-rpath,'+str(tbb/'lib/intel64/gcc4.8'),
        '-ltbb','-ltbbmalloc'],'build_'+variant)
    expected=1 if variant=='copy_fix_only' else 0
    base.run([binary,'--small-value-test'],'small_'+variant,expected_code=expected)
    if expected and 'FAILED: numeric mismatch' not in (OUT/f'small_{variant}.log').read_text():
        raise RuntimeError('unexpected failure')
    if not expected: base.run([binary,'--selftest'],'selftest_exact_zero')
    a=ROOT/'data/sc25/processed/mac_econ_fwd500/mac_econ_fwd500.mtx'
    base.run([binary,a,source/'pairs/mac_econ_fwd500.mtx','64','0'],
             'mac_'+variant,expected_code=expected)
    if expected and 'FAILED: numeric mismatch' not in (OUT/f'mac_{variant}.log').read_text():
        raise RuntimeError('unexpected real-input failure')
files=[p for p in OUT.rglob('*') if p.is_file() and p.suffix in ('.cpp','.h','.hpp','.py','.patch')]
(OUT/'hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
(OUT/'REPORT.md').write_text('''# Small input value diagnostic

The output-copy fix alone fails an independent 2x2 oracle: a 5e-7 input
multiplied by 1e6 must add 0.5, but the numeric accumulation ignores it when
the hash slot already exists because it tests abs(Avalue)>=1e-6.
Replacing that condition with exact nonzero in an isolated source copy passes
the oracle at 1 and 64 threads, the earlier varied-cluster dense oracle, and
the full mac_econ_fwd500 comparison to RowSpGEMM at atol=1e-6/rtol=1e-10.

This establishes a second correctness issue beyond output copying. Both source
variants and raw logs are retained. The exact-zero variant is diagnostic only;
its one-process timing is not part of the 003 performance screening. The upstream
repository is unchanged. Output conversion still suppresses values below 1e-6;
these checks do not claim arbitrary-precision or all-input correctness.
''')
print((OUT/'REPORT.md').read_text())
