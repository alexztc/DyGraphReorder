#!/usr/bin/env python3
"""Corrected static screen; 5 SC25 matrices at 64t plus two scaling curves."""
import csv
import hashlib
import json
import math
import os
import re
import shutil
import statistics as st
from pathlib import Path
import run_dynamic_point as base

ROOT,REPO,OUT=base.ROOT,base.REPO,base.OUT
MATRICES=['cage12','cop20k_A','scircuit','mac_econ_fwd500','webbase-1M']


def main():
    for name in ('run_corrected_static.py','run_dynamic_point.py','static_corrected.cpp','dynamic_point.cpp'):
        shutil.copy2(ROOT/'scripts/manual'/name,OUT/name)
    base.run(['bash','-c','date -u; hostname; lscpu; free -h; uptime; g++ --version; git rev-parse HEAD; git status --short --branch; env | sort | grep "^OMP_"'],'environment')
    base.run(['git','diff'],'source_diff')
    base.compile_binaries(); base.regression_check()
    source=OUT/'build_static_corrected.cpp'
    source.write_text((OUT/'static_corrected.cpp').read_text().replace(
        '#include "dynamic_point.cpp"',f'#include "{OUT / "corrected_dynamic_point.cpp"}"'))
    tbb=REPO/'third_party/oneapi-tbb-2021.11.0'
    base.run(['g++','-O3','-g','-std=gnu++17','-fopenmp','-mavx2','-Wno-deprecated-declarations',
              '-DTBB','-DHW_EXE','-I'+str(tbb/'include'),'-I'+str(REPO/'GTgraph/sprng2.0-lite/include'),
              source,'-o',OUT/'static_corrected',
              *[REPO/f'GTgraph/R-MAT/{x}.o' for x in ('graph','utils','init','globals')],
              '-L'+str(REPO/'GTgraph/sprng2.0-lite/lib'),'-lsprng','-lm',
              '-L'+str(tbb/'lib/intel64/gcc4.8'),'-Wl,-rpath,'+str(tbb/'lib/intel64/gcc4.8'),
              '-ltbb','-ltbbmalloc'],'build_static_corrected')
    base.run([OUT/'static_corrected','--selftest'],'selftest')
    pairs=OUT/'pairs'; pairs.mkdir()
    env=os.environ.copy(); env['CLOSE_PAIR_DATA_PATH']=str(pairs)
    hashes={}
    cand_ms={}
    for name in MATRICES:
        a=ROOT/f'data/sc25/processed/{name}/{name}.mtx'
        hashes[str(a)]=hashlib.sha256(a.read_bytes()).hexdigest()
        base.run([OUT/'candidates','text',a,a,'7','-s'],f'candidates_{name}',env)
        cand_ms[name]=1000*float(re.search(r'done C = A \* A_T in ([0-9.]+)',(OUT/f'candidates_{name}.log').read_text()).group(1))
    for p in OUT.rglob('*'):
        if p.is_file() and p.suffix in ('.cpp','.h','.hpp','.py','.sh','.patch','.mtx'):
            hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
    for name in ('static_corrected','candidates'):
        hashes[str(OUT/name)]=hashlib.sha256((OUT/name).read_bytes()).hexdigest()
    (OUT/'hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    cells=[(name,64,5) for name in MATRICES]
    cells += [(name,t,3) for name in ('cop20k_A','webbase-1M') for t in (1,4,8,16,32)]
    (OUT/'protocol.json').write_text(json.dumps(dict(cells=cells,inner_iterations=10,
        warmups_per_method_per_process=1,topk=7,cluster_size=8,
        benefit_screen='mean speedup >=1.05 and approximate paired 95% CI of row-hier entirely positive',
        correctness='full entrywise after inverse row mapping; atol=1e-6, rtol=1e-10; zeros may be pruned',
        input_semantics='unchanged upstream loader: stored real values are shifted by +1; symmetric entries expanded',
        limitations='not raw MatrixMarket numerical semantics; no deletion/repair evaluation; shared host'),indent=2)+'\n')
    records=[]; summary=[]; failures=[]; invalid=set()
    for name,threads,reps in cells:
        if name in invalid: continue
        measured=[]
        for rep in range(reps):
            label=f'{name}_t{threads}_r{rep}'
            runenv=os.environ.copy(); runenv['OMP_NUM_THREADS']=str(threads)
            try:
                base.run([OUT/'static_corrected',ROOT/f'data/sc25/processed/{name}/{name}.mtx',
                          pairs/f'{name}.mtx',threads,rep],label,runenv)
            except RuntimeError:
                log=(OUT/f'{label}.log').read_text()
                if 'FAILED: numeric mismatch' not in log: raise
                failures.append(dict(dataset=name,threads=threads,repetition=rep,
                                     status='FAILED_VALIDATION',log=label+'.log'))
                invalid.add(name)
                (OUT/'failures.json').write_text(json.dumps(failures,indent=2)+'\n')
                print(f'FAILED_VALIDATION: {name}; no performance conclusion for this input',flush=True)
                break
            log=(OUT/f'{label}.log').read_text()
            assert 'VALIDATION,PASS,full_entrywise_atol_1e-6_rtol_1e-10' in log
            for method in ('row','hier'):
                assert sum(l.startswith('SAMPLE,'+method+',') for l in log.splitlines())==10
            m={l.split(',')[1]:float(l.split(',')[2]) for l in log.splitlines() if l.startswith('METRIC,')}
            measured.append(m); records.append(dict(dataset=name,threads=threads,repetition=rep,**m))
        if name in invalid: continue
        row=[m['row_mean_ms'] for m in measured]; hier=[m['hier_mean_ms'] for m in measured]
        d=[a-b for a,b in zip(row,hier)]; diff=st.mean(d)
        half=(2.776 if reps==5 else 4.303)*st.stdev(d)/math.sqrt(reps)
        ratio=st.mean(row)/st.mean(hier)
        result=dict(dataset=name,threads=threads,repetitions=reps,row_mean_ms=st.mean(row),
            hier_mean_ms=st.mean(hier),speedup=ratio,row_cv=st.stdev(row)/st.mean(row),
            hier_cv=st.stdev(hier)/st.mean(hier),diff_low_ms=diff-half,diff_high_ms=diff+half,
            benefit_screen=ratio>=1.05 and diff-half>0,candidate_kernel_ms_64t=cand_ms[name],
            clustering_ms=st.mean(m['static_clustering_ms'] for m in measured),
            layout_ms=st.mean(m['layout_ms'] for m in measured),fill=measured[0]['fill'])
        summary.append(result)
        for filename,rs in [('measurements.csv',records),('summary.csv',summary)]:
            with (OUT/filename).open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(rs[0])); w.writeheader(); w.writerows(rs)
        print('CELL_RESULT '+json.dumps(result),flush=True)
    lines=['# Corrected static screening','',
        'Correctness: all REPORTED performance cells passed full comparison to RowSpGEMM. Failed inputs are listed separately and excluded from performance conclusions. Signed fractional, empty-row, noncontiguous variable-cluster dense-oracle tests passed at 1 and 64 threads. Original dense regression fails; corrected version passes.',
        '', 'The isolated output-copy patch is unchanged; upstream repository not modified. Original loader semantics retained: stored real values are shifted by +1. Thus correctness is for the loaded matrices, not raw MatrixMarket numerical values.',
        '', '| Dataset | Threads | Row ms | Hier ms | Row/Hier | Row CV | Hier CV | Benefit screen |',
        '|---|---:|---:|---:|---:|---:|---:|---|']
    for r in summary:
        lines.append(f"| {r['dataset']} | {r['threads']} | {r['row_mean_ms']:.3f} | {r['hier_mean_ms']:.3f} | {r['speedup']:.3f} | {r['row_cv']:.1%} | {r['hier_cv']:.1%} | {r['benefit_screen']} |")
    gm=math.exp(st.mean(math.log(r['speedup']) for r in summary if r['threads']==64))
    lines += ['',f'64-thread geometric mean speedup over VALIDATED matrices only: {gm:.4f}; this is not a five-matrix aggregate if any input failed.',
        '', 'Validation failures: '+json.dumps(failures),
        '', 'Benefit screen: ratio >=1.05 and positive lower endpoint of an approximate paired t interval. Exploratory screen only, no multiple-comparison correction. Repetitions: five at 64t, three at other thread counts, ten interleaved kernels per process after warmup; no outliers dropped.',
        '', 'Preprocessing in summary.csv: candidate kernel measured once at 64t, clustering/layout measured per process at requested thread setting. These are not full end-to-end preprocessing costs. Shared host; no reserved CPUs. Historical unvalidated original timings are not a valid performance target.',
        '', 'Positive static cells identify candidates for a subsequent dynamic test, not proof of a successful incremental maintenance algorithm.',
        '', 'Reproduce: `bash scripts/manual/003_check_corrected_static.sh`.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


if __name__=='__main__': main()
