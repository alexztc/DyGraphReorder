#!/usr/bin/env python3
"""Real temporal case, both correctness fixes, thread screen and reuse costs."""
import csv
import hashlib
import json
import math
import os
import re
import shutil
import statistics as st
import run_dynamic_point as base

ROOT,REPO,OUT=base.ROOT,base.REPO,base.OUT
THREADS=(1,4,8,16,32,64)
REPS=5


def csvwrite(name,rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def interval(values):
    mean=st.mean(values); half=2.776*st.stdev(values)/math.sqrt(len(values))
    return mean-half,mean+half


def main():
    for name in ('run_dynamic_screen.py','run_dynamic_point.py','dynamic_point.cpp','static_corrected.cpp'):
        shutil.copy2(ROOT/'scripts/manual'/name,OUT/name)
    base.run(['bash','-c','date -u; hostname; lscpu; free -h; uptime; g++ --version; git rev-parse HEAD; git status --short --branch; env | sort | grep "^OMP_"'],'environment')
    base.run(['git','diff'],'source_diff')
    raw=base.snapshots()
    manifest=json.loads((OUT/'manifest.json').read_text())
    manifest.update(threads=list(THREADS),outer_repetitions=REPS,
        fixes=['complete output cluster copy','exact nonzero test in accumulation'],
        initial_control='A0 at thread count with maximum mean Row/fresh on At, exploratory selection',
        gate='Fresh must beat Row by >=5% and paired difference CI lower bound >0; stale degradation uses same criterion',
        maintenance='old cluster storage rebuilt; no incremental storage or REPAIR implemented')
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    base.compile_binaries(exact_zero=True); base.regression_check()
    # Independent dense and tiny-value tests reuse the checked static harness.
    harness=OUT/'selftest.cpp'
    harness.write_text((OUT/'static_corrected.cpp').read_text().replace(
        '#include "dynamic_point.cpp"',f'#include "{OUT / "corrected_dynamic_point.cpp"}"'))
    tbb=REPO/'third_party/oneapi-tbb-2021.11.0'
    base.run(['g++','-O3','-std=gnu++17','-fopenmp','-mavx2','-Wno-deprecated-declarations',
        '-DTBB','-DHW_EXE','-I'+str(tbb/'include'),'-I'+str(REPO/'GTgraph/sprng2.0-lite/include'),
        harness,'-o',OUT/'selftest',*[REPO/f'GTgraph/R-MAT/{x}.o' for x in ('graph','utils','init','globals')],
        '-L'+str(REPO/'GTgraph/sprng2.0-lite/lib'),'-lsprng','-lm',
        '-L'+str(tbb/'lib/intel64/gcc4.8'),'-Wl,-rpath,'+str(tbb/'lib/intel64/gcc4.8'),
        '-ltbb','-ltbbmalloc'],'build_selftest')
    for arg in ('--selftest','--small-value-test'):
        base.run([OUT/'selftest',arg],'check_'+arg[2:])
    pairs=OUT/'pairs'; pairs.mkdir()
    env=os.environ.copy(); env['CLOSE_PAIR_DATA_PATH']=str(pairs)
    candidate_wall={}; candidate_kernel={}
    for snapshot in ('A0','At'):
        candidate_wall[snapshot]=base.run([OUT/'candidates','text',OUT/f'{snapshot}.mtx',
            OUT/f'{snapshot}.mtx','7','-s'],f'candidates_{snapshot}',env)*1000
        candidate_kernel[snapshot]=1000*float(re.search(r'done C = A \* A_T in ([0-9.]+)',
            (OUT/f'candidates_{snapshot}.log').read_text()).group(1))
    files=[raw,OUT/'A0.mtx',OUT/'At.mtx',OUT/'vertex_mapping.csv']
    files += [p for p in OUT.rglob('*') if p.is_file() and p.suffix in ('.cpp','.h','.hpp','.py','.sh','.patch','.mtx')]
    files += [OUT/'candidates',OUT/'dynamic_point',OUT/'selftest']
    (OUT/'hashes.json').write_text(json.dumps({str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files},indent=2)+'\n')
    records=[]; summary=[]

    def cell(snapshot,threads):
        rows=[]
        for rep in range(REPS):
            label=f'{snapshot}_t{threads}_r{rep}'
            runenv=os.environ.copy(); runenv['OMP_NUM_THREADS']=str(threads)
            base.run([OUT/'dynamic_point',OUT/'A0.mtx',OUT/f'{snapshot}.mtx',
                pairs/'A0.mtx',pairs/f'{snapshot}.mtx',rep,threads],label,runenv)
            log=(OUT/f'{label}.log').read_text()
            assert 'VALIDATION,PASS,full_entrywise_after_row_mapping' in log
            if snapshot=='A0': assert 'ZERO_UPDATE_CONTROL,PASS' in log
            for method in ('row','stale','fresh'):
                assert sum(l.startswith('SAMPLE,'+method+',') for l in log.splitlines())==10
            m={l.split(',')[1]:float(l.split(',')[2]) for l in log.splitlines() if l.startswith('METRIC,')}
            assert m['threads']==threads
            rows.append(m); records.append(dict(snapshot=snapshot,repetition=rep,**m))
            csvwrite('measurements.csv',records)
        means={k:st.mean(r[k] for r in rows) for k in rows[0]}
        row=means['row_mean_ms']; fresh=means['fresh_mean_ms']; stale=means['stale_mean_ms']
        benefit_ci=interval([r['row_mean_ms']-r['fresh_mean_ms'] for r in rows])
        stale_ci=interval([r['stale_mean_ms']-r['fresh_mean_ms'] for r in rows])
        result=dict(snapshot=snapshot,**means,row_over_fresh=row/fresh,stale_over_fresh=stale/fresh,
            row_cv=st.stdev(r['row_mean_ms'] for r in rows)/row,
            stale_cv=st.stdev(r['stale_mean_ms'] for r in rows)/stale,
            fresh_cv=st.stdev(r['fresh_mean_ms'] for r in rows)/fresh,
            row_fresh_diff_low=benefit_ci[0],row_fresh_diff_high=benefit_ci[1],
            stale_fresh_diff_low=stale_ci[0],stale_fresh_diff_high=stale_ci[1],
            clustering_benefit=row/fresh>=1.05 and benefit_ci[0]>0,
            stale_degradation=stale/fresh>=1.05 and stale_ci[0]>0)
        summary.append(result); csvwrite('summary.csv',summary)
        print('CELL_RESULT '+json.dumps(result),flush=True)
        return result

    for threads in THREADS: cell('At',threads)
    best=max(summary,key=lambda r:r['row_over_fresh'])
    control=cell('A0',int(best['threads']))
    (OUT/'candidate_timings.json').write_text(json.dumps(dict(kernel_ms=candidate_kernel,
        process_wall_ms=candidate_wall,threads=64,repetitions=1),indent=2)+'\n')
    costs=[]
    for r in summary:
        if r['snapshot']!='At': continue
        # In-memory component estimate; external candidate process is always 64t.
        maintenance=candidate_kernel['At']+r['fresh_clustering_ms']+r['fresh_layout_build_ms']
        pipeline=candidate_wall['At']+r['fresh_pairs_read_ms']+r['fresh_clustering_ms']+r['fresh_layout_build_ms']
        for k in (1,10,100,1000):
            costs.append(dict(threads=int(r['threads']),reuse=k,row_kernel_total_ms=k*r['row_mean_ms'],
                keep_refresh_plus_kernel_ms=r['stale_layout_refresh_ms']+k*r['stale_mean_ms'],
                rebuild_components_plus_kernel_ms=maintenance+k*r['fresh_mean_ms'],
                rebuild_external_pipeline_plus_kernel_ms=pipeline+k*r['fresh_mean_ms']))
    csvwrite('cost_estimates.csv',costs)
    eligible=[r for r in summary if r['snapshot']=='At' and r['clustering_benefit'] and r['stale_degradation']]
    lines=['# sx-askubuntu dynamic thread screening','',
        'Both correctness patches applied only in isolated source copy. All real runs passed full exact entrywise checks after inverse row mapping; input is structural value 1. Independent dense and small-value oracles passed.',
        '', '| Snapshot | Threads | Row ms | Old clusters ms | Fresh clusters ms | Row/fresh | Old/fresh | Fresh benefit | Stale loss |',
        '|---|---:|---:|---:|---:|---:|---:|---|---|']
    for r in summary:
        lines.append(f"| {r['snapshot']} | {int(r['threads'])} | {r['row_mean_ms']:.3f} | {r['stale_mean_ms']:.3f} | {r['fresh_mean_ms']:.3f} | {r['row_over_fresh']:.3f} | {r['stale_over_fresh']:.3f} | {r['clustering_benefit']} | {r['stale_degradation']} |")
    lines += ['',f'At thread configurations meeting BOTH preliminary gates: {[int(r["threads"]) for r in eligible]}.',
        f'A0 control selected at {int(best["threads"])} threads by maximum At mean Row/fresh; its static-benefit gate is {control["clustering_benefit"]}.',
        '', 'Gates: mean ratio >=1.05 and positive lower bound of approximate paired 95% t interval across five process means. Exploratory screening, shared host, no reserved CPUs or multiple-comparison correction. Initial control selection is adaptive, not independent confirmation.',
        '', 'Each process: full validation, one warmup and ten interleaved kernel timings per method. No outlier removal. The zero-update control must produce identical partitions; runtime differences there indicate measurement noise, not structural degradation.',
        '', 'Cost estimates are sums of measured components, NOT measured end-to-end latencies. Common event replay, input CSR construction and update application are excluded from all alternatives. KEEP refresh reconstructs physical storage with fixed old groups; it is not zero-cost and not incremental. Cached L0 construction is sunk cost.',
        '', 'Two rebuild estimates: candidate kernel + clustering + layout (omits candidate setup/sorting/file I/O); external candidate process wall + pair loading + clustering + layout (includes process startup and input I/O). Candidate generation measured once at 64 threads for all rows, so these are hybrid-resource estimates, not same-thread complete-pipeline comparisons. No REPAIR implementation or timing is fabricated.',
        '', 'K=1/10/100/1000 estimates are in cost_estimates.csv. A faster ordinary Row kernel cannot be beaten by a slower fresh-cluster kernel merely by amortizing positive preprocessing cost. Compare the best Row thread setting too, not only equal-thread ratios.',
        '', 'No new data downloaded. Snapshots rebuilt deterministically from the original time stream: same median-time A0 and next ~10% unique insertions as the previous point. No deletions or additional update ratios tested.',
        '', 'Reproduce: `bash scripts/manual/005_dynamic_thread_screen.sh`.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines),flush=True)


if __name__=='__main__': main()
