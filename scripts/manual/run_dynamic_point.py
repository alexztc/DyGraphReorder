#!/usr/bin/env python3
"""One prespecified insertion-only temporal test point; no upstream changes."""
import csv
import difflib
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import statistics as st
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / 'clusterwise-spgemm'
OUT = Path(sys.argv[1]).resolve()


def limits():
    resource.setrlimit(resource.RLIMIT_AS, (64 * 1024**3, 64 * 1024**3))


def run(args, label, env=None, timeout=600, expected_code=0):
    args = [str(x) for x in args]
    print(f'{label}: starting', flush=True)
    started = time.monotonic()
    entry = dict(label=label, argv=args, cwd=str(REPO), timeout_seconds=timeout,
                 expected_exit_code=expected_code)
    with (OUT / 'commands.jsonl').open('a') as f:
        f.write(json.dumps(entry) + '\n')
    with (OUT / f'{label}.log').open('w') as log:
        try:
            p = subprocess.run(args, cwd=REPO, env=env, stdout=log,
                               stderr=subprocess.STDOUT, timeout=timeout, preexec_fn=limits)
            rc = p.returncode
        except subprocess.TimeoutExpired:
            rc = 124
    wall = time.monotonic() - started
    with (OUT / 'commands.jsonl').open('a') as f:
        f.write(json.dumps(dict(label=label, exit_code=rc, wall_seconds=wall)) + '\n')
    if rc != expected_code:
        raise RuntimeError(f'{label} failed ({rc}); see {OUT / (label + ".log")}')
    print(f'{label}: finished in {wall:.2f}s', flush=True)
    return wall


def snapshots():
    raw = ROOT / 'data/snap/raw/sx-askubuntu.txt.gz'
    events = []
    with gzip.open(raw, 'rt') as f:
        for line in f:
            if not line.strip() or line.startswith(('#', '%')):
                continue
            u, v, t = map(int, line.split())
            events.append((t, u, v))
    events.sort()
    nodes = sorted({x for _, u, v in events for x in (u, v)})
    mapping = {u: i + 1 for i, u in enumerate(nodes)}
    with (OUT / 'vertex_mapping.csv').open('w') as f:
        w = csv.writer(f); w.writerow(['original_id', 'matrix_id_1based'])
        w.writerows(mapping.items())
    t0 = events[len(events)//2][0]
    initial = {(u, v) for t, u, v in events if t <= t0}
    active = initial.copy()
    target = math.ceil(len(initial) * 0.1)
    end = None
    consumed = 0
    for t, u, v in events:
        if t <= t0:
            continue
        if end is not None and t > end:
            break
        active.add((u, v)); consumed += 1
        if end is None and len(active) - len(initial) >= target:
            end = t
    if end is None:
        raise RuntimeError('insufficient new edges for the prespecified 10% update')
    for name, edges in [('A0', initial), ('At', active)]:
        coords = sorted((mapping[u], mapping[v]) for u, v in edges)
        with (OUT / f'{name}.mtx').open('w') as f:
            f.write('%%MatrixMarket matrix coordinate pattern general\n')
            f.write(f'{len(nodes)} {len(nodes)} {len(coords)}\n')
            for u, v in coords:
                f.write(f'{u} {v}\n')
        # Independent streaming validation of the emitted matrix.
        with (OUT / f'{name}.mtx').open() as f:
            assert next(f).strip() == '%%MatrixMarket matrix coordinate pattern general'
            n, m, nnz = map(int, next(f).split())
            prev = (0, 0); count = 0
            for line in f:
                pos = tuple(map(int, line.split()))
                assert len(pos) == 2 and 1 <= pos[0] <= n and 1 <= pos[1] <= m and prev < pos
                prev = pos; count += 1
            assert count == nnz and n == m == len(nodes)
    manifest = dict(dataset='sx-askubuntu', raw_path=str(raw), events=len(events),
                    vertices=len(nodes), t0=t0, tt=end, nnz_A0=len(initial), nnz_At=len(active),
                    new_edges=len(active)-len(initial), update_ratio=(len(active)-len(initial))/len(initial),
                    subsequent_events=consumed, self_loops_A0=sum(u==v for u,v in initial),
                    self_loops_At=sum(u==v for u,v in active),
                    semantics='directed cumulative unique edges; self-loops retained; insertion-only; complete timestamp boundaries',
                    vertex_universe='all vertices in full raw stream, including isolates at earlier times',
                    initial_snapshot='all events through median event timestamp',
                    update='next chronological events until >=10% new structural edges; finish timestamp ties',
                    predeclared_meaningful_ratio=1.05, threads=64, outer_repetitions=5, inner_iterations=10)
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2), flush=True)
    return raw


def compile_binaries(exact_zero=False):
    tbb = REPO / 'third_party/oneapi-tbb-2021.11.0'
    common = ['g++', '-O3', '-g', '-std=gnu++17', '-fopenmp', '-mavx2',
              '-Wno-deprecated-declarations', '-DTBB', '-DHW_EXE',
              '-I'+str(tbb/'include'), '-I'+str(REPO/'GTgraph/sprng2.0-lite/include')]
    link = [REPO/f'GTgraph/R-MAT/{x}.o' for x in ('graph', 'utils', 'init', 'globals')]
    link += ['-L'+str(REPO/'GTgraph/sprng2.0-lite/lib'), '-lsprng', '-lm',
             '-L'+str(tbb/'lib/intel64/gcc4.8'), '-Wl,-rpath,'+str(tbb/'lib/intel64/gcc4.8'),
             '-ltbb', '-ltbbmalloc']
    # Snapshot sources for replay, then apply one output-copy correctness fix
    # only inside the run directory. The original repository remains unchanged.
    fixed = OUT/'corrected_source'
    fixed.mkdir()
    for p in REPO.glob('*.h'): shutil.copy2(p, fixed/p.name)
    shutil.copytree(REPO/'sample', fixed/'sample')
    shutil.copytree(REPO/'GTgraph', fixed/'GTgraph')
    header=fixed/'hash_mult_vlengthcluster.h'
    before=header.read_text()
    old='''sort_and_store_table2mat_vlcluster_V1<sortOutput, IT, NT>(ht_check, ht_value,
                                                               ccol + offset, cval + cval_offset,
                                                               (crpt[i + 1] - offset), ht_size);'''
    new='''sort_and_store_table2mat_vlcluster<sortOutput, IT, NT>(ht_check, ht_value,
                                                               ccol + offset, cval + cval_offset,
                                                               (crpt[i + 1] - offset), ht_size,
                                                               (cnnz - offset), csz);'''
    if before.count(old)!=1: raise RuntimeError('upstream changed; review output-copy fix')
    after=before.replace(old,new)
    if exact_zero:
        start=after.index('inline void hash_numeric_vlcluster_V1')
        token='if (fabs(t_aval - 0.0f) >= eps)'
        assert after[start:].count(token)==1
        after=after[:start]+after[start:].replace(token,'if (t_aval != 0.0)')
    header.write_text(after)
    (OUT/'correctness_fix.patch').write_text(''.join(difflib.unified_diff(
        before.splitlines(True),after.splitlines(True),fromfile='original/hash_mult_vlengthcluster.h',
        tofile='corrected/hash_mult_vlengthcluster.h')))
    harness=(ROOT/'scripts/manual/dynamic_point.cpp').read_text()
    corrected_harness=OUT/'corrected_dynamic_point.cpp'
    corrected_harness.write_text(harness.replace(
        '../../clusterwise-spgemm/sample/HierarchicalClusterSpGEMM.cpp',
        str(fixed/'sample/HierarchicalClusterSpGEMM.cpp')))
    for source, binary in [(REPO/'sample/GenerateCandidatePairs.cpp', 'candidates'),
                           (ROOT/'scripts/manual/dynamic_point.cpp', 'original_dynamic_point'),
                           (corrected_harness, 'dynamic_point')]:
        run(common + [source, '-o', OUT/binary] + link, 'build_'+binary)


def regression_check():
    # Dense all-ones 4x4: independently known A*A has exactly 16 entries of 4.
    a=OUT/'regression.mtx'; p=OUT/'regression_pairs.txt'
    a.write_text('%%MatrixMarket matrix coordinate pattern general\n4 4 16\n'+
                 ''.join(f'{i} {j}\n' for i in range(1,5) for j in range(1,5)))
    p.write_text('0 1 1\n2 3 1\n')
    run([OUT/'original_dynamic_point',a,a,p,p,'0'],'regression_original',expected_code=1)
    if 'output shape/nnz mismatch' not in (OUT/'regression_original.log').read_text():
        raise RuntimeError('original regression failed for unexpected reason')
    run([OUT/'dynamic_point',a,a,p,p,'0'],'regression_corrected')


def summarize():
    rows = []
    for rep in range(5):
        log = (OUT/f'point_{rep}.log').read_text()
        if 'VALIDATION,PASS,full_entrywise_after_row_mapping' not in log:
            raise RuntimeError('missing full correctness validation')
        metrics = dict(line.split(',')[1:] for line in log.splitlines() if line.startswith('METRIC,'))
        rows.append({k: float(v) for k,v in metrics.items()})
    with (OUT/'metrics.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['repetition']+list(rows[0])); w.writeheader()
        for i,r in enumerate(rows): w.writerow(dict(repetition=i,**r))
    stats = {}
    for key in rows[0]:
        vals=[r[key] for r in rows]
        mean=st.mean(vals); sd=st.stdev(vals)
        stats[key]=dict(mean=mean,median=st.median(vals),std=sd,min=min(vals),max=max(vals),cv=sd/mean if mean else 0)
    with (OUT/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['metric','mean','median','std','min','max','cv']); w.writeheader()
        for k,v in stats.items(): w.writerow(dict(metric=k,**v))
    stale=stats['stale_mean_ms']['mean']; fresh=stats['fresh_mean_ms']['mean']; row=stats['row_mean_ms']['mean']
    ratio=stale/fresh
    diffs=[r['stale_mean_ms']-r['fresh_mean_ms'] for r in rows]
    half=2.776*st.stdev(diffs)/math.sqrt(5)
    ci=(st.mean(diffs)-half, st.mean(diffs)+half)
    if ratio>=1.05 and ci[0]>0:
        verdict='Preliminary support at this point: stale clusters are slower than fresh clusters.'
    else:
        verdict='This point does NOT establish meaningful stale-cluster degradation.'
    import re
    candidate=float(re.search(r'done C = A \* A_T in ([0-9.]+)', (OUT/'candidates_At.log').read_text()).group(1))*1000
    rebuild=candidate+stats['fresh_clustering_ms']['mean']+stats['fresh_layout_build_ms']['mean']
    refresh=stats['stale_layout_refresh_ms']['mean']
    delta=rebuild-refresh
    k=max(0,math.ceil(delta/(stale-fresh))) if stale>fresh else None
    (OUT/'REPORT.md').write_text(f'''# Dynamic test point: sx-askubuntu

{verdict}

IMPORTANT: These measurements use a correctness-fixed source COPY. The original
kernel failed validation. Its V1 output copy writes one scalar per hash slot,
instead of all cluster row values. The isolated patch calls the existing
cluster-aware copy routine; see correctness_fix.patch. No upstream files changed.
A dense 4x4 all-ones regression fails with the original code and passes with
the corrected code before running the temporal test. These are NOT unmodified
upstream reproduction timings, and historical unchecked cluster timings need review.

Full entrywise correctness after mapping cluster rows back to vertex IDs passed
for stale and fresh layouts in all five processes, against RowSpGEMM on At*At.

| Kernel on identical At | Mean ms | Outer CV |
|---|---:|---:|
| Row | {row:.6f} | {stats['row_mean_ms']['cv']:.2%} |
| Stale clusters from A0 | {stale:.6f} | {stats['stale_mean_ms']['cv']:.2%} |
| Fresh clusters from At | {fresh:.6f} | {stats['fresh_mean_ms']['cv']:.2%} |

Stale/fresh = {ratio:.6f}; Row/fresh = {row/fresh:.6f}.
Paired mean difference (stale-fresh): {st.mean(diffs):.6f} ms;
approximate Student-t 95% interval: [{ci[0]:.6f}, {ci[1]:.6f}] ms.
Five sequential process samples are not a broad statistical study.
Prespecified meaningful threshold: stale/fresh >=1.05 with positive lower interval.

Candidate generation kernel on At: {candidate:.6f} ms (one measurement).
Fresh clustering mean: {stats['fresh_clustering_ms']['mean']:.6f} ms.
Fresh layout build mean: {stats['fresh_layout_build_ms']['mean']:.6f} ms.
Fixed-old-cluster storage refresh mean: {refresh:.6f} ms.
Estimated in-memory rebuild cost: {rebuild:.6f} ms.
Estimated crossover reuse count versus old-cluster refresh: {k}.
This estimate excludes loading, candidate file I/O/sorting/output, input CSR
construction and update application; it is NOT full end-to-end measured cost.
The old-cluster path reconstructs storage with current edges, not an incremental
storage implementation. Candidate generation also excludes some setup costs.

Stale fill fraction: {stats['stale_fill']['mean']:.6f};
fresh fill fraction: {stats['fresh_fill']['mean']:.6f}.

Scope: one insertion-only temporal point, 64 threads, fixed vertex universe.
No deletions, incremental repair, adaptive policy, LLC counters, or proof of
general benefit. Fresh clustering may itself lose to the row-wise baseline.
No claim of causal cache behavior follows from timing alone. Host is shared;
environment.log captures observed load but CPUs are not reserved.

Reproduce with `bash scripts/manual/002_dynamic_point.sh`.
See manifest.json, metrics.csv, summary.csv, commands.jsonl and point_*.log.
''')
    print((OUT/'REPORT.md').read_text(), flush=True)


def main():
    for name in ('run_dynamic_point.py','dynamic_point.cpp'):
        shutil.copy2(ROOT/'scripts/manual'/name,OUT/name)
    run(['bash','-c','date -u; hostname; uname -a; lscpu; free -h; uptime; g++ --version; git rev-parse HEAD; git status --short --branch; env | sort | grep "^OMP_"'], 'environment')
    run(['git','diff'], 'source_diff')
    raw=snapshots()
    compile_binaries()
    regression_check()
    files=[raw, OUT/'A0.mtx',OUT/'At.mtx', OUT/'vertex_mapping.csv',OUT/'candidates',OUT/'dynamic_point']
    files+=list(REPO.glob('*.h'))+list((REPO/'sample').glob('*'))
    files+=list((ROOT/'scripts/manual').glob('*'))
    files+=list((OUT/'corrected_source').rglob('*.h'))
    files+=[OUT/'corrected_dynamic_point.cpp',OUT/'correctness_fix.patch']
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files if p.is_file()}
    (OUT/'hashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
    pairs=OUT/'pairs'; pairs.mkdir()
    env=os.environ.copy(); env['CLOSE_PAIR_DATA_PATH']=str(pairs)
    for name in ('A0','At'):
        run([OUT/'candidates','text',OUT/f'{name}.mtx',OUT/f'{name}.mtx','7','-s'],f'candidates_{name}',env)
        if not (pairs/f'{name}.mtx').is_file(): raise RuntimeError('missing candidates')
    for rep in range(5):
        run([OUT/'dynamic_point',OUT/'A0.mtx',OUT/'At.mtx',pairs/'A0.mtx',pairs/'At.mtx',rep],f'point_{rep}')
    summarize()


if __name__=='__main__':
    main()
