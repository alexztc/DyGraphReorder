#!/usr/bin/env python3
"""Temporal insertion sweep with fixed A0 and round-robin process repetitions."""
import csv
import gzip
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import expand_dynamic_cases as common

base = common.base
ROOT, REPO, OUT = base.ROOT, base.REPO, base.OUT
PRIOR = ROOT / 'logs/006_dynamic_cases_20261025T235847Z_mXFwkX'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    common.dump('protocol.json', dict(dataset='sx-superuser', threads=1,
        targets=['25%', '50%', 'full remaining stream'], repetitions=3, inner_iterations=10,
        order='round-robin over ratios, cyclically rotated each repetition',
        baseline='fixed median-event A0 identical to 006; prior 0/10% results are historical references only',
        gate='mean ratio >=1.05 and paired difference approximate 95% t interval lower >0',
        limits='64GiB address space / 600 seconds per subprocess',
        caveats='exploratory; shared host; no multiple-comparison adjustment; no REPAIR'))
    for name in ('expand_update_ratio.py',):
        shutil.copy2(ROOT/'scripts/manual'/name, OUT/name)
    base.run(['git', 'diff'], 'source_diff')
    base.run(['bash', '-c', 'date -u; hostname; lscpu; free -h; uptime; g++ --version; env | sort | grep "^OMP_"'], 'environment')
    common.build()
    raw = ROOT/'data/snap/raw/sx-superuser.txt.gz'
    events = []
    with gzip.open(raw, 'rt') as f:
        for line in f:
            if line.strip() and not line.startswith(('#', '%')):
                u, v, t = map(int, line.split()); events.append((t, u, v))
    events.sort()
    nodes = sorted({x for _, u, v in events for x in (u, v)})
    t0 = events[len(events)//2][0]
    initial = {(u<<32)|v for t, u, v in events if t <= t0}
    active = initial.copy(); targets = [(25, .25), (50, .5)]; cases = []; consumed = 0
    def save(label, end):
        directory = common.write_snapshots(label, nodes, initial, active, dict(
            raw_path=str(raw), raw_sha256=sha(raw), events=len(events), t0=t0, tt=end,
            batch_events=consumed, source='SNAP', ordering='timestamp sorted, complete timestamp boundaries',
            snapshot='fixed median-event A0 plus cumulative unique insertions'))
        assert sha(directory/'A0.mtx') == sha(PRIOR/'sx-superuser/A0.mtx')
        assert sha(directory/'vertex_mapping.csv') == sha(PRIOR/'sx-superuser/vertex_mapping.csv')
        cases.append(directory)
    for t, group in itertools.groupby((e for e in events if e[0] > t0), key=lambda e:e[0]):
        for _, u, v in group:
            active.add((u<<32)|v); consumed += 1
        while targets and len(active)-len(initial) >= math.ceil(targets[0][1]*len(initial)):
            pct, _ = targets.pop(0); save(f'p{pct}', t)
    assert not targets
    save('full', events[-1][0])
    del events, active, initial
    pairdir = OUT/'pairs'; pairdir.mkdir()
    env = os.environ.copy(); env['CLOSE_PAIR_DATA_PATH'] = str(pairdir)
    timings = []
    def generate(path, label):
        wall = base.run([OUT/'candidates', 'text', path, path, '7', '-s'], 'candidate_'+label, env)
        text = (OUT/f'candidate_{label}.log').read_text()
        kernel = 1000*float(re.search(r'done C = A \* A_T in ([0-9.]+)', text).group(1))
        generated = pairdir/path.name
        saved = pairdir/(label+'.pairs'); generated.rename(saved)
        timings.append(dict(snapshot=label, kernel_ms=kernel, wall_ms=1000*wall, threads=64))
        common.csvwrite('candidate_timings.csv', timings)
        return saved
    initial_pairs = generate(cases[0]/'A0.mtx', 'A0')
    fresh_pairs = {p.name:generate(p/'At.mtx', p.name) for p in cases}
    records = []; bycase = {p.name:[] for p in cases}
    runenv = os.environ.copy(); runenv['OMP_NUM_THREADS'] = '1'
    for rep in range(3):
        for directory in cases[rep:]+cases[:rep]:
            label = directory.name; loglabel = f'{label}_r{rep}'
            base.run([OUT/'dynamic_point', cases[0]/'A0.mtx', directory/'At.mtx',
                      initial_pairs, fresh_pairs[label], rep, 1], loglabel, runenv)
            m = common.metrics(loglabel)
            bycase[label].append(m)
            records.append(dict(snapshot=label, repetition=rep, **m))
            common.csvwrite('measurements.csv', records)
            print('PROCESS_RESULT '+json.dumps(dict(snapshot=label, repetition=rep,
                row_fresh=m['row_mean_ms']/m['fresh_mean_ms'],
                stale_fresh=m['stale_mean_ms']/m['fresh_mean_ms'])), flush=True)
    summaries = []; costs = []
    for directory in cases:
        label = directory.name
        r = common.result(bycase[label], 'dynamic', label, 1)
        manifest = json.loads((directory/'manifest.json').read_text())
        r['update_ratio'] = manifest['net_structure_change_ratio']
        r['chain_gate'] = r['static_benefit'] and r['stale_degradation']
        timing = next(t for t in timings if t['snapshot'] == label)
        partial = timing['kernel_ms']+r['clustering_ms']+r['layout_ms']
        external = timing['wall_ms']+r['clustering_ms']+r['layout_ms']
        for kind, overhead in [('partial_components', partial), ('external_candidate_components', external)]:
            saving = r['stale_ms']-r['fresh_ms']
            row_saving = r['row_ms']-r['fresh_ms']
            costs.append(dict(snapshot=label, estimate=kind, rebuild_overhead_ms=overhead,
                keep_refresh_ms=r['refresh_ms'],
                reuse_to_beat_keep=max(1, math.floor((overhead-r['refresh_ms'])/saving)+1) if saving>0 else None,
                reuse_to_beat_row=max(1, math.floor(overhead/row_saving)+1) if row_saving>0 else None))
        summaries.append(r)
    common.csvwrite('summary.csv', summaries); common.csvwrite('cost_estimates.csv', costs)
    assert subprocess.check_output(['git', 'diff'], cwd=REPO).decode() == (OUT/'source_diff.log').read_text()
    count = 0
    for r in records:
        text = (OUT/f"{r['snapshot']}_r{r['repetition']}.log").read_text()
        for method in ('row', 'stale', 'fresh'):
            samples = [float(l.split(',')[3]) for l in text.splitlines() if l.startswith('SAMPLE,'+method+',')]
            assert len(samples)==10 and abs(statistics.mean(samples)-r[method+'_mean_ms'])<1e-8
            count += len(samples)
    common.dump('audit.json', dict(status='PASS', processes=len(records), kernel_samples=count,
        exact_validation_all=True, A0_and_mapping_identical_to_006=True, upstream_diff_unchanged=True))
    files = [p for p in OUT.rglob('*') if p.is_file() and p.suffix in ('.cpp','.h','.hpp','.py','.sh','.patch','.mtx','.json','.pairs')]
    common.dump('hashes.json', {str(p):sha(p) for p in files})
    lines = ['# sx-superuser cumulative update sweep', '',
        '| Added edges / A0 | Row ms | Old ms | Fresh ms | Row/fresh | Old/fresh | Both gates |',
        '|---:|---:|---:|---:|---:|---:|---|']
    for r in summaries:
        lines.append(f"| {r['update_ratio']:.4%} | {r['row_ms']:.3f} | {r['stale_ms']:.3f} | {r['fresh_ms']:.3f} | {r['row_fresh']:.4f} | {r['stale_fresh']:.4f} | {r['chain_gate']} |")
    lines += ['', 'Fixed A0 and vertex mapping verified byte-identical to 006. Single-thread SpGEMM; candidate generation at 64 threads. Three processes per point, ten interleaved samples per method per process; full exact comparisons after restoring original row order. Both correctness fixes applied in copied sources.',
        '', 'Ratios >=1.05 plus positive lower approximate paired 95% t difference intervals define each gate. Previous 0/10% results are historical references, not pooled. Shared host, exploratory ratios, unadjusted multiple comparisons. Full stream is the natural maximum available, not synthetic 100% updates.',
        '', 'Cost estimates are sums of partial phases, NOT measured end-to-end. External candidate costs include process overhead but still omit common updates/input CSR construction and other phases. KEEP refreshes full storage, no incremental REPAIR implemented.',
        '', 'Reproduce: bash scripts/manual/007_expand_update_ratio.sh']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
    print('\n'.join(lines), flush=True)


if __name__ == '__main__':
    main()
