#!/usr/bin/env python3
"""Prespecified 2-case screen, then confirm promising cases on native updates."""
import csv
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import statistics as st
import struct
import numpy as np
import run_dynamic_point as base

ROOT,REPO,OUT=base.ROOT,base.REPO,base.OUT
THREADS=(1,8,64)
MASK=(1<<32)-1


def dump(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2)+'\n')


def csvwrite(name,rows):
    if not rows: return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys); w.writeheader(); w.writerows(rows)


def write_snapshots(name,nodes,initial,updated,metadata):
    directory=OUT/name; directory.mkdir()
    nodes=np.asarray(nodes,dtype=np.uint32)
    with (directory/'vertex_mapping.csv').open('w') as f:
        f.write('original_id,matrix_id_1based\n')
        np.savetxt(f,np.column_stack((nodes,np.arange(1,len(nodes)+1))),fmt='%d',delimiter=',')
    for tag,edges in [('A0',initial),('At',updated)]:
        keys=np.fromiter(sorted(edges),dtype=np.uint64,count=len(edges))
        src=keys>>32; dst=keys&MASK
        rows=np.searchsorted(nodes,src)+1; cols=np.searchsorted(nodes,dst)+1
        assert np.array_equal(nodes[rows-1],src) and np.array_equal(nodes[cols-1],dst)
        path=directory/f'{tag}.mtx'
        with path.open('w') as f:
            f.write('%%MatrixMarket matrix coordinate pattern general\n')
            f.write(f'{len(nodes)} {len(nodes)} {len(edges)}\n')
            np.savetxt(f,np.column_stack((rows,cols)),fmt='%d')
        # Independent emitted-coordinate validator.
        with path.open() as f:
            assert next(f).strip()=='%%MatrixMarket matrix coordinate pattern general'
            n,m,nnz=map(int,next(f).split()); previous=(0,0); count=0
            for line in f:
                uv=tuple(map(int,line.split()))
                assert len(uv)==2 and previous<uv and 1<=uv[0]<=n and 1<=uv[1]<=m
                previous=uv; count+=1
            assert n==m==len(nodes) and count==nnz==len(edges)
    metadata.update(dataset=name,vertices=len(nodes),nnz_A0=len(initial),nnz_At=len(updated),
        net_added=len(updated-initial),net_removed=len(initial-updated),
        net_structure_change_ratio=len(initial^updated)/len(initial),
        self_loops_A0=sum((e>>32)==(e&MASK) for e in initial),
        self_loops_At=sum((e>>32)==(e&MASK) for e in updated),
        semantics='directed structural value 1, self-loops retained, fixed full-stream vertex universe')
    (directory/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print('SNAPSHOT '+json.dumps(metadata),flush=True)
    return directory


def prepare_superuser():
    raw=ROOT/'data/snap/raw/sx-superuser.txt.gz'
    events=[]
    with gzip.open(raw,'rt') as f:
        for line in f:
            if not line.strip() or line.startswith(('#','%')): continue
            u,v,t=map(int,line.split()); events.append((t,u,v))
    events.sort(); nodes=sorted({x for _,u,v in events for x in (u,v)})
    t0=events[len(events)//2][0]
    initial={(u<<32)|v for t,u,v in events if t<=t0}
    active=initial.copy(); target=math.ceil(len(initial)*.1); end=None; consumed=0
    for t,u,v in events:
        if t<=t0: continue
        if end is not None and t>end: break
        active.add((u<<32)|v); consumed+=1
        if end is None and len(active)-len(initial)>=target: end=t
    if end is None: raise RuntimeError('not enough temporal insertions')
    return write_snapshots('sx-superuser',nodes,initial,active,dict(raw_path=str(raw),
        raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),events=len(events),t0=t0,tt=end,
        batch_events=consumed,source='SNAP',ordering='timestamp sorted, complete timestamp boundaries',
        snapshot='median-event timestamp prefix, followed by >=10% new unique structural edges'))


def prepare_central():
    raw=ROOT/'data/graphtide/raw/update_graphs/central-america.bin'
    with raw.open('rb') as f: header=struct.unpack('<4Q',f.read(32))
    dtype=np.dtype([('u','<u4'),('v','<u4'),('t','<u4'),('op','u1')])
    assert (raw.stat().st_size-32)%13==0
    a=np.memmap(raw,dtype=dtype,mode='r',offset=32)
    assert len(a)==header[2] and np.all(a['op']<=1)
    nodes=np.unique(np.concatenate((a['u'],a['v'])))
    split=len(a)//2
    while split<len(a) and a['t'][split]==a['t'][split-1]: split+=1
    active=set(); counters=dict(insert_attempts=0,delete_attempts=0,invalid_deletes=0,
                               duplicate_inserts=0,effective_inserts=0,effective_deletes=0)
    def replay(record,counts):
        u,v,t,op=map(int,record); key=(u<<32)|v
        if op==0:
            counts['insert_attempts']+=1
            if key in active: counts['duplicate_inserts']+=1; return 0
            active.add(key); counts['effective_inserts']+=1; return 1
        counts['delete_attempts']+=1
        if key not in active: counts['invalid_deletes']+=1; return 0
        active.remove(key); counts['effective_deletes']+=1; return 1
    for record in a[:split]: replay(record,counters)
    initial=active.copy(); target=math.ceil(.1*len(initial)); changed=0; end=split
    batch={k:0 for k in counters}
    while end<len(a) and changed<target:
        changed+=replay(a[end],batch); end+=1
    if changed<target: raise RuntimeError('not enough native updates')
    return write_snapshots('central-america',nodes,initial,active,dict(raw_path=str(raw),
        raw_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),source='GraphTide',header=list(header),
        records=len(a),time_decreases=int(np.count_nonzero(a['t'][1:]<a['t'][:-1])),
        ordering='ORIGINAL record order; timestamps are nonmonotonic and NOT sorted',
        prefix_records=split,end_record=end,prefix_replay=counters,batch_replay=batch,
        snapshot='first half of records (extend contiguous timestamp ties), then 10% effective state-changing operations relative to nnz_A0',
        effective_operations=changed,effective_operation_ratio=changed/len(initial),
        provenance_limit='native supplied update stream; not independently established as observed real-world temporal history'))


def build():
    for name in ('expand_dynamic_cases.py','run_dynamic_point.py','dynamic_point.cpp','static_corrected.cpp'):
        shutil.copy2(ROOT/'scripts/manual'/name,OUT/name)
    base.compile_binaries(exact_zero=True); base.regression_check()
    source=OUT/'static_screen.cpp'
    source.write_text((OUT/'static_corrected.cpp').read_text().replace('#include "dynamic_point.cpp"',
        f'#include "{OUT / "corrected_dynamic_point.cpp"}"'))
    tbb=REPO/'third_party/oneapi-tbb-2021.11.0'
    base.run(['g++','-O3','-std=gnu++17','-fopenmp','-mavx2','-Wno-deprecated-declarations',
        '-DTBB','-DHW_EXE','-I'+str(tbb/'include'),'-I'+str(REPO/'GTgraph/sprng2.0-lite/include'),
        source,'-o',OUT/'static_screen',*[REPO/f'GTgraph/R-MAT/{x}.o' for x in ('graph','utils','init','globals')],
        '-L'+str(REPO/'GTgraph/sprng2.0-lite/lib'),'-lsprng','-lm',
        '-L'+str(tbb/'lib/intel64/gcc4.8'),'-Wl,-rpath,'+str(tbb/'lib/intel64/gcc4.8'),
        '-ltbb','-ltbbmalloc'],'build_static_screen')
    for arg in ('--selftest','--small-value-test'):
        base.run([OUT/'static_screen',arg],'check_'+arg[2:])


def metrics(label):
    text=(OUT/f'{label}.log').read_text()
    assert 'VALIDATION,PASS,' in text
    m={l.split(',')[1]:float(l.split(',')[2]) for l in text.splitlines() if l.startswith('METRIC,')}
    if 'max_normalized_error' in m: assert m['max_normalized_error']==0
    methods=('row','hier') if 'hier_mean_ms' in m else ('row','stale','fresh')
    for method in methods: assert sum(l.startswith('SAMPLE,'+method+',') for l in text.splitlines())==10
    return m


def result(rows,kind,name,threads):
    row=[r['row_mean_ms'] for r in rows]
    key='hier_mean_ms' if kind=='screen' else 'fresh_mean_ms'
    fresh=[r[key] for r in rows]; diff=[a-b for a,b in zip(row,fresh)]
    critical=4.303 if len(rows)==3 else 2.776
    half=critical*st.stdev(diff)/math.sqrt(len(rows)); ratio=st.mean(row)/st.mean(fresh)
    r=dict(dataset=name,phase=kind,threads=threads,repetitions=len(rows),row_ms=st.mean(row),
        fresh_ms=st.mean(fresh),row_fresh=ratio,row_cv=st.stdev(row)/st.mean(row),
        fresh_cv=st.stdev(fresh)/st.mean(fresh),row_diff_low=st.mean(diff)-half,
        row_diff_high=st.mean(diff)+half,static_benefit=ratio>=1.05 and st.mean(diff)-half>0)
    if kind!='screen':
        stale=[x['stale_mean_ms'] for x in rows]; ds=[a-b for a,b in zip(stale,fresh)]
        h=critical*st.stdev(ds)/math.sqrt(len(rows))
        r.update(stale_ms=st.mean(stale),stale_fresh=st.mean(stale)/st.mean(fresh),
            stale_diff_low=st.mean(ds)-h,stale_diff_high=st.mean(ds)+h,
            stale_degradation=st.mean(stale)/st.mean(fresh)>=1.05 and st.mean(ds)-h>0,
            refresh_ms=st.mean(x['stale_layout_refresh_ms'] for x in rows),
            clustering_ms=st.mean(x['fresh_clustering_ms'] for x in rows),
            layout_ms=st.mean(x['fresh_layout_build_ms'] for x in rows))
    return r


def main():
    base.run(['bash','-c','date -u; hostname; lscpu; free -h; uptime; g++ --version; git rev-parse HEAD; git status --short --branch; env | sort | grep "^OMP_"'],'environment')
    base.run(['git','diff'],'source_diff')
    dump('protocol.json',dict(datasets=['sx-superuser','central-america'],screen_threads=THREADS,
        screen_repetitions=3,confirm_repetitions=5,inner_iterations=10,
        gate='Row/fresh >=1.05 and paired difference approximate t CI lower >0',
        selection='highest screened Row/fresh among passing threads per dataset',
        followup='fresh A0 zero-update confirmation and At dynamic comparison only after passing screen',
        patches=['complete cluster output copy','exact nonzero input test'],
        limits='64GiB address space, 600s per subprocess; all serial; shared host'))
    build()
    records=[]; summaries=[]; decisions=[]; costs=[]; candidates=[]
    for prepare in (prepare_superuser,prepare_central):
        directory=prepare(); name=directory.name; pairs=directory/'pairs'; pairs.mkdir()
        env=os.environ.copy(); env['CLOSE_PAIR_DATA_PATH']=str(pairs)
        def gen(tag):
            label=f'{name}_candidates_{tag}'
            wall=base.run([OUT/'candidates','text',directory/f'{tag}.mtx',directory/f'{tag}.mtx','7','-s'],label,env)
            kernel=1000*float(re.search(r'done C = A \* A_T in ([0-9.]+)',(OUT/f'{label}.log').read_text()).group(1))
            candidates.append(dict(dataset=name,snapshot=tag,kernel_ms=kernel,wall_ms=wall*1000,threads=64))
            csvwrite('candidate_timings.csv',candidates)
            return kernel
        gen('A0')
        screened=[]
        for threads in THREADS:
            rows=[]; runenv=os.environ.copy(); runenv['OMP_NUM_THREADS']=str(threads)
            for rep in range(3):
                label=f'{name}_screen_t{threads}_r{rep}'
                base.run([OUT/'static_screen',directory/'A0.mtx',pairs/'A0.mtx',threads,rep],label,runenv)
                m=metrics(label); rows.append(m)
                records.append(dict(dataset=name,phase='screen',thread_count=threads,repetition=rep,**m))
                csvwrite('measurements.csv',records)
            r=result(rows,'screen',name,threads); screened.append(r); summaries.append(r)
            csvwrite('summary.csv',summaries); print('CELL_RESULT '+json.dumps(r),flush=True)
        good=[r for r in screened if r['static_benefit']]
        if not good:
            decisions.append(dict(dataset=name,status='NO_STATIC_BENEFIT_SCREEN',followup=False))
            dump('decisions.json',decisions)
            continue
        threads=max(good,key=lambda r:r['row_fresh'])['threads']; ck=gen('At')
        follow=[]
        for tag,phase in [('A0','confirm_initial'),('At','dynamic')]:
            rows=[]; runenv=os.environ.copy(); runenv['OMP_NUM_THREADS']=str(threads)
            for rep in range(5):
                label=f'{name}_{phase}_t{threads}_r{rep}'
                base.run([OUT/'dynamic_point',directory/'A0.mtx',directory/f'{tag}.mtx',
                    pairs/'A0.mtx',pairs/f'{tag}.mtx',rep,threads],label,runenv)
                m=metrics(label); rows.append(m)
                if tag=='A0': assert 'ZERO_UPDATE_CONTROL,PASS' in (OUT/f'{label}.log').read_text()
                records.append(dict(dataset=name,phase=phase,thread_count=threads,repetition=rep,**m))
                csvwrite('measurements.csv',records)
            r=result(rows,phase,name,threads); follow.append(r); summaries.append(r)
            csvwrite('summary.csv',summaries); print('CELL_RESULT '+json.dumps(r),flush=True)
        initial,dynamic=follow
        supported=initial['static_benefit'] and dynamic['static_benefit'] and dynamic['stale_degradation']
        decisions.append(dict(dataset=name,status='PRELIMINARY_CHAIN' if supported else 'CHAIN_NOT_ESTABLISHED',
            selected_threads=threads,initial_confirmed=initial['static_benefit'],
            updated_static_benefit=dynamic['static_benefit'],stale_degradation=dynamic['stale_degradation'],followup=True))
        dump('decisions.json',decisions)
        for k in (1,10,100,1000):
            costs.append(dict(dataset=name,threads=threads,reuse=k,row_ms=k*dynamic['row_ms'],
                keep_ms=dynamic['refresh_ms']+k*dynamic['stale_ms'],
                rebuild_component_ms=ck+dynamic['clustering_ms']+dynamic['layout_ms']+k*dynamic['fresh_ms']))
        csvwrite('cost_estimates.csv',costs)
    files=[p for p in OUT.rglob('*') if p.is_file() and p.suffix in ('.cpp','.h','.hpp','.py','.sh','.patch','.mtx','.json')]
    dump('hashes.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    lines=['# Expanded native/temporal case screening','',
        'Both correctness patches, unchanged source repository. All reported graph comparisons exact (zero normalized error for static checks; full exact dynamic checks).',
        '', '| Dataset | Phase | Threads | Row ms | Fresh ms | Row/fresh | Old/fresh | Static gate |',
        '|---|---|---:|---:|---:|---:|---:|---|']
    for r in summaries:
        lines.append(f"| {r['dataset']} | {r['phase']} | {r['threads']} | {r['row_ms']:.4f} | {r['fresh_ms']:.4f} | {r['row_fresh']:.3f} | {r.get('stale_fresh',float('nan')):.3f} | {r['static_benefit']} |")
    lines+=['','Decisions:','```json',json.dumps(decisions,indent=2),'```','',
        'Screen: 3 processes at 1/8/64 threads. Passing configuration chosen by largest mean ratio; followup uses 5 new processes for A0 and 5 for At. Each process validates fully, warms up once per method, and interleaves 10 measurements. Ratios >=1.05 plus positive approximate paired t interval required. Exploratory, multiple comparisons unadjusted, shared host, no outliers discarded.',
        '', 'SNAP: chronological cumulative interactions; GraphTide: supplied original-record-order native insertion/deletion replay. GraphTide timestamps are nonmonotonic; no chronological sorting, no claim that native updates are observed real-world events. Invalid deletions and duplicate insertions counted. See manifests for effective-operation ratio versus final symmetric-difference ratio.',
        '', 'Cost estimates sum partial components, not measured end-to-end latencies. Candidate kernel measured once at 64 threads; common updates/loading/CSR creation, output conversion/free, candidate setup and I/O excluded. KEEP fully refreshes storage using old groups; no incremental REPAIR implemented.',
        '', 'If no static configuration passes, At snapshots remain prepared but no dynamic performance claim is made for that case. A negative screen does not prove failure at all snapshots or thread settings.',
        '', 'Reproduce: `bash scripts/manual/006_expand_dynamic_cases.sh`.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n'); print('\n'.join(lines),flush=True)


if __name__=='__main__': main()
