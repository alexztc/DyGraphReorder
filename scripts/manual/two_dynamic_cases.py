#!/usr/bin/env python3
"""Two previously untested datasets, including a native insertion/deletion stream."""
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import struct
import subprocess
import numpy as np
import expand_dynamic_cases as common

base = common.base
ROOT, REPO, OUT = base.ROOT, base.REPO, base.OUT


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def wiki():
    raw = ROOT/'data/snap/raw/wiki-talk-temporal.txt.gz'
    a = np.loadtxt(raw, dtype=np.uint64)
    assert a.ndim == 2 and a.shape[1] == 3 and np.max(a[:,:2]) < 2**32
    nodes = np.unique(a[:,:2])
    a = a[np.argsort(a[:,2], kind='stable')]
    t0 = int(a[len(a)//2,2]); split = int(np.searchsorted(a[:,2],t0,side='right'))
    keys = (a[:,0]<<32)|a[:,1]
    initial = set(map(int, keys[:split])); active = initial.copy()
    target = math.ceil(.1*len(initial)); end = split
    while end < len(a) and len(active)-len(initial) < target:
        active.add(int(keys[end])); end += 1
    assert len(active)-len(initial) >= target
    cutoff = int(a[end-1,2]); tied_end = int(np.searchsorted(a[:,2],cutoff,side='right'))
    active.update(map(int,keys[end:tied_end])); end = tied_end
    return common.write_snapshots('wiki-talk-temporal',nodes,initial,active,dict(
        raw_path=str(raw),raw_sha256=sha(raw),events=len(a),t0=t0,tt=cutoff,
        prefix_events=split,batch_events=end-split,source='SNAP',
        ordering='timestamp ascending, complete timestamp boundaries',
        snapshot='median-event timestamp A0, then >=10% new unique edges',
        updates='cumulative insertion only, repeated interactions do not change edge weights'))


def australia():
    raw = ROOT/'data/graphtide/raw/update_graphs/australia-oceania.bin'
    with raw.open('rb') as f: header = struct.unpack('<4Q',f.read(32))
    dtype = np.dtype([('u','<u4'),('v','<u4'),('t','<u4'),('op','u1')])
    assert (raw.stat().st_size-32)%13 == 0
    a = np.memmap(raw,dtype=dtype,mode='r',offset=32)
    assert len(a)==header[2] and np.all(a['op']<=1)
    nodes = np.unique(np.concatenate((a['u'],a['v'])))
    split = len(a)//2
    while split<len(a) and a['t'][split]==a['t'][split-1]: split+=1
    active=set()
    def empty_counts():
        return dict(insert_attempts=0,delete_attempts=0,invalid_deletes=0,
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
    prefix=empty_counts()
    for record in a[:split]: replay(record,prefix)
    initial=active.copy(); batch=empty_counts(); end=split; changed=0
    target=math.ceil(.1*len(initial))
    while end<len(a) and changed<target:
        changed+=replay(a[end],batch); end+=1
    assert changed>=target
    return common.write_snapshots('australia-oceania',nodes,initial,active,dict(
        raw_path=str(raw),raw_sha256=sha(raw),source='GraphTide',header=list(header),records=len(a),
        time_decreases=int(np.count_nonzero(a['t'][1:]<a['t'][:-1])),
        ordering='original record order, NOT timestamp sorted',
        prefix_records=split,end_record=end,prefix_replay=prefix,batch_replay=batch,
        effective_operations=changed,effective_operation_ratio=changed/len(initial),
        snapshot='half-record prefix then 10% effective state-changing operations relative to A0 edges',
        provenance_limit='native supplied insertion/deletion workload; not independently established as observed real-world temporal history'))


def main():
    common.dump('protocol.json',dict(datasets=['wiki-talk-temporal','australia-oceania'],
        threads=[1,8,64],repetitions=3,inner_iterations=10,
        order='cyclically rotate threads across process repetitions',
        dynamic='all thread configurations measured regardless of static benefit',
        initial_control='3 A0 zero-update processes at best At Row/fresh ratio among complete configurations',
        gate='mean ratio >=1.05 AND approximate paired 95% t difference interval lower >0',
        limits='64GiB / 600 seconds per subprocess; serial execution; shared host',
        failure_handling='record and exclude incomplete configurations; continue other configurations and datasets'))
    shutil.copy2(ROOT/'scripts/manual/two_dynamic_cases.py',OUT/'two_dynamic_cases.py')
    base.run(['git','diff'],'source_diff')
    base.run(['bash','-c','date -u; hostname; lscpu; free -h; uptime; g++ --version; env | sort | grep "^OMP_"'],'environment')
    common.build()
    records=[]; summaries=[]; failures=[]; candidates=[]; decisions=[]; costs=[]
    def measure(directory,tag,phase,threads,rep,pairs):
        name=directory.name; label=f'{name}_{phase}_t{threads}_r{rep}'
        env=os.environ.copy(); env['OMP_NUM_THREADS']=str(threads)
        try:
            base.run([OUT/'dynamic_point',directory/'A0.mtx',directory/f'{tag}.mtx',
                      pairs/'A0.mtx',pairs/f'{tag}.mtx',rep,threads],label,env)
            m=common.metrics(label)
            if tag=='A0': assert 'ZERO_UPDATE_CONTROL,PASS' in (OUT/f'{label}.log').read_text()
        except (RuntimeError,AssertionError) as error:
            failures.append(dict(dataset=name,label=label,error=str(error)))
            common.dump('failures.json',failures); return None
        records.append(dict(dataset=name,phase=phase,thread_count=threads,repetition=rep,**m))
        common.csvwrite('measurements.csv',records)
        print('PROCESS_RESULT '+json.dumps(dict(dataset=name,phase=phase,threads=threads,rep=rep,
              row_fresh=m['row_mean_ms']/m['fresh_mean_ms'],stale_fresh=m['stale_mean_ms']/m['fresh_mean_ms'])),flush=True)
        return m
    for prepare in (wiki,australia):
        directory=prepare(); name=directory.name; pairs=directory/'pairs'; pairs.mkdir()
        env=os.environ.copy(); env['CLOSE_PAIR_DATA_PATH']=str(pairs)
        try:
            for tag in ('A0','At'):
                label=f'{name}_candidates_{tag}'
                wall=base.run([OUT/'candidates','text',directory/f'{tag}.mtx',directory/f'{tag}.mtx','7','-s'],label,env)
                kernel=1000*float(re.search(r'done C = A \* A_T in ([0-9.]+)',(OUT/f'{label}.log').read_text()).group(1))
                candidates.append(dict(dataset=name,snapshot=tag,kernel_ms=kernel,wall_ms=1000*wall,threads=64))
                common.csvwrite('candidate_timings.csv',candidates)
        except RuntimeError as error:
            failures.append(dict(dataset=name,error=str(error))); common.dump('failures.json',failures)
            decisions.append(dict(dataset=name,status='CANDIDATE_FAILED')); continue
        threads_list=[1,8,64]; bythread={t:[] for t in threads_list}; failed=set()
        for rep in range(3):
            for threads in threads_list[rep:]+threads_list[:rep]:
                if threads in failed: continue
                m=measure(directory,'At','dynamic',threads,rep,pairs)
                if m is None: failed.add(threads)
                else: bythread[threads].append(m)
        valid=[]
        for threads in threads_list:
            if len(bythread[threads])!=3: continue
            r=common.result(bythread[threads],'dynamic',name,threads)
            valid.append(r); summaries.append(r)
        common.csvwrite('summary.csv',summaries)
        if not valid:
            decisions.append(dict(dataset=name,status='NO_COMPLETE_DYNAMIC_CONFIGURATION')); continue
        selected=max(valid,key=lambda r:r['row_fresh']); threads=selected['threads']; initial=[]
        for rep in range(3):
            m=measure(directory,'A0','confirm_initial',threads,rep,pairs)
            if m is None: break
            initial.append(m)
        init=None
        if len(initial)==3:
            init=common.result(initial,'confirm_initial',name,threads); summaries.append(init)
        common.csvwrite('summary.csv',summaries)
        decisions.append(dict(dataset=name,selected_threads=threads,
            initial_static_gate=init['static_benefit'] if init else None,
            updated_static_gate=selected['static_benefit'],stale_degradation_gate=selected['stale_degradation'],
            chain_gate=bool(init and init['static_benefit'] and selected['static_benefit'] and selected['stale_degradation'])))
        common.dump('decisions.json',decisions)
        ck=next(x for x in candidates if x['dataset']==name and x['snapshot']=='At')
        for r in valid:
            for k in (1,10,100,1000):
                overhead=r['clustering_ms']+r['layout_ms']
                costs.append(dict(dataset=name,threads=r['threads'],reuse=k,row_ms=k*r['row_ms'],
                    keep_ms=r['refresh_ms']+k*r['stale_ms'],
                    rebuild_partial_ms=ck['kernel_ms']+overhead+k*r['fresh_ms'],
                    rebuild_external_candidate_ms=ck['wall_ms']+overhead+k*r['fresh_ms']))
        common.csvwrite('cost_estimates.csv',costs)
    common.dump('decisions.json',decisions); common.dump('failures.json',failures)
    assert subprocess.check_output(['git','diff'],cwd=REPO).decode()==(OUT/'source_diff.log').read_text()
    count=0
    for r in records:
        label=f"{r['dataset']}_{r['phase']}_t{r['thread_count']}_r{r['repetition']}"
        text=(OUT/f'{label}.log').read_text()
        for method in ('row','stale','fresh'):
            values=[float(l.split(',')[3]) for l in text.splitlines() if l.startswith('SAMPLE,'+method+',')]
            assert len(values)==10 and abs(statistics.mean(values)-r[method+'_mean_ms'])<1e-8
            count+=len(values)
    common.dump('audit.json',dict(completed_valid_processes=len(records),kernel_samples=count,
        failed_processes_or_stages=len(failures),all_reported_samples_validated=True,upstream_diff_unchanged=True))
    files=[p for p in OUT.rglob('*') if p.is_file() and p.suffix in ('.cpp','.h','.hpp','.py','.sh','.patch','.mtx','.json')]
    common.dump('hashes.json',{str(p):sha(p) for p in files})
    lines=['# Two additional dynamic datasets','',
        '| Dataset | Phase | Threads | Row ms | Old ms | Fresh ms | Row/fresh | Old/fresh |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in summaries:
        lines.append(f"| {r['dataset']} | {r['phase']} | {r['threads']} | {r['row_ms']:.3f} | {r['stale_ms']:.3f} | {r['fresh_ms']:.3f} | {r['row_fresh']:.4f} | {r['stale_fresh']:.4f} |")
    lines+=['','Decisions:','```json',json.dumps(decisions,indent=2),'```','',
        'Every reported process fully validates exact outputs after restoring original row IDs. Both correctness fixes are confined to copied sources. 3 processes per configuration, 10 interleaved measurements per method; exploratory and shared host, no multiplicity correction. Incomplete configurations are excluded from summaries and recorded in failures.json.',
        '', 'wiki-talk is timestamp-ordered cumulative interactions; australia-oceania replays the supplied native insert/delete records in original order. Effective update-operation fraction is distinct from net snapshot structural change. See manifests for counters and provenance limits.',
        '', 'Costs are sums of phases, not measured end-to-end; candidate generation is measured once at 64 threads. Common update application and CSR construction are excluded. KEEP fully refreshes storage; no incremental REPAIR.',
        '', 'Reproduce: bash scripts/manual/008_two_dynamic_cases.sh']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n'); print('\n'.join(lines),flush=True)
    if failures: print('Completed with recorded failures; exit 0 means workflow completed, not universal correctness/performance success.',flush=True)


if __name__=='__main__': main()
