#!/usr/bin/env python3
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import resource
import shutil
import statistics as st
import subprocess
import numpy as np
import run_dynamic_point as base

ROOT,REPO,OUT=base.ROOT,base.REPO,base.OUT
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(name,value): (OUT/name).write_text(json.dumps(value,indent=2)+'\n')
def limits(): resource.setrlimit(resource.RLIMIT_AS,(128*1024**3,128*1024**3))
base.limits=limits
def table(name,rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    dump('protocol.json',dict(dataset='tgbl-review-v2',semantics='binary source-role x target-role interaction matrix; independent role mappings',
        snapshots='A0 through median-event timestamp inclusive; Af all events',
        repetitions=3,inner_iterations=10,methods=['row','reordered_row','cluster'],threads=1,
        ordering='rotate snapshot order across reps, rotate methods within process',
        validation='exact full entrywise after restoring row IDs, full transpose and unit-value verification; rectangular independent oracle',
        limits='128 GiB / 1800 seconds per process',cache_metrics='weighted RHS byte reuse in sampled windows of 8 A rows; no hardware counters',
        corrections=['cluster full vector output copy','exact zero test','pattern input, unit values','compact rectangular separate role mappings','complete timestamp ties'],
        caveats='shared host; exploratory; three processes; differences tested by approximate paired t CI; no multiple-comparison adjustment'))
    for name in ('review_validated.py','review_ablation.cpp','run_dynamic_point.py','dynamic_point.cpp'):
        shutil.copy2(ROOT/'scripts/manual'/name,OUT/name)
    base.run(['git','diff'],'source_diff')
    base.run(['bash','-c','date -u; hostname; lscpu; free -h; g++ --version; env | sort | grep "^OMP_"'],'environment')
    cache=[]
    for p in sorted(Path('/sys/devices/system/cpu/cpu0/cache').glob('index*')):
        cache.append({k:(p/k).read_text().strip() for k in ('level','type','size','shared_cpu_list')})
    dump('cache_topology.json',cache)
    raw=ROOT/'data/tgb/raw/tgbl_review/tgbl-review_edgelist_v2.csv'
    a=np.loadtxt(raw,delimiter=',',skiprows=1,usecols=(0,1,2),dtype=np.int64)
    source=np.unique(a[:,1]);target=np.unique(a[:,2]);t0=int(np.sort(a[:,0])[len(a)//2])
    rows=np.searchsorted(source,a[:,1]).astype(np.uint64);cols=np.searchsorted(target,a[:,2]).astype(np.uint64)
    for name,ids in [('source_mapping',source),('target_mapping',target)]:
        np.savetxt(OUT/(name+'.csv'),np.column_stack((ids,np.arange(len(ids)))),fmt='%d',delimiter=',',header='raw_id,matrix_id_0based',comments='')
    encoded=(rows<<32)|cols
    manifest=dict(raw=str(raw),raw_sha256=sha(raw),events=len(a),source_roles=len(source),target_roles=len(target),
        raw_ID_intersection=len(np.intersect1d(source,target)),timestamp_decreases=int(np.sum(a[1:,0]<a[:-1,0])),
        t0=t0,last_timestamp=int(a[:,0].max()),value_semantics='binary interaction, duplicates coalesced; ratings excluded',snapshots={})
    for tag,mask in [('A0',a[:,0]<=t0),('Af',np.ones(len(a),dtype=bool))]:
        keys=np.unique(encoded[mask]);r=keys>>32;c=keys&((1<<32)-1)
        for label,x,y,n,m in [(tag,r,c,len(source),len(target)),(tag+'T',c,r,len(target),len(source))]:
            order=np.lexsort((y,x));coords=np.column_stack((x[order]+1,y[order]+1))
            with (OUT/(label+'.mtx')).open('w') as f:
                f.write(f'%%MatrixMarket matrix coordinate pattern general\n{n} {m} {len(keys)}\n')
                np.savetxt(f,coords,fmt='%d')
        manifest['snapshots'][tag]=dict(events=int(mask.sum()),nnz=len(keys),shape=[len(source),len(target)])
    dump('manifest.json',manifest);print('MANIFEST '+json.dumps(manifest),flush=True)
    del a,rows,cols,encoded
    base.compile_binaries(exact_zero=True);base.regression_check()
    src=OUT/'ablation.cpp'
    src.write_text((OUT/'review_ablation.cpp').read_text().replace('#include "dynamic_point.cpp"',f'#include "{OUT/"corrected_dynamic_point.cpp"}"'))
    commands=[json.loads(l) for l in (OUT/'commands.jsonl').read_text().splitlines()]
    command=next(x['argv'][:] for x in commands if x.get('label')=='build_dynamic_point' and 'argv' in x)
    command[command.index(str(OUT/'corrected_dynamic_point.cpp'))]=str(src)
    command[command.index('-o')+1]=str(OUT/'ablation')
    base.run(command,'build_ablation');base.run([OUT/'ablation','--selftest'],'rectangular_oracle')
    pairs=OUT/'pairs';pairs.mkdir();env=os.environ.copy();env['CLOSE_PAIR_DATA_PATH']=str(pairs);env['OMP_NUM_THREADS']='64'
    for tag in ('A0','Af'):base.run([OUT/'candidates','text',OUT/f'{tag}.mtx',OUT/f'{tag}.mtx',7,'-s'],'candidate_'+tag,env)
    records=[]
    for rep in range(3):
        for tag in (('A0','Af') if rep%2==0 else ('Af','A0')):
            label=f'{tag}_r{rep}'
            base.run([OUT/'ablation',OUT/f'{tag}.mtx',OUT/f'{tag}T.mtx',pairs/f'{tag}.mtx',rep],label,timeout=1800)
            text=(OUT/f'{label}.log').read_text();assert 'VALIDATION,PASS,exact_row_reordered_and_cluster' in text
            m={l.split(',')[1]:float(l.split(',')[2]) for l in text.splitlines() if l.startswith('METRIC,')}
            for method in ('row','reordered_row','cluster'):
                samples=[float(l.split(',')[3]) for l in text.splitlines() if l.startswith('SAMPLE,'+method+',')]
                assert len(samples)==10 and abs(st.mean(samples)-m[method+'_mean_ms'])<1e-8
            records.append(dict(snapshot=tag,repetition=rep,**m));table('measurements.csv',records)
            print('RESULT '+json.dumps(dict(snapshot=tag,rep=rep,row_reordered=m['row_mean_ms']/m['reordered_row_mean_ms'],row_cluster=m['row_mean_ms']/m['cluster_mean_ms'])),flush=True)
    summary=[]
    for tag in ('A0','Af'):
        rr=[r for r in records if r['snapshot']==tag];r=dict(snapshot=tag)
        for key in rr[0]:
            if key not in ('snapshot','repetition'):r[key]=st.mean(x[key] for x in rr)
        for method in ('reordered_row','cluster'):
            diff=[x['row_mean_ms']-x[method+'_mean_ms'] for x in rr];half=4.303*st.stdev(diff)/math.sqrt(3)
            r['row_over_'+method]=r['row_mean_ms']/r[method+'_mean_ms'];r[method+'_diff_low']=st.mean(diff)-half;r[method+'_diff_high']=st.mean(diff)+half
        summary.append(r)
    table('summary.csv',summary)
    assert subprocess.check_output(['git','diff'],cwd=REPO).decode()==(OUT/'source_diff.log').read_text()
    dump('audit.json',dict(status='PASS',processes=6,samples=180,all_outputs_exact=True,upstream_diff_unchanged=True))
    files=[p for p in OUT.rglob('*') if p.is_file() and p.suffix in ('.json','.csv','.cpp','.h','.hpp','.mtx','.py','.sh','.patch')]
    dump('hashes.json',{str(p):sha(p) for p in files})
    lines=['# Validated review experiment','', '| State | Row ms | Reordered Row ms | Cluster ms | Row/reordered | Row/cluster |','|---|---:|---:|---:|---:|---:|']
    for r in summary:lines.append(f"| {r['snapshot']} | {r['row_mean_ms']:.3f} | {r['reordered_row_mean_ms']:.3f} | {r['cluster_mean_ms']:.3f} | {r['row_over_reordered_row']:.4f} | {r['row_over_cluster']:.4f} |")
    lines+=['','Full exact validation, unit values, separately mapped rectangular source/target roles, complete timestamp cutoff, 3 independent processes per state. See summary.csv for paired confidence intervals and locality diagnostics; cache_topology.json for topology. Kernel allocation included, freeing/conversion/verification and preprocessing excluded. Candidate generation uses 64 threads; measured kernels use 1. Diagnostic byte reuse is a structural estimate, not measured cache traffic. Original source/target role IDs overlap; no independent user/product identity metadata was available. Binary interaction semantics, not weighted rating multiplication. Prior 014 unvalidated results are superseded by this run.']
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n');print('\n'.join(lines),flush=True)
if __name__=='__main__':main()
