import json, statistics, sys
from pathlib import Path
out=Path(sys.argv[1]); summary=[]
for phase in ('A0','Af'):
 rows=[]
 for rep in range(3):
  text=(out/f'{phase}_r{rep}.log').read_text()
  assert 'VALIDATION,PASS,full_entrywise_after_row_mapping' in text
  if phase=='A0': assert 'ZERO_UPDATE_CONTROL,PASS,identical_partitions' in text
  m={x.split(',')[1]:float(x.split(',')[2]) for x in text.splitlines() if x.startswith('METRIC,')}
  assert all(sum(x.startswith('SAMPLE,'+k+',') for x in text.splitlines())==10 for k in ('row','stale','fresh'))
  rows.append(m)
 r=summary.append(dict(phase=phase,row_ms=statistics.mean(x['row_mean_ms'] for x in rows),stale_ms=statistics.mean(x['stale_mean_ms'] for x in rows),fresh_ms=statistics.mean(x['fresh_mean_ms'] for x in rows)))
 summary[-1].update(row_fresh=summary[-1]['row_ms']/summary[-1]['fresh_ms'],stale_fresh=summary[-1]['stale_ms']/summary[-1]['fresh_ms'])
(out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
(out/'audit.json').write_text(json.dumps(dict(status='PASS',processes=6,kernel_samples=180,threads=1,all_exact=True),indent=2)+'\n')
print(json.dumps(summary,indent=2))
