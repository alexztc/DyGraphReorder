"""Aggregate complete runs. Workload frequencies are modeled from median timers."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

roots=list(map(Path,sys.argv[1:]))
names="Core MIS Color BFS BC CC PR TC".split()
mixes={"balanced":dict.fromkeys(names,1),"traversal":{"BFS":4,"BC":1,"CC":3},
       "rank":{"PR":6,"BFS":1,"CC":1},"greedy":{"MIS":4,"Color":4}}
tables=[]
manifest=[]
for root in roots:
    for file in root.glob("*_*.csv"):
        if not file.stem[-1].isdigit(): continue
        d=pd.read_csv(file)
        n=d.step.nunique()
        graph=d.dataset.iloc[0]
        assert not d.duplicated(["step","layout"]).any()
        assert len(d)==n*(5 if graph=="gnu" else 6)
        assert (d[names]>0).all().all()
        manifest.append(dict(run=file.stem,dataset=graph,states=n,updates=0 if graph=="gnu" else n-1,
                             timed=len(d)*24,nodes=d.nodes.max(),edges=d.edges.max()))
        total=d.groupby("layout")[names+["setup","apply"]].sum()
        for label,weights in mixes.items():
            for repeats in (1,4,16):
                kt=sum(total[k]*v for k,v in weights.items())*repeats
                cost=kt+total.setup+total["apply"]
                tables.append(pd.DataFrame(dict(dataset=graph,run=file.stem,workload=label,
                     repeats=repeats,kernel=kt,setup=total.setup,apply=total["apply"],total=cost,
                     speed=cost.orig/cost,compute=kt.orig/kt)).reset_index())
out=roots[-1]/"report"
out.mkdir(exist_ok=True)
m=pd.DataFrame(manifest)
m.to_csv(out/"manifest.csv",index=False)
print(len(m),m.dataset.nunique(),m[["states","updates","timed"]].sum())
data=pd.concat(tables)
data.to_csv(out/"costs.csv",index=False)
data=data[data.dataset!="gnu"]
keys=["workload","repeats","layout"]
configs=np.log(data.set_index(keys+["dataset","run"])[["speed","compute"]]).groupby(level=[0,1,2,3,4]).mean()
means=np.exp(configs.groupby(level=[0,1,2,3]).mean())
means.to_csv(out/"per_dataset.csv")
result=np.exp(np.log(means).groupby(level=[0,1,2]).mean())
result.to_csv(out/"means.csv")
print(result.speed.unstack().round(3))
print(means.loc[("balanced",1)].speed.unstack(0).round(3))
