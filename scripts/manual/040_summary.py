"""Temporal holdout and cost breakdown. One round is PR, CC and SpMV."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

root=Path(sys.argv[1])
d=pd.read_csv(root/"raw.csv")
keys=["graph","threads","seed","step","period"]
assert len(d)==15360 and not d.duplicated(keys+["kernel"]).any()
r=d.groupby(keys).agg(query=("ms","sum"),sort=("setup","first"),move=("apply","first")).reset_index()
rows=[]
for (graph,threads,seed),v in r.groupby(keys[:3]):
    x=v.pivot(index="step",columns="period",values=["query","sort","move"])
    age=x.index%16
    def ratio(mask):
        a=x["query"][mask].sum()
        return a[16]/a[1]
    for k in [1,4,16,64]:
        cost=k*x["query"]+x["sort"]+x["move"]
        train=cost.iloc[:16].sum()
        test=cost.iloc[16:].sum()
        # Periods 16 and 32 have identical refresh schedules during training.
        choice=train[[0,1,4,16]].idxmin()
        total=cost.sum()
        probe=cost.iloc[:4]
        keep=probe[0].iloc[[0,3]].sum()
        fresh=probe[1].iloc[[1,2]].sum()
        use=int(fresh<.97*keep)
        paid=keep+fresh+cost[use].iloc[4:].sum()
        rows.append(dict(graph=graph,threads=threads,seed=seed,k=k,choice=choice,
                         probe=total[0]/paid,probe_mode=use,
                         selected=test[0]/test[choice],oracle=test[0]/test[[0,1,4,16]].min(),
                         full_test=test[0]/test[1],full=total[0]/total[1],
                         p4=total[1]/total[4],p16=total[1]/total[16],frozen=total[1]/total[32],
                         move_fraction=x["move"][1].sum()/(x["move"][1]+x["sort"][1]).sum(),
                         early=ratio((age>=1)&(age<=3)),late=ratio(age>=13)))
a=pd.DataFrame(rows)
a.to_csv(root/"holdout.csv",index=False)
def gm(frame):
    return np.exp(np.log(frame).mean())
for k,v in a.groupby("k"):
    print(k,gm(v.probe),gm(v[v.graph!="sx-askubuntu"].probe),v.probe_mode.sum(),
          gm(v[v.graph!="sx-askubuntu"].selected))
print(a[a.k==4].groupby("graph")[["selected","oracle","full_test","p16","early","late"]].agg(gm).round(3))
print(a[a.k==4].groupby("threads")[["selected","full_test","p16","early","late"]].agg(gm).round(3))
