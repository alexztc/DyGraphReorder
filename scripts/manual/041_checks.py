"""Graph-balanced diagnostics for 041. Use independent execution orders for transfer."""
import sys
from pathlib import Path
import pandas as pd
import numpy as np

main,aux=map(Path,sys.argv[1:])
out=main/"report"
def mean(d,cols):
    return np.exp(np.log(d[cols]).groupby(d.graph).mean().mean()).round(4)

m=pd.read_csv(out/"m2_4.csv")
for t,g in m.groupby("threads"):
    print(t,mean(g,["always","size","structure","ideal"]).to_dict(),(g.always>1).sum())
b=pd.read_csv(out/"m3.csv")
b["zero_error"]=b.ratio.abs()
errors=["zero_error","age_only_error","context_error","drift_error"]
print(b.groupby("graph")[errors].mean().mean())
print("M3 win count", (b.groupby("graph").drift_error.mean()<b.groupby("graph").zero_error.mean()).sum())
rows=[]
for path in sorted(aux.glob("*.csv")):
    d=pd.read_csv(path)
    assert not d.duplicated(["step","threads","mode"]).any()
    assert len(d)==12*d.step.nunique()
    d["kernel"]=d.PR+d.CC+d.SpMV
    d["maintenance"]=d.refresh*d.sort_ms+d.apply_ms+d.detect
    for t,g in d.groupby("threads"):
        z=g.groupby("mode")[["kernel","maintenance","refresh","detect"]].sum()
        for k in [1,4,16]:
            cost=z.maintenance+z.kernel*k
            rows.append(dict(run=path.stem,graph=d.graph[0],threads=t,seed=d.seed[0],k=k,
                             window=d.window[0],steps=d.step.nunique(),refresh=z.refresh.delta,
                             vs_orig=cost.original/cost.delta,vs_full=cost.full/cost.delta,
                             vs_four=cost.four/cost.delta,vs_sixteen=cost.sixteen/cost.delta,
                             vs_stale=cost.stale/cost.delta,detect=z.detect.delta,
                             vs_four_free=cost.four/(cost.delta-z.detect.delta)))
r=pd.DataFrame(rows)
r.to_csv(out/"trigger.csv",index=False)
print(len(r)//6,r.steps.sum()//6,r.refresh.sum()/r.steps.sum())
cols=list(r.filter(regex="^vs").columns)
for k,g in r.groupby("k"):
    print(k,mean(g,cols).to_dict())
print(r[r.k==4].groupby("graph")[["vs_full","vs_four","vs_orig"]].agg(lambda x:np.exp(np.log(x).mean())).round(3))
for t,g in r[r.k==4].groupby("threads"):
    print(t,mean(g,cols).to_dict())
