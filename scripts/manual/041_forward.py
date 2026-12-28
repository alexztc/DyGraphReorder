"""Next-bin validation within a refresh interval, plus thread-only controls."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

folder=Path(sys.argv[1])/"report"
m=pd.read_csv(folder/"m2_4.csv")
def predict(d,feat,target):
    scores=np.zeros(len(d))
    for g in d.graph.unique():
        test=d.graph==g
        model=ExtraTreesRegressor(n_estimators=32,min_samples_leaf=10,max_depth=9,random_state=41)
        model.fit(d.loc[~test,feat],d.loc[~test,target])
        scores[test]=model.predict(d.loc[test,feat])
    return scores

m["thread_only"]=np.where(predict(m,["threads"],"benefit")>0,m.always,1.)
for subset in [m,m[m.threads>1],m[(m.threads>1)&(m.graph!="sx-askubuntu")]]:
    print(np.exp(np.log(subset[["always","thread_only","size","structure","ideal"]]).groupby(subset.graph).mean().mean()).round(4).to_dict())

b=pd.read_csv(folder/"m3.csv").sort_values(["run","threads","bin"])
b["cycle"]=b.bin//8
keys=["run","threads","cycle"]
b["next"]=b.groupby(keys).ratio.shift(-1)
b=b.dropna(subset=["next"]).reset_index(drop=True)
features=["threads","age","nodes","edges","mean","cv","isolated","hub","span","near","rough"]
models={"age":["threads","age"],"context":features,"degrees":features+["delta","changed","disorder"],
        "sample":features+["delta","changed","disorder","old_span"]}
rows=[]
for name,cols in models.items():
    b[name+"_pred"]=predict(b,cols,"next")
    pred=b[name+"_pred"]
    center=lambda y:y-y.groupby([b[k] for k in keys]).transform("mean")
    mae=lambda y:y.abs().groupby(b.graph).mean().mean()
    high=b.next>np.log(1.1)
    flagged=pred>np.log(1.1)
    rows.append(dict(model=name,mae=mae(b.next-pred),centered=mae(center(b.next-pred)),
                     zero_centered=mae(center(b.next)),precision=high[flagged].mean(),
                     recall=flagged[high].mean(),prevalence=high.mean()))
print(len(b))
t=pd.DataFrame(rows)
print(t.round(4).to_string(index=False))
t.to_csv(folder/"forward.csv",index=False)
