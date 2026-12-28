"""Hold out entire application families. Use only prior bins to predict degradation."""
import sys
import tempfile
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

main,aux=map(Path,sys.argv[1:])
out=Path(tempfile.mkdtemp(prefix="042_generalize_",dir=main.parent))
print(out,flush=True)
families={
    "AS":["as-733","as-caida"],
    "trust":["bitcoinotc","bitcoinalpha"],
    "contact":["email","CollegeMsg","contacts-prox-high-school-2013-attr"],
    "QA":["mathoverflow","sx-askubuntu","sx-superuser"],
    "discussion":["reddit","linux"],
}
def holdout(train,test,target,cols):
    score=np.full(len(test),np.nan)
    latency=score.copy()
    for graphs in families.values():
        sub=train[~train.graph.isin(graphs)]
        model=ExtraTreesRegressor(n_estimators=32,max_depth=9,min_samples_leaf=10,random_state=41)
        model.fit(sub[cols].to_numpy(),sub[target])
        idx=test.graph.isin(graphs)
        values=test.loc[idx,cols].to_numpy()
        score[idx]=model.predict(values)
        if target=="benefit":
            for j,row in zip(np.flatnonzero(idx),values):
                times=[]
                for _ in range(7):
                    t=time.perf_counter()
                    model.predict(row[None,:])
                    times.append(1000*(time.perf_counter()-t))
                latency[j]=np.median(times)
    assert np.isfinite(score).all()
    return score,latency

train=pd.read_csv(main/"report/m2_4.csv")
test=pd.read_csv(main/"report/transfer.csv")
assert len(test)==132
size=["threads","nodes","edges"]
context=size+["mean","cv","isolated","hub","span","near","rough"]
for label,cols in [("size",size),("structure",context)]:
    y,cost=holdout(train,test,"benefit",cols)
    if label=="structure":
        cost+=test.graph_ms
    test["family_"+label]=test.base/(np.where(y>0,test.degree,test.base)+cost)
test.to_csv(out/"m2.csv",index=False)
cols=["always","size","structure","family_size","family_structure","ideal"]
g=np.exp(np.log(test[cols]).groupby(test.graph).mean())
print(g.round(3).to_string(),flush=True)
print("macro",np.exp(np.log(g).mean()).round(4).to_dict(),flush=True)

timings=[]
keys=["run","threads","bin"]
for f in sorted(main.glob("*.csv")):
    d=pd.read_csv(f)
    d=d[d["mode"]=="stale"].copy()
    d["run"]=f.stem
    d["bin"]=d.step//4
    d["time"]=d.PR+d.CC+d.SpMV
    d["since_start"]=np.log(d.time/d.groupby(["threads",d.step//32]).time.transform("first"))
    timings.append(d[d.age>0].groupby(keys).since_start.median())
b=pd.read_csv(main/"report/m3.csv").join(pd.concat(timings),on=keys,validate="one_to_one")
b=b.sort_values(keys)
b["next"]=b.groupby(["run","threads",b.bin//8]).ratio.shift(-1)
b=b.dropna(subset=["next"]).reset_index(drop=True)
assert len(b)==26910
drift=context+["age","delta","changed","disorder","old_span"]
b["paired"]=b.ratio
b["observed"]=b.since_start
for label,features in [("context",context+["age"]),("drift",drift),
                       ("timing",context+["age","since_start"]),("both",drift+["since_start"])]:
    b[label]=holdout(b,b,"next",features)[0]
rows=[]
for label in ["paired","observed","context","timing","drift","both"]:
    high=b.next>np.log(1.10)
    alert=b[label]>np.log(1.10)
    errors=(b.next-b[label]).abs().groupby(b.graph).mean()
    rows.append(dict(model=label,mae=errors.mean(),precision=high[alert].mean(),
                     recall=alert[high].mean(),graphs_better_than_paired=int(
                         (errors<(b.next-b.paired).abs().groupby(b.graph).mean()).sum())))
summary=pd.DataFrame(rows)
print(summary.round(4).to_string(index=False))
summary.to_csv(out/"m3.csv",index=False)
b.to_csv(out/"predictions.csv",index=False)
