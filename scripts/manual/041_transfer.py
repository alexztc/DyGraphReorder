"""Charge one initial decision on the independent 128-state experiment."""
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

out=Path(sys.argv[1])/"report"
train=pd.read_csv(out/"m2_4.csv")
records=[]
for f in Path(sys.argv[2]).glob("*.csv"):
    x=pd.read_csv(f)
    x["cost"]=4*(x.PR+x.CC+x.SpMV)+x.apply_ms+x.refresh*x.sort_ms
    for t,d in x.groupby("threads"):
        costs=d.groupby("mode").cost.sum()
        records.append(dict(d.iloc[0].to_dict(),base=costs.original,degree=costs.full))
test=pd.DataFrame(records)
assert len(test)==132
for label,cols in [("size",["threads","nodes","edges"]),
                   ("structure",["threads","nodes","edges","mean","cv","isolated","hub","span","near","rough"])]:
    for g in test.graph.unique():
        sub=train[train.graph!=g]
        model=ExtraTreesRegressor(n_estimators=32,min_samples_leaf=10,max_depth=9,random_state=41)
        model.fit(sub[cols].to_numpy(),sub.benefit)
        for i in test.index[test.graph==g]:
            row=test.loc[[i],cols].to_numpy()
            times=[]
            for _ in range(7):
                t=time.perf_counter()
                pred=model.predict(row)[0]
                times.append(1e3*(time.perf_counter()-t))
            ms=np.median(times)
            test.loc[i,label+"_ms"]=ms
            cost=test.loc[i,"degree" if pred>0 else "base"]+ms
            if label=="structure":
                cost+=test.loc[i,"graph_ms"]
            test.loc[i,label]=test.loc[i,"base"]/cost
test["always"]=test.base/test.degree
test["ideal"]=test.always.clip(lower=1)
test.to_csv(out/"transfer.csv",index=False)
for d in [test,test[test.graph!="sx-askubuntu"]]:
    print(np.exp(np.log(d[["always","size","structure","ideal"]]).groupby(d.graph).mean().mean()))
print(test[["size_ms","structure_ms"]].median())
print(np.exp(np.log(test[["size","structure"]]).groupby(test.graph).mean()).round(3))
