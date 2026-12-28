"""Matched thresholds and feature ablations on complete graph holdouts."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

out,control,sweep=map(Path,sys.argv[1:])
out=out/"report"
tables=[]
for threshold,folder in [(.01,sweep/"0.01"),(.05,control),(.20,sweep/"0.2")]:
    for file in sorted(folder.glob("*_113.csv")):
        d=pd.read_csv(file)
        assert len(d)==12*d.step.nunique()
        d["ms"]=4*(d.PR+d.CC+d.SpMV)+d.apply_ms+d.detect+d.refresh*d.sort_ms
        for nt,z in d.groupby("threads"):
            t=z.groupby("mode").ms.sum()
            tables.append(dict(run=file.stem,graph=z.graph.iloc[0],threads=nt,threshold=threshold,
                               steps=z.step.nunique(),refresh=z[z["mode"]=="delta"].refresh.sum(),
                               full=t.full/t.delta,four=t.four/t.delta,sixteen=t.sixteen/t.delta))
q=pd.DataFrame(tables)
assert q.groupby(["run","threads"]).size().eq(3).all()
q.to_csv(out/"threshold.csv",index=False)
for threshold,g in q.groupby("threshold"):
    print(threshold,len(g),g.refresh.sum()/g.steps.sum(),
          np.exp(np.log(g[["full","four","sixteen"]]).groupby(g.graph).mean().mean()).round(4).to_dict())

b=pd.read_csv(out/"m3.csv")
context=["threads","age","nodes","edges","mean","cv","isolated","hub","span","near","rough"]
for label,features in [("degree",["delta","changed","disorder"]),("span",["old_span"]),
                       ("edges",["churn"]),("no_diff",["delta","changed","disorder","old_span"])]:
    for graph in b.graph.unique():
        test=b.graph==graph
        model=ExtraTreesRegressor(n_estimators=32,min_samples_leaf=10,max_depth=9,random_state=41)
        cols=context+features
        model.fit(b.loc[~test,cols],b.loc[~test,"ratio"])
        b.loc[test,label+"_error"]=abs(model.predict(b.loc[test,cols])-b.loc[test,"ratio"])
b["zero_error"]=abs(b.ratio)
e=b.groupby("graph")[list(b.filter(regex="_error$").columns)].mean()
e.to_csv(out/"ablation.csv")
print(e.mean())
print("age comparison",e[e.drift_error<e.context_error].index.tolist())
