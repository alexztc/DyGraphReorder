"""Leave whole graphs out. Pool dates into sequences for M2 and 4-state bins for M3."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error

root=Path(sys.argv[1])
out=root/"report"
out.mkdir(exist_ok=True)
data=[]
for f in sorted(root.glob("*.csv")):
    x=pd.read_csv(f)
    x["run"]=f.stem
    assert len(x)==9*x.step.nunique() and not x.duplicated(["step","threads","mode"]).any()
    data.append(x)
d=pd.concat(data,ignore_index=True)
print(len(data),len(d)//9,d.graph.nunique(),len(d)*15)
keys=["graph","run","threads","step"]
d["query"]=d.PR+d.CC+d.SpMV
z=d.pivot(index=keys,columns="mode",values="query")
f=d[d["mode"]=="full"].set_index(keys).join(z).reset_index()
assert len(f)==len(z) and f.notna().all().all()
f["overhead"]=f.apply_ms+f.sort_ms
f["ratio"]=np.log(f.stale/f.full)
f["bin"]=f.step//4
graph=["nodes","edges","mean","cv","isolated","hub","span","near","rough"]
change=["delta","changed","disorder","old_span","churn"]
g=f.groupby(keys[:3])
m=g[graph+["graph_ms"]].first().join(g[["original","full","overhead"]].sum()).reset_index()
b=f[f.age>0].groupby(keys[:3]+["bin"])[["ratio","age","window"]+graph+change].median().reset_index()


def predict(d,features,target):
    y=np.zeros(len(d))
    for graph_name in d.graph.unique():
        test=d.graph==graph_name
        model=ExtraTreesRegressor(n_estimators=32,min_samples_leaf=10,max_depth=9,random_state=41)
        model.fit(d.loc[~test,features],d.loc[~test,target])
        y[test]=model.predict(d.loc[test,features])
    return y


def geo(d,cols):
    return np.exp(np.log(d[cols]).groupby(d.graph).mean().mean()).round(4)


for k in (1,4,16):
    orig=m.original*k
    full=m.full*k+m.overhead
    m["benefit"]=np.log(orig/full)
    m["always"]=orig/full
    m["ideal"]=orig/np.minimum(full,orig)
    for name,feat in [("size",["threads","nodes","edges"]),("structure",["threads"]+graph)]:
        m[name+"_score"]=predict(m,feat,"benefit")
        m[name]=orig/(np.where(m[name+"_score"]>0,full,orig)+(m.graph_ms if name=="structure" else 0))
    cols=["always","size","structure","ideal"]
    print(k,geo(m,cols).to_dict(),geo(m[m.graph!="sx-askubuntu"],cols).to_dict(),
          (m.always>1).sum(),(m.structure_score>0).sum(),len(m))
    m.to_csv(out/f"m2_{k}.csv",index=False)
    if k==4:
        print("M2 rank correlations",m[graph+["threads","benefit"]].corr(method="spearman").benefit.round(2).to_dict())
        print(m.groupby("graph")[cols].agg(lambda x:np.exp(np.log(x).mean())).round(3))
for name,feat in [("age_only",["age","threads"]),("context",["age","threads"]+graph),
                  ("drift",["age","threads"]+graph+change)]:
    b[name]=predict(b,feat,"ratio")
    b[name+"_error"]=abs(b[name]-b.ratio)
    print(name,"macro MAE",b.groupby("graph")[name+"_error"].mean().mean())
b.to_csv(out/"m3.csv",index=False)
print("within-run correlation",b.groupby(keys[:3])[change+["age","ratio"]].corr(method="spearman").xs("ratio",level=-1).groupby(level=0).mean().mean().round(3).to_dict())
print("cost median",f[["sort_ms","apply_ms","graph_ms","drift_ms","diff_ms"]].median().round(4).to_dict())
for age in [1,25]:
    v=f[f.age.between(age,age+6)]
    print(age,np.exp(v.groupby("graph").ratio.mean()).round(3).to_dict())
