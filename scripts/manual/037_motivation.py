"""Separate between-graph variation, phase selection and maintenance in 036."""
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

logs=Path(__file__).resolve().parents[2]/"logs"
out=Path(tempfile.mkdtemp(prefix="037_motivation_",dir=logs))
print(out)
records=[]
phases=[]
for folder,n in [("036_cpu_9fehexyk",24),("036_cpu_diidtns2",120)]:
    for path in sorted((logs/folder).glob("*_*.csv")):
        d=pd.read_csv(path)
        assert len(d)==5*n and not d.duplicated(["policy","step"]).any()
        d["cost"]=d["update"]+d["query"]
        d["stage"]=d.step//d.phase
        assert d.groupby("stage").mix.nunique().max()==1
        meta=dict(run=path.stem,n=n,graph=d.graph[0],threads=d.threads[0],
                  phase=d.phase[0],seed=d.seed[0])
        t=d.groupby("policy")[["update","query","cost"]].sum()
        p=d.pivot_table(index=["stage","mix"],columns="policy",values="cost",aggfunc="sum")
        stages=p[["original","full"]]
        b=t.cost.original
        static=stages.sum().min()
        by_mix=stages.groupby(level="mix").sum().min(axis=1).sum()
        dynamic=stages.min(axis=1).sum()
        assert dynamic<=by_mix+1e-7 and by_mix<=static+1e-7
        records.append(dict(**meta,base=b,full=t.cost.full,period=t.cost.period8,
                            static=static,mix_choice=by_mix,stage_choice=dynamic,
                            query_speed=t["query"].original/t["query"].full,
                            refresh_savings=t["update"].full-t["update"].period8,
                            stale_penalty=t["query"].period8-t["query"].full))
        phases.append(stages.reset_index().assign(**meta))
r=pd.DataFrame(records)
p=pd.concat(phases,ignore_index=True)
assert len(r)==435
r.to_csv(out/"runs.csv",index=False)
p.to_csv(out/"phases.csv",index=False)
gm=lambda v:np.exp(np.log(v).mean())
x=r[r.n==24].copy()
assert len(x)==336
for name,v in dict(full=x.base/x.full,query=x.query_speed,static=x.base/x.static,
                   mix_gain=x.static/x.mix_choice,phase_gain=x.static/x.stage_choice).items():
    x[name+"_ratio"]=v
cols=[k for k in x if k.endswith("_ratio")]
print(x.groupby("graph")[cols].agg(gm).round(4).to_string())
print("overall",x[cols].agg(gm).round(4).to_dict())
print("threads",x[x.phase==6].groupby("threads")[cols].agg(gm).round(4).to_string())
print("phase >5%",(x.phase_gain_ratio>1.05).sum())
print("pooled",x.base.sum()/x.full.sum())
# Train on all even seeds, evaluate the opposite starting workload.
q=p[p.n==24].copy()
keys=["graph","phase","threads"]
train=q[q.seed%2==0]
test=q[q.seed%2==1].copy()
for key,group in [("fixed",keys),("switch",keys+["mix"])]:
    traincost=train.groupby(group)[["original","full"]].sum()
    decision=(traincost.full<traincost.original).rename("use_degree")
    flag=test.join(decision,on=group).use_degree
    assert flag.notna().all()
    test[key]=np.where(flag,test.full,test.original)
u=test.groupby("run")[["original","full","fixed","switch"]].sum()
assert len(u)==168
u.to_csv(out/"holdout.csv")
print("holdout",gm(u.original/u.fixed),gm(u.original/u.switch),gm(u.fixed/u.switch))
y=r[r.seed==42]
assert y.groupby("run").size().eq(2).all()
for n,g in y.groupby("n"):
    assert np.allclose(g.full-g.period,g.refresh_savings-g.stale_penalty)
    print(n,len(g),g.refresh_savings.sum(),g.stale_penalty.sum(),(g.full>g.period).sum(),gm(g.full/g.period))
    if n==120:
        print(g.groupby("graph")[["refresh_savings","stale_penalty"]].sum().round(1))
