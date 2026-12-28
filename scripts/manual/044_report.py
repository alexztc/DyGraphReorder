"""Audit paired online runs and aggregate generic CPU counter ratios."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

perf,online=map(Path,sys.argv[1:])
out=online/"report"
out.mkdir(exist_ok=True)
pm=pd.concat([pd.read_csv(f) for f in sorted(perf.glob("*.csv"))])
assert len(pm)==13824 and (pm[["ms","cycles","instructions","refs","misses"]]>0).all().all()
key=["graph","nt","rule","kernel"]
assert not pm.duplicated(key+["seed","stamp","layout"]).any()
x=pm.groupby(key+["layout"])[["ms","skew","cycles","instructions","misses","refs"]].sum()
base=x.xs("orig",level="layout")
degree=x.xs("degree",level="layout")
effect=degree/base
effect["speed"]=1/effect.ms
effect["mpki"]=effect.misses/effect.instructions
effect.to_csv(out/"counters.csv")
print(np.exp(np.log(effect).groupby(["nt","rule"]).mean()).round(3).to_string())
print("8-edge",np.exp(np.log(effect.xs((8,"edge"),level=("nt","rule"))).groupby("kernel").mean()).round(3))

rows=[]
for path in sorted(online.glob("*.csv")):
    d=pd.read_csv(path)
    n=d.step.nunique()
    assert len(d)==16*n and not d.duplicated(["threads","step","policy"]).any()
    assert (d.total>=d["query"]).all() and (d["query"]>0).all()
    for nt,v in d.groupby("threads"):
        for name,z in v.groupby("policy"):
            step=z.step.to_numpy()
            active=z.active.to_numpy()
            refresh=z.refresh.to_numpy()
            assert np.array_equal(step,np.arange(n))
            if name in ("combined","probe"):
                assert np.array_equal(active[:8],[0,1,1,0]*2)
                assert np.array_equal(active[:8],refresh[:8]) and len(set(active[8:]))==1
            if name in ("combined","feedback"):
                h=[]
                for i,elapsed in enumerate(z["query"]):
                    if name=="combined" and i<8:
                        if active[i]: h=[elapsed]
                        continue
                    if not active[i]: continue
                    flag=not h or len(h)>=32 or (len(h)>=4 and min(h[-2:])>1.1*sum(h[:2])/2)
                    assert refresh[i]==flag,(path,nt,name,i,elapsed,h)
                    if flag: h=[]
                    h.append(elapsed)
            if name.startswith("period"):
                assert np.array_equal(refresh,step%int(name[6:])==0)
            if name in ("original","full","size"):
                assert np.array_equal(active,refresh) and len(set(active))==1
        times=v.groupby("policy").total.sum()
        decision=v[v.step==8].set_index("policy")
        freq=v.groupby("policy").refresh.mean()
        rows.append(dict(graph=d.graph.iloc[0],window=d.window.iloc[0],seed=d.seed.iloc[0],
                         requested=d.requested.iloc[0],n=n,threads=nt,
                         **(times.original/times).to_dict(),fraction=freq.feedback,
                         agree=decision.active.probe==decision.active.combined,
                         picked=decision.active["size"],base_ms=times.original))
r=pd.DataFrame(rows)
r.to_csv(out/"runs.csv",index=False)
print("sequences, visits, calls",len(r)//2,r.n.sum()//2,r.n.sum()*8*12)
print(r.groupby(["requested","seed"]).size())
cols=["full","period4","period16","feedback","size","probe","combined"]
def aggregate(d):
    return np.exp(np.log(d[cols]).groupby(d.graph).mean())

core=r[r.requested<=256]
g=aggregate(core)
g.to_csv(out/"graphs.csv")
print(g.round(3).to_string())
for label,d in [("complete",core),("4",core[core.threads==4]),("8",core[core.threads==8]),
                ("no AskUbuntu",core[core.graph!="sx-askubuntu"]),("all",r)]:
    gm=aggregate(d)
    print(label,np.exp(np.log(gm).mean()).round(4).to_dict(),d.fraction.mean(),d.agree.mean())
print("wins",(g>1).sum().to_dict())
print("feedback vs full",(g.feedback>g.full).sum())
