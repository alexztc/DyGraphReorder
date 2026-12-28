from pathlib import Path
import sys
import numpy as np
import pandas as pd

root=Path(sys.argv[1])
d=pd.read_csv(root/"raw.csv")
assert len(d)==6912 and not d.duplicated(["graph","step","threads","mode","schedule","kernel"]).any()
gm=lambda a:np.exp(np.log(a).mean())
rows=[]
for (g,t,s),v in d.groupby(["graph","threads","schedule"]):
    x=v.pivot(index=["step","kernel"],columns="mode",values="ms")
    q=x.groupby("kernel").sum()
    c=x.groupby("step").sum()
    m=v.drop_duplicates(["step","mode"]).pivot(index="step",columns="mode",values="setup")
    a=v.drop_duplicates(["step","mode"]).pivot(index="step",columns="mode",values="apply")
    cost=c+a+m
    first,last=cost.iloc[:12].sum(),cost.iloc[12:].sum()
    choice=first[["orig","full"]].idxmin()
    age=c.index%8
    def penalty(mask):
        z=c[mask].sum()
        return z.old/z.full
    rows.append(dict(graph=g,threads=t,schedule=s,**(q.orig/q.full).to_dict(),
                     skew=v[v["mode"]=="full"]["skew"].mean(),base_skew=v[v["mode"]=="orig"]["skew"].mean(),
                     selected=last.orig/last[choice],choice=choice,always=last.orig/last.full,
                     shared_gap=q[["orig","full"]].sum().min()/q[["orig","full"]].min(axis=1).sum(),
                     early=penalty((age>0)&(age<=2)),late=penalty(age>=6),
                     saving=m.full.sum()-m.old.sum(),extra=c.old.sum()-c.full.sum(),
                     query=c.orig.sum()/c.full.sum(),total=cost.orig.sum()/cost.full.sum(),
                     refresh=cost.full.sum()/cost.old.sum()))
r=pd.DataFrame(rows)
r.to_csv(root/"summary.csv",index=False)
for k,z in r.groupby(["threads","schedule"]):
    print(k,z[["skew","base_skew"]].mean().round(2).tolist(),z[["PR","CC","SpMV","query","total","always","selected","shared_gap","early","late","refresh"]].agg(gm).round(3).tolist(),(z.late>z.early).sum(),(z.choice=="full").sum())
print(r[(r.threads==8)&(r.schedule=="edge")].round(3).to_string(index=False))
