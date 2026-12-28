import sys
from pathlib import Path
import numpy as np
import pandas as pd

short,long=map(Path,sys.argv[1:])
rows=[]
for folder,n in [(short,24),(long,120)]:
    for f in folder.glob("*_*.csv"):
        d=pd.read_csv(f)
        assert len(d)==n*5 and d.stamp.nunique()==n and not d.duplicated(["policy","step"]).any()
        d["total"]=d["update"]+d["query"]
        d["inclusive"]=d.total+d.detect
        sums=d.groupby("policy").sum(numeric_only=True)
        row=dict(run=f.stem,graph=d.graph[0],steps=n,seed=d.seed[0],threads=d.threads[0],phase=d.phase[0])
        for k in ["BFS","CC","PR","MIS","Color"]:
            row[k]=sums.loc["original",k]/sums.loc["full",k]
        for k in ["full","frozen","period8","aware"]:
            row[k]=sums.loc["original","total"]/sums.loc[k,"total"]
            row[k+"_inclusive"]=sums.loc["original","inclusive"]/sums.loc[k,"inclusive"]
            for m in ["writes","update"]:
                row[k+"_"+m]=sums.loc[k,m]/sums.loc["full",m]
        rows.append(row)
z=pd.DataFrame(rows)
z.to_csv(long/"summary.csv",index=False)
print(z.groupby("steps").size(),z.steps.sum())
x=z[z.steps==24]
y=z[(z.steps==120)&(z.seed==42)]
for d in [x,x[x.run.isin(y.run)],y]:
    print(len(d),np.exp(np.log(d.iloc[:,6:]).mean()).round(3).to_dict())
print(np.exp(np.log(x.set_index("graph")[["full","aware","period8"]]).groupby(level=0).mean()).round(3))
