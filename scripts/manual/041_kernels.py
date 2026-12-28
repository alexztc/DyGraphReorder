"""Compute per-kernel and graph-level uncertainty of measured gains."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

root=Path(sys.argv[1])
out=root/"report"
rows=[]
for f in sorted(root.glob("*.csv")):
    d=pd.read_csv(f)
    for t,g in d.groupby("threads"):
        sums=g.groupby("mode")[["PR","CC","SpMV"]].sum()
        gain=sums.loc["original"]/sums.loc["full"]
        penalty=sums.loc["stale"]/sums.loc["full"]
        rows.append(dict(graph=d.graph[0],threads=t,run=f.stem,**gain.to_dict(),
                         **penalty.add_suffix("_penalty").to_dict()))
k=pd.DataFrame(rows)
k.to_csv(out/"kernels.csv",index=False)
print(np.exp(np.log(k.set_index(["threads","graph","run"])).groupby(level=[0,1]).mean().groupby(level=0).mean()).round(3))
r=pd.read_csv(out/"transfer.csv")
g=np.log(r[["always","size","structure","ideal"]]).groupby(r.graph).mean()
draws=np.random.default_rng(41).integers(len(g),size=(10000,len(g)))
print("conditional graph resampling, predictions fixed")
for name in g:
    v=g[name].to_numpy()
    print(name,np.exp(np.quantile(v[draws].mean(axis=1),[.025,.975])))
print("increment over size",np.exp(np.quantile((g.structure-g["size"]).to_numpy()[draws].mean(axis=1),[.025,.975])))
