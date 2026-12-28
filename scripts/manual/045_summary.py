"""Compare matching graph, execution order and thread count."""
from pathlib import Path
import sys
import pandas as pd
import numpy as np

root=Path(sys.argv[1])
d=pd.concat([pd.read_csv(f) for f in root.glob("*_[0-9]*.csv")])
keys=["graph","seed","threads"]
assert not d.duplicated(keys+["method","step"]).any()
assert len(d)==12*2*2*16*8
assert d.groupby(keys+["method"]).size().eq(16).all()
assert np.allclose(d.total,d.setup+d["query"])
def geo(x):
    return np.exp(np.log(x).mean())

for metric in ["total","query"]:
    t=d.groupby(keys+["method"])[metric].sum().unstack()
    speed=t.rdiv(t.orig,axis=0)
    g=speed.groupby(level=0).agg(geo)
    g.to_csv(root/f"{metric}.csv")
    print(metric,geo(g).round(4).to_dict())
    print("graph wins",(g>1).sum().to_dict())
    print("weighted/degree",geo(g.weighted/g.degree))
    print(speed.groupby(level="threads").agg(geo).round(3).to_string())
