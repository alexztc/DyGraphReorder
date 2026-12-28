"""Causal replay of paid layout trials on experiment 030 timings."""
from pathlib import Path
import tempfile
import numpy as np
import pandas as pd

logs = Path(__file__).resolve().parents[2] / "logs"
out = Path(tempfile.mkdtemp(prefix="034_probe_", dir=logs))
print(out)
mixes = dict(all="Core MIS Color BFS BC CC PR TC", rank="PR PR PR PR PR PR BFS CC",
             traversal="BFS BFS BFS BFS BC CC CC CC", greedy="MIS Color "*4)


def replay(cost, period):
    total = 0.
    for start in range(0, len(cost), period):
        block = cost[start:start+period]
        if len(block) < 5:
            total += block[:,0].sum()
            continue
        # ABBA balances a linear trend during the probe.
        original = block[0,0] + block[3,0]
        degree = block[1,1] + block[2,1]
        chosen = int(degree < .97 * original)
        total += original + degree + block[4:,chosen].sum()
    return total


assert replay(np.tile([2.,1.], (10,1)), 32) == 12
assert replay(np.tile([1.,2.], (10,1)), 32) == 12
records = []
for root in logs.glob("030_suite_*"):
    for f in root.glob("*_[0-9]*.csv"):
        d = pd.read_csv(f)
        graph = d.dataset.iloc[0]
        if graph == "gnu" or d.step.nunique() < 5:
            continue
        for mix,keys in mixes.items():
            query = d[keys.split()].sum(axis=1)
            for k in (1,4,16):
                cost = d.assign(ms=query*k+d.setup+d["apply"]).pivot(
                    index="step", columns="layout", values="ms")[["orig","degree"]].to_numpy()
                assert np.all(cost>0)
                orig,degree = cost.sum(axis=0)
                records.append(dict(graph=graph,run=f.stem,batch=root.name,mix=mix,k=k,
                                    degree=orig/degree,once=orig/replay(cost,len(cost)),
                                    periodic=orig/replay(cost,32),best=orig/min(orig,degree)))
d = pd.DataFrame(records)
d.to_csv(out/"runs.csv",index=False)
print(d.graph.nunique(),d.run.nunique(),len(d)//12)
x = np.log(d.set_index(["mix","k","graph","run"])[["degree","once","periodic","best"]])
x = x.groupby(level=[0,1,2,3]).mean().groupby(level=[0,1,2]).mean()
np.exp(x).to_csv(out/"graphs.csv")
result = np.exp(x.groupby(level=[0,1]).mean())
result["once_wins"] = (x.once>0).groupby(level=[0,1]).sum()
result.to_csv(out/"summary.csv")
print(result.round(3))
