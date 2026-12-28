"""Sensitivity to kernel mix and reuse, using measured experiment 032 medians."""
import argparse
import itertools
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

K = "Core MIS Color BFS BC CC PR TC".split()
groups = [g for n in range(1,9) for g in itertools.combinations(K,n)]
mask = np.array([[k in g for k in K] for g in groups],float)


def evaluate(path):
    d = pd.read_csv(path)
    assert len(d)==72 and not d.duplicated(["step","layout"]).any()
    assert (d[K]>0).all().all()
    ds=d.dataset.iloc[0]
    layouts=sorted(d.layout.unique())
    origin=layouts.index("orig")
    degree=layouts.index("degree")
    def sums(frame):
        table=frame.groupby("layout")[K+["setup","apply"]].sum().loc[layouts]
        return table[K].to_numpy(),table[["setup","apply"]].sum(axis=1).to_numpy()
    train,a=sums(d[d.step<4])
    test,b=sums(d[d.step>=4])
    total=train+test
    costs=mask@total.T
    perfect=mask@total.min(axis=0)
    shared=costs.min(axis=1)
    assert (shared+1e-8>=perfect).all()
    results=[]
    for weight in ("calls","time"):
        # Preserve the original training budget of every subset.
        w=mask.copy()
        if weight=="time":
            w*=((mask@train[origin])/mask.sum(axis=1))[:,None]/train[origin]
        for repeats in (1,4,16):
            past=repeats*(w@train.T)+a
            future=repeats*(w@test.T)+b
            choice=past.argmin(axis=1)
            chosen=future[np.arange(len(groups)),choice]
            base=future[:,origin]
            results.append(pd.DataFrame(dict(dataset=ds,weight=weight,reuses=repeats,
                kernels=["+".join(g) for g in groups],size=mask.sum(axis=1).astype(int),
                decision=np.array(layouts)[choice],selected=base/chosen,
                degree=base/future[:,degree],best=base/future.min(axis=1),
                gap=(w@total.T).min(axis=1)/(w@total.min(axis=0)),
                degree_compute=(w@total[origin])/(w@total[degree]))))
    return pd.concat(results),pd.Series(total[origin]/total[origin].sum(),index=K,name=ds)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    source=parser.parse_args().source
    root=Path(tempfile.mkdtemp(prefix="033_mix_",dir=source.parent))
    print(root)
    tables,shares=zip(*(evaluate(f) for f in sorted(source.glob("*_73_8.csv"))))
    assert len(tables)==10
    shares=pd.concat(shares,axis=1).T
    shares.to_csv(root/"shares.csv")
    print("mean share",shares.mean().round(3).to_dict())
    d=pd.concat(tables,ignore_index=True)
    assert len(d)==15300 and (d.selected<=d.best+1e-10).all()
    d.to_csv(root/"mixes.csv",index=False)
    d["family"]=np.select([d["size"]==8,d["size"]==1,d["size"]>=5],
                          ["all","single","five_to_seven"],default="two_to_four")
    keys=["weight","reuses","family"]
    stats=np.exp(np.log(d.set_index(keys)[["selected","degree","best","gap","degree_compute"]])
                 .groupby(level=[0,1,2]).mean())
    stats["loss_gt5"]=(d.selected<0.95).groupby([d[k] for k in keys]).mean()
    stats.to_csv(root/"summary.csv")
    print(stats.loc[(slice(None),[1,4],["all","five_to_seven"]),:].round(3).to_string())
    main=d[(d.weight=="calls") & (d.reuses==4)]
    print(main[main["size"]>=5].decision.value_counts())
    print(main.nlargest(3,"gap")[["dataset","kernels","gap"]])
