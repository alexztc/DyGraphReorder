"""Evaluate shared graph orders across kernels and chronological holdouts."""
import importlib
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd

s=importlib.import_module("030_suite")


def orders(ids,deg):
    t=s.clock()
    hub=deg>deg.mean()
    p=np.concatenate([ids[hub],ids[~hub]])
    yield "hub",p,s.clock()-t
    t=s.clock()
    p=np.argsort(-np.floor(np.log2(1.+deg)),kind="stable").astype(np.int32)
    yield "bucket",p,s.clock()-t
    t=s.clock()
    block=256
    padded=np.pad(deg,(0,(-len(ids))%block),constant_values=-1).reshape(-1,block)
    idx=np.argsort(-padded,axis=1,kind="stable")
    p=(idx+np.arange(len(padded))[:,None]*block).ravel()[:len(ids)].astype(np.int32)
    yield "block",p,s.clock()-t


def summarize(files,root,label):
    tables=[]
    hold=[]
    bounds=[]
    for path in files:
        d=pd.read_csv(path)
        ds=d.dataset.iloc[0]
        if ds=="gnu": continue
        total=d.groupby("layout")[s.names].sum()
        shared=total.sum(axis=1)
        ideal=total.min(axis=0).sum()
        bounds.append(dict(dataset=ds,run=path.stem,shared=shared.idxmin(),
                           shared_speed=shared.orig/shared.min(),ideal_speed=shared.orig/ideal,
                           gap=shared.min()/ideal,**total.idxmin().to_dict()))
        ratios=total.rdiv(total.loc["orig"],axis=1)
        tables.append(ratios.assign(dataset=ds,run=path.stem).reset_index())
        cut=d.step.nunique()//2
        if not cut:
            continue
        for uses in (1,4,16):
            costs=[]
            for part in (d[d.step<cut],d[d.step>=cut]):
                z=part.groupby("layout")[s.names+["setup","apply"]].sum()
                costs.append(z[s.names].sum(axis=1)*uses+z.setup+z["apply"])
            train,test=costs
            chosen=train.idxmin()
            hold.append(dict(dataset=ds,run=path.stem,uses=uses,choice=chosen,
                             selected=test.orig/test[chosen],best=test.orig/test.min(),
                             degree=test.orig/test.degree))
    ratios=pd.concat(tables)
    pd.DataFrame(bounds).to_csv(root/f"{label}_bounds.csv",index=False)
    ratios.to_csv(root/f"{label}_raw.csv",index=False)
    logs=np.log(ratios.set_index(["dataset","layout","run"])[s.names])
    by_graph=logs.groupby(level=[0,1,2]).mean().groupby(level=[0,1]).mean()
    means=np.exp(by_graph.groupby(level=1).mean())
    means["equal_kernel"]=np.exp(np.log(means).mean(axis=1))
    means.to_csv(root/f"{label}_kernels.csv")
    print(label,means.round(3).to_string(),flush=True)
    h=pd.DataFrame(hold)
    h.to_csv(root/f"{label}_selection.csv",index=False)
    x=np.log(h.set_index(["uses","dataset","run"])[["selected","best","degree"]])
    print(np.exp(x.groupby(level=[0,1,2]).mean().groupby(level=[0,1]).mean().groupby(level=0).mean()).round(3),flush=True)


if __name__=="__main__":
    root=Path(tempfile.mkdtemp(prefix="032_layouts_",dir=s.s.ROOT/"logs"))
    print(root,flush=True)
    previous=[p for r in ("030_suite_t1th4065","030_suite_4uraevod")
              for p in (root.parent/r).glob("*_[0-9]*.csv")]
    summarize(previous,root,"previous")
    run=s.compile_lib(root)
    for name in ["email","CollegeMsg","bitcoinotc","as-733","as-caida","mathoverflow",
                 "reddit","sx-askubuntu","sx-superuser","linux"]:
        s.bench(run,root,name,8,0,73,float("inf"),extra=orders)
    summarize(list(root.glob("*_73_8.csv")),root,"new")
