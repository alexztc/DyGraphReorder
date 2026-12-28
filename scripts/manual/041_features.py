"""Paired CPU snapshots for graph-level and temporal prediction."""
import argparse
import ctypes as c
import importlib
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

s=importlib.import_module("030_suite")
clock=time.perf_counter


def build(root):
    lib=root/"cpu.so"
    subprocess.run(["g++","-O3","-std=c++17","-fopenmp","-fPIC","-shared",
                    Path(__file__).with_name("040_refresh.cpp"),"-o",lib],check=True)
    api=c.CDLL(str(lib))
    ptr=np.ctypeslib.ndpointer(np.int32,1,flags="C_CONTIGUOUS")
    for fn,ints,arrays in [(api.order,1,3),(api.relocate,2,6),(api.measure,3,4)]:
        fn.argtypes=[c.c_int]*ints+[ptr]*arrays
        fn.restype=c.c_double
    api.measure.argtypes += [np.ctypeslib.ndpointer(np.float64,1,flags="C_CONTIGUOUS")]
    return api


def stream(graph,w,n):
    if graph.startswith("as-"):
        size=733 if graph=="as-733" else 122
        select=set(np.linspace(0,size-1,min(n,size),dtype=int))
        for j,item in enumerate(s.snapshots(graph,n,w)):
            if j in select:
                yield item
    else:
        yield from s.snapshots(graph,n,w)


def bench(api,root,graph,w,n,seed,threads,deadline,trigger=False,threshold=.05):
    records=[]
    rng=np.random.default_rng(seed)
    for step,(stamp,a) in enumerate(stream(graph,w,n)):
        if time.time()>=deadline:
            return False
        a=a.maximum(a.T)
        a.setdiag(0)
        a.eliminate_zeros()
        a.sort_indices()
        a.data.fill(1)
        ids=np.arange(a.shape[0],dtype=np.int32)
        size=len(ids)
        t=clock()
        d=np.diff(a.indptr)
        sample=np.linspace(0,a.nnz-1,min(a.nnz,4096),dtype=int)
        u=np.searchsorted(a.indptr,sample,side="right")-1
        v=a.indices[sample]
        features=dict(nodes=size,edges=a.nnz//2,mean=d.mean(),cv=d.std()/d.mean(),
                      isolated=(d==0).mean(),hub=d.max()/a.nnz,
                      span=np.abs(u-v).mean()/size,near=(np.abs(u-v)<64).mean(),
                      rough=np.abs(np.diff(d)).mean()/d.mean())
        features["graph_ms"]=1000*(clock()-t)
        p,inv=np.empty_like(ids),np.empty_like(ids)
        setup=api.order(size,a.indptr,p,inv)
        assert (p[inv]==ids).all() and (np.diff(d[p])<=0).all()
        if step%32==0:
            base=a
            bd=d
            old=(p,inv)
        t=clock()
        features.update(delta=np.abs(d-bd).sum()/a.nnz,changed=(d!=bd).mean(),
                        disorder=np.maximum(np.diff(d[old[0]]),0).sum()/a.nnz,
                        old_span=np.abs(old[1][u]-old[1][v]).mean()/size)
        features["drift_ms"]=1000*(clock()-t)
        t=clock()
        features["churn"]=(a!=base).nnz/(a.nnz+base.nnz)
        features["diff_ms"]=1000*(clock()-t)
        plans={"original":((ids,ids),False,0.),"full":((p,inv),True,0.),
               "stale":(old,step%32==0,0.)}
        if trigger:
            if step%4==0: four=p,inv
            if step%16==0: sixteen=p,inv
            t=clock()
            renew=step==0 or np.abs(d-anchor).sum()>=threshold*a.nnz
            if renew:
                anchor=d.copy()
                dynamic=p,inv
            plans["delta"]=(dynamic,renew,1000*(clock()-t))
            plans["four"]=(four,step%4==0,0.)
            plans["sixteen"]=(sixteen,step%16==0,0.)
        dest,adj=np.empty_like(a.indptr),np.empty_like(a.indices)
        ref={}
        for nt in rng.permutation(threads):
            for mode in rng.permutation(list(plans)):
                (perm,rev),refresh,detect=plans[mode]
                if mode=="original":
                    row,col,apply=a.indptr,a.indices,0
                else:
                    apply=api.relocate(size,nt,a.indptr,a.indices,perm,rev,dest,adj)
                    row,col=dest,adj
                    assert np.array_equal(np.diff(row),d[perm])
                    assert np.array_equal(rev[a[perm].indices],col)
                cuts=np.searchsorted(row,np.arange(nt+1)*a.nnz//nt).astype(np.int32)
                cuts[-1]=size
                times={}
                for k in rng.permutation(3):
                    out=np.empty(size)
                    samples=[api.measure(k,size,nt,row,col,perm,cuts,out) for _ in range(6)]
                    assert np.isfinite(out).all()
                    if k not in ref:
                        ref[k]=out[rev]
                    np.testing.assert_allclose(out,ref[k][perm],rtol=1e-9,atol=1e-12)
                    times[["PR","CC","SpMV"][k]]=np.median(samples[1:])
                records.append(dict(graph=graph,window=w,seed=seed,step=step,age=step%32,
                                    stamp=stamp,threads=nt,mode=mode,sort_ms=setup,
                                    apply_ms=apply,refresh=int(refresh),detect=detect,**features,**times))
    name=f"{graph}_{w}_{n}_{seed}"
    pd.DataFrame(records).to_csv(root/(name+".csv"),index=False)
    print("DONE",name,step+1,flush=True)
    return True


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--until",type=float,required=True)
    cli.add_argument("--trigger",action="store_true")
    cli.add_argument("--sweep",action="store_true")
    opts=cli.parse_args()
    root=Path(tempfile.mkdtemp(prefix="041_cpu_",dir=s.s.ROOT/"logs"))
    print(root,flush=True)
    api=build(root)
    graphs=["email","CollegeMsg","bitcoinotc","bitcoinalpha","contacts-prox-high-school-2013-attr",
            "as-733","as-caida","mathoverflow","reddit","linux","sx-askubuntu","sx-superuser"]
    if opts.sweep:
        for frac in (.01,.20):
            directory=root/str(frac)
            directory.mkdir()
            for w in (0,10):
                for graph in graphs:
                    if graph.startswith("as-") and w: continue
                    if not bench(api,directory,graph,w,128,113,[4,8],opts.until,True,frac):
                        return
        return
    if opts.trigger:
        for seed in (113,132,149):
            for w in (0,10):
                for graph in graphs:
                    if graph.startswith("as-") and w: continue
                    if not bench(api,root,graph,w,128,seed,[4,8],opts.until,True):
                        print("deadline",graph,flush=True)
                        return
        return
    for n in (64,128,256,512):
        for seed in (41,83):
            for w in (0,10):
                for graph in graphs:
                    if graph.startswith("as-") and w: continue
                    if not bench(api,root,graph,w,n,seed,[1,4,8],opts.until):
                        print("deadline",graph,flush=True)
                        return


if __name__=="__main__":
    main()
