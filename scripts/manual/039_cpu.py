"""Compare vertex and edge partitions on identical chronological snapshots."""
import ctypes as c
import importlib
import subprocess
import sys
import tempfile
from pathlib import Path
from time import perf_counter as clock

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

s=importlib.import_module("030_suite")
root=Path(tempfile.mkdtemp(prefix="039_cpu_",dir=s.s.ROOT/"logs"))
print(root,flush=True)
lib=root/"cpu.so"
subprocess.run(["g++","-O3","-std=c++17","-fopenmp","-fPIC","-shared",
                Path(__file__).with_suffix(".cpp"),"-o",lib],check=True)
fn=c.CDLL(str(lib)).measure
ptr=np.ctypeslib.ndpointer(np.int32,1,flags="C_CONTIGUOUS")
fn.argtypes=[c.c_int]*3+[ptr]*4+[np.ctypeslib.ndpointer(np.float64,1,flags="C_CONTIGUOUS")]
fn.restype=c.c_double
records=[]
rng=np.random.default_rng(int(sys.argv[1]) if len(sys.argv)>1 else 39)


def oracle(a,ids,deg):
    x=np.full(len(ids),1./len(ids))
    for _ in range(20):
        x=.85*(a@(x/np.maximum(deg,1)))+(.15+.85*x[deg==0].sum())/len(ids)
    count,labels=connected_components(a,directed=False)
    mins=np.full(count,len(ids))
    np.minimum.at(mins,labels,ids)
    return x,mins[labels],a@ids.astype(float)


for graph,w in [("email",10),("CollegeMsg",0),("bitcoinotc",0),("mathoverflow",0),
                ("reddit",10),("linux",10),("sx-askubuntu",0),("sx-superuser",10)]:
    for step,(stamp,a) in enumerate(s.snapshots(graph,24,w)):
        a=a.maximum(a.T)
        a.setdiag(0)
        a.eliminate_zeros()
        a.sort_indices()
        a.data.fill(1)
        n=a.shape[0]
        ids=np.arange(n,dtype=np.int32)
        deg=np.diff(a.indptr)
        ref=oracle(a,ids,deg)
        t=clock()
        full=np.argsort(-deg,kind="stable").astype(np.int32)
        sort_ms=1000*(clock()-t)
        if step%8==0:
            old=full
        for mode in rng.permutation(["orig","full","old"]):
            p={"orig":ids,"full":full,"old":old}[mode]
            t=clock()
            b=a if mode=="orig" else a[p][:,p]
            b.sort_indices()
            apply=0 if mode=="orig" else 1000*(clock()-t)
            setup=sort_ms if mode=="full" or (mode=="old" and step%8==0) else 0
            for threads in rng.permutation([4,8]):
                for schedule in rng.permutation(["vertex","edge"]):
                    if schedule=="edge":
                        cuts=np.searchsorted(b.indptr,np.arange(threads+1)*b.nnz//threads)
                    else:
                        cuts=np.arange(threads+1)*n//threads
                    cuts=cuts.astype(np.int32)
                    cuts[-1]=n
                    load=np.diff(b.indptr[cuts])
                    out=np.empty(n)
                    for k in rng.permutation(3):
                        samples=[fn(k,n,threads,b.indptr,b.indices,p,cuts,out) for _ in range(4)]
                        np.testing.assert_allclose(out,ref[k][p],rtol=1e-9,atol=1e-12)
                        records.append((graph,step,stamp,threads,mode,schedule,
                                        ["PR","CC","SpMV"][k],load.max()/load.mean(),
                                        setup,apply,np.median(samples[1:])))
    print(graph,step+1,flush=True)
    pd.DataFrame(records,columns="graph step stamp threads mode schedule kernel skew setup apply ms".split()).to_csv(root/"raw.csv",index=False)
