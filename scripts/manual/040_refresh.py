"""Measure native CPU refresh and application independently on a fixed vertex set."""
import ctypes as c
import importlib
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import pandas as pd

s=importlib.import_module("030_suite")
root=Path(tempfile.mkdtemp(prefix="040_cpu_",dir=s.s.ROOT/"logs"))
print(root,flush=True)
lib=root/"cpu.so"
subprocess.run(["g++","-O3","-std=c++17","-fopenmp","-fPIC","-shared",
                Path(__file__).with_suffix(".cpp"),"-o",lib],check=True)
api=c.CDLL(str(lib))
ptr=np.ctypeslib.ndpointer(np.int32,1,flags="C_CONTIGUOUS")
for func,ints,arrays in [(api.order,1,3),(api.relocate,2,6),(api.measure,3,4)]:
    func.argtypes=[c.c_int]*ints+[ptr]*arrays
    func.restype=c.c_double
api.measure.argtypes += [np.ctypeslib.ndpointer(np.float64,1,flags="C_CONTIGUOUS")]
records=[]
for seed in (40,81):
    rng=np.random.default_rng(seed)
    for graph,w in [("email",10),("CollegeMsg",0),("bitcoinotc",0),("mathoverflow",0),
                    ("reddit",10),("linux",10),("sx-askubuntu",0),("sx-superuser",10)]:
        orders={}
        for step,(stamp,a) in enumerate(s.snapshots(graph,32,w)):
            a=a.maximum(a.T)
            a.setdiag(0)
            a.eliminate_zeros()
            a.sort_indices()
            ids=np.arange(a.shape[0],dtype=np.int32)
            n=len(ids)
            p,inv=np.empty_like(ids),np.empty_like(ids)
            setup=api.order(n,a.indptr,p,inv)
            assert (p[inv]==ids).all() and (p==np.argsort(-np.diff(a.indptr),kind="stable")).all()
            orders[0]=(ids,ids)
            for h in (1,4,16,32):
                if step%h==0: orders[h]=(p,inv)
            ref={}
            dest,adj=np.empty_like(a.indptr),np.empty_like(a.indices)
            for nt in rng.permutation([4,8]):
                for h in rng.permutation(list(orders)):
                    perm,rev=orders[h]
                    if h:
                        apply=api.relocate(n,nt,a.indptr,a.indices,perm,rev,dest,adj)
                        row,col=dest,adj
                        assert np.array_equal(np.diff(row),np.diff(a.indptr)[perm])
                        assert np.array_equal(rev[a[perm].indices],col)
                    else:
                        row,col,apply=a.indptr,a.indices,0
                    cuts=np.searchsorted(row,np.arange(nt+1)*a.nnz//nt).astype(np.int32)
                    cuts[-1]=n
                    for k in rng.permutation(3):
                        out=np.empty(n)
                        samples=[api.measure(k,n,nt,row,col,perm,cuts,out) for _ in range(4)]
                        if k not in ref: ref[k]=out[rev]
                        np.testing.assert_allclose(out,ref[k][perm],rtol=1e-9,atol=1e-12)
                        records.append((seed,graph,step,stamp,nt,h,["PR","CC","SpMV"][k],
                                        setup if h and step%h==0 else 0,apply,np.median(samples[1:])))
        print(seed,graph,step+1,flush=True)
        pd.DataFrame(records,columns="seed graph step stamp threads period kernel setup apply ms".split()).to_csv(root/"raw.csv",index=False)
