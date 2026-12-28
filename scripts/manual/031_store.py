"""Measure persistent adjacency lists under actual mixed queries."""
import ctypes as c
import importlib
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter as now

import numpy as np
import pandas as pd

suite = importlib.import_module("030_suite")
root = Path(tempfile.mkdtemp(prefix="031_store_", dir=suite.s.ROOT / "logs"))
print(root, flush=True)
lib = root / "store.so"
subprocess.run(["g++", "-O3", "-std=c++17", "-shared", "-fPIC", "-fopenmp",
                Path(__file__).with_suffix(".cpp"), "-o", lib], check=True)
api = c.CDLL(str(lib))
P, I = c.c_void_p, c.c_int
A = np.ctypeslib.ndpointer(np.int32, 1, flags="C_CONTIGUOUS")
for key, result, params in [
    ("create_store", P, []), ("free_store", None, [P]),
    ("update", c.c_longlong, [P,I,I,A,A,A,I,I]), ("audit", I, [P,I,A,A]),
    ("positions", None, [P,A]),
    ("mixed", None, [P,I,I,I,np.ctypeslib.ndpointer(np.float64,2,flags="C_CONTIGUOUS")])
]:
    fn = getattr(api,key)
    fn.argtypes,fn.restype = params,result

records = []
rng = np.random.default_rng(42)
layouts = ["original","full","frozen","repair"]
for dataset,window,steps in [("email",10,101),("mathoverflow",0,31),
                             ("reddit",10,31),("sx-askubuntu",0,21)]:
    stores = [api.create_store() for _ in layouts]
    for step,(stamp,a) in enumerate(suite.snapshots(dataset,steps,window)):
        a=a.maximum(a.T)
        a.setdiag(0)
        a.eliminate_zeros()
        a.data.fill(1)
        a.sort_indices()
        n=a.shape[0]
        src=np.diff(a.indptr).argmax()
        t=now()
        dirty=np.arange(n,dtype=np.int32) if not step else np.flatnonzero(
            (a!=prev).getnnz(axis=1)).astype(np.int32)
        detect=(now()-t)*1000
        prev=a
        ref=None
        for m in rng.permutation(4):
            g=stores[m]
            t=now()
            writes=api.update(g,m,n,a.indptr,a.indices,dirty,len(dirty),step)
            maintenance=1000*(now()-t)
            assert api.audit(g,n,a.indptr,a.indices)
            pos=np.empty(n,np.int32)
            api.positions(g,pos)
            out=np.empty((5,n))
            for mix in rng.permutation(3):
                times=[]
                for rep in range(4):
                    t=now()
                    api.mixed(g,src,4,mix,out)
                    times.append(1000*(now()-t))
                if ref is None:
                    ref=out[:,pos]
                    assert abs(ref[2].sum()-1)<1e-8
                else:
                    np.testing.assert_allclose(out[:,pos],ref,rtol=1e-9,atol=1e-12)
                records.append([dataset,step,stamp,len(dirty),layouts[m],mix,writes,a.nnz,
                                detect,maintenance,np.median(times[1:])])
    for g in stores:
        api.free_store(g)
    d=pd.DataFrame(records,columns="graph step stamp dirty layout mix writes nnz detect update query".split())
    d.to_csv(root/"samples.csv",index=False)
    d["total"]=d["update"]+d["query"]
    cost=d.groupby(["graph","mix","layout"]).total.sum().unstack()
    speeds=cost.rdiv(cost.original,axis=0)
    speeds.to_csv(root/"speed.csv")
    print(speeds.loc[dataset].round(3),flush=True)
