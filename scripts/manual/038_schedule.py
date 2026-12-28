"""Isolate the PageRank gather schedule using identical physical lists."""
import importlib
import tempfile
import ctypes as c
from pathlib import Path
from time import perf_counter
import subprocess
import numpy as np
import pandas as pd

s=importlib.import_module("030_suite")
root=Path(tempfile.mkdtemp(prefix="038_schedule_",dir=s.s.ROOT/"logs"))
print(root,flush=True)
libs=[]
for chunk in [0,64]:
    lib=root/f"store{chunk}.so"
    flags=["-DPR_CHUNK=64"] if chunk else []
    subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC","-fopenmp",*flags,
                    Path(__file__).with_name("031_store.cpp"),"-o",lib],check=True)
    api=c.CDLL(str(lib))
    P,I=c.c_void_p,c.c_int
    for k,result,params in [("create_store",P,[]),("free_store",None,[P]),
        ("update",c.c_longlong,[P,I,I,P,P,P,I,I]),("positions",None,[P,P]),
        ("mixed",None,[P,I,I,I,P])]:
        f=getattr(api,k)
        f.argtypes,f.restype=params,result
    libs.append(api)

records=[]
rng=np.random.default_rng(37)
for graph,w in [("email",10),("mathoverflow",0),("reddit",10),("sx-askubuntu",0),
                ("CollegeMsg",0),("bitcoinotc",0),("linux",10),("sx-superuser",10)]:
    for stamp,a in s.snapshots(graph,5,w):
        a=a.maximum(a.T)
        a.setdiag(0)
        a.eliminate_zeros()
        a.sort_indices()
        n=a.shape[0]
        ids=np.arange(n,dtype=np.int32)
        assert a.indices.dtype==a.indptr.dtype==ids.dtype
        deg=np.diff(a.indptr)
        reference=None
        for mode in rng.permutation(2):
            api=libs[0]
            g=api.create_store()
            api.update(g,mode,n,a.indptr.ctypes.data,a.indices.ctypes.data,ids.ctypes.data,n,0)
            pos=np.empty_like(ids)
            api.positions(g,pos.ctypes.data)
            out=np.empty((5,n))
            for j in rng.permutation(2):
                kernel=libs[j].mixed
                times=[]
                for rep in range(8):
                    t=perf_counter()
                    kernel(g,0,8,5,out.ctypes.data)
                    times.append(1000*(perf_counter()-t))
                v=out[2,pos]
                if reference is None: reference=v
                np.testing.assert_allclose(v,reference,rtol=1e-9,atol=1e-12)
                owners=(pos//64)%8 if j else np.repeat(np.arange(8),n//8+(np.arange(8)<n%8))[pos]
                work=np.bincount(owners,weights=deg,minlength=8)
                records.append((graph,stamp,mode,j,np.median(times[1:]),work.max()/work.mean()))
            api.free_store(g)
    print(graph,flush=True)
d=pd.DataFrame(records,columns=["graph","stamp","degree","cyclic","ms","imbalance"])
d.to_csv(root/"timings.csv",index=False)
t=d.groupby(["graph","degree","cyclic"]).ms.sum().unstack([1,2])
print((t[(0,0)].to_numpy()[:,None]/t).round(2))
print(np.exp(np.log(t[(0,0)].to_numpy()[:,None]/t).mean()))
print(d.groupby(["degree","cyclic"]).imbalance.mean())
