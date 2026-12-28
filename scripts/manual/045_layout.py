"""Paired CPU baselines. Four real rounds of PR, CC and SpMV."""
import ctypes as c
import importlib
from pathlib import Path
import subprocess
import tempfile
from time import perf_counter as now
import numpy as np
import pandas as pd

s=importlib.import_module("041_features")
root=Path(tempfile.mkdtemp(prefix="045_layout_",dir=Path(__file__).resolve().parents[2]/"logs"))
print(root,flush=True)
lib=root/"layout.so"
subprocess.run(["g++","-std=c++17","-O3","-shared","-fPIC","-fopenmp",
                Path(__file__).with_suffix(".cpp"),"-o",lib],check=True)
api=c.CDLL(str(lib))
I=c.c_int
P=np.ctypeslib.ndpointer(np.int32,1,flags="C_CONTIGUOUS")
V=np.ctypeslib.ndpointer(np.float64,1,flags="C_CONTIGUOUS")
for fn,args in [(api.order,[I,P,P,P]),(api.layout,[I,I,P,P,P]),(api.split,[I,I,P,P,I]),
                (api.relocate,[I,I]+[P]*6),(api.measure,[I,I,I,P,P,P,P,V])]:
    fn.argtypes=args
    fn.restype=None

cases={"orig":0,"degree":0,"dbg":1,"hubsort":2,"hubcluster":3,
       "weighted":0,"orig_weighted":0,"probe":0}
graphs=["email","CollegeMsg","bitcoinotc","bitcoinalpha","contacts-prox-high-school-2013-attr",
        "as-733","as-caida","mathoverflow","reddit","linux","sx-askubuntu","sx-superuser"]
for seed in (45,93):
    rng=np.random.default_rng(seed)
    for graph in graphs:
        data=[]
        trials={4:[0.,0.],8:[0.,0.]}
        for i,(stamp,a) in enumerate(s.stream(graph,0,16)):
            a=a.maximum(a.T)
            a.setdiag(0)
            a.eliminate_zeros()
            a.sort_indices()
            n=a.shape[0]
            ids=np.arange(n,dtype=np.int32)
            p,inv=np.empty_like(ids),np.empty_like(ids)
            dst,adj=np.empty_like(a.indptr),np.empty_like(a.indices)
            out=np.empty((3,n))
            ref=None
            for nt in rng.permutation([4,8]):
                cuts=np.empty(nt+1,np.int32)
                for method in rng.permutation(list(cases)):
                    t=now()
                    active=method not in ("orig","orig_weighted")
                    if method=="probe":
                        active=i in (1,2) if i<4 else trials[nt][1]<.97*trials[nt][0]
                    if active:
                        if cases[method]:
                            api.layout(cases[method],n,a.indptr,p,inv)
                        else:
                            api.order(n,a.indptr,p,inv)
                        api.relocate(n,nt,a.indptr,a.indices,p,inv,dst,adj)
                        row,col,order,rev=dst,adj,p,inv
                    else:
                        row,col,order,rev=a.indptr,a.indices,ids,ids
                    weight=4 if method in ("weighted","orig_weighted","probe") else 0
                    api.split(n,nt,row,cuts,weight)
                    q=now()
                    for _ in range(4):
                        for k in range(3):
                            api.measure(k,n,nt,row,col,order,cuts,out[k])
                    end=now()
                    if method=="probe" and i<4: trials[nt][int(active)]+=end-t
                    if ref is None: ref=out[:,rev].copy()
                    assert np.array_equal(order[rev],ids) and np.isfinite(out).all()
                    np.testing.assert_allclose(out,ref[:,order],rtol=1e-9,atol=1e-12)
                    data.append([graph,seed,i,stamp,nt,method,int(active),1000*(q-t),1000*(end-q),1000*(end-t)])
        pd.DataFrame(data,columns="graph seed step stamp threads method active setup query total".split()).to_csv(root/f"{graph}_{seed}.csv",index=False)
        print(graph,seed,flush=True)
