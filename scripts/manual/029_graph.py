"""Serial shared-layout pilot based on the graph problems in BYO Table 2."""
import ctypes
import importlib
import subprocess
import tempfile
from pathlib import Path
from time import perf_counter as now
from itertools import islice

import numpy as np
import pandas as pd
from scipy.sparse import csgraph

s = importlib.import_module("022_long_stream")
root = Path(tempfile.mkdtemp(prefix="029_graph_", dir=s.ROOT/"logs"))
print(root, flush=True)
lib = root/"graph.so"
subprocess.run(["g++","-O3","-std=c++17","-fPIC","-shared",Path(__file__).with_suffix(".cpp"),"-o",lib],check=True)
graph = ctypes.CDLL(str(lib)).graph
graph.argtypes = [ctypes.c_int]*2+[np.ctypeslib.ndpointer(np.int32,1,flags="C_CONTIGUOUS")]*4
graph.restype = None


def pagerank(a):
    deg = np.diff(a.indptr)
    x = np.full(len(deg),1./len(deg))
    denom = np.maximum(deg,1)
    for _ in range(20):
        x = .85*(a @ (x/denom)) + (.15+.85*x[deg==0].sum())/len(x)
    return x


def native(mode,a,inv):
    out = np.empty(len(inv),np.int32)
    graph(mode,len(inv),a.indptr,a.indices,inv,out)
    return out


def bfs(a,src):
    order,parent = csgraph.breadth_first_order(a,src)
    dist = np.full(a.shape[0],-1,np.int32)
    dist[src]=0
    for i in order[1:]:
        dist[i]=dist[parent[i]]+1
    return dist


def kernels(a,inv,src):
    return dict(BFS=lambda:bfs(a,inv[src]),CC=lambda:csgraph.connected_components(a,directed=False)[1],
                PR=lambda:pagerank(a),Core=lambda:native(0,a,inv),MIS=lambda:native(1,a,inv),
                Coloring=lambda:native(2,a,inv),SpGEMM=lambda:a@a.T)


records=[]
layouts=[]
for step,(date,a) in enumerate(islice(s.as_graphs("as-733"),12)):
    a.setdiag(0)
    a.eliminate_zeros()
    a.sort_indices()
    ids=np.arange(a.shape[0],dtype=np.int32)
    src=np.diff(a.indptr).argmax()
    if step==0:
        t=now()
        rand=np.random.default_rng(42).permutation(ids)
        shuffle=now()-t
    t=now()
    degree=np.argsort(-np.diff(a.indptr),kind="stable")
    sorting=now()-t
    if step==0:
        frozen=degree
    cases=[("original",ids,0),("random",rand,shuffle if not step else 0),
           ("frozen",frozen,sorting if not step else 0),("degree",degree,sorting)]
    ref={}
    for name,p,setup in cases:
        t=now()
        inv=np.empty_like(ids)
        inv[p]=ids
        b=a if name=="original" else a[p][:,p]
        b.sort_indices()
        layouts.append((date,name,0 if name=="original" else 1000*(setup+now()-t)))
        for key,fn in kernels(b,inv,src).items():
            result=fn()
            if key=="SpGEMM":
                value=result[inv][:,inv]
            else:
                value=result[inv]
                if key=="CC":
                    value=np.unique(value,return_index=True)[1][value]
                if key=="MIS":
                    neighbors=a@value
                    assert np.all(neighbors[value==1]==0) and np.all(neighbors[value==0]>0)
                if key=="Coloring":
                    u,v=a.nonzero()
                    assert (value[u]!=value[v]).all()
            if name=="original":
                ref[key]=value
            elif key=="SpGEMM":
                assert (value!=ref[key]).nnz==0
            else:
                np.testing.assert_allclose(value,ref[key],rtol=1e-10,atol=1e-12)
            for rep in range(3):
                t=now()
                fn()
                records.append((date,name,key,rep,1000*(now()-t)))
raw=pd.DataFrame(records,columns=["date","layout","kernel","rep","ms"])
raw.to_csv(root/"samples.csv",index=False)
cost=pd.DataFrame(layouts,columns=["date","layout","ms"])
cost.to_csv(root/"layouts.csv",index=False)
total=raw.groupby(["date","layout","kernel"]).ms.median().groupby(["kernel","layout"]).sum().unstack()
total.loc["six"]=total.drop(index="SpGEMM").sum()+cost.groupby("layout").ms.sum()
total.loc["seven"]=total.drop(index="six").sum()+cost.groupby("layout").ms.sum()
total.to_csv(root/"total_ms.csv")
print(total.rdiv(total.original,axis=0).round(3))
