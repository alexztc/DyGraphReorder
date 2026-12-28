import ctypes as c
import importlib
from pathlib import Path
import subprocess
import tempfile
import numpy as np
import pandas as pd

s=importlib.import_module("041_features")
root=Path(tempfile.mkdtemp(prefix="043_perf_",dir=Path(__file__).resolve().parents[2]/"logs"))
print(root,flush=True)
lib=root/"profile.so"
subprocess.run(["g++","-O3","-std=c++17","-fopenmp","-fPIC","-shared",
                Path(__file__).with_suffix(".cpp"),"-o",lib],check=True)
api=c.CDLL(str(lib))
ptr=np.ctypeslib.ndpointer(np.int32,1,flags="C_CONTIGUOUS")
vec=np.ctypeslib.ndpointer(np.float64,1,flags="C_CONTIGUOUS")
api.measure.argtypes=[c.c_int]*3+[ptr]*4+[vec]
api.measure.restype=c.c_double
api.profile.argtypes=api.measure.argtypes+[vec]
api.relocate.argtypes=[c.c_int]*2+[ptr]*6
api.relocate.restype=c.c_double
graphs=["email","CollegeMsg","bitcoinotc","bitcoinalpha","contacts-prox-high-school-2013-attr",
        "as-733","as-caida","mathoverflow","reddit","linux","sx-askubuntu","sx-superuser"]
for seed in (43,91):
    rng=np.random.default_rng(seed)
    for name in graphs:
        records=[]
        for stamp,a in s.stream(name,0,16):
            a=a.maximum(a.T)
            a.setdiag(0)
            a.eliminate_zeros()
            a.sort_indices()
            n=a.shape[0]
            ids=np.arange(n,dtype=np.int32)
            deg=np.argsort(-np.diff(a.indptr),kind="stable").astype(np.int32)
            ref={}
            for nt in rng.permutation([1,4,8]):
                for mode in rng.permutation(["orig","degree"]):
                    order=ids if mode=="orig" else deg
                    inv=np.empty_like(ids)
                    inv[order]=ids
                    p,e=np.empty_like(a.indptr),np.empty_like(a.indices)
                    api.relocate(n,nt,a.indptr,a.indices,order,inv,p,e)
                    for rule in rng.permutation(["vertex","edge"]):
                        cuts=np.arange(nt+1)*n//nt if rule=="vertex" else np.searchsorted(
                                p,np.arange(nt+1)*a.nnz//nt)
                        cuts=cuts.astype(np.int32)
                        cuts[-1]=n
                        for k in rng.permutation(3):
                            out=np.empty(n)
                            args=(k,n,nt,p,e,order,cuts,out)
                            ms=np.median([api.measure(*args) for _ in range(6)][1:])
                            values=np.zeros(4*nt)
                            for trial in range(4):
                                if not api.profile(*args,values): break
                            else: raise RuntimeError("PMU unavailable or multiplexed")
                            if k not in ref: ref[k]=out[inv]
                            np.testing.assert_allclose(out,ref[k][order],rtol=1e-9,atol=1e-12)
                            counts=values.reshape(-1,4).sum(axis=0)/3
                            records.append([name,seed,stamp,nt,rule,mode,k,ms,
                                            np.diff(p[cuts]).max()*nt/a.nnz,*counts])
        pd.DataFrame(records,columns="graph seed stamp nt rule layout kernel ms skew cycles instructions refs misses".split()).to_csv(root/f"{name}_{seed}.csv",index=False)
        print(name,seed,len(records),flush=True)
