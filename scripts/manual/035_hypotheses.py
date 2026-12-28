"""Controlled pilot for shared layouts, changing workloads and partial maintenance."""
import ctypes as c
import importlib
import subprocess
import tempfile
import sys
import time
from pathlib import Path
from time import perf_counter as now

import numpy as np
import pandas as pd

s=importlib.import_module("030_suite")
extended="--cpu" in sys.argv
root=Path(tempfile.mkdtemp(prefix="036_cpu_" if extended else "035_pilot_",dir=s.s.ROOT/"logs"))
print(root,flush=True)
src=Path(__file__).with_name("031_store.cpp")
lib=root/"store.so"
subprocess.run(["g++","-O3","-std=c++17","-shared","-fPIC","-fopenmp",src,"-o",lib],check=True)
api=c.CDLL(str(lib))
P,I=c.c_void_p,c.c_int
A=np.ctypeslib.ndpointer(np.int32,1,flags="C_CONTIGUOUS")
for key,result,params in [
    ("create_store",P,[]),("free_store",None,[P]),
    ("update",c.c_longlong,[P,I,I,A,A,A,I,I]),("audit",I,[P,I,A,A]),
    ("positions",None,[P,A]),
    ("mixed",None,[P,I,I,I,np.ctypeslib.ndpointer(np.float64,2,flags="C_CONTIGUOUS")])
]:
    fn=getattr(api,key)
    fn.argtypes,fn.restype=params,result

policies=["original","full","frozen","period8","aware"]
keys=["BFS","CC","PR","MIS","Color"]
records=[]


def measure(name,w,seed,threads=4,phase=6,steps=24,deadline=float("inf")):
    rng=np.random.default_rng(seed)
    stores={k:api.create_store() for k in policies}
    for i,(stamp,a) in enumerate(s.snapshots(name,steps,w)):
        if now()>=deadline:
            for g in stores.values():
                api.free_store(g)
            return False
        a=a.maximum(a.T)
        a.setdiag(0)
        a.eliminate_zeros()
        a.data.fill(1)
        a.sort_indices()
        n=a.shape[0]
        src=np.diff(a.indptr).argmax()
        t=now()
        dirty=np.arange(n,dtype=np.int32) if i==0 else np.flatnonzero(
            (a!=prev).getnnz(axis=1)).astype(np.int32)
        detect=(now()-t)*1000
        prev=a
        # Alternate six-step phases, reversing the initial phase across trials.
        mix=1+(i//phase+seed)%2
        reference=None
        for policy in rng.permutation(policies):
            g=stores[policy]
            t=now()
            rebuild=False
            if policy=="aware":
                mode=1 if mix==1 else 0
                rebuild=i%phase==0
            elif policy=="period8":
                mode=1 if i%8==0 else 2
            else:
                mode={"original":0,"full":1,"frozen":2}[policy]
            writes=api.update(g,mode,n,a.indptr,a.indices,dirty,len(dirty),0 if rebuild else i)
            update=1000*(now()-t)
            assert api.audit(g,n,a.indptr,a.indices)
            pos=np.empty(n,np.int32)
            api.positions(g,pos)
            out=np.empty((5,n))
            def run(job):
                t=now()
                api.mixed(g,src,threads,job,out)
                return 1000*(now()-t)
            run(mix)
            query=np.median([run(mix) for _ in range(3)])
            if reference is None:
                reference=out[:,pos]
                assert abs(reference[2].sum()-1)<1e-8
            else:
                np.testing.assert_allclose(out[:,pos],reference,rtol=1e-9,atol=1e-12)
            single={}
            if policy in ("original","full"):
                for j in rng.permutation(5):
                    single[keys[j]]=np.median([run(3+j) for _ in range(3)])
                    np.testing.assert_allclose(out[j,pos],reference[j],rtol=1e-9,atol=1e-12)
            records.append(dict(graph=name,window=w,seed=seed,step=i,stamp=stamp,threads=threads,phase=phase,
                                mix=mix,policy=policy,writes=writes,nnz=a.nnz,
                                detect=detect,update=update,query=query,**single))
    for g in stores.values():
        api.free_store(g)
    print(name,w,seed,i+1,flush=True)
    if extended:
        d=pd.DataFrame(records)
        assert len(d)==steps*len(policies) and not d.duplicated(["step","policy"]).any()
        d.to_csv(root/f"{name}_{w}_{seed}_{threads}_{phase}.csv",index=False)
        records.clear()
    else:
        pd.DataFrame(records).to_csv(root/"raw.csv",index=False)
    return True


if extended:
    long_run="--long" in sys.argv
    steps=120 if long_run else 24
    deadline=now()+(float(sys.argv[sys.argv.index("--until")+1])-time.time() if "--until" in sys.argv else 7200)
    print("Start UTC",time.asctime(time.gmtime()),flush=True)
    graphs=[("email",10),("mathoverflow",0),("reddit",10),("sx-askubuntu",0),
            ("CollegeMsg",0),("bitcoinotc",0),("linux",10),("sx-superuser",10)]
    for seed in (42,77,94,109,122,131):
        for phase,threads in [(6,4),(2,4),(12,4),(6,1),(6,8),(12,8),(2,8)]:
            print("Cohort",seed,phase,threads,flush=True)
            for name,w in graphs:
                if now()>=deadline or not measure(name,w,seed,threads,phase,steps,deadline):
                    print("Deadline",name,flush=True)
                    sys.exit(0)
    sys.exit(0)


for seed in (42,77):
    for name,w in [("email",10),("mathoverflow",0),("reddit",10),("sx-askubuntu",0)]:
        measure(name,w,seed)

d=pd.DataFrame(records)
assert len(d)==2*4*24*5
d["total"]=d["update"]+d["query"]
d["with_detection"]=d.total+d.detect
t=d.groupby(["graph","seed","policy"])[keys+["total","with_detection","update","query","writes"]].sum(min_count=1)
t.to_csv(root/"totals.csv")
def speed(col):
    x=t[col].unstack()
    return x.rdiv(x.original,axis=0)

h1=pd.DataFrame({k:speed(k).full for k in keys})
h1.to_csv(root/"kernels.csv")
h2=speed("total")
h2["aware_vs_best_fixed"]=h2.aware/h2[["original","full","frozen","period8"]].max(axis=1)
h2.to_csv(root/"workloads.csv")
for title,x in [("kernel",h1),("total",h2),("detection",speed("with_detection")),
                ("writes",speed("writes")),("maintenance",speed("update"))]:
    print(title,np.exp(np.log(x).mean()).round(3).to_dict())
print(h2.round(3).to_string())
