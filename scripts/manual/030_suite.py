"""Shared physical graph layouts, serial CPU, undirected simple topology."""
import argparse
import ctypes as c
import importlib
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import reverse_cuthill_mckee

s=importlib.import_module("022_long_stream")
names="Core MIS Color BFS BC CC PR TC".split()
clock=time.perf_counter


def snapshots(name,n,w):
    if name.startswith("as-"):
        yield from s.as_graphs(name)
        return
    if name=="gnu":
        for f in sorted((s.ROOT/"data/030").glob("gnu*.gz")):
            edges=np.loadtxt(f,dtype=np.int32)
            vertices,ids=np.unique(edges,return_inverse=True)
            yield f.stem,csr_matrix((np.ones(len(edges)),tuple(ids.reshape(-1,2).T)),shape=(len(vertices),)*2)
        return
    if name.startswith(("ca-cit-", "contacts-")):
        with zipfile.ZipFile(s.ROOT/f"data/030/{name}.zip") as z, z.open(name+".edges") as f:
            school=name.startswith("contacts")
            d=pd.read_csv(f,sep="," if school else r"\s+",comment="%",header=None,
                          usecols=[0,1,2 if school else 3])
            u,v,t=d.iloc[:,0],d.iloc[:,1],d.iloc[:,2]
    elif name=="email":
        d=pd.read_csv(s.ROOT/"data/022/email-Eu-core-temporal.txt.gz",sep=r"\s+",header=None)
        u,v,t=d[0],d[1],d[2]
    elif name.startswith("bitcoin"):
        d=pd.read_csv(s.ROOT/f"data/022/soc-sign-{name}.csv.gz",header=None)
        u,v,t=d[0],d[1],d[3]
    elif name=="mathoverflow":
        u,v,t,_=s.screen.load(name)
    else:
        u,v,t,_=s.suite.events(name)
    ids,vertices=pd.factorize(np.concatenate([u,v]),sort=True)
    order=np.argsort(t,kind="stable")
    x,y=ids.reshape(2,-1)[:,order]
    ts=np.asarray(t)[order]
    for end in np.unique(ts.searchsorted(ts[np.linspace(len(ts)//2,len(ts)-1,n,dtype=int)],side="right")):
        start=ts.searchsorted(ts[max(0,end-len(ts)*w//100)]) if w else 0
        yield end,csr_matrix((np.ones(end-start),(x[start:end],y[start:end])),shape=(len(vertices),)*2)


def compile_lib(root):
    lib=root/"graph.so"
    subprocess.run(["g++","-std=c++17","-O3","-fPIC","-shared",Path(__file__).with_name("030_graph.cpp"),"-o",lib],check=True)
    run=c.CDLL(str(lib)).run_graph
    ptr=np.ctypeslib.ndpointer(np.int32,1,flags="C_CONTIGUOUS")
    run.argtypes=[c.c_int,c.c_int,ptr,ptr,ptr,c.c_int,np.ctypeslib.ndpointer(np.float64,1,flags="C_CONTIGUOUS")]
    run.restype=None
    return run


def bench(run,root,name,n,w,seed,until,extra=None):
    rows=[]
    rng=np.random.default_rng(seed)
    source=snapshots(name,n,w)
    if extra and name.startswith("as-"):
        source=(item for j,item in enumerate(source) if j in set(np.linspace(0,732 if name=="as-733" else 121,n,dtype=int)))
    for i,(stamp,a) in enumerate(source):
        if time.time()>=until: return
        a=a.maximum(a.T)
        a.setdiag(0)
        a.eliminate_zeros()
        a.data.fill(1)
        a.sort_indices()
        ids=np.arange(a.shape[0],dtype=np.int32)
        deg=np.diff(a.indptr)
        src=deg.argmax()
        fresh=i==0 or name=="gnu"
        if fresh:
            t=clock()
            rand=rng.permutation(ids)
            rt=clock()-t
        t=clock()
        degree=np.argsort(-deg,kind="stable").astype(np.int32)
        dt=clock()-t
        if fresh: frozen=degree
        t=clock()
        rcm=reverse_cuthill_mckee(a,symmetric_mode=True)
        ct=clock()-t
        cases=[("orig",ids,0),("random",rand,rt if fresh else 0),("degree",degree,dt),
               ("frozen",frozen,dt if fresh else 0),("rcm",rcm,ct)]
        if name!="gnu":
            t=clock()
            if fresh:
                local=degree.copy()
                pos=np.empty_like(ids)
                pos[local]=ids
            else:
                changed=ids[deg!=prev]
                # Repair nearby degree inversions using disjoint pairs.
                j=pos[changed]
                j=j[(j>0)&(j%2==i%2)]
                j=j[deg[local[j]]>deg[local[j-1]]]
                local[j],local[j-1]=local[j-1],local[j]
                pos[local[j]]=j
                pos[local[j-1]]=j-1
            prev=deg
            cases.append(("repair",local,clock()-t+(dt if fresh else 0)))
        if extra:
            cases.extend(extra(ids,deg))
        ref={}
        for j in rng.permutation(len(cases)):
            layout,p,setup=cases[j]
            t=clock()
            inv=np.empty_like(ids)
            inv[p]=ids
            b=a if layout=="orig" else a[p][:,p]
            b.sort_indices()
            apply=0 if layout=="orig" else clock()-t
            assert (p[inv]==ids).all()
            out=np.empty(len(ids))
            values=[]
            for k,key in enumerate(names):
                times=[]
                for rep in range(4):
                    t=clock()
                    run(k,len(ids),b.indptr,b.indices,inv,inv[src],out)
                    times.append(clock()-t)
                values.append(1000*np.median(times[1:]))
                v=out[inv] if key!="TC" else out[:1].copy()
                assert np.isfinite(v).all()
                if key in ref: np.testing.assert_allclose(v,ref[key],rtol=1e-8,atol=1e-10)
                else: ref[key]=v
            rows.append([name,w,seed,n,i,stamp,len(ids),a.nnz//2,layout,setup*1000,apply*1000,*values])
        if i%25==0: print(name,w,i,len(ids),flush=True)
    d=pd.DataFrame(rows,columns="dataset window seed requested step stamp nodes edges layout setup apply".split()+names)
    d.to_csv(root/f"{name}_{w}_{seed}_{n}.csv",index=False)
    print("DONE",name,w,seed,i+1,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--until",type=float,required=True)
    cli.add_argument("--extra",action="store_true")
    args=cli.parse_args()
    root=Path(tempfile.mkdtemp(prefix="030_suite_",dir=s.ROOT/"logs"))
    print(root,flush=True)
    run=compile_lib(root)
    small=["email","CollegeMsg","bitcoinalpha","bitcoinotc"]
    big=["mathoverflow","reddit","sx-askubuntu","sx-superuser","linux"]
    jobs=[("gnu",0,9),*((x,0,51) for x in small+big),("as-733",0,733),("as-caida",0,122)]
    if args.extra:
        jobs=[(x,w,101) for w in (0,10) for x in ("contacts-prox-high-school-2013-attr","ca-cit-HepTh","ca-cit-HepPh")]
        jobs+=[("linux",0,101),("sx-askubuntu",0,101),("sx-superuser",0,101)]
        big=["mathoverflow","reddit","sx-askubuntu","sx-superuser"]
        small=[]
    for seed in (42,77,93,107):
        for name,w,n in jobs+[(x,w,101) for w in (10,30) for x in big+small]+[(x,0,1001) for x in small+big]:
            if time.time()>=args.until: break
            bench(run,root,name,n,w,seed,args.until)
