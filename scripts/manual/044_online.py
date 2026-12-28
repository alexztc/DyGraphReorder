"""Direct CPU runs. A policy sees only its own completed queries."""
import argparse
import importlib
from pathlib import Path
import tempfile
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

s=importlib.import_module("041_features")
logs=Path(__file__).resolve().parents[2]/"logs"
groups=[["email","CollegeMsg","contacts-prox-high-school-2013-attr"],
        ["as-733","as-caida"],["bitcoinotc","bitcoinalpha"],
        ["mathoverflow","sx-askubuntu","sx-superuser"],["reddit","linux"]]
clock=time.perf_counter
policies=["original","full","period4","period16","size","probe","feedback","combined"]


def fit():
    train=pd.read_csv(logs/"041_cpu_xyalsj52/report/m2_4.csv")
    models={}
    for group in groups:
        x=train[~train.graph.isin(group)]
        model=ExtraTreesRegressor(n_estimators=32,max_depth=9,min_samples_leaf=10,random_state=41)
        model.fit(x[["threads","nodes","edges"]].to_numpy(),x.benefit)
        for name in group:
            models[name]=model
    return models


class Controller:
    def __init__(self,policy,n):
        self.policy=policy
        self.ids=np.empty(n,dtype=np.int32)
        self.inv=np.empty_like(self.ids)
        self.trials=[0.,0.]
        self.active=False
        self.history=[]
        self.last=-1

    def select(self,i,model,features,threshold):
        p=self.policy
        if p=="original": return False,False
        if p=="full": return True,True
        if p.startswith("period"): return True,i%int(p[6:])==0
        if p=="size":
            if i==0: self.active=model.predict([features])[0]>0
            return self.active,self.active
        if p in ("probe","combined"):
            if i<8:
                active=i%4 in (1,2)
                return active,active
            if i==8: self.active=self.trials[1]<.97*self.trials[0]
            if not self.active: return False,False
            if p=="probe": return True,True
        # Require two slow states relative to the first two after refresh.
        h=self.history
        refresh=(len(h)<1 or len(h)>=32 or
                 (len(h)>=4 and min(h[-2:])>threshold*(h[0]+h[1])/2))
        return True,refresh


def bench(root,api,model,name,w,seed,n,threads,deadline,threshold=1.10):
    rows=[]
    rng=np.random.default_rng(seed)
    for i,(stamp,a) in enumerate(s.stream(name,w,n)):
        if time.time()>=deadline: return False
        a=a.maximum(a.T)
        a.setdiag(0)
        a.eliminate_zeros()
        a.sort_indices()
        size=a.shape[0]
        ids=np.arange(size,dtype=np.int32)
        if not i:
            states={(nt,p):Controller(p,size) for nt in threads for p in policies}
            dest,adj=np.empty_like(a.indptr),None
        adj=np.empty_like(a.indices)
        out=np.empty((3,size))
        reference=None
        for nt in rng.permutation(threads):
            for p in rng.permutation(policies):
                ctrl=states[nt,p]
                begin=clock()
                active,refresh=ctrl.select(i,model,[nt,size,a.nnz//2],threshold)
                if refresh:
                    api.order(size,a.indptr,ctrl.ids,ctrl.inv)
                    ctrl.history.clear()
                    ctrl.last=i
                if active:
                    api.relocate(size,nt,a.indptr,a.indices,ctrl.ids,ctrl.inv,dest,adj)
                    ptr,col,order,inv=dest,adj,ctrl.ids,ctrl.inv
                else:
                    ptr,col,order,inv=a.indptr,a.indices,ids,ids
                cuts=np.searchsorted(ptr,np.arange(nt+1)*a.nnz//nt).astype(np.int32)
                cuts[-1]=size
                start=clock()
                for _ in range(4):
                    for k in range(3):
                        api.measure(k,size,nt,ptr,col,order,cuts,out[k])
                elapsed=clock()-start
                if active: ctrl.history.append(elapsed)
                if i<8: ctrl.trials[int(active)]+=clock()-begin
                total=clock()-begin
                if active:
                    assert (order[inv]==ids).all()
                    assert np.array_equal(np.diff(ptr),np.diff(a.indptr)[order])
                    assert np.array_equal(inv[a[order].indices],col)
                if reference is None:
                    reference=out[:,inv].copy()
                    assert np.isfinite(reference).all()
                else:
                    np.testing.assert_allclose(out,reference[:,order],rtol=1e-9,atol=1e-12)
                rows.append([name,w,seed,n,i,stamp,nt,p,int(active),int(refresh),
                             i-ctrl.last if active else -1,1000*elapsed,1000*total])
    path=root/f"{name}_{w}_{seed}_{n}.csv"
    pd.DataFrame(rows,columns="graph window seed requested step stamp threads policy active refresh age query total".split()).to_csv(path,index=False)
    print("DONE",path.name,i+1,flush=True)
    return True


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--until",type=float,required=True)
    args=parser.parse_args()
    root=Path(tempfile.mkdtemp(prefix="044_online_",dir=logs))
    print(root,flush=True)
    models=fit()
    api=s.build(root)
    for n in [64,128,256,512]:
        for seed in [44,92,139]:
            for w in [0,10]:
                for name in models:
                    if w and name.startswith("as-"): continue
                    if not bench(root,api,models[name],name,w,seed,n,[4,8],args.until):
                        print("deadline",name,flush=True)
                        raise SystemExit
