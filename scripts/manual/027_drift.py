"""Run bounded row-order experiments and audit each completed sequence."""
import argparse
import importlib
import json
import tempfile
import time
import traceback
from pathlib import Path
import pandas as pd

base = importlib.import_module("026_incremental")
s = base.s


def audit(folder, cfg):
    d = pd.read_csv(folder / "samples.csv")
    n = int((folder / "complete").read_text())
    assert len(d)==8*n and d.policy.nunique()==8 and d.step.nunique()==n
    assert not d.duplicated(["step","policy"]).any() and (d.kernel_ms>0).all()
    d["detect_ms"] *= d.policy.isin(["swap","cached","drift"])
    t = d.groupby("policy")[["kernel_ms","setup_ms","detect_ms","refresh","moves"]].sum()
    t["total_ms"] = t.kernel_ms+t.setup_ms+t.detect_ms
    for mode in ("original","full","random","period16","swap"):
        t["vs_"+mode] = t.total_ms[mode]/t.total_ms
    return t.assign(dataset=cfg.name,window=cfg.window_pct,seed=cfg.seed,uses=cfg.repeats,
                    threshold=cfg.threshold,updates=n-1,threads=cfg.threads,run=folder.name)


def tasks():
    for seed in (42,77):
        for name,w,n in [("email",10,1001),("CollegeMsg",0,1001),("bitcoinalpha",0,501),
                         ("bitcoinotc",0,1001),("as-733",0,733),("as-caida",0,122),
                         ("mathoverflow",0,301),("sx-askubuntu",0,301),("linux",0,101),
                         ("sx-superuser",0,101),("wiki-talk-temporal",0,101)]:
            yield name,w,n,seed,4,.05,8
    for frac in (.01,.10):
        for name in ("mathoverflow","sx-askubuntu","sx-superuser","linux","wiki-talk-temporal"):
            yield name,0,151,42,4,frac,8
    for name in ("mathoverflow","sx-askubuntu","sx-superuser","linux","wiki-talk-temporal"):
        yield name,0,1001,93,1,.05,8
    for seed in (42,77,93):
        for w in (10,30,0):
            for name in ("sx-askubuntu","mathoverflow","linux","sx-superuser","wiki-talk-temporal"):
                yield name,w,301,seed,4,.05,16


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("--until",type=float,required=True)
    cli.add_argument("--independent",action="store_true")
    opts=cli.parse_args()
    root=Path(tempfile.mkdtemp(prefix="027_drift_",dir=s.ROOT/"logs"))
    print(root,flush=True)
    binary=base.build(root,"drift.cpp")
    tables=[]
    queue = tasks()
    if opts.independent:
        queue = ((name,w,n,seed,4,.05,threads) for threads,seed in ((8,42),(16,77),(8,77))
                 for name,w,n in [("email",10,1001),("as-733",0,733),("as-caida",0,122),
                                   ("mathoverflow",0,151),("sx-askubuntu",0,151),
                                   ("linux",0,101),("sx-superuser",0,101),("wiki-talk-temporal",0,101)])
    for i,(name,w,n,seed,k,frac,threads) in enumerate(queue):
        if time.time()>=opts.until: break
        cfg=argparse.Namespace(name=name,threads=threads,seed=seed,repeats=k,steps=n,start_pct=50,
                               window_pct=w,event_delta=True,raw_delta=True,online=True,
                               incremental=True,drift=True,threshold=frac,until=opts.until)
        folder=root/f"{i:03}_{name}"
        s.screen.ENV["DRIFT_FRACTION"]=str(frac)
        (root/(folder.name+".json")).write_text(json.dumps(vars(cfg)))
        try:
            s.replay(binary,name,folder,cfg)
            tables.append(audit(folder,cfg))
            pd.concat(tables).to_csv(root/"summary.csv")
            print("DONE",folder.name,tables[-1].vs_original.round(3).to_dict(),flush=True)
        except TimeoutError:
            print("Deadline",folder.name,flush=True)
            break
        except Exception:
            (folder/"failure.txt").write_text(traceback.format_exc())
            raise


if __name__=="__main__":
    main()
