"""Validate complete paired timings in the final confirmation batch."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

directory=Path(sys.argv[1])
frames=[pd.read_csv(f) for f in directory.glob("*_191.csv")]
assert len(frames)==12
d=pd.concat(frames)
keys=["graph","threads","step","mode"]
assert not d.duplicated(keys).any()
assert d.groupby(keys[:-1])["mode"].nunique().eq(6).all()
d["cost"]=4*(d.PR+d.CC+d.SpMV)+d.apply_ms+d.refresh*d.sort_ms+d.detect
t=d.groupby(["graph","threads","mode"]).cost.sum().unstack()
t.to_csv(directory/"confirmation.csv")
print(len(d)//12,len(t),np.exp(np.log(t.div(t.delta,axis=0)).mean()))
