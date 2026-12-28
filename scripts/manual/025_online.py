"""Run four-use online policies. IDs 0/1/2/3: original/random/full/online (used=3 means probe)."""
import argparse
import importlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

stream = importlib.import_module("022_long_stream")


def main():
    root = Path(tempfile.mkdtemp(prefix="025_online_", dir=stream.ROOT / "logs"))
    print(root, flush=True)
    binary = stream.build(root)
    records = []
    for seed in (42, 77):
        for name, window in [("email", 0), ("email", 10), ("mathoverflow", 0),
                             ("sx-askubuntu", 0), ("linux", 0), ("as-caida", 0)]:
            args = argparse.Namespace(threads=8, steps=96, repeats=4, seed=seed, start_pct=50,
                                      event_delta=True, window_pct=window, online=True)
            folder = root / f"{name}_{window}_{seed}"
            stream.replay(binary, name, folder, args)
            (folder / "config.json").write_text(json.dumps(vars(args), indent=2))
            d = pd.read_csv(folder / "samples.csv")
            t = d.pivot(index="step", columns="policy", values="total_ms")
            assert (t > 0).all().all() and d.groupby("step").nnz_C.nunique().max() == 1
            online = d[d.policy == 3]
            assert ((online.used == 3) == ((online.step-1) % 32 < 3)).all()
            totals = t.sum()
            records.append(dict(dataset=name, window=window, seed=seed, steps=len(t),
                                random=totals[0]/totals[1], full=totals[0]/totals[2],
                                online=totals[0]/totals[3], vs_best=totals[:3].min()/totals[3],
                                choices="".join(map(str, online.used.unique()))))
            result = pd.DataFrame(records)
            result.to_csv(root / "summary.csv", index=False)
            print(records[-1], flush=True)
    print(np.exp(np.log(result[["random","full","online","vs_best"]]).mean()))


if __name__ == "__main__":
    main()
