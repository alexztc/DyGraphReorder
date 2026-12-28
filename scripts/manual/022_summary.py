"""Audit raw per-step measurements and compare costs across a whole sequence."""
import argparse
import json
from pathlib import Path

import pandas as pd


def summarize(folder):
    cfg = json.loads((folder / "config.json").read_text())
    tables = []
    for name in cfg["names"]:
        root = folder / name
        if not (root / "complete").exists():
            continue
        n = int((root / "complete").read_text())
        data = pd.read_csv(root / "samples.csv")
        assert set(data.step) == set(range(1, n+1))
        assert set(data.rep) == set(range(-1, cfg["repeats"]))
        assert not data.duplicated(["step", "rep", "method"]).any()
        assert len(data) == n * (cfg["repeats"]+1) * data.method.nunique()
        assert data.groupby("step").nnz_C.nunique().max() == 1
        assert (data.kernel_ms > 0).all()
        step = data[data.rep >= 0].groupby(["step", "method"]).median(numeric_only=True).reset_index()
        step["maintenance_ms"] = step.setup_ms + step.apply_ms
        local = step.method.eq("local") & step.step.gt(1)
        step.loc[local, "maintenance_ms"] += step.loc[local, "detect_ms"]
        step.to_csv(root / "per_step.csv", index=False)
        totals = step.groupby("method")[["kernel_ms", "setup_ms", "apply_ms", "maintenance_ms"]].sum()
        totals["kernel_speedup"] = totals.loc["original", "kernel_ms"] / totals.kernel_ms
        for uses in (1, 4, 16, 100):
            cost = totals.kernel_ms * uses + totals.maintenance_ms
            totals[f"speedup_{uses}"] = cost.original / cost
            totals[f"vs_random_{uses}"] = cost.random / cost
        totals["steps"] = n
        totals["dataset"] = name
        totals["threads"] = cfg["threads"]
        totals["seed"] = cfg["seed"]
        totals["changed_fraction"] = (step[local].changed / step[local].rows).median()
        tables.append(totals.reset_index())
    result = pd.concat(tables, ignore_index=True)
    result.to_csv(folder / "summary.csv", index=False)
    print(result.pivot(index="dataset", columns="method", values="speedup_4").round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    summarize(parser.parse_args().folder)
