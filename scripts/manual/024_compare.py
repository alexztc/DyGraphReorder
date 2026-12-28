"""Audit completed sequences and replay a causal selector on four-use measurements."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def replay(data):
    methods = ["original", "random", "full"]
    timings = data[data.rep >= 0].pivot(index=["step", "rep"], columns="method",
                                       values="kernel_ms")[methods].to_numpy().reshape(-1, 4, 3)
    overhead = data[data.rep >= 0].groupby(["step", "method"])[["apply_ms", "setup_ms"]].median()
    charge = overhead.sum(axis=1).unstack()[methods].to_numpy()
    costs = timings.sum(axis=1) + charge
    total = costs.sum(axis=0)
    probes = []
    selected = []
    for start in range(0, len(costs), 32):
        # One trial per layout, plus a second original-order call.
        sample = timings[start:start+3, 0]
        probes.append((sample + charge[start:start+3]).sum() + timings[start:start+3, 1, 0].sum())
        scores = (4 * sample + charge[start:start+3]).sum(axis=0)
        choice = 0 if scores[0] <= 1.03 * scores.min() else int(scores.argmin())
        selected.append(costs[start+3:start+32, choice].sum())
    cost = sum(probes) + sum(selected)
    return dict(random=total[0]/total[1], full=total[0]/total[2], selector=total[0]/cost,
                vs_best_fixed=total.min()/cost, probe_ms=sum(probes), selector_ms=cost,
                original_ms=total[0])


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("long", type=Path)
    cli.add_argument("explore", type=Path)
    cli.add_argument("windows", type=Path)
    args = cli.parse_args()
    records, results, comparisons = [], [], []
    for cfg in [args.long / "config.json", *sorted(args.explore.glob("*/config.json")),
                *sorted(args.windows.glob("*/config.json"))]:
        folder = cfg.parent
        config = json.loads(cfg.read_text())
        tag = "long" if folder == args.long else folder.name
        fast = config.get("fast", False)
        if not fast:
            results.append(pd.read_csv(folder / "summary.csv").assign(cohort=tag))
        for name in config["names"]:
            root = folder / name
            if not (root / "complete").exists():
                print("Excluded unfinished", tag, name)
                continue
            steps = int((root / "complete").read_text())
            raw = pd.read_csv(root / "samples.csv")
            count = 3 if fast else (7 if tag == "long" else 8)
            assert len(raw) == steps * count * (config["repeats"] + 1)
            assert raw.method.nunique() == count
            assert set(raw.rep) == set(range(-1, config["repeats"]))
            assert set(raw.step) == set(range(1, steps+1))
            assert not raw.duplicated(["step", "rep", "method"]).any()
            assert raw.groupby("step").nnz_C.nunique().max() == 1
            assert (raw.kernel_ms > 0).all()
            item = dict(dataset=name, cohort=tag, steps=steps, calls=int((raw.rep>=0).sum()),
                        warmups=int((raw.rep<0).sum()), threads=config["threads"],
                        seed=config["seed"], window=config.get("window_pct", 0),
                        rows=raw.rows.iloc[-1], cols=raw.cols.iloc[-1], final_nnz=raw.nnz.iloc[-1])
            records.append(item)
            if fast:
                comparisons.append(dict(**item, **replay(raw)))
    manifest = pd.DataFrame(records)
    manifest.to_csv(args.windows / "manifest.csv", index=False)
    print(manifest.dataset.nunique(), len(manifest), manifest[["steps","calls","warmups"]].sum())
    primary = pd.concat(results, ignore_index=True)
    primary.to_csv(args.windows / "all_methods.csv", index=False)
    table = primary[primary.cohort.isin(["long","signed","variety"])].pivot(
        index="dataset", columns="method", values="speedup_4")
    table.to_csv(args.windows / "primary.csv")
    print(table.round(3).to_string())
    windows = pd.DataFrame(comparisons)
    windows.to_csv(args.windows / "selector.csv", index=False)
    if len(windows):
        print(windows.groupby("cohort")[["random","full","selector","vs_best_fixed"]].agg(
            lambda v: np.exp(np.log(v).mean())).round(3))
        print("wins", (windows.selector > 1).sum(), len(windows))


if __name__ == "__main__":
    main()
