"""Compile an isolated indirect-row version of the validated kernel."""
import argparse
import importlib
import json
from pathlib import Path
import shutil
import tempfile
import pandas as pd

s = importlib.import_module("022_long_stream")


def build(root, variant="incremental.cpp"):
    s.build(root)
    ablation = root / "review_ablation.cpp"
    point = Path(ablation.read_text().split('"')[1])
    source = point.parent / "corrected_source"
    shutil.copytree(source, root / "mapped")
    for header in ("BIN.h", "hash_mult.h"):
        path = root / "mapped" / header
        old = "arpt[i]; j < arpt[i + 1]"
        idx = "(mapped_rows ? mapped_rows[i] : i)"
        text = path.read_text()
        assert old in text
        path.write_text(text.replace(old, f"arpt[{idx}]; j < arpt[{idx} + 1]"))
    local = root / point.name
    local.write_text(point.read_text().replace(str(source), str(root / "mapped")))
    ablation.write_text(ablation.read_text().replace(str(point), str(local)))
    cpp = root / "incremental.cpp"
    cpp.write_text("#include <cstdint>\nstatic const int64_t* mapped_rows=nullptr;\n" +
                   Path(__file__).with_name(variant).read_text())
    if variant != cpp.name:
        shutil.copyfile(Path(__file__).with_name(cpp.name), root / "base_inc.cpp")
    periodic = s.screen.suite.periodic
    records = map(json.loads, (periodic.REFERENCE / "commands.jsonl").read_text().splitlines())
    cmd = next(r["argv"] for r in records if r["label"] == "build_ablation" and "argv" in r)
    cmd[cmd.index(str(periodic.REFERENCE / "ablation.cpp"))] = str(cpp)
    cmd[cmd.index("-o")+1] = str(root / "incremental")
    periodic.run(cmd, root / "build_incremental.log", s.screen.ENV)
    return root / "incremental"


if __name__ == "__main__":
    root = Path(tempfile.mkdtemp(prefix="026_inc_", dir=s.ROOT / "logs"))
    print(root, flush=True)
    binary = build(root)
    rows = []
    for name, window, steps in [("email",10,1001), ("mathoverflow",0,51), ("sx-askubuntu",0,51)]:
        args = argparse.Namespace(threads=8, seed=42, repeats=4, steps=steps, start_pct=50,
                                  window_pct=window, event_delta=True, online=True, incremental=True)
        folder = root / name
        s.replay(binary, name, folder, args)
        (folder / "config.json").write_text(json.dumps(vars(args)))
        d = pd.read_csv(folder / "samples.csv")
        d.loc[(d.policy == 4) & (d.step > 1), "setup_ms"] += d.detect_ms
        t = d.groupby("policy")[["setup_ms","kernel_ms"]].sum()
        costs = t.sum(axis=1)
        t["speedup"] = costs[0]/costs
        t["dataset"] = name
        t["updates"] = d.step.max()-1
        t["swaps"] = d[d.policy==4].swaps.sum()
        rows.append(t)
        pd.concat(rows).to_csv(root / "summary.csv")
        print(t, flush=True)
