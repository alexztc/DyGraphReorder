"""Vary retained history, with four kernel samples per order."""
import argparse
import importlib
import json
import tempfile
import time
import traceback
from pathlib import Path

stream = importlib.import_module("022_long_stream")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--until", type=float, required=True)
    cli.add_argument("--transfer", action="store_true")
    cli.add_argument("--root", type=Path)
    opts = cli.parse_args()
    root = opts.root or Path(tempfile.mkdtemp(prefix="024_windows_", dir=stream.ROOT / "logs"))
    print(root, flush=True)
    names = ["email", "mathoverflow", "linux", "sx-askubuntu", "sx-superuser",
             "wiki-talk-temporal"]
    groups = [(10, 42, 151), (20, 42, 151), (5, 42, 151),
                                (0, 42, 101), (10, 77, 301), (30, 77, 151),
                                (0, 77, 101), (40, 77, 151)]
    if opts.transfer:
        names = ["as-733", "as-caida", "bitcoinalpha", "bitcoinotc", "CollegeMsg", "reddit"]
        groups = [(0, seed, 301) for seed in (93, 107, 131)]
    binary = root / "stream_orders" if opts.root else stream.build(root)
    for window, seed, steps in groups:
        folder = root / f"w{window}_s{seed}"
        folder.mkdir()
        args = argparse.Namespace(threads=8, seed=seed, steps=steps, repeats=4,
                                  event_delta=True, start_pct=50, names=names,
                                  until=opts.until, window_pct=window, fast=True)
        (folder / "config.json").write_text(json.dumps(vars(args), indent=2))
        for name in names:
            if time.time() >= opts.until:
                return
            print("START", folder.name, name, flush=True)
            try:
                stream.replay(binary, name, folder / name, args)
                print("DONE", folder.name, name, flush=True)
            except TimeoutError:
                print("Deadline", folder.name, name, flush=True)
                return
            except Exception:
                (folder / f"{name}.error").write_text(traceback.format_exc())
                traceback.print_exc()
        (folder / "status.txt").write_text("finished\n")


if __name__ == "__main__":
    main()
