"""Run additional long-stream cohorts serially and record each completed sequence."""
import argparse
import importlib
import json
from pathlib import Path
import tempfile
import time
import traceback

stream = importlib.import_module("022_long_stream")
report = importlib.import_module("022_summary")


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--until", type=float, required=True, help="UTC Unix time for the last start")
    opts = cli.parse_args()
    root = Path(tempfile.mkdtemp(prefix="023_explore_", dir=stream.ROOT / "logs"))
    print(root, flush=True)
    binary = stream.build(root)
    groups = [
        ("signed", 8, 21, 101, 5, True, ["bitcoinalpha", "bitcoinotc"]),
        ("window", 8, 21, 101, 3, True, ["email", "mathoverflow", "linux"]),
        ("events", 8, 21, 51, 3, True, ["email", "mathoverflow", "linux", "sx-askubuntu",
                                         "wiki-talk-temporal", "sx-superuser"]),
        ("variety", 8, 21, 11, 2, False,
         ["CollegeMsg", "reddit", "central-america", "australia-oceania", "south-america",
          "movielens", "rec-amazon-ratings", "tgbl-flight", "tgbl-review", "brightkite",
          "tgbl-coin", "soc-youtube-growth", "wikipedia", "tgbl-comment", "gowalla",
          "sx-stackoverflow"]),
        ("repeat", 8, 42, 51, 3, True, ["as-733", "as-caida", "mathoverflow", "linux",
                                        "sx-askubuntu", "wiki-talk-temporal", "sx-superuser"]),
        ("scaling", 1, 21, 11, 2, True, ["mathoverflow", "linux", "sx-askubuntu", "email"]),
        ("scaling16", 16, 21, 21, 3, True, ["mathoverflow", "linux", "sx-askubuntu", "email"]),
    ]
    for tag, threads, seed, steps, repeats, delta, names in groups:
        folder = root / tag
        folder.mkdir()
        args = argparse.Namespace(threads=threads, seed=seed, steps=steps, repeats=repeats,
                                  event_delta=delta, start_pct=50, names=names,
                                  until=opts.until, window_pct=10 if tag == "window" else 0)
        (folder / "config.json").write_text(json.dumps(vars(args), indent=2))
        for name in names:
            if time.time() >= opts.until:
                print("Time window reached", flush=True)
                return
            print("START", tag, name, time.time(), flush=True)
            try:
                stream.replay(binary, name, folder / name, args)
                report.summarize(folder)
                print("DONE", tag, name, time.time(), flush=True)
            except Exception:
                (folder / f"{name}.error").write_text(traceback.format_exc())
                traceback.print_exc()
        (folder / "status.txt").write_text("finished\n")


if __name__ == "__main__":
    main()
