#!/usr/bin/env python3
"""Build data/dataset_manifest.csv from the per-dataset stats.json (converted datasets)
plus the SC'25 SuiteSparse reference matrices. Regenerable / idempotent.
"""
import os, glob, json, csv, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RAWMAP = {  # dataset -> raw source path (immutable originals)
    "sx-askubuntu":"data/snap/raw/sx-askubuntu.txt.gz",
    "sx-superuser":"data/snap/raw/sx-superuser.txt.gz",
    "wiki-talk-temporal":"data/snap/raw/wiki-talk-temporal.txt.gz",
    "sx-stackoverflow":"data/snap/raw/sx-stackoverflow.txt.gz",
    "tgbl-review-v2":"data/tgb/raw/tgbl_review/tgbl-review_edgelist_v2.csv",
    "tgbl-coin-v2":"data/tgb/raw/tgbl_coin/tgbl-coin_edgelist_v2.csv",
    "tgbl-comment":"data/tgb/raw/tgbl_comment/tgbl-comment_edgelist.csv",
    "linux":"data/graphtide/raw/signal_graphs/linux.bin",
    "central-america":"data/graphtide/raw/update_graphs/central-america.bin",
    "australia-oceania":"data/graphtide/raw/update_graphs/australia-oceania.bin",
}
FIELDS = ["source","dataset","raw_path","processed_path","num_vertices","num_raw_events",
          "num_static_edges","num_self_loops","num_duplicate_events","directed","temporal",
          "native_updates","id_remapped","status"]

rows = []
for sj in glob.glob(os.path.join(ROOT,"data","*","static","*","stats.json")):
    s = json.load(open(sj))
    rows.append(dict(
        source=s["source"], dataset=s["dataset"],
        raw_path=RAWMAP.get(s["dataset"],"NA"),
        processed_path=s["mtx"],
        num_vertices=s["num_vertices"], num_raw_events=s.get("num_raw_events","NA"),
        num_static_edges=s["num_static_edges"], num_self_loops=s["num_self_loops"],
        num_duplicate_events=s.get("num_duplicate_events","NA"),
        directed="yes" if s.get("directed") else "NA",
        temporal="yes" if s.get("temporal") else "NA",
        native_updates="yes" if s.get("native_updates") else "no",
        id_remapped="yes" if s["id_remapped"] else "no",
        status="READY"))

# SC'25 reference matrices (already in SuiteSparse .mtx form; not produced by this pipeline)
SC25 = {"cage12":"general","cop20k_A":"symmetric","scircuit":"general",
        "mac_econ_fwd500":"general","webbase-1M":"general"}
for name, sym in SC25.items():
    mtx = f"data/sc25/processed/{name}/{name}.mtx"
    p = os.path.join(ROOT, mtx); N=nnz="NA"
    if os.path.exists(p):
        with open(p) as f:
            for line in f:
                if line.startswith("%"): continue
                a=line.split(); N=a[0]; nnz=a[2]; break
    rows.append(dict(source="SC25", dataset=name, raw_path=f"data/sc25/raw/{name}.tar.gz",
        processed_path=mtx, num_vertices=N, num_raw_events="NA", num_static_edges=nnz,
        num_self_loops="NA", num_duplicate_events="NA",
        directed=("no" if sym=="symmetric" else "yes"), temporal="no",
        native_updates="no", id_remapped="no", status="REFERENCE"))

order = {"SNAP":0,"TGB":1,"GraphTide":2,"SC25":3}
rows.sort(key=lambda r:(order.get(r["source"],9), str(r["num_static_edges"])))
out = os.path.join(ROOT,"data","dataset_manifest.csv")
with open(out,"w",newline="") as f:
    w=csv.DictWriter(f,fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
print(f"wrote {out} ({len(rows)} rows)")
for r in rows: print(f"  {r['source']:>9}/{r['dataset']:<20} N={r['num_vertices']:>9} edges={r['num_static_edges']:>10} status={r['status']}")
