#!/usr/bin/env python3
"""Convert heterogeneous graph datasets -> unified static structural .mtx for SC'25 RowSpGEMM.

Static representation: A[i,j]=1 if directed structural edge (i,j) exists (duplicates collapsed).
Directedness preserved (MatrixMarket 'general', NO symmetrization). Self-loops KEPT (SC'25
ReadASCII does not remove them) but counted. Vertex IDs remapped to 0..N-1 deterministically
(sorted by original id) when not already contiguous 0-based; a persistent vertex_mapping.csv is
written whenever remapping occurs.

Output .mtx (validated against clusterwise-spgemm/IO.h::ReadASCII):
    %%MatrixMarket matrix coordinate pattern general   (1-based indices; 2-col 'i j' -> value 1.0)
    % provenance ...
    N N NNZ
    i j          (NNZ unique sorted lines)

GraphTide formats (reverse-engineered + validated, see stats):
  header  = 32 bytes = 4x uint64 LE [nodes_hint, ?, num_records, magic]
  signal  = 12-byte records: src,dst,ts   (uint32 LE)
  update  = 13-byte records: src,dst,ts (uint32 LE) + op(uint8);  op=0 INSERT, op=1 DELETE
  update snapshot = active directed-edge set after replaying all records in file (stream) order.

Reusable: the parse_* generators yield the raw event stream and will be reused later to build
dynamic snapshots A_0..A_t (do NOT change their semantics without noting it).

Usage: python3 convert_static.py [dataset ...]      (default: all, smallest-first)
"""
import os, sys, gzip, csv, json, struct, gc
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

# ---------- raw event parsers (reusable for future dynamic snapshots) ----------
def parse_snap(path):
    with gzip.open(path, "rt") as f:
        for line in f:
            if not line or line[0] == "%" or line[0] == "#":
                continue
            p = line.split()
            if len(p) < 2:
                continue
            yield int(p[0]), int(p[1])

def parse_tgb(path, src_col, dst_col, is_hex=False):
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r, None)  # header
        for row in r:
            if len(row) <= max(src_col, dst_col):
                continue
            u, v = row[src_col], row[dst_col]
            if not is_hex:
                u, v = int(u), int(v)
            yield u, v

def _gt_records(path, rec_bytes):
    buf = open(path, "rb").read()
    hdr = struct.unpack_from("<4Q", buf, 0)
    nrec = (len(buf) - 32) // rec_bytes
    assert nrec == hdr[2], f"record-count mismatch {nrec} != header {hdr[2]}"
    return buf, hdr, nrec

def parse_graphtide_signal(path):
    buf, hdr, nrec = _gt_records(path, 12)
    a = np.frombuffer(buf, dtype=np.dtype([('s','<u4'),('d','<u4'),('t','<u4')]), count=nrec, offset=32)
    for s, d in zip(a['s'], a['d']):
        yield int(s), int(d)

def parse_graphtide_update_events(path):
    buf, hdr, nrec = _gt_records(path, 13)
    a = np.frombuffer(buf, dtype=np.dtype([('s','<u4'),('d','<u4'),('t','<u4'),('op','u1')]), count=nrec, offset=32)
    return a  # structured array in stream order

# ---------- static builders ----------
def build_aggregate(events):
    """events: iterable of (u,v). Returns (edge_set, raw_count, self_loops)."""
    edges = set(); raw = 0; self_loops = 0
    for u, v in events:
        raw += 1
        edges.add((u, v))
    self_loops = sum(1 for (u, v) in edges if u == v)
    return edges, raw, self_loops

def build_update_snapshot(arr):
    """Replay (op=0 insert, op=1 delete) in stream order -> final active directed edges."""
    active = set(); ins = dele = inv = 0
    s = arr['s']; d = arr['d']; op = arr['op']
    for i in range(arr.shape[0]):
        e = (int(s[i]), int(d[i]))
        if op[i] == 0:
            active.add(e); ins += 1
        else:
            dele += 1
            if e in active: active.discard(e)
            else: inv += 1
    self_loops = sum(1 for (u, v) in active if u == v)
    return active, dict(insertions=ins, deletions=dele, invalid_deletions=inv,
                        active_edges=len(active), self_loops=self_loops)

# ---------- remap + write ----------
def remap_and_write(edges, outdir, name, source, provenance, extra_stats=None):
    os.makedirs(outdir, exist_ok=True)
    nodes = set()
    for u, v in edges:
        nodes.add(u); nodes.add(v)
    nodes_sorted = sorted(nodes)                       # deterministic
    idx = {orig: i for i, orig in enumerate(nodes_sorted)}
    N = len(nodes_sorted)
    contiguous = all(isinstance(x, int) for x in nodes_sorted) and \
                 (N > 0 and nodes_sorted[0] == 0 and nodes_sorted[-1] == N - 1)
    remapped = not contiguous
    # sorted unique 0-based coordinate list
    coords = sorted((idx[u], idx[v]) for (u, v) in edges)
    nnz = len(coords)
    self_loops = sum(1 for (i, j) in coords if i == j)

    mtx = os.path.join(outdir, f"{name}.mtx")
    with open(mtx, "w") as f:
        f.write("%%MatrixMarket matrix coordinate pattern general\n")
        f.write(f"% {provenance}\n")
        f.write(f"% structural A[i,j]=1 for directed edge; duplicates collapsed; self-loops kept\n")
        f.write(f"{N} {N} {nnz}\n")
        for i, j in coords:
            f.write(f"{i+1} {j+1}\n")

    if remapped:
        with open(os.path.join(outdir, "vertex_mapping.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["original_id", "new_id"])
            for orig, i in idx.items():
                w.writerow([orig, i])

    stats = dict(source=source, dataset=name, num_vertices=N, num_static_edges=nnz,
                 num_self_loops=self_loops, id_remapped=remapped, mtx=os.path.relpath(mtx, ROOT))
    if extra_stats: stats.update(extra_stats)
    with open(os.path.join(outdir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    return stats

# ---------- dataset registry (smallest-first by raw events) ----------
RAW = lambda *p: os.path.join(ROOT, "data", *p)
DATASETS = [
    # (source, name, kind, path, opts)
    ("SNAP","sx-askubuntu","snap", RAW("snap","raw","sx-askubuntu.txt.gz"), {}),
    ("SNAP","sx-superuser","snap", RAW("snap","raw","sx-superuser.txt.gz"), {}),
    ("GraphTide","linux","gt_signal", RAW("graphtide","raw","signal_graphs","linux.bin"), {}),
    ("TGB","tgbl-review-v2","tgb", RAW("tgb","raw","tgbl_review","tgbl-review_edgelist_v2.csv"), dict(src=1,dst=2)),
    ("SNAP","wiki-talk-temporal","snap", RAW("snap","raw","wiki-talk-temporal.txt.gz"), {}),
    ("GraphTide","central-america","gt_update", RAW("graphtide","raw","update_graphs","central-america.bin"), {}),
    ("GraphTide","australia-oceania","gt_update", RAW("graphtide","raw","update_graphs","australia-oceania.bin"), {}),
    ("TGB","tgbl-coin-v2","tgb", RAW("tgb","raw","tgbl_coin","tgbl-coin_edgelist_v2.csv"), dict(src=1,dst=2,is_hex=True)),
    ("TGB","tgbl-comment","tgb", RAW("tgb","raw","tgbl_comment","tgbl-comment_edgelist.csv"), dict(src=1,dst=2)),
    ("SNAP","sx-stackoverflow","snap", RAW("snap","raw","sx-stackoverflow.txt.gz"), {}),
]

def outdir_for(source, name):
    sub = {"SNAP":"snap","TGB":"tgb","GraphTide":"graphtide"}[source]
    return RAW(sub, "static", name)

def convert_one(source, name, kind, path, opts):
    prov = f"{source}:{name} from {os.path.relpath(path, ROOT)}"
    if kind == "snap":
        edges, raw, sl = build_aggregate(parse_snap(path))
        extra = dict(num_raw_events=raw, num_duplicate_events=raw-len(edges),
                     directed=True, temporal=True, native_updates=False)
    elif kind == "tgb":
        edges, raw, sl = build_aggregate(parse_tgb(path, opts["src"], opts["dst"], opts.get("is_hex",False)))
        extra = dict(num_raw_events=raw, num_duplicate_events=raw-len(edges),
                     directed=True, temporal=True, native_updates=False)
    elif kind == "gt_signal":
        edges, raw, sl = build_aggregate(parse_graphtide_signal(path))
        extra = dict(num_raw_events=raw, num_duplicate_events=raw-len(edges),
                     directed=True, temporal=True, native_updates=False)
    elif kind == "gt_update":
        arr = parse_graphtide_update_events(path)
        edges, rep = build_update_snapshot(arr)
        extra = dict(num_raw_events=int(arr.shape[0]), directed=True, temporal=True,
                     native_updates=True, num_duplicate_events="NA(update-stream)", **{f"replay_{k}":v for k,v in rep.items()})
    else:
        raise ValueError(kind)
    stats = remap_and_write(edges, outdir_for(source, name), name, source, prov, extra)
    del edges; gc.collect()
    print(f"[OK] {source}/{name}: N={stats['num_vertices']:,} nnz={stats['num_static_edges']:,} "
          f"self_loops={stats['num_self_loops']:,} remapped={stats['id_remapped']} "
          + (f"| insert={extra.get('replay_insertions'):,} delete={extra.get('replay_deletions'):,} "
             f"invalid_del={extra.get('replay_invalid_deletions'):,} active={extra.get('replay_active_edges'):,}"
             if kind=="gt_update" else f"| raw_events={extra['num_raw_events']:,} dup={extra['num_duplicate_events']:,}"))
    return stats

if __name__ == "__main__":
    want = set(sys.argv[1:])
    todo = [d for d in DATASETS if (not want or d[1] in want)]
    allstats = []
    for source, name, kind, path, opts in todo:
        if not os.path.exists(path):
            print(f"[SKIP] {source}/{name}: missing {path}"); continue
        try:
            allstats.append(convert_one(source, name, kind, path, opts))
        except Exception as e:
            print(f"[FAIL] {source}/{name}: {type(e).__name__}: {e}")
    print(f"\nconverted {len(allstats)}/{len(todo)} datasets")
