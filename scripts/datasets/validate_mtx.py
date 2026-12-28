#!/usr/bin/env python3
"""Independently validate every generated static .mtx (streaming, O(1) memory).
Checks: square N x N; nnz line-count == header nnz; all indices in [1,N];
coordinates sorted non-decreasing; no duplicate (i,j) (adjacent-equal since sorted)."""
import os, glob, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def validate(mtx):
    with open(mtx) as f:
        # skip comments, read dims
        for line in f:
            if line.startswith("%"): continue
            m, n, nnz = map(int, line.split()); break
        issues = []
        if m != n: issues.append(f"NOT SQUARE {m}x{n}")
        cnt = 0; mni = mnj = 1<<62; mxi = mxj = 0; prev = None; dups = 0; unsorted = 0
        for line in f:
            if not line.strip(): continue
            i, j = int(line.split()[0]), int(line.split()[1])
            cnt += 1
            mni=min(mni,i); mnj=min(mnj,j); mxi=max(mxi,i); mxj=max(mxj,j)
            cur = (i, j)
            if prev is not None:
                if cur < prev: unsorted += 1
                elif cur == prev: dups += 1
            prev = cur
        if cnt != nnz: issues.append(f"nnz mismatch header={nnz} lines={cnt}")
        if mni < 1 or mnj < 1: issues.append(f"index<1 (min i={mni}, j={mnj})")
        if mxi > m or mxj > n: issues.append(f"index>N (max i={mxi}, j={mxj}, N={m})")
        if unsorted: issues.append(f"{unsorted} unsorted")
        if dups: issues.append(f"{dups} duplicate coords")
    return (m, nnz, issues)

paths = sys.argv[1:] or sorted(glob.glob(os.path.join(ROOT,"data","*","static","*","*.mtx")))
allok = True
for p in paths:
    N, nnz, issues = validate(p)
    ok = not issues
    allok &= ok
    print(f"{'OK ' if ok else 'BAD'} {os.path.relpath(p,ROOT):<62} N={N:>9,} nnz={nnz:>10,}" + ("" if ok else "  <- "+"; ".join(issues)))
print("\nALL VALID" if allok else "\nSOME INVALID")
sys.exit(0 if allok else 1)
