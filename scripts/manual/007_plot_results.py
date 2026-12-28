#!/usr/bin/env python3
"""Plot a completed 007 sweep, keeping historical references distinct."""
import csv
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

out = Path(sys.argv[1]).resolve()
root = Path(__file__).resolve().parents[2]
rows = list(csv.DictReader((out/'summary.csv').open()))
prior = list(csv.DictReader((root/'logs/006_dynamic_cases_20261025T235847Z_mXFwkX/summary.csv').open()))
prior = [r for r in prior if r['dataset']=='sx-superuser' and r['phase'] in ('confirm_initial','dynamic')]
fig, ax = plt.subplots(figsize=(8, 4.8), layout='constrained')
for key, label, color in [('row_fresh','Row / fresh','#1764ab'),('stale_fresh','Old / fresh','#bb5600')]:
    ax.plot([100*float(r['update_ratio']) for r in rows], [float(r[key]) for r in rows],
            marker='o', color=color, label=label+' (new, n=3)')
    ax.scatter([0 if r['phase']=='confirm_initial' else 10 for r in prior],
               [float(r[key]) for r in prior], facecolors='none', edgecolors=color,
               marker='s', label=label+' (historical, n=5)')
ax.axhline(1, color='gray', linewidth=1)
ax.axhline(1.05, color='gray', linestyle='--', linewidth=1, label='5% ratio threshold')
ax.set(xlabel='Cumulative new unique edges / initial edges (%)', ylabel='Ratio of mean kernel times',
       title='sx-superuser: fixed initial clustering, one thread')
ax.grid(alpha=.2); ax.legend(fontsize=8)
fig.get_layout_engine().set(rect=(0, .07, 1, .93))
fig.text(.5,.015,'Exploratory shared-host measurements. Gate also requires positive paired difference CI.',
         ha='center', fontsize=8)
fig.savefig(out/'update_ratio.png', dpi=180)
fig.savefig(out/'update_ratio.pdf')
print(out/'update_ratio.png')
