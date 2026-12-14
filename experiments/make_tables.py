"""Print the RESULTS.md tables from results/final/<track>/*.json.

    python experiments/make_tables.py [results/final]
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys
from collections import defaultdict


def ms(xs, scale=100.0, nd=1):
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return f"{scale*m:.{nd}f}"
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return f"{scale*m:.{nd}f} ± {scale*sd:.{nd}f}"


def auc(r):
    pts = [c["retention"] for c in r["curve"]]
    return sum(pts) / len(pts)


def extra(r):
    c = r["cost"]
    return (c.get("probe_pairs", 0) + c.get("generations", 0) + c.get("contrast_pairs", 0)) / r["n_events"]


COLS = [
    ("Retention@1000", lambda r: r["final"]["retention"]),
    ("Retention AUC", auc),
    ("Stale answers", lambda r: r["final"]["stale_rate"]),
    ("Overwrite acc.", lambda r: r["final"]["overwrite_acc"]),
    ("Locality", lambda r: r["final"]["locality"]),
]


def table(runs):
    g = defaultdict(list)
    for r in runs:
        g[r["tag"] or r["method"]].append(r)
    head = "| method | seeds | " + " | ".join(c for c, _ in COLS) + " | extra fwd / update |"
    lines = [head, "|---|---|" + "---|" * (len(COLS) + 1)]
    for name, rs in sorted(g.items(), key=lambda kv: -sum(auc(r) for r in kv[1]) / len(kv[1])):
        cells = [ms([f(r) for r in rs]) for _, f in COLS]
        lines.append(f"| {name} | {len(rs)} | " + " | ".join(cells) + f" | {sum(map(extra, rs)) / len(rs):.0f} |")
    return "\n".join(lines)


def paired(runs, a, b):
    """Mean and range of per-seed differences a - b in AUC (same streams)."""
    by = defaultdict(dict)
    for r in runs:
        by[r["tag"] or r["method"]][r["stream_seed"]] = auc(r)
    common = sorted(set(by[a]) & set(by[b]))
    d = [by[a][s] - by[b][s] for s in common]
    if not d:
        return f"{a} vs {b}: no common seeds"
    return f"{a} − {b} (AUC, paired over {len(d)} seeds): {100*sum(d)/len(d):+.1f} pts, range [{100*min(d):+.1f}, {100*max(d):+.1f}]"


def main(root="results/final"):
    for track in sorted(os.listdir(root)):
        runs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(root, track, "*.json")))]
        if not runs:
            continue
        print(f"\n### {track}\n")
        print(table(runs))
    allruns = [json.load(open(f)) for f in glob.glob(os.path.join(root, "*", "*.json"))]
    print()
    for a, b in [("verified", "ledger"), ("ledger", "replay"), ("verified_r2", "ledger_r2"),
                 ("verified_gain_r2", "ledger_r2"), ("ledger_a2", "ledger"), ("verified_a2", "verified")]:
        print("* " + paired(allruns, a, b))


if __name__ == "__main__":
    main(*sys.argv[1:])
