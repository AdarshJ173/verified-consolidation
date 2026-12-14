"""Aggregate result JSONs into a markdown table (mean ± std over seeds)."""

from __future__ import annotations

import glob
import json
import math
from collections import defaultdict
from typing import Dict, List

METRICS = ("retention", "stale_rate", "overwrite_acc", "locality", "two_hop", "acquisition")


def load(paths: List[str]) -> List[dict]:
    files: List[str] = []
    for p in paths:
        files.extend(sorted(glob.glob(p)) if any(c in p for c in "*?[") else [p])
    out = []
    for f in files:
        with open(f) as fh:
            out.append(json.load(fh))
    return out


def _ms(xs: List[float]) -> str:
    m = sum(xs) / len(xs)
    if len(xs) < 2:
        return f"{100*m:.1f}"
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    return f"{100*m:.1f} ± {100*sd:.1f}"


def report(paths: List[str]) -> str:
    runs = load(paths)
    groups: Dict[tuple, List[dict]] = defaultdict(list)
    for r in runs:
        groups[(r.get("tag") or r["method"], r["n_events"])].append(r)
    lines = ["| method | N | seeds | " + " | ".join(METRICS) + " |",
             "|---|---|---|" + "---|" * len(METRICS)]
    for (name, n), rs in sorted(groups.items(), key=lambda kv: -sum(r["final"]["retention"] for r in kv[1]) / len(kv[1])):
        cells = [_ms([r["final"][m] for r in rs]) for m in METRICS]
        lines.append(f"| {name} | {n} | {len(rs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
