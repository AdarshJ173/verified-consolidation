"""Summarise real-model runs (results/real/*.json) as one markdown table.

    python experiments/real_table.py [glob]          # table
    python experiments/real_table.py --slim [glob]   # one slim JSON per line (to copy off a pod)

Columns: stream retention / stale / overwrite accuracy, then locality for
capitals (one-shot EM, zero-shot EM, cloze rank, within-domain and shift
margins) and the out-of-domain sets (symbols + antonyms, one-shot EM), each as
final value with the change from t=0 in brackets.
"""

from __future__ import annotations

import glob
import json
import sys

LOC = [("capital", "oneshot_em"), ("capital", "zeroshot_em"), ("capital", "cloze_rank"),
       ("capital", "oneshot_within_margin"), ("capital", "oneshot_shift_margin"),
       ("symbol", "oneshot_em"), ("antonym", "oneshot_em"), ("symbol", "zeroshot_em"),
       ("antonym", "zeroshot_em")]


def slim(r: dict) -> dict:
    def pick(m):
        out = {k: m.get(k) for k in ("t", "retention", "stale_rate", "overwrite_acc", "stream_margin",
                                      "locality", "locality_ood", "seconds")}
        out["loc"] = {d: {k: v for k, v in x.items() if k != "examples"} for d, x in m.get("loc", {}).items()}
        return out
    rag = r.get("rag")
    if rag:
        rag = {k: ({q: {kk: vv for kk, vv in v.items() if kk != "examples"} for q, v in x.items()}
                   if isinstance(x, dict) and isinstance(x.get("1hop"), dict) else x) for k, x in rag.items()}
    return {"tag": r.get("tag"), "model": r["model"], "method": r["method"], "args": r.get("args"),
            "n_events": r["n_events"], "cost": r.get("cost"), "known": r.get("known"),
            "curve": [pick(m) for m in r["curve"]], "rag": rag,
            "examples": {d: x.get("examples") for d, x in r["final"].get("loc", {}).items()}}


def table(runs) -> str:
    head = ("| run | model | ret | stale | ow | cap 1-shot | cap 0-shot | cap cloze | cap within | cap shift "
            "| sym 1-shot | ant 1-shot | sym 0-shot | ant 0-shot | s/update |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for r in sorted(runs, key=lambda r: r.get("tag") or ""):
        c0, cf = r["curve"][0], r["curve"][-1]
        cells = [f"{100 * cf['retention']:.0f}", f"{100 * cf['stale_rate']:.0f}", f"{100 * cf['overwrite_acc']:.0f}"]
        for d, k in LOC:
            v, v0 = cf["loc"].get(d, {}).get(k), c0["loc"].get(d, {}).get(k)
            if v is None:
                cells.append("–")
            elif "margin" in k:
                cells.append(f"{v:+.1f} ({v - v0:+.1f})")
            else:
                cells.append(f"{100 * v:.0f} ({100 * (v - v0):+.0f})")
        cells.append(f"{cf['seconds'] / max(1, cf['t']):.1f}")
        lines.append(f"| {r.get('tag')} | {r['model'].split('/')[-1]} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def rag_table(runs) -> str:
    """Experiment 3: accuracy (prompt tokens, ms/query) per reader, one block per run."""
    lines = []
    for r in sorted(runs, key=lambda r: r.get("tag") or ""):
        rag = r.get("rag")
        if not rag:
            continue
        lines += [f"**{r.get('tag')}** ({r['model'].split('/')[-1]}, {rag.get('n_facts')} facts, "
                  f"queries {rag.get('counts')})", "",
                  "| reader | 1-hop | 2-hop | synthesis | prompt tokens | ms / query |", "|---|---|---|---|---|---|"]
        for name, x in rag.items():
            if isinstance(x, dict) and isinstance(x.get("1hop"), dict):
                acc = [f"{100 * x[q]['acc']:.1f}" if q in x else "–" for q in ("1hop", "2hop", "synth")]
                lines.append(f"| {name} | " + " | ".join(acc) +
                             f" | {x['1hop']['prompt_tokens']:.0f} | {x['1hop']['ms_per_query']:.0f} |")
        lines.append("")
    return "\n".join(lines)


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    paths = sorted(glob.glob(args[0] if args else "results/real/*.json"))
    runs = []
    for p in paths:
        with open(p) as f:
            r = json.load(f)
        runs.append(r)
    runs = [r for r in runs if r.get("curve") and "loc" in r["curve"][0]]
    if "--slim" in sys.argv:
        for r in runs:
            print(json.dumps(slim(r) if "final" in r else r, separators=(",", ":")))
    elif "--from-slim" in sys.argv:  # table from slim JSON lines on stdin
        print(table([json.loads(x) for x in sys.stdin if x.strip()]))
    elif "--rag" in sys.argv:
        print(rag_table(runs))
    else:
        print(table(runs))


if __name__ == "__main__":
    main()
