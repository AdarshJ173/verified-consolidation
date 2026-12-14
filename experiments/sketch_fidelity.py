"""Does the interference equation predict forgetting? (THEORY.md §3, eq. 1-3)

Drive the model with a realistic consolidation stream (ledger replay). Track a
panel of facts. At measurement time t0 record each fact's margin m_k and margin
gradient g_k. After h updates, compare the observed margin change with
  exact first-order prediction   Σ_t <g_k, Δθ_t>
  sketched prediction            Σ_t <S g_k, S Δθ_t>     for several sketch sizes d
Report Pearson r, and how well each predictor ranks the facts that get lost.

    python experiments/sketch_fidelity.py --panel 48 --horizons 1 5 20
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vcon.backends.tiny import TinyBackend  # noqa: E402
from vcon.consolidate import Budget, LedgerReplay  # noqa: E402
from vcon.probes import Prober  # noqa: E402
from vcon.sketch import CountSketch, pearson  # noqa: E402
from vcon.world import StreamConfig, make_stream, make_world, question  # noqa: E402


def margin_and_grad(be, prober, ledger, key, params):
    """Margin on the training question vs the best competitor, and its gradient."""
    truth, comp, _ = prober.candidates(ledger, key)
    q = question(key, 0, "train")
    with torch.no_grad():
        s = be.seq_logprob([q] * (1 + len(comp)), [truth] + comp)
    j = int(torch.argmax(s[1:]))
    for p in params:
        p.grad = None
    st = be.seq_logprob([q, q], [truth, comp[j]], grad=True)
    m = st[0] - st[1]
    m.backward()
    g = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).reshape(-1) for p in params])
    return float(m.detach()), g.detach().clone(), comp[j]


def margin_vs(be, key, truth, rival):
    q = question(key, 0, "train")
    with torch.no_grad():
        s = be.seq_logprob([q, q], [truth, rival])
    return float(s[0] - s[1])


def auc(scores, labels):
    """P(score of a positive > score of a negative): ranking quality for 'will be lost'."""
    pos = [s for s, l in zip(scores, labels) if l]
    neg = [s for s, l in zip(scores, labels) if not l]
    if not pos or not neg:
        return float("nan")
    wins = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/base-world0-steps1500.pt")
    ap.add_argument("--warmup", type=int, default=150, help="updates before the panel is drawn")
    ap.add_argument("--panel", type=int, default=48)
    ap.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 20])
    ap.add_argument("--dims", type=int, nargs="+", default=[64, 256, 1024, 4096])
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/sketch_fidelity.json")
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "2")))

    world = make_world()
    H = max(a.horizons)
    stream = make_stream(world, StreamConfig(n_events=a.warmup + a.rounds * H, seed=a.seed))
    be = TinyBackend.from_state(torch.load(a.base))
    params = [p for p in be.parameters() if p.requires_grad]
    sketches = {d: CountSketch(params, d, seed=a.seed) for d in a.dims}
    con = LedgerReplay(be, world, world.base_ledger(), Budget(), seed=a.seed)
    prober = Prober(world)
    rng = random.Random(a.seed)

    it = iter(stream)
    for _ in range(a.warmup):
        con.update(next(it))

    rows = {h: {"obs": [], "exact": [], **{f"d{d}": [] for d in a.dims}, "m0": []} for h in a.horizons}
    for rnd in range(a.rounds):
        pool = con.stream_keys + list(world.base_facts.keys())
        panel = rng.sample(pool, a.panel)
        state = {}
        for k in panel:
            m, g, rival = margin_and_grad(be, prober, con.ledger, k, params)
            state[k] = {"m0": m, "g": g, "rival": rival, "truth": con.ledger.truth(k),
                        "exact": 0.0, **{f"d{d}": 0.0 for d in a.dims},
                        "z": {d: sketches[d](g) for d in a.dims}}
        for step in range(1, H + 1):
            theta0 = torch.cat([p.detach().reshape(-1) for p in params]).clone()
            ev = next(it)
            con.update(ev)
            dtheta = torch.cat([p.detach().reshape(-1) for p in params]) - theta0
            us = {d: sketches[d](dtheta) for d in a.dims}
            for k, st in state.items():
                if ev.key == k:          # the fact itself was rewritten: exclude
                    st["skip"] = True
                st["exact"] += float(st["g"] @ dtheta)
                for d in a.dims:
                    st[f"d{d}"] += float(st["z"][d] @ us[d])
            if step in a.horizons:
                for k, st in state.items():
                    if st.get("skip") or con.ledger.truth(k) != st["truth"]:
                        continue
                    m1 = margin_vs(be, k, st["truth"], st["rival"])
                    r = rows[step]
                    r["obs"].append(m1 - st["m0"])
                    r["m0"].append(st["m0"])
                    r["exact"].append(st["exact"])
                    for d in a.dims:
                        r[f"d{d}"].append(st[f"d{d}"])
        print(f"round {rnd+1}/{a.rounds} done", flush=True)

    report = {}
    for h, r in rows.items():
        obs = r["obs"]
        lost = [m0 > 0 and m0 + o <= 0 for m0, o in zip(r["m0"], obs)]
        rep = {"n": len(obs), "lost": sum(lost),
               "pearson_exact": pearson(r["exact"], obs),
               "auc_lost_margin_only": auc([-m for m in r["m0"]], lost),
               "auc_lost_exact": auc([-(m + e) for m, e in zip(r["m0"], r["exact"])], lost)}
        for d in a.dims:
            rep[f"pearson_d{d}"] = pearson(r[f"d{d}"], obs)
            rep[f"auc_lost_d{d}"] = auc([-(m + e) for m, e in zip(r["m0"], r[f"d{d}"])], lost)
        report[f"h{h}"] = rep
    print(json.dumps(report, indent=1))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"args": vars(a), "report": report, "rows": rows}, f)


if __name__ == "__main__":
    main()
