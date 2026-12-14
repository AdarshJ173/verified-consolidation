"""Real-model track: sequential fact updates into a pretrained LLM with LoRA.

    python experiments/real_model.py --model Qwen/Qwen3-0.6B --method verified --events 200

Facts come from the invented benchmark world, so the base model has never seen
them. New entities arrive and some current values get overwritten. Locality is
measured on real-world facts (country capitals) that the base model answers
correctly before any update. Every method gets the same budget: LoRA rank 16,
4 Adam steps × 16 examples per update, optimizer reset per update.

Retention is exact match on held-out question wordings, as in the tiny benchmark.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vcon.backends.hf import HFBackend  # noqa: E402
from vcon.consolidate import METHODS, Budget, VerifiedConfig  # noqa: E402
from vcon.ledger import Event, Ledger  # noqa: E402
from vcon.probes import Prober  # noqa: E402
from vcon.schema import RelationTemplates, TemplateSchema  # noqa: E402
from vcon.world import RELATIONS, StreamConfig, WorldConfig, make_stream, make_world  # noqa: E402

ONE_SHOT = "Q: What is the capital of Italy? A: Rome\nQ: {q} A:"

CAPITALS = {
    "France": "Paris", "Germany": "Berlin", "Spain": "Madrid", "Japan": "Tokyo", "China": "Beijing",
    "Russia": "Moscow", "Egypt": "Cairo", "Greece": "Athens", "Portugal": "Lisbon", "Austria": "Vienna",
    "Poland": "Warsaw", "Norway": "Oslo", "Sweden": "Stockholm", "Finland": "Helsinki",
    "Denmark": "Copenhagen", "Ireland": "Dublin", "Hungary": "Budapest", "Kenya": "Nairobi",
    "Thailand": "Bangkok", "Peru": "Lima", "Chile": "Santiago", "Argentina": "Buenos Aires",
    "Mexico": "Mexico City", "Cuba": "Havana", "Iran": "Tehran", "Iraq": "Baghdad",
    "South Korea": "Seoul", "Vietnam": "Hanoi", "Indonesia": "Jakarta", "Philippines": "Manila",
    "Belgium": "Brussels", "the Netherlands": "Amsterdam", "Czechia": "Prague", "Romania": "Bucharest",
    "Bulgaria": "Sofia", "Serbia": "Belgrade", "Croatia": "Zagreb", "Ukraine": "Kyiv",
    "Turkey": "Ankara", "Saudi Arabia": "Riyadh", "Ethiopia": "Addis Ababa", "Ghana": "Accra",
    "Nigeria": "Abuja", "Morocco": "Rabat", "Colombia": "Bogota", "Venezuela": "Caracas",
    "Canada": "Ottawa", "Australia": "Canberra", "New Zealand": "Wellington", "India": "New Delhi",
    "Pakistan": "Islamabad", "Bangladesh": "Dhaka", "Nepal": "Kathmandu", "Afghanistan": "Kabul",
    "Syria": "Damascus", "Lebanon": "Beirut", "Jordan": "Amman", "Israel": "Jerusalem",
    "Iceland": "Reykjavik", "Estonia": "Tallinn", "Latvia": "Riga", "Lithuania": "Vilnius",
    "Switzerland": "Bern", "Italy": "Rome", "the United Kingdom": "London", "Brazil": "Brasilia",
}
CAPITAL_T = RelationTemplates(eval=["What is the capital of {s}?", "Which city is the capital of {s}?"],
                              train=["Name the capital city of {s}."],
                              statements=["The capital of {s} is {v}."])


def natural(t: str) -> str:
    t = t.replace(" ?", "?").replace(" .", ".")
    return t[0].upper() + t[1:]


def world_schema(ledger) -> TemplateSchema:
    rels = {r.name: RelationTemplates(eval=[natural(x) for x in r.eval_q],
                                      train=[natural(x) for x in r.train_q],
                                      statements=[natural(x) for x in r.statements])
            for r in RELATIONS}
    rels["capital_of"] = CAPITAL_T
    return TemplateSchema(rels, ledger, qa_format=ONE_SHOT)


def evaluate(be, ledger, schema, stream_keys, loc_keys, overwritten):
    """Same definitions as vcon.bench.evaluate: shares of answers over two held-out wordings."""
    pr = Prober(schema, n_templates=2, split="eval")
    rec = pr.recall(be, ledger, stream_keys)
    v = [x for k in stream_keys for x in rec[k][1]]
    ow = [x for k in stream_keys if k in overwritten for x in rec[k][1]]
    loc = pr.recall(be, ledger, loc_keys)
    lv = [x for k in loc_keys for x in loc[k][1]]
    frac = lambda xs, w: sum(x == w for x in xs) / max(1, len(xs))  # noqa: E731
    return {"retention": frac(v, "correct"), "stale_rate": frac(v, "stale"),
            "overwrite_acc": frac(ow, "correct"), "locality": frac(lv, "correct"),
            "n_keys": len(stream_keys),
            "loc_examples": [(k[0], loc[k][0][0]) for k in loc_keys[:4]],
            "stream_examples": [(k, ledger.truth(k), rec[k][0][0]) for k in stream_keys[-3:]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--method", default="verified", choices=sorted(METHODS))
    ap.add_argument("--events", type=int, default=200)
    ap.add_argument("--stream-seed", type=int, default=0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rehearsal", type=int, default=8)
    ap.add_argument("--anchor", type=int, default=0, help="slots replaying locality facts (not evaluated ones)")
    ap.add_argument("--schedule", default="sampled")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    be = HFBackend.from_pretrained(a.model, lora_r=a.lora_r, dtype=a.dtype, max_len=96)
    world = make_world(WorldConfig(seed=0))
    # only new entities and overwrites of them: the base model knows none of the base world
    stream = make_stream(world, StreamConfig(n_events=a.events, seed=a.stream_seed, p_overwrite_base=0.0))
    stream = [e for e in stream if e.key not in world.base_facts]

    # locality: capitals the base model already answers under both held-out wordings
    cap_led = Ledger()
    for c, v in CAPITALS.items():
        cap_led.append(Event(0, c, "capital_of", v, "general-knowledge"))
    schema = world_schema(cap_led)
    pr = Prober(schema, n_templates=2, split="eval")
    rec = pr.recall(be, cap_led, cap_led.keys())
    known = [k for k in cap_led.keys() if all(v == "correct" for v in rec[k][1])]
    rng = random.Random(0)
    rng.shuffle(known)
    anchors, loc_keys = known[: len(known) // 2], known[len(known) // 2:]
    print(f"base model knows {len(known)}/{len(CAPITALS)} capitals; {len(loc_keys)} held out for locality",
          flush=True)

    budget = Budget(steps=a.steps, batch=a.batch, rehearsal=a.rehearsal, lr=a.lr, optimizer="adam",
                    anchor=a.anchor)
    kw = {"config": VerifiedConfig(schedule=a.schedule)} if a.method == "verified" else {}
    ledger = Ledger()
    for e in cap_led:  # capitals: in the ledger for truth lookups (anchors), not rehearsal targets
        ledger.append(e)
    con = METHODS[a.method](be, schema, ledger, budget, seed=0, anchors=anchors, **kw)
    schema.observe(stream)  # distractor pools only

    curve, overwritten, seen = [], set(), set()
    t0 = time.time()
    for i, ev in enumerate(stream, 1):
        if ev.key in seen:
            overwritten.add(ev.key)
        seen.add(ev.key)
        con.update(ev)
        if i % a.eval_every == 0 or i == len(stream):
            m = evaluate(be, con.ledger, schema, list(con.stream_keys), loc_keys, overwritten)
            m.update(t=i, seconds=round(time.time() - t0))
            curve.append(m)
            print(f"[{a.method}] t={i} ret={m['retention']:.3f} stale={m['stale_rate']:.3f} "
                  f"ow={m['overwrite_acc']:.3f} loc={m['locality']:.3f} {m['seconds']}s", flush=True)
    os.makedirs(a.out, exist_ok=True)
    name = a.tag or a.method
    res = {"model": a.model, "method": a.method, "tag": a.tag, "n_events": len(stream),
           "stream_seed": a.stream_seed, "budget": vars(budget), "final": curve[-1], "curve": curve,
           "cost": vars(con.cost), "stats": getattr(con, "stats", {}), "lr": a.lr, "lora_r": a.lora_r,
           "known_capitals": len(known), "date": time.strftime("%Y-%m-%d")}
    path = os.path.join(a.out, f"{name}-{a.model.split('/')[-1]}-n{len(stream)}-s{a.stream_seed}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("->", path)


if __name__ == "__main__":
    main()
