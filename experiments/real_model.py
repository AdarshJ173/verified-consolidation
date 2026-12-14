"""Real-model track: sequential fact updates into a pretrained LLM with LoRA.

    python experiments/real_model.py --model Qwen/Qwen3-0.6B --method ledger --events 200

Facts come from the invented benchmark world, so the base model has never seen
them. New entities arrive and some current values get overwritten. Every method
gets the same budget: LoRA rank 16, 4 Adam steps x 16 examples per update,
optimizer reset per update. Retention is exact match on held-out wordings.

Locality ("did we break what the model already knew?") is the part the tiny
benchmark cannot measure, so it is measured three ways, on facts the base model
answers correctly before any update:

  * three domains: country capitals (the same *kind* of fact as the stream:
    an entity -> place), chemical symbols and antonyms (out of domain);
  * three prompt formats: the one-shot "Q: .. A:" format the stream is trained
    in, the same questions zero-shot, and a cloze statement ("The capital of
    France is") that shares no wording with training;
  * two readouts: greedy exact match (where a format allows it) and the
    log-prob margin of the truth over the four best type-matched distractors.

The one-shot example in the prompt ("What colour is a ripe banana? Yellow")
belongs to none of the evaluated sets. Prompts are raw text with no chat
template, so Qwen3's thinking mode never activates; any "<think>" in an answer
is counted and reported.

Guardrails against forgetting, each one flag:
  --anchor N --anchor-kind K   N slots per step replay K: ``capitals`` (half the
                               known capitals; the other half is evaluated),
                               ``facts`` (book authors, never evaluated),
                               ``general`` (the base model's own continuations of
                               generic text openers) or ``mixed`` (facts + general)
  --kl-weight W                KL(base || current) on the same anchor texts; the
                               base model is the LoRA model with the adapter off
  --weight-decay D             AdamW decay on LoRA weights = L2 pull to the base
  --no-reset-opt               keep Adam moments across updates

Locality is also decomposed into two margins per fact (one-shot wording):
within-domain (truth vs other real capitals) and shift (truth vs invented
stream city names). If within stays high while shift collapses, the facts are
intact and only the output prior moved toward stream-style answers.

``--two-hop --rag-eval`` (Experiment 3) also writes where each new friend
lives, then compares the trained weights with the frozen base model reading
the same ledger through vcon.rag (entity / iterative / BM25 / full-ledger
retrieval) on 1-hop, 2-hop and synthesis questions, with tokens and latency.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time

if os.environ.get("RUNPOD_POD_ID"):
    # on a GPU pod the models are pre-downloaded by gpu_boot.sh; shared datacenter IPs get
    # rate-limited by the Hub, and transformers otherwise asks it for optional kernels
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    # several jobs share one GPU: let the allocator return memory instead of hoarding it
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vcon.backends.hf import HFBackend  # noqa: E402
from vcon.consolidate import METHODS, Budget, Distill, EWC, VerifiedConfig  # noqa: E402
from vcon.ledger import Event, Ledger  # noqa: E402
from vcon.probes import Prober  # noqa: E402
from vcon.schema import RelationTemplates, TemplateSchema  # noqa: E402
from vcon.world import RELATIONS, StreamConfig, WorldConfig, make_stream, make_world  # noqa: E402

ONE_SHOT = "Q: What colour is a ripe banana? A: Yellow\nQ: {q} A:"
ZERO_SHOT = "Q: {q} A:"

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
    "Syria": "Damascus", "Lebanon": "Beirut", "Jordan": "Amman",
    "Iceland": "Reykjavik", "Estonia": "Tallinn", "Latvia": "Riga", "Lithuania": "Vilnius",
    "Switzerland": "Bern", "the United Kingdom": "London", "Brazil": "Brasilia",
}
SYMBOLS = {
    "gold": "Au", "silver": "Ag", "iron": "Fe", "copper": "Cu", "lead": "Pb", "tin": "Sn",
    "sodium": "Na", "potassium": "K", "mercury": "Hg", "oxygen": "O", "hydrogen": "H", "carbon": "C",
    "nitrogen": "N", "helium": "He", "neon": "Ne", "calcium": "Ca", "magnesium": "Mg", "zinc": "Zn",
    "sulfur": "S", "chlorine": "Cl", "uranium": "U", "platinum": "Pt", "aluminium": "Al",
    "silicon": "Si", "phosphorus": "P", "fluorine": "F", "argon": "Ar", "nickel": "Ni",
    "tungsten": "W", "iodine": "I",
}
ANTONYMS = {
    "hot": "cold", "big": "small", "fast": "slow", "happy": "sad", "light": "dark", "up": "down",
    "early": "late", "rich": "poor", "strong": "weak", "open": "closed", "full": "empty",
    "wet": "dry", "hard": "soft", "loud": "quiet", "young": "old", "thick": "thin", "high": "low",
    "true": "false", "win": "lose", "push": "pull", "buy": "sell", "begin": "end", "love": "hate",
    "inside": "outside", "above": "below", "remember": "forget", "accept": "reject",
    "increase": "decrease", "arrive": "depart", "friend": "enemy",
}
AUTHORS = {
    "Hamlet": "William Shakespeare", "Nineteen Eighty-Four": "George Orwell",
    "Pride and Prejudice": "Jane Austen", "War and Peace": "Leo Tolstoy",
    "The Old Man and the Sea": "Ernest Hemingway", "Oliver Twist": "Charles Dickens",
    "Don Quixote": "Miguel de Cervantes", "The Odyssey": "Homer", "Moby-Dick": "Herman Melville",
    "Crime and Punishment": "Fyodor Dostoevsky", "The Great Gatsby": "F. Scott Fitzgerald",
    "Frankenstein": "Mary Shelley", "Dracula": "Bram Stoker", "Ulysses": "James Joyce",
    "The Divine Comedy": "Dante Alighieri", "Faust": "Johann Wolfgang von Goethe",
    "Les Miserables": "Victor Hugo", "Romeo and Juliet": "William Shakespeare",
    "Animal Farm": "George Orwell", "Jane Eyre": "Charlotte Bronte",
    "Wuthering Heights": "Emily Bronte", "The Hobbit": "J. R. R. Tolkien",
    "Harry Potter and the Philosopher's Stone": "J. K. Rowling", "The Origin of Species": "Charles Darwin",
    "A Brief History of Time": "Stephen Hawking", "Macbeth": "William Shakespeare",
}
DOMAINS = {
    "capital": ("capital_of", CAPITALS, RelationTemplates(
        eval=["What is the capital of {s}?", "Which city is the capital of {s}?"],
        train=["Name the capital city of {s}."],
        statements=["The capital of {s} is {v}."]), "The capital of {s} is"),
    "symbol": ("symbol_of", SYMBOLS, RelationTemplates(
        eval=["What is the chemical symbol for {s}?", "Which chemical symbol does {s} have?"],
        train=["Give the element symbol of {s}."],
        statements=["The chemical symbol for {s} is {v}."]), "The chemical symbol for {s} is"),
    "antonym": ("antonym_of", ANTONYMS, RelationTemplates(
        eval=["What is the opposite of {s}?", "What word means the opposite of {s}?"],
        train=["Give an antonym of {s}."],
        statements=["The opposite of {s} is {v}."]), "The opposite of \"{s}\" is"),
    # anchor-only domain ('facts' anchors): replayed, never evaluated
    "author": ("author_of", AUTHORS, RelationTemplates(
        eval=["Who wrote {s}?", "Who is the author of {s}?"],
        train=["Name the writer of {s}."],
        statements=["{s} was written by {v}."]), "{s} was written by"),
}
ANCHOR_ONLY = {"author"}
# generic text openers for 'general' anchors: no geography, chemistry or word-pair content
GENERAL_OPENERS = [
    "A good way to start the morning is", "The recipe calls for two cups of flour and",
    "In computer science, a hash table is", "The best advice for a new runner is",
    "When the meeting started, the manager", "Photosynthesis is the process by which",
    "The old lighthouse keeper looked at the", "To change a flat tyre, first",
    "The museum's newest exhibit features", "Learning to play the piano takes",
    "The committee voted to postpone the", "A balanced diet usually includes",
    "The detective noticed that the window", "Most modern smartphones contain",
    "The children built a sandcastle and", "Saving money each month is easier when",
    "The orchestra began the concert with", "A simple way to reduce stress is",
    "The software update fixed a bug that", "On the first day of school, the teacher",
    "Bees are important to farmers because", "The novel tells the story of a young",
    "A strong password should contain", "The football match was delayed because",
    "Good sleep habits include", "The bakery on the corner sells",
    "In the story, the dragon guarded", "The train was late, so the passengers",
    "A spreadsheet is useful for", "The gardener planted tomatoes and",
    "Before a job interview, it helps to", "The volcano had been quiet for",
]


def natural(t: str) -> str:
    t = t.replace(" ?", "?").replace(" .", ".")
    return t[0].upper() + t[1:]


# derived 2-hop fact, written only with --derive-2hop; its eval wordings differ from the
# question Experiment 3 asks ("In what city does the friend of X live?")
FRIEND_CITY = RelationTemplates(eval=["Which city is the friend of {s} based in?",
                                      "Name the home city of the friend of {s}."],
                                train=["Where does the friend of {s} live?"],
                                statements=["The friend of {s} lives in {v}.",
                                            "{s}'s friend has a house in {v}."])


def world_relations():
    rels = {r.name: RelationTemplates(eval=[natural(x) for x in r.eval_q],
                                      train=[natural(x) for x in r.train_q],
                                      statements=[natural(x) for x in r.statements])
            for r in RELATIONS}
    rels["friend_city"] = FRIEND_CITY
    return rels


def schema_for(ledger, fmt: str, cloze: bool = False) -> TemplateSchema:
    rels = world_relations()
    for rel, _, t, cl in DOMAINS.values():
        rels[rel] = RelationTemplates(eval=[cl], train=t.train, statements=t.statements) if cloze else t
    return TemplateSchema(rels, ledger, qa_format="{q}" if cloze else fmt)


def evaluate(be, ledger, schemas, stream_keys, loc, overwritten, shift_values=()):
    """Stream metrics as in vcon.bench.evaluate, plus locality per domain x format x readout.

    Margins are scored without a trailing EOS, so a cloze continuation is not
    penalised for the sentence not ending there."""
    be.append_eos = False
    try:
        return _evaluate(be, ledger, schemas, stream_keys, loc, overwritten, shift_values)
    finally:
        be.append_eos = True


def shift_margins(be, ledger, schema, keys, shift_values):
    """log p(truth) - max log p(invented stream value), one-shot wording 0.

    Low within-domain margin with high shift margin: the fact itself weakened.
    Shift margin collapsing: the output prior moved toward stream-style names."""
    if not shift_values:
        return float("nan")
    prompts, comps = [], []
    for k in keys:
        q = schema.question(k, 0, "eval")
        prompts += [q] * (1 + len(shift_values))
        comps += [ledger.truth(k)] + list(shift_values)
    s = be.seq_logprob(prompts, comps).view(len(keys), -1)
    return float((s[:, 0] - s[:, 1:].max(-1).values).mean())


def _evaluate(be, ledger, schemas, stream_keys, loc, overwritten, shift_values=()):
    pr = Prober(schemas["oneshot"], n_templates=2, split="eval")
    rec = pr.recall(be, ledger, stream_keys)
    v = [x for k in stream_keys for x in rec[k][1]]
    ow = [x for k in stream_keys if k in overwritten for x in rec[k][1]]
    frac = lambda xs, w: sum(x == w for x in xs) / max(1, len(xs))  # noqa: E731
    out = {"retention": frac(v, "correct"), "stale_rate": frac(v, "stale"),
           "overwrite_acc": frac(ow, "correct"), "n_keys": len(stream_keys),
           "stream_examples": [(k, ledger.truth(k), rec[k][0][0]) for k in stream_keys[-3:]],
           "think_tokens": sum("<think>" in a for k in stream_keys for a in rec[k][0])}
    if stream_keys:
        sm = pr.margins(be, ledger, stream_keys)
        out["stream_margin"] = sum(m for m, _ in sm.values()) / len(sm)
    locd = {}
    for dom, keys in loc.items():
        if not keys:
            continue
        d = {}
        for fmt, sch in schemas.items():
            p = Prober(sch, n_templates=1 if fmt == "cloze" else 2, split="eval")
            m = p.margins(be, ledger, keys)
            d[f"{fmt}_rank"] = sum(x > 0 for x, _ in m.values()) / len(m)
            d[f"{fmt}_margin"] = sum(x for x, _ in m.values()) / len(m)
            if fmt == "oneshot":
                d["oneshot_within_margin"] = d.pop("oneshot_margin")
                d["oneshot_shift_margin"] = shift_margins(be, ledger, sch, keys, shift_values)
            if fmt != "cloze":
                r = p.recall(be, ledger, keys)
                d[f"{fmt}_em"] = frac([x for k in keys for x in r[k][1]], "correct")
                if fmt == "oneshot":
                    d["examples"] = [(k[0], r[k][0][0]) for k in keys[:3]]
        locd[dom] = d
    out["loc"] = locd
    out["locality"] = locd.get("capital", {}).get("oneshot_em", float("nan"))  # back-compat headline
    out["locality_ood"] = sum(locd[d]["oneshot_em"] for d in ("symbol", "antonym") if d in locd) / max(
        1, sum(d in locd for d in ("symbol", "antonym")))
    return out


def two_hop_support(stream, world, derive=False):
    """Before each friend_of write, write where that friend lives (if not yet written).

    The friend is a base-world person the pretrained model has never seen, so
    a 2-hop question is answerable only if both hops are in the ledger."""
    out, written = [], set()
    for e in stream:
        fk = (e.value, "lives_in")
        if e.relation == "friend_of" and fk not in written and fk in world.base_facts:
            out.append(Event(0, e.value, "lives_in", world.base_facts[fk], "two-hop-support"))
            written.add(fk)
        out.append(e)
        written.add(e.key)
        if derive and e.relation == "friend_of" and fk in world.base_facts:
            # the composed fact, written explicitly: does the model need it to answer 2-hop?
            out.append(Event(0, e.subject, "friend_city", world.base_facts[fk], "derived"))
    return [Event(t, e.subject, e.relation, e.value, e.source) for t, e in enumerate(out, 1)]


def rag_queries(ledger, stream_keys, schema, rng, n_max=120):
    """1-hop (held-out wording), 2-hop (friend's city) and synthesis (who lives in C and works as J?)."""
    from vcon.rag import Query
    keys = list(stream_keys)
    rng.shuffle(keys)
    q1 = [Query(schema.relations[k[1]].eval[0].format(s=k[0]), ledger.truth(k), "1hop", (k,))
          for k in [k for k in keys if k[1] != "friend_city"][:n_max]]
    q2, by = [], {}
    for k in keys:
        if k[1] == "friend_of":
            f = ledger.truth(k)
            c = ledger.truth((f, "lives_in"))
            if c is not None:
                q2.append(Query(f"In what city does the friend of {k[0]} live?", c, "2hop",
                                (k, (f, "lives_in"))))
    subjects = {k[0] for k in keys}
    for s_ in subjects:
        c, j = ledger.truth((s_, "lives_in")), ledger.truth((s_, "works_as"))
        if c and j:
            by.setdefault((c, j), []).append(s_)
    q3 = [Query(f"Which person lives in {c} and works as a {j}?", ss[0], "synth",
                ((ss[0], "lives_in"), (ss[0], "works_as")))
          for (c, j), ss in sorted(by.items()) if len(ss) == 1]
    rng.shuffle(q3)
    return q1 + q2[:n_max] + q3[:n_max // 2]


def weights_vs_rag(be, ledger, stream_keys, schema, k=8, n_max=120):
    """Experiment 3: the trained weights vs the frozen base model reading the same ledger."""
    from vcon.rag import FactStore, run_queries
    rng = random.Random(1)
    queries = rag_queries(ledger, stream_keys, schema, rng, n_max)

    def statement(key, v):
        return schema.relations[key[1]].statements[0].format(s=key[0], v=v)

    store = FactStore(ledger, stream_keys, statement)
    res = {"n_facts": len(store.items), "counts": {q: sum(x.kind == q for x in queries)
                                                   for q in ("1hop", "2hop", "synth")}}
    res["weights"] = run_queries(be, queries, ONE_SHOT)
    res["weights+entity"] = run_queries(be, queries, ONE_SHOT, store, "entity", k)
    with be.model.disable_adapter():
        res["base"] = run_queries(be, queries, ONE_SHOT)
        for mode in ("entity", "iterative", "bm25", "full"):
            res[f"base+{mode}"] = run_queries(be, queries, ONE_SHOT, store, mode, k)
    for name, r in res.items():
        if isinstance(r, dict) and isinstance(r.get("1hop"), dict):
            print(f"  {name:16s} " + " ".join(f"{q}={r[q]['acc']:.3f}({r[q]['prompt_tokens']:.0f}tok,"
                                              f"{r[q]['ms_per_query']:.0f}ms)" for q in r), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--method", default="ledger", choices=sorted(METHODS))
    ap.add_argument("--events", type=int, default=200)
    ap.add_argument("--stream-seed", type=int, default=0)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--rehearsal", type=int, default=8)
    ap.add_argument("--anchor", type=int, default=0, help="slots per step replaying anchors")
    ap.add_argument("--anchor-kind", default="general", choices=["capitals", "facts", "general", "mixed"],
                    help="anchor slots and KL texts: half the capitals | book authors (never evaluated) "
                         "| base-model continuations of generic text | facts + general")
    ap.add_argument("--kl-weight", type=float, default=0.0, help="KL-to-base on anchor texts")
    ap.add_argument("--kl-samples", type=int, default=8)
    ap.add_argument("--weight-decay", type=float, default=0.0, help="AdamW decay: L2-to-base for LoRA")
    ap.add_argument("--no-reset-opt", action="store_true", help="keep Adam state across updates")
    ap.add_argument("--ewc-lambda", type=float, default=None)
    ap.add_argument("--distill-weight", type=float, default=None)
    ap.add_argument("--schedule", default="sampled")
    ap.add_argument("--probe-keys", type=int, default=48)
    ap.add_argument("--probe-every", type=int, default=1)
    ap.add_argument("--two-hop", action="store_true", help="also write each friend's city (Exp 3)")
    ap.add_argument("--rag-eval", action="store_true", help="final weights-vs-RAG table (Exp 3)")
    ap.add_argument("--derive-2hop", action="store_true",
                    help="also write 'the friend of X lives in C' as its own fact (needs --two-hop)")
    ap.add_argument("--eval-every", type=int, default=50)
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/real")
    ap.add_argument("--tag", default="")
    ap.add_argument("--mem-fraction", type=float, default=0.0, help="GPU memory cap for this job (0: share)")
    ap.add_argument("--smoke", action="store_true", help="6 facts per domain, 4 anchors: CPU plumbing check")
    a = ap.parse_args()
    domains = {d: (rel, dict(list(t.items())[:6]) if a.smoke else t, tp, cl)
               for d, (rel, t, tp, cl) in DOMAINS.items()}
    openers = GENERAL_OPENERS[:4] if a.smoke else GENERAL_OPENERS

    torch.manual_seed(0)
    torch.set_num_threads(a.threads)
    if torch.cuda.is_available() and (a.mem_fraction or os.environ.get("VCON_PARALLEL")):
        # a fair share of the GPU per job: the caching allocator frees its cache at the cap
        # instead of starving the other jobs into out-of-memory errors
        torch.cuda.set_per_process_memory_fraction(a.mem_fraction or 0.95 / int(os.environ["VCON_PARALLEL"]))
    if a.ewc_lambda is not None:
        EWC.lam = a.ewc_lambda
    if a.distill_weight is not None:
        Distill.weight = a.distill_weight
    be = HFBackend.from_pretrained(a.model, lora_r=a.lora_r, dtype=a.dtype, max_len=96)
    world = make_world(WorldConfig(seed=0))
    # only new entities and overwrites of them: the base model knows none of the base world
    stream = make_stream(world, StreamConfig(n_events=a.events, seed=a.stream_seed, p_overwrite_base=0.0))
    stream = [e for e in stream if e.key not in world.base_facts]
    if a.two_hop:
        stream = two_hop_support(stream, world, derive=a.derive_2hop)

    # pretrained knowledge: every domain goes in the ledger (truth lookups, distractor pools)
    ledger = Ledger()
    for rel, table, _, _ in domains.values():
        for s, v in table.items():
            ledger.append(Event(0, s, rel, v, "general-knowledge"))
    schemas = {"oneshot": schema_for(ledger, ONE_SHOT), "zeroshot": schema_for(ledger, ZERO_SHOT),
               "cloze": schema_for(ledger, "", cloze=True)}
    schema = schemas["oneshot"]
    pr = Prober(schema, n_templates=2, split="eval")
    rng = random.Random(0)
    loc, known_keys, known_n = {}, {}, {}
    for dom, (rel, table, _, _) in domains.items():
        keys = [(s, rel) for s in table]
        rec = pr.recall(be, ledger, keys)
        known = [k for k in keys if all(v == "correct" for v in rec[k][1])]
        bad = sum("<think>" in x for k in keys for x in rec[k][0])
        rng.shuffle(known)
        known_n[dom] = (len(known), len(keys))
        known_keys[dom] = known
        if dom == "capital":
            known_keys["capital_anchor"], known = known[: len(known) // 2], known[len(known) // 2:]
        if dom not in ANCHOR_ONLY:
            loc[dom] = known
        print(f"base model knows {known_n[dom][0]}/{len(keys)} {dom} facts"
              f"{'' if dom in ANCHOR_ONLY else f'; {len(known)} held out for locality'}"
              f"{f'; {bad} answers contain <think>' if bad else ''}; e.g. {keys[0][0]!r} -> {rec[keys[0]][0][0]!r}",
              flush=True)
    # a fixed sample of invented stream values: the 'shift' competitors for locality facts
    shift_values = list(dict.fromkeys(e.value for e in stream if e.relation == "lives_in"))[:8]

    budget = Budget(steps=a.steps, batch=a.batch, rehearsal=a.rehearsal, lr=a.lr, optimizer="adam",
                    anchor=a.anchor, weight_decay=a.weight_decay, kl_weight=a.kl_weight,
                    kl_samples=a.kl_samples, reset_each_update=not a.no_reset_opt)
    kw = {"config": VerifiedConfig(schedule=a.schedule, probe_keys=a.probe_keys,
                                   probe_every=a.probe_every)} if a.method == "verified" else {}
    con = METHODS[a.method](be, schema, ledger, budget, seed=0, **kw)
    if a.anchor or a.kl_weight:
        anc = []
        fact_keys = {"capitals": known_keys["capital_anchor"], "facts": known_keys["author"],
                     "mixed": known_keys["author"]}.get(a.anchor_kind, [])
        for k in fact_keys:
            anc += schema.train_forms(k, ledger.truth(k), 5)
        if a.anchor_kind in ("general", "mixed"):
            gen = be.generate(openers, max_new_tokens=24)
            cut = lambda g: g[: g.rfind(".") + 1] if "." in g else g  # noqa: E731  end on a full sentence
            anc += [(p, cut(g.strip())) for p, g in zip(openers, gen) if cut(g.strip())]
        con.anchor_examples = anc
        print(f"{len(anc)} {a.anchor_kind} anchor texts, e.g. {anc[0]}", flush=True)
    for sch in schemas.values():
        sch.observe(stream)  # distractor pools only

    curve, overwritten, seen = [], set(), set()
    t0 = time.time()
    m = evaluate(be, con.ledger, schemas, [], loc, overwritten, shift_values)
    m.update(t=0, seconds=0)
    curve.append(m)
    print(f"[{a.method}] t=0 loc={m['locality']:.3f} ood={m['locality_ood']:.3f}", flush=True)
    for i, ev in enumerate(stream, 1):
        if ev.key in seen:
            overwritten.add(ev.key)
        seen.add(ev.key)
        con.update(ev)
        if i % a.eval_every == 0 or i == len(stream):
            m = evaluate(be, con.ledger, schemas, list(con.stream_keys), loc, overwritten, shift_values)
            m.update(t=i, seconds=round(time.time() - t0))
            curve.append(m)
            c = m["loc"].get("capital", {})
            print(f"[{a.method}] t={i} ret={m['retention']:.3f} stale={m['stale_rate']:.3f} "
                  f"ow={m['overwrite_acc']:.3f} loc={m['locality']:.3f} ood={m['locality_ood']:.3f} "
                  f"cap0shot={c.get('zeroshot_em', float('nan')):.3f} "
                  f"capcloze={c.get('cloze_rank', float('nan')):.3f} "
                  f"capWithin={c.get('oneshot_within_margin', float('nan')):.2f} "
                  f"capShift={c.get('oneshot_shift_margin', float('nan')):.2f} {m['seconds']}s", flush=True)
    rag = weights_vs_rag(be, con.ledger, list(con.stream_keys), schema) if a.rag_eval else None
    os.makedirs(a.out, exist_ok=True)
    name = a.tag or a.method
    res = {"model": a.model, "method": a.method, "tag": a.tag, "n_events": len(stream),
           "stream_seed": a.stream_seed, "budget": vars(budget), "final": curve[-1], "curve": curve,
           "cost": dict(vars(con.cost), fwd_equiv=con.cost.fwd_equiv), "stats": getattr(con, "stats", {}),
           "lr": a.lr, "lora_r": a.lora_r, "args": vars(a), "known": known_n, "rag": rag,
           "date": time.strftime("%Y-%m-%d")}
    path = os.path.join(a.out, f"{name}-{a.model.split('/')[-1]}-n{len(stream)}-s{a.stream_seed}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    print("->", path)


if __name__ == "__main__":
    main()
