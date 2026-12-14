import torch

from vcon.backends.tiny import TinyBackend, TinyConfig, WordTokenizer
from vcon.ledger import Event
from vcon.probes import KeyProbe, Prober
from vcon.world import WorldConfig, make_world, question, restatements


def setup():
    w = make_world(WorldConfig(seed=3, n_base=30, n_reserve=100))
    tok = WordTokenizer(w.words())
    be = TinyBackend(tok, TinyConfig(n_layer=2, d_model=64, n_head=2), seed=0)
    led = w.base_ledger()
    return w, be, led


def test_state_taxonomy():
    assert KeyProbe(2.0, False, 1.0, ("a",), ("correct",)).state() == "held"
    assert KeyProbe(0.5, False, 1.0, ("a",), ("correct",)).state() == "fragile"
    assert KeyProbe(0.5, False, 0.0, ("b",), ("wrong",)).state() == "latent"
    assert KeyProbe(-1.0, True, 0.0, ("b",), ("wrong",)).state() == "stale"
    assert KeyProbe(-1.0, False, 0.0, ("b",), ("stale",)).state() == "stale"
    assert KeyProbe(-1.0, False, 0.0, ("b",), ("wrong",)).state() == "lost"


def test_stale_values_are_candidates_and_margin_detects_multiverse():
    w, be, led = setup()
    k = next(iter(w.base_facts))
    old = led.truth(k)
    new = next(c for c in w.values["city" if k[1] == "lives_in" else
                                      {"works_as": "job", "owns": "pet", "friend_of": "person"}[k[1]]]
               if c != old and c != k[0])
    led.append(Event(1, k[0], k[1], new))
    pr = Prober(w)
    truth, comp, n_stale = pr.candidates(led, k)
    assert truth == new and comp[0] == old and n_stale == 1
    # teach ONLY the old value: margin must be negative and the top competitor stale
    opt = torch.optim.AdamW(be.parameters(), lr=3e-3)
    ex = [(question(k, i, "eval"), old) for i in range(2)] * 8
    for _ in range(80):
        opt.zero_grad(); be.loss(ex).backward(); opt.step()
    m, top_stale = pr.margins(be, led, [k])[k]
    assert m < 0 and top_stale
    p = pr.probe(be, led, [k])[k]
    assert p.verdicts == ("stale", "stale") and p.state() == "stale"
    assert pr.forward_pairs > 0 and pr.generations == 2
