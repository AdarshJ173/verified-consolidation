from vcon.ledger import Ledger
from vcon.world import (RELATIONS, StreamConfig, WorldConfig, distractors, make_stream,
                        make_world, question, restatements)


def small():
    w = make_world(WorldConfig(seed=1, n_base=50, n_reserve=400))
    s = make_stream(w, StreamConfig(n_events=300, seed=2))
    return w, s


def test_deterministic():
    w1, s1 = small()
    w2, s2 = small()
    assert w1.base_facts == w2.base_facts
    assert s1 == s2


def test_templates_disjoint():
    for r in RELATIONS:
        assert not set(r.train_q) & set(r.eval_q)


def test_stream_semantics():
    w, s = small()
    led = w.base_ledger()
    overwrites = 0
    for ev in s:
        prev = led.truth(ev.key)
        if ev.source == "overwrite":
            overwrites += 1
            assert prev is not None and prev != ev.value
            assert ev.value not in led.stale(ev.key)
        else:
            assert prev is None
        assert ev.value != ev.subject
        led.append(ev)
    assert [e.t for e in s] == list(range(1, len(s) + 1))
    assert 0.15 < overwrites / len(s) < 0.35


def test_vocab_covers_everything():
    w, s = small()
    vocab = set(w.words())
    led = w.base_ledger()
    led.extend(s)
    for k in led.keys():
        v = led.truth(k)
        for p, c in restatements(k, v, 6):
            assert set((p + " " + c).split()) <= vocab
        assert set(question(k, 0).split()) <= vocab
        for d in distractors(w, k, v, 4):
            assert set(d.split()) <= vocab


def test_distractors_exclude_truth_and_are_stable():
    w, _ = small()
    k = next(iter(w.base_facts))
    v = w.base_facts[k]
    d1 = distractors(w, k, v, 5)
    assert v not in d1 and len(d1) == 5
    assert d1 == distractors(w, k, v, 5)
