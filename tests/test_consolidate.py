import pytest
import torch

from vcon.backends.tiny import TinyBackend, TinyConfig, WordTokenizer
from vcon.consolidate import METHODS, Budget, Verified, VerifiedConfig
from vcon.ledger import normalize
from vcon.world import StreamConfig, WorldConfig, make_stream, make_world


def setup(n=40):
    w = make_world(WorldConfig(seed=5, n_base=30, n_reserve=200))
    s = make_stream(w, StreamConfig(n_events=n, p_overwrite=0.4, p_overwrite_base=0.0, seed=1))
    be = TinyBackend(WordTokenizer(w.words()), TinyConfig(n_layer=1, d_model=32, n_head=2), seed=0)
    return w, s, be


@pytest.mark.parametrize("name", sorted(METHODS))
def test_equal_budget_and_runs(name):
    w, s, be = setup(20)
    b = Budget(steps=2, batch=8, rehearsal=4)
    con = METHODS[name](be, w, w.base_ledger(), b, seed=0)
    for ev in s:
        con.update(ev)
    assert con.cost.train_steps == 2 * len(s)
    assert con.cost.train_examples == 8 * 2 * len(s)


@pytest.mark.parametrize("name", ["ledger", "verified"])
def test_never_trains_stale_values(name):
    w, s, be = setup(40)
    con = METHODS[name](be, w, w.base_ledger(), Budget(steps=2, batch=8, rehearsal=4), seed=0)
    seen = []
    orig = be.loss

    def spy(batch):
        seen.append([(p, c) for p, c in batch])
        return orig(batch)

    be.loss = spy
    for ev in s:
        n0 = len(seen)
        con.update(ev)
        led = con.ledger
        stale_texts = {}
        for k in con.stream_keys:
            for st in led.stale(k):
                stale_texts.setdefault(k[0], set()).add(normalize(st))
        for batch in seen[n0:]:
            for p, c in batch:
                text = normalize(p + " " + c)
                for subj, olds in stale_texts.items():
                    if subj.lower() in text:
                        for k in con.stream_keys:
                            if k[0] == subj and led.truth(k) and normalize(led.truth(k)) in text:
                                break
                        else:
                            # subject mentioned but no current value of it present: must not be stale
                            for o in olds:
                                assert not text.endswith(" " + o) and not text.endswith(" " + o + " ."), (text, o)


def test_verified_corrects_wrong_answers():
    # with the contrast term on, generations are needed to decide which stale pairs to push down
    w, s, be = setup(30)
    con = Verified(be, w, w.base_ledger(), Budget(steps=2, batch=8, rehearsal=4), seed=0,
                   config=VerifiedConfig(contrast=True))
    for ev in s:
        con.update(ev)
    # an untrained tiny model is mostly wrong: verification must have failed and corrected
    assert con.stats["verified_fail"] > 0
    assert con.cost.generations > 0 and con.cost.probe_pairs > 0


def test_verified_skips_dead_generations():
    # without contrast the check cannot change a target (THEORY 7.1): no generation is spent
    w, s, be = setup(20)
    con = Verified(be, w, w.base_ledger(), Budget(steps=2, batch=8, rehearsal=4), seed=0)
    for ev in s:
        con.update(ev)
    assert con.cost.generations == 0


def test_kl_to_base_zero_at_start_and_grows():
    w, s, be = setup(4)
    ex = [(w.words()[0], w.words()[1])]
    assert float(be.kl_to_base(ex)) < 1e-6
    con = METHODS["naive"](be, w, w.base_ledger(), Budget(steps=2, batch=8, rehearsal=4), seed=0)
    for ev in s:
        con.update(ev)
    assert float(be.kl_to_base(ex)) > 0


def test_kl_weight_counts_cost():
    w, s, be = setup(4)
    b = Budget(steps=2, batch=8, rehearsal=4, kl_weight=1.0, kl_samples=4)
    con = METHODS["ledger"](be, w, w.base_ledger(), b, seed=0)
    for ev in s:
        con.update(ev)
    assert con.cost.kl_examples == 4 * 2 * len(s)
    assert con.cost.fwd_equiv > 3 * con.cost.train_examples and con.cost.wall_sec > 0


def test_probe_every_skips_probes():
    w, s, be = setup(12)
    costs = []
    for pe in (1, 4):
        con = Verified(be, w, w.base_ledger(), Budget(steps=1, batch=8, rehearsal=4), seed=0,
                       config=VerifiedConfig(probe_every=pe))
        for ev in s:
            con.update(ev)
        costs.append(con.cost.probe_pairs)
    assert 0 < costs[1] < costs[0]
