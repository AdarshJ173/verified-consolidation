import pytest

from vcon.ledger import Event, Ledger, normalize


def make():
    led = Ledger()
    led.append(Event(0, "ana", "lives_in", "Paris"))
    led.append(Event(1, "ben", "lives_in", "Rome"))
    led.append(Event(2, "ana", "lives_in", "Oslo"))
    led.append(Event(3, "ana", "lives_in", "paris."))  # moves back
    return led


def test_truth_point_in_time():
    led = make()
    k = ("ana", "lives_in")
    assert led.truth(k) == "paris."
    assert led.truth(k, t=0) == "Paris"
    assert led.truth(k, t=2) == "Oslo"
    assert led.truth(("zed", "lives_in")) is None
    assert led.truth(k, t=-1) is None


def test_stale_excludes_current_and_dedupes():
    led = make()
    k = ("ana", "lives_in")
    assert led.stale(k) == ["Oslo"]          # Paris == paris. after normalization
    assert led.stale(k, t=2) == ["Paris"]
    assert led.stale(k, t=0) == []


def test_check():
    led = make()
    k = ("ana", "lives_in")
    assert led.check(k, " PARIS ") == "correct"
    assert led.check(k, "oslo") == "stale"
    assert led.check(k, "Lima") == "wrong"
    assert led.check(("x", "y"), "a") == "unknown"


def test_keys_in_first_seen_order():
    led = make()
    assert led.keys() == [("ana", "lives_in"), ("ben", "lives_in")]
    assert led.keys(t=0) == [("ana", "lives_in")]


def test_monotone_time_enforced():
    led = make()
    with pytest.raises(ValueError):
        led.append(Event(1, "c", "r", "v"))


def test_chain_tamper_evident(tmp_path):
    led = make()
    assert led.verify_chain()
    head = led.head
    p = tmp_path / "l.jsonl"
    led.to_jsonl(str(p))
    again = Ledger.from_jsonl(str(p))
    assert again.head == head
    # tamper with one event in place
    again._events[1] = Event(1, "ben", "lives_in", "Milan")
    assert not again.verify_chain()


def test_normalize():
    assert normalize("  Hello   World. ") == "hello world"
    assert normalize("A?!") == "a"
