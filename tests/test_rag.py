from vcon.ledger import Event, Ledger
from vcon.rag import FactStore, Query, context_prompt, run_queries


def store():
    led = Ledger()
    for t, (s, r, v) in enumerate([("Ann Vale", "friend_of", "Bo Kirr"), ("Bo Kirr", "lives_in", "Ostra"),
                                   ("Ann Vale", "lives_in", "Pell"), ("Ann Vale", "lives_in", "Dun"),
                                   ("Cy Moor", "works_as", "baker")], 1):
        led.append(Event(t, s, r, v))
    return led, FactStore(led, led.keys(), lambda k, v: f"{k[0]} {k[1].replace('_', ' ')} {v}.")


def test_entity_and_iterative_retrieval():
    led, st = store()
    q = "In what city does the friend of Ann Vale live?"
    one = st.retrieve("entity", q)
    assert any("Bo Kirr" in f for f in one) and not any("Ostra" in f for f in one)
    two = st.retrieve("iterative", q)
    assert any("Ostra" in f for f in two)
    # stale values never reach the prompt
    assert not any("Pell" in f for f in st.retrieve("full", q))


def test_bm25_finds_unnamed_subject():
    led, st = store()
    assert "Cy Moor" in st.retrieve("bm25", "Which person works as a baker?", k=1)[0]


class Echo:
    """Answers with the last fact's value: enough to test the plumbing."""
    def generate(self, prompts):
        return [p.split("Facts:\n")[-1].split("\n")[0].split()[-1].rstrip(".") if "Facts:" in p else ""
                for p in prompts]


def test_run_queries_counts_accuracy_and_tokens():
    led, st = store()
    qs = [Query("Where does Bo Kirr live?", "Ostra", "1hop")]
    assert run_queries(Echo(), qs, "Q: {q} A:")["1hop"]["acc"] == 0
    r = run_queries(Echo(), qs, "Q: {q} A:", st, "entity")["1hop"]
    assert r["acc"] == 1 and r["prompt_tokens"] > len(context_prompt([], qs[0].prompt_q, "Q: {q} A:").split())
