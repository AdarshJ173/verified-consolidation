import json

import pytest
import torch

from vcon.audit import AuditReport, FactAudit, audit, diff, gate
from vcon.backends.tiny import TinyBackend, TinyConfig, WordTokenizer
from vcon.consolidate import METHODS, Budget, VerifiedConfig
from vcon.ledger import Event, Ledger
from vcon.schema import RelationTemplates, TemplateSchema

TEMPLATES = {
    "headquartered_in": RelationTemplates(
        eval=["Where is {s} headquartered?", "Which city hosts the head office of {s}?"],
        train=["In which city is {s} based?"],
        statements=["{s} is headquartered in {v}.", "The head office of {s} is in {v}."],
        values=["Oslo"],
    ),
    "ceo": RelationTemplates(
        eval=["Who runs {s}?"],
        train=["Who is the chief executive of {s}?"],
        statements=["{s} is led by {v}."],
    ),
}


def make_ledger():
    led = Ledger()
    led.append(Event(1, "Halcyon", "headquartered_in", "Lisbon", "filing-1"))
    led.append(Event(1, "Brightwell", "headquartered_in", "Nairobi", "filing-2"))
    led.append(Event(2, "Halcyon", "ceo", "Ada Okafor", "press"))
    led.append(Event(3, "Halcyon", "headquartered_in", "Porto", "filing-3"))
    return led


def tiny_for(led, schema):
    words = set()
    for k in led.keys():
        for i in range(2):
            words.update(schema.question(k, i, "eval").split())
            words.update(schema.question(k, i, "train").split())
        for p, c in schema.train_forms(k, led.truth(k), 4):
            words.update((p + " " + c).split())
    for e in led:
        words.update(e.value.split())
    words.update(["Oslo"])
    return TinyBackend(WordTokenizer(sorted(words)), TinyConfig(n_layer=1, d_model=32, n_head=2), seed=0)


def test_template_schema_rejects_overlapping_templates():
    with pytest.raises(ValueError):
        TemplateSchema({"r": RelationTemplates(eval=["Who is {s}?"], train=["who is {s}?"])})


def test_template_schema_distractors_are_type_correct_and_exclude_truth():
    led = make_ledger()
    sc = TemplateSchema(TEMPLATES, led)
    d = sc.distractors(("Halcyon", "headquartered_in"), "Porto", 5)
    assert "Porto" not in d
    assert set(d) <= {"Lisbon", "Nairobi", "Oslo"}
    assert "Ada Okafor" not in d
    assert d == sc.distractors(("Halcyon", "headquartered_in"), "Porto", 5)  # deterministic


def test_schema_from_json(tmp_path):
    p = tmp_path / "t.json"
    p.write_text(json.dumps({k: vars(v) for k, v in TEMPLATES.items()}))
    sc = TemplateSchema.from_json(str(p), make_ledger())
    assert sc.question(("Halcyon", "ceo"), 0) == "Q: Who runs Halcyon? A:"


def test_audit_reports_every_fact_with_stale_values():
    torch.manual_seed(0)
    led = make_ledger()
    sc = TemplateSchema(TEMPLATES, led)
    be = tiny_for(led, sc)
    rep = audit(be, led, sc)
    assert rep.n_facts == 3
    assert sum(rep.states.values()) == 3
    f = rep.by_key()[("Halcyon", "headquartered_in")]
    assert f.truth == "Porto" and f.stale_values == ["Lisbon"]
    assert rep.ledger_head == led.head


def test_consolidate_on_template_schema_learns_new_fact():
    torch.manual_seed(0)
    led = make_ledger()
    sc = TemplateSchema(TEMPLATES, led)
    be = tiny_for(led, sc)
    con = METHODS["verified"](be, sc, Ledger(), Budget(steps=40, lr=0.05, optimizer="adam"),
                              anchors=[("Brightwell", "headquartered_in")],
                              config=VerifiedConfig(contrast=True))
    old = [e for e in led if e.t <= 2]
    con.preload(old)
    con.update([e for e in led if e.t > 2][0])
    assert con.ledger.truth(("Halcyon", "headquartered_in")) == "Porto"
    rep = audit(be, con.ledger, sc, keys=[("Halcyon", "headquartered_in")])
    assert rep.facts[0].margin > 0  # Porto now beats the stale Lisbon


def _rep(states, truths=None):
    facts = [FactAudit(f"s{i}", "r", (truths or {}).get(i, "v"), [], st, 1.0,
                       1.0 if st in ("held", "fragile") else 0.0, ["v"], ["correct"])
             for i, st in enumerate(states)]
    n = len(facts)
    return AuditReport("h", n, sum(f.recall for f in facts) / n, 0.0, {}, 0.0, 1.0, facts)


def test_diff_ignores_rewritten_facts_and_gate_fails_on_drop():
    base = _rep(["held", "held", "held", "held"])
    cur = _rep(["held", "lost", "latent", "lost"], truths={3: "new"})
    d = diff(base, cur)
    assert [k[0] for k, _, _ in d.regressed] == ["s1", "s2"]
    assert d.rewritten == [("s3", "r")]
    assert d.retention_delta == pytest.approx(-2 / 3)
    ok, why = gate(cur, base, max_retention_drop=0.1)
    assert not ok and "dropped" in why[0]
    ok, _ = gate(cur, base, max_regressed=2)
    assert ok
