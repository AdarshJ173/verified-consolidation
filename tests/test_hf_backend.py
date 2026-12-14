"""HF backend tests on a tiny randomly-initialised GPT-2 with a local word-level
tokenizer: no network, no downloads."""

import pytest
import torch

transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

from vcon.backends.hf import HFBackend, with_lora  # noqa: E402

WORDS = "Q: A: where does ana live ? lives in paris rome oslo .".split()


def tiny():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    vocab = {w: i for i, w in enumerate(["<pad>", "<bos>", "<eos>", "<unk>"] + WORDS)}
    t = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    t.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<bos>", eos_token="<eos>",
                                  pad_token="<pad>", unk_token="<unk>")
    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=len(vocab), n_positions=32, n_embd=32, n_layer=2, n_head=2, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
                     bos_token_id=1, eos_token_id=2, pad_token_id=0)
    return GPT2LMHeadModel(cfg), tok


def test_logprob_matches_loss_and_padding_invariant():
    m, tok = tiny()
    be = HFBackend(m, tok, device="cpu")
    p = "Q: where does ana live ? A:"
    ex = [(p, "paris"), (p, "rome oslo")]
    lp = be.seq_logprob([x for x, _ in ex], [c for _, c in ex])
    assert abs(be.loss(ex).item() - (-lp.sum().item() / 5)) < 1e-4
    alone = be.seq_logprob([p], ["paris"])
    assert torch.allclose(alone, lp[:1], atol=1e-5)


def test_learns_and_generates_with_lora():
    m, tok = tiny()
    be = HFBackend(with_lora(m, r=4), tok, device="cpu")
    n_train = sum(p.numel() for p in be.parameters())
    assert 0 < n_train < sum(p.numel() for p in m.parameters())
    opt = torch.optim.AdamW(be.parameters(), lr=1e-2)
    ex = [("Q: where does ana live ? A:", "oslo"), ("", "ana lives in oslo .")] * 4
    for _ in range(150):
        opt.zero_grad()
        be.loss(ex).backward()
        opt.step()
    assert be.generate(["Q: where does ana live ? A:"], max_new_tokens=3) == ["oslo"]


def test_trainer_callback_logs_audit_and_can_stop():
    from transformers import TrainerControl, TrainerState

    from vcon.integrations.hf_trainer import LedgerAuditCallback
    from vcon.ledger import Event, Ledger
    from vcon.schema import RelationTemplates, TemplateSchema

    m, tok = tiny()
    led = Ledger()
    led.append(Event(1, "ana", "lives_in", "paris"))
    led.append(Event(2, "ana", "lives_in", "oslo"))
    sc = TemplateSchema({"lives_in": RelationTemplates(eval=["where does {s} live ?"],
                                                       train=["{s} lives in ?"],
                                                       statements=["{s} lives in {v} ."],
                                                       values=["rome"])}, led)
    cb = LedgerAuditCallback(led, sc, tok, every_n_steps=2, stop_if_retention_below=0.5)
    st, ctl = TrainerState(), TrainerControl()
    st.global_step = 1
    cb.on_step_end(None, st, ctl, model=m)
    assert cb.history == []
    st.global_step = 2
    m.train()
    cb.on_step_end(None, st, ctl, model=m)
    assert m.training
    h = cb.history[-1]
    assert h["step"] == 2 and 0.0 <= h["vcon/retention"] <= 1.0
    assert cb.last.facts[0].stale_values == ["paris"]
    assert ctl.should_training_stop  # untrained model does not know oslo


def test_chat_template_wraps_prompts_and_drops_bos_and_space():
    m, tok = tiny()
    tok.chat_template = ("{% for m in messages %}Q: {{ m['content'] }}{% endfor %}"
                         "{% if add_generation_prompt %} A:{% endif %}")
    be = HFBackend(m, tok, device="cpu", chat=True)
    assert be.wrap("where does ana live ?") == "Q: where does ana live ? A:"
    assert be.wrap("") == ""
    ids, start = be._encode_pair("where does ana live ?", "paris")
    assert ids[0] != tok.bos_token_id
    plain = HFBackend(m, tok, device="cpu")
    pid, pstart = plain._encode_pair("Q: where does ana live ? A:", "paris")
    assert ids == pid[1:] and start == pstart - 1
    out = be.generate(["where does ana live ?"], max_new_tokens=2)
    assert len(out) == 1
