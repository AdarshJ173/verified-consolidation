import torch

from vcon.backends.tiny import TinyBackend, TinyConfig, WordTokenizer


def backend():
    tok = WordTokenizer("Q: A: where does ana live ? lives in paris rome oslo".split())
    return TinyBackend(tok, TinyConfig(n_layer=2, d_model=64, n_head=2), seed=0)


def test_tokenizer_roundtrip():
    tok = WordTokenizer(["a", "b"])
    assert tok.decode(tok.encode("a b a")) == "a b a"
    assert tok.encode("zzz") == [tok.unk]


def test_logprob_matches_loss():
    be = backend()
    ex = [("Q: where does ana live ? A:", "paris"), ("Q: where does ana live ? A:", "rome oslo")]
    lp = be.seq_logprob([p for p, _ in ex], [c for _, c in ex])
    # tokens scored: completion + eos => 2 and 3 tokens
    loss = be.loss(ex).item()
    assert abs(loss - (-lp.sum().item() / 5)) < 1e-4


def test_padding_does_not_change_scores():
    be = backend()
    p = "Q: where does ana live ? A:"
    alone = be.seq_logprob([p], ["paris"])
    batched = be.seq_logprob([p, "ana lives in"], ["paris", "rome oslo paris"])
    assert torch.allclose(alone, batched[:1], atol=1e-5)


def test_learns_and_generates():
    be = backend()
    opt = torch.optim.AdamW(be.parameters(), lr=3e-3)
    ex = [("Q: where does ana live ? A:", "oslo"), ("", "ana lives in oslo .")] * 4
    for _ in range(60):
        opt.zero_grad()
        be.loss(ex).backward()
        opt.step()
    assert be.generate(["Q: where does ana live ? A:"]) == ["oslo"]
    sd = be.state_dict()
    be2 = TinyBackend.from_state(sd)
    assert be2.generate(["Q: where does ana live ? A:"]) == ["oslo"]
