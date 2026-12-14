"""Command line.

    vcon pretrain      pretrain the synthetic-world base model
    vcon bench         run one method on the Consolidation Speedrun
    vcon report        summarise result JSONs
    vcon audit         what does a checkpoint know? (per-fact states vs a ledger; CI gate)
    vcon consolidate   write new ledger facts into a model without forgetting old ones
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import torch


def _base_model(seed: int, cache: str, steps: int):
    from .backends.tiny import TinyBackend
    from .pretrain import PretrainConfig, pretrain
    from .world import WorldConfig, make_world

    world = make_world(WorldConfig(seed=seed))
    path = os.path.join(cache, f"base-world{seed}-steps{steps}.pt")
    if os.path.exists(path):
        return world, TinyBackend.from_state(torch.load(path))
    os.makedirs(cache, exist_ok=True)
    print(f"pretraining base model (world seed {seed}, {steps} steps) -> {path}", flush=True)
    be, rep = pretrain(world, cfg=PretrainConfig(steps=steps, seed=seed))
    print(json.dumps(rep, indent=1), flush=True)
    torch.save(be.state_dict(), path)
    with open(path + ".json", "w") as f:
        json.dump(rep, f, indent=1)
    return world, be


def _code_version() -> str:
    import subprocess
    try:
        here = os.path.dirname(os.path.abspath(__file__))
        return subprocess.check_output(["git", "-C", here, "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unknown"


def cmd_pretrain(a):
    _base_model(a.world_seed, a.cache, a.steps)


def cmd_bench(a):
    from .bench import EvalConfig, run
    from .consolidate import Budget, VerifiedConfig
    from .world import StreamConfig, make_stream

    torch.set_num_threads(a.threads)
    world, be = _base_model(a.world_seed, a.cache, a.pretrain_steps)
    stream = make_stream(world, StreamConfig(n_events=a.events, seed=a.stream_seed))
    budget = Budget(steps=a.steps, batch=a.batch, rehearsal=a.rehearsal, lr=a.lr,
                    optimizer=a.optimizer, anchor=a.anchor, weight_decay=a.weight_decay,
                    kl_weight=a.kl_weight, kl_samples=a.kl_samples,
                    reset_each_update=not a.no_reset_opt)
    from .consolidate import Distill, EWC
    if a.ewc_lambda is not None:
        EWC.lam = a.ewc_lambda
    if a.distill_weight is not None:
        Distill.weight = a.distill_weight
    vcfg = None
    if a.method == "verified":
        vcfg = VerifiedConfig(verify=not a.no_verify, contrast=a.contrast and not a.no_contrast,
                              schedule=a.schedule, probe_keys=a.probe_keys, forms=a.forms,
                              sketch_dim=a.sketch_dim, alpha=a.alpha, floor=a.floor,
                              probe_every=a.probe_every)
    res = run(a.method, be, world, stream, budget=budget, eval_cfg=EvalConfig(every=a.eval_every),
              seed=a.seed, verified_cfg=vcfg)
    res.update({"world_seed": a.world_seed, "stream_seed": a.stream_seed, "tag": a.tag,
                "date": time.strftime("%Y-%m-%d"), "code": _code_version()})
    os.makedirs(a.out, exist_ok=True)
    name = a.tag or a.method
    path = os.path.join(a.out, f"{name}-n{a.events}-w{a.world_seed}-s{a.stream_seed}-r{a.seed}.json")
    with open(path, "w") as f:
        json.dump(res, f, indent=1)
    f = res["final"]
    print(f"\n{name}: Retention@{a.events} = {f['retention']:.3f}  stale={f['stale_rate']:.3f}  "
          f"locality={f['locality']:.3f}  -> {path}")


def _load_backend(spec: str, lora_r: int = 0, device=None, dtype: str = "auto", chat: bool = False):
    """``tiny:path.pt`` | ``hf:name-or-path`` (``hf:`` may be omitted)."""
    if spec.startswith("tiny:"):
        from .backends.tiny import TinyBackend
        return TinyBackend.from_state(torch.load(spec[5:]))
    from .backends.hf import HFBackend
    name = spec[3:] if spec.startswith("hf:") else spec
    return HFBackend.from_pretrained(name, lora_r=lora_r, device=device, dtype=dtype, chat=chat)


def _load_schema(a, ledger):
    if a.templates:
        from .schema import TemplateSchema
        sc = TemplateSchema.from_json(a.templates, ledger)
        if getattr(a, "match", None):
            from dataclasses import replace
            sc.relations = {k: replace(r, match=a.match) for k, r in sc.relations.items()}
        return sc
    from .world import WorldConfig, make_world
    return make_world(WorldConfig(seed=a.world_seed))


def _load_ledger(path: str):
    from .ledger import Ledger
    return Ledger.from_jsonl(path)


def cmd_audit(a):
    from .audit import AuditReport, audit, diff, gate

    torch.set_num_threads(a.threads)
    led = _load_ledger(a.ledger)
    schema = _load_schema(a, led)
    if a.chat and a.model.startswith("tiny:"):
        sys.exit("--chat needs a Hugging Face model with a chat template")
    be = _load_backend(a.model, device=a.device, dtype=a.dtype, chat=a.chat)
    if a.adapter:
        from peft import PeftModel
        be.model = PeftModel.from_pretrained(be.model, a.adapter)
    keys = led.keys(a.at)
    if a.limit:
        keys = keys[: a.limit]
    rep = audit(be, led, schema, keys=keys, t=a.at, tau=a.tau, readout=a.readout,
                meta={"model": a.model, "adapter": a.adapter, "chat": a.chat, "match": a.match,
                      "ledger": a.ledger, "at": a.at,
                      "date": time.strftime("%Y-%m-%d"), "code": _code_version()})
    print(rep.summary())
    if a.out:
        rep.save(a.out)
        print(f"-> {a.out}")
    base = AuditReport.load(a.baseline) if a.baseline else None
    if base is not None:
        d = diff(base, rep)
        print(f"vs baseline: retention {d.retention_delta:+.3f}  stale {d.stale_delta:+.3f}  "
              f"regressed={len(d.regressed)} improved={len(d.improved)} rewritten={len(d.rewritten)}  "
              f"(over facts whose truth is unchanged)")
        for k, x, y in d.regressed[: a.show]:
            print(f"  regressed  {k[0]} / {k[1]}: {x} -> {y}")
    ok, why = gate(rep, base, a.min_retention, a.max_stale, a.max_drop, a.max_regressed)
    if not ok:
        print("GATE FAILED: " + "; ".join(why))
        sys.exit(1)


def cmd_consolidate(a):
    from .audit import audit
    from .consolidate import METHODS, Budget, VerifiedConfig
    from .ledger import Ledger

    torch.manual_seed(a.seed)
    torch.set_num_threads(a.threads)
    full = _load_ledger(a.ledger)
    if not full.verify_chain():
        sys.exit(f"ledger {a.ledger}: hash chain does not verify")
    old = [e for e in full if e.t <= a.since]
    new = [e for e in full if e.t > a.since]
    if not new:
        sys.exit(f"no events after t={a.since}; nothing to consolidate")
    schema = _load_schema(a, full)
    be = _load_backend(a.model, lora_r=a.lora_r, device=a.device, dtype=a.dtype)
    budget = Budget(steps=a.steps, batch=a.batch, rehearsal=a.rehearsal, lr=a.lr,
                    optimizer=a.optimizer, anchor=a.anchor, kl_weight=a.kl_weight)
    cls = METHODS[a.method]
    kw = {"config": VerifiedConfig(contrast=a.contrast)} if a.method == "verified" else {}
    anchors = sorted({e.key for e in old})
    con = cls(be, schema, Ledger(), budget, seed=a.seed, anchors=anchors, **kw)
    con.preload(old)
    t0 = time.time()
    for i, ev in enumerate(new, 1):
        con.update(ev)
        if i % a.log_every == 0 or i == len(new):
            print(f"[{a.method}] {i}/{len(new)} updates  {time.time() - t0:.0f}s", flush=True)
    os.makedirs(a.out, exist_ok=True)
    con.ledger.to_jsonl(os.path.join(a.out, "ledger.jsonl"))
    if hasattr(be, "model") and hasattr(be.model, "save_pretrained"):
        be.model.save_pretrained(os.path.join(a.out, "model"))
        be.tok.save_pretrained(os.path.join(a.out, "model"))
    else:
        torch.save(be.state_dict(), os.path.join(a.out, "model.pt"))
    rep = audit(be, con.ledger, schema, tau=a.tau, meta={"model": a.model, "method": a.method})
    rep.save(os.path.join(a.out, "audit.json"))
    with open(os.path.join(a.out, "consolidate.json"), "w") as f:
        json.dump({"cost": vars(con.cost), "stats": getattr(con, "stats", {}), "budget": vars(budget),
                   "since": a.since, "n_new": len(new), "n_old": len(old), "ledger_head": con.ledger.head,
                   "code": _code_version()}, f, indent=1)
    print(rep.summary())
    print(f"-> {a.out}")


def cmd_report(a):
    from .report import report
    print(report(a.results))


def main(argv=None):
    p = argparse.ArgumentParser(prog="vcon", description="verified consolidation")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("pretrain", help="pretrain the base TinyGPT on the base world")
    pp.add_argument("--world-seed", type=int, default=0)
    pp.add_argument("--steps", type=int, default=1500)
    pp.add_argument("--cache", default="runs")
    pp.set_defaults(fn=cmd_pretrain)

    pb = sub.add_parser("bench", help="run one method on the Consolidation Speedrun")
    pb.add_argument("--method", default="verified",
                    choices=["naive", "replay", "sm2", "surprise", "self", "ledger", "ledger_loss",
                             "ledger_sm2", "verified", "ewc", "distill"])
    pb.add_argument("--events", type=int, default=1000)
    pb.add_argument("--world-seed", type=int, default=0)
    pb.add_argument("--stream-seed", type=int, default=0)
    pb.add_argument("--seed", type=int, default=0)
    pb.add_argument("--steps", type=int, default=4)
    pb.add_argument("--batch", type=int, default=16)
    pb.add_argument("--rehearsal", type=int, default=8)
    pb.add_argument("--lr", type=float, default=0.1)
    pb.add_argument("--optimizer", default="sgd", choices=["sgd", "adam"])
    pb.add_argument("--eval-every", type=int, default=100)
    pb.add_argument("--pretrain-steps", type=int, default=1500)
    pb.add_argument("--schedule", default="sampled", choices=["sampled", "gain", "greedy", "uniform"])
    pb.add_argument("--alpha", type=float, default=1.0)
    pb.add_argument("--floor", type=float, default=0.05)
    pb.add_argument("--sketch-dim", type=int, default=0)
    pb.add_argument("--anchor", type=int, default=0, help="slots per step replaying pretrained facts")
    pb.add_argument("--ewc-lambda", type=float, default=None)
    pb.add_argument("--distill-weight", type=float, default=None)
    pb.add_argument("--probe-keys", type=int, default=48)
    pb.add_argument("--probe-every", type=int, default=1, help="verified: re-measure margins every n updates")
    pb.add_argument("--kl-weight", type=float, default=0.0, help="KL-to-base on anchor facts")
    pb.add_argument("--kl-samples", type=int, default=8)
    pb.add_argument("--weight-decay", type=float, default=0.0)
    pb.add_argument("--no-reset-opt", action="store_true", help="keep optimizer state across updates")
    pb.add_argument("--forms", default="varied", choices=["varied", "qa"])
    pb.add_argument("--no-verify", action="store_true")
    pb.add_argument("--contrast", action="store_true", help="add the stale-contrast hinge")
    pb.add_argument("--no-contrast", action="store_true", help="(default; kept for old scripts)")
    pb.add_argument("--threads", type=int, default=4)
    pb.add_argument("--cache", default="runs")
    pb.add_argument("--out", default="results")
    pb.add_argument("--tag", default="")
    pb.set_defaults(fn=cmd_bench)

    pr = sub.add_parser("report", help="summarise result JSONs as a markdown table")
    pr.add_argument("results", nargs="+")
    pr.set_defaults(fn=cmd_report)

    def model_args(q, lora=False):
        q.add_argument("--model", required=True, help="tiny:path.pt | hf:name-or-path")
        q.add_argument("--ledger", required=True, help="ledger JSONL (vcon.Ledger.to_jsonl format)")
        q.add_argument("--templates", default="", help="relation templates JSON (vcon.schema); "
                       "omit for the synthetic world")
        q.add_argument("--world-seed", type=int, default=0)
        q.add_argument("--device", default=None)
        q.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"])
        q.add_argument("--threads", type=int, default=4)
        q.add_argument("--tau", type=float, default=1.0, help="margin (nats) separating held from fragile")

    pa = sub.add_parser("audit", help="per-fact knowledge audit of a checkpoint; optional release gate")
    model_args(pa)
    pa.add_argument("--adapter", default="", help="PEFT adapter directory to apply")
    pa.add_argument("--at", type=int, default=None, help="audit truth as of ledger time t")
    pa.add_argument("--limit", type=int, default=0)
    pa.add_argument("--out", default="")
    pa.add_argument("--baseline", default="", help="previous audit JSON to diff against")
    pa.add_argument("--min-retention", type=float, default=None)
    pa.add_argument("--max-stale", type=float, default=None)
    pa.add_argument("--max-drop", type=float, default=None, help="max retention drop vs baseline")
    pa.add_argument("--max-regressed", type=int, default=None)
    pa.add_argument("--show", type=int, default=20)
    pa.add_argument("--readout", default="generate", choices=["generate", "mcq"],
                    help="generate: greedy answer, exact/alias match; mcq: score lettered options "
                         "(recognition, easier than recall; for chatty models)")
    pa.add_argument("--chat", action="store_true",
                    help="wrap questions in the tokenizer's chat template (thinking off)")
    pa.add_argument("--match", default=None, choices=["exact", "prefix", "contains", "regex"],
                    help="override every relation's answer matching (templates file sets it per relation)")
    pa.set_defaults(fn=cmd_audit)

    pc = sub.add_parser("consolidate", help="train ledger events after --since into a model")
    model_args(pc)
    pc.add_argument("--since", type=int, required=True, help="events with t > since are new writes")
    pc.add_argument("--method", default="ledger",
                    choices=["naive", "replay", "sm2", "surprise", "self", "ledger", "ledger_loss",
                             "ledger_sm2", "verified", "ewc", "distill"])
    pc.add_argument("--contrast", action="store_true", help="add the stale-contrast hinge")
    pc.add_argument("--lora-r", type=int, default=16, help="LoRA rank for hf models (0 = full)")
    pc.add_argument("--steps", type=int, default=4)
    pc.add_argument("--batch", type=int, default=16)
    pc.add_argument("--rehearsal", type=int, default=8)
    pc.add_argument("--anchor", type=int, default=0,
                    help="rehearsal slots per step spent on old (pre --since) facts")
    pc.add_argument("--kl-weight", type=float, default=0.0,
                    help="KL-to-base penalty on old facts (0.5 was best on Qwen3; see RESULTS 0b)")
    pc.add_argument("--lr", type=float, default=0.1)
    pc.add_argument("--optimizer", default="sgd", choices=["sgd", "adam"])
    pc.add_argument("--seed", type=int, default=0)
    pc.add_argument("--log-every", type=int, default=25)
    pc.add_argument("--out", required=True)
    pc.set_defaults(fn=cmd_consolidate)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
