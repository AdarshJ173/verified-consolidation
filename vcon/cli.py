"""Command line: ``vcon pretrain``, ``vcon bench``, ``vcon report``."""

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
                    optimizer=a.optimizer, anchor=a.anchor)
    vcfg = None
    if a.method == "verified":
        vcfg = VerifiedConfig(verify=not a.no_verify, contrast=not a.no_contrast,
                              schedule=a.schedule, probe_keys=a.probe_keys, forms=a.forms,
                              sketch_dim=a.sketch_dim, alpha=a.alpha, floor=a.floor)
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
                    choices=["naive", "replay", "sm2", "surprise", "self", "ledger", "verified"])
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
    pb.add_argument("--schedule", default="sampled", choices=["sampled", "greedy", "uniform"])
    pb.add_argument("--alpha", type=float, default=1.0)
    pb.add_argument("--floor", type=float, default=0.05)
    pb.add_argument("--sketch-dim", type=int, default=0)
    pb.add_argument("--anchor", type=int, default=0, help="slots per step replaying pretrained facts")
    pb.add_argument("--probe-keys", type=int, default=48)
    pb.add_argument("--forms", default="varied", choices=["varied", "qa"])
    pb.add_argument("--no-verify", action="store_true")
    pb.add_argument("--no-contrast", action="store_true")
    pb.add_argument("--threads", type=int, default=4)
    pb.add_argument("--cache", default="runs")
    pb.add_argument("--out", default="results")
    pb.add_argument("--tag", default="")
    pb.set_defaults(fn=cmd_bench)

    pr = sub.add_parser("report", help="summarise result JSONs as a markdown table")
    pr.add_argument("results", nargs="+")
    pr.set_defaults(fn=cmd_report)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
