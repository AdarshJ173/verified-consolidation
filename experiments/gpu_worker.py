"""GPU iteration worker: one pod, set up once, runs whatever the queue says.

Runs on the pod (see gpu_boot.sh). Every POLL seconds it pulls the branch,
reads experiments/gpu_queue.txt and starts any job it has not run yet, up to
PARALLEL at a time. Results (results/real) and logs (logs/) stay on the pod; the
driver copies each finished JSON off with exec-pod and commits it. Cost guards: the pod deletes itself after
IDLE_MIN minutes with nothing running or queued, and after MAX_HOURS in any case.

Queue line format (``#`` starts a comment):
    <job-id>  <args for experiments/real_model.py>
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUEUE = os.path.join(ROOT, "experiments", "gpu_queue.txt")
OUT = os.path.join(ROOT, "results", "real")
LOGS = os.path.join(ROOT, "logs")
BRANCH = os.environ.get("VCON_BRANCH", "feat/baselines")
PARALLEL = int(os.environ.get("VCON_PARALLEL", "4"))
POLL = int(os.environ.get("VCON_POLL", "60"))
IDLE_MIN = float(os.environ.get("VCON_IDLE_MIN", "15"))
MAX_HOURS = float(os.environ.get("VCON_MAX_HOURS", "5"))


def sh(cmd: str) -> int:
    return subprocess.call(cmd, shell=True, cwd=ROOT)


def self_destruct(reason: str) -> None:
    status({"state": "terminating", "reason": reason})
    pod = os.environ.get("RUNPOD_POD_ID", "")
    print(f"terminating pod {pod}: {reason}", flush=True)
    if pod:
        sh(f"runpodctl remove pod {pod}")
    sys.exit(0)


def read_queue():
    jobs = []
    if not os.path.exists(QUEUE):
        return jobs
    for line in open(QUEUE):
        line = line.split("#", 1)[0].strip()
        if line:
            jid, *args = shlex.split(line)
            jobs.append((jid, args))
    return jobs


_status: dict = {}


def status(extra: dict) -> None:
    _status.update(extra, time=time.strftime("%H:%M:%S"))
    with open(os.path.join(ROOT, "status.json"), "w") as f:
        json.dump(_status, f, indent=1)


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(LOGS, exist_ok=True)
    t_start = time.time()
    last_busy = time.time()
    running: dict = {}   # jid -> Popen
    done: dict = {}      # jid -> returncode
    # a restarted worker does not rerun jobs whose result is already on disk
    for jid, _ in read_queue():
        if any(f.startswith(jid + "-") for f in os.listdir(OUT)):
            done[jid] = 0
    while True:
        sh(f"git fetch -q origin {BRANCH} && git reset -q --hard FETCH_HEAD")
        queue = read_queue()
        for jid, p in list(running.items()):
            if p.poll() is not None:
                done[jid] = p.returncode
                del running[jid]
        pending = [(j, a) for j, a in queue if j not in done and j not in running]
        while pending and len(running) < PARALLEL:
            jid, args = pending.pop(0)
            log = open(os.path.join(LOGS, f"{jid}.log"), "w")
            cmd = [sys.executable, "experiments/real_model.py", "--tag", jid, "--out", OUT] + args
            running[jid] = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        if running or pending:
            last_busy = time.time()
        hours = (time.time() - t_start) / 3600
        status({"state": "running" if running else "idle", "running": sorted(running),
                "pending": [j for j, _ in pending], "done": done, "hours": round(hours, 2),
                "idle_min": round((time.time() - last_busy) / 60, 1),
                "commit": subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT).decode().strip()})
        if hours > MAX_HOURS:
            self_destruct(f"max {MAX_HOURS}h reached")
        if time.time() - last_busy > IDLE_MIN * 60:
            self_destruct(f"idle {IDLE_MIN} min")
        time.sleep(POLL)


if __name__ == "__main__":
    main()
