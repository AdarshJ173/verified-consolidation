#!/bin/bash
# Compute-matched kill test and fair baselines (RESULTS.md, "Kill test").
# Usage: experiments/kill_grid.sh [parallel_jobs]   (~7 CPU-min per run)
set -e
GRID=${GRID:-kill}; JOBS=${JOBS:-experiments/kill_grid.jobs}; export GRID
cd "$(dirname "$0")/.."
mkdir -p runs/logs/$GRID results/$GRID
job() {
  track=$1; tag=$2; shift 2
  seed=$(echo "$@" | grep -o 'stream-seed [0-9]*' | cut -d' ' -f2)
  [ -f "results/$GRID/$track/$tag-n1000-w0-s$seed-r0.json" ] && return 0
  python -m vcon.cli bench --events 1000 --threads 1 --out "results/$GRID/$track" --tag "$tag" "$@" \
    > "runs/logs/$GRID/$tag-s$seed.log" 2>&1
}
export -f job
xargs -P "${1:-4}" -I{} bash -c 'job {}' < "$JOBS"
