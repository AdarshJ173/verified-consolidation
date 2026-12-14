#!/bin/bash
# Reproduce RESULTS.md: every line of final_grid.jobs is one 1000-update run.
# Usage: experiments/final_grid.sh [parallel_jobs]   (~4 CPU-hours total)
set -e
cd "$(dirname "$0")/.."
mkdir -p runs/logs/final results/final
job() {
  track=$1; tag=$2; shift 2
  seed=$(echo "$@" | grep -o 'stream-seed [0-9]*' | cut -d' ' -f2)
  [ -f "results/final/$track/$tag-n1000-w0-s$seed-r0.json" ] && return 0
  python -m vcon.cli bench --events 1000 --threads 1 --out "results/final/$track" --tag "$tag" "$@" \
    > "runs/logs/final/$tag-s$seed.log" 2>&1
}
export -f job
python -m vcon.cli pretrain --world-seed 0 --steps 1500   # cached after the first run
xargs -P "${1:-4}" -I{} bash -c 'job {}' < experiments/final_grid.jobs
python -m vcon.cli report "results/final/*/*.json"
