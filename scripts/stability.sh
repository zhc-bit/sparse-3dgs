#!/usr/bin/env bash
# Block and source-view resampling. Resume only under matching config and file hashes.
set -euo pipefail
umask 077
: "${TASK:?provide root}" "${PYTHON_BIN:?provide interpreter}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
out="$TASK/runs/stability"
mkdir -p "$out"
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES-0,1,2,3}"
[[ ${#devices[@]} -ge 4 ]]
scans=(24 37 40 106)
pids=()
trap 'for p in "${pids[@]}"; do kill -TERM "$p" 2>/dev/null || true; done; exit 143' TERM INT
echo "$(date -Is) $(git rev-parse HEAD)" >> "$out/jobs.tsv"
for i in 0 1 2 3; do
  n=${scans[i]}
  CUDA_VISIBLE_DEVICES=${devices[i]} "$PYTHON_BIN" -m experiments.stability predict \
    --root "$TASK" --scan "$n" --out "$out" --device cuda --samples 64 >> "$out/scan$n.log" 2>&1 &
  pids[i]=$!
  printf '%s\tstart\t%s\t%s\t%s\n' "$(date -Is)" "$n" "${devices[i]}" "$!" >> "$out/jobs.tsv"
done
rc=0
for i in 0 1 2 3; do
  if wait "${pids[i]}"; then code=0; else code=$?; rc=1; fi
  unset 'pids[i]'
  printf '%s\texit\t%s\t%s\n' "$(date -Is)" "${scans[i]}" "$code" | tee -a "$out/jobs.tsv"
done
[[ $rc == 0 ]] || exit "$rc"
"$PYTHON_BIN" -m experiments.stability score --root "$TASK" --out "$out"
"$PYTHON_BIN" -m experiments.report --root "$TASK" --out EXPERIMENTS.md
