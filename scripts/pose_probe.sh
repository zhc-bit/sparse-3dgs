#!/usr/bin/env bash
# Run after video inference. Each pair of workers uses the two allocated GPUs.
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
IFS=, read -ra ids <<< "${CUDA_VISIBLE_DEVICES-0,1}"
[[ ${#ids[@]} == 2 && ${ids[0]} != "${ids[1]}" ]]
for batch in "$@"; do
  [[ $batch =~ ^cami_(main|seed[0-9]+|scale025)$ ]]
  out="$TASK/runs/pose_probe_$batch"
  mkdir -p "$out"
  for i in 0 1; do
    CUDA_VISIBLE_DEVICES=${ids[i]} "$PYTHON_BIN" -m experiments.pose_probe --root "$TASK" \
        --batch "$TASK/runs/$batch" --out "$out" --slots "$i" "$((i+2))" >> "$out/worker$i.log" 2>&1 &
    p[i]=$!
  done
  rc=0
  for i in 0 1; do
    if wait "${p[i]}"; then echo "$(date -Is) $batch $i ok"; else tail "$out/worker$i.log"; rc=1; fi
  done
  ((rc==0)) || exit 1
  "$PYTHON_BIN" -m experiments.pose_table --root "$TASK" --batch "$batch"
done
