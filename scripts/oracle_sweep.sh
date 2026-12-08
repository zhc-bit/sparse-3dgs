#!/usr/bin/env bash
set -euo pipefail
: "${TASK:?persistent experiment root}"
py=${PYTHON_BIN:-python}
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
mkdir -p "$TASK"/{cases,runs,logs}
for i in 0 1 2 3; do
  for prefix in c alt; do
    d="$TASK/cases/$prefix$i"
    flags=()
    if [[ $prefix == alt ]]; then flags+=(--far --empty); fi
    if [[ ! -f "$d/audit/world.json" ]]; then
      "$py" -m e1.controlled "$d" --turns "$i" --seed 23 "${flags[@]}"
    fi
    for b in 0.18 0.28 0.38 0.48; do
      out="$TASK/runs/ideal${b//./}/$prefix$i"
      mkdir -p "$out"
      echo "$(date -Is) $out"
      "$py" -m e1.run --resume --backend oracle --input "$d/input/scene.npz" \
        --world "$d/audit/world.json" --out "$out" --baseline "$b"
      "$py" -m e1.evaluate --input "$d/input/scene.npz" --world "$d/audit/world.json" \
        --run "$out" --tolerance-m 0.05
    done
  done
done
