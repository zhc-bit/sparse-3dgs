#!/usr/bin/env bash
# A cut must be complete across all scenes; never grade a partial grid.
set -euo pipefail
umask 077
: "${TASK:?root required}" "${PYTHON_BIN:?python required}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
"$PYTHON_BIN" -m unittest discover -s tests -p test_fuse_regions.py -v
for count in 9 18 27; do
  dest="$TASK/runs/fusion_$count"
  if [[ -s $dest/summary.json ]]; then continue; fi
  while true; do
    pending=0
    for ((i=0; i<count; i++)); do
      printf -v roi 'roi%02d' "$i"
      for n in 24 37 40 106; do
        if [[ ! -s $TASK/runs/regions/$roi/dtu_e1/scan$n/surface.json ]]; then
          pending=$((pending+1))
        fi
      done
    done
    if ((pending == 0)); then break; fi
    if [[ -f $TASK/logs/regions.status ]] && grep -q EXIT "$TASK/logs/regions.status"; then
      echo "$(date -Is) incomplete count=$count pending=$pending"; exit 3
    fi
    sleep 15
  done
  mkdir -p "$dest"
  for stage in predict score; do
    echo "$(date -Is) count=$count $stage"
    "$PYTHON_BIN" -m experiments.fuse_regions "$stage" --count "$count" --root "$TASK" 2>&1 | tee -a "$dest/$stage.log"
  done
done
