#!/usr/bin/env bash
# One worker per actual CUDA device, persistent per-crop records. Fixed order, no GT.
set -euo pipefail
umask 077
: "${TASK:?root required}" "${PYTHON_BIN:?python required}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
out="$TASK/runs/regions"
mkdir -p "$out"
IFS=, read -ra cards <<< "${CUDA_VISIBLE_DEVICES-0,1}"
[[ ${#cards[@]} -eq 2 && ${cards[0]} != "${cards[1]}" ]]
worker() {
  local slot=$1 i scan rc log
  export CUDA_VISIBLE_DEVICES=${cards[slot]}
  if ((slot==0)); then scans=(24 40); else scans=(37 106); fi
  for ((i=0; i<27; i++)); do
    for scan in "${scans[@]}"; do
      # Yield the cards between independent jobs as soon as the video weights arrive.
      if [[ -n ${CAMI2V_CKPT-} && -f $CAMI2V_CKPT && ${YIELD_VIDEO:-1} == 1 ]]; then
        echo "$(date -Is) yield $slot $i $scan" >> "$out/jobs.tsv"
        return 0
      fi
      log="$out/roi${i}_scan${scan}.log"
      echo "$(date -Is) start $slot $i $scan" >> "$out/jobs.tsv"
      if "$PYTHON_BIN" -m experiments.regions --root "$TASK" --scan "$scan" --index "$i" >> "$log" 2>&1; then
        rc=0
      else
        rc=$?
      fi
      echo "$(date -Is) exit $slot $i $scan $rc" >> "$out/jobs.tsv"
      if (( rc != 0 )); then tail -6 "$log"; fi
      if (( rc != 0 && i == 0 )); then return "$rc"; fi
    done
  done
}
echo "$(date -Is) code $(git rev-parse HEAD)" >> "$out/jobs.tsv"
worker 0 & a=$!
worker 1 & b=$!
rc=0
wait "$a" || rc=1
wait "$b" || rc=1
exit "$rc"
