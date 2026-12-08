#!/usr/bin/env bash
# Process complete nine-window scales. Stop between inputs when the video model arrives.
set -euo pipefail
umask 077
: "${TASK:?}" "${PYTHON_BIN:?}"
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
series=${SERIES:-context}
[[ $series == context || $series == context_spatial ]]
root="$TASK/runs/$series"
mkdir -p "$root"
IFS=, read -ra ids <<< "${CUDA_VISIBLE_DEVICES-0,1}"
[[ ${#ids[@]} == 2 && ${ids[0]} != "${ids[1]}" ]]
yield_video() { [[ ${YIELD_VIDEO:-1} == 1 && -s ${CAMI2V_CKPT-} ]]; }
worker() {
  local slot=$1 begin=$2 end=$3 i n
  export CUDA_VISIBLE_DEVICES=${ids[slot]}
  if ((slot==0)); then scans=(24 40); else scans=(37 106); fi
  for ((i=begin;i<end;i++)); do
    for n in "${scans[@]}"; do
      if yield_video; then echo "$(date -Is) video pending $i $n" >> "$root/jobs.tsv"; return 0; fi
      echo "$(date -Is) start $i $n $slot" >> "$root/jobs.tsv"
      "$PYTHON_BIN" -m experiments.context --root "$TASK" --series "$series" region --index "$i" --scan "$n" >> "$root/roi${i}_scan${n}.log" 2>&1 || { tail "$root/roi${i}_scan${n}.log"; return 1; }
      echo "$(date -Is) exit $i $n 0" >> "$root/jobs.tsv"
    done
  done
}
for c in 9 18 27; do
  if ((c > ${MAX_WINDOWS:-27})); then break; fi
  if yield_video; then exit 0; fi
  worker 0 "$((c-9))" "$c" & a=$!
  worker 1 "$((c-9))" "$c" & b=$!
  rc=0
  wait "$a" || rc=1
  wait "$b" || rc=1
  if ((rc)); then exit "$rc"; fi
  if yield_video; then exit 0; fi
  for stage in finish score; do
    echo "$(date -Is) $c $stage"
    CUDA_VISIBLE_DEVICES=${ids[0]} "$PYTHON_BIN" -m experiments.context --root "$TASK" --series "$series" "$stage" --count "$c"
  done
done
