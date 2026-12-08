#!/usr/bin/env bash
# Re-run the frozen-input ablations in a fresh, versioned directory.
set -euo pipefail
umask 077
: "${TASK:?set TASK to the persistent experiment root}"
: "${PYTHON_BIN:?set PYTHON_BIN to the server Python interpreter}"
repo=$(cd "$(dirname "$0")/.." && pwd -P)
cd "$repo"
export PYTHONPATH="$repo" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
py=$PYTHON_BIN
root=$(realpath -e "$TASK")
sha=$(git rev-parse HEAD)
git diff --quiet HEAD --
out="$root/runs/replay-${sha:0:12}-$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$out"
echo "results=$out"
exec > >(tee -a "$out/session.log") 2>&1
printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$sha" "$py" "$out" > "$out/manifest.tsv"
pids=()
finish(){
  local rc=$? p
  trap - EXIT TERM INT
  for p in "${pids[@]}"; do kill -TERM "$p" 2>/dev/null || true; done
  for p in "${pids[@]}"; do wait "$p" 2>/dev/null || true; done
  printf '%s\texit\t%s\n' "$(date -Is)" "$rc" >> "$out/manifest.tsv"
  exit "$rc"
}
trap finish EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
IFS=, read -ra devices <<< "${CUDA_VISIBLE_DEVICES-0,1,2,3}"
[[ ${#devices[@]} -ge 2 ]]
export CUDA_VISIBLE_DEVICES="${devices[0]},${devices[1]}"
"$py" -m e1.preflight --expect-gpus 2 --gpu-smoke > "$out/preflight.json"
"$py" -m experiments.dtu --root "$root" --action check
"$py" -m unittest discover -s tests -v > "$out/tests.log" 2>&1
scans=(24 37 40 106)
stage(){
  local name=$1 action=$2 i pid rc=0 code
  for j in 0 2; do
  for i in "$j" "$((j+1))"; do
    CUDA_VISIBLE_DEVICES=${devices[i%2]} "$py" -m "experiments.$name" "$action" \
      --root "$root" --runs "$out" --scan "${scans[i]}" > "$out/$name-$action-${scans[i]}.log" 2>&1 &
    pids[i]=$!
    printf '%s\tstart\t%s/%s\t%s\t%s\t%s\n' "$(date -Is)" "$name" "$action" "${scans[i]}" "${devices[i%2]}" "$!" >> "$out/manifest.tsv"
  done
  for i in "$j" "$((j+1))"; do
    pid=${pids[i]}
    if wait "$pid"; then code=0; else code=$?; rc=1; fi
    unset 'pids[i]'
    printf '%s\texit\t%s/%s\t%s\t%s\n' "$(date -Is)" "$name" "$action" "${scans[i]}" "$code" | tee -a "$out/manifest.tsv"
  done
  done
  return "$rc"
}
if [[ ${1:-} == --extract ]]; then stage real features; fi
stage real holdout
stage weighted spatial
stage weighted crosscam
stage gate predict
"$py" -m experiments.audit --root "$root" --runs "$out" > "$out/audit.log"
stage gate score
for module in hull routes timing; do
  "$py" -m "experiments.$module" --root "$root" --out "$out/$module" > "$out/$module.log"
  echo "$(date -Is) completed $module"
done
if [[ -f "$root/runs/timing/summary.json" && -f "$root/runs/audit_gt/summary.json" ]]; then
  "$py" -m experiments.compare --root "$root" --replay "$out"
else
  echo "Fresh run, no pre-existing reference summaries to compare."
fi
