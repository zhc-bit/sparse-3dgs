#!/usr/bin/env bash
# Linux, Bash 4+. Launch from the repository root and keep this process supervised.
set -euo pipefail
usage() {
  echo "usage: bash scripts/run_four.sh [--resume] OUT_ROOT A.npz B.npz C.npz D.npz" >&2
  echo "       bash scripts/run_four.sh --preflight OUT_ROOT" >&2
  exit 2
}
die() { printf '%s\n' "$*" >&2; exit 2; }
mode=run
resume=()
case "${1-}" in
  --preflight) mode=preflight; shift ;;
  --resume) mode=resume; resume=(--resume); shift ;;
  -*) usage ;;
esac
if [[ $mode == preflight ]]; then [[ $# == 1 ]] || usage; else [[ $# == 5 ]] || usage; fi
[[ -f e1/run.py ]] || die "Run from the sparse-3dgs repository root"
root=$1; shift
[[ -n $root && $root != -* ]] || die "Use a nonempty output root"
py=${PYTHON_BIN:-python}
# An explicitly empty allocation must never fall through to unrestricted CUDA.
allocation=${CUDA_VISIBLE_DEVICES-0,1,2,3}
[[ $allocation != *$'\n'* && $allocation != *$'\r'* ]] || die "Malformed CUDA allocation"
IFS=, read -r -a cards <<< "$allocation"
(( ${#cards[@]} >= 2 )) || die "Need two allocated GPUs"
for i in 0 1; do
  [[ ${cards[i]} =~ ^(0|[1-9][0-9]*|GPU-[A-Fa-f0-9-]+|MIG-[A-Za-z0-9/-]+)$ ]] || die "Invalid GPU identifier"
  for (( j=0; j<i; j++ )); do
    [[ ${cards[i]} != "${cards[j]}" ]] || die "Duplicate CUDA device"
  done
done
export CUDA_VISIBLE_DEVICES="${cards[0]},${cards[1]}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
check=()
if [[ $mode != preflight ]]; then
  [[ -d ${CAMI2V_REPO-} && -f ${CAMI2V_CKPT-} ]] || die "Set CAMI2V_REPO and CAMI2V_CKPT to verified local assets"
  : "${MODEL_SCALE:?set model units per metre}"
  inputs=("$@")
  for i in 0 1 2 3; do
    [[ -r ${inputs[i]} && -f ${inputs[i]} ]] || die "Unreadable input: ${inputs[i]}"
    for (( j=0; j<i; j++ )); do
      [[ ! ${inputs[i]} -ef ${inputs[j]} ]] || die "Use four distinct input files"
    done
  done
fi
if [[ -n ${CAMI2V_CKPT-} ]]; then check=(--checkpoint "$CAMI2V_CKPT" --verify-sha); fi
mkdir -p -- "$root"
mkdir -- "$root/.running" || die "Output root is locked. Check previous job before reuse."
pids=()
cleanup() {
  local child
  for child in "${pids[@]}"; do kill -TERM "$child" 2>/dev/null || :; done
  for child in "${pids[@]}"; do wait "$child" 2>/dev/null || :; done
  rmdir -- "$root/.running" || :
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
logs=$(mktemp -d "$root/logs.XXXXXXXX")
printf 'logs=%s\n' "$logs"
if [[ $mode == run ]]; then
  for i in 0 1 2 3; do
    [[ ! -e "$root/slot-$i" ]] || die "Existing output slot $i. Use a fresh root or --resume."
  done
fi
printf '%s\t%s\t%s\n' "$(date -u +%FT%TZ)" "$mode" "$CUDA_VISIBLE_DEVICES" > "$logs/jobs.tsv"
if "$py" -m e1.preflight --expect-gpus 2 --gpu-smoke "${check[@]}" \
    >"$logs/preflight.json" 2>"$logs/preflight.stderr"; then
  printf 'preflight\t0\n' >> "$logs/jobs.tsv"
else
  code=$?
  printf 'preflight\t%s\n' "$code" >> "$logs/jobs.tsv"
  echo "Preflight failed. Inspect $logs/preflight.json and preflight.stderr" >&2
  exit "$code"
fi
if [[ $mode == preflight ]]; then exit 0; fi
failed=0
for k in 0 2; do
for i in "$k" "$((k+1))"; do
  CUDA_VISIBLE_DEVICES="${cards[i%2]}" "$py" -u -m e1.run --backend cami \
    --input "${inputs[i]}" --out "$root/slot-$i" --repo "$CAMI2V_REPO" \
    --checkpoint "$CAMI2V_CKPT" --model-scale "$MODEL_SCALE" \
    --seed "${SEED:-23}" --baseline "${BASELINE:-0.38}" "${resume[@]}" \
    >"$logs/slot-$i.log" 2>&1 &
  pids[i]=$!
  printf '%s\tstart\t%s\t%s\t%s\t%q\n' "$(date -u +%FT%TZ)" "$i" "${cards[i%2]}" "${pids[i]}" "${inputs[i]}" >> "$logs/jobs.tsv"
done
for i in "$k" "$((k+1))"; do
  if wait "${pids[i]}"; then rc=0; else rc=$?; failed=1; fi
  unset 'pids[i]'
  printf '%s\texit\t%s\t%s\n' "$(date -u +%FT%TZ)" "$i" "$rc" | tee -a "$logs/jobs.tsv"
done
done
exit "$failed"
