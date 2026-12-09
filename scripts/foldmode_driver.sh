#!/usr/bin/env bash
# Driver for the loop2 fold-mode ablation (#9, notebooks 11 and 12) on the GPU box. From the repo root, detached:
#   nohup scripts/foldmode_driver.sh <deadline ISO> > ~/foldmode_driver.log 2>&1 &
# 1. waits until no process uses the GPU;
# 2. launches one detached `pilot` sweep of experiment=foldmode per arm (append / belief / twoway / cold control);
# 3. once all have finished, the `pilot` sweep of experiment=eval_foldmode on them plus pfn, pfn_s1 and loop2.
set -u
DEADLINE=${1:?deadline, e.g. 2026-12-09T18:00}
PY=.venv/bin/python
CLI="$PY -m pfn_repro.tracking.cli"
log() { echo "[$(date '+%F %T')] $*"; }
set -a; [ -f .env ] && . ./.env; set +a
RUNS=$(realpath "${PFN_REPRO_RUNS_ROOT:-runs}")
rel() { realpath --relative-to="$RUNS" "$1"; }
planned() { sed -n 's/^planned \(.*\) ([0-9]* members)$/\1/p'; }
running() { [ ! -e "$1/0/DONE" ] && [ ! -e "$1/0/FAILED" ] && kill -0 "$(cat "$1/queue.pid" 2>/dev/null)" 2>/dev/null; }

while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
    log "GPU busy: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"; sleep 120
done
log "GPU idle"

ARMS=(append belief twoway cold)
declare -A OVR=(
    [append]="surrogate.fold_mode=append"
    [belief]="surrogate.fold_mode=belief"
    [twoway]="surrogate.fold_mode=twoway"
    [cold]="surrogate.fold_mode=append task.trainer.fold_in=false"
)
declare -A SWEEP
for a in "${ARMS[@]}"; do
    # shellcheck disable=SC2086
    out=$($CLI sweep detached pilot experiment=foldmode ${OVR[$a]} task.trainer.deadline=$DEADLINE seed=0 2>&1)
    SWEEP[$a]=$(echo "$out" | planned)
    log "$a -> ${SWEEP[$a]}: $(echo "$out" | grep 'launched pid')"
    [ -n "${SWEEP[$a]}" ] || { log "launch of $a failed: $out; all done"; exit 1; }
    sleep 2
done

log "waiting for the fine-tunes"
while :; do
    left=0
    for a in "${ARMS[@]}"; do running "${SWEEP[$a]}" && left=$((left + 1)); done
    [ "$left" = 0 ] && break
    sleep 120
done
sleep 30
CKS="pfn: foldin/pilot_20261207-194224/0/checkpoint.pt, pfn_s1: foldin/pilot_20261207-194227/0/checkpoint.pt, loop2: foldin/pilot_20261208-095454/0/checkpoint.pt"
for a in "${ARMS[@]}"; do
    m=${SWEEP[$a]}/0
    log "$a: $( [ -e "$m/DONE" ] && echo DONE || echo NOT-DONE ), last: $(grep '^step' "$m/stdout.log" 2>/dev/null | tail -1)"
    [ -e "$m/DONE" ] && [ -e "$m/checkpoint.pt" ] && CKS="$CKS, loop2_$a: $(rel "$m")/checkpoint.pt"
done
log "eval_foldmode on {$CKS}"
out=$($CLI sweep detached pilot experiment=eval_foldmode "task.checkpoints={$CKS}" 2>&1)
EVAL=$(echo "$out" | planned)
log "eval -> $EVAL: $(echo "$out" | grep 'launched pid')"
[ -n "$EVAL" ] || { log "eval launch failed: $out; eval FAILED; all done"; exit 1; }
while running "$EVAL"; do sleep 60; done
log "eval $( [ -e "$EVAL/0/DONE" ] && echo DONE || echo FAILED ); all done"
