#!/usr/bin/env bash
# Driver for round 2 (#9, notebooks 17 and 18) on the GPU box. From the repo root, detached:
#   nohup scripts/fastfold_driver.sh > ~/fastfold_driver.log 2>&1 &
# Waits until no other process holds the GPU (the box is shared), launches the three fastfold arms as detached
# pilot sweeps, waits until they end, then runs the eval_fastfold pilot on pfn, pfn_s1, multik and every DONE arm.
set -u
PY=.venv/bin/python
CLI="$PY -m pfn_repro.tracking.cli"
log() { echo "[$(date '+%F %T')] $*"; }
set -a; [ -f .env ] && . ./.env; set +a
RUNS=$(realpath "${PFN_REPRO_RUNS_ROOT:-runs}")
busy() { [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ]; }
log "waiting for an idle GPU"
idle=0
while [ $idle -lt 3 ]; do if busy; then idle=0; else idle=$((idle + 1)); fi; sleep 60; done  # idle for 3 minutes
log "GPU idle: launching"
launch() {
    local out; out=$($CLI sweep detached pilot experiment=fastfold "$@" 2>&1)
    echo "$out" | sed -n 's/^planned \(.*\) ([0-9]* members)$/\1/p'
}
declare -A ARM
ARM[F0]=$(launch); sleep 20
ARM[F1]=$(launch surrogate.alpha_learn=true); sleep 20
ARM[F2]=$(launch surrogate.alpha_learn=true surrogate.start=belief)
for a in F0 F1 F2; do log "$a -> ${ARM[$a]}"; done
ended() { [ -e "$1/0/DONE" ] || [ -e "$1/0/FAILED" ] || ! kill -0 "$(cat "$1/queue.pid" 2>/dev/null)" 2>/dev/null; }
sleep 300
for a in F0 F1 F2; do until ended "${ARM[$a]}"; do sleep 120; done; log "$a ended: $(grep '^step' "${ARM[$a]}/0/stdout.log" | tail -1)"; done
CKS="pfn: foldin/pilot_20261207-194224/0/checkpoint.pt, pfn_s1: foldin/pilot_20261207-194227/0/checkpoint.pt"
CKS="$CKS, multik: contract/pilot_20261209-133614/0/checkpoint.pt"
for a in F0 F1 F2; do
    m=${ARM[$a]}/0
    if [ -e "$m/DONE" ] && [ -e "$m/checkpoint.pt" ]; then CKS="$CKS, $a: $(realpath --relative-to="$RUNS" "$m")/checkpoint.pt"; else log "$a NOT DONE"; fi
done
out=$($CLI sweep detached pilot experiment=eval_fastfold "task.checkpoints={$CKS}" 2>&1)
EV=$(echo "$out" | sed -n 's/^planned \(.*\) ([0-9]* members)$/\1/p')
log "eval_fastfold -> $EV: $(echo "$out" | grep 'launched pid')"
while [ ! -e "$EV/0/DONE" ] && [ ! -e "$EV/0/FAILED" ] && kill -0 "$(cat "$EV/queue.pid" 2>/dev/null)" 2>/dev/null; do sleep 60; done
log "eval $( [ -e "$EV/0/DONE" ] && echo DONE || echo FAILED ); all done"
