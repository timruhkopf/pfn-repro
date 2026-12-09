#!/usr/bin/env bash
# Driver for C1/C2 (#9, notebooks 14 and 15) on the GPU box. From the repo root, detached:
#   nohup scripts/contract_driver.sh <sweep final> <sweep multik> <sweep multik_resbias> > ~/contract_driver.log 2>&1 &
# Waits until the three training sweeps (paths relative to the runs root) are DONE or FAILED, then runs the
# eval_contract pilot on pfn, pfn_s1 and every DONE arm.
set -u
PY=.venv/bin/python
CLI="$PY -m pfn_repro.tracking.cli"
log() { echo "[$(date '+%F %T')] $*"; }
set -a; [ -f .env ] && . ./.env; set +a
RUNS=$(realpath "${PFN_REPRO_RUNS_ROOT:-runs}")
declare -A ARM=([final]=$1 [multik]=$2 [multik_resbias]=$3)
ended() { [ -e "$RUNS/$1/0/DONE" ] || [ -e "$RUNS/$1/0/FAILED" ] || ! kill -0 "$(cat "$RUNS/$1/queue.pid" 2>/dev/null)" 2>/dev/null; }
log "waiting for ${ARM[*]}"
for a in "${!ARM[@]}"; do until ended "${ARM[$a]}"; do sleep 120; done; log "$a ended: $(grep '^step' "$RUNS/${ARM[$a]}/0/stdout.log" | tail -1)"; done
CKS="pfn: foldin/pilot_20261207-194224/0/checkpoint.pt, pfn_s1: foldin/pilot_20261207-194227/0/checkpoint.pt"
for a in final multik multik_resbias; do
    m=${ARM[$a]}/0
    if [ -e "$RUNS/$m/DONE" ] && [ -e "$RUNS/$m/checkpoint.pt" ]; then CKS="$CKS, $a: $m/checkpoint.pt"; else log "$a NOT DONE"; fi
done
out=$($CLI sweep detached pilot experiment=eval_contract "task.checkpoints={$CKS}" 2>&1)
EV=$(echo "$out" | sed -n 's/^planned \(.*\) ([0-9]* members)$/\1/p')
log "eval_contract -> $EV: $(echo "$out" | grep 'launched pid')"
while [ ! -e "$EV/0/DONE" ] && [ ! -e "$EV/0/FAILED" ] && kill -0 "$(cat "$EV/queue.pid" 2>/dev/null)" 2>/dev/null; do sleep 60; done
log "eval $( [ -e "$EV/0/DONE" ] && echo DONE || echo FAILED ); all done"
