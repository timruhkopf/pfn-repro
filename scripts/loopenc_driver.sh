#!/usr/bin/env bash
# Driver for the loop-encoder follow-up (#9, notebook 08) on the GPU box. Run from the repo root, detached:
#   nohup scripts/loopenc_driver.sh <wait_pid|0> <deadline ISO> > ~/loopenc_driver.log 2>&1 &
# 1. waits until <wait_pid> has exited and no process uses the GPU;
# 2. calibrates s/step of each arm alone (scratch runs, same overrides as the launches incl. the deadline);
# 3. N = min(167000, 0.8 * (time to deadline - eval reserve) / sum of rates): the same N for every arm (a serial
#    estimate, conservative under concurrency); the trainer's deadline stops and saves any run still going;
# 4. launches one detached `pilot` sweep of experiment=foldin per arm in parallel, waits until each has finished
#    (DONE / FAILED marker or its queue process gone), then the `pilot` sweep of experiment=eval_loopenc on the new
#    checkpoints plus the pilot references.
set -u
WAIT_PID=${1:?wait pid or 0}
DEADLINE=${2:?deadline, e.g. 2026-12-09T05:45}
PY=.venv/bin/python
CLI="$PY -m pfn_repro.tracking.cli"
log() { echo "[$(date '+%F %T')] $*"; }
set -a; [ -f .env ] && . ./.env; set +a
RUNS=$(realpath "${PFN_REPRO_RUNS_ROOT:-runs}")
mkdir -p "$RUNS/_scratch"
rel() { realpath --relative-to="$RUNS" "$1"; }

# pilot references (2026-12-07, commit dfbc10c, 167k steps)
REFS="pfn: foldin/pilot_20261207-194224/0/checkpoint.pt, pfn_s1: foldin/pilot_20261207-194227/0/checkpoint.pt, encdec_untied: foldin/pilot_20261207-194232/0/checkpoint.pt, fixedpoint: foldin/pilot_20261207-194234/0/checkpoint.pt"
for r in $(echo "$REFS" | grep -o 'foldin/[^,]*checkpoint.pt'); do
    [ -e "$RUNS/$r" ] || { log "missing reference $RUNS/$r"; exit 1; }
done

ARMS=(loop1 loop1_short loop2 loop3)
declare -A OVR=(
    [loop1]="surrogate=loopenc surrogate.n_dec_layers=6 surrogate.n_loop_layers=1"
    [loop1_short]="surrogate=loopenc surrogate.n_dec_layers=6 surrogate.n_loop_layers=1 task.trainer.k_cold=[2,16]"
    [loop2]="surrogate=loopenc surrogate.n_dec_layers=6 surrogate.n_loop_layers=2"
    [loop3]="surrogate=loopenc surrogate.n_dec_layers=6 surrogate.n_loop_layers=3"
)

if [ "$WAIT_PID" != 0 ]; then
    log "waiting for pid $WAIT_PID"
    while kill -0 "$WAIT_PID" 2>/dev/null; do sleep 60; done
fi
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
    log "GPU busy: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"
    sleep 120
done
log "GPU idle; calibrating"

rate() {  # $1 = log file, $2 = first step, $3 = last step: seconds per step from the trainer's prints
    awk -v a="$2" -v b="$3" '$1=="step" && $2==a {sub(/^\(/,"",$NF); sub(/s\)$/,"",$NF); ta=$NF}
        $1=="step" && $2==b {sub(/^\(/,"",$NF); sub(/s\)$/,"",$NF); tb=$NF}
        END {if (ta=="" || tb=="") print "nan"; else print (tb-ta)/(b-a)}' "$1"
}
CAL="task.trainer.log_every=100 task.validation.every_n_steps=1000000 task.trainer.warmup_steps=10 task.trainer.deadline=$DEADLINE task.trainer.n_steps=500"
SUM=0
for a in "${ARMS[@]}"; do
    # shellcheck disable=SC2086
    $PY -m pfn_repro.main experiment=foldin ${OVR[$a]} $CAL > "$RUNS/_scratch/loopenc_cal_$a.log" 2>&1
    r=$(rate "$RUNS/_scratch/loopenc_cal_$a.log" 100 400)
    log "s/step $a: $r"
    if [ "$r" = nan ]; then log "calibration failed; see $RUNS/_scratch/loopenc_cal_$a.log"; exit 1; fi
    SUM=$(awk -v s="$SUM" -v r="$r" 'BEGIN {print s + r}')
done
CK_CAL=$(ls -td "$RUNS"/_scratch/foldin/*/ | head -1)

log "GPU sanity of eval_loopenc on a calibration checkpoint"
if ! $PY -m pfn_repro.main experiment=eval_loopenc \
    "task.checkpoints={pfn: foldin/pilot_20261207-194224/0/checkpoint.pt, loop3: $(rel "$CK_CAL")/checkpoint.pt}" \
    task.dims=[1,3] task.n_functions=16 task.n_test=20 task.context_sizes=[1,20,100] task.decision_ns=[1,20,100] \
    task.e1.k_max=16 "task.e1.ks=[1,8,16]" "task.e1.e0_ks=[8,16]" "task.e1.warm_ks=[1,4]" "task.e1.n_olds=[9,99]" \
    task.e1.k_trace=4 "task.e1.k_warms=[1,4]" "task.pairs=[[loop3@K8,pfn]]" > "$RUNS/_scratch/loopenc_cal_eval.log" 2>&1; then
    log "eval sanity FAILED; see $RUNS/_scratch/loopenc_cal_eval.log"; exit 1
fi
log "eval sanity ok"

NOW=$(date +%s); DL=$(date -d "${DEADLINE/T/ }" +%s)
N=$(awk -v t=$((DL - NOW - 2400)) -v s="$SUM" 'BEGIN {n=0.8*t/s; n=int(n/1000)*1000;
    if (n>167000) n=167000; if (n<10000) n=10000; print n}')
log "n_steps = $N for every arm (deadline $DEADLINE; serial sum of s/step $SUM)"

COMMON="experiment=foldin task.trainer.n_steps=$N task.trainer.deadline=$DEADLINE seed=0"
declare -A SWEEP
for a in "${ARMS[@]}"; do
    # shellcheck disable=SC2086
    out=$($CLI sweep detached pilot $COMMON ${OVR[$a]} 2>&1)
    SWEEP[$a]=$(echo "$out" | sed -n 's/^planned \(.*\) ([0-9]* members)$/\1/p')
    log "$a -> ${SWEEP[$a]}: $(echo "$out" | grep 'launched pid')"
    [ -n "${SWEEP[$a]}" ] || { log "launch of $a failed: $out"; exit 1; }
    sleep 2  # sweep ids have one-second resolution
done

log "waiting for the training sweeps"
while :; do
    left=0
    for a in "${ARMS[@]}"; do
        m=${SWEEP[$a]}/0
        if [ ! -e "$m/DONE" ] && [ ! -e "$m/FAILED" ] && kill -0 "$(cat "${SWEEP[$a]}/queue.pid" 2>/dev/null)" 2>/dev/null; then
            left=$((left + 1))
        fi
    done
    [ "$left" = 0 ] && break
    sleep 120
done
sleep 60
CKS="$REFS"
for a in "${ARMS[@]}"; do
    m=${SWEEP[$a]}/0
    log "$a: $( [ -e "$m/DONE" ] && echo DONE || echo NOT-DONE ), last: $(grep '^step' "$m/stdout.log" 2>/dev/null | tail -1)"
    if [ -e "$m/DONE" ] && [ -e "$m/checkpoint.pt" ]; then
        CKS="$CKS, $a: $(rel "$m")/checkpoint.pt"
    fi
done
log "eval_loopenc on {$CKS}"
out=$($CLI sweep detached pilot experiment=eval_loopenc "task.checkpoints={$CKS}" 2>&1)
EVAL=$(echo "$out" | sed -n 's/^planned \(.*\) ([0-9]* members)$/\1/p')
log "eval -> $EVAL: $(echo "$out" | grep 'launched pid')"
[ -n "$EVAL" ] || { log "eval launch failed: $out; eval FAILED; all done"; exit 1; }
while [ ! -e "$EVAL/0/DONE" ] && [ ! -e "$EVAL/0/FAILED" ] && kill -0 "$(cat "$EVAL/queue.pid" 2>/dev/null)" 2>/dev/null; do sleep 60; done
log "eval $( [ -e "$EVAL/0/DONE" ] && echo DONE || echo FAILED ); all done"
