#!/usr/bin/env bash
# Overnight driver for the fold-in pilot (#9) on the GPU box. Run from the repo root, detached:
#   nohup scripts/foldin_overnight.sh <wait_pid|0> <deadline ISO> > ~/foldin_overnight.log 2>&1 &
# 1. waits until <wait_pid> has exited and no process uses the GPU (other people's / sessions' jobs);
# 2. calibrates s/step of pfn and fixedpoint alone (scratch runs), then a tiny GPU eval_foldin on those;
# 3. N = 0.8 * (time to deadline) / (4 r_pfn + r_fp), the same N for all five runs (serial-GPU estimate, so
#    conservative under concurrency); the trainer's deadline stops and saves any run that is still going;
# 4. launches five detached `pilot` sweeps of experiment=foldin in parallel, waits for them, then the
#    `pilot` sweep of experiment=eval_foldin on their checkpoints.
# Every launch goes through the tracking CLI (provenance, frozen code); this script only sequences them.
set -u
WAIT_PID=${1:?wait pid or 0}
DEADLINE=${2:?deadline, e.g. 2026-12-08T05:45}
PY=.venv/bin/python
CLI="$PY -m pfn_repro.tracking.cli"
log() { echo "[$(date '+%F %T')] $*"; }
set -a; [ -f .env ] && . ./.env; set +a
RUNS=$(realpath "${PFN_REPRO_RUNS_ROOT:-runs}")
mkdir -p "$RUNS/_scratch"
rel() { realpath --relative-to="$RUNS" "$1"; }  # a path relative to the runs root (eval_foldin's convention)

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
CAL="task.trainer.log_every=100 task.validation.every_n_steps=1000000 task.trainer.warmup_steps=10 task.trainer.deadline=$DEADLINE"  # exercises the same overrides as the launches
$PY -m pfn_repro.main experiment=foldin surrogate=pfn surrogate.n_layers=6 task.trainer.n_steps=1100 $CAL > "$RUNS/_scratch/foldin_cal_pfn.log" 2>&1
CK_PFN=$(ls -td "$RUNS"/_scratch/foldin/*/ | head -1)
$PY -m pfn_repro.main experiment=foldin surrogate=fixedpoint surrogate.n_dec_layers=6 task.trainer.n_steps=500 $CAL > "$RUNS/_scratch/foldin_cal_fp.log" 2>&1
CK_FP=$(ls -td "$RUNS"/_scratch/foldin/*/ | head -1)
R_PFN=$(rate "$RUNS/_scratch/foldin_cal_pfn.log" 100 1000)
R_FP=$(rate "$RUNS/_scratch/foldin_cal_fp.log" 100 400)
log "s/step: pfn $R_PFN, fixedpoint $R_FP (scratch runs $CK_PFN, $CK_FP)"
if [ "$R_PFN" = nan ] || [ "$R_FP" = nan ]; then log "calibration failed; see $RUNS/_scratch/foldin_cal_*.log"; exit 1; fi

log "GPU sanity of eval_foldin on the calibration checkpoints"
REL_PFN=$(rel "$CK_PFN")/; REL_FP=$(rel "$CK_FP")/
if ! $PY -m pfn_repro.main experiment=eval_foldin \
    "task.checkpoints={pfn: ${REL_PFN}checkpoint.pt, fixedpoint: ${REL_FP}checkpoint.pt}" \
    task.dims=[1,3] task.n_functions=16 task.n_test=20 task.context_sizes=[1,20,100] task.decision_ns=[1,20,100] \
    task.e1.k_max=16 "task.e1.ks=[1,8,16]" "task.e1.n_olds=[9,99]" task.e1.k_trace=4 "task.e1.k_warms=[1,4]" \
    "task.pairs=[[fixedpoint@K8,pfn]]" > "$RUNS/_scratch/foldin_cal_eval.log" 2>&1; then
    log "eval sanity FAILED; see $RUNS/_scratch/foldin_cal_eval.log"; exit 1
fi
log "eval sanity ok: $(tail -2 "$RUNS/_scratch/foldin_cal_eval.log" | head -1)"

NOW=$(date +%s); DL=$(date -d "${DEADLINE/T/ }" +%s)
N=$(awk -v t=$((DL - NOW - 600)) -v a="$R_PFN" -v b="$R_FP" 'BEGIN {n=0.8*t/(4*a+b); n=int(n/1000)*1000;
    if (n>300000) n=300000; if (n<10000) n=10000; print n}')
log "n_steps = $N for every run (deadline $DEADLINE)"

COMMON="experiment=foldin task.trainer.n_steps=$N task.trainer.deadline=$DEADLINE"
declare -A SWEEP
launch() {  # name, overrides...
    local name=$1; shift
    local out
    out=$($CLI sweep detached pilot $COMMON "$@" 2>&1)
    SWEEP[$name]=$(echo "$out" | sed -n 's/^planned \(.*\) ([0-9]* members)$/\1/p')
    log "$name -> ${SWEEP[$name]}: $(echo "$out" | grep 'launched pid')"
    sleep 2  # sweep ids have one-second resolution
}
launch pfn surrogate=pfn surrogate.n_layers=6 seed=0
launch pfn_s1 surrogate=pfn surrogate.n_layers=6 seed=1
launch encdec_tied surrogate=encdec_tied surrogate.n_layers=6 seed=0
launch encdec_untied surrogate=encdec_untied surrogate.n_layers=6 seed=0
launch fixedpoint surrogate=fixedpoint surrogate.n_dec_layers=6 seed=0

[ "${#SWEEP[@]}" = 5 ] || { log "only ${#SWEEP[@]} sweeps planned"; exit 1; }
for name in "${!SWEEP[@]}"; do
    [ -n "${SWEEP[$name]}" ] || { log "launch of $name failed"; exit 1; }
done
log "waiting for the five training sweeps"
while :; do
    left=0
    for name in "${!SWEEP[@]}"; do
        m=${SWEEP[$name]}/0
        # finished: DONE / FAILED marker, or the sweep's queue process has exited (e.g. a MISSING member)
        if [ ! -e "$m/DONE" ] && [ ! -e "$m/FAILED" ] && kill -0 "$(cat "${SWEEP[$name]}/queue.pid" 2>/dev/null)" 2>/dev/null; then
            left=$((left + 1))
        fi
    done
    [ "$left" = 0 ] && break
    sleep 120
done
sleep 60  # let a queue that just exited write its marker
CKS=""
for name in pfn pfn_s1 encdec_tied encdec_untied fixedpoint; do
    m=${SWEEP[$name]}/0
    log "$name: $( [ -e "$m/DONE" ] && echo DONE || echo NOT-DONE ), $(grep -c '' "$m/stdout.log" 2>/dev/null) log lines"
    if [ -e "$m/DONE" ] && [ -e "$m/checkpoint.pt" ]; then
        CKS="$CKS${CKS:+, }$name: $(rel "$m")/checkpoint.pt"
    fi
done
[ -n "$CKS" ] || { log "no DONE training member; eval FAILED; all done"; exit 1; }
log "eval_foldin on {$CKS}"
out=$($CLI sweep detached pilot experiment=eval_foldin "task.checkpoints={$CKS}" 2>&1)
EVAL=$(echo "$out" | sed -n 's/^planned \(.*\) ([0-9]* members)$/\1/p')
log "eval -> $EVAL: $(echo "$out" | grep 'launched pid')"
while [ ! -e "$EVAL/0/DONE" ] && [ ! -e "$EVAL/0/FAILED" ] && kill -0 "$(cat "$EVAL/queue.pid" 2>/dev/null)" 2>/dev/null; do sleep 60; done
log "eval $( [ -e "$EVAL/0/DONE" ] && echo DONE || echo FAILED ); all done"
