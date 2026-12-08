#!/usr/bin/env bash
# Driver for focus A + B of the fold-in assessment (#9, notebooks 09 and 10) on the GPU box. From the repo root, detached:
#   nohup scripts/coherence_driver.sh <loopenc log> <deadline ISO> > ~/coherence_driver.log 2>&1 &
# 1. waits until the loop-encoder driver's log says "all done" and no process uses the GPU;
# 2. GPU sanity of eval_coherence on a tiny case;
# 3. in parallel: the eval_coherence pilot on the pilot references + every DONE Phase-1 loop arm, and one foldin_mart
#    pilot sweep per lam_mart in {0, 1e3, 1e4} from the pilot pfn (separate sweeps run concurrently);
# 4. once the fine-tunes are done: an eval_coherence pilot on the fine-tuned checkpoints (+ pfn as the anchor).
# The loop-encoder fine-tunes wait for notebook 08's choice of arm and are launched by hand.
set -u
LOOPLOG=${1:?loopenc driver log}
DEADLINE=${2:?deadline, e.g. 2026-12-09T06:30}
PY=.venv/bin/python
CLI="$PY -m pfn_repro.tracking.cli"
log() { echo "[$(date '+%F %T')] $*"; }
set -a; [ -f .env ] && . ./.env; set +a
RUNS=$(realpath "${PFN_REPRO_RUNS_ROOT:-runs}")
mkdir -p "$RUNS/_scratch"
rel() { realpath --relative-to="$RUNS" "$1"; }

PFN=foldin/pilot_20261207-194224/0/checkpoint.pt
REFS="pfn: $PFN, pfn_s1: foldin/pilot_20261207-194227/0/checkpoint.pt, encdec_untied: foldin/pilot_20261207-194232/0/checkpoint.pt, fixedpoint: foldin/pilot_20261207-194234/0/checkpoint.pt"
PARTNER="task.seed_partner={pfn: pfn_s1, pfn_s1: pfn}"

log "waiting for '$LOOPLOG' to say all done"
until grep -q "all done" "$LOOPLOG" 2>/dev/null; do sleep 120; done
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
    log "GPU busy: $(nvidia-smi --query-compute-apps=pid --format=csv,noheader | tr '\n' ' ')"
    sleep 120
done
log "GPU idle"

# Phase-1 arms that finished (the loopenc driver logs "<arm> -> <sweep dir>: launched ...")
CKS="$REFS"
for a in loop1 loop1_short loop2 loop3; do
    d=$(sed -n "s/^\[[^]]*\] $a -> \([^:]*\): launched.*/\1/p" "$LOOPLOG" | tail -1)
    if [ -n "$d" ] && [ -e "$d/0/DONE" ] && [ -e "$d/0/checkpoint.pt" ]; then CKS="$CKS, $a: $(rel "$d")/0/checkpoint.pt"; fi
done
log "checkpoints: {$CKS}"

log "GPU sanity of eval_coherence"
if ! $PY -m pfn_repro.main experiment=eval_coherence "task.checkpoints={$CKS}" "$PARTNER" task.dims=[1,2] \
    task.n_functions=16 task.n_test=9 "task.gap.ns=[1,5]" task.gap.half=4 task.drift.n_functions=4 "task.drift.ns=[5]" \
    task.drift.R=4 "task.drift.rs=[4]" task.drift.C=4 "task.xstar.dims=[1]" task.xstar.n_functions=4 "task.xstar.ns=[3]" \
    task.xstar.G=9 task.xstar.C=8 task.xstar.C_oracle=200 "task.cert.ns=[5]" task.cert.k_cert=16 \
    > "$RUNS/_scratch/coherence_sanity.log" 2>&1; then
    log "sanity FAILED; see $RUNS/_scratch/coherence_sanity.log; all done"; exit 1
fi
log "sanity ok"

planned() { sed -n 's/^planned \(.*\) ([0-9]* members)$/\1/p'; }
running() {  # $1 = sweep dir: 0 while its single member is neither DONE nor FAILED and its queue is alive
    [ ! -e "$1/0/DONE" ] && [ ! -e "$1/0/FAILED" ] && kill -0 "$(cat "$1/queue.pid" 2>/dev/null)" 2>/dev/null
}

out=$($CLI sweep detached pilot experiment=eval_coherence "task.checkpoints={$CKS}" "$PARTNER" 2>&1)
EVAL1=$(echo "$out" | planned)
log "eval_coherence (pretrained) -> $EVAL1: $(echo "$out" | grep 'launched pid')"
[ -n "$EVAL1" ] || log "eval launch failed: $out"
sleep 2

declare -A FT
for lam in 0 1000 10000; do
    out=$($CLI sweep detached pilot experiment=foldin_mart task.init_from=$PFN surrogate.n_layers=6 \
        task.trainer.lam_mart=$lam task.trainer.deadline=$DEADLINE seed=0 2>&1)
    FT[$lam]=$(echo "$out" | planned)
    log "foldin_mart lam=$lam -> ${FT[$lam]}: $(echo "$out" | grep 'launched pid')"
    [ -n "${FT[$lam]}" ] || log "launch of lam=$lam failed: $out"
    sleep 2
done

log "waiting for the fine-tunes"
while :; do
    left=0
    for lam in "${!FT[@]}"; do [ -n "${FT[$lam]}" ] && running "${FT[$lam]}" && left=$((left + 1)); done
    [ "$left" = 0 ] && break
    sleep 120
done
CK2="pfn: $PFN"
for lam in 0 1000 10000; do
    m=${FT[$lam]}/0
    log "lam=$lam: $( [ -e "$m/DONE" ] && echo DONE || echo NOT-DONE ), last: $(grep '^step' "$m/stdout.log" 2>/dev/null | tail -1)"
    [ -e "$m/DONE" ] && [ -e "$m/checkpoint.pt" ] && CK2="$CK2, pfn_mart$lam: $(rel "$m")/checkpoint.pt"
done
out=$($CLI sweep detached pilot experiment=eval_coherence "task.checkpoints={$CK2}" "task.seed_partner={}" 2>&1)
EVAL2=$(echo "$out" | planned)
log "eval_coherence (fine-tunes) -> $EVAL2: $(echo "$out" | grep 'launched pid')"
for e in $EVAL1 $EVAL2; do while running "$e"; do sleep 60; done; done
log "eval1 $( [ -e "$EVAL1/0/DONE" ] && echo DONE || echo FAILED ), eval2 $( [ -e "$EVAL2/0/DONE" ] && echo DONE || echo FAILED ); all done"
