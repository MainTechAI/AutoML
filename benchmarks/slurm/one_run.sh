#!/bin/bash
# One benchmark run (system task fold budget) with a hard wall-clock limit; always leaves a result file.
set -u
SYS=$1 TID=$2 FOLD=$3 BUDGET=$4
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS NUMEXPR_NUM_THREADS; do
    export $v=${SLURM_CPUS_PER_TASK:-8}
done
HARD=$((BUDGET * 2 + 600))   # a system that overruns its budget this much is recorded as a timeout
ARGS=(--system "$SYS" --task "$TID" --fold "$FOLD" --budget "$BUDGET" --out "${RESULTS:-results}"
      --work "${WORK:-${TMPDIR:-/tmp}}")
LOG="${LOGDIR:-logs}/b${BUDGET}_${SYS}_${TID}_f${FOLD}.log"
mkdir -p "$(dirname "$LOG")"
echo "$(date -Is) start hard_limit=${HARD}s host=$(hostname)" > "$LOG"
T0=$SECONDS
timeout --kill-after=60 "$HARD" python benchmarks/run_benchmark.py "${ARGS[@]}" >> "$LOG" 2>&1
rc=$?
TOOK=$((SECONDS - T0))
# 124: stopped at the hard limit. 137: killed (SIGKILL). After the hard limit that is still the timeout (the run
# ignored the first signal). Before it, something else killed the run: in practice the memory limit of the job.
if [ $rc -eq 124 ] || { [ $rc -eq 137 ] && [ $TOOK -ge "$HARD" ]; }; then
    STATUS=timeout
elif [ $rc -eq 137 ]; then
    STATUS=killed_out_of_memory
elif [ $rc -ne 0 ]; then
    STATUS="crash_rc$rc"
fi
if [ $rc -ne 0 ]; then
    python benchmarks/run_benchmark.py "${ARGS[@]}" --mark-failed "$STATUS" --seconds "$TOOK" >> "$LOG" 2>&1
fi
echo "$(date -Is) done rc=$rc after ${TOOK}s" >> "$LOG"
