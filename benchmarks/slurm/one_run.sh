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
timeout --kill-after=60 "$HARD" python benchmarks/run_benchmark.py "${ARGS[@]}" >> "$LOG" 2>&1
rc=$?
if [ $rc -eq 124 ] || [ $rc -eq 137 ]; then
    python benchmarks/run_benchmark.py "${ARGS[@]}" --mark-failed timeout_or_oom >> "$LOG" 2>&1
elif [ $rc -ne 0 ]; then
    python benchmarks/run_benchmark.py "${ARGS[@]}" --mark-failed "crash_rc$rc" >> "$LOG" 2>&1
fi
echo "$(date -Is) done rc=$rc" >> "$LOG"
