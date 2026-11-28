#!/bin/bash
# Runs every POOLS-th line of a job list (offset POOL) with up to SLURM_NTASKS runs at a time, each as an
# 8-core / 16 GB job step. Pools keep the number of Slurm jobs small (CSC limits queued jobs per project).
#
#   for k in $(seq 0 19); do
#     sbatch --export=ALL,JOBS=jobs_300.txt,POOL=$k,POOLS=20,ENV_BIN=/path/to/env/bin --time=04:00:00 \
#            benchmarks/slurm/run_pool.sbatch
#   done
# Resubmitting is safe: finished runs are skipped.
#SBATCH --job-name=automl_pool
#SBATCH --partition=small
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2G
#SBATCH --output=logs/pool_%j.log
set -u
: "${ENV_BIN:?}" "${JOBS:?}" "${POOL:?}" "${POOLS:?}"
export PATH="$ENV_BIN:$PATH"
echo "$(date -Is) pool $POOL/$POOLS of $JOBS on $(hostname)"
awk -v k="$POOL" -v n="$POOLS" '(NR - 1) % n == k' "$JOBS" |
    xargs -P "$SLURM_NTASKS" -L 1 srun --exact -n 1 -c "$SLURM_CPUS_PER_TASK" --mem=16G \
        bash benchmarks/slurm/one_run.sh
echo "$(date -Is) pool done"
