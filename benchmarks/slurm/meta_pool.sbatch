#!/bin/bash
# Meta-learning evaluation: every POOLS-th dataset id of DIDS (offset POOL), 8 at a time, 8 cores / 16 GB each.
#   sbatch --export=ALL,DIDS=meta_dids.txt,POOL=0,POOLS=2,ENV_BIN=...,OUT=results_meta --time=04:00:00 \
#          benchmarks/slurm/meta_pool.sbatch
#SBATCH --job-name=automl_meta
#SBATCH --partition=small
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=2G
#SBATCH --output=logs/meta_%j.log
set -u
: "${ENV_BIN:?}" "${DIDS:?}" "${POOL:?}" "${POOLS:?}" "${OUT:?}"
export PATH="$ENV_BIN:$PATH"
for v in OMP_NUM_THREADS OPENBLAS_NUM_THREADS MKL_NUM_THREADS; do export $v=$SLURM_CPUS_PER_TASK; done
mkdir -p "$OUT/logs"
awk -v k="$POOL" -v n="$POOLS" '(NR - 1) % n == k' "$DIDS" |
    xargs -P "$SLURM_NTASKS" -I{} srun --exact -n 1 -c "$SLURM_CPUS_PER_TASK" --mem=16G \
        bash -c "timeout --kill-after=60 ${HARD:-2700} python benchmarks/metalearning_eval.py --did {} --out $OUT \
                 > $OUT/logs/{}.log 2>&1 || echo \"{} rc=\$?\" >> $OUT/logs/failed.txt"
