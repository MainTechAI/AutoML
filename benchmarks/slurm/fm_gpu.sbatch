#!/bin/bash
# Foundation models (TabPFN v2, TabICL) on one GH200 GPU: the job list runs one at a time, each with the usual
# hard limit (one_run.sh). Runs that already have a result file are skipped, so a job that hits its time limit can
# simply be submitted again.
# PAR=2 runs two at a time on the same GPU. It is faster, but the runs then share the GPU's memory and the node's:
# in the December 2026 campaign four large runs failed that way, and every timing includes the neighbour's load.
# Usage: sbatch --export=ALL,JOBS=/abs/jobs.txt,RESULTS=/abs/results fm_gpu.sbatch
#SBATCH --job-name=fm_gpu
#SBATCH --account=project_2022215
#SBATCH --partition=gpumedium
#SBATCH --gres=gpu:gh200:1
#SBATCH --cpus-per-task=16
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/project_2022215/automl_bench/gpu/fm_gpu_%j.log
set -u
GPU=/scratch/project_2022215/automl_bench/gpu
cd $GPU/code
export PATH=/projappl/project_2022215/env_tabfm_gh200/bin:$PATH
export FM_DEVICE=cuda OPENML_CACHE_DIR=/scratch/project_2022215/automl_bench/openml_cache
export HF_HOME=$GPU/hf_cache TABPFN_MODEL_CACHE_DIR=$GPU/hf_cache/tabpfn
export SLURM_CPUS_PER_TASK=8 WORK=$TMPDIR LOGDIR=${LOGDIR:-$GPU/logs_full}
export RESULTS
echo "$(date -Is) start on $(hostname) jobs=$JOBS ($(wc -l < "$JOBS") runs) results=$RESULTS par=${PAR:-1}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
( while sleep 30; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; done ) > "$GPU/gpu_usage_${SLURM_JOB_ID}.log" 2>&1 &
MON=$!
xargs -P "${PAR:-1}" -L 1 bash benchmarks/slurm/one_run.sh < "$JOBS"
kill $MON
echo "$(date -Is) done"
