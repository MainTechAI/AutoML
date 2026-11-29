#!/bin/bash
# Dense portfolio evaluation: every POOLS-th dataset of datasets.json (offset POOL), one dataset at a time,
# configurations in parallel on the job's cores.
#   sbatch -A $PROJECT --export=ALL,ENV_BIN=/path/env/bin,POOL=0,POOLS=4 benchmarks/portfolio/collect_pool.sbatch
#SBATCH --job-name=portfolio
#SBATCH --partition=small
#SBATCH --cpus-per-task=32
#SBATCH --mem-per-cpu=2G
#SBATCH --time=12:00:00
#SBATCH --output=logs/portfolio_%j.log
set -u
export PATH="$ENV_BIN:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python - <<EOF | while read -r did; do timeout 5400 python benchmarks/portfolio/collect.py --did "$did" --workers "$SLURM_CPUS_PER_TASK"; done
import json
ds = json.load(open("benchmarks/portfolio/datasets.json"))
print("\n".join(str(d["did"]) for i, d in enumerate(ds) if i % $POOLS == $POOL))
EOF
