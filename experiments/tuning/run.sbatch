#!/bin/bash
# scores one round of one problem of suite 1.1 per array task.
# The array index picks the problem in the order of the folds in setup.json, and the rest are flags.
# Submit one array per round from the repo root, with the paths into a MixedBench checkout:
#   mkdir -p experiments/tuning/work/v2/logs
#   sbatch --array=0-999 experiments/tuning/run.sbatch --round nulls \
#       --references ~/mixedbench/references/1.1 --work experiments/tuning/work/v2
# The changes add `--candidate <name>`, one array per candidate within the bound.
#SBATCH --job-name=tuning
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/tuning/work/v2/logs/%A_%a.log

# concurrent tasks would race on syncing the shared .venv, so sync it once through Slurm first
# (`uv sync --group experiments`)
export UV_NO_SYNC=1
# a C2ST runs on one thread (tuning.THREADS), and the libraries start no more threads than that
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
uv run python -u experiments/tuning/tuning.py score --task "$SLURM_ARRAY_TASK_ID" "$@"
