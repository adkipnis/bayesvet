#!/bin/bash
# scores one round of one problem of suite 1.1 per array task.
# The array index picks the problem in the order of the folds in the tuning's setup.json, and the
# rest are flags. Task 359, the problem the tuning dropped, stays out of every array.
# Submit one array per round from the repo root, with the paths into a MixedBench checkout:
#   mkdir -p experiments/ensemble/logs
#   sbatch --array=0-358,360-999 experiments/ensemble/run.sbatch --round main \
#       --references ~/mixedbench/references/1.1 --work experiments/ensemble/work
#SBATCH --job-name=ensemble
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=6:00:00
#SBATCH --output=experiments/ensemble/logs/%A_%a.log

# concurrent tasks would race on syncing the shared .venv, so sync it once through Slurm first
# (`uv sync --group experiments`)
export UV_NO_SYNC=1
# a C2ST runs on one thread (tuning.THREADS), and the libraries start no more threads than that
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
uv run python -u experiments/ensemble/ensemble.py score --task "$SLURM_ARRAY_TASK_ID" "$@"
