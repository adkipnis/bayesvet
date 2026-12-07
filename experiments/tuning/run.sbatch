#!/bin/bash
# scores one problem of a part per array task, by one classifier on one axis or on the null.
# The array index picks the problem within the part, and the rest are flags.
# Submit one array per classifier and axis from the repo root, with the paths into a MixedBench
# checkout and the array's range from the part's length in setup.json:
#   mkdir -p experiments/tuning/work/logs
#   sbatch --array=0-798 experiments/tuning/run.sbatch --part tuning \
#       --classifier sbibm-per_parameter-2 --axis null \
#       --references ~/mixedbench/references/1.1 --work experiments/tuning/work
# An extension adds `--size <size>` to the array of its axis.
#SBATCH --job-name=tuning
#SBATCH --cpus-per-task=4
#SBATCH --mem=2G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/tuning/work/logs/%A_%a.log

# concurrent tasks would race on syncing the shared .venv, so sync it once through Slurm first
# (`uv sync --group experiments`)
export UV_NO_SYNC=1
# the matrix products of the networks and the trees of the forest run on the CPUs of the task alone
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
uv run python -u experiments/tuning/tuning.py score --task "$SLURM_ARRAY_TASK_ID" "$@"
