#!/bin/bash
# scores one problem of suite 1.1 per array task, on one axis or on the null.
# The array index picks the problem, and the axis is a flag.
# Submit one array per axis and one for the null from the repo root, with the paths into a
# MixedBench checkout:
#   mkdir -p experiments/forms/work/logs
#   for axis in null shift inflate deflate flatten sharpen heavier lighter skew \
#           permute shrink copula stuck; do
#       sbatch --array=0-999 experiments/forms/run.sbatch --axis "$axis" \
#           --problems ~/mixedbench/suite/1.1/problems.csv \
#           --references ~/mixedbench/references/1.1 --work experiments/forms/work/v3
#   done
# An extension adds `--size <size>` to the array of its axis.
#SBATCH --job-name=forms
#SBATCH --cpus-per-task=1
#SBATCH --mem=2G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/forms/work/logs/%A_%a.log

# concurrent tasks would race on syncing the shared .venv, so sync it once through Slurm first
# (`uv sync --group experiments`)
export UV_NO_SYNC=1
# a C2ST runs on one thread. More threads mostly spin between the small matrix products of the
# MLP, and its CPU seconds would count the spinning
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
uv run python -u experiments/forms/forms.py score --task "$SLURM_ARRAY_TASK_ID" "$@"
