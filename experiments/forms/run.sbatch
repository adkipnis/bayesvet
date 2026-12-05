#!/bin/bash
# one problem of suite 1.1 per array task on one axis, or on the null:
# the task's index into the problem list, the axis a flag.
# submit from the repo root, the log directory made, one array per axis and one for the null,
# with the paths into a MixedBench checkout:
#   mkdir -p experiments/forms/work/logs
#   for axis in null shift inflate deflate flatten sharpen heavier lighter skew \
#           permute shrink copula stuck; do
#       sbatch --array=0-999 experiments/forms/run.sbatch --axis "$axis" \
#           --problems ~/mixedbench/suite/1.1/problems.csv \
#           --references ~/mixedbench/references/1.1 --work experiments/forms/work/v2
#   done
# an extension's array adds `--size <size>` to its axis
#SBATCH --job-name=forms
#SBATCH --cpus-per-task=4
#SBATCH --mem=2G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/forms/work/logs/%A_%a.log

# no sync per task, which concurrent tasks would race on in the shared .venv:
# run `uv sync --group experiments` once through Slurm first
export UV_NO_SYNC=1
# the networks' matrix products and the forest's trees on the task's CPUs alone
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
uv run python -u experiments/forms/forms.py score --task "$SLURM_ARRAY_TASK_ID" "$@"
