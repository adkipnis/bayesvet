#!/bin/bash
# one problem of suite 1.1 per array task: the task's index into the problem list.
# submit from the repo root, the log directory made, with the paths into a MixedBench checkout:
#   mkdir -p experiments/forms/work
#   sbatch --array=0-999%100 experiments/forms/run.sbatch \
#       --problems ~/mixedbench/suite/1.1/problems.csv --references ~/mixedbench/references/1.1 \
#       --work experiments/forms/work
# the bulk arm adds `--bulk` with the work directory experiments/forms/work/bulk,
# and needs one CPU and a few minutes per task
# four CPUs and a day for the largest problems, whose network has thousands of units per layer
#SBATCH --job-name=forms
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=experiments/forms/work/%A_%a.log

# no sync per task, which concurrent tasks would race on in the shared .venv:
# run `uv sync --group experiments` once through Slurm first
export UV_NO_SYNC=1
# the network's matrix products on the task's CPUs alone
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
uv run python -u experiments/forms/forms.py score --task "$SLURM_ARRAY_TASK_ID" "$@"
