#!/usr/bin/env bash
#SBATCH --job-name=predict-brain
#SBATCH --output=slurm-%x-%j.out
#SBATCH --error=slurm-%x-%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1

set -euo pipefail

# If your cluster requires a specific GPU partition/account, submit with:
# sbatch --partition=gpu --account=<account> scripts/train_slurm.sbatch

cd "${SLURM_SUBMIT_DIR:-$PWD}"

export JULIA_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && -z "${MODEL_KIND:-}" ]]; then
    MODELS=(gnn rnn mlp)
    if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= ${#MODELS[@]} )); then
        echo "Unsupported SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}. Use --array=0-2."
        exit 2
    fi
    export MODEL_KIND="${MODELS[$SLURM_ARRAY_TASK_ID]}"
else
    export MODEL_KIND="${MODEL_KIND:-gnn}"
fi
export NUM_SUBJECTS="${NUM_SUBJECTS:-all}"
export EPOCHS="${EPOCHS:-100}"
export LR="${LR:-0.00001}"
export TRAIN_WINDOWS="${TRAIN_WINDOWS:-1000}"
export NUM_TIMESTEPS="${NUM_TIMESTEPS:-3}"
export HIDDEN_DIM="${HIDDEN_DIM:-64}"
export DROPOUT="${DROPOUT:-0.2}"
export PLOT_SUBJECTS="${PLOT_SUBJECTS:-0}"
export USE_CUDA="${USE_CUDA:-true}"

echo "Job id: ${SLURM_JOB_ID:-local}"
echo "Node: ${SLURMD_NODENAME:-unknown}"
echo "Model: ${MODEL_KIND}"
echo "Subjects: ${NUM_SUBJECTS}"
echo "Epochs: ${EPOCHS}"
echo "Julia threads: ${JULIA_NUM_THREADS}"

if command -v module >/dev/null 2>&1; then
    # Adapt this line if your cluster uses another module name.
    module load julia || true
fi

julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. src/training.jl
