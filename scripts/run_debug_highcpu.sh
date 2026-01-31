#!/bin/bash
#SBATCH --job-name=lda_rm_debug_hc
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=boost_qos_dbg
#SBATCH --gres=gpu:1
#SBATCH --output=/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing/outputs/logs/debug_%j.out
#SBATCH --error=/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing/outputs/logs/debug_%j.err
#SBATCH --account=CNHPC_1905882

# ============================================
# Debug/Quick Test Job - HIGH CPU VERSION
# Uses boost_qos_dbg for 30-minute debug partition
# 16 CPUs + 64GB RAM for faster model loading
# ============================================

set -e

# Project paths
PROJECT_ROOT="/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing"
ENV_DIR="${PROJECT_ROOT}/lda_rm_env"

echo "=== Debug/Quick Test ==="
echo "Start time: $(date)"
echo "Job ID: ${SLURM_JOB_ID}"
echo ""

# Load modules (clean venv, no cineca-ai)
module load python/3.11.7
module load cuda/12.1

# Activate environment
source "${ENV_DIR}/bin/activate"

# Set HuggingFace cache and force offline mode (compute nodes have no internet)
export HF_HOME="${PROJECT_ROOT}/models_cache"
export HF_DATASETS_CACHE="${PROJECT_ROOT}/models_cache/datasets"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Show GPU info
echo "GPU Info:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo ""

# Change to project directory
cd "${PROJECT_ROOT}"

# Quick sanity check - run B1 with minimal samples
echo "Running quick sanity check (B1 with 10 samples)..."
python track_b_deep_dive/exp_b1_correlation.py \
    --prompt goodfire \
    --num_samples 10 \
    --output debug_b1_quick.json

echo ""
echo "=== Debug Complete ==="
echo "End time: $(date)"
