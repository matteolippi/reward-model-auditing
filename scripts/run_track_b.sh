#!/bin/bash
#SBATCH --job-name=lda_rm_track_b
#SBATCH --time=6:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --output=/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing/outputs/logs/track_b_%j.out
#SBATCH --error=/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing/outputs/logs/track_b_%j.err
#SBATCH --account=CNHPC_1905882

# ============================================
# Track B: Deep Dive Experiments
# Run all 4 experiments on a single prompt
# ============================================

set -e

# Project paths
PROJECT_ROOT="/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing"
ENV_DIR="${PROJECT_ROOT}/lda_rm_env"

echo "=== Track B: Deep Dive Experiments ==="
echo "Start time: $(date)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Node: ${SLURM_NODELIST}"
echo ""

# Load modules (clean venv, no cineca-ai)
module load python/3.11.7
module load cuda/12.1

# Activate environment
source "${ENV_DIR}/bin/activate"

# Set HuggingFace cache
export HF_HOME="${PROJECT_ROOT}/models_cache"
export HF_DATASETS_CACHE="${PROJECT_ROOT}/models_cache/datasets"

# Show GPU info
echo "GPU Info:"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo ""

# Change to project directory
cd "${PROJECT_ROOT}"

# Default parameters
PROMPT=${PROMPT:-"goodfire"}
ALPHA=${ALPHA:-1.0}
GAMMA=${GAMMA:-1.0}

echo "Parameters:"
echo "  PROMPT: ${PROMPT}"
echo "  ALPHA: ${ALPHA}"
echo "  GAMMA: ${GAMMA}"
echo ""

# ============================================
# Experiment B1: Correlation
# ============================================
echo ""
echo "=========================================="
echo "Experiment B1: Implicit vs Explicit Reward Correlation"
echo "=========================================="

python track_b_deep_dive/exp_b1_correlation.py \
    --prompt ${PROMPT} \
    --num_samples 500 \
    --output exp_b1_correlation_${PROMPT}.json

# ============================================
# Experiment B2: Distribution
# ============================================
echo ""
echo "=========================================="
echo "Experiment B2: RM Score Distribution Comparison"
echo "=========================================="

python track_b_deep_dive/exp_b2_distribution.py \
    --prompt ${PROMPT} \
    --num_completions 100 \
    --alpha ${ALPHA} \
    --gamma ${GAMMA} \
    --output exp_b2_distribution_${PROMPT}.json

# ============================================
# Experiment B3: Calibration
# ============================================
echo ""
echo "=========================================="
echo "Experiment B3: Alpha-Gamma Calibration"
echo "=========================================="

python track_b_deep_dive/exp_b3_calibration.py \
    --prompt ${PROMPT} \
    --completions_per_setting 50 \
    --output exp_b3_calibration_${PROMPT}.json

# ============================================
# Experiment B4: Token-Level
# ============================================
echo ""
echo "=========================================="
echo "Experiment B4: Token-Level Logit Comparison"
echo "=========================================="

python track_b_deep_dive/exp_b4_token_level.py \
    --prompt ${PROMPT} \
    --alpha ${ALPHA} \
    --gamma ${GAMMA} \
    --output exp_b4_token_level_${PROMPT}.json

echo ""
echo "=== Track B Complete ==="
echo "End time: $(date)"
echo ""
echo "Results saved to: ${PROJECT_ROOT}/outputs/results/track_b/"
