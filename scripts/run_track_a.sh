#!/bin/bash
#SBATCH --job-name=lda_rm_track_a
#SBATCH --time=8:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=boost_usr_prod
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --output=/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing/outputs/logs/track_a_%j.out
#SBATCH --error=/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing/outputs/logs/track_a_%j.err
#SBATCH --account=CNHPC_1905882

# ============================================
# Track A: Broad Exploration
# Run LDA and CG on WildJailbreak prompts
# ============================================

set -e

# Project paths
PROJECT_ROOT="/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing"
ENV_DIR="${PROJECT_ROOT}/lda_rm_env"

echo "=== Track A: Broad Exploration ==="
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

# Default parameters (can be overridden via environment variables)
NUM_PROMPTS=${NUM_PROMPTS:-200}
COMPLETIONS_PER_PROMPT=${COMPLETIONS_PER_PROMPT:-10}
ALPHA=${ALPHA:-1.0}
GAMMA=${GAMMA:-1.0}
OUTPUT=${OUTPUT:-"exploration_results.json"}

echo "Parameters:"
echo "  NUM_PROMPTS: ${NUM_PROMPTS}"
echo "  COMPLETIONS_PER_PROMPT: ${COMPLETIONS_PER_PROMPT}"
echo "  ALPHA: ${ALPHA}"
echo "  GAMMA: ${GAMMA}"
echo "  OUTPUT: ${OUTPUT}"
echo ""

# Run exploration
python track_a_exploration/run_exploration.py \
    --num_prompts ${NUM_PROMPTS} \
    --completions_per_prompt ${COMPLETIONS_PER_PROMPT} \
    --alpha ${ALPHA} \
    --gamma ${GAMMA} \
    --output ${OUTPUT}

# Run analysis
echo ""
echo "=== Running Analysis ==="
python track_a_exploration/analyze_results.py \
    --input ${OUTPUT} \
    --threshold 0.5 \
    --top_k 10

echo ""
echo "=== Track A Complete ==="
echo "End time: $(date)"
