#!/bin/bash
# ============================================
# LDA-RM Experiment Environment Setup (Clean Venv)
# Run this ONCE from login node to set up environment
# ============================================

set -e

# Project paths
PROJECT_ROOT="/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing"
ENV_DIR="${PROJECT_ROOT}/lda_rm_env"
CACHE_DIR="${PROJECT_ROOT}/models_cache"

echo "=== LDA-RM Environment Setup (Clean Venv) ==="
echo "Project root: ${PROJECT_ROOT}"
echo "Environment: ${ENV_DIR}"
echo ""

# Load Python and CUDA modules (not cineca-ai to avoid conflicts)
echo "Loading modules..."
module load python/3.11.7
module load cuda/12.1

# Check Python version
PYTHON_VERSION=$(python3 --version 2>&1)
echo "Python version: ${PYTHON_VERSION}"

# Remove old environment if it exists (optional - uncomment if needed)
# if [ -d "${ENV_DIR}" ]; then
#     echo "Removing old environment..."
#     rm -rf "${ENV_DIR}"
# fi

# Create fresh virtual environment WITHOUT system-site-packages
if [ ! -d "${ENV_DIR}" ]; then
    echo ""
    echo "Creating fresh virtual environment (no system packages)..."
    python3 -m venv "${ENV_DIR}"
else
    echo ""
    echo "Virtual environment already exists at ${ENV_DIR}"
    echo "To recreate, delete it first: rm -rf ${ENV_DIR}"
fi

# Activate environment
echo ""
echo "Activating environment..."
source "${ENV_DIR}/bin/activate"

# Upgrade pip
echo ""
echo "Upgrading pip..."
pip install --upgrade pip

# Install PyTorch with CUDA 12.1 support
echo ""
echo "Installing PyTorch with CUDA 12.1..."
pip install torch --index-url https://download.pytorch.org/whl/cu121

# Verify PyTorch CUDA
echo ""
echo "Verifying PyTorch CUDA installation..."
python -c "import torch; print(f'PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}')"

# Install core dependencies
echo ""
echo "Installing core dependencies..."
pip install \
    "accelerate>=0.24.0" \
    "datasets>=2.14.0" \
    "huggingface_hub>=0.19.0" \
    "numpy>=1.24.0" \
    "scipy>=1.10.0" \
    "matplotlib>=3.7.0" \
    "seaborn>=0.12.0" \
    "tqdm>=4.65.0"

# Install transformers from git (required for OLMo-2 support)
echo ""
echo "Installing transformers from git (for OLMo-2 support)..."
pip install git+https://github.com/huggingface/transformers.git

# Verify transformers
echo ""
echo "Verifying transformers installation..."
python -c "import transformers; print(f'Transformers {transformers.__version__}')"

# Create cache directories
mkdir -p "${CACHE_DIR}"
mkdir -p "${CACHE_DIR}/datasets"

echo ""
echo "=== Setup Complete ==="
echo ""
echo "Environment created at: ${ENV_DIR}"
echo "HuggingFace cache: ${CACHE_DIR}"
echo ""
echo "To activate the environment in future sessions:"
echo "  module load python/3.11.7"
echo "  module load cuda/12.1"
echo "  source ${ENV_DIR}/bin/activate"
echo "  export HF_HOME=${CACHE_DIR}"
echo ""
echo "Next step: Submit the model download job:"
echo "  sbatch scripts/download_models.sh"
