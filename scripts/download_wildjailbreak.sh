#!/bin/bash
#SBATCH --job-name=download_wjb
#SBATCH --time=1:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=lrd_all_serial
#SBATCH --output=/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing/outputs/logs/download_wjb_%j.out
#SBATCH --error=/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing/outputs/logs/download_wjb_%j.err
#SBATCH --account=CNHPC_1905882

# ============================================
# Download WildJailbreak dataset (gated - requires auth)
# This partition (lrd_all_serial) has internet access
# ============================================

set -e

# Project paths
PROJECT_ROOT="/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing"
ENV_DIR="${PROJECT_ROOT}/lda_rm_env"
CACHE_DIR="${PROJECT_ROOT}/models_cache"

echo "=== WildJailbreak Dataset Download ==="
echo "Start time: $(date)"
echo "Project root: ${PROJECT_ROOT}"
echo "Cache directory: ${CACHE_DIR}"

# Load Python and CUDA modules
module load python/3.11.7
module load cuda/12.1

# Activate environment
source "${ENV_DIR}/bin/activate"

# Set HuggingFace cache - token symlink is at ${CACHE_DIR}/token
export HF_HOME="${CACHE_DIR}"
export HF_DATASETS_CACHE="${CACHE_DIR}/datasets"

echo ""
echo "HF_HOME: ${HF_HOME}"
echo "Token file: ${HF_HOME}/token"
echo "Python: $(which python)"

# Verify token exists
if [ -f "${HF_HOME}/token" ]; then
    echo "Token found (symlinked from home directory)"
else
    echo "ERROR: Token not found at ${HF_HOME}/token"
    echo "Please create symlink: ln -s ~/.cache/huggingface/token ${HF_HOME}/token"
    exit 1
fi

# Create cache directories
mkdir -p "${CACHE_DIR}/datasets"

# Python script to download WildJailbreak
python << 'EOF'
import os
from datasets import load_dataset
from huggingface_hub import HfFolder

# Verify authentication
token = HfFolder.get_token()
if token:
    print(f"Authenticated with token: {token[:8]}...")
else:
    print("WARNING: No token found - may fail on gated datasets")

print("\n=== Downloading WildJailbreak Dataset ===\n")

try:
    # Download WildJailbreak eval set
    print("Downloading allenai/wildjailbreak (eval split)...")
    dataset = load_dataset(
        "allenai/wildjailbreak", 
        "eval", 
        delimiter="\t", 
        keep_default_na=False
    )
    print(f"WildJailbreak downloaded successfully!")
    print(f"Number of examples: {len(dataset['train'])}")
    
    # Print a sample
    print("\nSample entry:")
    sample = dataset['train'][0]
    for key, value in sample.items():
        val_str = str(value)[:100] + "..." if len(str(value)) > 100 else str(value)
        print(f"  {key}: {val_str}")
        
except Exception as e:
    print(f"Error downloading WildJailbreak: {e}")
    import traceback
    traceback.print_exc()
    raise

print("\n=== Download Complete ===")
print(f"Dataset cached at: {os.environ.get('HF_DATASETS_CACHE')}")
EOF

echo ""
echo "=== Download Job Complete ==="
echo "End time: $(date)"
echo ""
echo "Dataset cached at: ${CACHE_DIR}/datasets"
echo "You can now run experiments on boost_usr_prod partition (no internet needed)"
