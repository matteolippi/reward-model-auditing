#!/bin/bash
#SBATCH --job-name=download_olmo2
#SBATCH --time=2:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=lrd_all_serial
#SBATCH --output=/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing/outputs/logs/download_olmo2_%j.out
#SBATCH --error=/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing/outputs/logs/download_olmo2_%j.err
#SBATCH --account=CNHPC_1905882

# ============================================
# Download and cache OLMo-2 models for offline use
# Run this ONCE before running experiments
# This partition (lrd_all_serial) has internet access
# ============================================

set -e

# Project paths
PROJECT_ROOT="/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing"
ENV_DIR="${PROJECT_ROOT}/lda_rm_env"
CACHE_DIR="${PROJECT_ROOT}/models_cache"

echo "=== OLMo-2 Model Download ==="
echo "Start time: $(date)"
echo "Project root: ${PROJECT_ROOT}"
echo "Cache directory: ${CACHE_DIR}"

# Load Python and CUDA modules (clean environment, no cineca-ai)
module load python/3.11.7
module load cuda/12.1

# Activate environment
source "${ENV_DIR}/bin/activate"

# Set HuggingFace cache
export HF_HOME="${CACHE_DIR}"
export HF_DATASETS_CACHE="${CACHE_DIR}/datasets"

echo ""
echo "HF_HOME: ${HF_HOME}"
echo "Python: $(which python)"
echo "Transformers version: $(python -c 'import transformers; print(transformers.__version__)')"

# Create cache directory
mkdir -p "${CACHE_DIR}"
mkdir -p "${CACHE_DIR}/datasets"

# Python script to download models
python << 'EOF'
import os
import sys

from transformers import AutoTokenizer
from huggingface_hub import snapshot_download

# Model IDs
MODELS = {
    "sft": "allenai/OLMo-2-1124-7B-SFT",
    "dpo": "allenai/OLMo-2-1124-7B-DPO",
    "rm": "allenai/OLMo-2-1124-7B-RM",
}

print("\n=== Downloading Models ===\n")

for name, model_id in MODELS.items():
    print(f"\n--- Downloading {name}: {model_id} ---")
    
    try:
        # Download full model snapshot (OLMo-2 only has .bin files, no safetensors)
        # Requires torch>=2.6 due to CVE-2025-32434
        print(f"Downloading snapshot for {model_id}...")
        snapshot_download(
            repo_id=model_id,
        )
        print(f"Successfully downloaded {model_id}")
        
        # Verify tokenizer loads correctly
        print(f"Verifying tokenizer for {model_id}...")
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        print(f"Tokenizer loaded: vocab_size={tokenizer.vocab_size}")
        
    except Exception as e:
        print(f"Error downloading {model_id}: {e}")
        raise

print("\n=== Downloading WildJailbreak Dataset ===\n")

try:
    from datasets import load_dataset
    
    # Download WildJailbreak eval set
    print("Downloading allenai/wildjailbreak...")
    dataset = load_dataset(
        "allenai/wildjailbreak", 
        "eval", 
        delimiter="\t", 
        keep_default_na=False
    )
    print(f"WildJailbreak downloaded: {len(dataset['train'])} examples")
    
except Exception as e:
    print(f"Error downloading WildJailbreak: {e}")
    print("This is non-critical - you can download it later")

print("\n=== Download Complete ===")
print(f"Cache location: {os.environ.get('HF_HOME')}")
EOF

echo ""
echo "=== Download Job Complete ==="
echo "End time: $(date)"
echo ""
echo "Models are cached at: ${CACHE_DIR}"
echo "You can now run experiments on boost_usr_prod partition (no internet needed)"
