#!/bin/bash
#SBATCH --job-name=convert_safetensors
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --partition=boost_usr_prod
#SBATCH --gres=gpu:1
#SBATCH --output=/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing/outputs/logs/convert_safetensors_%j.out
#SBATCH --error=/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing/outputs/logs/convert_safetensors_%j.err
#SBATCH --account=CNHPC_1905882

# ============================================
# Convert OLMo-2 models from .bin to safetensors
# One-time slow load, then fast loads forever
# ============================================

set -e

PROJECT_ROOT="/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing"
ENV_DIR="${PROJECT_ROOT}/lda_rm_env"
SAFETENSORS_DIR="${PROJECT_ROOT}/models_safetensors"

echo "=== Convert Models to Safetensors ==="
echo "Start time: $(date)"
echo "Job ID: ${SLURM_JOB_ID}"
echo "Output directory: ${SAFETENSORS_DIR}"
echo ""

# Load modules
module load python/3.11.7
module load cuda/12.1

# Activate environment
source "${ENV_DIR}/bin/activate"

# Set HuggingFace cache
export HF_HOME="${PROJECT_ROOT}/models_cache"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Create output directory
mkdir -p "${SAFETENSORS_DIR}"

cd "${PROJECT_ROOT}"

# Python script to convert models
python << 'EOF'
import os
import sys
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

PROJECT_ROOT = Path("/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing")
SAFETENSORS_DIR = PROJECT_ROOT / "models_safetensors"
sys.path.insert(0, str(PROJECT_ROOT))

from config import MODEL_IDS

# Models to convert (skip RM for now - needs custom class)
MODELS_TO_CONVERT = {
    "sft": MODEL_IDS["sft"],
    "dpo": MODEL_IDS["dpo"],
}

print(f"Device: {'cuda' if torch.cuda.is_available() else 'cpu'}")
print(f"Output directory: {SAFETENSORS_DIR}\n")

for name, model_id in MODELS_TO_CONVERT.items():
    output_path = SAFETENSORS_DIR / name
    
    print(f"\n{'='*60}")
    print(f"Converting {name}: {model_id}")
    print(f"Output: {output_path}")
    print(f"{'='*60}")
    
    # Load model (this is the slow part)
    print(f"\n[1/3] Loading model (this will be slow)...")
    import time
    start = time.time()
    
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16,
        device_map="cpu",  # Load to CPU first for saving
        trust_remote_code=True,
        local_files_only=True,
        low_cpu_mem_usage=True,
    )
    
    load_time = time.time() - start
    print(f"Model loaded in {load_time:.1f}s")
    
    # Load tokenizer
    print(f"\n[2/3] Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        local_files_only=True,
    )
    
    # Save in safetensors format
    print(f"\n[3/3] Saving as safetensors...")
    start = time.time()
    
    model.save_pretrained(
        output_path,
        safe_serialization=True,  # This forces safetensors format
    )
    tokenizer.save_pretrained(output_path)
    
    save_time = time.time() - start
    print(f"Saved in {save_time:.1f}s")
    
    # Verify safetensors files exist
    safetensor_files = list(output_path.glob("*.safetensors"))
    print(f"\nCreated {len(safetensor_files)} safetensors files:")
    for f in safetensor_files:
        size_gb = f.stat().st_size / (1024**3)
        print(f"  - {f.name}: {size_gb:.2f} GB")
    
    # Clear memory
    del model
    torch.cuda.empty_cache()
    print(f"\n{name} conversion complete!")

print("\n" + "="*60)
print("ALL CONVERSIONS COMPLETE!")
print(f"Safetensors models saved to: {SAFETENSORS_DIR}")
print("="*60)
EOF

echo ""
echo "=== Conversion Complete ==="
echo "End time: $(date)"
echo ""
echo "Next steps:"
echo "1. Update models.py to load from ${SAFETENSORS_DIR}"
echo "2. Re-run your experiments with fast safetensors loading"
