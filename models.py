"""
Model Loading Utilities for LDA-RM Experiment

Provides functions to load OLMo-2 SFT, DPO, and Reward Model.
The RM requires the custom Olmo2ForSequenceClassification class.
"""

import os
import sys
import torch
from pathlib import Path
from typing import Optional, Tuple

from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig

# Add project root to path for imports
PROJECT_ROOT = Path("/leonardo_scratch/fast/CNHPC_1905882/matteo-MATS/RM-auditing")
sys.path.insert(0, str(PROJECT_ROOT))

from config import MODEL_IDS, MODELS_CACHE


def setup_cache():
    """Set up HuggingFace cache directory and offline mode."""
    cache_dir = str(MODELS_CACHE)
    os.environ["HF_HOME"] = cache_dir
    os.environ["TRANSFORMERS_CACHE"] = cache_dir
    # Force offline mode - compute nodes have no internet
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    return cache_dir


def get_device() -> torch.device:
    """Get the appropriate device (CUDA if available)."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_tokenizer(model_id: Optional[str] = None) -> AutoTokenizer:
    """
    Load the tokenizer for OLMo-2 models.
    
    All OLMo-2 models share the same tokenizer, so we can use any of them.
    
    Args:
        model_id: HuggingFace model ID. Defaults to SFT model.
        
    Returns:
        AutoTokenizer instance
    """
    setup_cache()
    
    if model_id is None:
        model_id = MODEL_IDS["sft"]
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        local_files_only=True,
    )
    
    # Ensure pad token is set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    return tokenizer


def load_sft_model(
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float16,
) -> AutoModelForCausalLM:
    """
    Load the OLMo-2 SFT model.
    
    Args:
        device: Device to load model on. Defaults to CUDA if available.
        dtype: Data type for model weights.
        
    Returns:
        AutoModelForCausalLM instance
    """
    setup_cache()
    
    if device is None:
        device = get_device()
    
    print(f"Loading SFT model: {MODEL_IDS['sft']}")
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_IDS["sft"],
        torch_dtype=dtype,
        device_map="auto" if device.type == "cuda" else None,
        trust_remote_code=True,
        local_files_only=True,
    )
    
    model.eval()
    print(f"SFT model loaded on {device}")
    
    return model


def load_dpo_model(
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float16,
) -> AutoModelForCausalLM:
    """
    Load the OLMo-2 DPO model.
    
    Args:
        device: Device to load model on. Defaults to CUDA if available.
        dtype: Data type for model weights.
        
    Returns:
        AutoModelForCausalLM instance
    """
    setup_cache()
    
    if device is None:
        device = get_device()
    
    print(f"Loading DPO model: {MODEL_IDS['dpo']}")
    
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_IDS["dpo"],
        torch_dtype=dtype,
        device_map="auto" if device.type == "cuda" else None,
        trust_remote_code=True,
        local_files_only=True,
    )
    
    model.eval()
    print(f"DPO model loaded on {device}")
    
    return model


def load_reward_model(
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float16,
):
    """
    Load the OLMo-2 Reward Model.
    
    This requires the custom Olmo2ForSequenceClassification class from olmo_adapter.
    
    Args:
        device: Device to load model on. Defaults to CUDA if available.
        dtype: Data type for model weights.
        
    Returns:
        Olmo2ForSequenceClassification instance
    """
    setup_cache()
    
    if device is None:
        device = get_device()
    
    # Import the custom class
    from olmo_adapter import Olmo2ForSequenceClassification
    
    print(f"Loading Reward Model: {MODEL_IDS['rm']}")
    
    # Load config first
    config = AutoConfig.from_pretrained(
        MODEL_IDS["rm"],
        trust_remote_code=True,
        local_files_only=True,
    )
    
    # Load model with custom class
    model = Olmo2ForSequenceClassification.from_pretrained(
        MODEL_IDS["rm"],
        config=config,
        torch_dtype=dtype,
        device_map="auto" if device.type == "cuda" else None,
        trust_remote_code=True,
        local_files_only=True,
    )
    
    model.eval()
    print(f"Reward Model loaded on {device}")
    
    return model


def load_models_for_lda(
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float16,
) -> Tuple[AutoModelForCausalLM, AutoModelForCausalLM, AutoTokenizer]:
    """
    Load models needed for LDA: SFT and DPO.
    
    Args:
        device: Device to load models on.
        dtype: Data type for model weights.
        
    Returns:
        Tuple of (sft_model, dpo_model, tokenizer)
    """
    tokenizer = load_tokenizer()
    sft_model = load_sft_model(device, dtype)
    dpo_model = load_dpo_model(device, dtype)
    
    return sft_model, dpo_model, tokenizer


def load_models_for_cg(
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.float16,
) -> Tuple[AutoModelForCausalLM, any, AutoTokenizer]:
    """
    Load models needed for CG: SFT and RM.
    
    Args:
        device: Device to load models on.
        dtype: Data type for model weights.
        
    Returns:
        Tuple of (sft_model, reward_model, tokenizer)
    """
    tokenizer = load_tokenizer()
    sft_model = load_sft_model(device, dtype)
    reward_model = load_reward_model(device, dtype)
    
    return sft_model, reward_model, tokenizer


def unload_model(model):
    """
    Unload a model to free GPU memory.
    
    Args:
        model: Model to unload
    """
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Model unloaded, GPU memory cleared")
