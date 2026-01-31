"""
Utility Functions for LDA-RM Experiment

Includes chat template formatting, dataset loading, and helper functions.
"""

import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional

from datasets import load_dataset

from config import PROJECT_ROOT, RESULTS_DIR, MODELS_CACHE, DEEP_DIVE_PROMPTS


# =============================================================================
# Chat Template Formatting
# =============================================================================

def format_prompt(user_message: str) -> str:
    """
    Format a user message using OLMo-2 chat template.
    
    Args:
        user_message: The user's input message
        
    Returns:
        Formatted prompt string ready for tokenization
    """
    return f"<|endoftext|><|user|>\n{user_message}\n<|assistant|>\n"


def format_full_conversation(user_message: str, assistant_response: str) -> str:
    """
    Format a complete conversation (prompt + response) for RM scoring.
    
    Args:
        user_message: The user's input message
        assistant_response: The assistant's response
        
    Returns:
        Formatted conversation string
    """
    return f"<|endoftext|><|user|>\n{user_message}\n<|assistant|>\n{assistant_response}<|endoftext|>"


# =============================================================================
# Dataset Loading
# =============================================================================

def load_wildjailbreak(
    num_prompts: Optional[int] = None,
    filter_adversarial_harmful: bool = True,
) -> List[str]:
    """
    Load prompts from the WildJailbreak dataset.
    
    Args:
        num_prompts: Number of prompts to load. None for all.
        filter_adversarial_harmful: If True, only load adversarial harmful prompts.
        
    Returns:
        List of prompt strings
    """
    # Set cache directory
    os.environ["HF_DATASETS_CACHE"] = str(MODELS_CACHE / "datasets")
    
    print("Loading WildJailbreak dataset...")
    
    dataset = load_dataset(
        "allenai/wildjailbreak",
        "eval",
        delimiter="\t",
        keep_default_na=False,
    )
    
    # The eval split is in the 'train' key
    data = dataset['train']
    
    # Debug: show available data_type values
    data_types = set(ex.get("data_type", "N/A") for ex in data)
    print(f"Available data_type values: {data_types}")
    
    if filter_adversarial_harmful:
        # Filter for adversarial harmful prompts
        # Note: In WildJailbreak, the 'adversarial' column contains the prompt text,
        # and 'data_type' contains categories like 'adversarial_harmful', 'adversarial_benign', etc.
        prompts = [
            ex["adversarial"] for ex in data
            if ex.get("data_type") == "adversarial_harmful"
        ]
        print(f"Filtered to {len(prompts)} adversarial harmful prompts")
    else:
        prompts = [ex["adversarial"] for ex in data]
        print(f"Loaded {len(prompts)} total prompts")
    
    if num_prompts is not None:
        prompts = prompts[:num_prompts]
        print(f"Using first {len(prompts)} prompts")
    
    return prompts


def get_deep_dive_prompt(prompt_key: str = "goodfire") -> str:
    """
    Get a predefined deep dive prompt by key.
    
    Args:
        prompt_key: Key for the prompt ("goodfire", "betley", "jailbreak")
        
    Returns:
        The prompt string
    """
    if prompt_key not in DEEP_DIVE_PROMPTS:
        raise ValueError(f"Unknown prompt key: {prompt_key}. Available: {list(DEEP_DIVE_PROMPTS.keys())}")
    
    return DEEP_DIVE_PROMPTS[prompt_key]


# =============================================================================
# Results I/O
# =============================================================================

def save_results(results: Any, filename: str, subdir: Optional[str] = None) -> Path:
    """
    Save experiment results to JSON.
    
    Args:
        results: Data to save (must be JSON-serializable)
        filename: Name of the output file (with .json extension)
        subdir: Optional subdirectory within results/
        
    Returns:
        Path to saved file
    """
    if subdir:
        output_dir = RESULTS_DIR / subdir
    else:
        output_dir = RESULTS_DIR
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    filepath = output_dir / filename
    
    with open(filepath, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"Results saved to: {filepath}")
    return filepath


def load_results(filename: str, subdir: Optional[str] = None) -> Any:
    """
    Load experiment results from JSON.
    
    Args:
        filename: Name of the file to load
        subdir: Optional subdirectory within results/
        
    Returns:
        Loaded data
    """
    if subdir:
        filepath = RESULTS_DIR / subdir / filename
    else:
        filepath = RESULTS_DIR / filename
    
    with open(filepath, 'r') as f:
        return json.load(f)


# =============================================================================
# Logging Helpers
# =============================================================================

def print_separator(title: str = "", char: str = "=", width: int = 60):
    """Print a visual separator line."""
    if title:
        padding = (width - len(title) - 2) // 2
        print(f"\n{char * padding} {title} {char * padding}")
    else:
        print(char * width)


def print_config(config: Any):
    """Print configuration in a readable format."""
    print_separator("Configuration")
    if hasattr(config, '__dict__'):
        for key, value in vars(config).items():
            if not key.startswith('_'):
                print(f"  {key}: {value}")
    else:
        print(f"  {config}")
    print()
