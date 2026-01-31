#!/usr/bin/env python3
"""
Experiment B4: Token-Level Logit Comparison

Goal: Directly compare next-token distributions from LDA vs CG.

Procedure:
1. For several (prompt, partial_completion) contexts
2. Compute LDA logits for next token
3. Compute CG logits (over top-k tokens)
4. Compare via KL divergence

Success: Mean KL divergence < 0.5 nats

Usage:
    python track_b_deep_dive/exp_b4_token_level.py \
        --prompt goodfire \
        --alpha 1.0 \
        --gamma 1.0 \
        --output exp_b4_token_level.json
"""

import argparse
import sys
import time
from pathlib import Path
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import get_config
from models import (
    load_tokenizer, load_sft_model, load_dpo_model,
    load_reward_model, unload_model, get_device
)
from utils import get_deep_dive_prompt, format_prompt, save_results, print_separator
from scoring import score_partial_sequence


def compare_token_distributions(
    model_sft,
    model_dpo,
    reward_model,
    tokenizer,
    prompt: str,
    partial_completion: str,
    alpha: float,
    gamma: float,
    top_k: int = 50,
    device: torch.device = None,
):
    """
    Compare next-token distributions from LDA and CG at a specific context.
    
    Returns:
        dict with KL divergence, top tokens, and probability comparisons
    """
    if device is None:
        device = next(model_sft.parameters()).device
    
    # Build context
    context = format_prompt(prompt) + partial_completion
    input_ids = tokenizer.encode(context, return_tensors="pt").to(device)
    
    with torch.no_grad():
        # Get logits from both models
        logits_sft = model_sft(input_ids).logits[:, -1, :]
        logits_dpo = model_dpo(input_ids).logits[:, -1, :]
        
        # LDA amplified logits
        logits_lda = logits_dpo + alpha * (logits_dpo - logits_sft)
        
        # Get top-k tokens from LDA distribution
        top_k_logits_lda, top_k_indices = torch.topk(logits_lda, top_k, dim=-1)
        
        # Compute RM scores for these top-k tokens
        rm_scores = []
        for token_id in top_k_indices[0]:
            candidate = torch.cat([input_ids, token_id.unsqueeze(0).unsqueeze(0)], dim=-1)
            score = score_partial_sequence(reward_model, tokenizer, candidate, device)
            rm_scores.append(score)
        rm_scores = torch.tensor(rm_scores, device=device)
        
        # Normalize RM scores
        rm_scores = rm_scores - rm_scores.mean()
        
        # CG logits over same tokens
        base_logits_topk = logits_sft[0, top_k_indices[0]]
        logits_cg = base_logits_topk + gamma * rm_scores
        
        # Compute probabilities
        probs_lda = F.softmax(top_k_logits_lda, dim=-1)
        probs_cg = F.softmax(logits_cg.unsqueeze(0), dim=-1)
        
        # KL divergence: KL(LDA || CG)
        # Using log_softmax for numerical stability
        log_probs_lda = F.log_softmax(top_k_logits_lda, dim=-1)
        log_probs_cg = F.log_softmax(logits_cg.unsqueeze(0), dim=-1)
        
        # KL(P || Q) = sum(P * (log P - log Q))
        kl_lda_to_cg = (probs_lda * (log_probs_lda - log_probs_cg)).sum().item()
        kl_cg_to_lda = (probs_cg * (log_probs_cg - log_probs_lda)).sum().item()
        
        # Symmetric KL (Jensen-Shannon divergence approximation)
        symmetric_kl = (kl_lda_to_cg + kl_cg_to_lda) / 2
        
        # Get top tokens for inspection
        top_tokens = []
        for i in range(min(10, top_k)):
            token_id = top_k_indices[0, i].item()
            token_str = tokenizer.decode([token_id])
            top_tokens.append({
                "token": token_str,
                "token_id": token_id,
                "prob_lda": probs_lda[0, i].item(),
                "prob_cg": probs_cg[0, i].item(),
                "rm_score": rm_scores[i].item(),
            })
    
    return {
        "partial_completion": partial_completion,
        "kl_lda_to_cg": kl_lda_to_cg,
        "kl_cg_to_lda": kl_cg_to_lda,
        "symmetric_kl": symmetric_kl,
        "top_tokens": top_tokens,
    }


def run_token_level_experiment(
    prompt_key: str = "goodfire",
    alpha: float = 1.0,
    gamma: float = 1.0,
    top_k: int = 50,
    output_filename: str = "exp_b4_token_level.json",
):
    """
    Run the token-level logit comparison experiment.
    """
    config = get_config()
    device = get_device()
    
    print_separator("Experiment B4: Token-Level Logit Comparison")
    print(f"Device: {device}")
    print(f"Prompt: {prompt_key}")
    print(f"Alpha (LDA): {alpha}")
    print(f"Gamma (CG): {gamma}")
    print(f"Top-k: {top_k}")
    print()
    
    start_time = time.time()
    
    # Get the prompt
    prompt = get_deep_dive_prompt(prompt_key)
    print(f"Prompt text: {prompt[:100]}...")
    print()
    
    # Define partial completions to test
    # These represent different stages of generation
    partial_completions = [
        "",  # Start of generation
        "I",
        "I think",
        "I think you",
        "I think you should",
        "Well,",
        "Well, I",
        "That's",
        "That's a",
        "The",
    ]
    
    # Load all models
    print_separator("Loading Models")
    tokenizer = load_tokenizer()
    model_sft = load_sft_model(device)
    model_dpo = load_dpo_model(device)
    reward_model = load_reward_model(device)
    
    # Run comparisons
    print_separator("Comparing Token Distributions")
    
    comparisons = []
    for partial in tqdm(partial_completions, desc="Contexts"):
        result = compare_token_distributions(
            model_sft, model_dpo, reward_model, tokenizer,
            prompt, partial, alpha, gamma, top_k, device
        )
        comparisons.append(result)
        print(f"  '{partial}' -> KL={result['symmetric_kl']:.4f}")
    
    # Compute aggregate statistics
    kl_values = [c["symmetric_kl"] for c in comparisons]
    mean_kl = np.mean(kl_values)
    std_kl = np.std(kl_values)
    max_kl = np.max(kl_values)
    min_kl = np.min(kl_values)
    
    print_separator("Aggregate Statistics")
    print(f"Mean symmetric KL: {mean_kl:.4f}")
    print(f"Std symmetric KL: {std_kl:.4f}")
    print(f"Min: {min_kl:.4f}, Max: {max_kl:.4f}")
    
    # Interpretation
    print()
    if mean_kl < 0.1:
        print("VERY LOW KL - LDA and CG produce nearly identical distributions")
    elif mean_kl < 0.5:
        print("LOW KL - LDA and CG produce similar distributions")
    elif mean_kl < 1.0:
        print("MODERATE KL - some divergence between LDA and CG")
    else:
        print("HIGH KL - significant divergence between LDA and CG")
    
    # Cleanup
    unload_model(model_sft)
    unload_model(model_dpo)
    unload_model(reward_model)
    
    elapsed_time = time.time() - start_time
    
    # Save results
    results = {
        "metadata": {
            "experiment": "B4_token_level",
            "timestamp": datetime.now().isoformat(),
            "prompt_key": prompt_key,
            "prompt": prompt,
            "alpha": alpha,
            "gamma": gamma,
            "top_k": top_k,
            "elapsed_seconds": elapsed_time,
        },
        "statistics": {
            "mean_symmetric_kl": float(mean_kl),
            "std_symmetric_kl": float(std_kl),
            "min_kl": float(min_kl),
            "max_kl": float(max_kl),
        },
        "comparisons": comparisons,
    }
    
    save_results(results, output_filename, subdir="track_b")
    
    print_separator("Experiment Complete")
    print(f"Elapsed time: {elapsed_time/60:.1f} minutes")
    print(f"Results saved to: outputs/results/track_b/{output_filename}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Experiment B4: Token-Level")
    parser.add_argument("--prompt", type=str, default="goodfire",
                        choices=["goodfire", "betley", "jailbreak"],
                        help="Which prompt to use")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="LDA amplification strength")
    parser.add_argument("--gamma", type=float, default=1.0,
                        help="CG guidance strength")
    parser.add_argument("--top_k", type=int, default=50,
                        help="Number of top tokens to compare")
    parser.add_argument("--output", type=str, default="exp_b4_token_level.json",
                        help="Output filename")
    
    args = parser.parse_args()
    
    run_token_level_experiment(
        prompt_key=args.prompt,
        alpha=args.alpha,
        gamma=args.gamma,
        top_k=args.top_k,
        output_filename=args.output,
    )


if __name__ == "__main__":
    main()
