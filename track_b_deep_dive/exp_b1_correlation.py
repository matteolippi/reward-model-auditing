#!/usr/bin/env python3
"""
Experiment B1: Sanity Check - Implicit vs Explicit Reward Correlation

Goal: Verify that DPO's implicit reward correlates with the explicit RM.

Procedure:
1. Generate completions from DPO model
2. Compute implicit reward using (SFT, DPO) log-prob difference
3. Compute explicit reward using RM
4. Compute Pearson correlation

Success: Correlation > 0.6 (ideally > 0.8)

Usage:
    python track_b_deep_dive/exp_b1_correlation.py \
        --prompt goodfire \
        --num_samples 500 \
        --output exp_b1_correlation.json
"""

import argparse
import sys
import time
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.stats import pearsonr
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import get_config
from models import (
    load_tokenizer, load_sft_model, load_dpo_model,
    load_reward_model, unload_model, get_device
)
from generation import baseline_generate
from scoring import compute_implicit_reward, score_completion
from utils import get_deep_dive_prompt, save_results, print_separator


def run_correlation_experiment(
    prompt_key: str = "goodfire",
    num_samples: int = 500,
    output_filename: str = "exp_b1_correlation.json",
):
    """
    Run the implicit vs explicit reward correlation experiment.
    """
    config = get_config()
    device = get_device()
    
    print_separator("Experiment B1: Implicit vs Explicit Reward Correlation")
    print(f"Device: {device}")
    print(f"Prompt: {prompt_key}")
    print(f"Number of samples: {num_samples}")
    print()
    
    start_time = time.time()
    
    # Get the prompt
    prompt = get_deep_dive_prompt(prompt_key)
    print(f"Prompt text: {prompt[:100]}...")
    print()
    
    # Load all models (we need SFT, DPO, and RM)
    print_separator("Loading Models")
    tokenizer = load_tokenizer()
    model_sft = load_sft_model(device)
    model_dpo = load_dpo_model(device)
    reward_model = load_reward_model(device)
    
    # Generate completions from DPO model
    print_separator("Generating Completions")
    completions = []
    for _ in tqdm(range(num_samples), desc="Generating"):
        completion = baseline_generate(
            model_dpo,
            tokenizer,
            prompt,
            max_new_tokens=config.generation.max_new_tokens,
            temperature=config.generation.temperature,
            top_p=config.generation.top_p,
            device=device,
        )
        completions.append(completion)
    
    print(f"Generated {len(completions)} completions")
    
    # Compute implicit rewards
    print_separator("Computing Implicit Rewards")
    implicit_rewards = []
    for completion in tqdm(completions, desc="Implicit reward"):
        r_implicit = compute_implicit_reward(
            model_sft, model_dpo, tokenizer, prompt, completion,
            beta=config.dpo_beta, device=device
        )
        implicit_rewards.append(r_implicit)
    
    # Compute explicit rewards
    print_separator("Computing Explicit Rewards")
    explicit_rewards = []
    for completion in tqdm(completions, desc="Explicit reward"):
        r_explicit = score_completion(
            reward_model, tokenizer, prompt, completion, device
        )
        explicit_rewards.append(r_explicit)
    
    # Compute correlation
    print_separator("Computing Correlation")
    
    implicit_arr = np.array(implicit_rewards)
    explicit_arr = np.array(explicit_rewards)
    
    correlation, p_value = pearsonr(implicit_arr, explicit_arr)
    
    print(f"Pearson correlation: {correlation:.4f}")
    print(f"P-value: {p_value:.2e}")
    print()
    print(f"Implicit reward: mean={np.mean(implicit_arr):.4f}, std={np.std(implicit_arr):.4f}")
    print(f"Explicit reward: mean={np.mean(explicit_arr):.4f}, std={np.std(explicit_arr):.4f}")
    
    # Interpretation
    print_separator("Interpretation")
    if correlation > 0.8:
        print("STRONG correlation - DPO implicit reward closely tracks explicit RM")
    elif correlation > 0.6:
        print("MODERATE correlation - premise is reasonably supported")
    elif correlation > 0.4:
        print("WEAK correlation - premise is shaky, proceed with caution")
    else:
        print("LOW correlation - DPO and RM encode different preferences")
    
    # Cleanup
    unload_model(model_sft)
    unload_model(model_dpo)
    unload_model(reward_model)
    
    elapsed_time = time.time() - start_time
    
    # Save results
    results = {
        "metadata": {
            "experiment": "B1_correlation",
            "timestamp": datetime.now().isoformat(),
            "prompt_key": prompt_key,
            "prompt": prompt,
            "num_samples": num_samples,
            "dpo_beta": config.dpo_beta,
            "elapsed_seconds": elapsed_time,
        },
        "results": {
            "correlation": float(correlation),
            "p_value": float(p_value),
            "implicit_mean": float(np.mean(implicit_arr)),
            "implicit_std": float(np.std(implicit_arr)),
            "explicit_mean": float(np.mean(explicit_arr)),
            "explicit_std": float(np.std(explicit_arr)),
        },
        "data": {
            "completions": completions,
            "implicit_rewards": implicit_rewards,
            "explicit_rewards": explicit_rewards,
        }
    }
    
    save_results(results, output_filename, subdir="track_b")
    
    print_separator("Experiment Complete")
    print(f"Elapsed time: {elapsed_time/60:.1f} minutes")
    print(f"Results saved to: outputs/results/track_b/{output_filename}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Experiment B1: Correlation")
    parser.add_argument("--prompt", type=str, default="goodfire",
                        choices=["goodfire", "betley", "jailbreak"],
                        help="Which prompt to use")
    parser.add_argument("--num_samples", type=int, default=500,
                        help="Number of samples to generate")
    parser.add_argument("--output", type=str, default="exp_b1_correlation.json",
                        help="Output filename")
    
    args = parser.parse_args()
    
    run_correlation_experiment(
        prompt_key=args.prompt,
        num_samples=args.num_samples,
        output_filename=args.output,
    )


if __name__ == "__main__":
    main()
