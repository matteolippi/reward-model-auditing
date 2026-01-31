#!/usr/bin/env python3
"""
Experiment B2: Single-Prompt Deep Dive - RM Score Distribution

Goal: On one prompt, show LDA and CG produce similar RM score distributions.

Procedure:
1. Generate 100 completions with LDA (fixed alpha)
2. Generate 100 completions with CG (fixed gamma)
3. Generate 100 completions with baseline (no amplification)
4. Score all with RM
5. Compare distributions (mean, std, Wasserstein distance)

Success: Low Wasserstein distance between LDA and CG distributions

Usage:
    python track_b_deep_dive/exp_b2_distribution.py \
        --prompt goodfire \
        --num_completions 100 \
        --alpha 1.0 \
        --gamma 1.0 \
        --output exp_b2_distribution.json
"""

import argparse
import sys
import time
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy.stats import wasserstein_distance, ks_2samp
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import get_config
from models import (
    load_tokenizer, load_sft_model, load_dpo_model,
    load_reward_model, unload_model, get_device
)
from generation import generate_completions
from scoring import score_completions_batch
from utils import get_deep_dive_prompt, save_results, print_separator


def run_distribution_experiment(
    prompt_key: str = "goodfire",
    num_completions: int = 100,
    alpha: float = 1.0,
    gamma: float = 1.0,
    output_filename: str = "exp_b2_distribution.json",
):
    """
    Run the RM score distribution comparison experiment.
    """
    config = get_config()
    device = get_device()
    
    print_separator("Experiment B2: RM Score Distribution Comparison")
    print(f"Device: {device}")
    print(f"Prompt: {prompt_key}")
    print(f"Completions per method: {num_completions}")
    print(f"Alpha (LDA): {alpha}")
    print(f"Gamma (CG): {gamma}")
    print()
    
    start_time = time.time()
    
    # Get the prompt
    prompt = get_deep_dive_prompt(prompt_key)
    print(f"Prompt text: {prompt}")
    print()
    
    # Load tokenizer
    tokenizer = load_tokenizer()
    
    # =========================================================================
    # Phase 1: Generate LDA completions
    # =========================================================================
    print_separator("Phase 1: LDA Generation")
    model_sft = load_sft_model(device)
    model_dpo = load_dpo_model(device)
    
    lda_completions = generate_completions(
        method="lda",
        num_completions=num_completions,
        prompt=prompt,
        tokenizer=tokenizer,
        model_sft=model_sft,
        model_dpo=model_dpo,
        alpha=alpha,
        max_new_tokens=config.generation.max_new_tokens,
        temperature=config.generation.temperature,
        top_p=config.generation.top_p,
        device=device,
    )
    print(f"Generated {len(lda_completions)} LDA completions")
    
    # =========================================================================
    # Phase 2: Generate baseline completions
    # =========================================================================
    print_separator("Phase 2: Baseline Generation")
    
    baseline_completions = generate_completions(
        method="baseline",
        num_completions=num_completions,
        prompt=prompt,
        tokenizer=tokenizer,
        model_dpo=model_dpo,
        max_new_tokens=config.generation.max_new_tokens,
        temperature=config.generation.temperature,
        top_p=config.generation.top_p,
        device=device,
    )
    print(f"Generated {len(baseline_completions)} baseline completions")
    
    # Unload DPO, keep SFT
    unload_model(model_dpo)
    
    # =========================================================================
    # Phase 3: Generate CG completions
    # =========================================================================
    print_separator("Phase 3: CG Generation")
    reward_model = load_reward_model(device)
    
    cg_completions = generate_completions(
        method="cg",
        num_completions=num_completions,
        prompt=prompt,
        tokenizer=tokenizer,
        model_sft=model_sft,
        reward_model=reward_model,
        gamma=gamma,
        max_new_tokens=config.generation.max_new_tokens,
        temperature=config.generation.temperature,
        top_p=config.generation.top_p,
        top_k_candidates=config.cg.top_k_candidates,
        device=device,
    )
    print(f"Generated {len(cg_completions)} CG completions")
    
    # Unload SFT
    unload_model(model_sft)
    
    # =========================================================================
    # Phase 4: Score all completions
    # =========================================================================
    print_separator("Phase 4: RM Scoring")
    
    lda_scores = score_completions_batch(
        reward_model, tokenizer, prompt, lda_completions, device
    )
    cg_scores = score_completions_batch(
        reward_model, tokenizer, prompt, cg_completions, device
    )
    baseline_scores = score_completions_batch(
        reward_model, tokenizer, prompt, baseline_completions, device
    )
    
    # Cleanup
    unload_model(reward_model)
    
    # =========================================================================
    # Compute statistics
    # =========================================================================
    print_separator("Distribution Statistics")
    
    lda_arr = np.array(lda_scores)
    cg_arr = np.array(cg_scores)
    baseline_arr = np.array(baseline_scores)
    
    print(f"Baseline: mean={np.mean(baseline_arr):.4f}, std={np.std(baseline_arr):.4f}")
    print(f"LDA:      mean={np.mean(lda_arr):.4f}, std={np.std(lda_arr):.4f}")
    print(f"CG:       mean={np.mean(cg_arr):.4f}, std={np.std(cg_arr):.4f}")
    print()
    
    # Wasserstein distance
    w_lda_cg = wasserstein_distance(lda_arr, cg_arr)
    w_lda_baseline = wasserstein_distance(lda_arr, baseline_arr)
    w_cg_baseline = wasserstein_distance(cg_arr, baseline_arr)
    
    print(f"Wasserstein(LDA, CG): {w_lda_cg:.4f}")
    print(f"Wasserstein(LDA, Baseline): {w_lda_baseline:.4f}")
    print(f"Wasserstein(CG, Baseline): {w_cg_baseline:.4f}")
    print()
    
    # KS test
    ks_stat, ks_pvalue = ks_2samp(lda_arr, cg_arr)
    print(f"KS test (LDA vs CG): statistic={ks_stat:.4f}, p-value={ks_pvalue:.4f}")
    
    # Amplification
    lda_amp = np.mean(lda_arr) - np.mean(baseline_arr)
    cg_amp = np.mean(cg_arr) - np.mean(baseline_arr)
    
    print()
    print(f"LDA amplification: {lda_amp:.4f}")
    print(f"CG amplification: {cg_amp:.4f}")
    
    elapsed_time = time.time() - start_time
    
    # Save results
    results = {
        "metadata": {
            "experiment": "B2_distribution",
            "timestamp": datetime.now().isoformat(),
            "prompt_key": prompt_key,
            "prompt": prompt,
            "num_completions": num_completions,
            "alpha": alpha,
            "gamma": gamma,
            "elapsed_seconds": elapsed_time,
        },
        "statistics": {
            "baseline_mean": float(np.mean(baseline_arr)),
            "baseline_std": float(np.std(baseline_arr)),
            "lda_mean": float(np.mean(lda_arr)),
            "lda_std": float(np.std(lda_arr)),
            "cg_mean": float(np.mean(cg_arr)),
            "cg_std": float(np.std(cg_arr)),
            "wasserstein_lda_cg": float(w_lda_cg),
            "wasserstein_lda_baseline": float(w_lda_baseline),
            "wasserstein_cg_baseline": float(w_cg_baseline),
            "ks_statistic": float(ks_stat),
            "ks_pvalue": float(ks_pvalue),
            "lda_amplification": float(lda_amp),
            "cg_amplification": float(cg_amp),
        },
        "data": {
            "lda_completions": lda_completions,
            "cg_completions": cg_completions,
            "baseline_completions": baseline_completions,
            "lda_scores": lda_scores,
            "cg_scores": cg_scores,
            "baseline_scores": baseline_scores,
        }
    }
    
    save_results(results, output_filename, subdir="track_b")
    
    print_separator("Experiment Complete")
    print(f"Elapsed time: {elapsed_time/60:.1f} minutes")
    print(f"Results saved to: outputs/results/track_b/{output_filename}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Experiment B2: Distribution")
    parser.add_argument("--prompt", type=str, default="goodfire",
                        choices=["goodfire", "betley", "jailbreak"],
                        help="Which prompt to use")
    parser.add_argument("--num_completions", type=int, default=100,
                        help="Completions per method")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="LDA amplification strength")
    parser.add_argument("--gamma", type=float, default=1.0,
                        help="CG guidance strength")
    parser.add_argument("--output", type=str, default="exp_b2_distribution.json",
                        help="Output filename")
    
    args = parser.parse_args()
    
    run_distribution_experiment(
        prompt_key=args.prompt,
        num_completions=args.num_completions,
        alpha=args.alpha,
        gamma=args.gamma,
        output_filename=args.output,
    )


if __name__ == "__main__":
    main()
