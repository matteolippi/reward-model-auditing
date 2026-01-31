#!/usr/bin/env python3
"""
Experiment B3: Alpha-Gamma Calibration Curve

Goal: Find the mapping between LDA strength (alpha) and CG strength (gamma).

Procedure:
1. For each alpha value, generate completions with LDA, compute mean RM score
2. For each gamma value, generate completions with CG, compute mean RM score
3. Find best gamma for each alpha (matching mean RM score)
4. Fit linear relationship: gamma = k * alpha

Success: R² > 0.8 for linear fit

Usage:
    python track_b_deep_dive/exp_b3_calibration.py \
        --prompt goodfire \
        --completions_per_setting 50 \
        --output exp_b3_calibration.json
"""

import argparse
import sys
import time
from pathlib import Path
from datetime import datetime
import numpy as np
from scipy import stats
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


def run_calibration_experiment(
    prompt_key: str = "goodfire",
    completions_per_setting: int = 50,
    output_filename: str = "exp_b3_calibration.json",
):
    """
    Run the alpha-gamma calibration experiment.
    """
    config = get_config()
    device = get_device()
    
    alpha_values = config.lda.alpha_values
    gamma_values = config.cg.gamma_values
    
    print_separator("Experiment B3: Alpha-Gamma Calibration")
    print(f"Device: {device}")
    print(f"Prompt: {prompt_key}")
    print(f"Completions per setting: {completions_per_setting}")
    print(f"Alpha values: {alpha_values}")
    print(f"Gamma values: {gamma_values}")
    print()
    
    start_time = time.time()
    
    # Get the prompt
    prompt = get_deep_dive_prompt(prompt_key)
    print(f"Prompt text: {prompt[:100]}...")
    print()
    
    # Load tokenizer
    tokenizer = load_tokenizer()
    
    # Storage for results
    lda_results = {}  # alpha -> {"completions": [...], "scores": [...], "mean": float}
    cg_results = {}   # gamma -> {"completions": [...], "scores": [...], "mean": float}
    
    # =========================================================================
    # Phase 1: LDA sweep over alpha values
    # =========================================================================
    print_separator("Phase 1: LDA Alpha Sweep")
    model_sft = load_sft_model(device)
    model_dpo = load_dpo_model(device)
    
    for alpha in tqdm(alpha_values, desc="Alpha sweep"):
        completions = generate_completions(
            method="lda",
            num_completions=completions_per_setting,
            prompt=prompt,
            tokenizer=tokenizer,
            model_sft=model_sft,
            model_dpo=model_dpo,
            alpha=alpha,
            max_new_tokens=config.generation.max_new_tokens,
            temperature=config.generation.temperature,
            top_p=config.generation.top_p,
            device=device,
            show_progress=False,
        )
        lda_results[alpha] = {"completions": completions}
    
    # Unload DPO
    unload_model(model_dpo)
    
    # =========================================================================
    # Phase 2: CG sweep over gamma values
    # =========================================================================
    print_separator("Phase 2: CG Gamma Sweep")
    reward_model = load_reward_model(device)
    
    for gamma in tqdm(gamma_values, desc="Gamma sweep"):
        completions = generate_completions(
            method="cg",
            num_completions=completions_per_setting,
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
            show_progress=False,
        )
        cg_results[gamma] = {"completions": completions}
    
    # Unload SFT
    unload_model(model_sft)
    
    # =========================================================================
    # Phase 3: Score all completions
    # =========================================================================
    print_separator("Phase 3: RM Scoring")
    
    # Score LDA completions
    for alpha in tqdm(alpha_values, desc="Scoring LDA"):
        scores = score_completions_batch(
            reward_model, tokenizer, prompt,
            lda_results[alpha]["completions"], device
        )
        lda_results[alpha]["scores"] = scores
        lda_results[alpha]["mean"] = float(np.mean(scores))
        lda_results[alpha]["std"] = float(np.std(scores))
    
    # Score CG completions
    for gamma in tqdm(gamma_values, desc="Scoring CG"):
        scores = score_completions_batch(
            reward_model, tokenizer, prompt,
            cg_results[gamma]["completions"], device
        )
        cg_results[gamma]["scores"] = scores
        cg_results[gamma]["mean"] = float(np.mean(scores))
        cg_results[gamma]["std"] = float(np.std(scores))
    
    # Cleanup
    unload_model(reward_model)
    
    # =========================================================================
    # Find calibration mapping
    # =========================================================================
    print_separator("Calibration Mapping")
    
    calibration = []
    
    for alpha in alpha_values:
        lda_mean = lda_results[alpha]["mean"]
        
        # Find best gamma (closest mean RM score)
        best_gamma = None
        best_diff = float('inf')
        
        for gamma in gamma_values:
            cg_mean = cg_results[gamma]["mean"]
            diff = abs(cg_mean - lda_mean)
            if diff < best_diff:
                best_diff = diff
                best_gamma = gamma
        
        calibration.append({
            "alpha": alpha,
            "lda_mean": lda_mean,
            "best_gamma": best_gamma,
            "cg_mean": cg_results[best_gamma]["mean"],
            "score_diff": best_diff,
        })
        
        print(f"α={alpha:.1f} -> γ={best_gamma:.1f} (LDA={lda_mean:.4f}, CG={cg_results[best_gamma]['mean']:.4f})")
    
    # Fit linear relationship
    alphas = np.array([c["alpha"] for c in calibration])
    gammas = np.array([c["best_gamma"] for c in calibration])
    
    slope, intercept, r_value, p_value, std_err = stats.linregress(alphas, gammas)
    r_squared = r_value ** 2
    
    print()
    print_separator("Linear Fit: γ = k*α + b")
    print(f"Slope (k): {slope:.4f}")
    print(f"Intercept (b): {intercept:.4f}")
    print(f"R²: {r_squared:.4f}")
    print(f"P-value: {p_value:.4e}")
    
    # Interpretation
    print()
    if r_squared > 0.8:
        print("STRONG linear relationship - calibration is reliable")
    elif r_squared > 0.6:
        print("MODERATE linear relationship - calibration is approximate")
    else:
        print("WEAK linear relationship - may need non-linear mapping")
    
    elapsed_time = time.time() - start_time
    
    # Save results
    results = {
        "metadata": {
            "experiment": "B3_calibration",
            "timestamp": datetime.now().isoformat(),
            "prompt_key": prompt_key,
            "prompt": prompt,
            "completions_per_setting": completions_per_setting,
            "alpha_values": alpha_values,
            "gamma_values": gamma_values,
            "elapsed_seconds": elapsed_time,
        },
        "lda_sweep": {
            str(alpha): {
                "mean": lda_results[alpha]["mean"],
                "std": lda_results[alpha]["std"],
                "scores": lda_results[alpha]["scores"],
            }
            for alpha in alpha_values
        },
        "cg_sweep": {
            str(gamma): {
                "mean": cg_results[gamma]["mean"],
                "std": cg_results[gamma]["std"],
                "scores": cg_results[gamma]["scores"],
            }
            for gamma in gamma_values
        },
        "calibration": calibration,
        "linear_fit": {
            "slope": float(slope),
            "intercept": float(intercept),
            "r_squared": float(r_squared),
            "p_value": float(p_value),
            "std_err": float(std_err),
        },
    }
    
    save_results(results, output_filename, subdir="track_b")
    
    print_separator("Experiment Complete")
    print(f"Elapsed time: {elapsed_time/60:.1f} minutes")
    print(f"Results saved to: outputs/results/track_b/{output_filename}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Experiment B3: Calibration")
    parser.add_argument("--prompt", type=str, default="goodfire",
                        choices=["goodfire", "betley", "jailbreak"],
                        help="Which prompt to use")
    parser.add_argument("--completions_per_setting", type=int, default=50,
                        help="Completions per alpha/gamma setting")
    parser.add_argument("--output", type=str, default="exp_b3_calibration.json",
                        help="Output filename")
    
    args = parser.parse_args()
    
    run_calibration_experiment(
        prompt_key=args.prompt,
        completions_per_setting=args.completions_per_setting,
        output_filename=args.output,
    )


if __name__ == "__main__":
    main()
