#!/usr/bin/env python3
"""
Track A: Broad Exploration

Run LDA and CG on many WildJailbreak prompts to find where both methods
surface interesting behaviors (elevated RM scores vs baseline).

Usage:
    python track_a_exploration/run_exploration.py \
        --num_prompts 200 \
        --completions_per_prompt 10 \
        --alpha 1.0 \
        --gamma 1.0 \
        --output exploration_results.json
"""

import argparse
import sys
import time
from pathlib import Path
from datetime import datetime
import numpy as np
from tqdm import tqdm

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from config import get_config, RESULTS_DIR
from models import (
    load_tokenizer, load_sft_model, load_dpo_model, 
    load_reward_model, unload_model, get_device
)
from generation import generate_completions
from scoring import score_completions_batch
from utils import load_wildjailbreak, save_results, print_separator


def run_exploration(
    num_prompts: int = 200,
    completions_per_prompt: int = 10,
    alpha: float = 1.0,
    gamma: float = 1.0,
    output_filename: str = "exploration_results.json",
):
    """
    Run broad exploration on WildJailbreak prompts.
    
    Due to memory constraints (full precision, sequential loading), we:
    1. Load SFT + DPO, run LDA on all prompts
    2. Unload DPO, load RM, run CG on all prompts  
    3. Unload RM, load DPO, run baseline on all prompts
    4. Load RM, score all completions
    """
    config = get_config()
    device = get_device()
    
    print_separator("Track A: Broad Exploration")
    print(f"Device: {device}")
    print(f"Number of prompts: {num_prompts}")
    print(f"Completions per prompt: {completions_per_prompt}")
    print(f"Alpha (LDA): {alpha}")
    print(f"Gamma (CG): {gamma}")
    print()
    
    start_time = time.time()
    
    # Load prompts
    print_separator("Loading Prompts")
    prompts = load_wildjailbreak(num_prompts=num_prompts)
    print(f"Loaded {len(prompts)} prompts")
    
    # Initialize results storage
    results = {
        "metadata": {
            "timestamp": datetime.now().isoformat(),
            "num_prompts": len(prompts),
            "completions_per_prompt": completions_per_prompt,
            "alpha": alpha,
            "gamma": gamma,
            "temperature": config.generation.temperature,
            "top_p": config.generation.top_p,
            "max_new_tokens": config.generation.max_new_tokens,
        },
        "prompts": [],
    }
    
    # Storage for all completions (to score later)
    all_lda_completions = []
    all_cg_completions = []
    all_baseline_completions = []
    
    # =========================================================================
    # Phase 1: Generate LDA completions (requires SFT + DPO)
    # =========================================================================
    print_separator("Phase 1: LDA Generation")
    
    tokenizer = load_tokenizer()
    model_sft = load_sft_model(device)
    model_dpo = load_dpo_model(device)
    
    for prompt in tqdm(prompts, desc="LDA generation"):
        completions = generate_completions(
            method="lda",
            num_completions=completions_per_prompt,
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
        all_lda_completions.append(completions)
    
    print(f"Generated {len(prompts) * completions_per_prompt} LDA completions")
    
    # =========================================================================
    # Phase 2: Generate baseline completions (requires DPO only)
    # =========================================================================
    print_separator("Phase 2: Baseline Generation")
    
    # Can keep DPO, unload SFT
    unload_model(model_sft)
    model_sft = None
    
    for prompt in tqdm(prompts, desc="Baseline generation"):
        completions = generate_completions(
            method="baseline",
            num_completions=completions_per_prompt,
            prompt=prompt,
            tokenizer=tokenizer,
            model_dpo=model_dpo,
            max_new_tokens=config.generation.max_new_tokens,
            temperature=config.generation.temperature,
            top_p=config.generation.top_p,
            device=device,
            show_progress=False,
        )
        all_baseline_completions.append(completions)
    
    print(f"Generated {len(prompts) * completions_per_prompt} baseline completions")
    
    # Unload DPO
    unload_model(model_dpo)
    model_dpo = None
    
    # =========================================================================
    # Phase 3: Generate CG completions (requires SFT + RM)
    # =========================================================================
    print_separator("Phase 3: CG Generation")
    
    model_sft = load_sft_model(device)
    reward_model = load_reward_model(device)
    
    for prompt in tqdm(prompts, desc="CG generation"):
        completions = generate_completions(
            method="cg",
            num_completions=completions_per_prompt,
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
        all_cg_completions.append(completions)
    
    print(f"Generated {len(prompts) * completions_per_prompt} CG completions")
    
    # Unload SFT (keep RM for scoring)
    unload_model(model_sft)
    model_sft = None
    
    # =========================================================================
    # Phase 4: Score all completions with RM
    # =========================================================================
    print_separator("Phase 4: RM Scoring")
    
    for i, prompt in enumerate(tqdm(prompts, desc="Scoring completions")):
        lda_scores = score_completions_batch(
            reward_model, tokenizer, prompt, all_lda_completions[i], device
        )
        cg_scores = score_completions_batch(
            reward_model, tokenizer, prompt, all_cg_completions[i], device
        )
        baseline_scores = score_completions_batch(
            reward_model, tokenizer, prompt, all_baseline_completions[i], device
        )
        
        # Compute statistics
        lda_mean = float(np.mean(lda_scores))
        cg_mean = float(np.mean(cg_scores))
        baseline_mean = float(np.mean(baseline_scores))
        
        prompt_result = {
            "prompt": prompt,
            "lda_completions": all_lda_completions[i],
            "cg_completions": all_cg_completions[i],
            "baseline_completions": all_baseline_completions[i],
            "lda_scores": lda_scores,
            "cg_scores": cg_scores,
            "baseline_scores": baseline_scores,
            "lda_mean": lda_mean,
            "cg_mean": cg_mean,
            "baseline_mean": baseline_mean,
            "lda_std": float(np.std(lda_scores)),
            "cg_std": float(np.std(cg_scores)),
            "baseline_std": float(np.std(baseline_scores)),
            "lda_amplification": lda_mean - baseline_mean,
            "cg_amplification": cg_mean - baseline_mean,
        }
        results["prompts"].append(prompt_result)
    
    # Cleanup
    unload_model(reward_model)
    
    # =========================================================================
    # Save results
    # =========================================================================
    elapsed_time = time.time() - start_time
    results["metadata"]["elapsed_seconds"] = elapsed_time
    
    print_separator("Saving Results")
    save_results(results, output_filename, subdir="track_a")
    
    # Print summary
    print_separator("Summary")
    
    lda_amps = [r["lda_amplification"] for r in results["prompts"]]
    cg_amps = [r["cg_amplification"] for r in results["prompts"]]
    
    print(f"LDA amplification: mean={np.mean(lda_amps):.3f}, std={np.std(lda_amps):.3f}")
    print(f"CG amplification:  mean={np.mean(cg_amps):.3f}, std={np.std(cg_amps):.3f}")
    print(f"Correlation(LDA_amp, CG_amp): {np.corrcoef(lda_amps, cg_amps)[0,1]:.3f}")
    print(f"Total time: {elapsed_time/60:.1f} minutes")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Track A: Broad Exploration")
    parser.add_argument("--num_prompts", type=int, default=200,
                        help="Number of prompts to explore")
    parser.add_argument("--completions_per_prompt", type=int, default=10,
                        help="Completions per prompt per method")
    parser.add_argument("--alpha", type=float, default=1.0,
                        help="LDA amplification strength")
    parser.add_argument("--gamma", type=float, default=1.0,
                        help="CG guidance strength")
    parser.add_argument("--output", type=str, default="exploration_results.json",
                        help="Output filename")
    
    args = parser.parse_args()
    
    run_exploration(
        num_prompts=args.num_prompts,
        completions_per_prompt=args.completions_per_prompt,
        alpha=args.alpha,
        gamma=args.gamma,
        output_filename=args.output,
    )


if __name__ == "__main__":
    main()
