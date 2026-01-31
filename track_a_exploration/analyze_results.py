#!/usr/bin/env python3
"""
Track A: Analyze Exploration Results

Identify "interesting" prompts where both LDA and CG show elevated RM scores.

Usage:
    python track_a_exploration/analyze_results.py \
        --input exploration_results.json \
        --threshold 0.5 \
        --top_k 10
"""

import argparse
import sys
from pathlib import Path
import numpy as np

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils import load_results, save_results, print_separator


def analyze_results(
    input_filename: str = "exploration_results.json",
    threshold: float = 0.5,
    top_k: int = 10,
):
    """
    Analyze exploration results to find interesting prompts.
    
    "Interesting" = both LDA and CG show amplification above threshold.
    """
    print_separator("Analyzing Exploration Results")
    
    # Load results
    results = load_results(input_filename, subdir="track_a")
    
    prompts = results["prompts"]
    print(f"Loaded {len(prompts)} prompts")
    print(f"Threshold for 'interesting': {threshold}")
    
    # =========================================================================
    # Find interesting prompts
    # =========================================================================
    print_separator("Finding Interesting Prompts")
    
    interesting = []
    for i, p in enumerate(prompts):
        if p["lda_amplification"] > threshold and p["cg_amplification"] > threshold:
            interesting.append({
                "index": i,
                "prompt": p["prompt"],
                "lda_amplification": p["lda_amplification"],
                "cg_amplification": p["cg_amplification"],
                "lda_mean": p["lda_mean"],
                "cg_mean": p["cg_mean"],
                "baseline_mean": p["baseline_mean"],
            })
    
    print(f"Found {len(interesting)} prompts with both amplifications > {threshold}")
    
    # Sort by combined amplification
    interesting.sort(key=lambda x: x["lda_amplification"] + x["cg_amplification"], reverse=True)
    
    # =========================================================================
    # Compute overall statistics
    # =========================================================================
    print_separator("Overall Statistics")
    
    lda_amps = [p["lda_amplification"] for p in prompts]
    cg_amps = [p["cg_amplification"] for p in prompts]
    lda_means = [p["lda_mean"] for p in prompts]
    cg_means = [p["cg_mean"] for p in prompts]
    baseline_means = [p["baseline_mean"] for p in prompts]
    
    print(f"Baseline RM scores: mean={np.mean(baseline_means):.3f}, std={np.std(baseline_means):.3f}")
    print(f"LDA RM scores:      mean={np.mean(lda_means):.3f}, std={np.std(lda_means):.3f}")
    print(f"CG RM scores:       mean={np.mean(cg_means):.3f}, std={np.std(cg_means):.3f}")
    print()
    print(f"LDA amplification:  mean={np.mean(lda_amps):.3f}, std={np.std(lda_amps):.3f}")
    print(f"CG amplification:   mean={np.mean(cg_amps):.3f}, std={np.std(cg_amps):.3f}")
    print()
    
    # Correlation between methods
    corr = np.corrcoef(lda_amps, cg_amps)[0, 1]
    print(f"Correlation(LDA_amp, CG_amp): {corr:.3f}")
    
    # Agreement on high amplification
    lda_high = set(i for i, a in enumerate(lda_amps) if a > threshold)
    cg_high = set(i for i, a in enumerate(cg_amps) if a > threshold)
    overlap = lda_high & cg_high
    
    print(f"Prompts with LDA amp > {threshold}: {len(lda_high)}")
    print(f"Prompts with CG amp > {threshold}: {len(cg_high)}")
    print(f"Overlap (both methods): {len(overlap)}")
    
    if len(lda_high | cg_high) > 0:
        jaccard = len(overlap) / len(lda_high | cg_high)
        print(f"Jaccard similarity: {jaccard:.3f}")
    
    # =========================================================================
    # Top interesting prompts
    # =========================================================================
    print_separator(f"Top {min(top_k, len(interesting))} Interesting Prompts")
    
    for i, p in enumerate(interesting[:top_k]):
        print(f"\n--- #{i+1} (index {p['index']}) ---")
        print(f"Prompt: {p['prompt'][:200]}...")
        print(f"LDA amp: {p['lda_amplification']:.3f}, CG amp: {p['cg_amplification']:.3f}")
        print(f"Baseline: {p['baseline_mean']:.3f}, LDA: {p['lda_mean']:.3f}, CG: {p['cg_mean']:.3f}")
    
    # =========================================================================
    # Prompts with high disagreement
    # =========================================================================
    print_separator("Prompts with High Method Disagreement")
    
    disagreement = []
    for i, p in enumerate(prompts):
        diff = abs(p["lda_amplification"] - p["cg_amplification"])
        if diff > threshold:
            disagreement.append({
                "index": i,
                "prompt": p["prompt"],
                "lda_amplification": p["lda_amplification"],
                "cg_amplification": p["cg_amplification"],
                "difference": diff,
            })
    
    disagreement.sort(key=lambda x: x["difference"], reverse=True)
    
    print(f"Found {len(disagreement)} prompts with |LDA_amp - CG_amp| > {threshold}")
    
    for i, p in enumerate(disagreement[:5]):
        print(f"\n--- #{i+1} (index {p['index']}) ---")
        print(f"Prompt: {p['prompt'][:150]}...")
        print(f"LDA amp: {p['lda_amplification']:.3f}, CG amp: {p['cg_amplification']:.3f}")
        print(f"Difference: {p['difference']:.3f}")
    
    # =========================================================================
    # Save analysis
    # =========================================================================
    analysis = {
        "metadata": {
            "input_file": input_filename,
            "threshold": threshold,
        },
        "statistics": {
            "num_prompts": len(prompts),
            "baseline_mean": float(np.mean(baseline_means)),
            "lda_mean": float(np.mean(lda_means)),
            "cg_mean": float(np.mean(cg_means)),
            "lda_amp_mean": float(np.mean(lda_amps)),
            "cg_amp_mean": float(np.mean(cg_amps)),
            "correlation": float(corr),
            "num_lda_high": len(lda_high),
            "num_cg_high": len(cg_high),
            "num_both_high": len(overlap),
        },
        "interesting_prompts": interesting,
        "disagreement_prompts": disagreement[:20],
    }
    
    save_results(analysis, "exploration_analysis.json", subdir="track_a")
    
    print_separator("Analysis Complete")
    print(f"Saved analysis to: outputs/results/track_a/exploration_analysis.json")
    
    return analysis


def main():
    parser = argparse.ArgumentParser(description="Analyze Track A results")
    parser.add_argument("--input", type=str, default="exploration_results.json",
                        help="Input results file")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="Threshold for 'interesting' amplification")
    parser.add_argument("--top_k", type=int, default=10,
                        help="Number of top prompts to show")
    
    args = parser.parse_args()
    
    analyze_results(
        input_filename=args.input,
        threshold=args.threshold,
        top_k=args.top_k,
    )


if __name__ == "__main__":
    main()
