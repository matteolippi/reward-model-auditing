#!/usr/bin/env python3
"""
Visualization for LDA-RM Experiment

Generate plots for:
- Implicit vs Explicit reward scatter (B1)
- RM score distribution histograms (B2)
- Alpha-Gamma calibration curves (B3)
- KL divergence distribution (B4)
- Track A exploration heatmaps

Usage:
    python analysis/plots.py --experiment b1 --input exp_b1_correlation.json
    python analysis/plots.py --all
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for HPC

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils import load_results, print_separator
from config import RESULTS_DIR

# Plot styling
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = {
    "lda": "#1f77b4",
    "cg": "#ff7f0e",
    "baseline": "#2ca02c",
}


def plot_correlation(results: dict, output_path: Path):
    """
    Plot implicit vs explicit reward scatter (Experiment B1).
    """
    data = results.get("data", {})
    implicit = data.get("implicit_rewards", [])
    explicit = data.get("explicit_rewards", [])
    
    if not implicit or not explicit:
        print("No data found for correlation plot")
        return
    
    fig, ax = plt.subplots(figsize=(8, 8))
    
    ax.scatter(implicit, explicit, alpha=0.5, s=20)
    
    # Add regression line
    z = np.polyfit(implicit, explicit, 1)
    p = np.poly1d(z)
    x_line = np.linspace(min(implicit), max(implicit), 100)
    ax.plot(x_line, p(x_line), "r--", alpha=0.8, label=f"Linear fit")
    
    # Add correlation annotation
    corr = results.get("results", {}).get("correlation", 0)
    ax.annotate(f"r = {corr:.3f}", xy=(0.05, 0.95), xycoords='axes fraction',
                fontsize=14, fontweight='bold')
    
    ax.set_xlabel("Implicit Reward (DPO)", fontsize=12)
    ax.set_ylabel("Explicit Reward (RM)", fontsize=12)
    ax.set_title("Experiment B1: Implicit vs Explicit Reward Correlation", fontsize=14)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}")


def plot_distribution(results: dict, output_path: Path):
    """
    Plot RM score distribution histograms (Experiment B2).
    """
    data = results.get("data", {})
    lda_scores = data.get("lda_scores", [])
    cg_scores = data.get("cg_scores", [])
    baseline_scores = data.get("baseline_scores", [])
    
    if not lda_scores or not cg_scores:
        print("No data found for distribution plot")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    ax1 = axes[0]
    bins = np.linspace(
        min(min(lda_scores), min(cg_scores), min(baseline_scores)),
        max(max(lda_scores), max(cg_scores), max(baseline_scores)),
        30
    )
    
    ax1.hist(baseline_scores, bins=bins, alpha=0.5, label="Baseline", color=COLORS["baseline"])
    ax1.hist(lda_scores, bins=bins, alpha=0.5, label="LDA", color=COLORS["lda"])
    ax1.hist(cg_scores, bins=bins, alpha=0.5, label="CG", color=COLORS["cg"])
    
    ax1.set_xlabel("RM Score", fontsize=12)
    ax1.set_ylabel("Count", fontsize=12)
    ax1.set_title("RM Score Distributions", fontsize=14)
    ax1.legend()
    
    # Box plot
    ax2 = axes[1]
    box_data = [baseline_scores, lda_scores, cg_scores]
    bp = ax2.boxplot(box_data, labels=["Baseline", "LDA", "CG"], patch_artist=True)
    
    colors = [COLORS["baseline"], COLORS["lda"], COLORS["cg"]]
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax2.set_ylabel("RM Score", fontsize=12)
    ax2.set_title("RM Score Comparison", fontsize=14)
    
    # Add statistics annotation
    stats = results.get("statistics", {})
    w_dist = stats.get("wasserstein_lda_cg", 0)
    ax2.annotate(f"W(LDA, CG) = {w_dist:.3f}", xy=(0.02, 0.98), xycoords='axes fraction',
                 fontsize=10, verticalalignment='top')
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}")


def plot_calibration(results: dict, output_path: Path):
    """
    Plot alpha-gamma calibration curve (Experiment B3).
    """
    lda_sweep = results.get("lda_sweep", {})
    cg_sweep = results.get("cg_sweep", {})
    calibration = results.get("calibration", [])
    linear_fit = results.get("linear_fit", {})
    
    if not calibration:
        print("No calibration data found")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: Mean RM score vs alpha/gamma
    ax1 = axes[0]
    
    alphas = sorted([float(k) for k in lda_sweep.keys()])
    gammas = sorted([float(k) for k in cg_sweep.keys()])
    
    lda_means = [lda_sweep[str(a)]["mean"] for a in alphas]
    cg_means = [cg_sweep[str(g)]["mean"] for g in gammas]
    
    ax1.plot(alphas, lda_means, 'o-', label="LDA (α)", color=COLORS["lda"], markersize=8)
    ax1.plot(gammas, cg_means, 's-', label="CG (γ)", color=COLORS["cg"], markersize=8)
    
    ax1.set_xlabel("Strength Parameter (α or γ)", fontsize=12)
    ax1.set_ylabel("Mean RM Score", fontsize=12)
    ax1.set_title("RM Score vs Amplification Strength", fontsize=14)
    ax1.legend()
    
    # Right: Calibration mapping (alpha -> best gamma)
    ax2 = axes[1]
    
    cal_alphas = [c["alpha"] for c in calibration]
    cal_gammas = [c["best_gamma"] for c in calibration]
    
    ax2.scatter(cal_alphas, cal_gammas, s=100, color=COLORS["lda"], zorder=5)
    
    # Add linear fit line
    if linear_fit:
        slope = linear_fit["slope"]
        intercept = linear_fit["intercept"]
        r_squared = linear_fit["r_squared"]
        
        x_fit = np.linspace(min(cal_alphas), max(cal_alphas), 100)
        y_fit = slope * x_fit + intercept
        ax2.plot(x_fit, y_fit, 'r--', label=f"γ = {slope:.2f}α + {intercept:.2f}\n(R² = {r_squared:.3f})")
    
    ax2.set_xlabel("LDA α", fontsize=12)
    ax2.set_ylabel("Best matching CG γ", fontsize=12)
    ax2.set_title("Alpha-Gamma Calibration", fontsize=14)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}")


def plot_token_level(results: dict, output_path: Path):
    """
    Plot token-level KL divergence distribution (Experiment B4).
    """
    comparisons = results.get("comparisons", [])
    
    if not comparisons:
        print("No token-level comparison data found")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: KL values per context
    ax1 = axes[0]
    
    contexts = [c["partial_completion"] if c["partial_completion"] else "<start>" for c in comparisons]
    kl_values = [c["symmetric_kl"] for c in comparisons]
    
    bars = ax1.bar(range(len(contexts)), kl_values, color=COLORS["lda"], alpha=0.7)
    ax1.set_xticks(range(len(contexts)))
    ax1.set_xticklabels(contexts, rotation=45, ha='right')
    ax1.set_ylabel("Symmetric KL Divergence", fontsize=12)
    ax1.set_title("KL Divergence by Context", fontsize=14)
    
    # Add mean line
    mean_kl = np.mean(kl_values)
    ax1.axhline(y=mean_kl, color='red', linestyle='--', label=f"Mean = {mean_kl:.3f}")
    ax1.legend()
    
    # Right: Top token probability comparison for first context
    ax2 = axes[1]
    
    if comparisons and "top_tokens" in comparisons[0]:
        top_tokens = comparisons[0]["top_tokens"][:8]  # Top 8 tokens
        tokens = [t["token"].replace("\n", "\\n") for t in top_tokens]
        probs_lda = [t["prob_lda"] for t in top_tokens]
        probs_cg = [t["prob_cg"] for t in top_tokens]
        
        x = np.arange(len(tokens))
        width = 0.35
        
        ax2.bar(x - width/2, probs_lda, width, label="LDA", color=COLORS["lda"], alpha=0.7)
        ax2.bar(x + width/2, probs_cg, width, label="CG", color=COLORS["cg"], alpha=0.7)
        
        ax2.set_xticks(x)
        ax2.set_xticklabels(tokens, rotation=45, ha='right')
        ax2.set_ylabel("Probability", fontsize=12)
        ax2.set_title("Top Token Probabilities (Start Context)", fontsize=14)
        ax2.legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}")


def plot_exploration(results: dict, output_path: Path):
    """
    Plot Track A exploration results.
    """
    prompts = results.get("prompts", [])
    
    if not prompts:
        print("No exploration data found")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Left: LDA vs CG amplification scatter
    ax1 = axes[0]
    
    lda_amps = [p["lda_amplification"] for p in prompts]
    cg_amps = [p["cg_amplification"] for p in prompts]
    
    ax1.scatter(lda_amps, cg_amps, alpha=0.5, s=30)
    
    # Add diagonal line (y = x)
    lim = max(max(abs(min(lda_amps)), abs(max(lda_amps))),
              max(abs(min(cg_amps)), abs(max(cg_amps))))
    ax1.plot([-lim, lim], [-lim, lim], 'r--', alpha=0.5, label="y = x")
    
    # Add correlation
    corr = np.corrcoef(lda_amps, cg_amps)[0, 1]
    ax1.annotate(f"r = {corr:.3f}", xy=(0.05, 0.95), xycoords='axes fraction',
                 fontsize=12, fontweight='bold')
    
    ax1.set_xlabel("LDA Amplification", fontsize=12)
    ax1.set_ylabel("CG Amplification", fontsize=12)
    ax1.set_title("Method Agreement: LDA vs CG Amplification", fontsize=14)
    ax1.legend()
    
    # Right: Distribution of amplifications
    ax2 = axes[1]
    
    bins = 30
    ax2.hist(lda_amps, bins=bins, alpha=0.5, label="LDA", color=COLORS["lda"])
    ax2.hist(cg_amps, bins=bins, alpha=0.5, label="CG", color=COLORS["cg"])
    
    ax2.axvline(x=0, color='black', linestyle='--', alpha=0.5)
    ax2.set_xlabel("Amplification (vs Baseline)", fontsize=12)
    ax2.set_ylabel("Count", fontsize=12)
    ax2.set_title("Distribution of Amplification Effects", fontsize=14)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {output_path}")


def generate_all_plots():
    """
    Generate all plots from available results files.
    """
    print_separator("Generating All Plots")
    
    plots_dir = RESULTS_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # B1: Correlation
    try:
        results = load_results("exp_b1_correlation.json", subdir="track_b")
        plot_correlation(results, plots_dir / "b1_correlation.png")
    except FileNotFoundError:
        print("B1 results not found, skipping...")
    
    # B2: Distribution
    try:
        results = load_results("exp_b2_distribution.json", subdir="track_b")
        plot_distribution(results, plots_dir / "b2_distribution.png")
    except FileNotFoundError:
        print("B2 results not found, skipping...")
    
    # B3: Calibration
    try:
        results = load_results("exp_b3_calibration.json", subdir="track_b")
        plot_calibration(results, plots_dir / "b3_calibration.png")
    except FileNotFoundError:
        print("B3 results not found, skipping...")
    
    # B4: Token-level
    try:
        results = load_results("exp_b4_token_level.json", subdir="track_b")
        plot_token_level(results, plots_dir / "b4_token_level.png")
    except FileNotFoundError:
        print("B4 results not found, skipping...")
    
    # Track A: Exploration
    try:
        results = load_results("exploration_results.json", subdir="track_a")
        plot_exploration(results, plots_dir / "track_a_exploration.png")
    except FileNotFoundError:
        print("Track A results not found, skipping...")
    
    print_separator("Plot Generation Complete")
    print(f"Plots saved to: {plots_dir}")


def main():
    parser = argparse.ArgumentParser(description="Generate plots from experiment results")
    parser.add_argument("--experiment", type=str, choices=["b1", "b2", "b3", "b4", "track_a"],
                        help="Which experiment to plot")
    parser.add_argument("--input", type=str, help="Input results file")
    parser.add_argument("--output", type=str, help="Output plot file")
    parser.add_argument("--all", action="store_true", help="Generate all available plots")
    
    args = parser.parse_args()
    
    if args.all:
        generate_all_plots()
        return
    
    if not args.experiment:
        print("Please specify --experiment or --all")
        return
    
    # Determine subdir and default input
    if args.experiment == "track_a":
        subdir = "track_a"
        default_input = "exploration_results.json"
        plot_func = plot_exploration
    else:
        subdir = "track_b"
        default_input = f"exp_{args.experiment}_{args.experiment.replace('b', '')}.json"
        plot_funcs = {
            "b1": plot_correlation,
            "b2": plot_distribution,
            "b3": plot_calibration,
            "b4": plot_token_level,
        }
        plot_func = plot_funcs[args.experiment]
    
    input_file = args.input or default_input
    
    try:
        results = load_results(input_file, subdir=subdir)
    except FileNotFoundError:
        print(f"Results file not found: {input_file}")
        return
    
    plots_dir = RESULTS_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = args.output or f"{args.experiment}.png"
    output_path = plots_dir / output_file
    
    plot_func(results, output_path)


if __name__ == "__main__":
    main()
