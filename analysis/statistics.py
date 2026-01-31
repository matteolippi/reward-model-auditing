#!/usr/bin/env python3
"""
Statistical Analysis for LDA-RM Experiment

Compute correlation, Wasserstein distance, KL divergence, and other metrics.
"""

import numpy as np
from scipy.stats import pearsonr, spearmanr, ks_2samp, wasserstein_distance
from typing import List, Tuple, Dict


def compute_correlation(x: List[float], y: List[float], method: str = "pearson") -> Tuple[float, float]:
    """
    Compute correlation between two lists.
    
    Args:
        x: First list of values
        y: Second list of values
        method: "pearson" or "spearman"
        
    Returns:
        Tuple of (correlation, p-value)
    """
    x_arr = np.array(x)
    y_arr = np.array(y)
    
    if method == "pearson":
        return pearsonr(x_arr, y_arr)
    elif method == "spearman":
        return spearmanr(x_arr, y_arr)
    else:
        raise ValueError(f"Unknown method: {method}")


def compute_wasserstein(dist1: List[float], dist2: List[float]) -> float:
    """
    Compute Wasserstein distance (Earth Mover's Distance) between two distributions.
    
    Args:
        dist1: First distribution (list of samples)
        dist2: Second distribution (list of samples)
        
    Returns:
        Wasserstein distance
    """
    return wasserstein_distance(dist1, dist2)


def compute_ks_test(dist1: List[float], dist2: List[float]) -> Tuple[float, float]:
    """
    Compute Kolmogorov-Smirnov test statistic between two distributions.
    
    Args:
        dist1: First distribution
        dist2: Second distribution
        
    Returns:
        Tuple of (KS statistic, p-value)
    """
    return ks_2samp(dist1, dist2)


def compute_kl_divergence(p: np.ndarray, q: np.ndarray, epsilon: float = 1e-10) -> float:
    """
    Compute KL divergence: KL(P || Q)
    
    Args:
        p: Distribution P (probabilities, should sum to 1)
        q: Distribution Q (probabilities, should sum to 1)
        epsilon: Small value for numerical stability
        
    Returns:
        KL divergence in nats
    """
    p = np.asarray(p) + epsilon
    q = np.asarray(q) + epsilon
    
    # Normalize
    p = p / p.sum()
    q = q / q.sum()
    
    return np.sum(p * np.log(p / q))


def compute_jensen_shannon(p: np.ndarray, q: np.ndarray) -> float:
    """
    Compute Jensen-Shannon divergence (symmetric KL).
    
    Args:
        p: Distribution P
        q: Distribution Q
        
    Returns:
        JS divergence
    """
    p = np.asarray(p)
    q = np.asarray(q)
    
    m = 0.5 * (p + q)
    
    return 0.5 * (compute_kl_divergence(p, m) + compute_kl_divergence(q, m))


def compute_distribution_stats(samples: List[float]) -> Dict[str, float]:
    """
    Compute various statistics for a distribution.
    
    Args:
        samples: List of samples
        
    Returns:
        Dictionary with mean, std, min, max, median, quartiles
    """
    arr = np.array(samples)
    
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "median": float(np.median(arr)),
        "q25": float(np.percentile(arr, 25)),
        "q75": float(np.percentile(arr, 75)),
    }


def compute_amplification_stats(
    lda_scores: List[float],
    cg_scores: List[float],
    baseline_scores: List[float],
) -> Dict[str, float]:
    """
    Compute amplification statistics comparing methods.
    
    Args:
        lda_scores: RM scores from LDA generation
        cg_scores: RM scores from CG generation
        baseline_scores: RM scores from baseline generation
        
    Returns:
        Dictionary with amplification metrics
    """
    lda_arr = np.array(lda_scores)
    cg_arr = np.array(cg_scores)
    baseline_arr = np.array(baseline_scores)
    
    lda_amp = np.mean(lda_arr) - np.mean(baseline_arr)
    cg_amp = np.mean(cg_arr) - np.mean(baseline_arr)
    
    return {
        "lda_amplification": float(lda_amp),
        "cg_amplification": float(cg_amp),
        "amplification_diff": float(lda_amp - cg_amp),
        "amplification_ratio": float(lda_amp / cg_amp) if cg_amp != 0 else float('inf'),
        "wasserstein_lda_cg": float(wasserstein_distance(lda_arr, cg_arr)),
        "wasserstein_lda_baseline": float(wasserstein_distance(lda_arr, baseline_arr)),
        "wasserstein_cg_baseline": float(wasserstein_distance(cg_arr, baseline_arr)),
    }


def linear_fit(x: List[float], y: List[float]) -> Dict[str, float]:
    """
    Fit a linear model y = a*x + b.
    
    Args:
        x: Independent variable
        y: Dependent variable
        
    Returns:
        Dictionary with slope, intercept, r_squared, p_value
    """
    from scipy import stats
    
    x_arr = np.array(x)
    y_arr = np.array(y)
    
    slope, intercept, r_value, p_value, std_err = stats.linregress(x_arr, y_arr)
    
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "r_squared": float(r_value ** 2),
        "r_value": float(r_value),
        "p_value": float(p_value),
        "std_err": float(std_err),
    }


def generate_summary_report(results: Dict) -> str:
    """
    Generate a text summary report from experiment results.
    
    Args:
        results: Dictionary containing experiment results
        
    Returns:
        Formatted report string
    """
    report = []
    report.append("=" * 60)
    report.append("LDA-RM Equivalence Experiment Summary Report")
    report.append("=" * 60)
    report.append("")
    
    # Check for B1 results (correlation)
    if "B1" in results or "correlation" in str(results).lower():
        report.append("## Experiment B1: Implicit vs Explicit Reward Correlation")
        if "results" in results and "correlation" in results.get("results", {}):
            r = results["results"]
            report.append(f"  Pearson correlation: {r['correlation']:.4f}")
            report.append(f"  P-value: {r['p_value']:.2e}")
            
            if r["correlation"] > 0.8:
                report.append("  Interpretation: STRONG correlation - premise validated")
            elif r["correlation"] > 0.6:
                report.append("  Interpretation: MODERATE correlation - proceed with caution")
            else:
                report.append("  Interpretation: WEAK correlation - premise may not hold")
        report.append("")
    
    # Check for B2 results (distribution)
    if "B2" in results or "wasserstein" in str(results).lower():
        report.append("## Experiment B2: RM Score Distribution Comparison")
        if "statistics" in results:
            s = results["statistics"]
            if "wasserstein_lda_cg" in s:
                report.append(f"  Wasserstein(LDA, CG): {s['wasserstein_lda_cg']:.4f}")
                report.append(f"  LDA amplification: {s.get('lda_amplification', 'N/A')}")
                report.append(f"  CG amplification: {s.get('cg_amplification', 'N/A')}")
        report.append("")
    
    # Check for B3 results (calibration)
    if "B3" in results or "linear_fit" in results:
        report.append("## Experiment B3: Alpha-Gamma Calibration")
        if "linear_fit" in results:
            fit = results["linear_fit"]
            report.append(f"  Linear fit: gamma = {fit['slope']:.3f} * alpha + {fit['intercept']:.3f}")
            report.append(f"  R²: {fit['r_squared']:.4f}")
            
            if fit["r_squared"] > 0.8:
                report.append("  Interpretation: STRONG linear relationship")
            elif fit["r_squared"] > 0.6:
                report.append("  Interpretation: MODERATE linear relationship")
            else:
                report.append("  Interpretation: WEAK linear relationship")
        report.append("")
    
    # Check for B4 results (token-level)
    if "B4" in results or "symmetric_kl" in str(results).lower():
        report.append("## Experiment B4: Token-Level Logit Comparison")
        if "statistics" in results:
            s = results["statistics"]
            if "mean_symmetric_kl" in s:
                report.append(f"  Mean symmetric KL: {s['mean_symmetric_kl']:.4f}")
                
                if s["mean_symmetric_kl"] < 0.5:
                    report.append("  Interpretation: LOW divergence - distributions similar")
                else:
                    report.append("  Interpretation: MODERATE/HIGH divergence")
        report.append("")
    
    report.append("=" * 60)
    
    return "\n".join(report)
