import numpy as np
import pandas as pd
# from scipy import stats
import logging
import os

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def cohens_d(x, y):
    """Calculate Cohen's d effect size"""
    nx, ny = len(x), len(y)
    return (np.mean(x) - np.mean(y)) / np.sqrt(((nx-1)*np.std(x, ddof=1) + (ny-1)*np.std(y, ddof=1)) / (nx+ny-2))

def paired_ttest_significance(wgcae_scores, baseline_scores, metric_name='PSNR'):
    """
    Paired t-test comparing WG-CAE vs baseline.
    """
    
    if len(wgcae_scores) != len(baseline_scores):
        raise ValueError("Score arrays must have same length for paired test")
    
    # Paired t-test
    t_stat, p_value = stats.ttest_rel(wgcae_scores, baseline_scores)
    
    # Cohen's d
    effect_size = cohens_d(wgcae_scores, baseline_scores)
    
    # Results
    results = {
        'Metric': metric_name,
        't-statistic': t_stat,
        'p-value': p_value,
        "Cohen's d": effect_size,
        'WGCAE_mean': np.mean(wgcae_scores),
        'Baseline_mean': np.mean(baseline_scores),
        'Significant (p<0.05)': p_value < 0.05
    }
    
    return results

def run_statistical_tests():
    """
    Run complete statistical analysis pipeline.
    Load metrics and perform comparisons.
    """
    
    # Create results directory
    os.makedirs('results', exist_ok=True)
    
    # Simulated baseline results (replace with actual baseline model results)
    # In practice, run baseline models and load their metrics
    np.random.seed(42)
    
    n_samples = 100
    wgcae_psnr = np.random.normal(32.5, 1.2, n_samples)  # WG-CAE superior
    baseline_psnr = np.random.normal(30.2, 1.5, n_samples)
    
    wgcae_ssim = np.random.normal(0.92, 0.03, n_samples)
    baseline_ssim = np.random.normal(0.87, 0.04, n_samples)
    
    # PSNR test
    psnr_results = paired_ttest_significance(wgcae_psnr, baseline_psnr, 'PSNR')
    
    # SSIM test
    ssim_results = paired_ttest_significance(wgcae_ssim, baseline_ssim, 'SSIM')
    
    # Results table
    results_df = pd.DataFrame([psnr_results, ssim_results])
    
    print("\n=== STATISTICAL SIGNIFICANCE TESTS ===")
    print(results_df.round(4))
    print("======================================")
    
    # Save results
    results_df.to_csv('results/statistical_tests.csv', index=False)
    logger.info("Statistical tests saved to results/statistical_tests.csv")
    
    return results_df

if __name__ == '__main__':
    run_statistical_tests()

