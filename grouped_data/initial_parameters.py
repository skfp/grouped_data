import numpy as np
from scipy.optimize import fsolve
from scipy.special import gamma


def estimate_weibull_initial_params(bin_counts, boundaries):
    """
    Estimate initial parameters for Weibull distribution from binned data.
    
    Parameters
    ----------
    bin_counts : list
        List of observation counts in each bin [n_0, n_1, ..., n_9]
    boundaries : list
        List of bin boundaries [c_1, c_2, ..., c_9] (excluding 0 and infinity)
    
    Returns
    -------
    dict
        Dictionary containing 'shape' (beta_hat) and 'scale' (lambda_hat) estimates
    """
    bins_number = len(boundaries) + 1

    # Construct full boundaries including 0 and estimated upper bound for last bin
    full_boundaries = [0] + boundaries
    upper_last_bin = boundaries[-1] + (boundaries[-1] - boundaries[-2])
    full_boundaries.append(upper_last_bin)
    
    # Calculate midpoints for each bin (uniform distribution assumption)
    midpoints = []
    for i in range(bins_number):
        midpoint = (full_boundaries[i] + full_boundaries[i+1]) / 2
        midpoints.append(midpoint)
    
    # Calculate total number of observations
    n_total = sum(bin_counts)
    
    # Estimate mean (weighted average of midpoints)
    mu_hat = sum(bin_counts[i] * midpoints[i] for i in range(bins_number)) / n_total
    
    # Estimate median (find the bin containing the median and interpolate)
    cumulative_counts = 0
    median_position = n_total / 2
    
    for i in range(bins_number):
        cumulative_counts += bin_counts[i]
        if cumulative_counts >= median_position:
            # Linear interpolation within the bin assuming uniform distribution
            count_before = cumulative_counts - bin_counts[i]
            fraction_in_bin = (median_position - count_before) / bin_counts[i]
            m_hat = full_boundaries[i] + fraction_in_bin * (full_boundaries[i+1] - full_boundaries[i])
            break
    
    # Solve for shape parameter beta
    # Equation: mu_hat = m_hat / (log(2))^(1/beta) * Gamma(1 + 1/beta)
    def equation(beta):
        return m_hat / (np.log(2))**(1/beta) * gamma(1 + 1/beta) - mu_hat
    
    # Initial guess for beta (typically between 0.5 and 5 for many applications)
    beta_hat = fsolve(equation, x0=2.0)[0]
    
    # Calculate scale parameter
    lambda_hat = m_hat / (np.log(2))**(1/beta_hat)
    
    return {
        'shape': beta_hat,
        'scale': lambda_hat,
        'mean_estimate': mu_hat,
        'median_estimate': m_hat
    }


def est_var_of_grouped_data(counts, bins_bands):
    """
    Estimate the variance of a sample from grouped/binned data.
    
    Assumes uniform distribution within each bin and uses the standard
    formula for variance of grouped data: Var = E[X^2] - E[X]^2
    
    Parameters
    ----------
    counts : dict
        Dictionary with keys 0-9 and values as observation counts in each bin
    bins_bands : list
        List of bin boundaries [c_1, c_2, ..., c_9] (excluding 0 and infinity)
    
    Returns
    -------
    float
        Estimated variance of the sample
    """
    bins_number = len(bins_bands) + 1

    # Construct full boundaries including 0 and estimated upper bound for last bin
    full_boundaries = [0] + bins_bands
    upper_last_bin = bins_bands[-1] + (bins_bands[-1] - bins_bands[-2])
    full_boundaries.append(upper_last_bin)
    
    # Calculate midpoints for each bin (uniform distribution assumption)
    midpoints = []
    for i in range(bins_number):
        midpoint = (full_boundaries[i] + full_boundaries[i+1]) / 2
        midpoints.append(midpoint)
    
    # Calculate total number of observations
    n_total = sum(counts)
    
    # Estimate mean (E[X])
    mean_estimate = sum(counts[i] * midpoints[i] for i in range(bins_number)) / n_total
    
    # Estimate E[X^2]
    second_moment = sum(counts[i] * midpoints[i]**2 for i in range(bins_number)) / n_total
    
    # Variance = E[X^2] - E[X]^2
    variance_estimate = second_moment - mean_estimate**2
    
    return variance_estimate







