import numpy as np


def power_divergence(p, q, lambd, n, eps = 1e-6):
    p = np.maximum(p, eps)
    q = np.maximum(q, eps)
    if lambd == 0:
        return 2* np.sum(p * np.log((p/q)))
    else:
        return np.sum(p * ((p/q) ** lambd - 1)) / (lambd * (lambd + 1))

def hellinger_distance(p, q, eps = 1e-6):
    # Karunamuni2015, Section 2.2
    """Alternative Hellinger distance formulation"""
    # eps = 1e-10
    p_safe = np.maximum(p, eps)
    q_safe = np.maximum(q, eps)
    denominator = (np.sqrt(p_safe) + np.sqrt(q_safe)) ** 2
    denominator = np.maximum(denominator, eps)  # Avoid division by zero
    return np.sum(((p_safe - q_safe) ** 2) / denominator)

def kullback_leibler_divergence(p, q, eps=1e-6):
    """
    Kullback-Leibler divergence: KL(P||Q) = sum(p * log(p/q))
    
    Note: KL divergence is asymmetric. Returns infinity if q=0 where p>0.
    """
    mask = (p + q) > 0
    p_safe = p[mask] + eps
    q_safe = q[mask] + eps
    return np.sum(p_safe * np.log(p_safe)) - np.sum(p_safe * (np.log(q_safe)))

def jensen_shannon_divergence(p, q, eps=1e-6):
    """
    Jensen-Shannon divergence: JSD(P||Q) = 0.5 * KL(P||M) + 0.5 * KL(Q||M)
    where M = 0.5 * (P + Q)
    
    JSD is symmetric and bounded: 0 <= JSD <= log(2) for binary log.
    """
    mask = (p + q) > 0
    p_safe = p[mask] + eps
    q_safe = q[mask] + eps
    m = 0.5 * (p_safe + q_safe)
    
    return 0.5 * np.sum(p_safe * np.log(p_safe / m)) + \
           0.5 * np.sum(q_safe * np.log(q_safe / m))

def pearson_chi_square_divergence(p, q, eps=1e-6):
    """
    Compute Pearson's chi-square statistic.
    
    The statistic is defined as:
    X² = n * Σ[(p_i - q_i)² / q_i]
    
    where p_i are observed probabilities and q_i are estimated probabilities.
    
    Parameters
    ----------
    p : array-like
        Vector of observed probabilities (should sum to 1)
    q : array-like
        Vector of estimated probabilities (should sum to 1)
    n : int, optional
        Sample size multiplier (default=1). Use n > 1 when working with
        frequencies that have been normalized to probabilities.
    
    Returns
    -------
    float
        Pearson's chi-square statistic
    """
    
    if p.shape != q.shape:
        raise ValueError("Observed and estimated probability vectors must have the same shape")
    
    if not np.allclose(p.sum(), 1.0, atol=1e-6):
        raise ValueError(f"Observed probabilities should sum to 1, got {p.sum()}")
    
    if np.any(q <= 0):
        q = q + eps
    
    # Pearson's chi-square: X² = n * Σ[(p_i - q_i)² / q_i]
    chi_square = np.sum((p - q)**2 / q)
    
    return chi_square



