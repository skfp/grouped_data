import numpy as np


############################################################################
# Custom probability distribution functions
############################################################################
def dagum_pdf(x, a, p, b):
    return (a * p) / x * ((x/b)**(a*p) / ((x/b)**a+1)**(p+1))

############################################################################
# Custom cumulative distribution functions
############################################################################
def dagum_cdf(x, a, p, b):
    """
    Compute the cumulative distribution function of the Dagum distribution.

    Parameters:
    -----------
    x : float or array-like
        Value(s) at which to evaluate the CDF
    a : float
        Shape parameter (a > 0)
    p : float
        Shape parameter (p > 0)
    b : float
        Scale parameter (b > 0)

    Returns:
    --------
    float or array-like
        CDF value(s) at x

    Notes:
    ------
    The Dagum distribution CDF is:
    F(x) = (1 + (b/x)^(-a))^(-p) for x > 0
    F(x) = 0 for x <= 0

    source: https://en.wikipedia.org/wiki/Dagum_distribution
    """
    x = np.asarray(x)

    # Handle edge cases
    result = np.zeros_like(x, dtype=float)

    # For x > 0, compute the CDF
    positive_mask = x > 0
    if np.any(positive_mask):
        x_pos = x[positive_mask]
        result[positive_mask] = (1 + (x_pos / b) ** (-a)) ** (-p)

    return result if result.shape else float(result)

def weibull_cdf_custom(x, beta, sigma):
    """
    Custom Weibull CDF implementation to avoid numerical issues

    Parameters:
    x: array of values
    beta: shape parameter
    sigma: scale parameter

    Returns:
    CDF values
    """
    x = np.asarray(x)
    # Handle negative values
    result = np.zeros_like(x, dtype=float)

    # Only compute for positive values
    mask = x > 0
    if np.any(mask):
        # Use log-space computation for numerical stability
        log_arg = beta * np.log(x[mask] / sigma)
        # Clip to avoid overflow
        log_arg = np.clip(log_arg, -700, 700)
        result[mask] = 1 - np.exp(-np.exp(log_arg))

    return result








