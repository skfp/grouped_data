import numpy as np

from scipy.stats import t, burr12
from scipy.stats import gamma as gamma_dist
from scipy.special import gamma, polygamma
from scipy.special import beta as beta_function
from scipy import stats, integrate

import warnings





def calculate_gini_index(distribution, parameters):
    """
    Calculate the Gini index for a given probability distribution.

    Uses analytical formulas when available for better accuracy and speed:
    - Weibull: G = 1 - 2^(-1/k) where k is the shape parameter
    - Dagum: G = Gamma(p)*Gamma(2p+1/a)/(Gamma(2p)*Gamma(p+1/a)) where a, p are shape parameters

    For other distributions, uses numerical integration:
    G = (2/μ) * ∫[0 to 1] p * Q(p) dp - 1

    Parameters:
    -----------
    distribution : str
        Name of the probability distribution
    parameters : list
        List of parameters for the distribution

    Returns:
    --------
    float
        Gini index value (between 0 and 1)

    Raises:
    -------
    ValueError
        If distribution is not supported or parameters are invalid
    """

    # Check for analytical formulas first for better accuracy and speed
    dist_lower = distribution.lower()

    # ANALYTICAL FORMULAS FOR SPECIFIC DISTRIBUTIONS
    match dist_lower:
        case 'weibull':
            # Weibull distribution: G = 1 - 2^(-1/k) where k is the shape parameter
            if len(parameters) != 3:
                raise ValueError("Weibull distribution requires exactly 3 parameters: [shape, loc, scale]")
            k, loc, scale = parameters
            if k <= 0:
                raise ValueError("Weibull shape parameter must be positive")
            if loc != 0:
                raise ValueError("Weibull distribution Gini formula requires loc=0")

            gini = 1.0 - 2.0**(-1.0/k)
            return max(0.0, min(1.0, gini))

        case 'dagum':
            # Dagum distribution: G = (Gamma (p) * Gamma (2p+1/a)) / (Gamma (2p) * Gamma (p+1/a)) - 1
            # where Gamma is the Gamma function and a, p are shape parameters
            if len(parameters) != 3:
                raise ValueError("Dagum distribution requires exactly 3 parameters: [a, b, p]")
            a, p, b = parameters
            if a <= 0 or p <= 0:
                print(parameters)
                raise ValueError("Dagum shape parameters a and b must be positive")

            try:
                gini = (gamma(p) * gamma(2 * p + 1/a)) / (gamma(2 * p) * gamma(p + 1/a)) - 1
                return max(0.0, min(1.0, gini))

            except (ValueError, OverflowError) as e:
                raise ValueError(f"Cannot compute Dagum Gini analytically: {e}")
            
        case _:
            raise ValueError(f"Unsupported distribution: {dist_lower}")

def calculate_quantile_integral(distribution, parameters, curve_flag):
    """
    Calculate the integral from 0 to 1 of qZ or qD curves.

    Parameters:
    -----------
    distribution : str
        Name of the probability distribution (e.g., 'norm', 'uniform', 'gamma', 'beta', etc.)
    parameters : list
        List of parameters for the distribution
    curve_flag : str
        Either 'qZ' or 'qD' to specify which curve to integrate

    Returns:
    --------
    float
        Value of the integral from 0 to 1

    Raises:
    -------
    ValueError
        If distribution is not supported or curve_flag is invalid
    """

    # Validate curve_flag
    if curve_flag not in ['qZ', 'qD']:
        raise ValueError("curve_flag must be either 'qZ' or 'qD'")

    # Handle special distribution mappings and parameter formats
    distribution_mappings = {
        'weibull': 'weibull_min',
        'dagum': 'dagum'
    }


    # Create the frozen distribution with given parameters
    try:
        if distribution.lower() == 'dagum':
            # For Dagum distribution, we need to create a custom distribution
            # Dagum(a, p, b) according to https://en.wikipedia.org/wiki/Dagum_distribution
            if len(parameters) != 3:
                raise ValueError("Dagum distribution requires exactly 3 parameters: [a, p, b]")
            a, p, b = parameters

            class Dagum:
                def __init__(self, a, p, b):
                    self.a = a
                    self.p = p
                    self.b = b

                def ppf(self, q):
                    return self.b*(q**(-1/self.p)-1)**(-1/self.a)

            frozen_dist = Dagum(a, p, b)

        else:
            # Map distribution name if needed
            scipy_dist_name = distribution_mappings.get(distribution.lower(), distribution)

            # Get the distribution object from scipy.stats
            try:
                dist_obj = getattr(stats, scipy_dist_name)
            except AttributeError:
                raise ValueError(f"Distribution '{distribution}' is not supported by scipy.stats")

            frozen_dist = dist_obj(*parameters)

    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid parameters for distribution '{distribution}': {e}")

    def integrand(p):
        """
        Define the integrand function for qZ or qD
        """
        # Handle edge cases
        if p <= 0 or p >= 1:
            return 0

        try:
            if curve_flag == 'qZ':
                # qZ = 1 - Q(p/2) / Q(1/2 + p/2)
                numerator = frozen_dist.ppf(p/2)
                denominator = frozen_dist.ppf(0.5 + p/2)

                # Handle cases where denominator might be zero or infinite
                if denominator == 0 or not np.isfinite(denominator):
                    return 0

                q_value = 1 - numerator / denominator

            else:  # curve_flag == 'qD'
                # qD = 1 - Q(p/2) / Q(1 - p/2)
                numerator = frozen_dist.ppf(p/2)
                denominator = frozen_dist.ppf(1 - p/2)

                # Handle cases where denominator might be zero or infinite
                if denominator == 0 or not np.isfinite(denominator):
                    return 0

                q_value = 1 - numerator / denominator

            # Return 0 if the result is not finite
            if not np.isfinite(q_value):
                return 0

            return q_value

        except (ValueError, RuntimeError, OverflowError):
            # Return 0 for any numerical issues
            return 0

    # Suppress integration warnings for better output
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        try:
            # Use more robust integration bounds to avoid edge effects
            # Perform numerical integration from small epsilon to 1-epsilon
            epsilon = 1e-10
            result, error = integrate.quad(
                integrand,
                epsilon, 1-epsilon,
                limit=200,
                epsabs=1e-10,
                epsrel=1e-10
            )

            return result

        except (integrate.IntegrationWarning, RuntimeError) as e:
            # Try with different integration method if quad fails
            try:
                # Use fixed quadrature as fallback with more points
                x = np.linspace(1e-12, 1-1e-12, 2000)
                y = np.array([integrand(xi) for xi in x])
                # Filter out non-finite values
                mask = np.isfinite(y)
                if np.any(mask):
                    result = np.trapz(y[mask], x[mask])
                    return result
                else:
                    return 0.0
            except:
                raise RuntimeError(f"Integration failed: {e}")
   




