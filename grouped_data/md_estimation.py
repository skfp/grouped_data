import numpy as np

from scipy.stats import weibull_min
from scipy.optimize import minimize

import sys
sys.path.append("../")
from grouped_data.custom_distributions_functions import weibull_cdf_custom, dagum_cdf
from grouped_data.initial_parameters import estimate_weibull_initial_params
from grouped_data.md_loss_functions import hellinger_distance, jensen_shannon_divergence, kullback_leibler_divergence, power_divergence, pearson_chi_square_divergence
from grouped_data.compute_indices  import calculate_quantile_integral, calculate_gini_index


# defining constants
max_shape_parameter = 10
bnds = ((0, max_shape_parameter), (0, np.inf))
bins_bands_dict = {'a':list(np.array([1.0, 1.5, 2.5, 3.5, 5.0, 7.5, 10, 15, 20])),
                    'a5':list(np.array([0.1, 0.5, 1.25, 2.5, 5.0, 7.5, 10, 20, 50])),
                    'a8':list(np.array([0.2, 0.5, 1.25, 2.5, 3.5, 5.0, 7.5, 12.5, 20])),
                    'a10':list(np.array([1.0, 1.5, 2.5, 3.5, 5.0, 7.5, 10, 15, 20])),
                    'a12':list(np.array([1.0, 1.5, 2.5, 3.5, 5.0, 6.5, 9, 11, 15])),
                    'a16':list(np.array([1.0, 1.5, 2.5, 3.5, 4.0, 5.0, 6.0, 8.0, 10])),
                    'a20':list(np.array([1.5, 2.5, 3.5, 4.0, 5.0, 5.5, 6.0, 7.0, 8.5])),
                    'a30':list(np.array([1.5, 2.5, 3.5, 4.0, 5.0, 5.5, 6.0, 7.0, 8.5])),
                    'e':list(np.array([1.5, 2.0, 2.5, 3.0, 3.5, 5.0, 6, 7, 8]))
    }
pars_bands_dict = {'weibull':((0, max_shape_parameter), (0, np.inf)),
                   'dagum':((0, 10), (0, 1), (0, np.inf))}


def bin_vector(data, bin_edges=[1.0, 1.5, 2.5, 3.5, 5.0, 7.5, 10, 15, 20]):
    """
    Divide a vector of numbers into bins based on specified boundaries.

    Parameters:
    data: list or array of numbers to bin
    bin_edges: list of bin boundary values (creates n+1 bins from n edges)

    Returns:
    dict: bin ranges as keys and counts as values
    """

    # Create bin boundaries - we need one more boundary for the rightmost bin
    boundaries = [0] + bin_edges + [float('inf')]

    # Create bin labels for better readability
    bin_labels = []
    for i in range(len(boundaries) - 1):
        left = boundaries[i]
        right = boundaries[i + 1]

        # Format the bin labels nicely
        if left == -float('inf'):
            label = f"< {right}"
        elif right == float('inf'):
            label = f">= {left}"
        else:
            label = f"[{left}, {right})"

        bin_labels.append(label)

    # Initialize counts for all bins (including potentially empty ones)
    bin_counts = {label: 0 for label in bin_labels}

    # Count occurrences in each bin
    for value in data:
        for i in range(len(boundaries) - 1):
            if boundaries[i] <= value < boundaries[i + 1]:
                bin_counts[bin_labels[i]] += 1
                break
        else:
            # Handle edge case where value equals the last boundary
            if value == boundaries[-2]:
                bin_counts[bin_labels[-2]] += 1

    return np.array([i for i in bin_counts.values()])


def negative_log_likelihood_general(params, group_bands, bins_probabilities, fit_distribution):
    log_likelihood = 0.0
    eps = 1e-8

    for i, (lower, upper) in enumerate(group_bands):
        # Calculate the probability of falling into the current band
        match fit_distribution:
            case 'weibull':
                beta, sigma = params
                prob = weibull_min.cdf(upper, beta, scale=sigma) - weibull_min.cdf(lower, beta, scale=sigma)
            case 'dagum':
                a, p, b = params
                prob = dagum_cdf(upper, a, p, b) - dagum_cdf(lower, a, p, b)
            case _:
                raise ValueError(f"Unsupported distribution: {fit_distribution}")
        # Add the contribution of the current band to the log-likelihood
        if prob > 0:
            log_likelihood += bins_probabilities[i] * np.log(np.maximum(prob, eps))

    return -log_likelihood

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

def find_starting_point_and_bounds(fit_distribution, counts, bins_bands, n):
    match fit_distribution:
        case 'weibull':
            starting_point_params = estimate_weibull_initial_params(counts, bins_bands)
            starting_point = (starting_point_params['shape'], starting_point_params['scale'])
            est_var_x = est_var_of_grouped_data(counts, bins_bands)
            as_var_shape = (starting_point[0]**2)/(1+est_var_x)
            as_var_sigma = (starting_point[1]**2)/(n * starting_point[0]**2)
            bounds = ((0.01, 0.01 + starting_point[0] + 30 * np.sqrt(as_var_shape)),
            (0.01, 0.01 + starting_point[1] + np.max(np.array([30 * np.sqrt(as_var_sigma), 2 * starting_point[1]]))))
        case 'dagum':
            starting_point = (3, 0.5, 5)
            bounds=[(0.05, 20), (0.05, 3), (0.05, np.inf)]
            # starting_point = (3, 0.5, 30)  # for income esl
            # bounds=[(0.05, 20), (0.05, 3), (0.05, np.inf)]  # for income esl
        case _:
            raise ValueError(f"Unsupported distribution: {fit_distribution}")

    return starting_point, bounds

def find_true_cdf(fit_distribution, bins_bands, params):
    match fit_distribution:
        case 'weibull':
            beta, sigma = params
            true_cdf = weibull_cdf_custom(bins_bands, beta, sigma)
        case 'dagum':
            a, p, b = params
            true_cdf = dagum_cdf(bins_bands, a, p, b)
        case _:
            raise ValueError(f"Unsupported distribution: {fit_distribution}")
    return true_cdf

def find_minimum(x, eps, dist = 'HD', fit_distribution='weibull', bins_code=None, lambd=0.5, 
                bins_bands=None, counts=None, bins_probabilities=None, n=None):
    """
    Finds the minimum of a function of two variables.

    Parameters:
    - f: a function f(x, y) to minimize.
    - x0: initial guess as a tuple or list (x0, y0).

    Returns:
    - result: the optimization result containing the minimum point and value.
    """

    if n is None:
        if x is None:
            n = np.sum(counts)
        if counts is None:            
            n = len(x)

    # count bins
    if bins_bands is None:
        bins_bands = bins_bands_dict[bins_code]
    if counts is None:
        counts = bin_vector(x, bins_bands)
    if bins_probabilities is None:
        bins_probabilities = counts / n

    group_bands = [(0, bins_bands[0])] + [(bins_bands[i], bins_bands[i+1]) for i in range(len(bins_bands) - 1)] + [(bins_bands[-1], np.inf)]

    # find starting point and bounds for optimisation methods
    starting_point, bnds = find_starting_point_and_bounds(fit_distribution, counts, bins_bands, n)

    def negative_log_likelihood(params):
        return negative_log_likelihood_general(params, group_bands, bins_probabilities, fit_distribution)

    # Wrapper to accept a single vector input
    def func_to_minimize(params):
        true_cdf = find_true_cdf(fit_distribution, bins_bands, params)
        true_pdf = np.concatenate(([true_cdf[0]], true_cdf[1:]-true_cdf[0:len(true_cdf)-1], [1-true_cdf[-1]]))

        match dist:
            case 'HD':
                return hellinger_distance(bins_probabilities, true_pdf)
            case 'JSD':
                return jensen_shannon_divergence(bins_probabilities, true_pdf)
            case 'KLD':
                return kullback_leibler_divergence(bins_probabilities, true_pdf)
            case 'PD':
                return power_divergence(bins_probabilities, true_pdf, lambd, n)
            case 'CHIP':
                return pearson_chi_square_divergence(bins_probabilities, true_pdf)
            case _:
                raise ValueError(f"Unsupported distance metric: {dist}")


    result = minimize(func_to_minimize, starting_point, tol=eps, bounds=bnds)
    if result.fun > 10000:
        starting_point = list(starting_point)
        starting_point[0] = starting_point[0] / 3
        starting_point = tuple(starting_point)
        result = minimize(func_to_minimize, starting_point, tol=eps, bounds=bnds)

    # transform parameters vector to the same format for all distributions for indices computations
    if fit_distribution == 'weibull':
        fit_params = [result.x[0], 0, result.x[1]]
    else:
        fit_params = result.x

    # minimum of the divergence
    target_function_value = result.fun

    # compute indices: qZI, qDI, Gini index
    qzi =  calculate_quantile_integral(fit_distribution, fit_params, 'qZ')
    qdi =  calculate_quantile_integral(fit_distribution, fit_params, 'qD')
    gi = calculate_gini_index(fit_distribution, fit_params)

    return np.concatenate((result.x, np.array([np.sum(counts == 0), qzi, qdi, gi, target_function_value])))







