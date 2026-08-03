import numpy as np
import pandas as pd
from scipy.stats import weibull_min, t, burr12
from scipy.stats import beta as beta_dist
from scipy import stats, integrate
from joblib import Parallel, delayed
import argparse
import warnings


def gb2_qf(prob, shape1, scale, shape2, shape3):
    prob = np.asarray(prob)
    pr = np.sort(prob)
    ord = np.argsort(prob)
    z1 = beta_dist.qf(pr[pr <= 0.5], shape2, shape3)
    z2 = beta_dist.qf(1 - pr[pr > 0.5], shape3, shape2)
    y = np.array([z1/(1 - z1), (1 - z2)/z2])
    quant = y[ord]
    return(scale * quant**(1/shape1))

class LogT:
    def __init__(self, alpha, beta, eta):
        self.alpha = alpha
        self.beta = beta
        self.eta = eta
        self.t_dist = stats.t(eta)

    def ppf(self, q):
        return self.beta*np.exp(self.alpha*t.ppf(q, df=self.eta))

class GB2:
    def __init__(self, a, b, p, q):
        self.a = a
        self.b = b
        self.p = p
        self.q = q

    def ppf(self, u):
        return gb2_qf(u, self.a, self.b, self.p, self.q)
    
class Dagum:
    def __init__(self, a, p, b):
        self.a = a
        self.p = p
        self.b = b

    def ppf(self, q):
        inner = np.maximum(q**(-1/self.p) - 1, 1e-300)
        return self.b * inner**(-1/self.a)

class Burr12:
    def __init__(self, c, d, scale):
        self.c = c
        self.d = d
        self.scale = scale

    def ppf(self, q):
        return burr12.ppf(q, self.c, self.d, scale = self.scale)

distribution_mappings = {
    'weibull': 'weibull_min',
}

def inequality_curve(u, distribution, params, curve_flag):
    scipy_dist_name = distribution_mappings.get(distribution.lower(), distribution)
    try:
        dist_obj = getattr(stats, scipy_dist_name)
        frozen_dist = dist_obj(*params)
    except AttributeError:
        match scipy_dist_name:
            case 'dagum':
                # Dagum(a, p, b) according to https://en.wikipedia.org/wiki/Dagum_distribution
                if len(params) != 3:
                    raise ValueError("Dagum distribution requires exactly 3 parameters: [a, p, b]")
                a, p, b = params
                frozen_dist = Dagum(a, p, b)
            case _:
                raise ValueError(f"Distribution '{distribution}' is not supported by scipy.stats")
    if curve_flag == 'qZ':
        numerator = frozen_dist.ppf(u/2)
        denominator = frozen_dist.ppf(0.5 + u/2)
        # Handle cases where denominator might be zero or infinite
        if denominator == 0 or not np.isfinite(denominator):
            return 0
        curve_value = 1 - numerator / denominator
    if curve_flag == 'qD':
        numerator = frozen_dist.ppf(u/2)
        denominator = frozen_dist.ppf(1 - u/2)
        # Handle cases where denominator might be zero or infinite
        if denominator == 0 or not np.isfinite(denominator):
            return 0
        curve_value = 1 - numerator / denominator
    return curve_value

def mise_computation_one_sample(sd, fd, sd_params, fd_params, curve_flag):
    def mise_integrand(p):
        return (inequality_curve(p, sd, sd_params, curve_flag) - inequality_curve(p, fd, fd_params, curve_flag))**2
    # Suppress integration warnings for better output
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            # Use more robust integration bounds to avoid edge effects
            # Perform numerical integration from small epsilon to 1-epsilon
            epsilon = 1e-10
            result, error = integrate.quad(
                mise_integrand,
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
                y = np.array([mise_integrand(xi) for xi in x])
                # Filter out non-finite values
                mask = np.isfinite(y)
                if np.any(mask):
                    result = np.trapz(y[mask], x[mask])
                    return result
                else:
                    return 0.0
            except:
                raise RuntimeError(f"Integration failed: {e}")
            
def compute_mise_for_case(sd, fd, sd_params, curve_flag, distance, bc, n):
    # fetch estimated params
    if sd == 'weibull':
        param_label = int(np.round(sd_params[0]*10))
        param_last_col = 2
    else:
        param_label = ''
        param_last_col = 3
    if distance == 'PD':
        file_name = f'results/{sd}_{fd}_{sd_params}_{bc}{param_label}_{n}_PD_667.csv'
    else:
        file_name = f'results/{sd}_{fd}_{sd_params}_{bc}{param_label}_{n}_{distance}.csv'
    print(file_name)
    imported_results = pd.read_csv(file_name)
    fd_params_all = imported_results.iloc[:, 1:(param_last_col + 1)]
    mise_results = Parallel(n_jobs=-1)(delayed(mise_computation_one_sample)(sd, fd, sd_params, fd_params_all.iloc[i, :], curve_flag) for i in range(len(fd_params_all)))
    if distance == 'PD':
        output_file_name = f'results/{sd}_{fd}_{sd_params}_{bc}{param_label}_{n}_{curve_flag}_PD_667_mise.csv'
    else:
        output_file_name = f'results/{sd}_{fd}_{sd_params}_{bc}{param_label}_{n}_{curve_flag}_{distance}_mise.csv'
    pd.DataFrame(mise_results).to_csv(output_file_name)
    return(mise_results)


bc = 'a'
n = 100
betas = [2.0]
betas = [0.5, 0.8, 1.0, 1.2, 1.6, 2.0]
params_list = [(2.8, 0.5, 8.0), (2.2, 0.4, 9.0), (4.6, 0.3, 11.0), (4.0, 0.7, 4.0), (6.0, 0.15, 15.0), (3.2, 0.7, 4.0), (3.7, 0.3, 13.0)]
params_list_e = [(4.0, 0.7, 4.0), (3.2, 0.7, 4.0)]

def run(args):
    distance = args.distance
    sd = 'weibull'
    for sd_params in params_list:
        if sd_params in params_list_e:
            bc = 'e'
        else:
            bc = 'a'
        compute_mise_for_case(sd, 'dagum', sd_params, 'qZ', distance, bc, n)
        compute_mise_for_case(sd, 'dagum', sd_params, 'qD', distance, bc, n)

    sd = 'dagum'
    for beta in betas:
        sd_params = (beta, 5)
        compute_mise_for_case(sd, 'weibull', sd_params, 'qZ', distance, bc, n)
        compute_mise_for_case(sd, 'weibull', sd_params, 'qD', distance, bc, n)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--distance", type=str, default='HD', help="Name of the divergence")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()


# example usage:
# python mise_computation.py --distance HD
