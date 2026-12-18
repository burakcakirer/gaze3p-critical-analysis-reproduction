"""Why does random epsilon win in our randomized-response test but not in the paper?

SYNTHETIC inputs only. Three checks on the same three rating distributions used
in extended_sensitivity_experiment.py (0% rating perturbation):

1. Closed form: the error of the debiased randomized-response (RR) count is
   predicted from the per-user variance e^eps / (e^eps - 1)^2 and compared with
   the simulated error. Also reports the variance share of users at eps_min.
2. Over-exposure: share of users rating 1-2 ("very private" end) who receive
   eps > 1. The count error cannot see this quantity.
3. Trust model: the same epsilons are used in a central personalized-DP count,
   the Sample mechanism of Jorgensen et al. (2015) with threshold t = eps_max:
   keep record i with probability (e^eps_i - 1)/(e^t - 1), count, add
   Laplace(1/t) noise. The paper's own benchmark code was not available, so this
   is an independent implementation and NOT a reproduction of its Table 4.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'src'))
from extended_sensitivity_experiment import (
    EPS_MAX, EPS_MIN, EPS_TABLE, METHODS, N_RUNS, N_USERS, PREVALENCE, SCENARIOS)

SEED = 20261218
EXPOSURE_LIMIT = 1.0


def rr_variance(eps):
    """Variance of one user's debiased randomized-response bit."""
    return np.exp(eps) / np.expm1(eps) ** 2


def keep_probability(eps, threshold=EPS_MAX):
    """Sample-mechanism inclusion probability (Jorgensen et al., 2015)."""
    return np.where(eps < threshold, np.expm1(eps) / np.expm1(threshold), 1.0)


def expected_rr_mae(method, probs):
    """Normal approximation: E|error| = sqrt(2/pi * N * mean variance)."""
    if method == 'static_min':
        mean_var = rr_variance(EPS_MIN)
    elif method == 'random':  # exact mean of the variance over U(eps_min, eps_max)
        mean_var = (1 / np.expm1(EPS_MIN) - 1 / np.expm1(EPS_MAX)) / (EPS_MAX - EPS_MIN)
    else:
        mean_var = np.dot(probs, rr_variance(EPS_TABLE[method]))
    return float(np.sqrt(2 / np.pi * N_USERS * mean_var))


def run():
    rng = np.random.default_rng(SEED)
    sim = pd.read_csv(ROOT / 'outputs' / 'extended_sensitivity_summary.csv')
    sim = sim[sim.perturbation == 0].set_index(['scenario', 'method']).mean_absolute_error
    rows = []
    for scenario, p in SCENARIOS.items():
        probs = np.asarray(p, dtype=float)
        errors = {m: [] for m in METHODS}
        exposed = {m: [] for m in METHODS}
        for _ in range(N_RUNS):
            levels = rng.choice(np.arange(1, 8), N_USERS, p=probs)
            bits = rng.binomial(1, PREVALENCE, N_USERS)
            random_eps = rng.uniform(EPS_MIN, EPS_MAX, N_USERS)
            coins = rng.random(N_USERS)
            noise = rng.laplace(scale=1 / EPS_MAX)
            private = levels <= 2
            for m in METHODS:
                if m == 'static_min':
                    # Uniform budget: plain eps_min-DP count, no sampling needed.
                    errors[m].append(abs(noise * EPS_MAX / EPS_MIN))
                    exposed[m].append(0.0)
                    continue
                eps = random_eps if m == 'random' else EPS_TABLE[m][levels - 1]
                est = np.sum(bits * (coins < keep_probability(eps))) + noise
                errors[m].append(abs(est - bits.sum()))
                exposed[m].append(np.mean(eps[private] > EXPOSURE_LIMIT))
        for m in METHODS:
            share = np.nan
            if m not in ('static_min', 'random'):
                v = probs * rr_variance(EPS_TABLE[m])
                share = v[np.isclose(EPS_TABLE[m], EPS_MIN)].sum() / v.sum()
            rows.append(dict(
                scenario=scenario, method=m,
                rr_mae_closed_form=expected_rr_mae(m, probs),
                rr_mae_simulated=sim[(scenario, m)],
                rr_variance_share_eps_min=share,
                private_users_eps_above_1=np.mean(exposed[m]),
                central_sample_mae=np.mean(errors[m]),
                central_sample_mae_ci95=1.96 * np.std(errors[m], ddof=1) / np.sqrt(N_RUNS),
            ))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / 'outputs' / 'discrepancy_analysis.csv', index=False, float_format='%.6f')
    print(out.to_string(index=False, float_format=lambda x: f'{x:.3f}'))
    return out


if __name__ == '__main__':
    run()
