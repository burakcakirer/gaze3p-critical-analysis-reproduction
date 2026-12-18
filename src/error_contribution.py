"""Analytic decomposition of the count-estimator variance by epsilon.

For binary randomized response with p = e^eps / (1 + e^eps), the debiased
per-user estimate has variance p(1-p) / (2p-1)^2, whatever the true bit is.
The variance of the estimated count is the sum over users, so it can be split
exactly by privacy level. No sampling and no real participant data are used.
Output contains computed values only, not interpretation.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from mappings import all_mappings

N_USERS = 1200
EPS_MIN, EPS_MAX = 0.1, 5.0
# Same private-skewed distribution as synthetic_ldp_experiment.py.
LEVEL_PROBS = np.array([0.25, 0.20, 0.18, 0.15, 0.10, 0.07, 0.05])


def user_variance(eps):
    p = 1.0 / (1.0 + np.exp(-np.asarray(eps, dtype=float)))
    return p * (1.0 - p) / (2.0 * p - 1.0) ** 2


def decompose():
    rows = []
    for method in ("linear", "exponential", "sequential", "sigmoid"):
        eps = np.array([all_mappings(l, EPS_MIN, EPS_MAX)[method] for l in range(1, 8)])
        contribution = N_USERS * LEVEL_PROBS * user_variance(eps)
        for i in range(7):
            rows.append(dict(method=method, group=f"level {i + 1}", epsilon=eps[i],
                             user_share=LEVEL_PROBS[i],
                             per_user_variance=float(user_variance(eps[i])),
                             variance_share=contribution[i] / contribution.sum(),
                             count_std=np.sqrt(contribution.sum())))
    # Random baseline: epsilon ~ Uniform(EPS_MIN, EPS_MAX), integrated numerically
    # (midpoint rule) over bins of epsilon.
    edges = np.array([EPS_MIN, 0.5, 1.0, 2.0, EPS_MAX])
    share = np.diff(edges) / (EPS_MAX - EPS_MIN)
    means = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        h = (hi - lo) / 200_000
        means.append(user_variance(lo + h * (np.arange(200_000) + 0.5)).mean())
    contribution = N_USERS * share * np.array(means)
    for i in range(len(share)):
        rows.append(dict(method="random", group=f"eps {edges[i]:g}-{edges[i + 1]:g}",
                         epsilon=np.nan, user_share=share[i], per_user_variance=means[i],
                         variance_share=contribution[i] / contribution.sum(),
                         count_std=np.sqrt(contribution.sum())))
    v = float(user_variance(EPS_MIN))
    rows.append(dict(method="static_min", group="all users", epsilon=EPS_MIN, user_share=1.0,
                     per_user_variance=v, variance_share=1.0, count_std=np.sqrt(N_USERS * v)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = decompose()
    df.to_csv(ROOT / "outputs" / "error_contribution_by_level.csv", index=False, float_format="%.6f")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
