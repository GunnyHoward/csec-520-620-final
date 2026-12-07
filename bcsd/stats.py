import numpy as np


def bootstrap_ci(x, n=1000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), (n, len(x)))
    means = x[idx].mean(1)
    return float(x.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap(a, b, n=1000, alpha=0.05, seed=0):
    """Paired difference a-b over the SAME queries: mean, CI, and paired effect size d_z."""
    d = np.asarray(a, float) - np.asarray(b, float)
    mean, lo, hi = bootstrap_ci(d, n, alpha, seed)
    sd = d.std(ddof=1) if len(d) > 1 else float("nan")
    return dict(diff=mean, lo=lo, hi=hi, d_z=float(mean / sd) if sd and sd > 0 else float("nan"), n=int(len(d)))
