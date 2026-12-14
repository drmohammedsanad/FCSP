"""Statistical testing used across the six studies.

Paired tests over seeds (same seed = same split), Holm correction within a
dataset x metric family, Wilcoxon as a non-parametric check, bootstrap CIs and
Cohen's d_z effect size for paired designs.
"""
import numpy as np
from scipy import stats


def paired_tests(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    out = {"mean_a": a.mean(), "mean_b": b.mean(), "diff": d.mean(),
           "rel_change_pct": 100 * d.mean() / b.mean() if b.mean() != 0 else np.nan,
           "n": len(d)}
    if len(d) > 1 and d.std(ddof=1) > 0:
        out["t_p"] = float(stats.ttest_rel(a, b).pvalue)
        out["d_z"] = float(d.mean() / d.std(ddof=1))
    else:
        out["t_p"], out["d_z"] = 1.0, 0.0
    try:
        out["wilcoxon_p"] = float(stats.wilcoxon(a, b).pvalue) if np.any(d != 0) else 1.0
    except ValueError:
        out["wilcoxon_p"] = 1.0
    return out


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for rank, idx in enumerate(order):
        run = max(run, (m - rank) * p[idx])
        adj[idx] = min(1.0, run)
    return adj


def bootstrap_ci(x, n_boot=10000, alpha=0.05, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(1)
    return float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))
