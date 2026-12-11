"""Paired statistics across seeds (same trace for every scheduler within a seed)."""
from __future__ import annotations

import math

import pandas as pd

T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262,
        10: 2.228, 14: 2.145, 19: 2.093, 29: 2.045}


def tcrit(df: int) -> float:
    return T975.get(df, 1.96 if df > 29 else T975[min(T975, key=lambda k: abs(k - df))])


def mean_ci(x: pd.Series):
    x = x.dropna()
    n = len(x)
    if n < 2:
        return x.mean(), float("nan")
    return x.mean(), tcrit(n - 1) * x.std(ddof=1) / math.sqrt(n)


def paired_vs(df: pd.DataFrame, metric: str, base: str = "FCFS", keys=("scenario", "rho", "beta")) -> pd.DataFrame:
    """For each scenario and scheduler: mean and 95% CI of (scheduler - base) on the same seed."""
    keys = list(keys)
    b = df[df.scheduler == base][keys + ["seed", metric]].rename(columns={metric: "base"})
    m = df.merge(b, on=keys + ["seed"], how="inner")
    m["diff"] = m[metric] - m["base"]
    rows = []
    for k, g in m.groupby(keys + ["scheduler"], dropna=False):
        mu, ci = mean_ci(g["diff"])
        rows.append(dict(zip(keys + ["scheduler"], k), mean_diff=mu, ci95=ci, n=len(g),
                         mean=g[metric].mean(), base_mean=g["base"].mean()))
    return pd.DataFrame(rows)


def agg(df: pd.DataFrame, metrics, keys=("scenario", "rho", "beta", "scheduler")) -> pd.DataFrame:
    rows = []
    for k, g in df.groupby(list(keys), dropna=False):
        r = dict(zip(keys, k))
        for m in metrics:
            mu, ci = mean_ci(g[m])
            r[m], r[m + "_ci"] = mu, ci
        rows.append(r)
    return pd.DataFrame(rows)
