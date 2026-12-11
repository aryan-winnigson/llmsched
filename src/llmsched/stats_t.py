"""Student-t CDF and quantile, standard library only (so it runs in Pyodide without scipy).

CDF via the regularized incomplete beta function (Lentz continued fraction, as in Numerical
Recipes 6.4); quantile by safeguarded Newton iterations on the CDF. For nu > 200 the
Cornish-Fisher expansion is used (its error is O(nu^-3), < 1e-7 there). Accuracy is tested
against scipy reference values committed in tests/fixtures/t_quantiles.json.
"""
from __future__ import annotations

import math
from statistics import NormalDist

_N = NormalDist()


def _betacf(a: float, b: float, x: float) -> float:
    fpmin = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > fpmin else fpmin)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > fpmin else fpmin)
        c = 1.0 + aa / c
        c = c if abs(c) > fpmin else fpmin
        de = d * c
        h *= de
        if abs(de - 1.0) < 1e-15:
            break
    return h


def betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)
    bt = math.exp(lbt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_cdf(t: float, nu: float) -> float:
    x = nu / (nu + t * t)
    tail = 0.5 * betainc(nu / 2.0, 0.5, x)
    return 1.0 - tail if t > 0 else tail


def t_pdf(t: float, nu: float) -> float:
    lc = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)
    return math.exp(lc - (nu + 1) / 2 * math.log1p(t * t / nu))


def _cornish_fisher(p: float, nu: float) -> float:
    z = _N.inv_cdf(p)
    return z + (z ** 3 + z) / (4 * nu) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * nu ** 2)


def t_ppf(p: float, nu: float) -> float:
    """Quantile of the standard Student-t with nu degrees of freedom."""
    p = min(max(p, 1e-12), 1.0 - 1e-12)
    if nu > 200:
        return _cornish_fisher(p, nu)
    if p < 0.5:
        return -t_ppf(1.0 - p, nu)
    if p == 0.5:
        return 0.0
    # bracket [0, hi] then safeguarded Newton
    lo, hi = 0.0, max(1.0, _cornish_fisher(p, nu))
    while t_cdf(hi, nu) < p:
        lo, hi = hi, hi * 2.0
    t = min(max(_cornish_fisher(p, nu), lo), hi)
    for _ in range(100):
        f = t_cdf(t, nu) - p
        if abs(f) < 1e-13:
            break
        if f < 0:
            lo = t
        else:
            hi = t
        dens = t_pdf(t, nu)
        step = f / dens if dens > 0 else float("inf")
        nt = t - step
        if not (lo < nt < hi):
            nt = 0.5 * (lo + hi)
        if abs(nt - t) < 1e-12 * max(1.0, abs(t)):
            t = nt
            break
        t = nt
    return t
