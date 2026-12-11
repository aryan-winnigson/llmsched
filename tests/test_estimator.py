"""Estimator: exact t-quantiles, conjugate learning, calibration, conditional remaining length."""
import json
import math
import random
from pathlib import Path

import pytest

from llmsched.estimator import NIG, LengthEstimator
from llmsched.model import DEADLINE, INTERACTIVE
from llmsched.stats_t import t_cdf, t_ppf

FIX = json.loads((Path(__file__).parent / "fixtures" / "t_quantiles.json").read_text())


@pytest.mark.parametrize("fx", FIX, ids=lambda f: f"nu{f['nu']}-q{f['q']}")
def test_t_quantile_matches_scipy(fx):
    tol = 1e-6 if fx["nu"] <= 200 else 1e-4   # nu > 200 uses Cornish-Fisher by design
    assert abs(t_ppf(fx["q"], fx["nu"]) - fx["t"]) < tol * max(1, abs(fx["t"]))
    assert abs(t_cdf(1.3, fx["nu"]) - fx["cdf_at_1.3"]) < 1e-9


def test_far_tail_does_not_overflow():
    v = t_ppf(1 - 1e-12, 4.0)
    assert math.isfinite(v) and v > 100


def test_prior_predictive_finite_at_n0():
    nig = NIG.weak(250, 0.8)
    assert math.isfinite(nig.scale) and abs(nig.scale - 0.8) < 1e-12 and nig.nu == 4


def test_posterior_converges():
    rng = random.Random(1)
    e = LengthEstimator()
    for _ in range(3000):
        e.observe("t", DEADLINE, round(rng.lognormvariate(math.log(1500), 0.4)))
    nig = e.tmpl["t"]
    assert abs(math.exp(nig.mu) / 1500 - 1) < 0.03
    assert abs(nig.scale / 0.4 - 1) < 0.08


def test_online_p90_coverage():
    rng = random.Random(2)
    e = LengthEstimator()
    hits = n = 0
    for i in range(3000):
        y = round(rng.lognormvariate(math.log(400), 0.45))
        if i >= 30:
            hits += y <= e.quantile("t", INTERACTIVE, 0.9)
            n += 1
        e.observe("t", INTERACTIVE, y)
    assert 0.87 <= hits / n <= 0.93


def test_cold_start_falls_back_to_class():
    e = LengthEstimator()
    for _ in range(200):
        e.observe("a", DEADLINE, 3000)
    # a never-seen template of the same class starts near the class posterior, not the prior
    assert 2000 < e.quantile("brand_new", DEADLINE, 0.5) < 4000


def test_remaining_length_properties():
    rng = random.Random(3)
    e = LengthEstimator()
    for _ in range(500):
        e.observe("t", DEADLINE, round(rng.lognormvariate(math.log(1800), 0.35)))
    prev_total = 0.0
    for y in [0, 100, 500, 1000, 1800, 3000, 4500, 4990]:
        rem = e.remaining("t", DEADLINE, 0.9, y)
        assert rem >= 0
        total = y + rem
        assert total >= prev_total - 1e-6          # predicted total never decreases
        prev_total = total
    assert e.remaining("t", DEADLINE, 0.9, 4990) <= 10   # near the cap -> almost done
    # 6-sigma outlier still running: no crash, finite answer
    assert math.isfinite(e.remaining("t", DEADLINE, 0.97, 4999))


def test_conditional_quantile_calibrated_on_running_requests():
    """Among requests still running at y tokens, the p90 remaining should cover ~90%."""
    rng = random.Random(4)
    e = LengthEstimator()
    sample = [round(rng.lognormvariate(math.log(1000), 0.4)) for _ in range(4000)]
    for y in sample[:2000]:
        e.observe("t", DEADLINE, y)
    y0 = 1000
    alive = [y for y in sample[2000:] if y > y0]
    rem = e.remaining("t", DEADLINE, 0.9, y0)
    cov = sum(y - y0 <= rem for y in alive) / len(alive)
    assert 0.85 <= cov <= 0.95


def test_oracle_and_bias_modes():
    e = LengthEstimator("oracle")
    e.oracle = {7: 1234}
    assert e.quantile("t", DEADLINE, 0.9, 7) == 1234
    assert e.remaining("t", DEADLINE, 0.9, 1000, 7) == 234
    b = LengthEstimator(bias=2.0)
    assert abs(b.quantile("t", DEADLINE, 0.5) / LengthEstimator().quantile("t", DEADLINE, 0.5) - 2) < 1e-9
