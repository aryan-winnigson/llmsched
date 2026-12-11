"""Output-length estimator: Bayesian, per agent template, learned online.

What is uncertain:  for each agent_type, log(output_tokens) ~ Normal(mu, sigma^2) with mu and
                    sigma^2 unknown.
Prior:              Normal-Inverse-Gamma(mu0, kappa0=1, alpha0=2, beta0). alpha0 = 2 keeps the
                    predictive variance finite before any observation. A new template's prior
                    is centred on the *class-level* posterior (pooled over all templates of the
                    class), so cold-start templates fall back to their class automatically.
Observation:        the true output length when a request completes (delayed labels: running
                    requests are not used as observations).
Prediction:         the posterior predictive is Student-t with nu = 2*alpha_n, location mu_n and
                    SCALE s_n = sqrt(beta_n (kappa_n + 1) / (alpha_n kappa_n)) on the log scale.
Running requests:   remaining output R_q(y) = Q_q(Y | Y > y) - y, where y = tokens produced so far.

Caveat (stated in the docs): generated lengths are clipped at ~p0.5/p99.5 per template, so the
Gaussian likelihood is approximately, not exactly, right; the update is approximately conjugate.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .model import DEADLINE, INTERACTIVE
from .stats_t import t_cdf, t_ppf
from .workload import CLASS_MAX_TOKENS

# Weak class-level priors: median guesses with a broad prior scale (~0.8 in log space).
CLASS_PRIOR_MEDIAN = {INTERACTIVE: 250.0, DEADLINE: 1800.0}
PRIOR_SCALE = 0.8


@dataclass
class NIG:
    mu: float
    kappa: float
    alpha: float
    beta: float
    n: int = 0

    @classmethod
    def weak(cls, median: float, scale: float) -> "NIG":
        kappa, alpha = 1.0, 2.0
        beta = scale * scale * alpha * kappa / (kappa + 1.0)   # so the predictive scale == scale
        return cls(math.log(median), kappa, alpha, beta)

    def update(self, x: float) -> None:
        k = self.kappa
        self.beta += k * (x - self.mu) ** 2 / (2.0 * (k + 1.0))
        self.mu = (k * self.mu + x) / (k + 1.0)
        self.kappa = k + 1.0
        self.alpha += 0.5
        self.n += 1

    @property
    def nu(self) -> float:
        return 2.0 * self.alpha

    @property
    def scale(self) -> float:
        return math.sqrt(self.beta * (self.kappa + 1.0) / (self.alpha * self.kappa))


class LengthEstimator:
    def __init__(self, mode: str = "learned", bias: float = 1.0):
        assert mode in ("learned", "oracle")
        self.mode = mode
        self.bias = bias
        self.class_post = {c: NIG.weak(m, PRIOR_SCALE) for c, m in CLASS_PRIOR_MEDIAN.items()}
        self.tmpl: dict[str, NIG] = {}
        self.tmpl_cls: dict[str, str] = {}
        self.oracle: dict[int, int] = {}
        self._cache: dict[tuple, float] = {}

    # ---- learning ---------------------------------------------------------------------
    def _post(self, agent_type: str, cls: str) -> NIG:
        nig = self.tmpl.get(agent_type)
        if nig is None:
            c = self.class_post[cls]
            # centred on the pooled class posterior, but weak (kappa=1, alpha=2)
            nig = NIG.weak(math.exp(c.mu), max(c.scale, 0.2))
            self.tmpl[agent_type] = nig
            self.tmpl_cls[agent_type] = cls
        return nig

    def observe(self, agent_type: str, cls: str, output_tokens: int) -> None:
        x = math.log(max(1, output_tokens))
        self._post(agent_type, cls).update(x)
        self.class_post[cls].update(x)
        self._cache.clear()

    # ---- prediction -------------------------------------------------------------------
    def quantile(self, agent_type: str, cls: str, q: float, request_id: int | None = None) -> float:
        """Predicted total output tokens at quantile q."""
        if self.mode == "oracle" and request_id is not None and request_id in self.oracle:
            return float(self.oracle[request_id])
        key = (agent_type, cls, q)
        v = self._cache.get(key)
        if v is None:
            nig = self._post(agent_type, cls)
            log_cap = math.log(CLASS_MAX_TOKENS[cls])
            v = math.exp(min(nig.mu + nig.scale * t_ppf(q, nig.nu), log_cap)) * self.bias
            v = min(v, CLASS_MAX_TOKENS[cls])
            self._cache[key] = v
        return v

    def remaining(self, agent_type: str, cls: str, q: float, y: int, request_id: int | None = None) -> float:
        """Predicted remaining output tokens for a request that has produced y tokens."""
        if self.mode == "oracle" and request_id is not None and request_id in self.oracle:
            return max(0.0, float(self.oracle[request_id] - y))
        if y <= 0:
            return self.quantile(agent_type, cls, q)
        cap = CLASS_MAX_TOKENS[cls]
        if y >= cap:
            return 1.0
        nig = self._post(agent_type, cls)
        p0 = t_cdf((math.log(y) - nig.mu) / nig.scale, nig.nu)
        p = min(p0 + q * (1.0 - p0), 1.0 - 1e-12)
        log_pred = min(nig.mu + nig.scale * t_ppf(p, nig.nu), math.log(cap))  # clamp BEFORE exp
        pred = math.exp(log_pred) * self.bias
        return max(0.0, min(pred, cap) - y)

    def state(self) -> dict:
        return {k: {"median": math.exp(v.mu), "scale": v.scale, "n": v.n, "nu": v.nu}
                for k, v in sorted(self.tmpl.items())}
