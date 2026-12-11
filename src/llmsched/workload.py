"""Seeded synthetic workload -> list[Request] (and trace CSV via trace.py).

Every random draw comes from ``random.Random(seed)`` (stdlib Mersenne Twister), so the same
seed produces the same trace in CPython and in Pyodide.

Workload model:
* Agent templates, each with log-normal input/output lengths. Caps sit at ~p0.5/p99.5 of
  each template (median * exp(+-2.576 sigma)) so clipping affects ~1% of draws.
* Class mix by count (default 75% interactive).
* Deadline = arrival + slack x (requester's *estimate* of the time on an idle L40S).
  The requester's estimate is the true time x lognormal(0, 0.3) noise, so the true length
  does not leak into deadlines exactly.
* Load rho = lambda / sum_g(1 / E[S_g]) where E[S_g] is the mean service time of the job mix
  on GPU g, prefill included (Monte Carlo with a fixed seed).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field, replace

from . import timing
from .model import A10G, DEADLINE, INTERACTIVE, L40S, US, Request, default_fleet


@dataclass(frozen=True)
class Template:
    name: str
    cls: str
    weight: float
    in_median: float
    in_sigma: float
    out_median: float
    out_sigma: float

    def caps(self, median: float, sigma: float) -> tuple[int, int]:
        z = 2.576
        return max(1, round(median * math.exp(-z * sigma))), round(median * math.exp(z * sigma))


INTERACTIVE_TEMPLATES = (
    Template("chat", INTERACTIVE, 0.50, 1200, 0.45, 300, 0.40),
    Template("code_assist", INTERACTIVE, 0.25, 2500, 0.40, 380, 0.40),
    Template("tool_router", INTERACTIVE, 0.25, 1500, 0.40, 90, 0.35),
)
DEADLINE_TEMPLATES = (
    Template("daily_report", DEADLINE, 0.40, 6000, 0.40, 1800, 0.35),
    Template("research_summary", DEADLINE, 0.30, 9000, 0.35, 1200, 0.35),
    Template("data_extraction", DEADLINE, 0.30, 4000, 0.40, 2200, 0.30),
)

# Tightness groups: (name, share, slack_lo, slack_hi, log_uniform)
TIGHTNESS = (
    ("tight", 0.30, 1.2, 2.0, False),
    ("medium", 0.50, 2.0, 5.0, False),
    ("loose", 0.20, 5.0, 60.0, True),
)

# Max output tokens per class: a real gateway knows the max_tokens setting, so the scheduler
# may use these as upper bounds. Every template's output cap is below its class cap.
CLASS_MAX_TOKENS = {INTERACTIVE: 1000, DEADLINE: 5000}


@dataclass(frozen=True)
class WorkloadParams:
    seed: int = 0
    rho: float = 0.85
    duration_s: float = 7200.0
    interactive_share: float = 0.75
    requester_noise_sigma: float = 0.30
    out_scale: float = 1.0       # multiplies every template's output median (explorer knob)
    tightness: tuple = TIGHTNESS
    # burst scenario (None = steady Poisson only)
    burst_beta: float | None = None
    burst_at_s: float = 1800.0
    burst_window_s: float = 3600.0   # burst deadlines spread over [0.75, 1.25] x window after landing


def _lognormal_capped(rng: random.Random, median: float, sigma: float) -> int:
    lo, hi = round(median * math.exp(-2.576 * sigma)), round(median * math.exp(2.576 * sigma))
    x = rng.lognormvariate(math.log(median), sigma)
    return int(min(hi, max(max(1, lo), round(x))))


def _pick(rng: random.Random, templates) -> Template:
    u = rng.random() * sum(t.weight for t in templates)
    acc = 0.0
    for t in templates:
        acc += t.weight
        if u <= acc:
            return t
    return templates[-1]


def _scaled(t: Template, out_scale: float) -> Template:
    return t if out_scale == 1.0 else replace(t, out_median=t.out_median * out_scale)


def idle_l40s_s(n_in: int, n_out: int) -> float:
    return timing.prefill_seconds(n_in, L40S) + timing.decode_seconds(n_out, L40S)


def _draw_job(rng: random.Random, cls: str, p: WorkloadParams):
    templates = INTERACTIVE_TEMPLATES if cls == INTERACTIVE else DEADLINE_TEMPLATES
    t = _scaled(_pick(rng, templates), p.out_scale)
    n_in = _lognormal_capped(rng, t.in_median, t.in_sigma)
    n_out = min(_lognormal_capped(rng, t.out_median, t.out_sigma), CLASS_MAX_TOKENS[cls])
    return t, n_in, n_out


def _deadline_fields(rng: random.Random, arrival_us: int, n_in: int, n_out: int, p: WorkloadParams):
    u = rng.random()
    acc = 0.0
    group = p.tightness[-1]
    for g in p.tightness:
        acc += g[1]
        if u <= acc:
            group = g
            break
    name, _, lo, hi, logu = group
    slack = math.exp(rng.uniform(math.log(lo), math.log(hi))) if logu else rng.uniform(lo, hi)
    true_s = idle_l40s_s(n_in, n_out)
    estimate_s = true_s * math.exp(rng.gauss(0.0, p.requester_noise_sigma))
    deadline_us = arrival_us + round(slack * estimate_s * US)
    feasible = deadline_us - arrival_us >= round(true_s * US)
    return name, estimate_s, deadline_us, feasible


def mean_service_s(p: WorkloadParams, n: int = 20000, mc_seed: int = 12345) -> dict[str, float]:
    """E[S_g] of the job mix on each GPU type, prefill included (Monte Carlo, fixed seed)."""
    rng = random.Random(mc_seed)
    tot = {"A10G": 0.0, "L40S": 0.0}
    for _ in range(n):
        cls = INTERACTIVE if rng.random() < p.interactive_share else DEADLINE
        _, n_in, n_out = _draw_job(rng, cls, p)
        for spec in (A10G, L40S):
            tot[spec.name] += timing.prefill_seconds(n_in, spec) + timing.decode_seconds(n_out, spec)
    return {k: v / n for k, v in tot.items()}


def fleet_capacity_jobs_per_s(p: WorkloadParams) -> float:
    es = mean_service_s(p)
    return sum(1.0 / es[g.type] for g in default_fleet())


def arrival_rate(p: WorkloadParams) -> float:
    return p.rho * fleet_capacity_jobs_per_s(p)


def generate(p: WorkloadParams) -> list[Request]:
    rng = random.Random(p.seed)
    lam = arrival_rate(p)
    reqs: list[Request] = []
    t = 0.0
    while True:
        t += rng.expovariate(lam)
        if t >= p.duration_s:
            break
        arrival_us = round(t * US)
        cls = INTERACTIVE if rng.random() < p.interactive_share else DEADLINE
        tmpl, n_in, n_out = _draw_job(rng, cls, p)
        if cls == INTERACTIVE:
            reqs.append(Request(len(reqs), arrival_us, cls, tmpl.name, n_in, n_out))
        else:
            name, est, dl, feas = _deadline_fields(rng, arrival_us, n_in, n_out, p)
            reqs.append(Request(len(reqs), arrival_us, cls, tmpl.name, n_in, n_out, dl, name, est, feas))
    if p.burst_beta is not None:
        reqs = _add_burst(reqs, p)
    return reqs


def _add_burst(background: list[Request], p: WorkloadParams) -> list[Request]:
    """Add a burst of deadline jobs sized by overload factor beta.

    beta = W_burst / C_resid, both in A10G-seconds:
      W_burst = sum over burst jobs of their true service time on an A10G (prefill included)
      C_resid = sum over GPUs of idle seconds inside [t_b, t_b + window] in a background-only
                FCFS run, x kappa_g = E[p_A10G] / E[p_g] for the burst's length distribution.
    """
    from .sim import simulate
    from .schedulers.fcfs import FCFS

    t_b = round(p.burst_at_s * US)
    t_e = t_b + round(p.burst_window_s * US)
    res = simulate(background, FCFS())
    busy = {g.gpu_id: 0 for g in default_fleet()}
    for row in res.gpu_log:
        s, e = max(row["start_us"], t_b), min(row["end_us"], t_e)
        if e > s:
            busy[row["gpu_id"]] += e - s
    # kappa_g from the burst distribution (fixed-seed Monte Carlo)
    mc = random.Random(777)
    ea = el = 0.0
    for _ in range(4000):
        _, n_in, n_out = _draw_job(mc, DEADLINE, p)
        ea += timing.service_us(n_in, n_out, A10G)
        el += timing.service_us(n_in, n_out, L40S)
    kappa = {"A10G": 1.0, "L40S": ea / el}
    c_resid_s = sum((t_e - t_b - busy[g.gpu_id]) / US * kappa[g.type] for g in default_fleet())
    target_s = p.burst_beta * c_resid_s

    rng = random.Random(p.seed * 1_000_003 + 17)
    burst: list[tuple] = []
    w = 0.0
    while w < target_s:
        tmpl, n_in, n_out = _draw_job(rng, DEADLINE, p)
        w += timing.service_us(n_in, n_out, A10G) / US
        due = t_b + round(rng.uniform(0.75, 1.25) * p.burst_window_s * US)
        est = idle_l40s_s(n_in, n_out) * math.exp(rng.gauss(0.0, p.requester_noise_sigma))
        burst.append((tmpl.name, n_in, n_out, due, est))
    merged = list(background)
    for k, (name, n_in, n_out, due, est) in enumerate(burst):
        feas = due - t_b >= round(idle_l40s_s(n_in, n_out) * US)
        # burst jobs land within the same second, 1 ms apart (an agent fan-out)
        merged.append(Request(0, t_b + k * 1000, DEADLINE, name, n_in, n_out, due, "burst", est, feas))
    merged.sort(key=lambda r: (r.arrival_us, r.cls, r.agent_type, r.input_tokens))
    return [replace(r, id=i) for i, r in enumerate(merged)]


def burst_stats(reqs: list[Request]) -> dict:
    b = [r for r in reqs if r.tightness == "burst"]
    return {"n_burst": len(b),
            "burst_a10g_s": sum(timing.service_us(r.input_tokens, r.output_tokens, A10G) for r in b) / US}
