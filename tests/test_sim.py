"""Simulator invariants, FCFS definition, determinism, queueing-theory check."""
import math
import random
from bisect import bisect_right
from dataclasses import fields

import pytest

from llmsched import timing
from llmsched.model import A10G, DEADLINE, INTERACTIVE, L40S, US, Gpu, Request, RequestView
from llmsched.schedulers import FCFS, PRIO, SGP
from llmsched.sim import simulate
from llmsched.trace import decision_hash
from llmsched.workload import WorkloadParams, generate


@pytest.fixture(scope="module")
def trace():
    return generate(WorkloadParams(seed=3, rho=0.9, duration_s=2400))


def all_schedulers():
    return [FCFS(), PRIO(), SGP(r=0), SGP(r=1), SGP(r=2, placement="fastest")]


def busy_intervals(res):
    per = {}
    for g in res.gpu_log:
        per.setdefault(g["gpu_id"], []).append((g["start_us"], g["end_us"]))
    return {k: sorted(v) for k, v in per.items()}


@pytest.mark.parametrize("sched", all_schedulers(), ids=lambda s: f"{s.name}-{getattr(s, 'r', '')}")
def test_no_gpu_overlap_and_every_request_once(trace, sched):
    res = simulate(trace, sched)
    assert sorted(r["id"] for r in res.rows) == sorted(r.id for r in trace)
    for gid, iv in busy_intervals(res).items():
        for (s1, e1), (s2, e2) in zip(iv, iv[1:]):
            assert e1 <= s2, f"GPU {gid} overlaps"
    # busy time == sum of service times implied by the timing model
    by = {r.id: r for r in trace}
    for row in res.rows:
        r = by[row["id"]]
        spec = A10G if row["gpu_type"] == "A10G" else L40S
        assert row["finish_us"] - row["start_us"] == timing.service_us(r.input_tokens, r.output_tokens, spec)
        assert row["start_us"] >= r.arrival_us


def _idle_while_waiting(trace, res):
    """Yield (t, request) whenever a GPU is idle at time t while request is waiting."""
    iv = busy_intervals(res)
    starts = {g: [s for s, _ in v] for g, v in iv.items()}
    ends_all = sorted(e for v in iv.values() for _, e in v)
    start_of = {r["id"]: r["start_us"] for r in res.rows}

    def busy(g, t):
        k = bisect_right(starts.get(g, []), t) - 1
        return k >= 0 and iv[g][k][0] <= t < iv[g][k][1]

    for r in trace:
        s = start_of[r.id]
        if s == r.arrival_us:
            continue
        lo = bisect_right(ends_all, r.arrival_us)
        checks = [r.arrival_us] + [t for t in ends_all[lo:] if t < s]
        for t in checks:
            if not all(busy(g, t) for g in range(6)):
                yield t, r


@pytest.mark.parametrize("sched", [FCFS(), PRIO()], ids=lambda s: s.name)
def test_work_conserving_baselines(trace, sched):
    res = simulate(trace, sched)
    assert next(_idle_while_waiting(trace, res), None) is None


def test_sgp_r0_idles_only_for_deadline_work(trace):
    """With r=0 SGP may hold a tight job for a fast GPU, but never idles while chat waits."""
    res = simulate(trace, SGP(r=0))
    for t, r in _idle_while_waiting(trace, res):
        assert r.cls == DEADLINE


def test_fcfs_starts_in_arrival_order(trace):
    res = simulate(trace, FCFS())
    rows = sorted(res.rows, key=lambda r: (r["arrival_us"], r["id"]))
    st = [r["start_us"] for r in rows]
    assert st == sorted(st)


def test_fcfs_golden_timeline():
    """Hand-computed: 2 GPUs (A10G id0, L40S id1), prefill disabled, 4 requests.
    t=0  r0 (309 tok) -> fastest free = L40S: 309/50.3 = 6.143141 s
    t=0  r1 (503 tok) -> A10G: 503/30.9 = 16.278317 s
    t=1  r2 (100 tok) waits; L40S frees at 6.143141 -> 100/50.3 = 1.988072 s -> ends 8.131213
    t=2  r3 (50 tok)  waits; L40S frees at 8.131213 -> 50/50.3 = 0.994036 s -> ends 9.125249
    """
    fleet = [Gpu(0, A10G), Gpu(1, L40S)]
    tr = [Request(0, 0, INTERACTIVE, "x", 100, 309), Request(1, 0, INTERACTIVE, "x", 100, 503),
          Request(2, 1 * US, INTERACTIVE, "x", 100, 100), Request(3, 2 * US, INTERACTIVE, "x", 100, 50)]
    res = simulate(tr, FCFS(), fleet, prefill_scale=0.0)
    got = {r["id"]: (r["gpu_id"], r["start_us"], r["finish_us"]) for r in res.rows}
    assert got == {0: (1, 0, 6143141), 1: (0, 0, 16278317),
                   2: (1, 6143141, 8131213), 3: (1, 8131213, 9125249)}


@pytest.mark.parametrize("make", [FCFS, lambda: SGP(r=1)], ids=["FCFS", "SGP"])
def test_deterministic(trace, make):
    assert decision_hash(simulate(trace, make()).rows) == decision_hash(simulate(trace, make()).rows)


def test_generator_reproducible():
    a = generate(WorkloadParams(seed=11, rho=0.7, duration_s=600))
    b = generate(WorkloadParams(seed=11, rho=0.7, duration_s=600))
    assert a == b and len(a) > 50


def test_request_view_hides_ground_truth():
    names = {f.name for f in fields(RequestView)}
    for hidden in ("output_tokens", "requester_estimate_s", "tightness", "actual_feasible"):
        assert hidden not in names
    for needed in ("id", "arrival_us", "deadline_us", "input_tokens", "agent_type", "cls"):
        assert needed in names


def test_littles_law_sample_path(trace):
    """Time-integral of the queue length == sum of waiting times (exact on a sample path)."""
    res = simulate(trace, PRIO(), record_snapshots=True)
    snaps = res.snapshots
    area = sum((t2 - t1) * (ni + nd) for (t1, ni, nd, _), (t2, *_rest) in zip(snaps, snaps[1:]))
    waits = sum(r["start_us"] - r["arrival_us"] for r in res.rows)
    assert abs(area - waits) <= 1e-6 * waits + 1


def test_mmc_matches_erlang_c():
    """Homogeneous M/M/4 (4 A10G, exponential service, no prefill) under FCFS: mean wait
    must match Erlang-C. Validates the simulator, not the policy."""
    c, mean_s, rho = 4, 10.0, 0.7
    lam = rho * c / mean_s
    rng = random.Random(5)
    t, tr = 0.0, []
    for i in range(60000):
        t += rng.expovariate(lam)
        n_out = max(1, round(rng.expovariate(1 / mean_s) * A10G.decode_tps))
        tr.append(Request(i, round(t * US), INTERACTIVE, "x", 1, n_out))
    res = simulate(tr, FCFS(), [Gpu(i, A10G) for i in range(c)], prefill_scale=0.0)
    w_sim = sum(r["start_us"] - r["arrival_us"] for r in res.rows) / len(res.rows) / US
    a = lam * mean_s
    s = sum(a ** k / math.factorial(k) for k in range(c))
    top = a ** c / math.factorial(c) / (1 - rho)
    erlang_c = top / (s + top)
    w_theory = erlang_c / (c / mean_s - lam)
    assert abs(w_sim - w_theory) / w_theory < 0.08, (w_sim, w_theory)
