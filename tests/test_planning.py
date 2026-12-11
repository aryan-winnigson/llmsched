"""Planner: classical Moore-Hodgson vs brute force, heterogeneous heuristic vs exhaustive
search (the optimality gap is measured, not assumed), and edge cases from the reviews."""
import itertools
import random

import pytest

from llmsched.planning import PlanGpu, PlanJob, make_plan, moore_hodgson

SPEED = {"A10G": 30.9, "L40S": 50.3}


def brute_single(jobs):
    best = 0
    for k in range(len(jobs), 0, -1):
        for sub in itertools.combinations(jobs, k):
            t, ok = 0, True
            for p, d in sorted(sub, key=lambda x: x[1]):
                t += p
                ok &= t <= d
            if ok:
                return k
    return best


@pytest.mark.parametrize("seed", range(40))
def test_moore_hodgson_single_machine_optimal(seed):
    rng = random.Random(seed)
    jobs = [(rng.randint(1, 10), rng.randint(1, 30)) for _ in range(rng.randint(1, 8))]
    assert moore_hodgson(jobs) == brute_single(jobs)


def _job(i, tokens, deadline, prefill=0):
    p = {t: prefill + round(tokens / v * 1e6) for t, v in SPEED.items()}
    return PlanJob(i, deadline, 0, p, p, p["A10G"])


def _opt_count(jobs, gpus):
    """Exhaustive: max on-time jobs on heterogeneous machines (EDF per machine is optimal
    for feasibility of a fixed assignment with common release)."""
    n = len(jobs)
    for k in range(n, 0, -1):
        for sub in itertools.combinations(jobs, k):
            for assign in itertools.product(range(len(gpus)), repeat=k):
                ok = True
                for gi, g in enumerate(gpus):
                    t = g.avail_us
                    for j in sorted((sub[x] for x in range(k) if assign[x] == gi),
                                    key=lambda j: j.deadline_us):
                        t += j.p[g.type]
                        if t > j.deadline_us:
                            ok = False
                            break
                    if not ok:
                        break
                if ok:
                    return k
    return 0


def test_heuristic_gap_vs_exhaustive(record_property):
    """6 jobs, 3 GPUs (2 A10G + 1 L40S, random availability), 60 random instances.
    The heuristic may be suboptimal (P||sum U_j is NP-hard) but never claims more than optimal."""
    rng = random.Random(0)
    tot_h = tot_o = worse = 0
    for _ in range(60):
        gpus = [PlanGpu(0, "A10G", rng.randint(0, 20) * 10**6), PlanGpu(1, "A10G", rng.randint(0, 20) * 10**6),
                PlanGpu(2, "L40S", rng.randint(0, 20) * 10**6)]
        jobs = [_job(i, rng.randint(200, 3000), rng.randint(20, 150) * 10**6) for i in range(6)]
        h = len(make_plan(jobs, gpus, margin_us=0, speed_match=False).placed)
        o = _opt_count(jobs, gpus)
        assert h <= o
        tot_h, tot_o, worse = tot_h + h, tot_o + o, worse + (h < o)
    ratio = tot_h / tot_o
    record_property("heuristic_over_optimal", ratio)
    print(f"\nheuristic/optimal on-time jobs = {ratio:.3f}; suboptimal in {worse}/60 instances")
    assert ratio >= 0.90


def test_job_feasible_only_on_a10g_is_not_relegated():
    # L40S busy for a long time, an A10G is free now: the job fits on the A10G only
    gpus = [PlanGpu(0, "A10G", 0), PlanGpu(1, "L40S", 500 * 10**6)]
    j = _job(0, 309, 20 * 10**6)    # 10 s on A10G, deadline 20 s
    plan = make_plan([j], gpus)
    assert plan.placed == [0] and plan.slots[0].type == "A10G"


def test_job_blocked_by_running_work_does_not_evict_others():
    gpus = [PlanGpu(0, "A10G", 0), PlanGpu(1, "L40S", 0)]
    a = _job(0, 1000, 100 * 10**6)
    b = _job(1, 1000, 100 * 10**6)
    hopeless = _job(2, 3000, 5 * 10**6)   # cannot finish anywhere in time
    plan = make_plan([a, b, hopeless], gpus)
    assert set(plan.placed) == {0, 1} and 2 in plan.relegated


def test_swap_out_longest_keeps_count():
    """Classic MH situation on one GPU: a long early-deadline job blocks two short ones."""
    gpus = [PlanGpu(0, "A10G", 0)]
    long = _job(0, 1500, 60 * 10**6)      # 48.5 s
    s1 = _job(1, 300, 61 * 10**6)         # 9.7 s
    s2 = _job(2, 300, 62 * 10**6)
    plan = make_plan([long, s1, s2], gpus, margin_us=0)
    assert set(plan.placed) == {1, 2} and plan.relegated.get(0) == "swapped-out"


@pytest.mark.parametrize("seed", range(30))
def test_placed_count_monotone_in_added_jobs(seed):
    rng = random.Random(seed)
    gpus = [PlanGpu(i, "A10G", rng.randint(0, 30) * 10**6) for i in range(2)] + [PlanGpu(2, "L40S", 0)]
    jobs = [_job(i, rng.randint(200, 3000), rng.randint(20, 200) * 10**6) for i in range(10)]
    # adding jobs one by one (EDF order processing) never reduces how many earlier-deadline jobs are placed
    jobs.sort(key=lambda j: j.deadline_us)
    prev = 0
    for k in range(1, len(jobs) + 1):
        n = len(make_plan(jobs[:k], gpus, margin_us=0).placed)
        assert n >= prev
        prev = n


def test_gap_inflation_delays_later_jobs_only():
    gpus = [PlanGpu(0, "A10G", 0)]
    a = _job(0, 309, 1000 * 10**6)
    b = _job(1, 309, 1000 * 10**6)
    plan = make_plan([a, b], gpus, gap={"A10G": 2.0})
    assert plan.slots[0].finish_us - plan.slots[0].start_us == a.p["A10G"]   # job itself not inflated
    assert plan.slots[1].start_us == 2 * a.p["A10G"]                         # gap after it is
