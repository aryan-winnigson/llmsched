"""SGP behaviour: priority, reserve and its urgent bypass, wake-ups, same-timestamp events."""
from llmsched import timing
from llmsched.model import A10G, DEADLINE, INTERACTIVE, L40S, US, Gpu, Request, default_fleet
from llmsched.schedulers import SGP
from llmsched.sim import simulate
from llmsched.workload import WorkloadParams, generate


def test_interactive_before_deadline_on_single_free_gpu():
    fleet = [Gpu(0, A10G)]
    tr = [Request(0, 0, DEADLINE, "daily_report", 2000, 600, 10_000 * US, "loose"),
          Request(1, 0, INTERACTIVE, "chat", 500, 50)]
    res = simulate(tr, SGP(r=0), fleet)
    first = min(res.rows, key=lambda r: r["start_us"])
    assert first["id"] == 1 and first["reason"].startswith("interactive")


def test_same_timestamp_interactive_beats_waiting_deadline_work():
    fleet = [Gpu(0, A10G)]
    d0_end = timing.service_us(1000, 300, A10G)
    tr = [Request(0, 0, DEADLINE, "daily_report", 1000, 300, 10_000 * US, "loose"),
          Request(1, 1 * US, DEADLINE, "daily_report", 1000, 300, 10_000 * US, "loose"),
          Request(2, d0_end, INTERACTIVE, "chat", 500, 50)]   # arrives exactly when GPU frees
    res = simulate(tr, SGP(r=0), fleet)
    row = {r["id"]: r for r in res.rows}
    assert row[2]["start_us"] == d0_end
    assert row[1]["start_us"] > row[2]["start_us"]


def test_reserve_holds_non_urgent_work_and_wakes_up():
    """r=5 on a 6-GPU fleet: a loose job is held (5 GPUs must stay idle) and starts later,
    exactly when it becomes urgent (wake-up), never stalling the simulation."""
    # a long-running request keeps the fleet from being completely idle (else the
    # "never idle the whole fleet" rule would release the job immediately)
    tr = [Request(0, 0, DEADLINE, "daily_report", 2000, 600, 600 * US, "loose"),
          Request(1, 0, INTERACTIVE, "chat", 500, 20000)]
    s = SGP(r=6, margin_s=60)
    res = simulate(tr, s, max_events=100)
    row = next(r for r in res.rows if r["id"] == 0)
    assert row["start_us"] > 0, "non-urgent job should have been held by the reserve"
    assert "urgent-bypass-reserve" in row["reason"]
    assert row["met"]


def test_urgent_job_bypasses_reserve_immediately():
    # deadline 80 s: plan-feasible on an L40S at the prior median (~36 s) but slack < 60 s margin
    tr = [Request(0, 0, DEADLINE, "daily_report", 2000, 600, 80 * US, "tight")]
    res = simulate(tr, SGP(r=6, margin_s=60), max_events=100)
    assert res.rows[0]["start_us"] == 0 and "urgent" in res.rows[0]["reason"]


def test_reserve_never_idles_whole_fleet():
    # deadline 30 s looks hopeless at the prior median -> relegated; must still run
    tr = [Request(0, 0, DEADLINE, "daily_report", 2000, 600, 30 * US, "tight")]
    res = simulate(tr, SGP(r=6, margin_s=60), max_events=100)
    assert res.rows[0]["start_us"] == 0 and "fleet-idle" in res.rows[0]["reason"]


def test_no_wakeup_loop_under_burst_with_reserve():
    tr = generate(WorkloadParams(seed=2, rho=0.7, duration_s=3600, burst_beta=1.6, burst_at_s=900))
    res = simulate(tr, SGP(r=2), max_events=20 * len(tr))
    assert len(res.rows) == len(tr)


def test_relegated_jobs_still_complete_and_are_logged():
    tr = generate(WorkloadParams(seed=2, rho=0.7, duration_s=3600, burst_beta=1.6, burst_at_s=900))
    res = simulate(tr, SGP(r=0))
    rel = [r for r in res.rows if r["reason"].startswith("relegated")]
    assert rel, "a beta=1.6 burst should force relegations"
    assert all(r["finish_us"] > 0 for r in rel)


def test_oracle_requires_binding():
    import pytest
    with pytest.raises(AssertionError):
        simulate([Request(0, 0, INTERACTIVE, "chat", 10, 10)], SGP(estimator="oracle"))


def test_burst_actually_overloads_fcfs():
    from llmsched.schedulers import FCFS
    tr = generate(WorkloadParams(seed=4, rho=0.7, duration_s=5400, burst_beta=1.2))
    rows = simulate(tr, FCFS()).rows
    # FCFS serves the burst in arrival order, so the misses land on background deadline work
    dl = [r for r in rows if r["cls"] == DEADLINE]
    assert sum(not r["met"] for r in dl) / len(dl) > 0.2
