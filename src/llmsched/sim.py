"""Discrete-event simulator (hand-written heapq loop).

Event semantics (deliberate):
* Times are integer microseconds.
* All events with the same timestamp are applied before ONE dispatch step, in the order
  completions -> arrivals -> wake-ups. So an interactive request that arrives at the instant
  a GPU frees is visible to the scheduler when that GPU is assigned.
* The scheduler is asked to decide only when at least one GPU is free and something waits.
* A GPU runs one request at a time, non-preemptively (fixed condition + design decision).
* The scheduler may leave GPUs idle (e.g. a reserve); it then returns ``next_wakeup_us`` so
  the simulation cannot stall. Stale wake-ups are discarded by a generation counter.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field

from . import timing
from .model import DEADLINE, US, Decision, Gpu, Request, RunningView, default_fleet

COMPLETION, ARRIVAL, WAKEUP = 0, 1, 2


class SchedulerStalled(RuntimeError):
    pass


@dataclass
class _Running:
    req: Request
    gpu: Gpu
    start_us: int
    prefill_end_us: int
    end_us: int
    reason: str


@dataclass
class SimResult:
    rows: list[dict]
    gpu_log: list[dict]
    snapshots: list[tuple] = field(default_factory=list)   # (t_us, n_wait_int, n_wait_dl, extra)
    horizon_us: int = 0
    n_events: int = 0


def simulate(trace: list[Request], scheduler, fleet: list[Gpu] | None = None, *,
             prefill_scale: float = 1.0, record_snapshots: bool = False,
             max_events: int | None = None) -> SimResult:
    fleet = fleet or default_fleet()
    scheduler.reset(fleet, prefill_scale)
    by_id = {r.id: r for r in trace}
    gpu_by_id = {g.gpu_id: g for g in fleet}
    heap: list[tuple] = []
    seq = 0
    for r in sorted(trace, key=lambda r: (r.arrival_us, r.id)):
        heap.append((r.arrival_us, ARRIVAL, seq, r.id))
        seq += 1
    heapq.heapify(heap)

    waiting: dict[int, Request] = {}          # insertion order == (arrival, id) order
    running: dict[int, _Running] = {}         # gpu_id -> running
    rows: list[dict] = []
    gpu_log: list[dict] = []
    snapshots: list[tuple] = []
    wake_gen = 0
    n_events = 0
    now = 0

    while heap:
        now = heap[0][0]
        # ---- apply every event at this timestamp (heap order: completion, arrival, wakeup)
        while heap and heap[0][0] == now:
            _, kind, _, payload = heapq.heappop(heap)
            n_events += 1
            if kind == COMPLETION:
                run = running.pop(payload)
                rows.append(_row(run, scheduler))
                gpu_log.append({"gpu_id": run.gpu.gpu_id, "gpu_type": run.gpu.type,
                                "request_id": run.req.id, "cls": run.req.cls,
                                "start_us": run.start_us, "end_us": run.end_us})
                scheduler.on_complete(run.req.view(), run.req.output_tokens, run.gpu, now)
            elif kind == ARRIVAL:
                r = by_id[payload]
                waiting[r.id] = r
                scheduler.on_arrival(r.view(), now)
            elif kind == WAKEUP:
                if payload != wake_gen:
                    continue      # stale wake-up (superseded by a newer decision)
        if max_events is not None and n_events > max_events:
            raise SchedulerStalled(f"event budget {max_events} exceeded at t={now}")

        # ---- one dispatch step
        free = [g for g in fleet if g.gpu_id not in running]
        if free and waiting:
            views = [r.view() for r in waiting.values()]
            run_views = [RunningView(rv.req.view(), gid, rv.start_us, rv.prefill_end_us,
                                     _tokens_so_far(rv, now)) for gid, rv in running.items()]
            dec: Decision = scheduler.decide(now, views, free, run_views)
            free_ids = {g.gpu_id for g in free}
            for a in dec.assignments:
                if a.gpu_id not in free_ids:
                    raise ValueError(f"{scheduler.name}: GPU {a.gpu_id} is not free at {now}")
                if a.request_id not in waiting:
                    raise ValueError(f"{scheduler.name}: request {a.request_id} is not waiting")
                free_ids.discard(a.gpu_id)
                r = waiting.pop(a.request_id)
                gpu = gpu_by_id[a.gpu_id]
                p_us = timing.prefill_us(r.input_tokens, gpu.spec, prefill_scale)
                d_us = timing.decode_us(r.output_tokens, gpu.spec)
                run = _Running(r, gpu, now, now + p_us, now + p_us + d_us, a.reason)
                running[gpu.gpu_id] = run
                heapq.heappush(heap, (run.end_us, COMPLETION, seq, gpu.gpu_id))
                seq += 1
            if dec.next_wakeup_us is not None:
                if dec.next_wakeup_us <= now:
                    raise ValueError(f"{scheduler.name}: wake-up {dec.next_wakeup_us} not in the future ({now})")
                wake_gen += 1
                heapq.heappush(heap, (dec.next_wakeup_us, WAKEUP, seq, wake_gen))
                seq += 1
        if record_snapshots:
            n_int = sum(1 for r in waiting.values() if r.cls != DEADLINE)
            extra = scheduler.snapshot() if hasattr(scheduler, "snapshot") else {}
            snapshots.append((now, n_int, len(waiting) - n_int, extra))
        if not heap and waiting:
            raise SchedulerStalled(f"{scheduler.name} left {len(waiting)} requests waiting with no future events")

    return SimResult(rows, gpu_log, snapshots, now, n_events)


def _tokens_so_far(run: _Running, now: int) -> int:
    if now <= run.prefill_end_us:
        return 0
    tok = int((now - run.prefill_end_us) / US * run.gpu.spec.decode_tps)
    return min(tok, run.req.output_tokens - 1)


def _row(run: _Running, scheduler) -> dict:
    r = run.req
    met = None
    lateness = None
    if r.deadline_us is not None:
        met = run.end_us <= r.deadline_us
        lateness = max(0, run.end_us - r.deadline_us) / US
    p50, p90 = scheduler.prediction_for(r.id) if hasattr(scheduler, "prediction_for") else (None, None)
    return {
        "id": r.id, "cls": r.cls, "agent_type": r.agent_type, "tightness": r.tightness,
        "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
        "arrival_us": r.arrival_us, "deadline_us": r.deadline_us, "start_us": run.start_us,
        "first_token_us": run.prefill_end_us, "finish_us": run.end_us, "gpu_id": run.gpu.gpu_id,
        "gpu_type": run.gpu.type, "ttft_s": (run.prefill_end_us - r.arrival_us) / US,
        "met": met, "lateness_s": lateness,
        "busy_cost_usd": (run.end_us - run.start_us) / US / 3600 * run.gpu.spec.price_per_hour,
        "actual_feasible": r.actual_feasible, "pred_p50": p50, "pred_p90": p90,
        "reason": run.reason,
    }
