"""Deadline planning: EDF list schedule + Moore-Hodgson-inspired relegation (a HEURISTIC).

Pure functions, no simulator state, so they can be unit-tested and compared against
exhaustive search on small instances.

Background. Moore-Hodgson maximises the number of on-time jobs on ONE machine (1||sum U_j):
add jobs in EDF order; when one is late, drop the longest so far. Our setting has 6 machines
of 2 speeds with different availability times and estimated sizes; P||sum U_j is NP-hard, so
the parallel version here is a heuristic whose gap to optimal is MEASURED (tests/test_planning).

Definitions (all integer microseconds):
  A_g        availability of GPU g (now, or now + predicted remaining time of its job)
  p[j][T]    predicted service time of job j on GPU type T at the planning quantile q
  p_lo[j][T] same at the optimistic relegation quantile q_lo (default 0.1)
  w[j]       "work" used to pick the longest job = p[j]["A10G"] (fixed reference GPU, prefill
             included, so the ranking is consistent across GPU types)

Algorithm, per re-plan:
  for each job j in EDF order (deadline, arrival, id):
    1. predicted-infeasible: even the OPTIMISTIC estimate misses on every GPU,
       min_g A_g + p_lo[j][T_g] > D_j, i.e. P(meet) < ~q_lo -> relegate. A prediction, not a
       certainty: re-checked at every re-plan, and a relegated job that still finishes in time
       counts as met. (An earlier version used the median here; experiments showed it relegated
       too many jobs that would have made it, e.g. tight-deadline met % fell from 54% to 47%.)
    2. (folded into 1: A_g already contains the running jobs, so "blocked by running work" is
       the same test)
    3. try to append j to the current list schedule; if it meets D_j, commit
    4. otherwise monotone swap: for up to 2 placed jobs x with w[x] > w[j], assigned to a GPU
       type on which j could fit, try (placed - x + j) on a COPY; commit only if every job in the
       copy meets its deadline (same count, strictly less work). Else relegate j.
  The number of placed jobs never decreases, and no feasible job is evicted for nothing.

GPU choice inside the list schedule ("speed-aware placement"): the cheapest GPU (A10G) that
finishes the job by D - margin; otherwise the GPU with the earliest finish.

Interactive load: interactive requests cannot interrupt a running job, so a planned job takes
exactly p. Expected interactive work instead fills the GAPS between planned jobs:
next start on g = start + p * gap[T_g], gap = 1 / (1 - rho_int[T_g]). These gaps exist only in
the plan; they never make a real GPU wait.
"""
from __future__ import annotations

from dataclasses import dataclass, field

CHEAP_TYPE = "A10G"


@dataclass(frozen=True)
class PlanJob:
    id: int
    deadline_us: int
    arrival_us: int
    p: dict            # type -> us at planning quantile
    p_lo: dict         # type -> us at the optimistic relegation quantile
    w: int             # work for "longest" comparisons


@dataclass(frozen=True)
class PlanGpu:
    gpu_id: int
    type: str
    avail_us: int


@dataclass
class Slot:
    gpu_id: int
    type: str
    start_us: int
    finish_us: int


@dataclass
class Plan:
    placed: list[int] = field(default_factory=list)           # EDF order
    slots: dict[int, Slot] = field(default_factory=dict)
    relegated: dict[int, str] = field(default_factory=dict)   # id -> reason
    swaps: int = 0


def _choose(job: PlanJob, gpus: list[PlanGpu], cursor: dict[int, int], margin_us: int,
            speed_match: bool) -> Slot:
    best = None
    if speed_match:
        for g in gpus:
            if g.type != CHEAP_TYPE:
                continue
            fin = cursor[g.gpu_id] + job.p[g.type]
            if fin <= job.deadline_us - margin_us and (best is None or (fin, g.gpu_id) < (best.finish_us, best.gpu_id)):
                best = Slot(g.gpu_id, g.type, cursor[g.gpu_id], fin)
        if best is not None:
            return best
    for g in gpus:
        fin = cursor[g.gpu_id] + job.p[g.type]
        key = (fin, g.type != CHEAP_TYPE, g.gpu_id)
        if best is None or key < (best.finish_us, best.type != CHEAP_TYPE, best.gpu_id):
            best = Slot(g.gpu_id, g.type, cursor[g.gpu_id], fin)
    return best


def list_schedule(seq: list[PlanJob], gpus: list[PlanGpu], margin_us: int, gap: dict,
                  speed_match: bool = True):
    """Greedy list schedule of ``seq`` (already EDF-ordered). Returns (slots, cursor, all_ok)."""
    cursor = {g.gpu_id: g.avail_us for g in gpus}
    slots: dict[int, Slot] = {}
    ok = True
    for j in seq:
        s = _choose(j, gpus, cursor, margin_us, speed_match)
        slots[j.id] = s
        cursor[s.gpu_id] = s.start_us + round(j.p[s.type] * gap.get(s.type, 1.0))
        if s.finish_us > j.deadline_us:
            ok = False
    return slots, cursor, ok


def edf_key(j: PlanJob):
    return (j.deadline_us, j.arrival_us, j.id)


def make_plan(jobs: list[PlanJob], gpus: list[PlanGpu], *, margin_us: int = 0,
              gap: dict | None = None, relegate: bool = True, speed_match: bool = True,
              max_swap_tries: int = 2) -> Plan:
    gap = gap or {}
    plan = Plan()
    cursor = {g.gpu_id: g.avail_us for g in gpus}
    placed: list[PlanJob] = []
    for j in sorted(jobs, key=edf_key):
        if relegate and min(g.avail_us + j.p_lo[g.type] for g in gpus) > j.deadline_us:
            plan.relegated[j.id] = "predicted-infeasible"
            continue
        s = _choose(j, gpus, cursor, margin_us, speed_match)
        if s.finish_us <= j.deadline_us or not relegate:
            placed.append(j)
            plan.slots[j.id] = s
            cursor[s.gpu_id] = s.start_us + round(j.p[s.type] * gap.get(s.type, 1.0))
            continue
        # monotone swap
        ok_types = {g.type for g in gpus if g.avail_us + j.p_lo[g.type] <= j.deadline_us}
        cands = sorted((x for x in placed if x.w > j.w and plan.slots[x.id].type in ok_types),
                       key=lambda x: (-x.w, x.id))[:max_swap_tries]
        for x in cands:
            seq = [y for y in placed if y.id != x.id] + [j]
            slots, cur, ok = list_schedule(seq, gpus, margin_us, gap, speed_match)
            if ok:
                placed, cursor = seq, cur
                plan.slots = slots
                plan.relegated[x.id] = "swapped-out"
                plan.swaps += 1
                break
        else:
            plan.relegated[j.id] = "no-fit"
    plan.placed = [j.id for j in placed]
    for rid in plan.relegated:
        plan.slots.pop(rid, None)
    return plan


# ---------------------------------------------------------------------------------------
# Classical single-machine Moore-Hodgson (used only to test our understanding of the base
# algorithm against brute force).
def moore_hodgson(jobs: list[tuple[int, int]]) -> int:
    """jobs = [(p, d)], all released at 0. Returns the max number of on-time jobs."""
    import heapq
    t = 0
    heap: list[int] = []
    for p, d in sorted(jobs, key=lambda x: x[1]):
        heapq.heappush(heap, -p)
        t += p
        if t > d:
            t += heapq.heappop(heap)   # remove the longest (heap holds negatives)
    return len(heap)
