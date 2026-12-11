"""SGP – reserve-guarded, slack-aware EDF with relegation and speed-aware placement.

Each component exists to fix one named failure mode:
  interactive band (FIFO)  -> convoy: chat requests stuck behind minute-long reports
  EDF plan                 -> FCFS ignores deadlines
  relegation (heuristic)   -> EDF domino effect under overload
  reserve r                -> without preemption, interactive waits on long jobs (Cobham: E[S^2])
  speed-aware placement    -> tight jobs stuck on slow GPUs / slack-rich jobs hogging fast ones
  planning quantile q      -> the mean underestimates long outputs

Per dispatch step (the simulator only calls decide() when a GPU is free and work waits):
  1. interactive requests, oldest first, onto free GPUs (placement policy is a parameter)
  2. re-plan deadline work (planning.make_plan) with current GPU availability
  3. fill remaining free GPUs: planned EDF jobs whose planned GPU type matches, then
     cross-type fallbacks, then relegated jobs; the reserve r applies to every deadline job
     except URGENT ones (slack < margin), using one shared slack() helper
  4. if a GPU is left idle on purpose, return next_wakeup = when the earliest held job turns
     urgent (strictly in the future)
"""
from __future__ import annotations

from collections import deque

from .. import timing
from ..estimator import LengthEstimator
from ..model import DEADLINE, INTERACTIVE, US, Assignment, Decision, GPU_TYPES
from ..planning import PlanGpu, PlanJob, make_plan
from .base import Scheduler, cheapest_first, fastest_first


class SGP(Scheduler):
    def __init__(self, r: int = 1, q: float = 0.5, q_lo: float = 0.1, margin_s: float = 60.0,
                 placement: str = "cheapest", relegate: bool = True, speed_match: bool = True,
                 gap_inflation: bool = True, estimator: str = "learned", bias: float = 1.0,
                 long_prompt_tokens: int = 3000, rho_window_s: float = 600.0,
                 name: str | None = None):
        assert placement in ("cheapest", "fastest", "length_aware")
        self.r, self.q, self.q_lo, self.margin_us = r, q, q_lo, round(margin_s * US)
        self.placement, self.relegate, self.speed_match = placement, relegate, speed_match
        self.gap_inflation, self.estimator_mode, self.bias = gap_inflation, estimator, bias
        self.long_prompt_tokens, self.rho_window_us = long_prompt_tokens, round(rho_window_s * US)
        self.name = name or "SGP"
        self.oracle_lengths: dict[int, int] | None = None

    # ---- lifecycle ------------------------------------------------------------------
    def bind_oracle(self, trace) -> None:
        """Perfect-information comparison only: deliberately give the true lengths."""
        self.oracle_lengths = {r.id: r.output_tokens for r in trace}

    def reset(self, fleet, prefill_scale=1.0):
        super().reset(fleet, prefill_scale)
        self.est = LengthEstimator(self.estimator_mode, self.bias)
        if self.estimator_mode == "oracle":
            assert self.oracle_lengths is not None, "call bind_oracle(trace) first"
            self.est.oracle = self.oracle_lengths
        self.preds: dict[int, tuple] = {}
        self.started: dict[int, tuple] = {}          # id -> (start_us, gpu_type, cls)
        self.int_done: deque = deque()               # (start_us, end_us, gpu_type)
        self.n_type = {t: sum(1 for g in fleet if g.type == t) for t in GPU_TYPES}
        self.last_plan = None
        self.n_replans = 0

    def on_arrival(self, view, now):
        e = self.est
        self.preds[view.id] = (e.quantile(view.agent_type, view.cls, 0.5, view.id),
                               e.quantile(view.agent_type, view.cls, 0.9, view.id))

    def on_complete(self, view, output_tokens, gpu, now):
        self.est.observe(view.agent_type, view.cls, output_tokens)
        st = self.started.pop(view.id, None)
        if st and st[2] == INTERACTIVE:
            self.int_done.append((st[0], now, st[1]))

    def prediction_for(self, request_id):
        return self.preds.get(request_id, (None, None))

    def snapshot(self):
        p = self.last_plan
        return {} if p is None else {"planned": len(p.placed), "relegated": len(p.relegated)}

    # ---- helpers --------------------------------------------------------------------
    def p_us(self, v, gtype: str, q: float) -> int:
        spec = GPU_TYPES[gtype]
        n_out = self.est.quantile(v.agent_type, v.cls, q, v.id)
        return timing.prefill_us(v.input_tokens, spec, self.prefill_scale) + timing.decode_us(n_out, spec)

    def slack_us(self, v, gtype: str, now: int) -> int:
        """THE slack definition, shared by the reserve bypass and next_wakeup."""
        return v.deadline_us - (now + self.p_us(v, gtype, self.q))

    def rho_int(self, now: int) -> dict:
        lo = now - self.rho_window_us
        while self.int_done and self.int_done[0][1] < lo:
            self.int_done.popleft()
        win = max(min(self.rho_window_us, now), 60 * US)
        lo = now - win
        busy = {t: 0 for t in GPU_TYPES}
        for s, e, t in self.int_done:
            busy[t] += max(0, e - max(s, lo))
        for s, t, c in self.started.values():
            if c == INTERACTIVE:
                busy[t] += max(0, now - max(s, lo))
        return {t: min(0.85, busy[t] / (win * self.n_type[t])) if self.n_type[t] else 0.0 for t in GPU_TYPES}

    def _start(self, v, g, now, reason, out):
        self.started[v.id] = (now, g.type, v.cls)
        out.append(Assignment(v.id, g.gpu_id, reason))

    # ---- decision -------------------------------------------------------------------
    def decide(self, now, waiting, free, running):
        out: list[Assignment] = []
        free = list(free)
        avail: dict[int, int] = {}   # gpu_id -> predicted availability (for the plan)

        # 1. interactive band
        inter = sorted((v for v in waiting if v.cls == INTERACTIVE), key=lambda v: (v.arrival_us, v.id))
        for v in inter:
            if not free:
                break
            policy = self.placement
            if policy == "length_aware":
                policy = "fastest" if v.input_tokens > self.long_prompt_tokens else "cheapest"
            g = (fastest_first if policy == "fastest" else cheapest_first)(free)[0]
            free.remove(g)
            self._start(v, g, now, f"interactive:{policy}", out)
            avail[g.gpu_id] = now + self.p_us(v, g.type, self.q)

        dl = [v for v in waiting if v.cls == DEADLINE]
        if not free or not dl:
            return Decision(out)

        # 2. re-plan deadline work
        for rv in running:
            spec = GPU_TYPES[self._type_of(rv.gpu_id)]
            v = rv.request
            rem_prefill = max(0, rv.prefill_end_us - now)
            rem_tok = self.est.remaining(v.agent_type, v.cls, self.q, rv.tokens_so_far, v.id)
            avail[rv.gpu_id] = now + rem_prefill + timing.decode_us(rem_tok, spec)
        for g in free:
            avail[g.gpu_id] = now
        gpus = [PlanGpu(g.gpu_id, g.type, avail[g.gpu_id]) for g in self.fleet]
        jobs = [PlanJob(v.id, v.deadline_us, v.arrival_us,
                        {t: self.p_us(v, t, self.q) for t in GPU_TYPES},
                        {t: self.p_us(v, t, self.q_lo) for t in GPU_TYPES},
                        self.p_us(v, "A10G", self.q)) for v in dl]
        rho = self.rho_int(now) if self.gap_inflation else {}
        gap = {t: 1.0 / (1.0 - r) for t, r in rho.items()}
        plan = make_plan(jobs, gpus, margin_us=self.margin_us, gap=gap,
                         relegate=self.relegate, speed_match=self.speed_match)
        self.last_plan = plan
        self.n_replans += 1
        by_id = {v.id: v for v in dl}

        # 3. fill free GPUs (fast GPUs first so tight, L40S-tagged jobs get them)
        taken: set[int] = set()
        held_planned = False
        for g in fastest_first(free):
            n_free_after = len(free) - 1 - sum(1 for _ in taken)
            choice = None
            for jid, why in self._candidates(g, plan, by_id, now, taken):
                v = by_id[jid]
                ptype = plan.slots[jid].type
                urgent = self.slack_us(v, ptype, now) < self.margin_us
                if n_free_after >= self.r or urgent:
                    choice = (v, f"{why}{' urgent-bypass-reserve' if urgent and n_free_after < self.r else ''}"
                                 f" slack={self.slack_us(v, ptype, now) / US:.0f}s")
                    break
                held_planned = True
            if choice is None and n_free_after >= self.r:
                for jid in sorted(plan.relegated, key=lambda i: (by_id[i].deadline_us, by_id[i].arrival_us, i)):
                    if jid not in taken:
                        choice = (by_id[jid], f"relegated:{plan.relegated[jid]}")
                        break
            if choice is None:
                continue
            v, why = choice
            taken.add(v.id)
            self._start(v, g, now, why, out)

        # 3b. the reserve never leaves the WHOLE fleet idle (otherwise a relegated job could wait
        #     forever with no future event): release one job to the fastest free GPU.
        if not out and not running:
            pool = [j for j in plan.placed] + sorted(plan.relegated, key=lambda i: (by_id[i].deadline_us, i))
            if pool:
                g = fastest_first(free)[0]
                taken.add(pool[0])
                self._start(by_id[pool[0]], g, now, "deadline:reserve-released-fleet-idle", out)

        # 4. wake-up if a GPU is idle on purpose
        nxt = None
        if held_planned:
            for jid in plan.placed:
                if jid in taken:
                    continue
                v = by_id[jid]
                # first instant at which slack < margin (strict, matching the urgency test)
                t_u = v.deadline_us - self.p_us(v, plan.slots[jid].type, self.q) - self.margin_us + 1
                if t_u > now and (nxt is None or t_u < nxt):
                    nxt = t_u
        return Decision(out, nxt)

    def _type_of(self, gpu_id: int) -> str:
        for g in self.fleet:
            if g.gpu_id == gpu_id:
                return g.type
        raise KeyError(gpu_id)

    def _candidates(self, g, plan, by_id, now, taken):
        """Planned jobs this GPU may run, in preference order (EDF within each group)."""
        same = [j for j in plan.placed if j not in taken and plan.slots[j].type == g.type]
        for j in same:
            yield j, f"deadline:planned-{g.type}"
        other = [j for j in plan.placed if j not in taken and plan.slots[j].type != g.type]
        for j in other:
            if g.type == "L40S":
                yield j, "deadline:fallback-to-L40S"     # never leave the fast GPU idle for slack-rich work
            else:
                v = by_id[j]
                if now + self.p_us(v, g.type, self.q) <= v.deadline_us:
                    yield j, "deadline:fallback-to-A10G"
