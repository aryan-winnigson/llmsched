"""Baseline: first-come-first-served.

When a GPU becomes free it runs the earliest-arrived waiting request. If several GPUs are
free at once, the earliest request gets the fastest free GPU (a neutral, favourable choice
for the baseline). Work-conserving: never leaves a GPU idle while anything waits.
"""
from __future__ import annotations

from ..model import Assignment, Decision
from .base import Scheduler, fastest_first


class FCFS(Scheduler):
    name = "FCFS"

    def decide(self, now, waiting, free, running):
        order = sorted(waiting, key=lambda v: (v.arrival_us, v.id))
        gpus = fastest_first(free)
        return Decision([Assignment(v.id, g.gpu_id, "fcfs") for v, g in zip(order, gpus)])
