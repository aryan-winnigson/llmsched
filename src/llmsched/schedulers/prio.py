"""Naive priority baseline (ablation step 2): interactive first (FIFO), then deadline work in
EDF order, fastest free GPU. No length estimate, no relegation, no reserve. Work-conserving.

It isolates how much of SGP's effect is just "priority bands + EDF".
"""
from __future__ import annotations

from ..model import INTERACTIVE, Assignment, Decision
from .base import Scheduler, fastest_first


class PRIO(Scheduler):
    name = "PRIO"

    def decide(self, now, waiting, free, running):
        inter = sorted((v for v in waiting if v.cls == INTERACTIVE), key=lambda v: (v.arrival_us, v.id))
        dl = sorted((v for v in waiting if v.cls != INTERACTIVE),
                    key=lambda v: (v.deadline_us, v.arrival_us, v.id))
        order = [(v, "interactive:fifo") for v in inter] + [(v, "deadline:edf") for v in dl]
        gpus = fastest_first(free)
        return Decision([Assignment(v.id, g.gpu_id, why) for (v, why), g in zip(order, gpus)])
