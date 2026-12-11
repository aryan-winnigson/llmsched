"""Scheduler interface. FCFS, PRIO and SGP all implement it.

The simulator calls, in order:
  reset(fleet, prefill_scale)              once
  on_arrival(view, now)                    per arrival (RequestView only: no output length)
  decide(now, waiting, free, running)      when >=1 GPU is free and something waits
  on_complete(view, output_tokens, gpu, now)  per completion (the true length is revealed
                                              here - this is the estimator's feedback loop)
"""
from __future__ import annotations

from ..model import Decision, Gpu, RequestView, RunningView
from .. import timing


class Scheduler:
    name = "base"

    def reset(self, fleet: list[Gpu], prefill_scale: float = 1.0) -> None:
        self.fleet = fleet
        self.prefill_scale = prefill_scale

    def on_arrival(self, view: RequestView, now: int) -> None:
        pass

    def on_complete(self, view: RequestView, output_tokens: int, gpu: Gpu, now: int) -> None:
        pass

    def decide(self, now: int, waiting: list[RequestView], free: list[Gpu],
               running: list[RunningView]) -> Decision:
        raise NotImplementedError

    def prediction_for(self, request_id: int):
        return (None, None)

    # helpers -------------------------------------------------------------
    def prefill_us(self, n_in: int, gpu_spec) -> int:
        return timing.prefill_us(n_in, gpu_spec, self.prefill_scale)


def fastest_first(gpus: list[Gpu]) -> list[Gpu]:
    return sorted(gpus, key=lambda g: (-g.spec.decode_tps, g.gpu_id))


def cheapest_first(gpus: list[Gpu]) -> list[Gpu]:
    return sorted(gpus, key=lambda g: (g.spec.price_per_hour, g.gpu_id))
