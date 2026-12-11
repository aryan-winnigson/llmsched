"""Core data types.

Two views of a request exist on purpose:

* ``Request``     – the simulator's ground truth (includes the true output length and
                    evaluation-only labels).
* ``RequestView`` – the only thing a scheduler ever receives. It carries what a real
                    gateway would know at arrival time: class, prompt length, deadline,
                    agent template. It does NOT carry the output length.

All times are integer microseconds so that event ordering is exact and identical on
every platform (native CPython and Pyodide/WASM).
"""
from __future__ import annotations

from dataclasses import dataclass

US = 1_000_000  # microseconds per second

INTERACTIVE = "interactive"
DEADLINE = "deadline"


@dataclass(frozen=True)
class GpuSpec:
    name: str
    decode_tps: float        # fixed fleet specification
    peak_bf16_flops: float   # datasheet dense bf16 tensor throughput (assumption, see timing.py)
    price_per_hour: float    # assumed on-demand price (us-east-1, g5.xlarge / g6e.xlarge)


A10G = GpuSpec("A10G", 30.9, 125e12, 1.006)
L40S = GpuSpec("L40S", 50.3, 362e12, 1.861)
GPU_TYPES = {"A10G": A10G, "L40S": L40S}


@dataclass(frozen=True)
class Gpu:
    gpu_id: int
    spec: GpuSpec

    @property
    def type(self) -> str:
        return self.spec.name


def default_fleet() -> list[Gpu]:
    """GPUs 0-3 are A10G-equivalent, 4-5 are L40S-equivalent (the fixed fleet)."""
    return [Gpu(i, A10G) for i in range(4)] + [Gpu(i, L40S) for i in range(4, 6)]


@dataclass(frozen=True)
class Request:
    id: int
    arrival_us: int
    cls: str                       # INTERACTIVE | DEADLINE
    agent_type: str
    input_tokens: int
    output_tokens: int             # ground truth: hidden from schedulers
    deadline_us: int | None = None
    tightness: str = ""            # evaluation label: tight|medium|loose|burst
    requester_estimate_s: float = 0.0   # what the requester believed (used only to set the deadline)
    actual_feasible: bool = True   # evaluation-only: deadline reachable on an idle L40S with true length

    def view(self) -> "RequestView":
        return RequestView(self.id, self.arrival_us, self.cls, self.agent_type,
                           self.input_tokens, self.deadline_us)


@dataclass(frozen=True)
class RequestView:
    """What the scheduler may see. Keep this list short and deliberate."""
    id: int
    arrival_us: int
    cls: str
    agent_type: str
    input_tokens: int
    deadline_us: int | None


@dataclass(frozen=True)
class RunningView:
    """A request currently executing, as visible to the scheduler.

    ``tokens_so_far`` is realistic: streaming engines expose how many tokens a request has
    produced. It is always strictly below the (hidden) true output length.
    """
    request: RequestView
    gpu_id: int
    start_us: int
    prefill_end_us: int
    tokens_so_far: int


@dataclass
class Assignment:
    request_id: int
    gpu_id: int
    reason: str


@dataclass
class Decision:
    assignments: list[Assignment]
    next_wakeup_us: int | None = None
