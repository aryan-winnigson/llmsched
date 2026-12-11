"""Processing-time model – the ONE place the physical assumptions live.

service time on GPU g = prefill(n_in, g) + n_out / decode_tps(g)

Decode speeds are fixed inputs (30.9 / 50.3 tok/s). They are consistent with a
~7-8B dense bf16 model decoding at batch 1, which is memory-bandwidth bound:
16 GB of weights / 600 GB/s (A10G) -> <=37.5 tok/s roofline, 30.9 = 82%;
16 GB / 864 GB/s (L40S) -> <=54 tok/s, 50.3 = 93%. (Order-of-magnitude check only.)

Prefill is compute-bound: FLOPs ~= 2 * params * n  (weight matmuls)
                                   + 2 * layers * d_model * n^2  (causal attention QK^T and AV)
executed at MFU x datasheet peak (A10/A10G 125 TFLOPS, L40S 362 TFLOPS dense bf16).
This is an approximation; ``prefill_scale`` exists for sensitivity runs (0 = off, 2 = doubled).
"""
from __future__ import annotations

from .model import US, GpuSpec

MODEL_PARAMS = 8e9
N_LAYERS = 32
D_MODEL = 4096
MFU = 0.40


def prefill_seconds(n_in: int, spec: GpuSpec, prefill_scale: float = 1.0) -> float:
    flops = 2.0 * MODEL_PARAMS * n_in + 2.0 * N_LAYERS * D_MODEL * n_in * n_in
    return prefill_scale * flops / (MFU * spec.peak_bf16_flops)


def decode_seconds(n_out: float, spec: GpuSpec) -> float:
    return n_out / spec.decode_tps


def prefill_us(n_in: int, spec: GpuSpec, prefill_scale: float = 1.0) -> int:
    return round(prefill_seconds(n_in, spec, prefill_scale) * US)


def decode_us(n_out: float, spec: GpuSpec) -> int:
    return round(decode_seconds(n_out, spec) * US)


def service_us(n_in: int, n_out: float, spec: GpuSpec, prefill_scale: float = 1.0) -> int:
    return prefill_us(n_in, spec, prefill_scale) + decode_us(n_out, spec)


def describe(n_in: int, n_out: int, prefill_scale: float = 1.0) -> dict:
    """Used by the explorer's first widget (so JS never re-implements the model)."""
    from .model import A10G, L40S
    out = {}
    for spec in (A10G, L40S):
        p = prefill_seconds(n_in, spec, prefill_scale)
        d = decode_seconds(n_out, spec)
        out[spec.name] = {
            "prefill_s": p, "decode_s": d, "total_s": p + d,
            "busy_cost_usd": (p + d) / 3600 * spec.price_per_hour,
        }
    return out
