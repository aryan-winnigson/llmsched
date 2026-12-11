"""Per-run summary metrics (stdlib only; shared by the CLI, the sweep and the browser).

Cost is reported three ways on purpose:
  provisioned_usd   6 GPUs x the arrival window x price: identical for every scheduler in a
                    fixed fleet (that is the point - scheduling does not change the bill)
  busy_usd          GPU-busy-seconds / 3600 x price: what you would pay if idle time could be
                    released (autoscaling / spot); A10G is cheaper per token
  met_per_100usd    deadlines met per $100 provisioned (efficiency)
The capacity view (max load sustained at the SLOs) is computed across runs in the analysis.
"""
from __future__ import annotations

from .model import DEADLINE, INTERACTIVE, US, default_fleet


def pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def summarize(rows: list[dict], window_s: float, ttft_target_s: float = 2.0) -> dict:
    inter = [r for r in rows if r["cls"] == INTERACTIVE]
    dl = [r for r in rows if r["cls"] == DEADLINE]
    ttft = [r["ttft_s"] for r in inter]
    out: dict = {
        "n": len(rows), "n_interactive": len(inter), "n_deadline": len(dl),
        "ttft_p50": pct(ttft, 0.5), "ttft_p95": pct(ttft, 0.95), "ttft_p99": pct(ttft, 0.99),
        "ttft_max": max(ttft) if ttft else None,
        "ttft_mean": sum(ttft) / len(ttft) if ttft else None,
        "ttft_share_le_target": sum(t <= ttft_target_s for t in ttft) / len(ttft) if ttft else None,
        "interactive_e2e_p50": pct([(r["finish_us"] - r["arrival_us"]) / US for r in inter], 0.5),
    }
    met = [r for r in dl if r["met"]]
    out["met"] = len(met)
    out["met_pct"] = 100 * len(met) / len(dl) if dl else None
    feas = [r for r in dl if r["actual_feasible"]]
    out["met_pct_feasible"] = 100 * sum(r["met"] for r in feas) / len(feas) if feas else None
    out["n_infeasible_at_arrival"] = len(dl) - len(feas)
    for g in ("tight", "medium", "loose", "burst"):
        grp = [r for r in dl if r["tightness"] == g]
        out[f"met_pct_{g}"] = 100 * sum(r["met"] for r in grp) / len(grp) if grp else None
    late = [r["lateness_s"] for r in dl if not r["met"]]
    out["lateness_p50"] = pct(late, 0.5)
    out["lateness_p95"] = pct(late, 0.95)
    loose = [(r["start_us"] - r["arrival_us"]) / US for r in dl if r["tightness"] == "loose"]
    out["loose_max_wait_s"] = max(loose) if loose else None
    out["relegated"] = sum(1 for r in dl if str(r["reason"]).startswith("relegated"))

    fleet = default_fleet()
    horizon_s = max((r["finish_us"] for r in rows), default=0) / US
    busy = {"A10G": 0.0, "L40S": 0.0}
    busy_usd = 0.0
    for r in rows:
        b = (r["finish_us"] - r["start_us"]) / US
        busy[r["gpu_type"]] += b
        busy_usd += r["busy_cost_usd"]
    n_type = {t: sum(1 for g in fleet if g.type == t) for t in busy}
    out["util_A10G"] = busy["A10G"] / (n_type["A10G"] * horizon_s) if horizon_s else None
    out["util_L40S"] = busy["L40S"] / (n_type["L40S"] * horizon_s) if horizon_s else None
    out["util_window"] = sum(busy.values()) / (len(fleet) * window_s) if window_s else None
    provisioned = sum(g.spec.price_per_hour for g in fleet) * window_s / 3600
    out["provisioned_usd"] = provisioned
    out["busy_usd"] = busy_usd
    out["met_per_100usd"] = 100 * len(met) / provisioned if provisioned else None
    dl_tokens = sum(r["output_tokens"] for r in dl)
    out["dl_token_share_on_A10G"] = (sum(r["output_tokens"] for r in dl if r["gpu_type"] == "A10G") / dl_tokens
                                     if dl_tokens else None)
    # estimator quality (only schedulers that predict)
    pr = [r for r in rows if r.get("pred_p50") is not None]
    if pr:
        out["est_mape_p50"] = sum(abs(r["pred_p50"] - r["output_tokens"]) / r["output_tokens"] for r in pr) / len(pr)
        out["est_cov_p90"] = sum(r["output_tokens"] <= r["pred_p90"] for r in pr) / len(pr)
    return out
