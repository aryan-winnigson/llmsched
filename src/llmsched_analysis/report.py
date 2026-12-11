"""results/runs.csv -> results/results.md (generated tables) + results/criteria.json.

Regenerate with `make report`.
"""
from __future__ import annotations

import json

import pandas as pd

from .stats import agg, paired_vs

ORDER = ["FCFS", "PRIO", "SGP r=0", "SGP r=1", "SGP-oracle r=1"]


def _scen_label(r):
    return f"burst β={r.beta:g}" if r.scenario == "burst" else f"steady ρ={r.rho:g}"


def _fmt(m, ci, d=1):
    return f"{m:.{d}f} ± {ci:.{d}f}" if pd.notna(ci) else f"{m:.{d}f}"


def headline_table(df):
    h = df[df.suite == "headline"]
    a = agg(h, ["met_pct", "ttft_p50", "ttft_p95", "ttft_p99", "met_pct_tight", "busy_usd", "util_window"])
    a["label"] = a.apply(_scen_label, axis=1)
    lines = ["| scenario | scheduler | deadlines met % | tight met % | TTFT p50 s | TTFT p95 s | TTFT p99 s | busy $ |",
             "|---|---|---|---|---|---|---|---|"]
    for (kind, rho, beta), g in a.groupby(["scenario", "rho", "beta"], dropna=False, sort=True):
        for s in ORDER:
            r = g[g.scheduler == s]
            if r.empty:
                continue
            r = r.iloc[0]
            lines.append(f"| {r.label} | {s} | {_fmt(r.met_pct, r.met_pct_ci)} | {_fmt(r.met_pct_tight, r.met_pct_tight_ci)} | "
                         f"{r.ttft_p50:.1f} | {_fmt(r.ttft_p95, r.ttft_p95_ci)} | {r.ttft_p99:.1f} | {r.busy_usd:.2f} |")
    return "\n".join(lines)


def paired_table(df):
    h = df[df.suite == "headline"]
    m = paired_vs(h, "met_pct")
    t = paired_vs(h, "ttft_p95")
    j = m.merge(t, on=["scenario", "rho", "beta", "scheduler"], suffixes=("_met", "_ttft"))
    j = j[j.scheduler != "FCFS"]
    j["label"] = j.apply(_scen_label, axis=1)
    lines = ["| scenario | scheduler | Δ met (pp) vs FCFS | Δ TTFT p95 (s) vs FCFS |", "|---|---|---|---|"]
    for _, r in j.sort_values(["scenario", "rho", "beta", "scheduler"]).iterrows():
        lines.append(f"| {r.label} | {r.scheduler} | {r.mean_diff_met:+.1f} ± {r.ci95_met:.1f} | "
                     f"{r.mean_diff_ttft:+.1f} ± {r.ci95_ttft:.1f} |")
    return "\n".join(lines), j


def criteria(df, j):
    """Pre-registered: at rho >= 0.85, SGP (r=1) met% >= FCFS + 5pp AND p95 TTFT <= FCFS.
    Scheduling criteria must also hold under estimator bias 0.5x/2x (sensitivity suite, rho 0.85).
    Calibration p90 coverage >= 85% in the unbiased run."""
    out = {"steady": [], "bias": [], "burst": []}
    s = j[(j.scheduler == "SGP r=1") & (j.scenario == "steady") & (j.rho >= 0.85)]
    for _, r in s.iterrows():
        out["steady"].append({"rho": r.rho, "d_met_pp": r.mean_diff_met, "ci": r.ci95_met,
                              "d_ttft_p95_s": r.mean_diff_ttft,
                              "pass_met": bool(r.mean_diff_met >= 5), "pass_ttft": bool(r.mean_diff_ttft <= 0)})
    sens = df[df.suite == "sensitivity"]
    for kind, beta in (("steady", None), ("burst", 1.2)):
        d = sens[sens.scenario == kind]
        d = d[d.beta.isna()] if beta is None else d[d.beta == beta]
        pm = paired_vs(d, "met_pct")
        pt = paired_vs(d, "ttft_p95")
        for b in ("bias=0.5x", "bias=2.0x", "r=1"):
            rm, rt = pm[pm.scheduler == b].iloc[0], pt[pt.scheduler == b].iloc[0]
            out["bias"].append({"scenario": kind if beta is None else f"burst {beta}", "variant": b,
                                "d_met_pp": rm.mean_diff, "ci": rm.ci95, "d_ttft_p95_s": rt.mean_diff,
                                "pass_met": bool(rm.mean_diff >= 5), "pass_ttft": bool(rt.mean_diff <= 0)})
    b = j[(j.scheduler == "SGP r=1") & (j.scenario == "burst")]
    for _, r in b.iterrows():
        out["burst"].append({"beta": r.beta, "d_met_pp": r.mean_diff_met, "ci": r.ci95_met,
                             "d_ttft_p95_s": r.mean_diff_ttft})
    cov = df[(df.suite == "headline") & (df.scheduler == "SGP r=1")].est_cov_p90
    out["calibration_p90_coverage_mean"] = float(cov.mean())
    out["pass_calibration"] = bool(cov.mean() >= 0.85)
    return out


def capacity(df, met_slo=80.0, ttft_slo=20.0):
    """Highest tested rho at which the 10-seed mean meets BOTH illustrative SLOs."""
    h = df[(df.suite == "headline") & (df.scenario == "steady")]
    a = agg(h, ["met_pct", "ttft_p95"])
    res = {}
    for s in ORDER:
        g = a[(a.scheduler == s) & (a.met_pct >= met_slo) & (a.ttft_p95 <= ttft_slo)]
        res[s] = float(g.rho.max()) if len(g) else None
    return res


def simple_table(df, suite, metrics=("met_pct", "ttft_p95", "ttft_p99", "relegated")):
    a = agg(df[df.suite == suite], list(metrics))
    a["label"] = a.apply(_scen_label, axis=1)
    head = "| scenario | variant | " + " | ".join(metrics) + " |"
    lines = [head, "|" + "---|" * (len(metrics) + 2)]
    for _, r in a.sort_values(["scenario", "rho", "beta", "scheduler"]).iterrows():
        lines.append(f"| {r.label} | {r.scheduler} | " + " | ".join(_fmt(r[m], r[m + '_ci']) for m in metrics) + " |")
    return "\n".join(lines)


def main():
    df = pd.read_csv("results/runs.csv")
    ptab, j = paired_table(df)
    crit = criteria(df, j)
    cap = capacity(df)
    crit["capacity_rho_at_slo(met>=80%,ttft_p95<=20s)"] = cap
    json.dump(crit, open("results/criteria.json", "w"), indent=1, default=float)
    est = pd.read_csv("results/estimator_per_template.csv")
    md = ["# Generated results (do not edit; `make report`)", "",
          "All numbers: mean over evaluation seeds 100-109 ± 95% CI (t-distribution). Each seed is one trace, "
          "replayed through every scheduler (paired design).", "",
          "## Headline", "", headline_table(df), "",
          "## Paired differences vs FCFS (same seed)", "", ptab, "",
          "## Pre-registered adoption criteria", "", "```json", json.dumps(crit, indent=1, default=float), "```", "",
          "## Ablation ladder", "", simple_table(df, "ablation"), "",
          "## Sensitivity", "", simple_table(df, "sensitivity"), "",
          "## Estimator (SGP r=1, ρ=0.85, seed 100)", "", est.to_markdown(index=False, floatfmt=".3f"), ""]
    open("results/results.md", "w").write("\n".join(md))
    print(json.dumps(crit, indent=1, default=float))


if __name__ == "__main__":
    main()
