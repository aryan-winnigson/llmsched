"""Figures for results/figures/ (static PNG, light theme). Colour = entity, fixed order, never by rank.

Palette: the validated default categorical palette (dataviz reference), slots 1..5 assigned
once to schedulers. Every multi-series chart has a legend AND direct labels.
"""
from __future__ import annotations

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, NullFormatter

LABELLED = {"FCFS", "SGP r=1", "SGP-oracle r=1"}   # direct labels on <=3 key series; legend has all


def _logx(ax, axis="x"):
    fmt = FuncFormatter(lambda v, _: f"{v:g}")
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_formatter(fmt)
    a.set_minor_formatter(NullFormatter())

from llmsched.api import run_one, workload_from
from llmsched.model import US
from llmsched.workload import generate

from .stats import agg

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
COLOR = {"SGP r=1": SLOTS[0], "FCFS": SLOTS[1], "PRIO": SLOTS[2], "SGP r=0": SLOTS[3], "SGP-oracle r=1": SLOTS[4]}
ORDER = ["FCFS", "PRIO", "SGP r=0", "SGP r=1", "SGP-oracle r=1"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
FIG = "results/figures"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": TEXT, "legend.frameon": False,
    "figure.dpi": 140, "savefig.bbox": "tight",
})


def _save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


def fig_load_sweep(df):
    h = df[(df.suite == "headline") & (df.scenario == "steady")]
    a = agg(h, ["met_pct", "ttft_p95"])
    for metric, ylabel, fname, logy in (("met_pct", "Deadline requests met (%)", "load_met.png", False),
                                       ("ttft_p95", "Interactive TTFT p95 (s, log scale)", "load_ttft_p95.png", True)):
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        for s in ORDER:
            d = a[a.scheduler == s].sort_values("rho")
            ax.plot(d.rho, d[metric], color=COLOR[s], lw=2, marker="o", ms=5, label=s)
            ax.fill_between(d.rho, d[metric] - d[metric + "_ci"], d[metric] + d[metric + "_ci"],
                            color=COLOR[s], alpha=0.12, lw=0)
            last = d.iloc[-1]
            if s in LABELLED:
                ax.annotate(s, (last.rho, last[metric]), xytext=(6, 0), textcoords="offset points",
                            va="center", fontsize=8.5, color=TEXT)
        if logy:
            ax.set_yscale("log")
            _logx(ax, "y")
        ax.set_xlabel("Offered load ρ (prefill-inclusive)")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0.48, 1.16)
        ax.set_title(("Deadline hit rate vs load" if metric == "met_pct" else "Interactive tail latency vs load")
                     + "  (10 seeds, 95% CI band)", loc="left")
        ax.legend(loc="lower left" if metric == "met_pct" else "upper left", fontsize=8.5, ncol=2)
        _save(fig, fname)


def fig_tradeoff(df):
    h = df[df.suite == "headline"]
    sc = [("steady", 0.85, None, "Steady ρ=0.85"), ("steady", 0.95, None, "Steady ρ=0.95"),
          ("burst", 0.7, 1.2, "Burst β=1.2"), ("burst", 0.7, 1.6, "Burst β=1.6")]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8), sharey=False)
    for ax, (kind, rho, beta, title) in zip(axes, sc):
        d = h[(h.scenario == kind) & (h.rho == rho)]
        d = d[d.beta.isna()] if beta is None else d[d.beta == beta]
        a = agg(d, ["met_pct", "ttft_p95"])
        for s in ORDER:
            r = a[a.scheduler == s].iloc[0]
            ax.errorbar(r.ttft_p95, r.met_pct, xerr=r.ttft_p95_ci, yerr=r.met_pct_ci, fmt="o", ms=8,
                        color=COLOR[s], mec="white", mew=1.5, elinewidth=1.2, capsize=0, label=s)
            if s in LABELLED:
                ax.annotate(s.replace("SGP-oracle", "oracle"), (r.ttft_p95, r.met_pct), xytext=(7, -3),
                            textcoords="offset points", fontsize=7.5, color=TEXT)
        ax.set_xscale("log")
        _logx(ax)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Interactive TTFT p95 (s, log)")
    axes[0].set_ylabel("Deadline requests met (%)")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, ncol=5, fontsize=8.5, loc="upper right", bbox_to_anchor=(1.0, 1.06))
    fig.suptitle("Trade-off: up-and-left is better (mean of 10 paired seeds, 95% CI)", x=0.01, ha="left",
                 fontsize=11, fontweight="bold", color=TEXT, y=1.03)
    _save(fig, "tradeoff.png")


def fig_reserve_frontier(df):
    s = df[(df.suite == "sensitivity") & df.scheduler.str.match(r"r=\d")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (kind, beta, title) in zip(axes, (("steady", None, "Steady ρ=0.85"), ("burst", 1.2, "Burst β=1.2"))):
        d = s[s.scenario == kind]
        d = d[d.beta.isna()] if beta is None else d[d.beta == beta]
        a = agg(d, ["met_pct", "ttft_p95"]).sort_values("scheduler")
        ax.plot(a.ttft_p95, a.met_pct, color=COLOR["SGP r=1"], lw=2, marker="o", ms=8, mec="white", mew=1.5)
        for _, r in a.iterrows():
            ax.annotate(r.scheduler, (r.ttft_p95, r.met_pct), xytext=(6, 4), textcoords="offset points",
                        fontsize=8.5, color=TEXT)
        f = df[(df.suite == "sensitivity") & (df.scheduler == "FCFS") & (df.scenario == kind)]
        f = f[f.beta.isna()] if beta is None else f[f.beta == beta]
        ax.axhline(f.met_pct.mean(), color=COLOR["FCFS"], lw=1.2, ls="--")
        ax.annotate(f"FCFS: {f.met_pct.mean():.1f}% met, TTFT p95 {f.ttft_p95.mean():.0f}s",
                    (0.98, 0.95), xycoords="axes fraction", fontsize=8.5, color=TEXT2, ha="right", va="top")
        ax.set_title(f"Reserve r: the operator's dial — {title}", loc="left")
        ax.set_xlabel("Interactive TTFT p95 (s)")
    axes[0].set_ylabel("Deadline requests met (%)")
    _save(fig, "reserve_frontier.png")


def fig_estimator(seed=100):
    wp = workload_from({"seed": seed, "rho": 0.85, "duration_s": 7200.0})
    tr = generate(wp)
    res, _, s = run_one(tr, {"kind": "SGP", "r": 1}, wp.duration_s)
    rows = pd.DataFrame(sorted(res.rows, key=lambda r: r["arrival_us"]))
    rows["cover"] = rows.output_tokens <= rows.pred_p90
    rows["ape"] = (rows.pred_p50 - rows.output_tokens).abs() / rows.output_tokens
    rows["t_min"] = rows.arrival_us / US / 60
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for i, (cls, c) in enumerate((("interactive", SLOTS[0]), ("deadline", SLOTS[1]))):
        d = rows[rows.cls == cls].copy()
        d["cov_roll"] = d.cover.rolling(60, min_periods=10).mean() * 100
        d["ape_roll"] = d.ape.rolling(60, min_periods=10).mean() * 100
        axes[0].plot(d.t_min, d.cov_roll, color=c, lw=2, label=cls)
        axes[1].plot(d.t_min, d.ape_roll, color=c, lw=2, label=cls)
        axes[0].annotate(cls, (d.t_min.iloc[-1], d.cov_roll.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                         fontsize=8.5, color=TEXT, va="center")
        axes[1].annotate(cls, (d.t_min.iloc[-1], d.ape_roll.iloc[-1]), xytext=(4, 0), textcoords="offset points",
                         fontsize=8.5, color=TEXT, va="center")
    axes[0].axhline(90, color=TEXT2, lw=1, ls="--")
    axes[0].set_ylim(40, 105)
    axes[0].set_title("p90 prediction coverage (rolling 60 req.)", loc="left")
    axes[0].set_ylabel("% of actual ≤ predicted p90")
    axes[1].set_title("Median-prediction error (rolling MAPE)", loc="left")
    axes[1].set_ylabel("Mean absolute % error")
    for ax in axes:
        ax.set_xlabel("Arrival time (min)")
        ax.legend(fontsize=8.5)
    _save(fig, "estimator.png")
    per = rows.groupby("agent_type").agg(n=("cover", "size"), p90_coverage=("cover", "mean"), mape=("ape", "mean"))
    cold = rows[rows.t_min < 10].groupby("cls").cover.mean()
    return per, cold, s.est.state()


def fig_ablation(df):
    a = agg(df[df.suite == "ablation"], ["met_pct", "ttft_p95"])
    scen = [("steady", 0.85, None, "ρ=0.85"), ("steady", 0.95, None, "ρ=0.95"), ("burst", 0.7, 1.6, "Burst β=1.6")]
    steps = sorted(a.scheduler.unique())
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for ax, (kind, rho, beta, title) in zip(axes, scen):
        d = a[(a.scenario == kind) & (a.rho == rho)]
        d = d[d.beta.isna()] if beta is None else d[d.beta == beta]
        d = d.set_index("scheduler").loc[steps]
        ax.barh(range(len(steps)), d.met_pct, xerr=d.met_pct_ci, color=SLOTS[0], height=0.6,
                error_kw={"elinewidth": 1, "ecolor": TEXT2})
        for i, v in enumerate(d.met_pct):
            ax.text(v + 1, i, f"{v:.1f}%", va="center", fontsize=8.5, color=TEXT)
        ax.set_yticks(range(len(steps)), steps)
        ax.invert_yaxis()
        ax.set_xlim(0, 105)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Deadline requests met (%)")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Ablation ladder: which component earns the gain", x=0.01, ha="left", fontsize=11,
                 fontweight="bold", color=TEXT, y=1.03)
    _save(fig, "ablation.png")


def fig_sensitivity(df):
    s = df[df.suite == "sensitivity"]
    groups = [("Planning quantile q", r"q="), ("Margin M", r"M="), ("Interactive placement", r"placement="),
              ("Estimator bias", r"bias=|^r=1$"), ("Prefill model", r"prefill x|^r=1$")]
    fig, axes = plt.subplots(2, 5, figsize=(17, 6.2))
    for j, (title, pat) in enumerate(groups):
        for i, (kind, beta, lab) in enumerate((("steady", None, "ρ=0.85"), ("burst", 1.2, "burst β=1.2"))):
            ax = axes[i, j]
            d = s[(s.scenario == kind) & s.scheduler.str.contains(pat)]
            d = d[d.beta.isna()] if beta is None else d[d.beta == beta]
            if title == "Prefill model":
                d = d[d.scheduler.str.contains("SGP") | (d.scheduler == "r=1")]
            a = agg(d, ["met_pct", "ttft_p95"]).sort_values("scheduler")
            labels = [x.replace("prefill x", "prefill×").replace(" SGP r=1", "").replace("r=1", "default")
                      for x in a.scheduler]
            ax.barh(range(len(a)), a.met_pct, xerr=a.met_pct_ci, color=SLOTS[0], height=0.6,
                    error_kw={"elinewidth": 1, "ecolor": TEXT2})
            for k, (v, t) in enumerate(zip(a.met_pct, a.ttft_p95)):
                ax.text(2, k, f"{v:.1f}% · p95 {t:.0f}s", va="center", fontsize=7.5, color="white")
            ax.set_yticks(range(len(a)), labels, fontsize=8)
            ax.invert_yaxis()
            ax.set_xlim(0, 100)
            ax.grid(axis="y", visible=False)
            ax.set_title(f"{title} — {lab}", loc="left", fontsize=9)
    for ax in axes[1]:
        ax.set_xlabel("Deadline met (%)")
    _save(fig, "sensitivity.png")


def fig_gantt(seed=100, beta=1.6, t0_min=29.0, t1_min=45.0):
    wp = workload_from({"seed": seed, "rho": 0.7, "duration_s": 5400.0, "burst_beta": beta, "burst_at_s": 1800.0})
    tr = generate(wp)
    cats = {"interactive": SLOTS[0], "deadline": SLOTS[1], "relegated": SLOTS[2]}
    fig, axes = plt.subplots(2, 1, figsize=(12, 4.6), sharex=True)
    for ax, (label, spec) in zip(axes, (("FCFS", {"kind": "FCFS"}), ("SGP r=1", {"kind": "SGP", "r": 1}))):
        res, summ, _ = run_one(tr, spec, wp.duration_s)
        for r in res.rows:
            s, e = r["start_us"] / US / 60, r["finish_us"] / US / 60
            if e < t0_min or s > t1_min:
                continue
            cat = "relegated" if str(r["reason"]).startswith("relegated") else r["cls"]
            ax.barh(r["gpu_id"], e - s, left=s, height=0.7, color=cats[cat], edgecolor="white", linewidth=1)
        ax.set_yticks(range(6), [f"GPU{g} {'L40S' if g >= 4 else 'A10G'}" for g in range(6)], fontsize=8)
        ax.invert_yaxis()
        ax.set_xlim(t0_min, t1_min)
        ax.grid(axis="y", visible=False)
        ax.axvline(30, color=TEXT, lw=1, ls="--")
        ax.set_title(f"{label} — burst lands at 30 min · interactive TTFT p95 {summ['ttft_p95']:.0f}s · "
                     f"deadlines met {summ['met_pct']:.1f}%", loc="left", fontsize=9.5)
    axes[1].set_xlabel("Time (min)")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cats.values()]
    axes[0].legend(handles, list(cats), ncol=3, fontsize=8.5, loc="upper right", bbox_to_anchor=(1, 1.35))
    _save(fig, "gantt_burst.png")


def fig_cost(df):
    h = df[(df.suite == "headline") & (df.scenario == "steady")]
    a = agg(h, ["met_per_100usd", "dl_token_share_on_A10G", "busy_usd"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    for s in ORDER:
        d = a[a.scheduler == s].sort_values("rho")
        axes[0].plot(d.rho, d.met_per_100usd, color=COLOR[s], lw=2, marker="o", ms=5, label=s)
        axes[1].plot(d.rho, 100 * d.dl_token_share_on_A10G, color=COLOR[s], lw=2, marker="o", ms=5, label=s)
    axes[0].set_title("Deadlines met per $100 provisioned", loc="left")
    axes[1].set_title("Share of deadline tokens served on A10G (%)", loc="left")
    for ax in axes:
        ax.set_xlabel("Offered load ρ")
        ax.legend(fontsize=8, ncol=2)
    _save(fig, "cost.png")


def main():
    df = pd.read_csv("results/runs.csv")
    fig_load_sweep(df)
    fig_tradeoff(df)
    fig_reserve_frontier(df)
    fig_ablation(df)
    fig_sensitivity(df)
    fig_cost(df)
    fig_gantt()
    per, cold, state = fig_estimator()
    os.makedirs("results", exist_ok=True)
    per.to_csv("results/estimator_per_template.csv")
    cold.to_csv("results/estimator_cold_start.csv")
    print(per)
    print("cold-start (<10 min) p90 coverage:\n", cold)


if __name__ == "__main__":
    main()
