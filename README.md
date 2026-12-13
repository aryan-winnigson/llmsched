# llmsched: scheduling LLM requests on a mixed GPU fleet

A simulator and scheduler for serving two kinds of LLM requests on a heterogeneous GPU fleet:

- **interactive** requests, where a person is waiting, so time-to-first-token (TTFT) matters;
- **deadline-bound** requests, such as agent-generated reports, that must finish by a deadline.

The fleet is 6 GPUs: 4× A10G (30.9 tok/s) and 2× L40S (50.3 tok/s), each running one request at a time. The question is whether a smarter scheduler can meet more deadlines while keeping chat waits short, compared with first-come-first-served (FCFS).

**Live explorer:** https://aryan-winnigson.github.io/llmsched/ runs the same tested Python code in your browser via Pyodide.

## What's here

- a reproducible discrete-event simulator;
- the FCFS baseline and a priority + EDF baseline (PRIO);
- **SGP**, a reserve-guarded, slack-aware EDF scheduler with relegation and speed-aware placement;
- a Bayesian output-length estimator that learns per agent template;
- a 1,220-run evaluation over load levels, bursts and parameter sensitivity;
- an interactive explorer.

## How SGP works

| Rule | Failure mode of FCFS it fixes |
|---|---|
| Interactive first (FIFO), on the cheapest free GPU | Chat queues behind minute-long reports (the convoy effect). TTFT doesn't depend on decode speed, so the cheap GPU is enough. |
| Deadline work planned in earliest-deadline-first order, using learned length estimates | FCFS ignores deadlines. |
| Relegation: work the plan predicts will miss runs only on spare capacity (Moore-Hodgson-inspired heuristic) | Under overload, EDF dominoes: one late job makes every later job late. |
| Speed-aware placement: deadline jobs go to the cheapest GPU that still finishes in time | Fast GPUs get spent on work that doesn't need them. |
| Reserve r = 1: keep one GPU free for chat unless a job is urgent | Without preemption, a chat request has to wait for a long job to finish. |

## Results (mean of 10 seeds, paired against FCFS on identical traces)

| Scenario | Deadlines met, FCFS → SGP | Chat TTFT p95, FCFS → SGP |
|---|---|---|
| Steady load ρ = 0.85 | 79.5% → 83.2% | 58 s → 14 s |
| Steady load ρ = 0.95 | 62.0% → 78.6% | 134 s → 18 s |
| Overload ρ = 1.05 | 27.1% → 74.3% | 494 s → 19 s |
| Burst β = 1.2 over ρ = 0.7 | 55.5% → 88.4% | 1,161 s → 15 s |

Where it falls short: at moderate load the deadline gain is small (+2 to +4 pp), and most of the chat-latency gain comes from plain priority + EDF. `make report` writes every number, with 95% confidence intervals, to `results/results.md`. Pass/fail against the pre-registered +5 pp bar uses the 10-seed mean; at ρ = 0.9 the mean passes (+7.6 pp) but the interval's lower end (+4.7) does not.

### Robustness to length-prediction bias

Estimator predictions scaled by 0.5× (too short) or 2× (too long), deadlines met vs FCFS in percentage points, mean ± 95% CI over the same 10 paired seeds:

| Load ρ | Unbiased | 0.5× bias | 2× bias |
|---|---|---|---|
| 0.85 | +3.7 ± 2.1 | +2.6 ± 2.0 | −5.8 ± 2.2 |
| 0.90 | +7.6 ± 2.9 | +6.6 ± 2.5 | −4.5 ± 2.3 |
| 0.95 | +16.6 ± 6.0 | +14.0 ± 5.3 | +1.4 ± 6.3 |
| 1.00 | +34.1 ± 6.3 | +28.9 ± 6.0 | +17.9 ± 6.2 |
| 1.05 | +47.2 ± 3.7 | +38.0 ± 4.2 | +31.6 ± 3.4 |

Chat TTFT p95 is better than FCFS in every cell. Under-prediction costs a few points; **over-prediction leaves SGP no better than FCFS at ρ 0.9–0.95**, the load range where SGP is recommended. Inflated lengths make feasible jobs look doomed, so too many are relegated. That is why adopting SGP is conditional on a calibration guardrail: fall back to priority + EDF automatically if the estimator's p90 coverage leaves the 80–97% band.

To reproduce one cell: `uv run python -m llmsched gen --seed 100 --rho 0.9 -o /tmp/t.csv`, then `uv run python -m llmsched run /tmp/t.csv --sched '{"kind":"SGP","bias":2.0}'` against `'{"kind":"FCFS"}'`, for seeds 100–109.

## Quick start

```bash
uv sync                      # Python 3.14 (pinned to match Pyodide 314.0.8)
make all                     # 158 tests → traces → sweep (~1 min) → figures → report → explorer bundle
make serve                   # http://localhost:8000: the explorer (needs internet once for the Pyodide CDN; PORT=8001 to change)

uv run python -m llmsched compare traces/sample_rho085_30min_seed0.csv       # FCFS vs PRIO vs SGP on one trace
uv run python -m llmsched gen --seed 1 --rho 0.95 -o /tmp/t.csv              # generate a trace
uv run python -m llmsched run /tmp/t.csv --sched '{"kind":"SGP","r":2,"q":0.5}' -o /tmp/log.csv
```

`make all` needs no network after `uv sync`. Every run is deterministic. Times are integer microseconds, and the decision hashes for the committed trace are pinned in `tests/fixtures/golden_hashes.json`. The browser produces the same hashes.

## Layout

```
src/llmsched/            CORE: standard library only, so the same code runs in Pyodide
  model.py               Request (ground truth) vs RequestView (what schedulers may see)
  timing.py              prefill + decode model (all physical assumptions live here)
  workload.py            seeded generator: templates, Poisson load ρ, deadlines, β-sized bursts
  sim.py                 heapq event loop: same-timestamp semantics, wake-ups, stall detection
  estimator.py, stats_t.py   Bayesian output-length estimator, exact Student-t quantiles
  planning.py            EDF list schedule + Moore-Hodgson-inspired relegation (pure functions)
  schedulers/            fcfs.py · prio.py · sgp.py
  metrics_core.py, api.py, cli.py, trace.py
src/llmsched_analysis/   offline only (numpy/pandas/matplotlib): experiments, stats, plots, report, export
tests/                   158 tests: invariants, golden timeline, Erlang-C, planner vs brute force, estimator fixtures, parity
traces/                  committed sample traces
explorer/                index.html + app.js (rendering) + worker.js (Pyodide) + data/sweep.json
results/                 generated by make (gitignored): runs.csv, results.md, criteria.json, figures/
```

## Key assumptions

- Model: ~8B dense bf16. Prefill FLOPs = 2·P·n + 2·L·d·n² at 40% of datasheet peak. The decode speeds are consistent with batch-1 decode being memory-bandwidth bound.
- 75% interactive / 25% deadline requests, from 6 agent templates with log-normal lengths.
- Deadline = arrival + slack × the requester's noisy size estimate, so the true length never leaks into the deadline.
- Load ρ is measured in work (prefill included), not jobs per second.
- Prices: g5.xlarge $1.006/h, g6e.xlarge $1.861/h (us-east-1 on-demand).
- Non-preemptive. The scheduler never sees output lengths (enforced by type and tested).
- Synthetic data only.

**Left out:** in-engine batching and KV/prefix caching, preemption and migration, request dependencies and agent sessions, multiple models and tenants, GPU failures. Each GPU is modelled as a batch-1 slot.
