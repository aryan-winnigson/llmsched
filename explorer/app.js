// Explorer UI. Rendering and controls only; every number comes from Python (worker.js).
const $ = (s) => document.querySelector(s);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const COLORS = () => ({ FCFS: css("--s2"), PRIO: css("--s3"), "SGP r=0": css("--s4"), "SGP r=1": css("--s1"),
  "SGP-oracle r=1": css("--s5"), SGP: css("--s1") });

// ---------------------------------------------------------------- worker RPC
const worker = new Worker("worker.js", { type: "module" });
let rid = 0;
const pending = new Map();
let pyReady = false;
worker.onmessage = (e) => {
  const d = e.data;
  if (d.status) {
    if (d.status === "ready") { pyReady = true; setStatus(`Python ${d.python} running in your browser (Pyodide)`, true); boot(); }
    else if (d.status === "error") setStatus("Could not start Python: " + d.error);
    else setStatus(d.status);
    return;
  }
  const p = pending.get(d.id);
  pending.delete(d.id);
  d.error ? p.rej(new Error(d.error)) : p.res({ result: d.result, ms: d.ms });
};
const call = (fn, ...args) => new Promise((res, rej) => { const id = ++rid; pending.set(id, { res, rej }); worker.postMessage({ id, fn, args }); });
function setStatus(t, ok = false) { const s = $("#status"); s.textContent = t; s.classList.toggle("ok", ok); }

// ---------------------------------------------------------------- helpers
const fmt = (v, d = 1) => (v == null || Number.isNaN(v) ? "—" : Number(v).toFixed(d));
const pct = (xs, q) => { if (!xs.length) return null; const s = [...xs].sort((a, b) => a - b); const k = (s.length - 1) * q; const lo = Math.floor(k); const hi = Math.min(lo + 1, s.length - 1); return s[lo] + (s[hi] - s[lo]) * (k - lo); };
const mmss = (sec) => { sec = Math.max(0, sec); const m = Math.floor(sec / 60); const s = Math.floor(sec % 60); return `${String(m).padStart(2, "0")}:${String(s).padStart(2, "0")}`; };
function debounce(fn, ms) { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; }
function bindOut(id, f = (v) => v) { const el = $("#" + id), out = $("#o-" + id); const u = () => (out.textContent = f(el.value)); el.addEventListener("input", u); u(); return el; }
const charts = {};
function chart(id, cfg) { if (charts[id]) charts[id].destroy(); charts[id] = new Chart($("#" + id), cfg); return charts[id]; }
function baseOpts(title, xTitle, yTitle, extra = {}) {
  const grid = css("--line"), tc = css("--text-2");
  return {
    responsive: true, maintainAspectRatio: false, animation: false,
    interaction: { mode: "nearest", intersect: false },
    plugins: { title: { display: true, text: title, align: "start", color: css("--text"), font: { weight: "600", size: 13 } },
      legend: { labels: { color: tc, boxWidth: 10, boxHeight: 10 } }, tooltip: { enabled: true } },
    scales: { x: { title: { display: !!xTitle, text: xTitle, color: tc }, grid: { color: grid }, ticks: { color: tc }, ...(extra.x || {}) },
      y: { title: { display: !!yTitle, text: yTitle, color: tc }, grid: { color: grid }, ticks: { color: tc }, ...(extra.y || {}) } },
  };
}

// ---------------------------------------------------------------- §1 timing
const nin = bindOut("nin"), nout = bindOut("nout");
async function renderTiming() {
  if (!pyReady) return;
  const { result } = await call("timing_table", +nin.value, +nout.value, 1.0);
  const t = JSON.parse(result);
  const max = Math.max(t.A10G.total_s, t.L40S.total_s);
  $("#timing").innerHTML = ["A10G", "L40S"].map((g) => {
    const r = t[g];
    return `<div class="trow"><b>${g}</b>
      <div class="bar" title="prefill ${r.prefill_s.toFixed(2)} s + decode ${r.decode_s.toFixed(2)} s">
        <span class="pf" style="width:${(100 * r.prefill_s) / max}%"></span><span class="dc" style="width:${(100 * r.decode_s) / max}%"></span></div>
      <span class="tnum">prefill ${r.prefill_s.toFixed(2)} s · total ${r.total_s.toFixed(1)} s · $${(r.busy_cost_usd * 1000).toFixed(2)}/1k req</span></div>`;
  }).join("") + `<p class="note"><span class="sw" style="background:var(--s4)"></span> prefill (sets TTFT) <span class="sw int"></span> decode.
    The first token arrives after prefill on either GPU; the L40S saves ${(t.A10G.prefill_s - t.L40S.prefill_s).toFixed(2)} s of TTFT here but costs
    ${(t.L40S.busy_cost_usd / t.A10G.busy_cost_usd).toFixed(2)}× as much per request.</p>`;
}
[nin, nout].forEach((el) => el.addEventListener("input", debounce(renderTiming, 120)));

// ---------------------------------------------------------------- controls
const rho = bindOut("rho", (v) => (+v).toFixed(2));
const ishare = bindOut("ishare", (v) => Math.round(v * 100) + "%");
const dur = bindOut("dur", (v) => v + " min");
const seed = bindOut("seed");
const beta = bindOut("beta", (v) => (+v).toFixed(1));
const r = bindOut("r"), q = bindOut("q", (v) => (+v).toFixed(1)), m = bindOut("m", (v) => v + " s");
const bias = bindOut("bias", (v) => (+v).toFixed(2) + "×");
const burst = $("#burst");

function params() {
  const d = +dur.value * 60;
  const wl = { seed: +seed.value, rho: +rho.value, duration_s: d, interactive_share: +ishare.value };
  if (burst.checked) Object.assign(wl, { rho: Math.min(+rho.value, 0.8), burst_beta: +beta.value, burst_at_s: Math.round(d / 3), burst_window_s: Math.max(900, d) });
  const sgp = { kind: "SGP", r: +r.value, q: +q.value, margin_s: +m.value, bias: +bias.value,
    placement: $("#placement").value, estimator: $("#estimator").value, relegate: $("#relegate").checked };
  return { workload: wl, window_s: d, schedulers: { FCFS: { kind: "FCFS" }, SGP: sgp } };
}

let data = null;
let running = false, queued = false;
async function rerun() {
  if (!pyReady) return;
  if (running) { queued = true; return; }
  running = true;
  document.querySelectorAll("#replay .pane, #cards").forEach((e) => e.classList.add("busy"));
  setStatus("Simulating both schedulers in Python…");
  try {
    const { result, ms } = await call("explorer_run", JSON.stringify(params()));
    data = JSON.parse(result);
    setStatus(`Simulated ${data.n} requests × 2 schedulers in ${(ms / 1000).toFixed(1)} s (Python in your browser)`, true);
    prepReplay();
    renderArrivals();
    renderCards();
    renderCdf();
    renderGroups();
    renderEst();
    $("#hashes").textContent = Object.entries(data.runs).map(([k, v]) => `${k} decision hash: ${v.summary.decision_hash}`).join("   ·   ");
  } catch (e) { setStatus("Simulation error: " + e.message); console.error(e); }
  document.querySelectorAll(".busy").forEach((e) => e.classList.remove("busy"));
  running = false;
  if (queued) { queued = false; rerun(); }
}
const rerunSoon = debounce(rerun, 350);
document.querySelectorAll("#workload input, #tune input, #tune select").forEach((el) => el.addEventListener(el.type === "range" ? "change" : "input", rerunSoon));
document.querySelectorAll("#workload input[type=range], #tune input[type=range]").forEach((el) => el.addEventListener("input", () => {}));

// ---------------------------------------------------------------- §2 arrivals
function renderArrivals() {
  const reqs = data.runs.FCFS.requests;
  const T = Math.max(...reqs.map((x) => x[4])) / 1000;
  const bins = Math.max(10, Math.ceil(T / 60));
  const ia = new Array(bins).fill(0), da = new Array(bins).fill(0);
  for (const x of reqs) { const b = Math.min(bins - 1, Math.floor(x[4] / 1000 / 60)); (x[1] === "i" ? ia : da)[b]++; }
  chart("arrivals", { type: "bar",
    data: { labels: ia.map((_, i) => i), datasets: [
      { label: "interactive", data: ia, backgroundColor: css("--int"), borderColor: css("--surface"), borderWidth: 1, borderRadius: 2 },
      { label: "deadline", data: da, backgroundColor: css("--dl"), borderColor: css("--surface"), borderWidth: 1, borderRadius: 2 }] },
    options: { ...baseOpts("Arrivals per minute (this trace)", "minute", "requests", { x: { stacked: true }, y: { stacked: true } }) } });
  const b = data.burst.n_burst;
  $("#wl-note").textContent = `${data.n} requests` + (b ? ` including a burst of ${b} reports (≈${Math.round(data.burst.burst_a10g_s / 60)} A10G-minutes of work) landing at minute ${Math.round(params().workload.burst_at_s / 60)}.` : ".")
    + (burst.checked && +rho.value > 0.8 ? " With a burst, background load is capped at ρ=0.8." : "");
}

// ---------------------------------------------------------------- §3 replay
let T = 1, playhead = 0, playing = false, speed = 1, lastTs = 0;
function prepReplay() {
  T = Math.max(...Object.values(data.runs).flatMap((r) => r.requests.map((x) => x[7]))) / 1000;
  playhead = 0; setPlaying(true);
}
function cat(x) { return String(x[9]).startsWith("relegated") ? "rel" : x[1] === "i" ? "int" : "dl"; }
function drawLanes(name) {
  const run = data.runs[name], cv = $("#lanes-" + name), ctx = cv.getContext("2d");
  const dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
  cv.width = W * dpr; cv.height = H * dpr; ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);
  const left = 74, laneH = 22, gap = 4, top = 4, qTop = top + 6 * (laneH + gap) + 18, qH = H - qTop - 16;
  const x = (t) => left + ((W - left - 6) * t) / T;
  const col = { int: css("--int"), dl: css("--dl"), rel: css("--rel") };
  ctx.font = "11px ui-sans-serif, system-ui"; ctx.textBaseline = "middle";
  for (let g = 0; g < 6; g++) {
    const y = top + g * (laneH + gap);
    ctx.fillStyle = css("--idle"); ctx.fillRect(left, y, W - left - 6, laneH);
    ctx.fillStyle = css("--text-2"); ctx.fillText(`GPU${g} ${g >= 4 ? "L40S" : "A10G"}`, 0, y + laneH / 2);
  }
  for (const r of run.requests) {
    const s = r[5] / 1000, e = Math.min(r[7] / 1000, playhead);
    if (s > playhead) break;            // requests are sorted by start
    const y = top + r[3] * (laneH + gap);
    ctx.fillStyle = col[cat(r)];
    const x0 = x(s), w = Math.max(1, x(e) - x0 - 1);
    ctx.fillRect(x0, y + 1, w, laneH - 2);
  }
  // queue strip (stacked step area: interactive on top of deadline)
  const snaps = run.snapshots;
  let maxQ = 1; for (const sn of snaps) maxQ = Math.max(maxQ, sn[1] + sn[2]);
  ctx.fillStyle = css("--text-2"); ctx.fillText("queue", 0, qTop + qH / 2);
  ctx.fillText(String(maxQ), left - 22, qTop + 4);
  const yq = (v) => qTop + qH - (qH * v) / maxQ;
  for (const [key, colr] of [["tot", col.int], ["dl", col.dl]]) {
    ctx.beginPath(); ctx.moveTo(x(0), yq(0));
    let prev = 0;
    for (const sn of snaps) {
      const t = sn[0] / 1000; if (t > playhead) break;
      const v = key === "tot" ? sn[1] + sn[2] : sn[2];
      ctx.lineTo(x(t), yq(prev)); ctx.lineTo(x(t), yq(v)); prev = v;
    }
    ctx.lineTo(x(Math.min(playhead, T)), yq(prev)); ctx.lineTo(x(Math.min(playhead, T)), yq(0)); ctx.closePath();
    ctx.fillStyle = colr; ctx.globalAlpha = 0.85; ctx.fill(); ctx.globalAlpha = 1;
  }
  ctx.strokeStyle = css("--line"); ctx.beginPath(); ctx.moveTo(left, qTop + qH + 0.5); ctx.lineTo(W - 6, qTop + qH + 0.5); ctx.stroke();
  // playhead
  ctx.strokeStyle = css("--text"); ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x(playhead), 0); ctx.lineTo(x(playhead), H - 12); ctx.stroke();
  ctx.fillStyle = css("--text-2"); ctx.fillText("0", left, H - 6); ctx.textAlign = "right"; ctx.fillText(mmss(T), W - 6, H - 6); ctx.textAlign = "left";

  // live counters at the playhead
  const tms = playhead * 1000;
  const ttft = [], tight = [0, 0];
  let met = 0, resolved = 0, waitingInt = 0;
  for (const r of run.requests) {
    if (r[1] === "i") { if (r[6] <= tms) ttft.push((r[6] - r[4]) / 1000); else if (r[4] <= tms && r[5] > tms) waitingInt++; }
    else if (r[12] != null) {
      if (r[7] <= tms) { resolved++; met += r[8]; } else if (r[12] < tms) resolved++;
    }
  }
  $("#live-" + name).innerHTML = `chat waiting <b>${waitingInt}</b> · TTFT p50 <b>${fmt(pct(ttft, 0.5))} s</b> · p95 <b>${fmt(pct(ttft, 0.95))} s</b> · deadlines met <b>${resolved ? fmt((100 * met) / resolved) : "—"}%</b> <span>(${met}/${resolved} resolved)</span>`;
  // decision feed
  const recent = [];
  for (const r of run.requests) { if (r[5] > tms) break; recent.push(r); }
  $("#feed-" + name).innerHTML = recent.slice(-7).reverse().map((r) =>
    `<li class="k-${cat(r)}">${mmss(r[5] / 1000)} GPU${r[3]} ← #${r[0]} ${r[1] === "i" ? "chat" : "report"} · ${r[9]}</li>`).join("");
}
function frame(ts) {
  if (playing && data) {
    const dt = lastTs ? (ts - lastTs) / 1000 : 0;
    playhead = Math.min(T, playhead + (dt * speed * T) / 45);
    if (playhead >= T) setPlaying(false);
    $("#scrub").value = Math.round((1000 * playhead) / T);
  }
  lastTs = ts;
  if (data) { drawLanes("FCFS"); drawLanes("SGP"); $("#clock").textContent = `${mmss(playhead)} / ${mmss(T)}`; }
  requestAnimationFrame(frame);
}
function setPlaying(p) { playing = p; $("#play").textContent = p ? "❚❚ Pause" : "▶ Play"; }
$("#play").onclick = () => { if (playhead >= T) playhead = 0; setPlaying(!playing); };
$("#scrub").oninput = (e) => { playhead = (T * e.target.value) / 1000; setPlaying(false); };
document.querySelectorAll("[data-speed]").forEach((b) => (b.onclick = () => {
  speed = +b.dataset.speed; document.querySelectorAll("[data-speed]").forEach((x) => x.classList.toggle("on", x === b)); }));
requestAnimationFrame(frame);

// ---------------------------------------------------------------- §4 results
function renderCards() {
  const a = data.runs.FCFS.summary, b = data.runs.SGP.summary;
  const items = [
    ["Deadlines met", "met_pct", "%", 1, true], ["Tight deadlines met", "met_pct_tight", "%", 1, true],
    ["Chat TTFT p50", "ttft_p50", " s", 1, false], ["Chat TTFT p95", "ttft_p95", " s", 1, false],
    ["Chat TTFT p99", "ttft_p99", " s", 1, false], ["GPU busy cost ($)", "busy_usd", "", 2, false],
    ["Relegated jobs", "relegated", "", 0, null], ["Estimator p90 coverage", "est_cov_p90", "", 2, null],
  ];
  $("#cards").innerHTML = items.map(([lbl, k, u, d, higherBetter]) => {
    const vb = b[k], va = a[k];
    let delta = "";
    if (higherBetter !== null && va != null && vb != null) {
      const diff = vb - va, good = higherBetter ? diff > 0 : diff < 0;
      const tiny = Math.abs(diff) < 0.5 * Math.pow(10, -d);
      delta = `<span class="delta ${tiny ? "" : good ? "good" : "bad"}">${diff >= 0 ? "+" : ""}${fmt(diff, d)}${u}</span> vs FCFS`;
    }
    return `<div class="card"><div class="lbl">${lbl}</div><div class="val">${fmt(vb, d)}${u}</div>
      <div class="sub">FCFS ${fmt(va, d)}${u} · ${delta || "SGP only"}</div></div>`;
  }).join("");
}
function renderCdf() {
  const c = COLORS();
  const ds = ["FCFS", "SGP"].map((n) => {
    const t = data.runs[n].requests.filter((x) => x[1] === "i").map((x) => Math.max(0.01, (x[6] - x[4]) / 1000)).sort((a, b) => a - b);
    const step = Math.max(1, Math.floor(t.length / 300));
    const pts = []; for (let i = 0; i < t.length; i += step) pts.push({ x: t[i], y: (100 * (i + 1)) / t.length });
    pts.push({ x: t[t.length - 1], y: 100 });
    return { label: n, data: pts, borderColor: c[n], backgroundColor: c[n], showLine: true, pointRadius: 0, borderWidth: 2 };
  });
  chart("cdf", { type: "scatter", data: { datasets: ds },
    options: baseOpts("Chat time-to-first-token, cumulative", "TTFT (s, log scale)", "% of chat requests",
      { x: { type: "logarithmic", ticks: { color: css("--text-2"), autoSkip: false, maxRotation: 0,
        callback: (v) => ([0.1, 1, 10, 100, 1000, 10000].includes(+v) ? v : "") } }, y: { min: 0, max: 100 } }) });
}
function renderGroups() {
  const c = COLORS();
  const groups = ["tight", "medium", "loose", "burst"].filter((g) => data.runs.FCFS.summary["met_pct_" + g] != null);
  chart("groups", { type: "bar",
    data: { labels: groups, datasets: ["FCFS", "SGP"].map((n) => ({ label: n, data: groups.map((g) => data.runs[n].summary["met_pct_" + g]),
      backgroundColor: c[n], borderRadius: 4, borderColor: css("--surface"), borderWidth: 2 })) },
    options: baseOpts("Deadlines met by tightness group", "", "% met", { y: { min: 0, max: 100 } }) });
}
function renderEst() {
  const e = data.runs.SGP.estimator;
  if (!e) return;
  $("#est").innerHTML = `<table><tr><th>template</th><th>learned median tokens</th><th>log-scale spread</th><th>observations</th></tr>` +
    Object.entries(e).map(([k, v]) => `<tr><td>${k}</td><td>${Math.round(v.median)}</td><td>${v.scale.toFixed(2)}</td><td>${v.n}</td></tr>`).join("") + "</table>";
}

// ---------------------------------------------------------------- §5 sweep (precomputed, 10 seeds)
async function renderSweep() {
  const s = await (await fetch("data/sweep.json")).json();
  const c = COLORS();
  const names = ["FCFS", "PRIO", "SGP r=0", "SGP r=1", "SGP-oracle r=1"];
  const line = (metric) => names.map((n) => ({ label: n, borderColor: c[n], backgroundColor: c[n], borderWidth: 2, pointRadius: 3,
    data: s.steady.filter((x) => x.scheduler === n).map((x) => ({ x: x.rho, y: x[metric], ci: x[metric + "_ci"] })) }));
  const tip = { callbacks: { label: (ctx) => `${ctx.dataset.label}: ${ctx.raw.y.toFixed(1)} ± ${(ctx.raw.ci || 0).toFixed(1)}` } };
  const o1 = baseOpts("Deadlines met vs load (10 seeds)", "load ρ", "% met"); o1.plugins.tooltip = tip;
  chart("sw-met", { type: "line", data: { datasets: line("met_pct") }, options: { ...o1, parsing: false, scales: { ...o1.scales, x: { ...o1.scales.x, type: "linear" } } } });
  const o2 = baseOpts("Chat TTFT p95 vs load (10 seeds)", "load ρ", "seconds (log)", { y: { type: "logarithmic",
    ticks: { color: css("--text-2"), callback: (v) => ([1, 3, 10, 30, 100, 300, 1000].includes(+v) ? v : "") } } }); o2.plugins.tooltip = tip;
  chart("sw-ttft", { type: "line", data: { datasets: line("ttft_p95") }, options: { ...o2, parsing: false, scales: { ...o2.scales, x: { ...o2.scales.x, type: "linear" } } } });
  const fr = ["steady", "burst"].map((sc, i) => ({ label: sc === "steady" ? "steady ρ=0.85" : "burst β=1.2",
    borderColor: i ? css("--s2") : css("--s1"), backgroundColor: i ? css("--s2") : css("--s1"), showLine: true, borderWidth: 2, pointRadius: 5,
    data: ["r=0", "r=1", "r=2", "r=3"].map((k) => { const x = s.sensitivity.find((y) => y.scenario === sc && y.scheduler === k); return { x: x.ttft_p95, y: x.met_pct, r: k, ci: x.met_pct_ci }; }) }));
  const o3 = baseOpts("Reserve r: chat latency vs deadlines (10 seeds)", "chat TTFT p95 (s)", "% deadlines met");
  o3.plugins.tooltip = { callbacks: { label: (ctx) => `${ctx.dataset.label} ${ctx.raw.r}: ${ctx.raw.y.toFixed(1)}% met, p95 ${ctx.raw.x.toFixed(1)} s` } };
  chart("sw-r", { type: "scatter", data: { datasets: fr }, options: o3 });
  const k = s.criteria;
  const st = k.steady.map((x) => `<li>ρ=${x.rho}: ${x.d_met_pp >= 0 ? "+" : ""}${x.d_met_pp.toFixed(1)} ± ${x.ci.toFixed(1)} pp deadlines, TTFT p95 ${x.d_ttft_p95_s.toFixed(0)} s → ${x.pass_met && x.pass_ttft ? "<b class='delta good'>pass</b>" : "<b class='delta bad'>fail</b>"}</li>`).join("");
  const bu = k.burst.map((x) => `<li>burst β=${x.beta}: ${x.d_met_pp >= 0 ? "+" : ""}${x.d_met_pp.toFixed(1)} ± ${x.ci.toFixed(1)} pp</li>`).join("");
  const bias = k.bias.filter((x) => x.variant !== "r=1").map((x) => `<li>${x.scenario}, ${x.variant}: ${x.d_met_pp >= 0 ? "+" : ""}${x.d_met_pp.toFixed(1)} pp → ${x.pass_met && x.pass_ttft ? "<b class='delta good'>pass</b>" : "<b class='delta bad'>fail</b>"}</li>`).join("");
  $("#verdict").innerHTML = `<h3>Pre-registered criteria (SGP r=1 vs FCFS, paired)</h3>
    <p class="note">Pass = ≥ +5 pp deadlines met AND chat TTFT p95 no worse, at ρ ≥ 0.85.</p><ul>${st}</ul>
    <h3>Bursts</h3><ul>${bu}</ul><h3>Estimator bias robustness</h3><ul>${bias}</ul>
    <p class="note">Calibration: p90 coverage ${(100 * k.calibration_p90_coverage_mean).toFixed(1)}% (target ≥ 85%).
    Max load meeting illustrative SLOs (≥80% met, p95 ≤ 20 s): ${Object.entries(k["capacity_rho_at_slo(met>=80%,ttft_p95<=20s)"]).map(([a, b]) => `${a} ${b ?? "—"}`).join(" · ")}.</p>`;
}

// ---------------------------------------------------------------- boot
let booted = false;
async function boot() {
  if (booted) return; booted = true;
  await renderTiming();
  await rerun();
}
renderSweep().catch((e) => console.error(e));
window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => { if (data) { renderArrivals(); renderCdf(); renderGroups(); } renderSweep(); });
