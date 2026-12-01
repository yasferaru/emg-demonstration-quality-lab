"""app — Scientifically Grounded Local Interactive EMG Benchmark & Quality Web App.

Self-contained Flask application (zero external network/CDN calls) exposing 4 interactive views:
  - Tab 1: Overview (result tables, controls, reserve hash, external blockers)
  - Tab 2: Demonstration-quality inspector (inject artifacts, score, repair, quarantine)
  - Tab 3: Cross-method benchmark explorer (D1-D7 & L1-L6, results/methods/Unified_Benchmark_Master.csv)
  - Tab 4: Modality utility under sensor faults & matched-budget data curation

Launch locally (from the repo root):
  python app/app.py        # http://127.0.0.1:8059
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, request

# Sibling modules (data_loader, live_inference) are imported flat when run as `python app/app.py`.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from data_loader import (
    load_cross_method_benchmarks,
    load_overview_and_ledger,
    load_task06_summary,
    load_task07_modality_ablations,
    load_task08_data_selection,
)
from live_inference import PERMITTED_INSPECTOR_DATASETS, run_live_inspection

HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>EMG Demonstration Quality Lab</title>
<style>
  :root {
    --bg: #0b1020; --panel: #131a2e; --panel2: #19223c; --border: #283457;
    --text: #e6ecff; --muted: #9aa8cc; --accent: #4f9cff; --ok: #22c55e;
    --warn: #f59e0b; --danger: #ef4444; --purple: #a78bfa; --cyan: #22d3ee;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 18px 26px; background: linear-gradient(90deg, #101935, #182348); border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 12px; }
  header h1 { margin: 0; font-size: 19px; letter-spacing: 0.2px; }
  .subtitle { color: var(--muted); font-size: 12.5px; margin-top: 3px; }
  .pill { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 11.5px; font-weight: 600; background: #1a2d24; color: var(--ok); border: 1px solid #24573d; }
  .pill.warn { background: #2f2412; color: var(--warn); border-color: #6b4e16; }
  .pill.danger { background: #33161a; color: var(--danger); border-color: #70232b; }
  nav { display: flex; gap: 6px; padding: 12px 26px 0; border-bottom: 1px solid var(--border); background: #0e1427; flex-wrap: wrap; }
  nav button { background: transparent; color: var(--muted); border: 1px solid transparent; border-bottom: none; padding: 10px 16px; border-radius: 8px 8px 0 0; cursor: pointer; font-weight: 600; font-size: 13px; }
  nav button.active { background: var(--panel); color: var(--text); border-color: var(--border); }
  main { padding: 20px 26px 40px; max-width: 1440px; margin: 0 auto; }
  .tab { display: none; }
  .tab.active { display: block; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; margin-bottom: 18px; }
  .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin-bottom: 16px; }
  .card h2 { margin: 0 0 10px; font-size: 15px; color: #c7d6ff; }
  .card h3 { margin: 0 0 8px; font-size: 13.5px; color: var(--muted); }
  .kpi { font-size: 26px; font-weight: 700; margin: 4px 0; }
  .controls { display: flex; flex-wrap: wrap; gap: 10px; align-items: end; margin-bottom: 14px; }
  label { display: flex; flex-direction: column; gap: 4px; font-size: 12px; color: var(--muted); }
  select, input, button.action { background: var(--panel2); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 7px 10px; font-size: 13px; }
  button.action { background: var(--accent); color: #051226; border: none; font-weight: 700; cursor: pointer; padding: 8px 14px; }
  button.action:hover { filter: brightness(1.08); }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
  th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--border); }
  th { color: var(--muted); font-weight: 600; background: #10172b; position: sticky; top: 0; }
  .table-wrap { max-height: 410px; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
  canvas, svg.chart { width: 100%; background: #0c1224; border: 1px solid var(--border); border-radius: 8px; display: block; }
  .two-col { display: grid; grid-template-columns: 1.4fr 1fr; gap: 16px; }
  @media (max-width: 960px) { .two-col { grid-template-columns: 1fr; } }
  code { background: #1c2642; padding: 2px 5px; border-radius: 4px; font-size: 11.5px; color: #9dd4ff; }
  .bar-row { display: flex; align-items: center; gap: 8px; margin: 6px 0; font-size: 12px; }
  .bar-track { flex: 1; height: 10px; background: #0c1224; border-radius: 6px; overflow: hidden; border: 1px solid var(--border); }
  .bar-fill { height: 100%; background: var(--accent); }
  pre { background: #0c1224; border: 1px solid var(--border); border-radius: 8px; padding: 10px; font-size: 11.5px; max-height: 220px; overflow: auto; color: #b9d4ff; }
</style>
</head>
<body>
<header>
  <div>
    <h1>sEMG Decoding, Demonstration Quality &amp; Intervention Workbench</h1>
    <div class="subtitle">Causal decoders &middot; train-only fitting &middot; runs locally, no network calls</div>
  </div>
  <div>
    <span class="pill" style="margin-left:6px;">HySER 19–20 &amp; Reserve: UNTOUCHED</span>
  </div>
</header>

<nav>
  <button class="active" onclick="showTab('tab-overview', this)">1. Overview &amp; Result Tables</button>
  <button onclick="showTab('tab-inspector', this)">2. Live Quality &amp; Artifact Inspector</button>
  <button onclick="showTab('tab-benchmarks', this)">3. Cross-Method Explorer (D1–D7, L1–L6)</button>
  <button onclick="showTab('tab-lab', this)">4. Modality Utility &amp; Data-Selection Lab</button>
  <button onclick="showTab('tab-trimodal', this); initTrimodal();">5. Tri-modal (EMG + Touch + Video)</button>
</nav>

<main>
  <!-- TAB 5: Tri-modal -->
  <section id="tab-trimodal" class="tab">
    <div class="card">
      <h2>Tri-modal window: EMG, tactile gloves, world-camera frame, quality verdict</h2>
      <div class="controls">
        <label>Dataset
          <select id="tm-ds"><option value="actionsense">ActionSense (EMG + tactile)</option><option value="opentouch">OpenTouch (tactile + video, no EMG)</option>
          <option value="egotouch">EgoTouch (tactile + video, no EMG)</option></select></label>
        <label>Window <input id="tm-idx" type="number" value="0" min="0" style="width:70px"></label>
        <label>Inject tactile fault
          <select id="tm-art"><option value="none">none</option><option>dead_line</option><option>stuck_saturated</option>
          <option>crosstalk</option><option>baseline_drift</option><option>dropout_freeze</option></select></label>
        <button onclick="loadTrimodal()">Show</button>
        <span id="tm-src" class="subtitle"></span>
      </div>
      <div class="grid" id="tm-kpis"></div>
      <div class="two-col">
        <div class="card"><h3>EMG, 16 channels (left 1–8, right 9–16), 2 s</h3><canvas id="tm-emg" width="560" height="320"></canvas></div>
        <div class="card"><h3>Tactile, max over window minus baseline (left | right)</h3>
          <canvas id="tm-tl" width="192" height="192"></canvas> <canvas id="tm-tr" width="192" height="192"></canvas>
          <h3>World-camera frame</h3><div id="tm-frame" class="subtitle"></div></div>
      </div>
    </div>
  </section>
  <!-- TAB 1: Overview & Result Tables -->
  <section id="tab-overview" class="tab active">
    <div class="grid" id="overview-kpis"></div>
    <div class="two-col">
      <div class="card">
        <h2>Committed Result Tables</h2>
        <div class="table-wrap"><table id="results-table"><thead><tr><th>File</th><th>Rows</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card">
        <h2>Controls, Reserve Hash &amp; External Blockers</h2>
        <div id="preservation-box"></div>
        <h3 style="margin-top:14px;">Documented External Blockers &amp; Provenance Notes</h3>
        <div class="table-wrap"><table id="blockers-table"><thead><tr><th>Dataset</th><th>Status</th><th>Details</th></tr></thead><tbody></tbody></table></div>
      </div>
    </div>
  </section>

  <!-- TAB 2: Interactive Demonstration Quality & Artifact Inspector -->
  <section id="tab-inspector" class="tab">
    <div class="card">
      <h2>Live Causal Signal Inspection, Controlled Artifact Injection &amp; Causal Repair</h2>
      <div class="controls">
        <label>Permitted Dataset
          <select id="ins-dataset"></select>
        </label>
        <label>Window Index
          <input id="ins-win" type="number" value="0" min="0" max="80" style="width:90px" />
        </label>
        <label>Controlled Artifact
          <select id="ins-artifact">
            <option value="none">None (Unmodified Signal)</option>
            <option value="powerline_hum" selected>50 Hz Powerline Hum + Harmonics</option>
            <option value="electrode_detachment">Electrode Detachment / Open-Circuit</option>
            <option value="motion_drift_burst">Motion / Cable-Tug Drift + Burst</option>
            <option value="rail_clipping">Digital Rail Clipping / Saturation</option>
            <option value="desync_freeze_dropout">Packet Freeze / Desync Stale Hold</option>
          </select>
        </label>
        <label>Severity Tier
          <select id="ins-severity">
            <option value="mild">Mild</option>
            <option value="moderate" selected>Moderate</option>
            <option value="severe">Severe</option>
          </select>
        </label>
        <label>Seed
          <input id="ins-seed" type="number" value="42" style="width:80px" />
        </label>
        <button class="action" onclick="runInspect()">Run Live Scoring &amp; Repair</button>
      </div>
      <div class="grid" id="ins-kpis"></div>
      <div class="two-col">
        <div>
          <h3>Channel 0 Waveform Overlay — <span style="color:#22c55e">Clean</span> vs. <span style="color:#ef4444">Corrupted</span> vs. <span style="color:#4f9cff">quality-stage Causal Repaired</span></h3>
          <canvas id="wave-canvas" width="760" height="240"></canvas>
          <h3 style="margin-top:14px;">Welch Power Spectral Density (dB)</h3>
          <canvas id="psd-canvas" width="760" height="190"></canvas>
        </div>
        <div>
          <h3>Live Multi-Signal Detector Breakdown (D1 + 05C-OOD + D7 + L4)</h3>
          <div id="ins-components"></div>
          <h3 style="margin-top:14px;">Machine-Readable Annotation Record (JSON)</h3>
          <pre id="ins-json">Click "Run Live Scoring &amp; Repair" to inspect...</pre>
        </div>
      </div>
    </div>
  </section>

  <!-- TAB 3: Cross-Method Benchmark Explorer -->
  <section id="tab-benchmarks" class="tab">
    <div class="card">
      <h2>Unified 13-Family Benchmark Explorer (method-benchmark Master &mdash; 324 Schema-Validated Rows)</h2>
      <div class="controls">
        <label>Dataset <select id="bm-ds" onchange="loadBenchmarks()"></select></label>
        <label>Protocol <select id="bm-proto" onchange="loadBenchmarks()"></select></label>
        <label>Method Family <select id="bm-fam" onchange="loadBenchmarks()"></select></label>
        <label>Adaptation Regime
          <select id="bm-regime" onchange="loadBenchmarks()">
            <option value="ALL">All (Zero-Shot &amp; Few-Shot)</option>
            <option value="zero_shot_K0">Zero-Shot Only (K = 0)</option>
            <option value="few_shot_K>0">Few-Shot Only (K &gt; 0, L5)</option>
          </select>
        </label>
      </div>
      <svg id="bm-chart" class="chart" viewBox="0 0 960 250" style="margin-bottom:14px;"></svg>
      <div class="table-wrap">
        <table id="bm-table">
          <thead><tr><th>Stage</th><th>Dataset</th><th>Protocol</th><th>Family</th><th>Model</th><th>K</th><th>Units</th><th>MAE</th><th>RMSE</th><th>R²</th><th>Macro-F1</th><th>Unc/Anom</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
      <p style="font-size:12px;margin-top:8px;color:#94a3b8;">† emg2pose: R² computed per joint and averaged over the 20 DoFs.
        Pooled R² across joints is not meaningful there (a constant training-median predictor scores 0.935 pooled, &minus;0.530 per-DoF).
        No method beat the training median on this protocol.</p>
    </div>
  </section>

  <!-- TAB 4: Modality Utility & Data-Selection Lab -->
  <section id="tab-lab" class="tab">
    <div class="card">
      <h2>Matched Modality-Utility Ablations &amp; Noise/Dropout Stress Matrix</h2>
      <div class="controls">
        <label>Dataset <select id="t7-ds" onchange="loadModality()"></select></label>
      </div>
      <div class="table-wrap">
        <table id="t7-table">
          <thead><tr><th>Dataset</th><th>Modality Config</th><th>Stress Condition</th><th>Params</th><th>MAE</th><th>R²</th><th>Macro-F1</th><th>Accuracy</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <h2>Matched-Budget Training-Data Selection Curves (10% &rarr; 100%)</h2>
      <div class="controls">
        <label>Dataset <select id="t8-ds" onchange="loadDataSelection()"></select></label>
        <label>Pool Regime
          <select id="t8-regime" onchange="loadDataSelection()">
            <option value="corrupted_pool_40pct">Corrupted Pool (40% Artifacts)</option>
            <option value="clean_pool">Clean Pool (Edge-Case Starvation Audit)</option>
          </select>
        </label>
      </div>
      <svg id="t8-chart" class="chart" viewBox="0 0 960 260" style="margin-bottom:14px;"></svg>
      <div class="table-wrap">
        <table id="t8-table">
          <thead><tr><th>Dataset</th><th>Protocol</th><th>Budget</th><th>Strategy</th><th>Clean Purity</th><th>Group Cov</th><th>MAE</th><th>Macro-F1</th><th>Δ vs Random</th></tr></thead>
          <tbody></tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<script>
const COLORS = ['#4f9cff','#22c55e','#f59e0b','#ef4444','#a78bfa','#22d3ee','#f472b6','#94a3b8'];

function showTab(id, btn) {
  document.querySelectorAll('.tab').forEach(e => e.classList.remove('active'));
  document.querySelectorAll('nav button').forEach(b => b.classList.remove('active'));
  document.getElementById(id).classList.add('active');
  if (btn) btn.classList.add('active');
}

// task_id values in the CSV are development-stage codes (see docs/DEVELOPMENT_HISTORY.md).
const STAGE_LABELS = {'05C': 'shift diag.', '05D': 'D1–D4', '05E': 'D5', '05F': 'D6–D7', '05G': 'L1–L2', '05H': 'L3–L4', '05I': 'L5–L6'};

let tmInit = false;
function initTrimodal() { if (!tmInit) { tmInit = true; loadTrimodal(); } }
function heat(id, M) {
  const c = document.getElementById(id), ctx = c.getContext('2d'), n = M.length, s = c.width / n;
  let mx = 1; M.forEach(r => r.forEach(v => { if (v > mx) mx = v; }));
  for (let i = 0; i < n; i++) for (let j = 0; j < M[i].length; j++) {
    const v = Math.max(0, M[i][j]) / mx; ctx.fillStyle = `rgb(${Math.round(30 + 225 * v)},${Math.round(40 + 120 * v)},${Math.round(90 - 60 * v)})`;
    ctx.fillRect(j * s, i * s, s, s); }
}
async function loadTrimodal() {
  const idx = document.getElementById('tm-idx').value, art = document.getElementById('tm-art').value, ds = document.getElementById('tm-ds').value;
  const d = await (await fetch(`/api/trimodal?window=${idx}&tactile_artifact=${art}&dataset=${ds}`)).json();
  document.getElementById('tm-src').textContent = `${d.label} · window ${d.window} of ${d.n_inspectable} · ${d.fit_note}`;
  const pill = d.verdict === 'ACCEPT' ? 'pill' : 'pill warn';
  document.getElementById('tm-kpis').innerHTML = `
    <div class="card"><h3>Verdict</h3><div class="kpi"><span class="${pill}">${d.verdict}</span></div><div class="subtitle">mode: ${d.failure_mode}</div></div>
    <div class="card"><h3>Quality score</h3><div class="kpi">${d.quality_score}</div><div class="subtitle">1 = clean</div></div>
    <div class="card"><h3>Activity label</h3><div class="kpi" style="font-size:16px">${d.activity}</div></div>`;
  const c = document.getElementById('tm-emg'), ctx = c.getContext('2d'); ctx.clearRect(0, 0, c.width, c.height);
  if (!d.emg.length) { ctx.fillStyle = '#94a3b8'; ctx.font = '14px sans-serif'; ctx.fillText(d.emg_note || 'no EMG', 20, 40); }
  const h = c.height / Math.max(1, d.emg.length);
  d.emg.forEach((ch, k) => { const mx = Math.max(1, ...ch.map(Math.abs)); ctx.beginPath(); ctx.strokeStyle = k < 8 ? '#4f9cff' : '#f47230';
    ch.forEach((v, i) => { const x = i * c.width / ch.length, y = h * (k + 0.5) - (v / mx) * h * 0.45; i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke(); });
  if (d.tactile_left.length) heat('tm-tl', d.tactile_left); else document.getElementById('tm-tl').getContext('2d').clearRect(0, 0, 192, 192);
  heat('tm-tr', d.tactile_right);
  const fr = document.getElementById('tm-frame');
  fr.innerHTML = d.frame && d.frame.image_jpeg_b64 ? `<img src="data:image/jpeg;base64,${d.frame.image_jpeg_b64}" width="320">`
    : `${d.frame_note}${d.frame ? ' (frame ' + d.frame.index + ')' : ''}`;
}

function fmt(v, d=4) { return (v === null || v === undefined || Number.isNaN(v)) ? '—' : Number(v).toFixed(d); }

async function initOverview() {
  const data = await (await fetch('/api/overview')).json();
  document.getElementById('overview-kpis').innerHTML = `
    <div class="card"><h3>Result Tables</h3><div class="kpi" style="color:var(--ok)">${data.results.length}</div><div class="subtitle">CSV files committed in this repo</div></div>
    <div class="card"><h3>Method Families</h3><div class="kpi" style="color:var(--accent)">${data.n_method_families}</div><div class="subtitle">D1–D7 (signal-processing / classical) + L1–L6 (neural)</div></div>
    <div class="card"><h3>Benchmark Rows</h3><div class="kpi" style="color:var(--ok)">${data.n_master_rows}</div><div class="subtitle">rows in the unified benchmark table</div></div>
    <div class="card"><h3>Scientific Controls</h3><div class="kpi" style="color:var(--cyan)">CAUSAL</div><div class="subtitle">causal_only=True &middot; train-only fitting</div></div>
  `;
  document.querySelector('#results-table tbody').innerHTML = data.results.map(r =>
    `<tr><td><code>${r.path}</code></td><td>${r.rows}</td></tr>`).join('');
  document.getElementById('preservation-box').innerHTML = `
    <p style="font-size:12.5px;margin:4px 0;"><strong>Reserve Manifest SHA-256:</strong> <code>${data.preservation.reserve_manifest_sha256}</code> (${data.preservation.reserve_manifest_intact ? 'MATCHES' : 'MISMATCH'})</p>
    <p style="font-size:12.5px;margin:4px 0;"><strong>Matched Privileges:</strong> <code>force_history=False</code>, <code>task_label_input=False</code>, <code>external_checkpoint_used=False</code>, <code>hyser_19_20_exposed=False</code></p>
  `;
  document.querySelector('#blockers-table tbody').innerHTML = data.external_blockers.map(b =>
    `<tr><td>${b.dataset}</td><td><span class="pill warn">${b.status}</span></td><td>${b.reason}</td></tr>`).join('');
}

function drawLinePlot(canvasId, xVals, seriesList, yLabel) {
  const c = document.getElementById(canvasId);
  const ctx = c.getContext('2d');
  const W = c.width, H = c.height;
  ctx.clearRect(0, 0, W, H);
  if (!seriesList.length || !xVals.length) return;
  let ymin = Infinity, ymax = -Infinity;
  seriesList.forEach(s => s.y.forEach(v => { if (Number.isFinite(v)) { ymin = Math.min(ymin, v); ymax = Math.max(ymax, v); }}));
  if (!Number.isFinite(ymin) || ymin === ymax) { ymin -= 1; ymax += 1; }
  const padL = 52, padR = 16, padT = 18, padB = 26;
  ctx.strokeStyle = '#243154'; ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const py = padT + (H - padT - padB) * (i / 4);
    ctx.beginPath(); ctx.moveTo(padL, py); ctx.lineTo(W - padR, py); ctx.stroke();
    ctx.fillStyle = '#8b9cc4'; ctx.font = '11px monospace';
    ctx.fillText((ymax - (ymax - ymin) * (i / 4)).toFixed(2), 4, py + 4);
  }
  const xmin = xVals[0], xmax = xVals[xVals.length - 1] || 1;
  seriesList.forEach(s => {
    ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 1.6;
    ctx.beginPath();
    s.y.forEach((v, i) => {
      const px = padL + ((xVals[i] - xmin) / Math.max(xmax - xmin, 1e-9)) * (W - padL - padR);
      const py = padT + (1 - (v - ymin) / (ymax - ymin)) * (H - padT - padB);
      if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();
  });
}

async function runInspect() {
  const payload = {
    dataset_key: document.getElementById('ins-dataset').value,
    window_idx: Number(document.getElementById('ins-win').value || 0),
    artifact_type: document.getElementById('ins-artifact').value,
    severity_tier: document.getElementById('ins-severity').value,
    seed: Number(document.getElementById('ins-seed').value || 42),
  };
  const d = await (await fetch('/api/inspect', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload) })).json();
  const badgeCls = d.triage_action === 'ACCEPT' ? '' : (d.triage_action === 'REPAIR_INTERVENE' ? 'warn' : 'danger');
  document.getElementById('ins-kpis').innerHTML = `
    <div class="card"><h3>Quality Score (Clean &rarr; Corrupted &rarr; Repaired)</h3><div class="kpi" style="font-size:21px;">${d.clean_quality_score} &rarr; ${d.corrupted_quality_score} &rarr; ${d.repaired_quality_score}</div><div class="subtitle">Source: <code>${d.data_source}</code> &middot; ${d.total_latency_ms} ms</div></div>
    <div class="card"><h3>Triage Decision</h3><div class="kpi"><span class="pill ${badgeCls}" style="font-size:15px;">${d.triage_action}</span></div><div class="subtitle">Action: <code>${d.intervention_applied}</code></div></div>
    <div class="card"><h3>Attributed Failure Mode</h3><div class="kpi" style="font-size:18px;color:var(--cyan)">${d.dominant_failure_mode}</div><div class="subtitle">Flagged channels: ${JSON.stringify(d.affected_channels)}</div></div>
    <div class="card"><h3>Waveform RMSE Recovery</h3><div class="kpi" style="color:var(--ok)">${d.rmse_reduction_pct >= 0 ? '+' : ''}${d.rmse_reduction_pct}%</div><div class="subtitle">Corrupt RMSE ${d.rmse_corrupted} &rarr; Repaired ${d.rmse_repaired}</div></div>
  `;
  if (d.traces && d.traces.length) {
    const t0 = d.traces[0];
    drawLinePlot('wave-canvas', d.time_axis, [
      {y: t0.corrupted, color: '#ef4444', width: 1.4},
      {y: t0.repaired, color: '#4f9cff', width: 1.8},
      {y: t0.clean, color: '#22c55e', width: 1.4},
    ]);
  }
  if (d.psd) {
    drawLinePlot('psd-canvas', d.psd.clean.freqs_hz, [
      {y: d.psd.corrupted.psd_db, color: '#ef4444', width: 1.5},
      {y: d.psd.repaired.psd_db, color: '#4f9cff', width: 1.8},
      {y: d.psd.clean.psd_db, color: '#22c55e', width: 1.5},
    ]);
  }
  const compDiv = document.getElementById('ins-components');
  compDiv.innerHTML = Object.entries(d.component_scores).map(([k, v]) => {
    const pct = Math.min(100, Math.max(2, v * 12));
    return `<div class="bar-row"><span style="width:90px"><code>${k}</code></span><div class="bar-track"><div class="bar-fill" style="width:${pct}%"></div></div><span style="width:55px;text-align:right">${Number(v).toFixed(3)}</span></div>`;
  }).join('');
  document.getElementById('ins-json').textContent = JSON.stringify(d.annotation_record, null, 2);
}

let bmInitialized = false;
async function loadBenchmarks() {
  const ds = bmInitialized ? document.getElementById('bm-ds').value : 'ALL';
  const pr = bmInitialized ? document.getElementById('bm-proto').value : 'ALL';
  const fm = bmInitialized ? document.getElementById('bm-fam').value : 'ALL';
  const rg = document.getElementById('bm-regime').value;
  const d = await (await fetch(`/api/benchmarks?dataset_id=${encodeURIComponent(ds)}&protocol=${encodeURIComponent(pr)}&method_family=${encodeURIComponent(fm)}&regime=${encodeURIComponent(rg)}`)).json();
  if (!bmInitialized) {
    document.getElementById('bm-ds').innerHTML = '<option value="ALL">All Datasets</option>' + d.filters.datasets.map(x => `<option value="${x}">${x}</option>`).join('');
    document.getElementById('bm-proto').innerHTML = '<option value="ALL">All Protocols</option>' + d.filters.protocols.map(x => `<option value="${x}">${x}</option>`).join('');
    document.getElementById('bm-fam').innerHTML = '<option value="ALL">All 13 Families</option>' + d.filters.families.map(x => `<option value="${x}">${x}</option>`).join('');
    bmInitialized = true;
  }
  const tb = document.querySelector('#bm-table tbody');
  tb.innerHTML = d.rows.slice(0, 150).map(r => `<tr>
    <td>${STAGE_LABELS[r.task_id] || r.task_id}</td><td>${r.dataset_id}</td><td><code>${r.protocol}</code></td><td><b>${r.method_family}</b></td>
    <td>${r.model_name}</td><td>${r.calibration_shots_k}</td><td>${r.target_units}</td>
    <td>${fmt(r.mae)}</td><td>${fmt(r.rmse)}</td><td>${(r.r2_per_dof_mean !== null && r.r2_per_dof_mean !== undefined) ? fmt(r.r2_per_dof_mean,3) + '&nbsp;†' : fmt(r.r2,3)}</td><td>${fmt(r.macro_f1)}</td><td>${fmt(r.uncertainty_or_anomaly_metric,3)}</td>
  </tr>`).join('');
  // Draw top-10 bar chart for filtered rows
  const svg = document.getElementById('bm-chart');
  const usable = d.rows.filter(r => r.mae !== null || r.macro_f1 !== null).slice(0, 10);
  if (!usable.length) { svg.innerHTML = ''; return; }
  const useF1 = usable[0].macro_f1 !== null && usable[0].mae === null;
  const vals = usable.map(r => useF1 ? r.macro_f1 : r.mae);
  const vmax = Math.max(...vals, 1e-6);
  svg.innerHTML = `<text x="16" y="20" fill="#9aa8cc" font-size="12">${useF1 ? 'Macro-F1 (Higher is Better)' : 'MAE (Lower is Better)'} — First ${usable.length} Filtered Rows</text>` +
    usable.map((r, i) => {
      const y = 34 + i * 21;
      const bw = Math.max(4, (vals[i] / vmax) * 560);
      return `<text x="16" y="${y+12}" fill="#cfe0ff" font-size="11">${(r.method_family + ': ' + r.model_name).slice(0, 42)}</text>
              <rect x="310" y="${y+2}" width="${bw}" height="13" rx="3" fill="${COLORS[i % COLORS.length]}" />
              <text x="${316 + bw}" y="${y+12}" fill="#e6ecff" font-size="11">${vals[i].toFixed(4)}</text>`;
    }).join('');
}

let t7Init = false;
async function loadModality() {
  const ds = t7Init ? document.getElementById('t7-ds').value : 'ALL';
  const d = await (await fetch(`/api/modality?dataset_id=${encodeURIComponent(ds)}`)).json();
  if (!t7Init) {
    document.getElementById('t7-ds').innerHTML = '<option value="ALL">All 5 Multimodal Datasets</option>' + d.datasets.map(x => `<option value="${x}">${x}</option>`).join('');
    t7Init = true;
  }
  document.querySelector('#t7-table tbody').innerHTML = d.rows.map(r => `<tr>
    <td>${r.dataset_id}</td><td><code>${r.modality_config}</code></td><td><code>${r.stress_condition}</code></td>
    <td>${r.param_count.toLocaleString()}</td><td>${fmt(r.mae)}</td><td>${fmt(r.r2,3)}</td><td>${fmt(r.macro_f1)}</td><td>${fmt(r.accuracy)}</td>
  </tr>`).join('');
}

let t8Init = false;
async function loadDataSelection() {
  const ds = t8Init ? document.getElementById('t8-ds').value : 'ForceBand';
  const rg = document.getElementById('t8-regime').value;
  const d = await (await fetch(`/api/data-selection?dataset_id=${encodeURIComponent(ds)}&pool_regime=${encodeURIComponent(rg)}`)).json();
  if (!t8Init) {
    document.getElementById('t8-ds').innerHTML = d.datasets.map(x => `<option value="${x}" ${x==='ForceBand'?'selected':''}>${x}</option>`).join('');
    t8Init = true;
  }
  document.querySelector('#t8-table tbody').innerHTML = d.rows.map(r => `<tr>
    <td>${r.dataset_id}</td><td><code>${r.protocol}</code></td><td>${Math.round(r.budget_fraction*100)}%</td>
    <td><code>${r.strategy}</code></td><td>${(r.clean_purity*100).toFixed(1)}%</td><td>${(r.group_coverage_frac*100).toFixed(0)}%</td>
    <td>${fmt(r.mae)}</td><td>${fmt(r.macro_f1)}</td><td><b>${r.improvement_vs_random_pct>=0?'+':''}${Number(r.improvement_vs_random_pct).toFixed(1)}%</b></td>
  </tr>`).join('');

  // Multi-series SVG budget curve for first protocol in filtered rows
  const svg = document.getElementById('t8-chart');
  if (!d.rows.length) { svg.innerHTML = ''; return; }
  const proto0 = d.rows[0].protocol;
  const prows = d.rows.filter(r => r.protocol === proto0);
  const useF1 = prows[0].task_type === 'classification';
  const strats = [...new Set(prows.map(r => r.strategy))];
  const yAll = prows.map(r => useF1 ? r.macro_f1 : r.mae).filter(v => v !== null);
  const ymin = Math.min(...yAll), ymax = Math.max(...yAll);
  const padL = 62, padR = 230, padT = 28, padB = 30, W = 960, H = 260;
  let out = `<text x="16" y="18" fill="#9aa8cc" font-size="12">${proto0} (${rg}) — ${useF1 ? 'Macro-F1 ↑' : 'MAE ↓'} vs. Budget Fraction</text>`;
  [0.10, 0.25, 0.50, 0.75, 1.00].forEach(b => {
    const px = padL + ((b - 0.10) / 0.90) * (W - padL - padR);
    out += `<line x1="${px}" y1="${padT}" x2="${px}" y2="${H-padB}" stroke="#223055" />
            <text x="${px-12}" y="${H-10}" fill="#8b9cc4" font-size="11">${Math.round(b*100)}%</text>`;
  });
  strats.forEach((st, si) => {
    const col = COLORS[si % COLORS.length];
    const pts = prows.filter(r => r.strategy === st).sort((a,b) => a.budget_fraction - b.budget_fraction);
    const poly = pts.map(p => {
      const px = padL + ((p.budget_fraction - 0.10) / 0.90) * (W - padL - padR);
      const val = useF1 ? p.macro_f1 : p.mae;
      const py = padT + (1 - (val - ymin) / Math.max(ymax - ymin, 1e-9)) * (H - padT - padB);
      return `${px.toFixed(1)},${py.toFixed(1)}`;
    }).join(' ');
    out += `<polyline fill="none" stroke="${col}" stroke-width="2.2" points="${poly}" />`;
    out += `<rect x="${W-padR+14}" y="${30+si*22}" width="10" height="10" fill="${col}" />
            <text x="${W-padR+30}" y="${39+si*22}" fill="#dbe6ff" font-size="11">${st}</text>`;
  });
  svg.innerHTML = out;
}

window.addEventListener('DOMContentLoaded', async () => {
  const dsOpts = __INSPECTOR_DATASETS_JSON__;
  document.getElementById('ins-dataset').innerHTML = Object.entries(dsOpts).map(([k, v]) => `<option value="${k}">${v.label}</option>`).join('');
  await initOverview();
  await loadBenchmarks();
  await loadModality();
  await loadDataSelection();
});
</script>
</body>
</html>
"""


def create_app() -> Flask:
    app = Flask(__name__)

    @app.route("/")
    def index() -> Response:
        import json
        html = HTML_TEMPLATE.replace("__INSPECTOR_DATASETS_JSON__", json.dumps(PERMITTED_INSPECTOR_DATASETS))
        return Response(html, mimetype="text/html")

    @app.route("/api/overview")
    def api_overview() -> Response:
        return jsonify(load_overview_and_ledger())

    @app.route("/api/benchmarks")
    def api_benchmarks() -> Response:
        return jsonify(
            load_cross_method_benchmarks(
                dataset_id=request.args.get("dataset_id"),
                protocol=request.args.get("protocol"),
                method_family=request.args.get("method_family"),
                regime=request.args.get("regime"),
            )
        )

    @app.route("/api/artifacts-summary")
    def api_artifacts_summary() -> Response:
        return jsonify(load_task06_summary())

    @app.route("/api/modality")
    def api_modality() -> Response:
        return jsonify(load_task07_modality_ablations(dataset_id=request.args.get("dataset_id")))

    @app.route("/api/data-selection")
    def api_data_selection() -> Response:
        return jsonify(
            load_task08_data_selection(
                dataset_id=request.args.get("dataset_id"),
                pool_regime=request.args.get("pool_regime"),
            )
        )

    @app.route("/api/trimodal")
    def api_trimodal() -> Response:
        from trimodal import inspect_window

        force_demo = os.environ.get("EMG_APP_FORCE_DEMO_MODE", "0") == "1"
        ds = str(request.args.get("dataset", "actionsense"))
        if ds not in ("actionsense", "opentouch", "egotouch"):
            return jsonify({"error": f"unknown dataset {ds}"}), 400
        return jsonify(inspect_window(int(request.args.get("window", 0)), str(request.args.get("tactile_artifact", "none")), force_demo, ds))

    @app.route("/api/inspect", methods=["GET", "POST"])
    def api_inspect() -> Response:
        body: dict[str, Any] = request.get_json(silent=True) or {}
        ds_key = body.get("dataset_key") or request.args.get("dataset_key", "ForceBand")
        if str(ds_key) not in PERMITTED_INSPECTOR_DATASETS:
            return jsonify({"error": f"Non-permitted or unknown dataset_key: {ds_key}"}), 400
        res = run_live_inspection(
            dataset_key=str(ds_key),
            window_idx=int(body.get("window_idx", request.args.get("window_idx", 0))),
            artifact_type=str(body.get("artifact_type", request.args.get("artifact_type", "none"))),
            severity_tier=str(body.get("severity_tier", request.args.get("severity_tier", "moderate"))),
            seed=int(body.get("seed", request.args.get("seed", 42))),
        )
        return jsonify(res)

    return app


if __name__ == "__main__":
    port = int(os.environ.get("EMG_APP_PORT", "8059"))
    flask_app = create_app()
    print(f"Launching sEMG Workbench locally at http://127.0.0.1:{port} (local-only, zero external calls)")
    flask_app.run(host="127.0.0.1", port=port, debug=False)
