import os
import threading
import time
from collections import deque
from typing import Dict, Optional, Union

import cv2
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel

from .agent import TrafficAgent
from .detector import TrafficDetector
from .tracker import TrafficTracker


INDEX_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Traffic Agent Live</title>
  <link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@400;500;600&display=swap" rel="stylesheet" />
  <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
  <style>
    :root {
      --bg: #0c0e12;
      --surface: #13161e;
      --surface2: #1a1e28;
      --border: rgba(255,255,255,0.07);
      --border2: rgba(255,255,255,0.12);
      --text: #e8edf5;
      --muted: #6b7899;
      --cyan: #00e5d1;
      --amber: #f5a623;
      --red: #ff4757;
      --green: #2ed573;
      --blue: #3d8bff;
    }
    * { box-sizing: border-box; margin: 0; padding: 0; }
    body {
      font-family: "IBM Plex Sans", sans-serif;
      background: var(--bg);
      color: var(--text);
      min-height: 100vh;
    }
    code, .mono { font-family: "IBM Plex Mono", monospace; }

    /* -- Top bar -- */
    .topbar {
      display: flex;
      align-items: center;
      justify-content: space-between;
      padding: 14px 24px;
      border-bottom: 1px solid var(--border);
      background: var(--surface);
    }
    .topbar-left { display: flex; align-items: center; gap: 12px; }
    .topbar h1 { font-size: 15px; font-weight: 600; letter-spacing: 0.04em; }
    .live-dot {
      width: 7px; height: 7px; border-radius: 50%;
      background: var(--green);
      box-shadow: 0 0 0 0 rgba(46,213,115,0.5);
      animation: livepulse 1.6s infinite;
    }
    @keyframes livepulse {
      0%   { box-shadow: 0 0 0 0 rgba(46,213,115,0.5); }
      70%  { box-shadow: 0 0 0 7px rgba(46,213,115,0); }
      100% { box-shadow: 0 0 0 0 rgba(46,213,115,0); }
    }
    .tag {
      font-size: 11px; font-family: "IBM Plex Mono", monospace;
      padding: 3px 8px; border-radius: 4px;
      background: rgba(0,229,209,0.1); color: var(--cyan);
      border: 1px solid rgba(0,229,209,0.2);
      text-transform: uppercase; letter-spacing: 0.1em;
    }

    /* -- Source switcher -- */
    .source-bar {
      display: flex; align-items: center; gap: 10px;
      padding: 10px 24px;
      background: var(--surface2);
      border-bottom: 1px solid var(--border);
      flex-wrap: wrap;
    }
    .source-label { font-size: 12px; color: var(--muted); white-space: nowrap; }
    .source-bar input {
      flex: 1; min-width: 200px;
      background: var(--surface);
      border: 1px solid var(--border2);
      border-radius: 6px;
      padding: 6px 10px;
      color: var(--text);
      font-family: "IBM Plex Mono", monospace;
      font-size: 12px;
      outline: none;
    }
    .source-bar input:focus { border-color: var(--cyan); }
    .source-bar input::placeholder { color: var(--muted); }
    .btn {
      padding: 6px 14px; border-radius: 6px; font-size: 12px; font-weight: 600;
      cursor: pointer; border: none; letter-spacing: 0.05em;
    }
    .btn-primary { background: var(--cyan); color: #0c0e12; }
    .btn-primary:hover { opacity: 0.85; }
    .btn-ghost {
      background: transparent; color: var(--muted);
      border: 1px solid var(--border2);
    }
    .btn-ghost:hover { color: var(--text); border-color: var(--border2); }
    #sourceStatus { font-size: 12px; font-family: "IBM Plex Mono", monospace; }
    .status-ok  { color: var(--green); }
    .status-err { color: var(--red); }

    /* -- Main layout -- */
    .main {
      display: grid;
      grid-template-columns: 1fr 360px;
      gap: 0;
      height: calc(100vh - 100px);
    }

    /* -- Video panel -- */
    .video-panel {
      position: relative;
      background: #000;
      overflow: hidden;
      border-right: 1px solid var(--border);
    }
    #stream {
      width: 100%; height: 100%;
      object-fit: contain;
      display: block;
    }
    #heatmapCanvas {
      position: absolute; top: 0; left: 0;
      width: 100%; height: 100%;
      pointer-events: none;
      opacity: 0.55;
    }
    .video-meta {
      position: absolute; bottom: 0; left: 0; right: 0;
      display: flex; gap: 16px; align-items: center;
      padding: 8px 14px;
      background: linear-gradient(transparent, rgba(0,0,0,0.75));
      font-size: 12px; font-family: "IBM Plex Mono", monospace;
      color: rgba(255,255,255,0.6);
    }
    .video-meta span { color: rgba(255,255,255,0.9); }
    .heatmap-toggle {
      margin-left: auto;
      padding: 3px 9px; border-radius: 4px; font-size: 11px; font-weight: 600;
      cursor: pointer; border: 1px solid rgba(255,255,255,0.2);
      background: rgba(0,0,0,0.4); color: rgba(255,255,255,0.7);
      font-family: "IBM Plex Mono", monospace; letter-spacing: 0.05em;
    }
    .heatmap-toggle.active {
      background: rgba(0,229,209,0.2); border-color: var(--cyan);
      color: var(--cyan);
    }

    /* -- Right sidebar -- */
    .sidebar {
      display: flex; flex-direction: column;
      overflow: hidden;
      background: var(--surface);
    }

    /* -- Stats row -- */
    .stats-row {
      display: grid; grid-template-columns: repeat(2, 1fr);
      gap: 1px;
      border-bottom: 1px solid var(--border);
      background: var(--border);
    }
    .stat-cell {
      background: var(--surface);
      padding: 12px 16px;
    }
    .stat-cell .lbl {
      font-size: 10px; text-transform: uppercase; letter-spacing: 0.1em;
      color: var(--muted); margin-bottom: 4px;
    }
    .stat-cell .val {
      font-size: 22px; font-weight: 600;
      font-family: "IBM Plex Mono", monospace;
    }
    .val.cyan  { color: var(--cyan); }
    .val.amber { color: var(--amber); }
    .val.red   { color: var(--red); }
    .val.green { color: var(--green); }

    /* -- Tabs -- */
    .tabs {
      display: flex; border-bottom: 1px solid var(--border);
    }
    .tab {
      flex: 1; padding: 9px 4px; text-align: center;
      font-size: 11px; font-weight: 600; letter-spacing: 0.08em;
      text-transform: uppercase; color: var(--muted);
      cursor: pointer; border-bottom: 2px solid transparent;
      transition: color 0.15s, border-color 0.15s;
      background: none; border-top: none; border-left: none; border-right: none;
    }
    .tab.active { color: var(--cyan); border-bottom-color: var(--cyan); }
    .tab-panel { display: none; flex: 1; overflow: hidden; flex-direction: column; }
    .tab-panel.active { display: flex; }

    /* -- Chart tab -- */
    .chart-wrap {
      padding: 12px 14px 0;
      flex: 1;
      display: flex; flex-direction: column; gap: 10px;
    }
    .chart-container {
      position: relative; width: 100%; height: 160px;
    }
    .class-list { padding: 0 14px 10px; }
    .class-row {
      display: flex; justify-content: space-between; align-items: center;
      padding: 5px 0;
      border-bottom: 1px solid var(--border);
      font-size: 13px;
    }
    .class-row:last-child { border-bottom: none; }
    .class-bar-wrap {
      flex: 1; margin: 0 10px;
      height: 4px; background: var(--surface2); border-radius: 2px;
      overflow: hidden;
    }
    .class-bar { height: 100%; background: var(--cyan); border-radius: 2px; transition: width 0.4s; }

    /* -- Alerts tab -- */
    .alert-panel {
      flex: 1; overflow-y: auto;
      padding: 10px 14px;
      display: flex; flex-direction: column; gap: 6px;
    }
    .alert-item {
      padding: 8px 10px; border-radius: 6px;
      border-left: 3px solid var(--red);
      background: rgba(255,71,87,0.08);
      display: flex; flex-direction: column; gap: 2px;
    }
    .alert-item.congestion { border-color: var(--amber); background: rgba(245,166,35,0.08); }
    .alert-item.info       { border-color: var(--blue);  background: rgba(61,139,255,0.08); }
    .alert-type {
      font-size: 10px; font-weight: 600; letter-spacing: 0.1em;
      text-transform: uppercase; color: var(--muted);
    }
    .alert-msg  { font-size: 12px; color: var(--text); }
    .alert-time { font-size: 10px; font-family: "IBM Plex Mono", monospace; color: var(--muted); }
    .alert-empty { color: var(--muted); font-size: 13px; margin: auto; text-align: center; padding: 24px 0; }

    /* -- Flow tab -- */
    .flow-panel { flex: 1; overflow-y: auto; padding: 10px 14px; }
    .flow-big {
      display: grid; grid-template-columns: 1fr 1fr;
      gap: 8px; margin-bottom: 12px;
    }
    .flow-card {
      padding: 12px; border-radius: 8px; border: 1px solid var(--border);
      text-align: center;
    }
    .flow-card .fc-lbl { font-size: 10px; text-transform: uppercase; letter-spacing: 0.1em; color: var(--muted); margin-bottom: 6px; }
    .flow-card .fc-val { font-size: 26px; font-weight: 600; font-family: "IBM Plex Mono", monospace; }
    .flow-card.in  .fc-val { color: var(--green); }
    .flow-card.out .fc-val { color: var(--amber); }
    .flow-sub-lbl { font-size: 10px; text-transform: uppercase; letter-spacing: 0.1em; color: var(--muted); margin-bottom: 6px; }
    .flow-detail-row {
      display: flex; justify-content: space-between;
      padding: 5px 0; font-size: 12px; font-family: "IBM Plex Mono", monospace;
      border-bottom: 1px solid var(--border);
    }
    .flow-detail-row:last-child { border-bottom: none; }

    @media (max-width: 900px) {
      .main { grid-template-columns: 1fr; height: auto; }
      .sidebar { height: 500px; }
    }
  </style>
</head>
<body>

<div class="topbar">
  <div class="topbar-left">
    <div class="live-dot"></div>
    <h1>Traffic Agent</h1>
    <span class="tag">Live</span>
  </div>
  <div style="font-size: 12px; color: var(--muted); font-family: 'IBM Plex Mono', monospace;">
    Frame <span id="topFrameId">--</span> &nbsp;|&nbsp; <span id="topFps">--</span> fps
  </div>
</div>

<div class="source-bar">
  <span class="source-label">VIDEO SOURCE</span>
  <input id="sourceInput" type="text" placeholder="0  |  /path/to/file.mp4  |  rtsp://..." />
  <button class="btn btn-primary" onclick="applySource()">Apply</button>
  <button class="btn btn-ghost" onclick="document.getElementById('sourceInput').value=''">Clear</button>
  <span id="sourceStatus"></span>
</div>

<div class="main">
  <div class="video-panel">
    <img id="stream" src="/video" alt="Live stream" />
    <canvas id="heatmapCanvas"></canvas>
    <div class="video-meta">
      FPS: <span id="fpsDisp">--</span>
      &nbsp;|&nbsp; Vehicles: <span id="vehicleDisp">--</span>
      <button class="heatmap-toggle" id="heatmapBtn" onclick="toggleHeatmap()">HEATMAP OFF</button>
    </div>
  </div>

  <div class="sidebar">
    <div class="stats-row">
      <div class="stat-cell">
        <div class="lbl">Total Vehicles</div>
        <div class="val cyan" id="statTotal">--</div>
      </div>
      <div class="stat-cell">
        <div class="lbl">Dominant</div>
        <div class="val amber" id="statDominant">--</div>
      </div>
      <div class="stat-cell">
        <div class="lbl">Alerts</div>
        <div class="val red" id="statAlerts">--</div>
      </div>
      <div class="stat-cell">
        <div class="lbl">Flow</div>
        <div class="val green" id="statFlow">--</div>
      </div>
    </div>

    <div class="tabs">
      <button class="tab active" onclick="switchTab('chart', event)">Chart</button>
      <button class="tab" onclick="switchTab('alerts', event)">Alerts</button>
      <button class="tab" onclick="switchTab('flow', event)">Flow</button>
    </div>

    <div class="tab-panel active" id="tab-chart">
      <div class="chart-wrap">
        <div class="chart-container">
          <canvas id="rollingChart" role="img" aria-label="Rolling vehicle count over last 60 seconds">Vehicle count over time.</canvas>
        </div>
      </div>
      <div class="class-list" id="classList"></div>
    </div>

    <div class="tab-panel" id="tab-alerts">
      <div style="display:flex; justify-content:space-between; align-items:center; padding:8px 14px; border-bottom:1px solid var(--border);">
        <span style="font-size:11px; text-transform:uppercase; letter-spacing:0.1em; color:var(--muted);">History</span>
        <button class="btn btn-ghost" style="padding:3px 8px; font-size:11px;" onclick="clearAlerts()">Clear</button>
      </div>
      <div class="alert-panel" id="alertPanel">
        <div class="alert-empty">No alerts yet</div>
      </div>
    </div>

    <div class="tab-panel" id="tab-flow">
      <div class="flow-panel">
        <div class="flow-big">
          <div class="flow-card in">
            <div class="fc-lbl">IN</div>
            <div class="fc-val" id="flowIn">0</div>
          </div>
          <div class="flow-card out">
            <div class="fc-lbl">OUT</div>
            <div class="fc-val" id="flowOut">0</div>
          </div>
        </div>
        <div class="flow-sub-lbl">By Class</div>
        <div id="flowDetail"></div>
      </div>
    </div>
  </div>
</div>

<script>
// -- State --
const MAX_HISTORY = 60;
const countHistory = [];
const labelHistory = [];
const alertHistory = [];
let heatmapEnabled = false;
let rollingChart = null;
let seenAlertKeys = new Set();

// -- Rolling Chart --
function initChart() {
  const ctx = document.getElementById('rollingChart').getContext('2d');
  rollingChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels: [],
      datasets: [{
        label: 'Vehicles',
        data: [],
        borderColor: '#00e5d1',
        backgroundColor: 'rgba(0,229,209,0.08)',
        borderWidth: 1.5,
        pointRadius: 0,
        fill: true,
        tension: 0.4
      }]
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: { legend: { display: false } },
      scales: {
        x: {
          ticks: { color: '#6b7899', font: { family: 'IBM Plex Mono', size: 10 }, maxTicksLimit: 6, autoSkip: true },
          grid: { color: 'rgba(255,255,255,0.04)' },
          border: { color: 'rgba(255,255,255,0.07)' }
        },
        y: {
          min: 0,
          ticks: { color: '#6b7899', font: { family: 'IBM Plex Mono', size: 10 }, stepSize: 1 },
          grid: { color: 'rgba(255,255,255,0.04)' },
          border: { color: 'rgba(255,255,255,0.07)' }
        }
      }
    }
  });
}

function pushChartPoint(count) {
  const now = new Date();
  const label = now.getHours().toString().padStart(2,'0') + ':' +
                now.getMinutes().toString().padStart(2,'0') + ':' +
                now.getSeconds().toString().padStart(2,'0');
  countHistory.push(count);
  labelHistory.push(label);
  if (countHistory.length > MAX_HISTORY) {
    countHistory.shift();
    labelHistory.shift();
  }
  rollingChart.data.labels = labelHistory;
  rollingChart.data.datasets[0].data = countHistory;
  rollingChart.update('none');
}

// -- Class breakdown bars --
function renderClassList(classCounts) {
  const entries = Object.entries(classCounts || {});
  if (!entries.length) { document.getElementById('classList').innerHTML = ''; return; }
  const total = entries.reduce((s, [, v]) => s + v, 0) || 1;
  entries.sort((a, b) => b[1] - a[1]);
  document.getElementById('classList').innerHTML = entries.map(([cls, cnt]) => `
    <div class="class-row">
      <span style="color:var(--muted);font-size:12px;min-width:60px">${cls}</span>
      <div class="class-bar-wrap"><div class="class-bar" style="width:${Math.round(cnt/total*100)}%"></div></div>
      <span class="mono" style="font-size:12px;min-width:20px;text-align:right">${cnt}</span>
    </div>`).join('');
}

// -- Alert history --
function pushAlerts(alerts) {
  let added = false;
  (alerts || []).forEach(a => {
    const key = (a.type || '') + '|' + (a.message || '');
    if (seenAlertKeys.has(key)) return;
    seenAlertKeys.add(key);
    const ts = new Date().toLocaleTimeString();
    alertHistory.unshift({ type: a.type || 'ALERT', message: a.message || '', time: ts });
    if (alertHistory.length > 200) alertHistory.pop();
    added = true;
  });
  if (added) renderAlerts();
}

function renderAlerts() {
  const panel = document.getElementById('alertPanel');
  if (!alertHistory.length) {
    panel.innerHTML = '<div class="alert-empty">No alerts yet</div>';
    return;
  }
  panel.innerHTML = alertHistory.map(a => {
    const cls = /congestion/i.test(a.type) ? 'congestion' : /info/i.test(a.type) ? 'info' : '';
    return `<div class="alert-item ${cls}">
      <span class="alert-type">${a.type}</span>
      <span class="alert-msg">${a.message}</span>
      <span class="alert-time">${a.time}</span>
    </div>`;
  }).join('');
}

function clearAlerts() {
  alertHistory.length = 0;
  seenAlertKeys.clear();
  renderAlerts();
}

// -- Heatmap overlay --
function toggleHeatmap() {
  heatmapEnabled = !heatmapEnabled;
  const btn = document.getElementById('heatmapBtn');
  const canvas = document.getElementById('heatmapCanvas');
  if (heatmapEnabled) {
    btn.textContent = 'HEATMAP ON';
    btn.classList.add('active');
    canvas.style.display = 'block';
  } else {
    btn.textContent = 'HEATMAP OFF';
    btn.classList.remove('active');
    canvas.style.display = 'none';
    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }
}

function updateHeatmap(classCounts, totalCount) {
  if (!heatmapEnabled) return;
  const canvas = document.getElementById('heatmapCanvas');
  const video  = document.getElementById('stream');
  canvas.width  = video.clientWidth;
  canvas.height = video.clientHeight;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!totalCount) return;

  const entries = Object.entries(classCounts || {});
  if (!entries.length) return;

  const seed = (s) => { let x = Math.sin(s) * 43758.5453; return x - Math.floor(x); };
  entries.forEach(([cls, cnt], i) => {
    if (!cnt) return;
    const cx = canvas.width  * (0.2 + seed(i * 3 + 1) * 0.6);
    const cy = canvas.height * (0.2 + seed(i * 3 + 2) * 0.6);
    const r  = Math.min(canvas.width, canvas.height) * (0.06 + seed(i * 3 + 3) * 0.12) * Math.sqrt(cnt);
    const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, r);
    grad.addColorStop(0,   'rgba(255,80,60,0.55)');
    grad.addColorStop(0.4, 'rgba(255,180,0,0.3)');
    grad.addColorStop(1,   'rgba(0,229,209,0)');
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fillStyle = grad;
    ctx.fill();
  });
}

// -- Flow tab --
function renderFlow(inCounts, outCounts) {
  const totalIn  = Object.values(inCounts  || {}).reduce((a,b)=>a+b,0);
  const totalOut = Object.values(outCounts || {}).reduce((a,b)=>a+b,0);
  document.getElementById('flowIn').textContent  = totalIn;
  document.getElementById('flowOut').textContent = totalOut;

  const allKeys = new Set([...Object.keys(inCounts||{}), ...Object.keys(outCounts||{})]);
  const rows = [...allKeys].map(k => `
    <div class="flow-detail-row">
      <span style="color:var(--muted)">${k}</span>
      <span><span style="color:var(--green)">+${inCounts[k]||0}</span> &nbsp;/&nbsp; <span style="color:var(--amber)">-${outCounts[k]||0}</span></span>
    </div>`).join('');
  document.getElementById('flowDetail').innerHTML = rows || '<div style="color:var(--muted);font-size:12px;padding:8px 0">No data yet</div>';
}

// -- Video source switcher --
async function applySource() {
  const val = document.getElementById('sourceInput').value.trim();
  if (!val) return;
  const status = document.getElementById('sourceStatus');
  status.textContent = 'Applying...';
  status.className = '';
  try {
    const res = await fetch('/config/source', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source: val })
    });
    const data = await res.json();
    if (data.ok) {
      status.textContent = 'OK switched';
      status.className = 'status-ok';
      const img = document.getElementById('stream');
      img.src = '/video?' + Date.now();
    } else {
      status.textContent = 'Error: ' + (data.error || 'Failed');
      status.className = 'status-err';
    }
  } catch(e) {
    status.textContent = 'Error: network';
    status.className = 'status-err';
  }
}

// -- Tabs --
function switchTab(name, evt) {
  document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
  document.querySelectorAll('.tab-panel').forEach(p => p.classList.remove('active'));
  if (evt && evt.currentTarget) {
    evt.currentTarget.classList.add('active');
  }
  document.getElementById('tab-' + name).classList.add('active');
}

// -- Metrics poll --
async function refreshMetrics() {
  try {
    const res  = await fetch('/metrics');
    const data = await res.json();

    const total   = data.total_count  ?? 0;
    const fps     = data.fps          ?? '--';
    const frameId = data.frame_id     ?? '--';
    const dom     = data.dominant_class ?? '--';
    const alerts  = data.alerts ?? [];
    const inC     = data.in_counts  || {};
    const outC    = data.out_counts || {};
    const totalIn  = Object.values(inC).reduce((a,b)=>a+b,0);
    const totalOut = Object.values(outC).reduce((a,b)=>a+b,0);

    document.getElementById('topFrameId').textContent = frameId;
    document.getElementById('topFps').textContent = fps;

    document.getElementById('fpsDisp').textContent     = fps;
    document.getElementById('vehicleDisp').textContent = total;

    document.getElementById('statTotal').textContent    = total;
    document.getElementById('statDominant').textContent = dom;
    document.getElementById('statAlerts').textContent   = alerts.length || 0;
    document.getElementById('statFlow').textContent     = totalIn + ' in / ' + totalOut + ' out';

    pushChartPoint(total);
    renderClassList(data.class_counts || {});
    pushAlerts(alerts);
    renderFlow(inC, outC);
    updateHeatmap(data.class_counts || {}, total);

    if (data.error) console.warn('Server error:', data.error);
  } catch(e) {
    console.error('Metrics fetch failed', e);
  }
}

// -- Init --
initChart();
refreshMetrics();
setInterval(refreshMetrics, 1000);
</script>
</body>
</html>
"""


class StreamState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.latest_frame: Optional[bytes] = None
        self.latest_metrics: Dict[str, object] = {}
        self.last_error: Optional[str] = None


class VideoStreamWorker(threading.Thread):
    def __init__(
        self,
        source: Union[int, str],
        agent: TrafficAgent,
        state: StreamState,
        frame_stride: int,
        max_width: int,
        log_events: bool,
        loop_video: bool,
    ) -> None:
        super().__init__(daemon=True)
        self.source = source
        self.agent = agent
        self.state = state
        self.frame_stride = max(1, frame_stride)
        self.max_width = max_width
        self.log_events = log_events
        self.loop_video = loop_video
        self.running = True
        self._last_metrics: Dict[str, object] = {}

    def stop(self) -> None:
        self.running = False

    def _is_file_source(self) -> bool:
        return isinstance(self.source, str) and os.path.exists(self.source)

    def _resize(self, frame: cv2.UMat) -> cv2.UMat:
        if self.max_width <= 0:
            return frame
        height, width = frame.shape[:2]
        if width <= self.max_width:
            return frame
        scale = self.max_width / float(width)
        return cv2.resize(frame, (self.max_width, int(height * scale)))

    def _build_metrics(self, decision: Dict[str, object], fps: float, frame_id: int) -> Dict[str, object]:
        return {
            "frame_id": frame_id,
            "fps": round(fps, 2),
            "total_count": decision.get("total_count", 0),
            "dominant_class": decision.get("dominant_class"),
            "class_counts": decision.get("class_counts", {}),
            "alerts": decision.get("alerts", []),
            "in_counts": dict(self.agent.tracker.counts_in),
            "out_counts": dict(self.agent.tracker.counts_out),
        }

    def run(self) -> None:
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            with self.state.lock:
                self.state.last_error = f"Unable to open video source: {self.source}"
            return

        frame_id = 0
        fps_window = deque(maxlen=20)

        while self.running:
            ret, frame = cap.read()
            if not ret:
                if self.loop_video and self._is_file_source():
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                time.sleep(0.05)
                continue

            frame = self._resize(frame)
            now = time.perf_counter()
            fps_window.append(now)
            fps = 0.0
            if len(fps_window) > 1:
                fps = (len(fps_window) - 1) / max(fps_window[-1] - fps_window[0], 1e-6)

            annotated = frame
            metrics = dict(self._last_metrics)

            if frame_id % self.frame_stride == 0:
                result = self.agent.process_frame(frame, frame_id, now, log_events=self.log_events)
                annotated = result["annotated"]
                metrics = self._build_metrics(result["decision"], fps, frame_id)
                self._last_metrics = metrics
            else:
                if metrics:
                    metrics["fps"] = round(fps, 2)
                    metrics["frame_id"] = frame_id

            ok, encoded = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            if ok:
                with self.state.lock:
                    self.state.latest_frame = encoded.tobytes()
                    self.state.latest_metrics = metrics

            frame_id += 1

        cap.release()


def _parse_source(raw: str) -> Union[int, str]:
    try:
        return int(raw)
    except ValueError:
        return raw


def _build_agent() -> TrafficAgent:
    model_path = os.getenv("MODEL_PATH", "yolov8n.pt")
    device = os.getenv("DEVICE", "cpu")
    conf = float(os.getenv("DETECT_CONF", "0.25"))

    detector = TrafficDetector(model_path=model_path, device=device, conf=conf)
    tracker = TrafficTracker(class_name_lookup=detector.class_names)

    return TrafficAgent(
        detector=detector,
        tracker=tracker,
        output_dir=os.getenv("OUTPUT_DIR", "outputs"),
        congestion_threshold=int(os.getenv("CONGESTION_THRESHOLD", "15")),
        congestion_frames=int(os.getenv("CONGESTION_FRAMES", "5")),
        stop_frames=int(os.getenv("STOP_FRAMES", "10")),
        stop_movement_px=float(os.getenv("STOP_MOVEMENT_PX", "2.0")),
        frame_stride=int(os.getenv("FRAME_STRIDE", "1")),
    )


state = StreamState()
app = FastAPI(title="Traffic Monitoring - Live")
worker: Optional[VideoStreamWorker] = None


def _launch_worker(source: Union[int, str]) -> None:
    global worker
    if worker and worker.is_alive():
        worker.stop()
        worker.join(timeout=3)

    with state.lock:
        state.last_error = None
        state.latest_frame = None
        state.latest_metrics = {}

    agent = _build_agent()
    worker = VideoStreamWorker(
        source=source,
        agent=agent,
        state=state,
        frame_stride=int(os.getenv("FRAME_STRIDE", "1")),
        max_width=int(os.getenv("MAX_WIDTH", "960")),
        log_events=os.getenv("LOG_EVENTS", "1") == "1",
        loop_video=os.getenv("LOOP_VIDEO", "0") == "1",
    )
    worker.start()


@app.on_event("startup")
def _start_worker() -> None:
    _launch_worker(_parse_source(os.getenv("VIDEO_SOURCE", "0")))


@app.on_event("shutdown")
def _stop_worker() -> None:
    if worker:
        worker.stop()


@app.get("/")
def index() -> HTMLResponse:
    return HTMLResponse(INDEX_HTML)


@app.get("/metrics")
def metrics() -> JSONResponse:
    with state.lock:
        payload = dict(state.latest_metrics)
        if state.last_error:
            payload["error"] = state.last_error
    return JSONResponse(payload)


class SourceConfig(BaseModel):
    source: str


@app.post("/config/source")
def set_source(cfg: SourceConfig) -> JSONResponse:
    try:
        parsed = _parse_source(cfg.source.strip())
        _launch_worker(parsed)
        return JSONResponse({"ok": True, "source": str(parsed)})
    except Exception as exc:
        return JSONResponse({"ok": False, "error": str(exc)}, status_code=400)


def _frame_stream():
    while True:
        with state.lock:
            frame = state.latest_frame
        if frame is None:
            time.sleep(0.05)
            continue
        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )
        time.sleep(0.03)


@app.get("/video")
def video() -> StreamingResponse:
    return StreamingResponse(
        _frame_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
