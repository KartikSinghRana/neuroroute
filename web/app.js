/* NeuroRoute UI — no build step. Streams trace events over SSE (fetch + ReadableStream). */
"use strict";

const STAGES = ["Input", "Complexity Estimator", "Model/Tool Graph Generation", "Execution",
  "Confidence Check", "Escalation/Termination"];
const CONFIGS = ["A_nano", "B_small", "C_small_calc", "D_small_rag", "E_medium", "F_medium_rag", "G_medium_think"];
const CSS = getComputedStyle(document.documentElement);
const css = (v) => CSS.getPropertyValue(v).trim();
const SERIES = ["--s1", "--s2", "--s3", "--s4", "--s5", "--s6", "--s7", "--s8"].map(css);
const CFG_COLOR = Object.fromEntries(CONFIGS.map((c, i) => [c, SERIES[i]]));
const INK = css("--ink"), INK2 = css("--ink-2"), GRID = css("--grid"), AXIS = css("--axis");
const $ = (id) => document.getElementById(id);
const fmt = (v, d = 0) => (v === null || v === undefined || Number.isNaN(v)) ? "N/A" : Number(v).toLocaleString(undefined, { maximumFractionDigits: d, minimumFractionDigits: d });
const fmtMs = (ms) => ms == null ? "N/A" : (ms >= 1000 ? `${fmt(ms / 1000, 2)} s` : `${fmt(ms, 0)} ms`);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

Chart.defaults.color = INK2;
Chart.defaults.borderColor = GRID;
Chart.defaults.font.family = 'system-ui, -apple-system, "Segoe UI", sans-serif';

/* ---------------- tabs ---------------- */
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  document.querySelectorAll(".tabpanel").forEach((p) => p.classList.toggle("hidden", p.id !== `tab-${b.dataset.tab}`));
  if (b.dataset.tab === "benchmarks") loadBenchmarks();
  if (b.dataset.tab === "system") loadSystem();
  if (b.dataset.tab === "playground" && cy) cy.resize();
}));

/* ---------------- stepper ---------------- */
function buildStepper() {
  $("stepper").innerHTML = STAGES.map((s, i) =>
    `<div class="step" id="st${i}"><div class="n">${i + 1}</div><div class="name">${s}</div><div class="info" id="sti${i}"></div></div>`).join("");
}
function stepState(stage, cls, info) {
  const i = STAGES.indexOf(stage);
  if (i < 0) return;
  const el = $(`st${i}`);
  if (cls === "active") {
    for (let j = 0; j < STAGES.length; j++) $(`st${j}`).classList.remove("active");
  }
  el.classList.remove("active", "done", "esc", "err");
  if (cls) el.classList.add(cls);
  if (info !== undefined) $(`sti${i}`).textContent = info;
}

/* ---------------- graph (Cytoscape) ---------------- */
let cy = null;
function nodeLabel(n) {
  const p = n.params || {};
  switch (n.type) {
    case "input": return `Input\n${(p.modalities || []).join(" + ")}`;
    case "asr": return `ASR\nwhisper-${p.model} (CPU)`;
    case "retrieve": return `Retrieve\nk=${p.k} · cosine`;
    case "llm": return `LLM ${p.model}\n${p.tag}${p.think ? " · think" : ""}${p.prompt === "expr" ? " · EXPR" : ""}${p.image ? " · vision" : ""}`;
    case "calculator": return "Calculator\nAST whitelist";
    case "output": return "Answer";
    default: return n.id;
  }
}
function initGraph() {
  if (cy) cy.destroy();
  cy = cytoscape({
    container: $("cy"), userZoomingEnabled: true, boxSelectionEnabled: false, autoungrabify: true,
    style: [
      { selector: "node", style: { shape: "round-rectangle", width: 132, height: 46, "background-color": "#222",
          "border-width": 1.5, "border-color": AXIS, label: "data(label)", color: INK, "font-size": 10,
          "text-wrap": "wrap", "text-valign": "center", "text-halign": "center" } },
      { selector: "node[color]", style: { "border-color": "data(color)" } },
      { selector: "node.running", style: { "border-width": 3, "background-color": "#1c2a3a" } },
      { selector: "node.done", style: { "background-color": "#14261a" } },
      { selector: "node.error", style: { "border-color": css("--crit"), "background-color": "#2a1515" } },
      { selector: "node.final", style: { "border-color": css("--good"), "border-width": 3 } },
      { selector: "edge", style: { width: 2, "line-color": AXIS, "target-arrow-color": AXIS,
          "target-arrow-shape": "triangle", "curve-style": "bezier" } },
      { selector: "edge.verify", style: { "line-style": "dotted", "line-color": css("--s5"), "target-arrow-color": css("--s5") } },
      { selector: "edge.escalate", style: { "line-style": "dashed", "line-color": css("--s8"),
          "target-arrow-color": css("--s8"), label: "escalate", "font-size": 9, color: css("--s8"),
          "text-background-color": "#0b0b0b", "text-background-opacity": 1 } },
    ],
    elements: [],
  });
}
const rowCount = {};
function addGraph(graph, step) {
  rowCount[step] = rowCount[step] || 0;
  for (const n of graph.nodes) {
    if (cy.getElementById(n.id).length) continue;
    const col = rowCount[step]++;
    const color = n.type === "llm" || n.type === "calculator" || n.type === "retrieve" ? CFG_COLOR[n.config] : undefined;
    cy.add({ group: "nodes", data: { id: n.id, label: nodeLabel(n), color },
      position: { x: 80 + (col + step) * 150, y: 50 + step * 85 } });
  }
  for (const e of graph.edges) {
    const id = `${e[0]}->${e[1]}`;
    if (cy.getElementById(id).length || !cy.getElementById(e[0]).length || !cy.getElementById(e[1]).length) continue;
    cy.add({ group: "edges", data: { id, source: e[0], target: e[1] }, classes: e[2] === "escalate" ? "escalate" : "" });
  }
  cy.fit(undefined, 18);
}
function markNode(id, cls) {
  const n = cy && cy.getElementById(id);
  if (!n || !n.length) return;
  n.removeClass("running done error");
  n.addClass(cls);
}

/* ---------------- estimator chart ---------------- */
let pChart = null;
const tauLine = {
  id: "tauLine",
  afterDatasetsDraw(chart, _a, opts) {
    if (opts.value == null) return;
    const { ctx, chartArea: a, scales: { x } } = chart;
    const px = x.getPixelForValue(opts.value);
    ctx.save(); ctx.strokeStyle = INK; ctx.lineWidth = 1.5; ctx.setLineDash([4, 3]);
    ctx.beginPath(); ctx.moveTo(px, a.top); ctx.lineTo(px, a.bottom); ctx.stroke();
    ctx.setLineDash([]); ctx.fillStyle = INK; ctx.font = "11px system-ui"; ctx.fillText(`τ_route ${opts.value.toFixed(2)}`, Math.min(px + 4, a.right - 70), a.top + 10);
    ctx.restore();
  },
};
function drawP(p, tau, chosen) {
  const data = CONFIGS.map((c) => p[c] ?? 0);
  const colors = CONFIGS.map((c) => c === chosen ? CFG_COLOR[c] : CFG_COLOR[c] + "66");
  if (pChart) pChart.destroy();
  pChart = new Chart($("pChart"), {
    type: "bar",
    data: { labels: CONFIGS, datasets: [{ data, backgroundColor: colors, borderRadius: 4, borderSkipped: "start", barThickness: 14 }] },
    options: {
      indexAxis: "y", maintainAspectRatio: false, animation: { duration: 300 },
      scales: { x: { min: 0, max: 1, grid: { color: GRID } }, y: { grid: { display: false }, ticks: { font: { size: 11 } } } },
      plugins: { legend: { display: false }, tauLine: { value: tau },
        tooltip: { callbacks: { label: (c) => `P(correct) = ${c.parsed.x.toFixed(3)}` } } },
    },
    plugins: [tauLine],
  });
}

/* ---------------- run state ---------------- */
let policy = "balanced";
let media = { image: null, audio: null, sampleImage: null, sampleAudio: null };
let run = null;

function resetRun() {
  buildStepper();
  initGraph();
  for (const k in rowCount) delete rowCount[k];
  $("answer").textContent = ""; $("answer").classList.remove("muted");
  $("thinking").textContent = ""; $("thinkCount").textContent = "0"; $("thinkWrap").classList.add("hidden");
  $("answeredBy").classList.add("hidden");
  $("confRows").innerHTML = '<span class="muted small">Waiting for execution…</span>';
  ["kLat", "kTok", "kEn", "kFl"].forEach((k) => ($(k).textContent = "—"));
  $("savings").innerHTML = ""; $("cxScore").textContent = "—"; $("cxBar").style.width = "0";
  $("compareBox").classList.add("hidden"); $("compareBox").innerHTML = "";
  if (pChart) { pChart.destroy(); pChart = null; }
  run = { conf: [], finals: {}, thinkChars: 0, lane: "adaptive", t0: performance.now() };
}

function setStatus(msg, err = false) { $("status").textContent = msg; $("status").classList.toggle("err", err); }

function renderConf() {
  if (!run.conf.length) return;
  $("confRows").innerHTML = run.conf.map((c) => {
    const ok = c.q >= c.tau;
    return `<div class="conf-row"><div class="conf-top"><span><span class="swatch" style="background:${CFG_COLOR[c.config]}"></span>${esc(c.config)}</span>
      <span>q = <b>${c.q.toFixed(2)}</b> <span class="verdict ${ok ? "ok" : "up"}">${ok ? "accept" : "below τ_accept"}</span></span></div>
      <div class="gauge"><div class="fill" style="width:${(100 * c.q).toFixed(1)}%;background:${ok ? css("--good") : css("--s8")}"></div>
      <div class="tau" style="left:${(100 * c.tau).toFixed(1)}%" title="τ_accept = ${c.tau.toFixed(2)}"></div></div>
      ${c.pYes != null ? `<div class="small" style="margin-top:4px">borderline → verifier (9b) P(yes) = <b>${c.pYes.toFixed(2)}</b> → ${c.pYes >= 0.5 ? "accepted" : "rejected, escalate"}</div>` : ""}</div>`;
  }).join("") + `<div class="hint">bar = calibrated P(correct) from answer-token logprobs · marker = τ_accept</div>`;
}

function handleEvent(ev) {
  const d = ev.data || {};
  const lane = ev.lane || "adaptive";
  if (ev.stage === "error") { setStatus(`Error: ${d.error}`, true); STAGES.forEach((s, i) => $(`st${i}`).classList.contains("active") && stepState(s, "err")); return; }
  if (ev.stage === "accepted") { setStatus("Routing…"); return; }
  if (ev.stage === "done") return;
  if (lane === "fixed") { handleFixed(ev); return; }
  switch (ev.stage) {
    case "Input":
      if (d.status === "start") stepState("Input", "active", d.modalities.join(" + "));
      else {
        stepState("Input", "done", d.transcript ? `ASR: "${d.transcript.slice(0, 40)}"` : `${d.modalities.join(" + ")}${d.is_mcq ? " · MCQ" : ""}`);
        if (d.transcript) $("qtext").value = d.text;
      }
      break;
    case "Complexity Estimator": {
      stepState("Complexity Estimator", "done", `complexity ${d.complexity.toFixed(2)} · ${fmt(d.ms, 0)} ms`);
      $("cxScore").textContent = d.complexity.toFixed(2);
      $("cxBar").style.width = `${(100 * d.complexity).toFixed(1)}%`;
      run.p = d.p; run.tauRoute = d.tau_route;
      drawP(d.p, d.tau_route, null);
      break;
    }
    case "Model/Tool Graph Generation":
      stepState("Model/Tool Graph Generation", "done", `→ ${d.config}`);
      addGraph(d.graph, 0);
      markNode("input", "done"); markNode("asr", "done");
      if (run.p) drawP(run.p, run.tauRoute, d.config);
      $("graphHint").textContent = d.reason;
      break;
    case "Execution":
      if (d.token !== undefined) {
        if (d.kind === "thinking") {
          run.thinkChars += d.token.length; $("thinkWrap").classList.remove("hidden");
          $("thinking").textContent += d.token; $("thinkCount").textContent = run.thinkChars;
        } else { $("answer").textContent += d.token; $("answer").scrollTop = 1e9; }
        return;
      }
      if (d.status === "start" && !d.node) {
        stepState("Execution", "active", `running ${d.config}`);
        if (d.step > 0) { $("answer").textContent += `\n\n── escalated to ${d.config} ──\n`; }
      } else if (d.node) {
        markNode(d.node, d.status === "start" ? "running" : d.status === "error" ? "error" : "done");
        if (d.node.startsWith("llm") && d.status === "done") stepState("Execution", "done", `${d.config}: ${fmtMs(d.ms)}`);
      } else if (d.status === "done") {
        stepState("Execution", "done", `${d.config}: ${fmtMs(d.latency_ms)}`);
      }
      break;
    case "Confidence Check":
      if (d.verifier === "start") {
        const src = cy.getElementById(d.from);
        const pos = src.length ? src.position() : { x: 0, y: 0 };
        cy.add({ group: "nodes", data: { id: d.node, label: "Verifier\nqwen3.5:9b · P(yes)", color: CFG_COLOR.E_medium }, position: { x: pos.x, y: pos.y + 70 } });
        if (src.length) cy.add({ group: "edges", data: { id: `${d.from}->${d.node}`, source: d.from, target: d.node }, classes: "verify" });
        markNode(d.node, "running"); cy.fit(undefined, 18);
        stepState("Confidence Check", "active", "borderline → verifier");
        return;
      }
      if (d.verifier === "done") {
        markNode(d.node, "done");
        const last = run.conf[run.conf.length - 1];
        if (last) { last.pYes = d.p_yes; renderConf(); }
        stepState("Confidence Check", "done", `verifier P(yes)=${d.p_yes.toFixed(2)}`);
        return;
      }
      run.conf.push({ config: d.config, q: d.q, tau: d.tau_accept });
      stepState("Confidence Check", "done", `q=${d.q.toFixed(2)} vs τ=${d.tau_accept.toFixed(2)}`);
      renderConf();
      break;
    case "Escalation/Termination":
      if (d.decision === "escalate") {
        stepState("Escalation/Termination", "esc", `escalate ${d.from} → ${d.to}`);
        addGraph({ nodes: d.subgraph.nodes, edges: [...d.subgraph.edges, [...d.link, "escalate"]] }, run.conf.length);
        stepState("Execution", "active", `running ${d.to}`);
      } else stepState("Escalation/Termination", "done", `terminate · ${d.reason}`);
      break;
    case "final": showFinal(d); break;
  }
}

function showFinal(f) {
  run.finals.adaptive = f;
  const last = cy.nodes().filter((n) => !cy.edges(`[source = "${n.id()}"]`).length);
  const outId = "output";
  if (!cy.getElementById(outId).length) {
    const src = f.graph.nodes.filter((n) => n.config === f.answered_by).slice(-1)[0];
    const pos = src ? cy.getElementById(src.id).position() : { x: 0, y: 0 };
    cy.add({ group: "nodes", data: { id: outId, label: "Answer" }, position: { x: pos.x + 150, y: pos.y } });
    if (src) cy.add({ group: "edges", data: { id: "final-edge", source: src.id, target: outId } });
    cy.getElementById(outId).addClass("final");
    cy.fit(undefined, 18);
  }
  void last;
  const ab = $("answeredBy");
  ab.textContent = `answered by ${f.answered_by}`; ab.style.borderColor = CFG_COLOR[f.answered_by]; ab.classList.remove("hidden");
  $("answer").insertAdjacentHTML("beforeend", `<div class="final-line">Final answer: ${esc(f.answer ?? "(no parseable answer)")}</div>`);
  const c = f.cost;
  $("kLat").textContent = fmtMs(c.latency_ms);
  $("kTok").textContent = fmt(c.output_tokens);
  $("kEn").textContent = c.energy_j == null ? "N/A" : `${fmt(c.energy_j, 0)} J`;
  $("kFl").textContent = fmt(c.gflops, 0);
  const s = f.savings_vs_fixed;
  if (s) {
    const sign = (v) => (v >= 0 ? "−" : "+") + fmt(Math.abs(v), 0) + "%";
    $("savings").innerHTML = `vs fixed <b>${esc(f.fixed_ref.config)}</b>: <span class="big" style="color:${s.latency_pct >= 0 ? css("--good") : css("--s8")}">${sign(s.latency_pct)}</span> latency` +
      (s.energy_pct != null ? ` · ${sign(s.energy_pct)} energy` : "") + (s.gflops_pct != null ? ` · ${sign(s.gflops_pct)} GFLOPs` : "") +
      `<div class="hint">reference = cost model at this prompt size with ${esc(f.fixed_ref.config)}'s mean output length (${fmtMs(f.fixed_ref.latency_ms)}). Use Compare mode for a measured side-by-side.</div>`;
  }
  setStatus(`Done in ${fmtMs(c.wall_ms)} wall · path ${f.path.join(" → ")}`);
  renderCompare();
}

function handleFixed(ev) {
  const d = ev.data || {};
  if (ev.stage === "Execution" && d.status === "start" && !d.node) setStatus(`Compare: running fixed ${d.config}…`);
  if (ev.stage === "final") { run.finals.fixed = d; renderCompare(); }
}

function renderCompare() {
  const a = run.finals.adaptive, b = run.finals.fixed;
  if (!a || !b) return;
  const row = (k, f) => `<tr><td>${k}</td><td class="num">${f(a)}</td><td class="num">${f(b)}</td></tr>`;
  $("compareBox").innerHTML = `<div class="card-h">Measured side-by-side</div><div class="table-wrap"><table>
    <tr><th></th><th class="num">NeuroRoute (${esc(a.path.join(" → "))})</th><th class="num">fixed ${esc(b.answered_by)}</th></tr>
    ${row("answer", (x) => esc(x.answer ?? "—"))}
    ${row("latency", (x) => fmtMs(x.cost.latency_ms))}
    ${row("GPU energy", (x) => x.cost.energy_j == null ? "N/A" : fmt(x.cost.energy_j, 0) + " J")}
    ${row("output tokens", (x) => fmt(x.cost.output_tokens))}
    ${row("GFLOPs", (x) => fmt(x.cost.gflops, 0))}
    ${row("confidence q", (x) => x.q.toFixed(2))}</table></div>
    <div class="savings">NeuroRoute used <span class="big">${fmt(100 * a.cost.latency_ms / b.cost.latency_ms, 0)}%</span> of the fixed pipeline's latency${a.cost.energy_j && b.cost.energy_j ? ` and ${fmt(100 * a.cost.energy_j / b.cost.energy_j, 0)}% of its energy` : ""}.</div>`;
  $("compareBox").classList.remove("hidden");
  setStatus("Compare finished.");
}

async function submit() {
  const text = $("qtext").value.trim();
  if (!text && !media.audio && !media.sampleAudio) { setStatus("Type a question or add audio.", true); return; }
  resetRun();
  const fd = new FormData();
  fd.append("text", text);
  fd.append("mode", $("mode").value);
  fd.append("policy", policy);
  fd.append("compare_to", $("compareTo").value);
  if (media.image) fd.append("image", media.image, media.image.name || "image.png");
  if (media.audio) fd.append("audio", media.audio, media.audio.name || "audio.webm");
  if (media.sampleImage) fd.append("sample_image", media.sampleImage);
  if (media.sampleAudio) fd.append("sample_audio", media.sampleAudio);
  $("runBtn").disabled = true;
  setStatus("Connecting…");
  const ctrl = new AbortController();
  const timer = setTimeout(() => ctrl.abort(), 300000);
  let gotDone = false;
  try {
    const resp = await fetch("/api/route", { method: "POST", body: fd, signal: ctrl.signal });
    if (!resp.ok) { const t = await resp.text(); throw new Error(`${resp.status}: ${t.slice(0, 200)}`); }
    const reader = resp.body.getReader();
    const dec = new TextDecoder();
    let buf = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let i;
      while ((i = buf.indexOf("\n\n")) >= 0) {
        const chunk = buf.slice(0, i); buf = buf.slice(i + 2);
        const line = chunk.split("\n").find((l) => l.startsWith("data: "));
        if (!line) continue;
        const ev = JSON.parse(line.slice(6));
        if (ev.stage === "done") gotDone = true;
        handleEvent(ev);
      }
    }
    if (!gotDone) setStatus("Stream ended unexpectedly — is the server still running?", true);
  } catch (e) {
    setStatus(e.name === "AbortError" ? "Timed out after 300 s." : `Request failed: ${e.message}`, true);
  } finally {
    clearTimeout(timer);
    $("runBtn").disabled = false;
  }
}

/* ---------------- inputs ---------------- */
function showMedia() {
  const p = $("mediaPreview"); p.innerHTML = "";
  const img = media.image ? URL.createObjectURL(media.image) : media.sampleImage ? `/samples/${media.sampleImage}` : null;
  const aud = media.audio ? URL.createObjectURL(media.audio) : media.sampleAudio ? `/samples/${media.sampleAudio}` : null;
  if (img) p.insertAdjacentHTML("beforeend", `<img src="${img}" alt="attached image">`);
  if (aud) p.insertAdjacentHTML("beforeend", `<audio controls src="${aud}"></audio>`);
}
$("qimage").addEventListener("change", (e) => { media.image = e.target.files[0] || null; media.sampleImage = null; showMedia(); });
$("qaudio").addEventListener("change", (e) => { media.audio = e.target.files[0] || null; media.sampleAudio = null; showMedia(); });
$("clearMedia").addEventListener("click", () => { media = { image: null, audio: null, sampleImage: null, sampleAudio: null }; $("qimage").value = ""; $("qaudio").value = ""; showMedia(); });
let recorder = null;
$("micBtn").addEventListener("click", async () => {
  if (recorder && recorder.state === "recording") { recorder.stop(); return; }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const chunks = [];
    recorder = new MediaRecorder(stream);
    recorder.ondataavailable = (e) => chunks.push(e.data);
    recorder.onstop = () => {
      stream.getTracks().forEach((t) => t.stop());
      media.audio = new File(chunks, "recording.webm", { type: "audio/webm" }); media.sampleAudio = null;
      $("micBtn").textContent = "Record"; $("micBtn").classList.remove("rec"); showMedia();
    };
    recorder.start(); $("micBtn").textContent = "Stop"; $("micBtn").classList.add("rec");
  } catch (e) { setStatus(`Microphone unavailable: ${e.message}`, true); }
});
$("policy").addEventListener("click", (e) => {
  const b = e.target.closest("button"); if (!b) return;
  policy = b.dataset.v;
  $("policy").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
});
$("mode").addEventListener("change", () => { $("cmpWrap").style.visibility = $("mode").value === "compare" ? "visible" : "hidden"; });
$("runBtn").addEventListener("click", submit);
$("qtext").addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) submit(); });

async function loadPresets() {
  try {
    const ps = await (await fetch("/presets.json")).json();
    $("presets").innerHTML = ps.map((p, i) => `<button class="preset" data-i="${i}"><span class="k">${i + 1} · ${esc(p.expect)}</span>${esc(p.label)}</button>`).join("");
    $("presets").addEventListener("click", (e) => {
      const b = e.target.closest(".preset"); if (!b) return;
      const p = ps[+b.dataset.i];
      $("qtext").value = p.text || "";
      media = { image: null, audio: null, sampleImage: p.sample_image || null, sampleAudio: p.sample_audio || null };
      policy = p.policy || "balanced";
      $("policy").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x.dataset.v === policy));
      $("mode").value = "adaptive"; $("cmpWrap").style.visibility = "hidden";
      showMedia(); submit();
    });
  } catch { $("presets").innerHTML = '<span class="muted small">presets unavailable</span>'; }
}

/* ---------------- benchmarks ---------------- */
let paretoChart = null;
function tableHTML(rows, cols, hl) {
  if (!rows || !rows.length) return '<span class="muted small">no data</span>';
  return `<div class="table-wrap"><table><tr>${cols.map((c) => `<th class="${c.num ? "num" : ""}">${c.h}</th>`).join("")}</tr>` +
    rows.map((r) => `<tr class="${hl && hl(r) ? "hl" : ""}">${cols.map((c) => `<td class="${c.num ? "num" : ""}">${c.f ? c.f(r) : esc(r[c.k])}</td>`).join("")}</tr>`).join("") + "</table></div>";
}
async function loadBenchmarks() {
  let b;
  try { b = await (await fetch("/api/benchmarks")).json(); } catch (e) { $("benchEmpty").textContent = `Failed to load: ${e.message}`; $("benchEmpty").classList.remove("hidden"); return; }
  const m = b.metrics;
  if (!m) { $("benchEmpty").classList.remove("hidden"); $("benchBody").classList.add("hidden"); return; }
  $("benchEmpty").classList.add("hidden"); $("benchBody").classList.remove("hidden");
  $("headline").innerHTML = (m.preliminary ? '<span class="pre">PRELIMINARY — quick subset</span>' : "") + esc(m.headline.replace(/^PRELIMINARY \(quick subset\): /, "")) +
    (m.headline_best_fixed ? `<div style="font-size:14px;margin-top:6px">${esc(m.headline_best_fixed)}</div>` : "") +
    `<div class="hint">test n=${m.n.test} · thresholds chosen on validation (n=${m.n.val}) · cost model: ${esc(m.cost_model)}</div>`;
  // Pareto chart
  const pts = (o) => ({ x: o.latency_ms / 1000, y: 100 * o.accuracy });
  const frontier = (k) => (m.pareto_test[k] || []).map((p) => ({ ...pts(p), tr: p.tau_route, ta: p.tau_accept }));
  const ds = [
    { label: "NeuroRoute frontier", data: frontier("full"), showLine: true, borderColor: SERIES[0], backgroundColor: SERIES[0], borderWidth: 2, pointRadius: 3 },
    { label: "Ablation: cascade only", data: frontier("cascade"), showLine: true, borderColor: SERIES[1], backgroundColor: SERIES[1], borderDash: [6, 4], borderWidth: 2, pointRadius: 2.5 },
    { label: "Ablation: estimator only", data: frontier("estimator_only"), showLine: true, borderColor: SERIES[2], backgroundColor: SERIES[2], borderDash: [2, 3], borderWidth: 2, pointRadius: 2.5 },
    { label: "Fixed configs", data: Object.entries(m.baselines).map(([c, v]) => ({ ...pts(v), name: c })), backgroundColor: "#8a8a8a", pointRadius: 6, pointHoverRadius: 8, borderColor: "#191919", borderWidth: 2 },
    { label: "Operating points", data: Object.values(Object.entries(m.operating_points).reduce((acc, [k, v]) => {
        const key = `${v.test.latency_ms.toFixed(1)}|${v.test.accuracy.toFixed(5)}`;
        acc[key] = acc[key] ? { ...acc[key], name: `${acc[key].name} = ${k}` } : { ...pts(v.test), name: k };
        return acc; }, {})), backgroundColor: SERIES[0], pointRadius: 8, pointHoverRadius: 10, borderColor: "#fff", borderWidth: 2 },
    { label: "Oracle (upper bound)", data: [{ ...pts(m.oracle), name: "oracle" }], pointStyle: "star", pointRadius: 9, borderColor: INK, backgroundColor: INK },
    { label: "Random (cost-matched)", data: [{ ...pts(m.random_router), name: "random" }], pointStyle: "crossRot", pointRadius: 8, borderColor: "#8a8a8a", borderWidth: 2 },
  ];
  const labels = {
    id: "ptLabels",
    afterDatasetsDraw(chart) {
      const { ctx } = chart; ctx.save(); ctx.font = "11px system-ui"; ctx.fillStyle = INK2;
      [3, 4].forEach((di) => chart.getDatasetMeta(di).data.forEach((el, j) => {
        const d = chart.data.datasets[di].data[j]; ctx.fillStyle = di === 4 ? INK : INK2;
        ctx.fillText(d.name, el.x + 8, el.y + (di === 4 ? -8 : 4));
      }));
      ctx.restore();
    },
  };
  if (paretoChart) paretoChart.destroy();
  paretoChart = new Chart($("paretoChart"), {
    type: "scatter", data: { datasets: ds },
    options: {
      maintainAspectRatio: false,
      scales: { x: { type: "logarithmic", title: { display: true, text: "mean latency per query (s, log)" }, grid: { color: GRID } },
                y: { title: { display: true, text: "accuracy (%)" }, grid: { color: GRID } } },
      plugins: { legend: { position: "bottom", labels: { boxWidth: 10, font: { size: 11 } } },
        tooltip: { callbacks: { label: (c) => { const d = c.raw; const nm = d.name || (d.tr != null ? `τ_route ${d.tr}, τ_accept ${d.ta}` : c.dataset.label); return `${nm}: ${d.y.toFixed(1)}% @ ${d.x.toFixed(2)} s`; } } } },
    },
    plugins: [labels],
  });
  // tables
  const ops = Object.entries(m.operating_points).map(([k, v]) => ({ k, ...v }));
  $("opsTable").innerHTML = tableHTML(ops, [
    { h: "point", k: "k" }, { h: "τ_route", f: (r) => r.tau_route, num: true }, { h: "τ_accept", f: (r) => r.tau_accept, num: true },
    { h: "accuracy", f: (r) => fmt(100 * r.test.accuracy, 1) + "%", num: true }, { h: "latency", f: (r) => fmtMs(r.test.latency_ms), num: true },
    { h: "energy", f: (r) => r.test.energy_j == null ? "N/A" : fmt(r.test.energy_j, 0) + " J", num: true }], (r) => r.k === "balanced");
  $("ablTable").innerHTML = tableHTML(b.ablations, [
    { h: "variant", k: "variant" }, { h: "accuracy %", k: "accuracy_pct", num: true }, { h: "latency ms", k: "latency_ms", num: true },
    { h: "escalated %", k: "escalation_rate_pct", num: true }], (r) => r.variant.includes("full"));
  $("baseTable").innerHTML = tableHTML(b.baselines, [
    { h: "policy", f: (r) => (CFG_COLOR[r.policy] ? `<span class="swatch" style="background:${CFG_COLOR[r.policy]}"></span>` : "") + esc(r.policy) },
    { h: "accuracy %", k: "accuracy_pct", num: true }, { h: "latency ms", k: "latency_ms", num: true },
    { h: "energy J", f: (r) => r.energy_j || "N/A", num: true }, { h: "GFLOPs", k: "gflops", num: true }], (r) => r.policy.startsWith("NeuroRoute"));
  const sc = b.per_source.length ? Object.keys(b.per_source[0]) : [];
  $("srcTable").innerHTML = tableHTML(b.per_source, sc.map((k) => ({ h: k.replace(/_acc$/, " %").replace(/_/g, " "), k, num: k !== "source" })));
  const img = (n) => b.images.find((u) => u.endsWith(n));
  $("mixImg").src = img("routing_mix.png") || ""; $("relImg").src = img("reliability.png") || "";
  const L = b.live_check;
  $("liveBox").innerHTML = L ? `<div class="card-h">Live check — real engine end-to-end vs offline simulator</div>
    <div>${L.n} test questions: live accuracy <b>${fmt(100 * L.live.accuracy, 1)}%</b> vs simulated <b>${fmt(100 * L.sim.accuracy, 1)}%</b>; same first config on ${fmt(100 * L.agree_first_config, 0)}% · same path on ${fmt(100 * L.agree_path, 0)}%; live mean latency ${fmtMs(L.live.latency_ms)} vs cost-model ${fmtMs(L.sim.latency_ms)}.</div>`
    : '<span class="muted small">Live check not run yet.</span>';
}

/* ---------------- system ---------------- */
let spark = null, sysTimer = null;
const sparkData = { util: [], power: [] };
async function pollTelemetry() {
  try {
    const t = await (await fetch("/api/telemetry")).json();
    const g = t.gpu;
    if (g.available) {
      $("gpuPill").textContent = `${g.name.replace("NVIDIA GeForce ", "")} · ${fmt(g.vram_used_mb / 1024, 1)}/${fmt(g.vram_total_mb / 1024, 1)} GB · ${g.util_pct}% · ${g.power_w == null ? "N/A" : fmt(g.power_w, 0) + " W"}`;
      $("gpuName").textContent = g.name;
      $("vramTxt").textContent = `${fmt(g.vram_used_mb / 1024, 2)} / ${fmt(g.vram_total_mb / 1024, 2)} GB`;
      $("vramBar").style.width = `${(100 * g.vram_used_mb / g.vram_total_mb).toFixed(1)}%`;
      $("utilTxt").textContent = `${g.util_pct}%`; $("powTxt").textContent = g.power_w == null ? "N/A" : `${fmt(g.power_w, 0)} W`; $("tempTxt").textContent = `${g.temp_c} °C`;
      sparkData.util.push(g.util_pct); sparkData.power.push(g.power_w);
      if (sparkData.util.length > 90) { sparkData.util.shift(); sparkData.power.shift(); }
      if (spark) { spark.data.labels = sparkData.util.map((_, i) => i); spark.update("none"); }
    }
    $("modelsTable").innerHTML = tableHTML(t.ollama, [{ h: "model", k: "name" }, { h: "size", f: (r) => fmt(r.size_mb / 1024, 2) + " GB", num: true },
      { h: "% on GPU", f: (r) => `<b style="color:${r.gpu_pct >= 99.9 ? css("--good") : css("--warn")}">${r.gpu_pct}%</b>`, num: true }, { h: "ctx", k: "context_length", num: true }]);
  } catch { $("gpuPill").textContent = "GPU telemetry unavailable"; }
}
async function loadSystem() {
  if (!spark) {
    spark = new Chart($("sparkChart"), {
      type: "line", data: { labels: [], datasets: [
        { label: "utilisation %", data: sparkData.util, borderColor: SERIES[0], borderWidth: 2, pointRadius: 0, tension: .25, yAxisID: "y" },
        { label: "power W", data: sparkData.power, borderColor: SERIES[1], borderWidth: 2, pointRadius: 0, tension: .25, yAxisID: "y" }] },
      options: { maintainAspectRatio: false, animation: false, scales: { x: { display: false }, y: { min: 0, grid: { color: GRID } } },
        plugins: { legend: { position: "bottom", labels: { boxWidth: 10 } } } },
    });
  }
  try {
    const c = await (await fetch("/api/config")).json();
    const rows = Object.entries(c.configs).map(([id, s]) => ({ id, ...s, m: c.measured[id] || {}, rc: c.route_cost_ms[id] }));
    $("ladderTable").innerHTML = tableHTML(rows, [
      { h: "config", f: (r) => `<span class="swatch" style="background:${CFG_COLOR[r.id]}"></span>${esc(r.id)}` },
      { h: "graph", f: (r) => esc(r.graph.join(" → ")) }, { h: "model", f: (r) => esc(c.ladder[r.model].tag) + (r.think ? " · think" : "") },
      { h: "accuracy (test)", f: (r) => r.m.accuracy == null ? "—" : fmt(100 * r.m.accuracy, 1) + "%", num: true },
      { h: "mean latency", f: (r) => fmtMs(r.m.latency_ms), num: true },
      { h: "mean energy", f: (r) => r.m.energy_j == null ? "N/A" : fmt(r.m.energy_j, 0) + " J", num: true },
      { h: "mean GFLOPs", f: (r) => r.m.gflops == null ? "—" : fmt(r.m.gflops, 0), num: true }]);
  } catch (e) { $("ladderTable").textContent = `Failed to load config: ${e.message}`; }
}

/* ---------------- boot ---------------- */
buildStepper(); initGraph(); loadPresets();
$("compareTo").innerHTML = CONFIGS.map((c) => `<option ${c === "G_medium_think" ? "selected" : ""}>${c}</option>`).join("");
$("mode").innerHTML += CONFIGS.map((c) => `<option value="fixed:${c}">Fixed: ${c}</option>`).join("");
$("cmpWrap").style.visibility = "hidden";
pollTelemetry(); sysTimer = setInterval(pollTelemetry, 1500);
