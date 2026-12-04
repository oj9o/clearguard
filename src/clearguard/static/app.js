// ClearGuard console: talks to the local FastAPI service.
const LABEL_TEXT = {
  correct: "READBACK CORRECT",
  incorrect_value: "INCORRECT VALUE",
  incomplete: "INCOMPLETE READBACK",
};
const $ = (id) => document.getElementById(id);
let current = null; // check shown in the result panel
let historyStatus = "open";
let voiceAvailable = false;

async function api(path, options = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join("; ") : body.detail;
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return body;
}
const text = (el, value) => { el.textContent = value ?? ""; };

// ---------------------------------------------------------------- status
function tickClock() {
  text($("clock"), new Date().toISOString().slice(11, 19) + " UTC");
}

async function loadMethods() {
  const methods = await api("/api/methods");
  for (const select of [$("method"), $("live-method")]) {
    select.innerHTML = "";
    for (const [key, m] of Object.entries(methods)) {
      if (key === "voice") continue;
      const opt = document.createElement("option");
      opt.value = key;
      opt.textContent = m.available ? m.name : `${m.name} (not installed)`;
      opt.disabled = !m.available;
      select.appendChild(opt);
    }
    // Start with the strongest method that is installed.
    for (const key of ["distilbert_rules", "rules"]) {
      if (methods[key]?.available) { select.value = key; break; }
    }
  }
  for (const [key, m] of Object.entries(methods)) $(`lamp-${key}`)?.classList.toggle("on", m.available);
  voiceAvailable = Boolean(methods.voice?.available);
}

async function loadExamples() {
  const examples = await api("/api/examples");
  const select = $("example");
  examples.forEach((ex, i) => {
    const opt = document.createElement("option");
    opt.value = i;
    opt.textContent = ex.title;
    select.appendChild(opt);
  });
  select.addEventListener("change", () => {
    const ex = examples[select.value];
    if (!ex) return;
    $("instruction").value = ex.instruction;
    $("readback").value = ex.readback;
    text($("heard-instruction"), "");
    text($("heard-readback"), "");
  });
}

async function loadStats() {
  const h = await api("/api/health");
  $("stats").innerHTML =
    `<div class="counter"><b>${h.checks}</b>CHECKS</div>` +
    `<div class="counter"><b>${h.alerts}</b>ALERTS</div>` +
    `<div class="counter alert"><b>${h.open_alerts}</b>OPEN</div>` +
    `<div class="counter"><b>${h.corrections}</b>CORRECTED</div>`;
  const note = $("demo-note");
  if (note && h.demo_note) { note.textContent = h.demo_note; note.hidden = false; }
}

// ---------------------------------------------------------------- result
function showResult(check) {
  current = check;
  $("empty-result").hidden = true;
  $("result").hidden = false;
  const unverified = check.label === "correct" && check.alert;
  $("banner").className = `banner ${unverified ? "incomplete" : check.label}`;
  text($("badge"), unverified ? "CANNOT VERIFY" : LABEL_TEXT[check.label]);
  const conf = check.confidence != null ? ` · ${(check.confidence * 100).toFixed(0)}%` : "";
  text($("meta"), `#${check.id} · ${check.model_version}${conf}`);
  text($("reason"), check.reason);

  const body = $("evidence");
  body.innerHTML = "";
  if (!check.evidence.length) {
    body.innerHTML = '<tr><td colspan="4">No comparable values found.</td></tr>';
  }
  for (const e of check.evidence) {
    const tr = document.createElement("tr");
    tr.className = e.status;
    for (const value of [e.label, e.instruction ?? "—", e.readback ?? "—"]) {
      const td = document.createElement("td");
      text(td, value);
      tr.appendChild(td);
    }
    const td = document.createElement("td");
    const span = document.createElement("span");
    span.className = `status ${e.status}`;
    text(span, e.status);
    td.appendChild(span);
    tr.appendChild(td);
    body.appendChild(tr);
  }
  text($("norm-i"), check.instruction_normalized || "(shown for new checks)");
  text($("norm-r"), check.readback_normalized || "(shown for new checks)");

  const r = check.review;
  const reviewText = r && (r.decision === "confirm"
    ? `${r.reviewer} confirmed the result (${r.final_label}).`
    : `${r.reviewer} changed the label to ${r.final_label}.`);
  text($("review-status"), reviewText || "");
  if (r) {
    $("reviewer").value = r.reviewer;
    $("decision").value = r.decision;
    $("corrected").value = r.final_label;
    $("note").value = r.note;
  } else {
    $("decision").value = "confirm";
    $("note").value = "";
  }
  $("corrected-wrap").hidden = $("decision").value !== "correct";
}

async function loadHistory() {
  const items = await api(`/api/checks?status=${historyStatus}&limit=200`);
  const list = $("history");
  list.innerHTML = "";
  if (!items.length) {
    list.innerHTML = '<li class="empty">Nothing here.</li>';
    return;
  }
  for (const c of items) {
    const li = document.createElement("li");
    li.className = c.label;
    li.innerHTML = '<span class="id"></span><span class="lbl"></span><span class="text"></span><span class="rev"></span>';
    const [id, lbl, txt, rev] = li.children;
    text(id, `#${c.id}`);
    text(lbl, c.label.replace("_", " ").toUpperCase());
    text(txt, `${c.instruction}  ▸  ${c.readback}`);
    text(rev, c.review ? `✓ ${c.review.final_label} · ${c.review.reviewer}` : c.alert ? "AWAITING REVIEW" : "");
    li.addEventListener("click", async () => showResult(await api(`/api/checks/${c.id}`)));
    list.appendChild(li);
  }
}

// ---------------------------------------------------------------- voice
// Any recording or file is decoded by the browser and re-encoded as 16 kHz mono WAV,
// so the server only ever receives WAV and needs no audio tools.
async function toWav16k(blob) {
  const ctx = new AudioContext();
  const decoded = await ctx.decodeAudioData(await blob.arrayBuffer());
  await ctx.close();
  const offline = new OfflineAudioContext(1, Math.ceil(decoded.duration * 16000), 16000);
  const src = offline.createBufferSource();
  src.buffer = decoded;
  src.connect(offline.destination);
  src.start();
  const samples = (await offline.startRendering()).getChannelData(0);
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const str = (offset, s) => [...s].forEach((c, i) => view.setUint8(offset + i, c.charCodeAt(0)));
  str(0, "RIFF"); view.setUint32(4, 36 + samples.length * 2, true); str(8, "WAVE");
  str(12, "fmt "); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true); view.setUint32(28, 32000, true); view.setUint16(32, 2, true);
  view.setUint16(34, 16, true); str(36, "data"); view.setUint32(40, samples.length * 2, true);
  samples.forEach((s, i) => view.setInt16(44 + i * 2, Math.max(-1, Math.min(1, s)) * 0x7fff, true));
  return new Blob([buffer], { type: "audio/wav" });
}

async function transcribeInto(target, blob, button) {
  const heard = $(`heard-${target}`);
  button.classList.add("busy");
  text(heard, "Transcribing… (the first time downloads the Whisper model)");
  try {
    const wav = await toWav16k(blob);
    const res = await fetch("/api/transcribe", { method: "POST", headers: { "Content-Type": "audio/wav" }, body: wav });
    const body = await res.json();
    if (!res.ok) throw new Error(body.detail || "Transcription failed");
    $(target).value = body.text;
    text(heard, `Heard by ${body.model} in ${body.seconds}s. Check the text before pressing CHECK.`);
  } catch (err) {
    text(heard, `Voice error: ${err.message}`);
  } finally {
    button.classList.remove("busy");
  }
}

let recorder = null;
document.querySelectorAll(".mic").forEach((btn) =>
  btn.addEventListener("click", async () => {
    const target = btn.dataset.target;
    if (!voiceAvailable) { text($(`heard-${target}`), "Voice input needs: uv sync --extra bert"); return; }
    if (recorder && recorder.state === "recording") { recorder.stop(); return; }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const chunks = [];
      recorder = new MediaRecorder(stream);
      recorder.ondataavailable = (e) => chunks.push(e.data);
      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        btn.classList.remove("recording");
        text(btn, "● REC");
        transcribeInto(target, new Blob(chunks, { type: recorder.mimeType }), btn);
      };
      recorder.start();
      btn.classList.add("recording");
      text(btn, "■ STOP");
      text($(`heard-${target}`), "Recording… press STOP when the transmission ends.");
    } catch (err) {
      text($(`heard-${target}`), `Microphone not available: ${err.message}`);
    }
  })
);

document.querySelectorAll(".upload input").forEach((input) =>
  input.addEventListener("change", () => {
    const file = input.files[0];
    if (!file) return;
    const target = input.dataset.target;
    if (!voiceAvailable) { text($(`heard-${target}`), "Voice input needs: uv sync --extra bert"); return; }
    transcribeInto(target, file, input.parentElement);
    input.value = "";
  })
);

// ---------------------------------------------------------------- forms
$("check-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  text($("check-error"), "");
  $("check-btn").disabled = true;
  try {
    const check = await api("/api/checks", {
      method: "POST",
      body: JSON.stringify({ instruction: $("instruction").value, readback: $("readback").value, method: $("method").value }),
    });
    showResult(check);
    await Promise.all([loadHistory(), loadStats()]);
  } catch (err) {
    text($("check-error"), err.message);
  } finally {
    $("check-btn").disabled = false;
  }
});

$("decision").addEventListener("change", () => {
  $("corrected-wrap").hidden = $("decision").value !== "correct";
});

$("review-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (!current) return;
  const payload = { reviewer: $("reviewer").value, decision: $("decision").value, note: $("note").value };
  if (payload.decision === "correct") payload.corrected_label = $("corrected").value;
  try {
    const updated = await api(`/api/checks/${current.id}/review`, { method: "PUT", body: JSON.stringify(payload) });
    updated.instruction_normalized = current.instruction_normalized;
    updated.readback_normalized = current.readback_normalized;
    showResult(updated);
    await Promise.all([loadHistory(), loadStats()]);
  } catch (err) {
    text($("review-status"), err.message);
  }
});

document.querySelectorAll(".tab").forEach((tab) =>
  tab.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    historyStatus = tab.dataset.status;
    loadHistory();
  })
);

// ---------------------------------------------------------------- live session
document.querySelectorAll(".mode").forEach((tab) =>
  tab.addEventListener("click", () => {
    document.querySelectorAll(".mode").forEach((t) => t.classList.remove("active"));
    tab.classList.add("active");
    const live = tab.dataset.mode === "live";
    $("live-mode").hidden = !live;
    $("check-form").hidden = live;
  })
);

let sessions = [];
async function loadSessions() {
  sessions = await api("/api/sessions");
  const select = $("session");
  select.innerHTML = "";
  for (const s of sessions) {
    const opt = document.createElement("option");
    opt.value = s.id;
    opt.textContent = s.title;
    select.appendChild(opt);
  }
  const describe = () => text($("session-desc"), sessions.find((s) => s.id === select.value)?.description);
  select.addEventListener("change", describe);
  describe();
}

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let playing = false;

function pickVoices() {
  const english = (window.speechSynthesis?.getVoices() || []).filter((v) => v.lang.startsWith("en"));
  return { controller: english[0], pilot: english.find((v) => v !== english[0]) || english[0] };
}

function speak(sentence, role) {
  const fast = $("fast").checked;
  const estimate = Math.min(6000, Math.max(1200, sentence.length * 55)) / (fast ? 1.6 : 1);
  if (!$("speak").checked || !window.speechSynthesis) return sleep(estimate);
  return new Promise((resolve) => {
    const u = new SpeechSynthesisUtterance(sentence);
    const voices = pickVoices();
    u.voice = role === "controller" ? voices.controller : voices.pilot;
    u.pitch = role === "controller" ? 0.85 : 1.15;
    u.rate = fast ? 1.35 : 1.05;
    const done = () => { clearTimeout(guard); resolve(); };
    const guard = setTimeout(resolve, estimate * 3 + 2000); // never hang if the browser drops the event
    u.onend = done;
    u.onerror = done;
    window.speechSynthesis.speak(u);
  });
}

function logLine(cls, who, sentence) {
  const li = document.createElement("li");
  li.className = cls;
  li.innerHTML = '<span class="who"></span><span class="msg"></span>';
  text(li.children[0], who);
  text(li.children[1], sentence);
  $("radio-log").appendChild(li);
  li.scrollIntoView({ block: "nearest", behavior: "smooth" });
  return li;
}

function verdictText(check) {
  if (check.label === "correct" && check.alert) return "? CANNOT VERIFY · listen to this exchange";
  if (check.label === "correct") return "✓ CORRECT READBACK";
  const wrong = check.evidence.filter((e) => e.status === "mismatch");
  const missing = check.evidence.filter((e) => e.status === "missing");
  if (check.label === "incorrect_value") {
    const detail = wrong.map((e) => `${e.label.toLowerCase()} ${e.instruction} → ${e.readback}`).join(", ");
    return `⚠ INCORRECT VALUE${detail ? " · " + detail : ""}`;
  }
  const detail = missing.map((e) => `${e.label.toLowerCase()} ${e.instruction}`).join(", ");
  return `△ INCOMPLETE${detail ? " · not read back: " + detail : ""}`;
}

// Real radio: play the original recording, then transcribe it with Whisper.
let currentAudio = null;
// ---- Live feed box: VU meter on the same-origin recordings ----
let feedMode = false, audioCtx = null, analyser = null;
function meterFor(audio) {
  try {
    audioCtx = audioCtx || new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") audioCtx.resume();
    analyser = analyser || Object.assign(audioCtx.createAnalyser(), { fftSize: 256 });
    const src = audioCtx.createMediaElementSource(audio);
    src.connect(analyser); analyser.connect(audioCtx.destination);
  } catch (err) { /* meter is decoration only */ }
}
function vuDraw() {
  const c = $("vu"); if (!c) return;
  const g = c.getContext("2d"), w = (c.width = c.clientWidth), h = (c.height = c.clientHeight);
  g.clearRect(0, 0, w, h);
  const bars = 48, data = new Uint8Array(128);
  if (analyser && currentAudio && !currentAudio.paused) analyser.getByteFrequencyData(data);
  for (let i = 0; i < bars; i++) {
    const v = data[Math.floor((i / bars) * 96)] / 255, bh = Math.max(2, v * h);
    g.fillStyle = v > 0.75 ? "#ff5a4f" : v > 0.45 ? "#ffb020" : "#35d07f";
    g.globalAlpha = 0.35 + v * 0.65;
    g.fillRect(i * (w / bars) + 1, (h - bh) / 2, w / bars - 2, bh);
  }
  g.globalAlpha = 1;
  requestAnimationFrame(vuDraw);
}
function feedSay(who, sentence) { text($("feed-who"), who); text($("feed-text"), sentence); }
async function startFeed() {
  if (playing) { feedMode = false; playSession(); return; }
  const sel = $("session");
  const sources = ["uwb_real", "atco2_real"].filter((id) => [...sel.options].some((o) => o.value === id));
  if (!sources.length) { feedSay("", "Real recordings are not installed on this server."); return; }
  let turn = 0;
  feedMode = true;
  $("feed").classList.add("live"); text($("onair"), "● ON AIR"); text($("feed-btn"), "■ STOP FEED");
  while (feedMode) {
    sel.value = sources[turn++ % sources.length]; sel.dispatchEvent(new Event("change"));
    await playSession(); if (feedMode) await sleep(1500);
  }
  $("feed").classList.remove("live"); text($("onair"), "● OFF AIR"); text($("feed-btn"), "▶ START FEED");
  feedSay("—", "Feed stopped.");
}

function playAudio(url) {
  return new Promise((resolve) => {
    const audio = new Audio(url);
    if (feedMode) meterFor(audio);
    currentAudio = audio;
    audio.onended = resolve;
    audio.onerror = resolve;
    audio.play().catch(resolve);
  });
}

async function realTransmission(cls, who, url, reference) {
  const line = logLine(`${cls} speaking`, who, "♪ original radio audio…");
  if (feedMode) feedSay(who === "CTRL" ? "CTRL ▸" : "PILOT ▸", reference);
  const audioBlob = await fetch(url).then((r) => r.blob());
  await playAudio(url);
  line.classList.remove("speaking");
  let heard = reference;
  if (voiceAvailable && playing) {
    text(line.children[1], "transcribing…");
    try {
      const res = await fetch("/api/transcribe", { method: "POST", headers: { "Content-Type": "audio/wav" }, body: audioBlob });
      const body = await res.json();
      if (res.ok && body.text) heard = body.text;
    } catch (err) { /* fall back to the human transcript */ }
  }
  text(line.children[1], voiceAvailable ? `heard: ${heard}` : reference);
  const ref = document.createElement("div");
  ref.className = "reference";
  text(ref, `human transcript: ${reference}`);
  line.appendChild(ref);
  return heard;
}


// ---- Radar scope: one blip per aircraft, coloured by the check result ----
const scope = { blips: [], active: null, angle: 0, canvas: null, ctx: null, w: 0, h: 0 };
const SCOPE_COLORS = { correct: "#35d07f", incomplete: "#ffb020", incorrect_value: "#ff5a4f", pending: "#8fb8d8" };
const reduceMotion = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
const SHORT = { "Call sign": "CS", "Altitude / flight level": "ALT", "Heading": "HDG", "Turn direction": "TURN",
  "Speed": "SPD", "Frequency": "FREQ", "Runway": "RWY", "Squawk code": "SQK" };

function scopeSize() {
  const c = scope.canvas; if (!c) return;
  const dpr = window.devicePixelRatio || 1;
  scope.w = c.clientWidth; scope.h = c.clientHeight;
  c.width = scope.w * dpr; c.height = scope.h * dpr;
  scope.ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
function scopeReset() { scope.blips = []; scope.active = null; }
function scopeAdd(index, pair) {
  const words = (pair.instruction || "").split(/[ ,]+/).slice(0, 3).join(" ");
  const b = { a: index * 2.39996 + 0.7, r: 0.38 + ((index * 0.29) % 0.5), label: "pending",
              tag: callsignFromSpeech(pair.instruction) || words.toUpperCase() || `ACFT ${index + 1}`, detail: "", check: null, flash: 0 };
  scope.blips.push(b); if (scope.blips.length > 12) scope.blips.shift();
  scope.active = b; showAircraft(b); return b;
}
function scopeUpdate(b, check) {
  const unverified = check.label === "correct" && check.alert;
  b.label = unverified ? "incomplete" : check.label; b.check = check; b.flash = performance.now();
  const cs = check.evidence.find((e) => e.slot === "callsign" || e.label === "Call sign");
  if (cs && cs.instruction) b.tag = String(cs.instruction).toUpperCase();
  const bad = check.evidence.find((e) => e.status === "mismatch") || check.evidence.find((e) => e.status === "missing");
  b.detail = unverified ? "CANNOT VERIFY" : !bad ? "" : bad.status === "mismatch"
    ? `${SHORT[bad.label] || bad.label} ${bad.instruction}≠${bad.readback}` : `${SHORT[bad.label] || bad.label} MISSING`;
  if (scope.active === b) scope.active = null;
  showAircraft(b);
}
function blipXY(b) {
  const cx = scope.w / 2, cy = scope.h / 2, R = Math.min(scope.w, scope.h) / 2 - 18;
  return [cx + Math.cos(b.a) * b.r * R, cy + Math.sin(b.a) * b.r * R];
}
function scopeDraw(now) {
  const g = scope.ctx; if (!g || !scope.w) { requestAnimationFrame(scopeDraw); return; }
  const w = scope.w, h = scope.h, cx = w / 2, cy = h / 2, R = Math.min(w, h) / 2 - 18;
  g.clearRect(0, 0, w, h);
  const bg = g.createRadialGradient(cx, cy, 0, cx, cy, R);
  bg.addColorStop(0, "#0b2233"); bg.addColorStop(1, "#050b14");
  g.fillStyle = bg; g.beginPath(); g.arc(cx, cy, R, 0, Math.PI * 2); g.fill();
  g.strokeStyle = "rgba(76,195,255,.18)"; g.lineWidth = 1;
  for (let i = 1; i <= 4; i++) { g.beginPath(); g.arc(cx, cy, (R * i) / 4, 0, Math.PI * 2); g.stroke(); }
  g.beginPath(); g.moveTo(cx - R, cy); g.lineTo(cx + R, cy); g.moveTo(cx, cy - R); g.lineTo(cx, cy + R); g.stroke();
  g.fillStyle = "rgba(125,143,168,.8)"; g.font = "10px ui-monospace, Menlo, monospace"; g.textAlign = "center";
  [["N", 0, -1], ["E", 1, 0], ["S", 0, 1], ["W", -1, 0]].forEach(([t, x, y]) => g.fillText(t, cx + x * (R + 10), cy + y * (R + 10) + 3));
  // sweep
  if (!reduceMotion) scope.angle = (now / 1000) * 1.6;
  const sweep = g.createConicGradient ? g.createConicGradient(scope.angle - 0.9, cx, cy) : null;
  if (sweep) {
    sweep.addColorStop(0, "rgba(76,195,255,0)"); sweep.addColorStop(0.14, "rgba(76,195,255,.28)");
    sweep.addColorStop(0.1433, "rgba(76,195,255,0)"); sweep.addColorStop(1, "rgba(76,195,255,0)");
    g.fillStyle = sweep; g.beginPath(); g.arc(cx, cy, R, 0, Math.PI * 2); g.fill();
  }
  // blips
  g.textAlign = "left";
  for (const b of scope.blips) {
    const [x, y] = blipXY(b), col = SCOPE_COLORS[b.label] || SCOPE_COLORS.pending;
    const age = (now - b.flash) / 1000;
    if (b.flash && b.label !== "correct" && age < 2.4) {
      g.strokeStyle = col; g.globalAlpha = 1 - age / 2.4; g.lineWidth = 2;
      g.beginPath(); g.arc(x, y, 6 + age * 22, 0, Math.PI * 2); g.stroke(); g.globalAlpha = 1;
    }
    if (scope.active === b) {
      g.strokeStyle = "#ffffff"; g.lineWidth = 1.5; g.globalAlpha = 0.5 + 0.5 * Math.sin(now / 180);
      g.beginPath(); g.arc(x, y, 11, 0, Math.PI * 2); g.stroke(); g.globalAlpha = 1;
    }
    g.shadowColor = col; g.shadowBlur = 14; g.fillStyle = col;
    g.beginPath(); g.arc(x, y, 4.5, 0, Math.PI * 2); g.fill(); g.shadowBlur = 0;
    g.strokeStyle = col; g.globalAlpha = 0.6; g.lineWidth = 1;
    g.beginPath(); g.moveTo(x + 5, y - 5); g.lineTo(x + 16, y - 14); g.stroke(); g.globalAlpha = 1;
    g.font = "bold 10.5px ui-monospace, Menlo, monospace"; g.fillStyle = "#e6f1fb";
    g.fillText(b.tag.slice(0, 18), x + 18, y - 15);
    if (b.detail) { g.font = "10px ui-monospace, Menlo, monospace"; g.fillStyle = col; g.fillText(b.detail, x + 18, y - 3); }
  }
  // sector status
  const n = (l) => scope.blips.filter((b) => b.label === l).length;
  g.font = "10px ui-monospace, Menlo, monospace"; g.fillStyle = "rgba(213,225,239,.75)";
  g.fillText(`TRAFFIC ${scope.blips.length}`, 10, 16);
  g.fillStyle = SCOPE_COLORS.incorrect_value; g.fillText(`WRONG ${n("incorrect_value")}`, 10, 30);
  g.fillStyle = SCOPE_COLORS.incomplete; g.fillText(`INCOMPLETE ${n("incomplete")}`, 10, 44);
  g.fillStyle = SCOPE_COLORS.correct; g.fillText(`CORRECT ${n("correct")}`, 10, 58);
  requestAnimationFrame(scopeDraw);
}
function scopeInit() {
  scope.canvas = $("scope"); if (!scope.canvas) return;
  scope.ctx = scope.canvas.getContext("2d"); scopeSize();
  window.addEventListener("resize", scopeSize);
  scope.canvas.addEventListener("click", (ev) => {
    const rect = scope.canvas.getBoundingClientRect(), mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
    let best = null, bestD = 18;
    for (const b of scope.blips) { const [x, y] = blipXY(b), d = Math.hypot(x - mx, y - my); if (b.check && d < bestD) { best = b; bestD = d; } }
    if (best) { showResult(best.check); showAircraft(best); }
  });
  requestAnimationFrame(scopeDraw);
}



const TELEPHONY = {"emirates": "UAE", "etihad": "ETD", "speedbird": "BAW", "lufthansa": "DLH", "delta": "DAL", "united": "UAL", "qatari": "QTR", "turkish": "THY", "gulf air": "GFA", "oman air": "OMA", "sky dubai": "FDB", "shamrock": "EIN", "air india": "AIC", "ryan air": "RYR", "ryanair": "RYR", "easy": "EZY", "wizz air": "WZZ", "swiss": "SWR", "air france": "AFR", "klm": "KLM", "austrian": "AUA", "eurowings": "EWG", "csa": "CSA", "time air": "TMA"};
const DIGITS = { zero: "0", oh: "0", one: "1", two: "2", three: "3", tree: "3", four: "4", five: "5", fife: "5",
  six: "6", seven: "7", eight: "8", nine: "9", niner: "9" };
function callsignFromSpeech(sentence) {
  const t = (sentence || "").toLowerCase().replace(/[^a-z0-9 ]/g, " ").replace(/\s+/g, " ");
  for (const [name, code] of Object.entries(TELEPHONY).sort((a, b) => b[0].length - a[0].length)) {
    const i = t.indexOf(name + " "); if (i < 0) continue;
    let rest = "", out = "";
    for (const w of t.slice(i + name.length + 1).split(" ")) {
      if (DIGITS[w]) out += DIGITS[w]; else if (/^\d+$/.test(w)) out += w; else break;
    }
    if (out) return code + out;
  }
  return null;
}

// ---- Aircraft card: operator inferred from the spoken call sign ----
const OPERATORS = { UAE: ["Emirates", "UAE"], ETD: ["Etihad Airways", "UAE"], FDB: ["flydubai", "UAE"],
  BAW: ["British Airways", "United Kingdom"], DLH: ["Lufthansa", "Germany"], DAL: ["Delta Air Lines", "United States"],
  UAL: ["United Airlines", "United States"], QTR: ["Qatar Airways", "Qatar"],
  THY: ["Turkish Airlines", "Türkiye"], GFA: ["Gulf Air", "Bahrain"], OMA: ["Oman Air", "Oman"],
  EIN: ["Aer Lingus", "Ireland"], AIC: ["Air India", "India"], RYR: ["Ryanair", "Ireland"], EZY: ["easyJet", "United Kingdom"],
  WZZ: ["Wizz Air", "Hungary"], SWR: ["Swiss", "Switzerland"], AFR: ["Air France", "France"], KLM: ["KLM", "Netherlands"],
  AUA: ["Austrian Airlines", "Austria"], EWG: ["Eurowings", "Germany"], CSA: ["Czech Airlines", "Czechia"] };
const STATUS_TEXT = { correct: "✓ READBACK CORRECT", incomplete: "△ READBACK INCOMPLETE", incorrect_value: "⚠ WRONG VALUE READ BACK", pending: "◯ ON FREQUENCY" };
function showAircraft(b) {
  const card = $("acft-card"); if (!card || !b) return;
  card.className = `acft-card ${b.label}`;
  text($("acft-cs"), b.tag);
  const code = (b.tag.match(/^[A-Z]{3}(?=\d)/) || [])[0];
  const op = code && OPERATORS[code];
  text($("acft-op"), op ? `${op[0]} · ${op[1]}` : code ? `Operator code ${code}` : "Operator not recognised from the call sign");
  const vals = $("acft-vals"); vals.innerHTML = "";
  for (const e of (b.check?.evidence || []).filter((e) => e.slot !== "callsign" && e.instruction)) {
    const dt = document.createElement("dt"); text(dt, SHORT[e.label] || e.label);
    const dd = document.createElement("dd");
    text(dd, e.status === "match" ? `${e.instruction} ✓` : e.status === "mismatch" ? `${e.instruction} → heard ${e.readback}` : `${e.instruction} → not read back`);
    dd.className = e.status; vals.append(dt, dd);
  }
  const unverified = b.check && b.check.label === "correct" && b.check.alert;
  text($("acft-status"), unverified ? "? CANNOT VERIFY" : (STATUS_TEXT[b.label] || ""));
}

async function playSession() {
  if (playing) { // stop
    playing = false;
    if (!feedMode) { /* plain session stop */ }
    window.speechSynthesis?.cancel();
    currentAudio?.pause();
    return;
  }
  playing = true;
  const btn = $("play-btn");
  btn.classList.add("stop");
  text(btn, "■ STOP");
  text($("session-summary"), "");
  $("radio-log").innerHTML = "";
  if (!feedMode) scopeReset();
  const counts = { checked: 0, alerts: 0 };
  try {
    const session = await api(`/api/sessions/${$("session").value}`);
    logLine("hint", "", `${session.title} · ${session.pairs.length} exchanges`);
    const real = session.kind === "audio";
    for (const [index, pair] of session.pairs.entries()) {
      if (!playing) break;
      const blip = scopeAdd(index, pair);
      let instruction = pair.instruction, readback = pair.readback;
      if (real) {
        instruction = await realTransmission("ctrl", "CTRL", pair.instruction_audio, pair.instruction);
        if (!playing) break;
        readback = await realTransmission("pilot", "PILOT", pair.readback_audio, pair.readback);
      } else {
        const c = logLine("ctrl speaking", "CTRL", pair.instruction);
        if (pair.instruction_recording) await playAudio(pair.instruction_recording);
        else await speak(pair.instruction, "controller");
        c.classList.remove("speaking");
        if (!playing) break;
        await sleep($("fast").checked ? 150 : 400);
        const p = logLine("pilot speaking", "PILOT", pair.readback);
        if (pair.readback_recording) await playAudio(pair.readback_recording);
        else await speak(pair.readback, "pilot");
        p.classList.remove("speaking");
        if (pair.instruction_recording || pair.readback_recording) {
          const note = document.createElement("div");
          note.className = "reference";
          text(note, pair.recording_note || "voices: human re-enactment by volunteers (words from the report)");
          p.appendChild(note);
        }
      }
      if (!playing) break;
      const verdict = logLine("verdict checking", "", "checking…");
      const check = await api("/api/checks", {
        method: "POST",
        body: JSON.stringify({ instruction, readback, method: $("live-method").value }),
      });
      scopeUpdate(blip, check);
      verdict.className = `verdict ${check.label === "correct" && check.alert ? "incomplete" : check.label}`;
      verdict.innerHTML = "";
      text(verdict, verdictText(check));
      verdict.title = "Click to see the evidence and review";
      verdict.addEventListener("click", async () => showResult({ ...(await api(`/api/checks/${check.id}`)),
        instruction_normalized: check.instruction_normalized, readback_normalized: check.readback_normalized }));
      if (pair.source) {
        const src = document.createElement("div");
        src.className = "reference";
        text(src, `source: ${pair.source}`);
        verdict.after(src);
      }
      counts.checked += 1;
      if (check.alert) counts.alerts += 1;
      showResult(check);
      loadStats();
      loadHistory();
      await sleep($("fast").checked ? 300 : 900);
    }
    text($("session-summary"),
      `${playing ? "Session complete" : "Stopped"}: ${counts.checked} readbacks checked, ${counts.alerts} alerts raised. ` +
      "Open alerts wait in the audit log for a reviewer.");
  } catch (err) {
    text($("session-summary"), `Session error: ${err.message}`);
  } finally {
    playing = false;
    btn.classList.remove("stop");
    text(btn, "▶ PLAY SESSION");
  }
}
$("play-btn").addEventListener("click", () => { feedMode = false; playSession(); });
$("feed-btn").addEventListener("click", startFeed);
requestAnimationFrame(vuDraw);
window.speechSynthesis?.getVoices(); // starts loading the voice list early

scopeInit();
tickClock();
setInterval(tickClock, 1000);
Promise.all([loadMethods(), loadExamples(), loadSessions(), loadStats(), loadHistory()]).catch((err) =>
  text($("check-error"), `Could not reach the ClearGuard service: ${err.message}`)
);
