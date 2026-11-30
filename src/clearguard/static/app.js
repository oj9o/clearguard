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
  const select = $("method");
  select.innerHTML = "";
  for (const [key, m] of Object.entries(methods)) {
    $(`lamp-${key}`)?.classList.toggle("on", m.available);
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
}

// ---------------------------------------------------------------- result
function showResult(check) {
  current = check;
  $("empty-result").hidden = true;
  $("result").hidden = false;
  $("banner").className = `banner ${check.label}`;
  text($("badge"), LABEL_TEXT[check.label]);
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

tickClock();
setInterval(tickClock, 1000);
Promise.all([loadMethods(), loadExamples(), loadStats(), loadHistory()]).catch((err) =>
  text($("check-error"), `Could not reach the ClearGuard service: ${err.message}`)
);
