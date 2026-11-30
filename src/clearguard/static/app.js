// ClearGuard browser workspace: calls the local FastAPI service.
const LABEL_TEXT = {
  correct: "Correct readback",
  incorrect_value: "Incorrect value",
  incomplete: "Incomplete readback",
};
const $ = (id) => document.getElementById(id);
let current = null; // the check shown in the result panel
let historyStatus = "open";

async function api(path, options = {}) {
  const res = await fetch(path, { headers: { "Content-Type": "application/json" }, ...options });
  const body = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(body.detail) ? body.detail.map((d) => d.msg).join("; ") : body.detail;
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return body;
}

function text(el, value) { el.textContent = value ?? ""; }

async function loadMethods() {
  const methods = await api("/api/methods");
  const select = $("method");
  select.innerHTML = "";
  for (const [key, m] of Object.entries(methods)) {
    const opt = document.createElement("option");
    opt.value = key;
    opt.textContent = m.available ? m.name : `${m.name} (not installed)`;
    opt.disabled = !m.available;
    select.appendChild(opt);
  }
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
  });
}

async function loadStats() {
  const h = await api("/api/health");
  $("stats").innerHTML =
    `<span><b>${h.checks}</b>checks</span><span><b>${h.alerts}</b>alerts</span>` +
    `<span><b>${h.open_alerts}</b>open</span><span><b>${h.corrections}</b>corrected</span>`;
}

function showResult(check) {
  current = check;
  $("result").hidden = false;
  const badge = $("badge");
  badge.className = `badge ${check.label}`;
  text(badge, LABEL_TEXT[check.label]);
  const conf = check.confidence != null ? ` · confidence ${(check.confidence * 100).toFixed(0)}%` : "";
  text($("meta"), `#${check.id} · ${check.method} · ${check.model_version}${conf}`);
  text($("reason"), check.reason);

  const body = $("evidence");
  body.innerHTML = "";
  if (!check.evidence.length) {
    body.innerHTML = '<tr><td colspan="4" class="empty">No comparable values found.</td></tr>';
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
    td.innerHTML = `<span class="status ${e.status}"></span>`;
    text(td.firstChild, e.status);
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
    list.innerHTML = '<li class="empty">Nothing here yet.</li>';
    return;
  }
  for (const c of items) {
    const li = document.createElement("li");
    li.innerHTML = '<span></span><span class="pill"></span><span class="text"></span><span class="rev"></span>';
    const [id, pill, txt, rev] = li.children;
    text(id, `#${c.id}`);
    pill.classList.add(c.label);
    text(pill, c.label);
    text(txt, `${c.instruction}  →  ${c.readback}`);
    text(rev, c.review ? `✓ ${c.review.final_label} (${c.review.reviewer})` : c.alert ? "awaiting review" : "");
    li.addEventListener("click", async () => showResult(await api(`/api/checks/${c.id}`)));
    list.appendChild(li);
  }
}

$("check-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  text($("check-error"), "");
  $("check-btn").disabled = true;
  try {
    const check = await api("/api/checks", {
      method: "POST",
      body: JSON.stringify({
        instruction: $("instruction").value,
        readback: $("readback").value,
        method: $("method").value,
      }),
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

Promise.all([loadMethods(), loadExamples(), loadStats(), loadHistory()]).catch((err) =>
  text($("check-error"), `Could not reach the ClearGuard service: ${err.message}`)
);
