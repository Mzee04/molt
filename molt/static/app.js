"use strict";
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct = (x, d = 0) => (x == null ? "–" : (100 * x).toFixed(d) + "%");
const num = (x, d = 4) => (x == null ? "unknown" : Number(x).toFixed(d));
const fmtP = (p) => {
  if (p == null || Number.isNaN(Number(p))) return "unknown";
  const x = Number(p);
  if (x <= 0) return "0";
  if (x >= 1) return "1";
  if (x >= 0.001) return String(Number(x.toFixed(4)));
  return x.toFixed(5);
};
const when = (ts) => new Date(ts * 1000).toLocaleString([], {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit"});
const fmtFamily = (f) => String(f || "").replace(/_/g, " ");
let MODE = null, TRAFFIC = [], busy = false;
let REPLAY = { rec: null, steps: [], idx: 0, timer: null };

async function api(path, opts) {
  const r = await fetch(path, Object.assign({headers: {"Content-Type": "application/json"}}, opts || {}));
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}

const SOURCE = {gold: "gold query", teacher_agreement: "big model's answer", runs_only: "runs only"};
const REASON = {ok: "passed", no_sql: "no SQL in the reply", unsafe: "unsafe SQL refused", sql_error: "SQL error",
  timeout: "timed out", empty: "returned nothing", wrong_result: "wrong rows", mismatch: "disagrees with the big model", model_error: "model call failed", errored: "errored"};

function setLoop(step) {
  document.querySelectorAll("#loop li").forEach((li) => li.classList.toggle("on", li.dataset.step === step));
}

function renderStatus(s) {
  MODE = s.mode;
  const b = $("#banner");
  b.className = "banner " + s.mode;
  b.textContent = s.mode === "sim"
    ? "Simulated mode: seeded stand-in models and a stand-in trainer, no API calls. Numbers on this page are not results."
    : `Live: ${s.incumbent} answers first, ${s.teacher} is the fallback, training runs on Adaption AutoScientist.`;
  $("#simbox").hidden = s.mode !== "sim";
  $("#t-model").textContent = s.incumbent;
  $("#t-gen").textContent = s.generation ? `trained generation ${s.generation}` + (s.previous ? `, replaced ${s.previous}` : "") : "not trained yet";
  $("#t-esc").textContent = pct(s.recent.escalation_rate, 0);
  const st = s.stats;
  $("#t-cost").textContent = st.credits_per_1k == null ? "–" : st.credits_per_1k.toFixed(3);
  $("#t-costnote").textContent = st.cost_known ? "credits, cheap model + fallbacks" : "trained model's price not set";
  $("#t-batch").textContent = `${s.mistakes_waiting} / ${s.batch_threshold}`;
  $("#t-batchbar").style.width = Math.min(100, (100 * s.mistakes_waiting) / s.batch_threshold) + "%";
  if (s.training_starting) {
    $("#t-job").textContent = "starting…";
    $("#t-jobnote").textContent = "uploading batch to AutoScientist in background";
    setLoop("train");
  } else if (s.job) {
    $("#t-job").textContent = s.job.status;
    $("#t-jobnote").textContent = `${s.job.rows} mistakes → ${s.job.effective_rows} rows after augmentation`;
    setLoop("train");
  } else if (s.awaiting_candidate) {
    $("#t-job").textContent = "finished";
    $("#t-jobnote").textContent = "waiting for the trained checkpoint's endpoint";
    setLoop("gate");
  } else {
    $("#t-job").textContent = "none";
    $("#t-jobnote").textContent = s.monitor ? `watching the new model: ${s.monitor.failures} failures in ${s.monitor.n}` : "";
    setLoop(s.monitor ? "switch" : (s.mistakes_waiting ? "keep" : "serve"));
  }
  if (s.last_report) renderGate(s.last_report);
}

// Recordings made before the wording fix stored "dropped -11.1%" and a bare McNemar line for a
// significant result in the wrong direction. Show the same facts in plain words; the file is unchanged.
function cleanReason(x, r) {
  let s = String(x ?? "").replace(/never-trained families dropped -([\d.]+%)/, "never-trained families dropped by $1");
  const h = r && r.heldout;
  if (h && h.gain < 0 && /^McNemar p = \S+ on \d+ disagreements$/.test(s)) {
    s += `, but the trained model lost more of them (${h.c} to ${h.b})`;
  }
  return s;
}

function ci(c) { return `${pct(c[0])}–${pct(c[1])}`; }

function renderFamilyTable(families, incName, candName) {
  if (!families || !families.length) return "";
  const rows = families.map((f) => {
    const pts = 100 * f.delta;
    const cls = pts > 0.05 ? "pos" : (pts < -0.05 ? "neg" : "flat");
    const sign = pts > 0.05 ? "+" : "";
    const tag = f.unseen
      ? '<span class="tag unseen">never-trained</span>'
      : '<span class="tag heldout">held-out</span>';
    return `<tr class="${f.unseen ? "unseen-row" : ""}">
      <td>${esc(fmtFamily(f.family))} ${tag} <span class="meta">(${f.n})</span></td>
      <td data-label="${esc(incName || "Before")}"><span>${pct(f.incumbent_rate, 1)} <span class="meta">${f.incumbent_pass}/${f.n}</span></span></td>
      <td data-label="${esc(candName || "Candidate")}"><span>${pct(f.candidate_rate, 1)} <span class="meta">${f.candidate_pass}/${f.n}</span></span></td>
      <td data-label="Delta"><span class="delta ${cls}">${sign}${pts.toFixed(1)} pts</span></td>
      <td data-label="Flips (new/old)">+${f.b} / −${f.c}</td>
    </tr>`;
  }).join("");
  return `<h3>Per-family breakdown</h3>
    <p class="hint">Amber rows are never-trained families (kept out of every training batch to catch regressions).</p>
    <table class="family-table">
      <thead><tr><th>Family</th><th>${esc(incName || "Before")}</th><th>${esc(candName || "Candidate")}</th><th>Delta</th><th>Flips (+new/−old)</th></tr></thead>
      <tbody>${rows}</tbody>
    </table>`;
}

function renderFailureSplit(summary) {
  if (!summary || !summary.heldout) return "";
  const h = summary.heldout, u = summary.unseen || {};
  return `<h3>Why questions failed</h3>
    <p class="hint">Wrong rows means the SQL ran and returned a different answer. Execution failure means the SQL never ran, timed out, or returned nothing. Errored means the API or inference call failed; those cases are left out of the score.</p>
    <table class="gate-table">
      <thead><tr><th>Split</th><th>Passed</th><th>Wrong rows</th><th>Execution failure</th><th>Errored</th></tr></thead>
      <tbody>
        <tr><td>Held-out</td><td>${h.ok ?? "–"}</td><td>${h.wrong_rows ?? "–"}</td><td>${h.execution_failure ?? "–"}</td><td>${h.errored ?? "–"}</td></tr>
        <tr><td>Never-trained</td><td>${u.ok ?? "–"}</td><td>${u.wrong_rows ?? "–"}</td><td>${u.execution_failure ?? "–"}</td><td>${u.errored ?? "–"}</td></tr>
      </tbody>
    </table>`;
}

function renderDiagnostics(d) {
  if (!d) return "";
  const c = d.control_condition;
  const control = c ? `<p class="${c.failed ? "note" : "hint"}">${esc(c.note)}</p>` : "";
  const fams = (d.collapsed_families || []).map((f) =>
    `<li><b>${esc(fmtFamily(f.family))}</b>: ${esc(f.pattern)}` +
    (f.taught ? ` (${esc(f.taught)})` : "") +
    ` · ${f.candidate_failures} failures, ${f.candidate_unique_wrong} distinct wrong answers` +
    (f.candidate_top_share != null ? `, top share ${pct(f.candidate_top_share, 0)}` : "") +
    `</li>`).join("");
  return `<h3>Diagnostics</h3>${control}${fams ? `<ul class="gate-reasons">${fams}</ul>` : "<p class=\"hint\">No collapsed family on this report.</p>"}`;
}

function renderGate(r) {
  const h = r.heldout, u = r.unseen;
  const simNote = r.mode === "sim" ? `<p class="note">Simulated gate: stand-in models, not a result.</p>` : "";
  const vintageNote = r.vintage != null
    ? `<p class="hint">Exam vintage ${esc(r.vintage)} · look ${esc(r.looks_used ?? "–")} · per-retrain alpha ${r.alpha_used != null ? Number(r.alpha_used).toPrecision(3) : "–"}</p>`
    : "";
  const legacy = r.legacy_heldout;
  const legacyRow = legacy ? `
        <tr>
          <td>Previous holdout vintage (${legacy.n})</td>
          <td data-label="${esc(r.incumbent)}"><span>${pct(legacy.incumbent_rate,1)} <span class="meta">${ci(legacy.incumbent_ci)}</span></span></td>
          <td data-label="${esc(r.candidate)}"><span>${pct(legacy.candidate_rate,1)} <span class="meta">${ci(legacy.candidate_ci)}</span></span></td>
          <td data-label="Paired test">+${legacy.b} / −${legacy.c}, McNemar p = ${esc(legacy.p_display || fmtP(legacy.p_value))}</td>
        </tr>` : "";
  $("#gate").innerHTML = `
    <p class="decision ${r.decision}">${r.decision === "promote" ? "Switched to" : (r.decision === "inconclusive" ? "Kept " + esc(r.incumbent) + "; no promote or reject for" : "Kept " + esc(r.incumbent) + " and rejected")} ${esc(r.candidate)}</p>
    ${simNote}${vintageNote}
    <table class="gate-table">
      <thead><tr><th>Metric</th><th>${esc(r.incumbent)}</th><th>${esc(r.candidate)}</th><th>Paired test</th></tr></thead>
      <tbody>
        <tr>
          <td>Held-out cases (${h.n}, never trained on)</td>
          <td data-label="${esc(r.incumbent)}"><span>${pct(h.incumbent_rate,1)} <span class="meta">${ci(h.incumbent_ci)}</span></span></td>
          <td data-label="${esc(r.candidate)}"><span>${pct(h.candidate_rate,1)} <span class="meta">${ci(h.candidate_ci)}</span></span></td>
          <td data-label="Paired test">+${h.b} / −${h.c}, McNemar p = ${esc(h.p_display || fmtP(h.p_value))}</td>
        </tr>
        ${legacyRow}
        <tr class="unseen-row">
          <td>Never-trained families (${u.n}) <span class="tag unseen">control condition</span></td>
          <td data-label="${esc(r.incumbent)}">${pct(u.incumbent_rate,1)}</td>
          <td data-label="${esc(r.candidate)}">${pct(u.candidate_rate,1)}</td>
          <td data-label="Paired test">change ${(100*u.gain).toFixed(1)} pts</td>
        </tr>
        <tr>
          <td>Cost per request incl. fallbacks</td>
          <td data-label="${esc(r.incumbent)}">${num(r.incumbent_cost_per_task, 6)}</td>
          <td data-label="${esc(r.candidate)}">${num(r.candidate_cost_per_task, 6)}</td>
          <td data-label="Unit" class="meta">credits</td>
        </tr>
      </tbody>
    </table>
    <ul class="gate-reasons">${(r.reasons || []).map((x) => `<li>${esc(cleanReason(x, r))}</li>`).join("")}</ul>
    ${renderFailureSplit(r.failure_summary)}
    ${renderFamilyTable(r.per_family, r.incumbent, r.candidate)}
    ${renderDiagnostics(r.diagnostics)}`;
}

function card(title, a, role) {
  if (!a) return `<h4>${esc(title)}</h4><p class="meta">Not asked: the first answer passed its check.</p>`;
  const v = a.verdict;
  const cls = v.passed ? "ok" : "bad";
  const rows = (v.rows || []).slice(0, 5).map((r) => r.join(" | ")).join("\n");
  return `<h4>${esc(title)} <span class="v ${cls}">${v.passed ? "passed" : esc(REASON[v.reason] || v.reason)}</span></h4>
    <div class="meta">${esc(a.model)} · ${a.input_tokens}+${a.output_tokens} tokens${a.estimated_tokens ? " (estimated)" : ""} · cost ${num(a.cost, 6)} · ${a.latency_ms} ms</div>
    <pre>${esc(a.sql || "(no SQL)")}</pre>
    ${rows ? `<pre>${esc(rows)}</pre>` : ""}${v.error ? `<div class="meta">${esc(v.error)}</div>` : ""}
    <div class="meta">checked against: ${esc(SOURCE[v.source] || v.source)}</div>`;
}

async function ask(q) {
  if (!q || busy) return;
  busy = true; $("#askform button").disabled = true;
  setLoop("check");
  try {
    const r = await api("/api/ask", {method: "POST", body: JSON.stringify({question: q})});
    $("#answer").hidden = false;
    $("#a-student").innerHTML = card("Current model (answers first)", r.student);
    $("#a-teacher").innerHTML = card("Big model (fallback)", r.teacher);
    let note = "";
    if (r.mistake_id && r.trainable) note = "The first answer failed and the big model's fix passed, so this pair joins the next training batch.";
    else if (r.mistake_id) note = "The first answer disagreed with the big model. Molt keeps the pair for review, but trains only on fixes checked against a gold answer, so typed questions can't teach it the wrong thing.";
    else if (r.route === "escalated" && r.exam_case) note = "The first answer failed, but this is an exam case. Molt never trains on exam cases, so it is not kept.";
    else if (r.route === "escalated") note = "The first answer failed and so did the big model, so there is no checked fix to learn from. Nothing is kept.";
    else note = "The first answer passed its check, so the big model was never called.";
    if (r.training_started) note += " That filled the batch: a training run just started.";
    if (r.rolled_back) note += " The new model's live failure rate climbed past what the gate allowed, so Molt rolled it back.";
    $("#answernote").textContent = note;
  } catch (e) {
    $("#answernote").textContent = e.message;
  } finally {
    busy = false; $("#askform button").disabled = false;
    refresh();
  }
}

function describeEvent(e) {
  switch (e.kind) {
    case "started": return `Started: ${e.student} first, ${e.teacher} as fallback. Exam: ${e.heldout} held-out cases and ${e.unseen} from never-trained families.`;
    case "training_submitting": return `Uploading ${e.rows} kept mistakes (${e.effective_rows} rows after augmentation) to AutoScientist…`;
    case "training_started": return `Training run ${e.run_id} started on ${e.rows} kept mistakes, ${e.effective_rows} rows after Adaption's augmentation (${(e.dropped_exact || 0) + (e.dropped_near || 0)} dropped as exam overlap).`;
    case "training_status": return `Run ${e.run_id}: ${e.status}` + (e.best_win_rate != null ? `, AutoScientist best win rate ${pct(e.best_win_rate)}` : "");
    case "training_ended": return `Run ${e.run_id} ended ${e.status}${e.error ? ": " + e.error : ""}. ${e.mistakes_returned} mistakes went back to the queue.`;
    case "training_failed_to_start": return `Training could not start: ${e.error}` + (e.retry_after_s ? ` (backing off ${e.retry_after_s}s)` : "");
    case "awaiting_endpoint": return `Run ${e.run_id} finished. Waiting for the trained checkpoint to be served so the gate can test it.`;
    case "gated": return `Gate: ${e.candidate} ${pct(e.heldout_candidate,1)} vs ${e.incumbent} ${pct(e.heldout_incumbent,1)} on held-out cases (p = ${e.p_display || fmtP(e.p_value)}). ${e.decision === "promote" ? "Passed." : (e.decision === "inconclusive" ? "Inconclusive." : "Failed.")}`;
    case "promoted": return `Switched to ${e.model}. Watching its live failure rate.`;
    case "rejected": return `Rejected ${e.model}; ${e.kept} stays.`;
    case "inconclusive": return `No promote or reject for ${e.model}; ${e.kept} stays.`;
    case "rolled_back": return `Rolled back ${e.model} to ${e.back_to}: live failures ran above what the gate allowed.`;
    case "baseline": return `Baseline measured.`;
    case "restored": return `Restored ${e.incumbent} after a restart.`;
    default: return e.kind;
  }
}

function renderTimeline(evts) {
  $("#timeline").innerHTML = evts.map((e) => `<li class="${esc(e.kind)}"><time>${when(e.ts)}</time>${esc(describeEvent(e))}</li>`).join("");
}

function renderTraces(ts) {
  $("#traces tbody").innerHTML = ts.map((t) => `<tr><td>${t.id}</td><td>${esc(t.question)}</td>
    <td>${t.route === "escalated" ? "big model" : "first model"}</td>
    <td><span class="v ${t.passed ? "ok" : "bad"}">${t.passed ? "passed" : esc(REASON[t.reason] || t.reason)}</span></td>
    <td class="meta">${esc(SOURCE[t.verdict_source] || t.verdict_source)}</td></tr>`).join("");
}

async function loadQuestions() {
  const q = await api("/api/questions?n=12");
  TRAFFIC = q.traffic.map((x) => x.question);
  $("#qlist").innerHTML = TRAFFIC.map((x) => `<option value="${esc(x)}">`).join("");
  $("#examq").innerHTML = `<span class="meta">Exam cases (asked, never trained on):</span>` +
    q.exam.map((x) => `<button type="button" data-q="${esc(x.question)}" title="${esc(x.why)}">${esc(x.question.slice(0, 70))}…</button>`).join("");
  $("#examq").querySelectorAll("button").forEach((b) => b.onclick = () => { $("#q").value = b.dataset.q; ask(b.dataset.q); });
  if (!q.free_text) $("#askhint").textContent += " In simulated mode, pick a question from the list; free text needs live mode.";
}

function stopReplayTimer() {
  if (REPLAY.timer) {
    clearInterval(REPLAY.timer);
    REPLAY.timer = null;
  }
}

function renderReplayStep() {
  const r = REPLAY.rec;
  const steps = REPLAY.steps;
  if (!r || !steps.length) return;
  const idx = Math.max(0, Math.min(REPLAY.idx, steps.length - 1));
  REPLAY.idx = idx;
  const e = steps[idx];
  const traces = r.traces || [];
  const upTo = traces.filter((t) => t.ts <= e.ts);
  const escCount = upTo.filter((t) => t.route === "escalated").length;
  const escRate = upTo.length ? pct(escCount / upTo.length, 1) : "–";
  const latestTrace = upTo.length ? upTo[upTo.length - 1] : null;
  const latestSql = latestTrace && latestTrace.detail && latestTrace.detail.student ? latestTrace.detail.student.sql : null;

  const mode = (r.provenance && r.provenance.mode) || "sim";
  const runs = (r.provenance && r.provenance.adaption_runs) || [];
  const runMeta = runs.length ? " · runs " + runs.map((x) => esc(x.run_id)).join(", ") : "";
  const gateFam = e.kind === "gated" && e.per_family ? renderFamilyTable(e.per_family, e.incumbent, e.candidate) : "";

  $("#recview").innerHTML = `<div class="replay">
    <div class="banner ${esc(mode)}">${esc(r.label)}${r.intact ? "" : " · WARNING: checksum does not match"}</div>
    <p class="meta">${esc(r.provenance.recorded_at || "")}${runMeta}${r.provenance.note ? " · " + esc(r.provenance.note) : ""}</p>
    <div class="replay-controls">
      <button type="button" id="rp-prev" ${idx === 0 ? "disabled" : ""}>◀ Prev</button>
      <button type="button" id="rp-play" class="primary">${REPLAY.timer ? "⏸ Pause" : "▶ Play"}</button>
      <button type="button" id="rp-next" ${idx >= steps.length - 1 ? "disabled" : ""}>Next ▶</button>
      <input type="range" id="rp-scrub" class="scrubber" min="0" max="${Math.max(0, steps.length - 1)}" value="${idx}" aria-label="Replay step">
      <span class="step-label">Step ${idx + 1} / ${steps.length}</span>
    </div>
    <div class="replay-stage">
      <div class="replay-stage-head">
        <span class="tag ${esc(mode)}">${esc(e.kind.replace(/_/g, " "))}</span>
        <span class="meta">${when(e.ts)}</span>
      </div>
      <p style="margin:4px 0 6px">${esc(describeEvent(e))}</p>
      <div class="replay-stats">
        <span>Shown traces up to step: <b>${upTo.length}</b> / ${traces.length}</span>
        <span>Escalation rate (window): <b>${escRate}</b></span>
      </div>
      ${latestTrace ? `<div class="replay-trace">
        <div class="meta">Latest trace at this point (#${latestTrace.id} · ${latestTrace.route === "escalated" ? "big model" : "first model"}):</div>
        <div>${esc(latestTrace.question)} <span class="v ${latestTrace.passed ? "ok" : "bad"}">${latestTrace.passed ? "passed" : esc(REASON[latestTrace.reason] || latestTrace.reason)}</span></div>
        ${latestSql ? `<pre>${esc(latestSql)}</pre>` : ""}
      </div>` : ""}
      ${gateFam}
    </div>
    <ol class="replay-steps">${steps.map((s, i) => `<li><button type="button" data-step-idx="${i}" class="${i === idx ? "on" : ""}"><span class="meta">#${i + 1}</span> <b>${esc(s.kind.replace(/_/g, " "))}</b> <span class="meta">${esc(describeEvent(s).slice(0, 90))}</span></button></li>`).join("")}</ol>
  </div>`;

  const prev = $("#rp-prev"), next = $("#rp-next"), play = $("#rp-play"), scrub = $("#rp-scrub");
  if (prev) prev.onclick = () => { stopReplayTimer(); REPLAY.idx = Math.max(0, REPLAY.idx - 1); renderReplayStep(); };
  if (next) next.onclick = () => { stopReplayTimer(); REPLAY.idx = Math.min(steps.length - 1, REPLAY.idx + 1); renderReplayStep(); };
  if (scrub) scrub.oninput = (ev) => { stopReplayTimer(); REPLAY.idx = Number(ev.target.value); renderReplayStep(); };
  if (play) play.onclick = () => {
    if (REPLAY.timer) {
      stopReplayTimer();
      renderReplayStep();
    } else {
      if (REPLAY.idx >= steps.length - 1) REPLAY.idx = 0;
      REPLAY.timer = setInterval(() => {
        if (REPLAY.idx >= REPLAY.steps.length - 1) {
          stopReplayTimer();
          renderReplayStep();
          return;
        }
        REPLAY.idx += 1;
        renderReplayStep();
      }, 1200);
      renderReplayStep();
    }
  };
  document.querySelectorAll(".replay-steps button").forEach((btn) => {
    btn.onclick = () => { stopReplayTimer(); REPLAY.idx = Number(btn.dataset.stepIdx); renderReplayStep(); };
  });
}

function openRecording(r) {
  stopReplayTimer();
  const steps = (r.events || []).length ? r.events : [{ ts: Date.now() / 1000, kind: "started", student: r.provenance?.student, teacher: r.provenance?.teacher, heldout: 0, unseen: 0 }];
  REPLAY = { rec: r, steps, idx: 0, timer: null };
  renderReplayStep();
}

async function loadRecordings() {
  const rs = await api("/api/recordings");
  $("#recs").innerHTML = rs.length ? rs.map((r) => `<li><button data-n="${esc(r.name)}">${esc(r.name)}</button>
     <span class="tag ${r.mode}">${r.mode === "live" ? "live" : "simulated"}</span>
     <span class="meta">${esc(r.recorded_at)}${r.intact ? "" : " · file changed after recording"}${r.adaption_runs.length ? " · runs " + r.adaption_runs.map((x) => esc(x.run_id)).join(", ") : ""}</span></li>`).join("")
    : `<li class="meta">No recordings yet.</li>`;
  $("#recs").querySelectorAll("button").forEach((b) => b.onclick = async () => {
    const r = await api("/api/recordings/" + b.dataset.n);
    openRecording(r);
  });
}

async function refresh() {
  try {
    const [s, ev, tr] = await Promise.all([api("/api/status"), api("/api/events?limit=60"), api("/api/traces?limit=30")]);
    renderStatus(s); renderTimeline(ev); renderTraces(tr);
  } catch (e) { $("#banner").textContent = "Could not reach the server: " + e.message; }
}

async function simRun(n) {
  document.querySelectorAll("#simbox button").forEach((b) => (b.disabled = true));
  try { await api("/api/sim/run", {method: "POST", body: JSON.stringify({n})}); }
  catch (e) { alert(e.message); }
  finally { document.querySelectorAll("#simbox button").forEach((b) => (b.disabled = false)); refresh(); }
}

$("#askform").onsubmit = (e) => { e.preventDefault(); ask($("#q").value.trim()); };
$("#rand").onclick = () => { const q = TRAFFIC[Math.floor(Math.random() * TRAFFIC.length)]; $("#q").value = q; ask(q); };
$("#run100").onclick = () => simRun(100);
$("#run300").onclick = () => simRun(300);
$("#reset").onclick = async () => { await api("/api/sim/reset", {method: "POST"}); $("#answer").hidden = true; $("#gate").innerHTML = '<p class="hint">No trained model has faced the gate yet.</p>'; refresh(); loadQuestions(); };

refresh(); loadQuestions(); loadRecordings();
setInterval(refresh, 4000);
