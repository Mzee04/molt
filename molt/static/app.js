"use strict";
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const pct = (x, d = 0) => (x == null ? "–" : (100 * x).toFixed(d) + "%");
const num = (x, d = 4) => (x == null ? "unknown" : Number(x).toFixed(d));
const when = (ts) => new Date(ts * 1000).toLocaleString([], {month: "short", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit"});
let MODE = null, TRAFFIC = [], busy = false;

async function api(path, opts) {
  const r = await fetch(path, Object.assign({headers: {"Content-Type": "application/json"}}, opts || {}));
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.detail || r.statusText);
  return j;
}

const SOURCE = {gold: "gold query", teacher_agreement: "big model's answer", runs_only: "runs only"};
const REASON = {ok: "passed", no_sql: "no SQL in the reply", unsafe: "unsafe SQL refused", sql_error: "SQL error",
  timeout: "timed out", empty: "returned nothing", wrong_result: "wrong rows", mismatch: "disagrees with the big model", model_error: "model call failed"};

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
  const j = s.job || s.awaiting_candidate;
  if (s.job) {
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

function ci(c) { return `${pct(c[0])}–${pct(c[1])}`; }

function renderGate(r) {
  const h = r.heldout, u = r.unseen;
  const simNote = r.mode === "sim" ? `<p class="note">Simulated gate: stand-in models, not a result.</p>` : "";
  $("#gate").innerHTML = `
    <p class="decision ${r.decision}">${r.decision === "promote" ? "Switched to" : "Kept " + esc(r.incumbent) + " and rejected"} ${esc(r.candidate)}</p>
    ${simNote}
    <div class="scroll"><table>
      <thead><tr><th></th><th>${esc(r.incumbent)}</th><th>${esc(r.candidate)}</th><th>Paired test</th></tr></thead>
      <tbody>
        <tr><td>Held-out cases (${h.n}, never trained on)</td><td>${pct(h.incumbent_rate,1)} <span class="meta">${ci(h.incumbent_ci)}</span></td>
            <td>${pct(h.candidate_rate,1)} <span class="meta">${ci(h.candidate_ci)}</span></td>
            <td>new right / old wrong ${h.b}, old right / new wrong ${h.c}, McNemar p = ${Number(h.p_value).toPrecision(3)}</td></tr>
        <tr><td>Never-trained families (${u.n})</td><td>${pct(u.incumbent_rate,1)}</td><td>${pct(u.candidate_rate,1)}</td><td>change ${(100*u.gain).toFixed(1)} points</td></tr>
        <tr><td>Cost per request incl. fallbacks</td><td>${num(r.incumbent_cost_per_task, 6)}</td><td>${num(r.candidate_cost_per_task, 6)}</td><td class="meta">credits</td></tr>
      </tbody></table></div>
    <ul>${r.reasons.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>`;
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

function renderTimeline(evts) {
  const say = (e) => {
    switch (e.kind) {
      case "started": return `Started: ${e.student} first, ${e.teacher} as fallback. Exam: ${e.heldout} held-out cases and ${e.unseen} from never-trained families.`;
      case "training_started": return `Training run ${e.run_id} started on ${e.rows} kept mistakes, ${e.effective_rows} rows after Adaption's augmentation (${e.dropped_exact + e.dropped_near} dropped as exam overlap).`;
      case "training_status": return `Run ${e.run_id}: ${e.status}` + (e.best_win_rate != null ? `, AutoScientist best win rate ${pct(e.best_win_rate)}` : "");
      case "training_ended": return `Run ${e.run_id} ended ${e.status}${e.error ? ": " + e.error : ""}. ${e.mistakes_returned} mistakes went back to the queue.`;
      case "training_failed_to_start": return `Training could not start: ${e.error}`;
      case "awaiting_endpoint": return `Run ${e.run_id} finished. Waiting for the trained checkpoint to be served so the gate can test it.`;
      case "gated": return `Gate: ${e.candidate} ${pct(e.heldout_candidate,1)} vs ${e.incumbent} ${pct(e.heldout_incumbent,1)} on held-out cases (p = ${Number(e.p_value).toPrecision(2)}). ${e.decision === "promote" ? "Passed." : "Failed."}`;
      case "promoted": return `Switched to ${e.model}. Watching its live failure rate.`;
      case "rejected": return `Rejected ${e.model}; ${e.kept} stays.`;
      case "rolled_back": return `Rolled back ${e.model} to ${e.back_to}: live failures ran above what the gate allowed.`;
      case "baseline": return `Baseline measured.`;
      case "restored": return `Restored ${e.incumbent} after a restart.`;
      default: return e.kind;
    }
  };
  $("#timeline").innerHTML = evts.map((e) => `<li class="${esc(e.kind)}"><time>${when(e.ts)}</time>${esc(say(e))}</li>`).join("");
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

async function loadRecordings() {
  const rs = await api("/api/recordings");
  $("#recs").innerHTML = rs.length ? rs.map((r) => `<li><button data-n="${esc(r.name)}">${esc(r.name)}</button>
     <span class="tag ${r.mode}">${r.mode === "live" ? "live" : "simulated"}</span>
     <span class="meta">${esc(r.recorded_at)}${r.intact ? "" : " · file changed after recording"}${r.adaption_runs.length ? " · runs " + r.adaption_runs.map((x) => esc(x.run_id)).join(", ") : ""}</span></li>`).join("")
    : `<li class="meta">No recordings yet.</li>`;
  $("#recs").querySelectorAll("button").forEach((b) => b.onclick = async () => {
    const r = await api("/api/recordings/" + b.dataset.n);
    const gates = r.events.filter((e) => e.kind === "gated");
    $("#recview").innerHTML = `<p><b>${esc(r.label)}</b>${r.intact ? "" : " · checksum does not match"}</p>
      <p class="meta">${esc(r.provenance.note || "")}</p>
      <ol class="timeline">${r.events.filter((e) => ["training_started","gated","promoted","rejected","rolled_back","awaiting_endpoint","baseline"].includes(e.kind))
        .map((e) => `<li class="${esc(e.kind)}"><time>${when(e.ts)}</time>${esc(e.kind.replace("_", " "))}${e.decision ? ": " + esc(e.decision) : ""}${e.heldout_candidate != null ? ` (${pct(e.heldout_incumbent,1)} → ${pct(e.heldout_candidate,1)} held-out, p = ${Number(e.p_value).toPrecision(2)})` : ""}${e.run_id ? " · " + esc(e.run_id) : ""}</li>`).join("")}</ol>
      <p class="meta">${r.traces.length} requests shown, ${gates.length} gate decisions.</p>`;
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
