import fs from "fs";
const fx = JSON.parse(fs.readFileSync(process.argv[3], "utf8"));
const els = {};
function el(sel) {
  if (!els[sel]) els[sel] = { sel, innerHTML: "", textContent: "", hidden: false, className: "", value: "", dataset: {}, style: {}, disabled: false,
    querySelectorAll: () => [], onclick: null, onsubmit: null, oninput: null };
  return els[sel];
}
globalThis.document = { querySelector: el, querySelectorAll: () => [] };
globalThis.alert = (m) => console.log("ALERT", m);
globalThis.setInterval = () => 1;
globalThis.clearInterval = () => {};
globalThis.fetch = async (path, opts) => {
  const key = Object.keys(fx).find((k) => k === path) ?? Object.keys(fx).find((k) => path.startsWith(k));
  if (!key) throw new Error("no fixture for " + path);
  return { ok: true, json: async () => fx[key], statusText: "OK" };
};
const src = fs.readFileSync(process.argv[2], "utf8");
new Function(src + "\n;globalThis.__ask = ask; globalThis.__openRecording = openRecording;")();
await new Promise((r) => setTimeout(r, 50));
await globalThis.__ask(fx["/api/questions?n=12"].traffic[0].question);
await new Promise((r) => setTimeout(r, 50));
globalThis.__openRecording(fx["/api/recordings/demo"]);
const must = ["#banner", "#t-model", "#t-esc", "#t-batch", "#timeline", "#gate", "#a-student", "#answernote", "#recs", "#recview"];
for (const m of must) {
  const e = els[m]; const out = (e?.innerHTML || e?.textContent || "");
  if (!out) { console.error("EMPTY", m); process.exitCode = 1; }
  else console.log(m, "->", out.replace(/\s+/g, " ").slice(0, 110));
}
if (!els["#gate"].innerHTML.includes("Per-family breakdown")) { console.error("missing per-family breakdown in #gate"); process.exitCode = 1; }
if (!els["#recview"].innerHTML.includes("Step 1 /")) { console.error("missing replay stepper in #recview"); process.exitCode = 1; }
if (/undefined|NaN/.test(els["#gate"].innerHTML + els["#timeline"].innerHTML + els["#recview"].innerHTML)) { console.error("undefined/NaN in output"); process.exitCode = 1; }
