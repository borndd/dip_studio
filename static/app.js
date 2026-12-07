/* DIP Studio — browser interface.
 * The interface only shows images and collects parameters.
 * Every algorithm runs in Python on the server (POST /api/apply).
 */
"use strict";

const MAX_SIDE = 1600;          // bigger images are scaled down on open (speed)
const MAX_HISTORY = 40;
const MENU_LABELS = {
  "Adjust": "Adjust", "Histogram": "Histogram", "Noise": "Noise", "Restoration": "Restoration",
  "Spatial Filters": "Filters", "Frequency Domain": "Frequency", "Edge Detection": "Edges",
  "Morphology": "Morphology", "Segmentation": "Segmentation", "Geometry": "Geometry",
};

const $ = (id) => document.getElementById(id);
const state = {
  algos: [], byId: {}, categories: [], samples: [],
  history: [],        // [{label, url, w, h, ch, ms}]
  pos: -1,            // index of the current step in history
  preview: null,      // {url, w, h, ch, ms, key}
  algoId: null, params: {}, reference: null, referenceName: null,
  view: "result", zoom: 1, fit: true, busy: false, holdOriginal: false,
  split: 0.5,
};
const pixelCache = new Map();   // url -> {data, w, h}

// ================================================================ helpers
function toast(msg, kind = "") {
  const t = document.createElement("div");
  t.className = "toast " + kind;
  t.textContent = msg;
  $("toasts").appendChild(t);
  setTimeout(() => t.remove(), kind === "error" ? 6000 : 3200);
}
function status(msg, isError = false) {
  $("statusMsg").textContent = msg;
  $("statusMsg").classList.toggle("error", isError);
}
function loadImg(url) {
  return new Promise((res, rej) => {
    const im = new Image();
    im.onload = () => res(im);
    im.onerror = () => rej(new Error("Cannot read this image file."));
    im.src = url;
  });
}
function current() { return state.history[state.pos] || null; }
function original() { return state.history[0] || null; }
function shown() { return state.preview || current(); }
function escapeHtml(s) {
  return String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}

/* Draw any image into a canvas (scaled down if too big) and return a PNG data URL. */
async function normalize(url) {
  const im = await loadImg(url);
  let w = im.naturalWidth, h = im.naturalHeight, scaled = false;
  const big = Math.max(w, h);
  if (big > MAX_SIDE) { const s = MAX_SIDE / big; w = Math.round(w * s); h = Math.round(h * s); scaled = true; }
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const ctx = c.getContext("2d");
  ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, w, h);     // transparent -> white
  ctx.drawImage(im, 0, 0, w, h);
  return { url: c.toDataURL("image/png"), w, h, scaled, ch: isGrayCanvas(ctx, w, h) ? 1 : 3 };
}
function isGrayCanvas(ctx, w, h) {
  const d = ctx.getImageData(0, 0, w, h).data;
  const step = Math.max(4, Math.floor(d.length / 4 / 40000) * 4);
  for (let i = 0; i < d.length; i += step) if (d[i] !== d[i + 1] || d[i + 1] !== d[i + 2]) return false;
  return true;
}
async function pixels(url) {
  if (pixelCache.has(url)) return pixelCache.get(url);
  const im = await loadImg(url);
  const c = document.createElement("canvas");
  c.width = im.naturalWidth; c.height = im.naturalHeight;
  const ctx = c.getContext("2d");
  ctx.drawImage(im, 0, 0);
  const p = { data: ctx.getImageData(0, 0, c.width, c.height).data, w: c.width, h: c.height };
  if (pixelCache.size > 30) pixelCache.delete(pixelCache.keys().next().value);
  pixelCache.set(url, p);
  return p;
}

// ================================================================== start
async function init() {
  const [reg, samples] = await Promise.all([
    fetch("/api/algorithms").then((r) => r.json()),
    fetch("/api/samples").then((r) => r.json()),
  ]);
  state.algos = reg.algorithms;
  state.categories = reg.categories;
  state.samples = samples;
  for (const a of state.algos) state.byId[a.id] = a;
  buildMenus();
  buildTree();
  buildSamples();
  bindEvents();
  renderHistory();
  status(`Ready — ${state.algos.length} algorithms loaded (${state.algos.filter((a) => a.extra).length} additional ★)`);
}

// ================================================================== menus
function buildMenus() {
  const holder = $("categoryMenus");
  for (const cat of state.categories) {
    const items = state.algos.filter((a) => a.category === cat);
    holder.appendChild(makeMenu(MENU_LABELS[cat] || cat, items, false));
  }
  holder.appendChild(makeMenu("★ Extra", state.algos.filter((a) => a.extra), true));
}
function makeMenu(title, items, isExtra) {
  const m = document.createElement("div");
  m.className = "menu";
  const b = document.createElement("button");
  b.className = "menu-title" + (isExtra ? " extra-menu" : "");
  b.textContent = title;
  m.appendChild(b);
  const list = document.createElement("div");
  list.className = "menu-list";
  if (isExtra) {
    const l = document.createElement("div");
    l.className = "group-label";
    l.textContent = "Additional algorithms (own choice)";
    list.appendChild(l);
  }
  for (const a of items) {
    const it = document.createElement("button");
    it.innerHTML = escapeHtml(a.name) + (a.extra ? ' <span class="badge-x">★ EXTRA</span>' : "")
      + (isExtra ? `<kbd>${escapeHtml(MENU_LABELS[a.category] || a.category)}</kbd>` : "");
    it.addEventListener("click", () => { closeMenus(); selectAlgo(a.id); });
    list.appendChild(it);
  }
  m.appendChild(list);
  return m;
}
function closeMenus() { document.querySelectorAll(".menu.open").forEach((m) => m.classList.remove("open")); }

function buildSamples() {
  const menu = $("sampleMenu"), wel = $("welcomeSamples");
  for (const f of state.samples) {
    const b = document.createElement("button");
    b.textContent = f;
    b.addEventListener("click", () => { closeMenus(); openSample(f); });
    menu.appendChild(b);
    const w = document.createElement("button");
    w.innerHTML = `<img src="/static/samples/${encodeURIComponent(f)}" alt=""><span>${escapeHtml(f)}</span>`;
    w.addEventListener("click", () => openSample(f));
    wel.appendChild(w);
  }
}

// ========================================================== algorithm tree
function buildTree(filter = "") {
  const tree = $("tree");
  tree.innerHTML = "";
  const q = filter.trim().toLowerCase();
  for (const cat of state.categories) {
    const items = state.algos.filter((a) => a.category === cat &&
      (!q || a.name.toLowerCase().includes(q) || a.desc.toLowerCase().includes(q) || cat.toLowerCase().includes(q)));
    if (!items.length) continue;
    const d = document.createElement("details");
    d.open = !!q || items.some((a) => a.id === state.algoId);
    d.innerHTML = `<summary>${escapeHtml(cat)}<span class="count">${items.length}</span></summary>`;
    for (const a of items) {
      const b = document.createElement("button");
      b.className = "item" + (a.id === state.algoId ? " active" : "");
      b.dataset.id = a.id;
      b.innerHTML = escapeHtml(a.name) + (a.extra ? '<span class="star" title="Additional algorithm">★</span>' : "");
      b.addEventListener("click", () => selectAlgo(a.id));
      d.appendChild(b);
    }
    tree.appendChild(d);
  }
}

// ======================================================= properties panel
function selectAlgo(id) {
  const a = state.byId[id];
  if (!a) return;
  state.algoId = id;
  state.params = {};
  for (const p of a.params) if (p.type !== "image") state.params[p.name] = p.default;
  if (a.params.some((p) => p.type === "image") && !state.reference) {
    const def = state.samples.includes("coffee.png") ? "coffee.png" : state.samples[0];
    if (def) setReferenceSample(def, false);
  }
  clearPreview();
  buildTree($("search").value);
  renderProps();
  if (!current()) { toast("Open an image first (File → Open, or a sample)."); return; }
  // fast algorithms show a preview straight away
  const auto = $("autoPreview");
  if (!a.slow && (!auto || auto.checked) && !a.params.some((p) => p.type === "image")) run(false);
}

function renderProps() {
  const a = state.byId[state.algoId];
  const box = $("props");
  if (!a) { box.innerHTML = '<p class="muted">Choose an algorithm from the menu or the list on the left.</p>'; return; }
  const src = a.extra ? '<span class="source extra">★ Additional</span>' : `<span class="source">${escapeHtml(a.source)}</span>`;
  let html = `<h2>${escapeHtml(a.name)} ${src}</h2>
    <p class="desc">${escapeHtml(a.desc)}</p>
    ${a.formula ? `<div class="formula">${escapeHtml(a.formula)}</div>` : ""}
    ${a.use ? `<p class="use"><b>Used for:</b> ${escapeHtml(a.use)}</p>` : ""}`;
  html += '<div id="paramBox"></div>';
  html += `<div class="actions">
      <button class="secondary" id="btnPreview" title="Show the result without applying">Preview</button>
      <button class="primary" id="btnApply" title="Apply (Enter)">Apply</button>
      <button class="secondary" id="btnReset" title="Default parameters">Reset</button>
      ${a.params.length ? `<label class="auto"><input type="checkbox" id="autoPreview" ${a.slow ? "" : "checked"}> live preview when a parameter changes</label>` : ""}
    </div>
    ${a.slow ? '<div class="slow-note">⏱ This algorithm is heavier — use Preview/Apply.</div>' : ""}`;
  box.innerHTML = html;
  const pb = $("paramBox");
  if (a.id === "custom_kernel") renderKernelParams(a, pb);
  else for (const p of a.params) pb.appendChild(paramControl(p));
  $("btnPreview").onclick = () => run(false);
  $("btnApply").onclick = () => run(true);
  $("btnReset").onclick = () => { selectAlgo(a.id); };
}

function paramControl(p) {
  const wrap = document.createElement("div");
  wrap.className = "param" + (p.type === "bool" ? " check" : "");
  if (p.type === "int" || p.type === "float") {
    wrap.innerHTML = `<label><span>${escapeHtml(p.label)}</span></label>
      <div class="row"><input type="range" min="${p.min}" max="${p.max}" step="${p.step}" value="${state.params[p.name]}">
      <input type="number" min="${p.min}" max="${p.max}" step="${p.step}" value="${state.params[p.name]}"></div>`;
    const [range, num] = wrap.querySelectorAll("input");
    const set = (v, from) => {
      let x = Number(v);
      if (Number.isNaN(x)) return;
      x = Math.min(p.max, Math.max(p.min, x));
      if (p.type === "int") x = Math.round(x);
      state.params[p.name] = x;
      if (from !== range) range.value = x;
      if (from !== num) num.value = x;
      paramChanged();
    };
    range.addEventListener("input", () => set(range.value, range));
    num.addEventListener("change", () => set(num.value, num));
  } else if (p.type === "choice") {
    wrap.innerHTML = `<label><span>${escapeHtml(p.label)}</span></label><select>${p.options.map((o) =>
      `<option ${o === state.params[p.name] ? "selected" : ""}>${escapeHtml(o)}</option>`).join("")}</select>`;
    const s = wrap.querySelector("select");
    s.addEventListener("change", () => { state.params[p.name] = s.value; paramChanged(); });
  } else if (p.type === "bool") {
    wrap.innerHTML = `<label><input type="checkbox" ${state.params[p.name] ? "checked" : ""}> ${escapeHtml(p.label)}</label>`;
    const c = wrap.querySelector("input");
    c.addEventListener("change", () => { state.params[p.name] = c.checked; paramChanged(); });
  } else if (p.type === "image") {
    wrap.innerHTML = `<label><span>${escapeHtml(p.label)}</span></label>
      <div class="ref-box"><img id="refThumb" alt="">
        <div class="ref-actions"><select id="refSelect"><option value="">— choose a sample —</option>${state.samples.map((f) =>
          `<option ${f === state.referenceName ? "selected" : ""}>${escapeHtml(f)}</option>`).join("")}</select>
        <button class="secondary" id="refUpload">Upload reference…</button></div></div>`;
    setTimeout(updateRefThumb, 0);
    wrap.querySelector("#refSelect").addEventListener("change", (e) => {
      if (e.target.value) setReferenceSample(e.target.value, true);
    });
    wrap.querySelector("#refUpload").addEventListener("click", () => $("refInput").click());
  }
  return wrap;
}

function renderKernelParams(a, pb) {
  const grid = document.createElement("div");
  grid.className = "param";
  grid.innerHTML = '<label><span>Kernel weights w(s, t)</span></label><div class="kernel-grid"></div>';
  const g = grid.querySelector(".kernel-grid");
  for (const p of a.params.filter((x) => x.type === "int")) {
    const inp = document.createElement("input");
    inp.type = "number"; inp.step = "1"; inp.value = state.params[p.name]; inp.title = p.label;
    inp.addEventListener("change", () => {
      state.params[p.name] = Math.max(p.min, Math.min(p.max, Math.round(Number(inp.value) || 0)));
      inp.value = state.params[p.name];
      paramChanged();
    });
    g.appendChild(inp);
  }
  pb.appendChild(grid);
  for (const p of a.params.filter((x) => x.type !== "int")) pb.appendChild(paramControl(p));
}

async function setReferenceSample(name, rerun) {
  const n = await normalize("/static/samples/" + encodeURIComponent(name));
  state.reference = n.url; state.referenceName = name;
  updateRefThumb();
  if (rerun) paramChanged();
}
function updateRefThumb() {
  const t = $("refThumb"), sel = $("refSelect");
  if (t && state.reference) t.src = state.reference;
  if (sel && state.referenceName && state.samples.includes(state.referenceName)) sel.value = state.referenceName;
}

let previewTimer = null;
function paramChanged() {
  clearPreview(false);
  const a = state.byId[state.algoId];
  const auto = $("autoPreview");
  if (!a || !current() || !auto || !auto.checked) return;
  clearTimeout(previewTimer);
  previewTimer = setTimeout(() => run(false), 350);
}

// ================================================================ running
function runKey() {
  return JSON.stringify([state.algoId, state.params, state.referenceName, state.pos, state.history.length,
    state.reference ? state.reference.length : 0]);
}

let runSeq = 0;
async function run(commit) {
  const a = state.byId[state.algoId];
  if (!a) { toast("Choose an algorithm first."); return; }
  const cur = current();
  if (!cur) { toast("Open an image first."); return; }
  const key = runKey();
  if (commit && state.preview && state.preview.key === key) {      // reuse the preview
    commitResult(a, state.preview);
    return;
  }
  const seq = ++runSeq;
  setBusy(true, `${a.name}…`);
  status(`Running ${a.name}…`);
  try {
    const body = { image: cur.url, algorithm: a.id, params: state.params };
    if (a.params.some((p) => p.type === "image")) body.reference = state.reference;
    const r = await fetch("/api/apply", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const res = await r.json();
    if (seq !== runSeq) return;                                       // a newer run started
    if (!r.ok || res.error) throw new Error(res.error || r.statusText);
    const out = { url: res.image, w: res.width, h: res.height, ch: res.channels, ms: res.ms, key };
    if (commit) commitResult(a, out);
    else {
      state.preview = out;
      status(`Preview: ${a.name} — ${res.ms} ms. Press Apply to keep it.`);
      render();
    }
  } catch (e) {
    status(`${a.name}: ${e.message}`, true);
    toast(`${a.name}: ${e.message}`, "error");
  } finally {
    if (seq === runSeq) setBusy(false);
  }
}

function describeParams(a) {
  const parts = [];
  for (const p of a.params) {
    if (p.type === "image") { if (state.referenceName) parts.push(`ref=${state.referenceName}`); continue; }
    const v = state.params[p.name];
    if (v === p.default && a.params.length > 3) continue;
    parts.push(`${p.name}=${typeof v === "boolean" ? (v ? "on" : "off") : v}`);
  }
  return parts.join(", ");
}

function commitResult(a, out) {
  const p = describeParams(a);
  state.history = state.history.slice(0, state.pos + 1);
  state.history.push({ label: a.name + (a.extra ? " ★" : ""), detail: p, url: out.url, w: out.w, h: out.h, ch: out.ch, ms: out.ms });
  if (state.history.length > MAX_HISTORY) state.history.splice(1, 1);     // keep the original
  state.pos = state.history.length - 1;
  state.preview = null;
  status(`Applied ${a.name} — ${out.ms} ms`);
  render(true);
}

function clearPreview(redraw = true) {
  if (state.preview) { state.preview = null; if (redraw) render(); }
}

function setBusy(on, text) {
  state.busy = on;
  $("busy").classList.toggle("hidden", !on);
  if (text) $("busyText").textContent = text;
}

// ============================================================ open / save
async function openUrl(url, label) {
  try {
    const n = await normalize(url);
    state.history = [{ label, detail: `${n.w}×${n.h}`, url: n.url, w: n.w, h: n.h, ch: n.ch, ms: 0 }];
    state.pos = 0;
    state.preview = null;
    state.fit = true;
    $("welcome").classList.add("hidden");
    $("stage").classList.remove("hidden");
    render(true);
    status(`Opened ${label} — ${n.w}×${n.h}, ${n.ch === 1 ? "grayscale" : "RGB colour"}`);
    if (n.scaled) toast(`Large image scaled down to ${n.w}×${n.h} for speed.`);
  } catch (e) {
    toast(e.message, "error");
  }
}
function openSample(f) { openUrl("/static/samples/" + encodeURIComponent(f), f); }
function openFile(file) {
  if (!file) return;
  if (!file.type.startsWith("image/")) { toast("This is not an image file.", "error"); return; }
  const r = new FileReader();
  r.onload = () => openUrl(r.result, file.name);
  r.readAsDataURL(file);
}

async function save(type) {
  const cur = current();
  if (!cur) { toast("Nothing to save yet."); return; }
  const base = (original().label || "image").replace(/\.[^.]+$/, "");
  let url = cur.url, name = `${base}_processed.png`;
  if (type === "jpg") {
    const im = await loadImg(cur.url);
    const c = document.createElement("canvas");
    c.width = im.naturalWidth; c.height = im.naturalHeight;
    c.getContext("2d").drawImage(im, 0, 0);
    url = c.toDataURL("image/jpeg", 0.92);
    name = `${base}_processed.jpg`;
  }
  const link = document.createElement("a");
  link.href = url; link.download = name;
  document.body.appendChild(link); link.click(); link.remove();
  toast(`Saved ${name}`, "ok");
}

function undo() {
  if (state.preview) { clearPreview(); return; }
  if (state.pos > 0) { state.pos--; render(true); status(`Undo → ${current().label}`); }
}
function redo() {
  if (state.pos < state.history.length - 1) { state.pos++; render(true); status(`Redo → ${current().label}`); }
}
function revert() {
  if (!original()) return;
  if (state.pos === 0 && !state.preview) return;
  state.history = state.history.slice(0, state.pos + 1);
  state.history.push({ ...original(), label: "Revert to original", detail: "" });
  state.pos = state.history.length - 1;
  state.preview = null;
  render(true);
}

// ================================================================ drawing
function render(sizeChanged = false) {
  const cur = shown(), org = original();
  if (!cur) return;
  const isPreview = !!state.preview;
  $("previewBadge").classList.toggle("hidden", !isPreview);
  const view = state.holdOriginal ? "original" : state.view;
  document.querySelectorAll("#viewModes button").forEach((b) => b.classList.toggle("on", b.dataset.view === state.view));
  $("single").classList.toggle("hidden", !(view === "result" || view === "original"));
  $("side").classList.toggle("hidden", view !== "side");
  $("split").classList.toggle("hidden", view !== "split");
  if (view === "result") $("imgMain").src = cur.url;
  if (view === "original") $("imgMain").src = org.url;
  if (view === "side") { $("imgSideA").src = org.url; $("imgSideB").src = cur.url; $("sideBCaption").textContent = isPreview ? "Preview" : "Result"; }
  if (view === "split") { $("imgSplitA").src = org.url; $("imgSplitB").src = cur.url; }
  applyZoom();
  renderHistory();
  drawHistogram();
  updateStatusInfo();
}

function viewSizeFor(view) {
  const cur = shown(), org = original();
  if (view === "side") return { w: org.w + cur.w + 16, h: Math.max(org.h, cur.h) + 22 };
  if (view === "split") return { w: Math.max(org.w, cur.w), h: Math.max(org.h, cur.h) };
  const im = view === "original" ? org : cur;
  return { w: im.w, h: im.h };
}

function applyZoom() {
  const cur = shown();
  if (!cur) return;
  const view = state.holdOriginal ? "original" : state.view;
  if (state.fit) {
    const vp = $("viewport");
    const need = viewSizeFor(view);
    const z = Math.min((vp.clientWidth - 40) / need.w, (vp.clientHeight - 40) / need.h);
    state.zoom = Math.max(0.02, Math.min(z, 4));
  }
  const z = state.zoom, org = original();
  const setW = (img, w) => { img.style.width = Math.max(1, Math.round(w * z)) + "px"; };
  setW($("imgMain"), view === "original" ? org.w : cur.w);
  setW($("imgSideA"), org.w); setW($("imgSideB"), cur.w);
  // split: both images shown at the size of the result
  setW($("imgSplitA"), cur.w); setW($("imgSplitB"), cur.w);
  $("imgSplitA").style.height = Math.round(cur.h * z) + "px";
  updateSplit();
  $("stage").classList.toggle("pixelated", z >= 2);
  const zl = Math.round(z * 100) + "%";
  $("zoomLabel").textContent = zl;
  $("statusZoom").textContent = "Zoom " + zl;
}
function setZoom(z) { state.fit = false; state.zoom = Math.max(0.05, Math.min(16, z)); applyZoom(); }

function updateSplit() {
  const top = $("imgSplitA"), line = $("splitLine");
  const pct = state.split * 100;
  top.style.clipPath = `inset(0 ${100 - pct}% 0 0)`;
  line.style.left = `calc(${pct}% - 1px)`;
}

// --------------------------------------------------------------- histogram
async function drawHistogram() {
  const cur = shown(), org = original();
  const cv = $("hist"), ctx = cv.getContext("2d");
  const W = cv.width = cv.clientWidth * devicePixelRatio || 280;
  const H = cv.height = 120 * devicePixelRatio;
  ctx.clearRect(0, 0, W, H);
  if (!cur) return;
  const p = await pixels(cur.url);
  if (shown() !== cur) return;
  const { lum, r, g, b, gray, stats } = histOf(p);
  let orgLum = null;
  if ($("histCompare").checked && org && org.url !== cur.url) orgLum = histOf(await pixels(org.url)).lum;
  const all = [lum, ...(gray ? [] : [r, g, b]), ...(orgLum ? [orgLum] : [])];
  // ignore the largest spike when scaling so that a pure-black background does not flatten everything
  let max = 1;
  for (const h of all) { const s = [...h].sort((x, y) => y - x); max = Math.max(max, s[1] || s[0]); }
  const bar = (h, color, fill) => {
    ctx.beginPath();
    ctx.moveTo(0, H);
    for (let i = 0; i < 256; i++) ctx.lineTo((i / 255) * W, H - Math.min(1, h[i] / max) * (H - 4));
    ctx.lineTo(W, H);
    if (fill) { ctx.fillStyle = color; ctx.fill(); } else { ctx.strokeStyle = color; ctx.lineWidth = devicePixelRatio; ctx.stroke(); }
  };
  if (gray) bar(lum, "rgba(220,222,228,.75)", true);
  else {
    bar(lum, "rgba(200,200,205,.35)", true);
    bar(r, "rgba(255,90,90,.9)", false); bar(g, "rgba(90,220,120,.9)", false); bar(b, "rgba(100,150,255,.95)", false);
  }
  if (orgLum) { ctx.setLineDash([4 * devicePixelRatio, 3 * devicePixelRatio]); bar(orgLum, "rgba(242,181,68,.9)", false); ctx.setLineDash([]); }
  $("histInfo").innerHTML = `mean ${stats.mean.toFixed(1)} · std ${stats.std.toFixed(1)} · min ${stats.min} · max ${stats.max}` +
    (orgLum ? ' · <span style="color:#f2b544">--- original</span>' : "");
}
function histOf(p) {
  const d = p.data, lum = new Float64Array(256), r = new Float64Array(256), g = new Float64Array(256), b = new Float64Array(256);
  let gray = true, sum = 0, sum2 = 0, mn = 255, mx = 0;
  const n = d.length / 4;
  for (let i = 0; i < d.length; i += 4) {
    const R = d[i], G = d[i + 1], B = d[i + 2];
    if (R !== G || G !== B) gray = false;
    const Y = Math.round(0.299 * R + 0.587 * G + 0.114 * B);
    lum[Y]++; r[R]++; g[G]++; b[B]++;
    sum += Y; sum2 += Y * Y; if (Y < mn) mn = Y; if (Y > mx) mx = Y;
  }
  const mean = sum / n;
  return { lum, r, g, b, gray, stats: { mean, std: Math.sqrt(Math.max(0, sum2 / n - mean * mean)), min: mn, max: mx } };
}

async function updateStatusInfo() {
  const cur = shown(), org = original();
  if (!cur) return;
  $("statusSize").textContent = `${cur.w} × ${cur.h} px · ${cur.ch === 1 ? "Gray" : "RGB"}`;
  $("statusPsnr").textContent = "";
  if (!org || cur.url === org.url || cur.w !== org.w || cur.h !== org.h) return;
  const [a, b] = await Promise.all([pixels(org.url), pixels(cur.url)]);
  if (shown() !== cur) return;
  let se = 0;
  for (let i = 0; i < a.data.length; i += 4)
    for (let c = 0; c < 3; c++) { const e = (a.data[i + c] - b.data[i + c]) / 255; se += e * e; }
  const mse = se / (a.data.length / 4 * 3);
  $("statusPsnr").textContent = mse === 0 ? "PSNR vs original: ∞" : `PSNR vs original: ${(10 * Math.log10(1 / mse)).toFixed(2)} dB`;
}

// --------------------------------------------------------------- history
function renderHistory() {
  const ol = $("history");
  ol.innerHTML = "";
  if (!state.history.length) { ol.innerHTML = '<li class="muted" style="cursor:default">No image yet</li>'; return; }
  state.history.forEach((h, i) => {
    const li = document.createElement("li");
    li.className = (i === state.pos ? "current" : "") + (i > state.pos ? " future" : "");
    li.title = h.detail || "";
    li.innerHTML = `<span>${escapeHtml(h.label)}</span><span class="h-meta">${i === 0 ? "original" : (h.ms ? h.ms + " ms" : "")}</span>`;
    li.addEventListener("click", () => { state.pos = i; state.preview = null; render(true); });
    ol.appendChild(li);
  });
  const cur = ol.querySelector(".current");
  if (cur) cur.scrollIntoView({ block: "nearest" });
}

// ================================================================ dialogs
function modal(title, html) {
  $("modalTitle").textContent = title;
  $("modalBody").innerHTML = html;
  $("modal").classList.remove("hidden");
}
function showShortcuts() {
  modal("Keyboard shortcuts", `<table>
    <tr><td><kbd>Ctrl+O</kbd></td><td>Open image</td></tr>
    <tr><td><kbd>Ctrl+S</kbd></td><td>Save as PNG</td></tr>
    <tr><td><kbd>Ctrl+Z</kbd></td><td>Undo (or cancel preview)</td></tr>
    <tr><td><kbd>Ctrl+Y</kbd> / <kbd>Ctrl+Shift+Z</kbd></td><td>Redo</td></tr>
    <tr><td><kbd>Enter</kbd></td><td>Apply the current tool</td></tr>
    <tr><td><kbd>P</kbd></td><td>Preview the current tool</td></tr>
    <tr><td><kbd>Space</kbd> (hold)</td><td>Show the original while held</td></tr>
    <tr><td><kbd>0</kbd> / <kbd>1</kbd> / <kbd>+</kbd> / <kbd>−</kbd></td><td>Fit / 100% / zoom in / zoom out</td></tr>
    <tr><td><kbd>Esc</kbd></td><td>Close menus and dialogs, cancel preview</td></tr></table>`);
}
function showAbout() {
  const ex = state.algos.filter((a) => a.extra);
  const counts = state.categories.map((c) => `${c}: ${state.algos.filter((a) => a.category === c).length}`).join(" · ");
  modal("About DIP Studio", `<p>Image processing application for the Digital Image Processing module.
    All algorithms are written in Python with NumPy (server side); this page is only the interface.</p>
    <p class="muted">${state.algos.length} algorithms — ${escapeHtml(counts)}</p>
    <h3><span class="star">★</span> The five additional algorithms</h3>
    <table>${ex.map((a) => `<tr><td><b>${escapeHtml(a.name)}</b><br><span class="muted">${escapeHtml(MENU_LABELS[a.category] || a.category)}</span></td><td>${escapeHtml(a.desc)}</td></tr>`).join("")}</table>`);
}

// ================================================================= events
function bindEvents() {
  document.addEventListener("click", (e) => {
    const act = e.target.closest("[data-action]");
    if (act) { closeMenus(); doAction(act.dataset.action); return; }
    const title = e.target.closest(".menu-title");
    if (title) {
      const m = title.parentElement, wasOpen = m.classList.contains("open");
      closeMenus();
      if (!wasOpen) m.classList.add("open");
      return;
    }
    if (!e.target.closest(".menu-list")) closeMenus();
  });
  document.querySelectorAll(".menus").forEach((bar) => bar.addEventListener("mouseover", (e) => {
    const t = e.target.closest(".menu");
    if (t && document.querySelector(".menu.open") && !t.classList.contains("open")) { closeMenus(); t.classList.add("open"); }
  }));
  document.querySelectorAll("#viewModes button").forEach((b) => b.addEventListener("click", () => setView(b.dataset.view)));
  $("search").addEventListener("input", (e) => buildTree(e.target.value));
  $("fileInput").addEventListener("change", (e) => { openFile(e.target.files[0]); e.target.value = ""; });
  $("refInput").addEventListener("change", async (e) => {
    const f = e.target.files[0]; e.target.value = "";
    if (!f) return;
    const url = await new Promise((res) => { const r = new FileReader(); r.onload = () => res(r.result); r.readAsDataURL(f); });
    const n = await normalize(url);
    state.reference = n.url; state.referenceName = f.name;
    const sel = $("refSelect"); if (sel) sel.value = "";
    updateRefThumb(); paramChanged();
  });
  $("histCompare").addEventListener("change", drawHistogram);
  $("modalClose").addEventListener("click", () => $("modal").classList.add("hidden"));
  $("modal").addEventListener("click", (e) => { if (e.target.id === "modal") $("modal").classList.add("hidden"); });
  window.addEventListener("resize", () => { if (state.fit) applyZoom(); drawHistogram(); });

  // drag & drop
  const vp = $("viewport");
  vp.addEventListener("dragover", (e) => { e.preventDefault(); vp.classList.add("drag"); });
  vp.addEventListener("dragleave", () => vp.classList.remove("drag"));
  vp.addEventListener("drop", (e) => { e.preventDefault(); vp.classList.remove("drag"); openFile(e.dataTransfer.files[0]); });
  // ctrl + wheel zoom
  vp.addEventListener("wheel", (e) => { if (e.ctrlKey && current()) { e.preventDefault(); setZoom(state.zoom * (e.deltaY < 0 ? 1.15 : 1 / 1.15)); } }, { passive: false });

  // split slider
  const wrap = $("splitWrap");
  let dragging = false;
  const move = (e) => {
    if (!dragging) return;
    const r = wrap.getBoundingClientRect();
    state.split = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
    updateSplit();
  };
  wrap.addEventListener("mousedown", (e) => { dragging = true; move(e); e.preventDefault(); });
  window.addEventListener("mousemove", move);
  window.addEventListener("mouseup", () => { dragging = false; });

  // keyboard
  document.addEventListener("keydown", (e) => {
    const typing = /INPUT|SELECT|TEXTAREA/.test(document.activeElement.tagName) && document.activeElement.type !== "range" && document.activeElement.type !== "checkbox";
    const k = e.key.toLowerCase();
    if (e.ctrlKey || e.metaKey) {
      if (k === "z" && !e.shiftKey) { e.preventDefault(); undo(); }
      else if (k === "y" || (k === "z" && e.shiftKey)) { e.preventDefault(); redo(); }
      else if (k === "o") { e.preventDefault(); $("fileInput").click(); }
      else if (k === "s") { e.preventDefault(); save("png"); }
      return;
    }
    if (e.key === "Escape") { closeMenus(); $("modal").classList.add("hidden"); clearPreview(); return; }
    if (typing) return;
    if (e.key === "Enter") { e.preventDefault(); run(true); }
    else if (k === "p") run(false);
    else if (e.key === " " && !state.holdOriginal && current()) { e.preventDefault(); state.holdOriginal = true; render(); }
    else if (e.key === "0") doAction("zoom-fit");
    else if (e.key === "1") doAction("zoom-100");
    else if (e.key === "+" || e.key === "=") doAction("zoom-in");
    else if (e.key === "-") doAction("zoom-out");
  });
  document.addEventListener("keyup", (e) => {
    if (e.key === " " && state.holdOriginal) { state.holdOriginal = false; render(); }
  });
}

function setView(v) { state.view = v; if (current()) render(); }

function doAction(a) {
  switch (a) {
    case "open": $("fileInput").click(); break;
    case "save-png": save("png"); break;
    case "save-jpg": save("jpg"); break;
    case "revert": revert(); break;
    case "undo": undo(); break;
    case "redo": redo(); break;
    case "apply": run(true); break;
    case "view-result": setView("result"); break;
    case "view-original": setView("original"); break;
    case "view-side": setView("side"); break;
    case "view-split": setView("split"); break;
    case "zoom-fit": state.fit = true; applyZoom(); break;
    case "zoom-100": setZoom(1); break;
    case "zoom-in": setZoom(state.zoom * 1.25); break;
    case "zoom-out": setZoom(state.zoom / 1.25); break;
    case "shortcuts": showShortcuts(); break;
    case "about": showAbout(); break;
  }
}

init().catch((e) => { status("Cannot reach the Python server: " + e.message, true); toast("Start the server with:  python app.py", "error"); });
