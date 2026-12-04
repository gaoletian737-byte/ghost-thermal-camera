"use strict";
/* Ghost Thermal Camera front end. Talks to /api/night/* (app/night_api.py). No framework. */

const $ = (id) => document.getElementById(id);
const reduced = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
// Static mode (free static hosting): replay results the real pipeline computed ahead of time
// (scripts/build_static_demo.py). The live server is the same page without this flag.
const STATIC = window.GHOST_STATIC === true;
let pool = [];
let poolNext = 0;
const spectraCache = {};
let wl = [];
let chosen = "demo";
let token = null;
let result = null;
let showTrue = false;

function status(msg) { $("status").textContent = msg; }

async function getJSON(f) {
  const r = await fetch(f);
  if (!r.ok) throw new Error(`${f}: ${r.status}`);
  return r.json();
}

async function staticSpectrum(id, x, y) {
  if (!spectraCache[id]) {
    const meta = await getJSON(`${id}_spectra.json`);
    const buf = await (await fetch(`${id}_spectra.bin`)).arrayBuffer();
    spectraCache[id] = { meta, data: new Uint16Array(buf) };
  }
  const { meta, data } = spectraCache[id];
  const s = meta.step, n = meta.n, C = meta.wavelengths_um.length;
  const gx = Math.min(n - 1, Math.floor(x / s)), gy = Math.min(n - 1, Math.floor(y / s));
  const cube = (c) => Array.from({ length: C }, (_, k) =>
    Math.exp(meta.lmin + data[((c * n + gy) * n + gx) * C + k] / 65535 * (meta.lmax - meta.lmin)));
  return { wavelengths_um: meta.wavelengths_um, true: cube(0), decoded: cube(1),
           label: meta.kinds[meta.labels[gy * n + gx]], x: gx * s + Math.floor(s / 2), y: gy * s + Math.floor(s / 2) };
}

async function staticApi(path, body) {
  if (path === "/api/night/scenes") { const d = await getJSON("scenes.json"); pool = d.pool || []; return d; }
  let m = path.match(/^\/api\/night\/scene\/([^/]+)\/thumb$/);
  if (m) return getJSON(`${decodeURIComponent(m[1])}_thumb.json`);
  if (path === "/api/night/capture") return getJSON(`${body.scene_id}_capture.json`);
  if (path === "/api/night/seance") {
    if (!reduced()) await new Promise((r) => setTimeout(r, 1500)); // a short pause, so the reveal reads
    return getJSON(`${body.token}_seance.json`);
  }
  m = path.match(/^\/api\/night\/spectrum\?token=([^&]+)&x=(\d+)&y=(\d+)$/);
  if (m) return staticSpectrum(decodeURIComponent(m[1]), Number(m[2]), Number(m[3]));
  throw new Error("not available in the static demo");
}

async function api(path, body) {
  if (STATIC) return staticApi(path, body);
  const opt = body === undefined ? {} :
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const r = await fetch(path, opt);
  if (!r.ok) {
    let msg = r.statusText;
    try { msg = (await r.json()).detail || msg; } catch (_) { /* not JSON */ }
    throw new Error(msg);
  }
  return r.json();
}

// ---------------------------------------------------------------- 1. scenes
function sceneCard(s) {
  const b = document.createElement("button");
  b.type = "button";
  b.className = "scene";
  b.setAttribute("role", "radio");
  b.setAttribute("aria-checked", s.id === chosen ? "true" : "false");
  b.dataset.id = s.id;
  const img = document.createElement("img");
  img.alt = "";
  const name = document.createElement("b");
  name.textContent = s.name;
  const note = document.createElement("small");
  note.textContent = s.note;
  b.append(img, name, note);
  b.addEventListener("click", () => choose(s.id));
  return b;
}

function choose(id) {
  chosen = id;
  document.querySelectorAll(".scene").forEach((c) =>
    c.setAttribute("aria-checked", c.dataset.id === id ? "true" : "false"));
  $("capture").disabled = false;
}

async function thumb(card, id) {
  try {
    const t = await api(`/api/night/scene/${encodeURIComponent(id)}/thumb`);
    card.querySelector("img").src = t.broadband_png;
    card.querySelector("img").alt = `${card.querySelector("b").textContent}, broadband view`;
  } catch (e) {
    card.querySelector("small").textContent = "could not summon: " + e.message;
  }
}

async function loadScenes() {
  const d = await api("/api/night/scenes");
  wl = d.wavelengths_um;
  const box = $("scenes");
  const cards = d.scenes.map((s) => { const c = sceneCard(s); box.appendChild(c); return [c, s.id]; });
  $("capture").disabled = false;
  for (const [c, id] of cards) await thumb(c, id); // one at a time: each scene is built on the server
}

$("new-night").addEventListener("click", async () => {
  let s;
  if (STATIC) {
    if (!pool.length) return;
    s = pool[poolNext++ % pool.length];
    if (document.querySelector(`.scene[data-id="${s.id}"]`)) { choose(s.id); return; }
  } else {
    const seed = 6000 + Math.floor(Math.random() * 90000);
    s = { id: `new${seed}`, name: `Random night #${seed}`, note: "a brand-new layout, never seen before" };
  }
  const card = sceneCard(s);
  $("scenes").appendChild(card);
  choose(s.id);
  await thumb(card, s.id);
});

// ---------------------------------------------------------------- 2. capture and seance
function tag(box, x, y, text, cls) {
  const t = document.createElement("span");
  t.className = "tag " + cls;
  t.textContent = text;
  t.style.left = (x / 512 * 100) + "%";
  t.style.top = (y / 512 * 100) + "%";
  box.appendChild(t);
}

$("capture").addEventListener("click", async () => {
  $("capture").disabled = true;
  status("taking the snapshot…");
  try {
    const d = await api("/api/night/capture", { scene_id: chosen, mask_seed: 100 });
    token = d.token;
    result = null;
    $("img-broadband").src = d.broadband_png;
    $("img-snapshot").src = d.snapshot_png;
    const dec = $("img-decoded");
    dec.removeAttribute("src");
    dec.classList.remove("reveal");
    $("fog").classList.remove("lift");
    $("tags-broadband").replaceChildren();
    d.hot_spots.forEach((h) => tag($("tags-broadband"), h.x, h.y, "hot spot?", "q"));
    $("tags-decoded").replaceChildren();
    ["indices", "bands", "spectrum", "score"].forEach((id) => { $(id).hidden = true; });
    $("compare").hidden = false;
    $("seance").disabled = false;
    status("Snapshot taken. The ordinary thermal camera sees two equal hot spots and no gas.");
    $("compare").scrollIntoView({ behavior: reduced() ? "auto" : "smooth", block: "start" });
  } catch (e) {
    status("Error: " + e.message);
  } finally {
    $("capture").disabled = false;
  }
});

$("seance").addEventListener("click", async () => {
  if (!token) return;
  $("seance").disabled = true;
  status("🕯️ the séance has begun… decoding 12 bands from one snapshot");
  try {
    const d = await api("/api/night/seance", { token });
    result = d;
    const img = $("img-decoded");
    img.src = d.decoded_png;
    if (!reduced()) { img.classList.remove("reveal"); void img.offsetWidth; img.classList.add("reveal"); }
    $("fog").classList.add("lift");
    const td = $("tags-decoded");
    td.replaceChildren();
    let gasShown = false;
    d.objects.forEach((o) => {
      if (o.kind === "flame" && o.pixels >= 80) tag(td, o.x, o.y, "flame " + o.T_K + " K", "flame");
      else if (o.kind === "embers") tag(td, o.x, o.y_bottom, "embers " + o.T_K + " K", "embers below");
      else if (o.kind === "hot") tag(td, o.x, o.y, "hot, not fire " + o.T_K + " K", "hot");
      else if (o.kind === "ghostfire" && !gasShown) { tag(td, o.x, o.y, "ghost fire (CH₄)", "ghostfire"); gasShown = true; }
    });
    $("img-flame").src = d.flame_png;
    $("img-temperature").src = d.temperature_png;
    $("img-ghost").src = d.ghost_png;
    drawBands();
    drawScore(d);
    ["indices", "bands", "spectrum", "score"].forEach((id) => { $(id).hidden = false; });
    const s = d.seconds;
    const took = (s.least_squares + s.srnet + s.indices).toFixed(1);
    status((STATIC ? `Replayed: the real pipeline decoded this snapshot in ${took} s (${d.device}). `
                   : `Decoded in ${took} s on the server (${d.device}). `) +
           "Click any picture to read a pixel's spectrum.");
  } catch (e) {
    status("Error: " + e.message);
    $("seance").disabled = false;
  }
});

// ---------------------------------------------------------------- 4. bands
function drawBands() {
  const grid = $("band-grid");
  grid.replaceChildren();
  const src = showTrue ? result.bands_true : result.bands_decoded;
  src.forEach((png, k) => {
    const fig = document.createElement("figure");
    const frame = document.createElement("div");
    frame.className = "frame";
    const img = document.createElement("img");
    img.src = png;
    img.alt = `Band ${k + 1}, ${wl[k]} µm, ${showTrue ? "truth" : "decoded"}`;
    frame.appendChild(img);
    const cap = document.createElement("figcaption");
    cap.textContent = `${String(k + 1).padStart(2, "0")} · ${wl[k].toFixed(2)} µm`;
    fig.append(frame, cap);
    grid.appendChild(fig);
  });
}

function setToggle(t) {
  showTrue = t;
  $("show-true").classList.toggle("on", t);
  $("show-decoded").classList.toggle("on", !t);
  $("show-true").setAttribute("aria-pressed", String(t));
  $("show-decoded").setAttribute("aria-pressed", String(!t));
  if (result) drawBands();
}
$("show-decoded").addEventListener("click", () => setToggle(false));
$("show-true").addEventListener("click", () => setToggle(true));

// ---------------------------------------------------------------- score
function drawScore(d) {
  const s = d.score;
  const box = $("score-body");
  box.replaceChildren();
  const badge = document.createElement("span");
  badge.className = "badge " + (s.PASS ? "ok" : "bad");
  badge.textContent = s.PASS ? "PASS — every check against the simulation's truth" : "NOT YET — see the checks";
  const table = document.createElement("table");
  table.className = "score";
  const tb = document.createElement("tbody");
  Object.entries(s.checks).forEach(([name, ok]) => {
    const tr = document.createElement("tr");
    const a = document.createElement("td");
    a.textContent = name;
    const b = document.createElement("td");
    b.className = "v " + (ok ? "ok" : "bad");
    b.textContent = ok ? "✓" : "✗";
    tr.append(a, b);
    tb.appendChild(tr);
  });
  table.appendChild(tb);
  const p = document.createElement("p");
  p.className = "hint";
  p.textContent = `Ghost fires found: ${s.wisp_hit.map((h) => Math.round(h * 100) + "%").join(", ")} of their pixels · ` +
    `false ghost-fire pixels: ${s.false_far} · flame index, flame / embers: ${s.flame_idx[0]} / ${s.flame_idx[1]} · ` +
    `temperature, flame / embers: ${s.T[0]} / ${s.T[1]} K (truth ${s.T_ref[0]} / ${s.T_ref[1]} K) · ` +
    `server time: least squares ${d.seconds.least_squares} s, SRNet ${d.seconds.srnet} s, indices ${d.seconds.indices} s.`;
  box.append(badge, table, p);
}

// ---------------------------------------------------------------- 5. spectrum on click
function plot(d, x, y) {
  const W = 680, H = 300, L = 70, R = 24, T = 34, B = 46;
  const series = [["truth (simulation)", d.true, "#ece8f4", "6 4"]];
  if (d.decoded) series.push(["decoded from the snapshot", d.decoded, "#ff8a1f", ""]);
  const all = series.flatMap((s) => s[1]);
  const ymax = Math.max(...all) * 1.1 || 1;
  const px = (v) => L + (v - 3.2) / (5.2 - 3.2) * (W - L - R);
  const py = (v) => H - B - v / ymax * (H - T - B);
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `Spectrum at pixel ${x}, ${y}: ${d.label}`);
  const add = (name, attrs, text) => {
    const el = document.createElementNS(ns, name);
    Object.entries(attrs).forEach(([k, v]) => el.setAttribute(k, v));
    if (text !== undefined) el.textContent = text;
    svg.appendChild(el);
    return el;
  };
  add("line", { x1: L, y1: H - B, x2: W - R, y2: H - B, class: "axis" });
  add("line", { x1: L, y1: T, x2: L, y2: H - B, class: "axis" });
  [3.5, 4.0, 4.5, 5.0].forEach((v) => add("text", { x: px(v), y: H - B + 18, "text-anchor": "middle" }, v.toFixed(1)));
  add("text", { x: (L + W - R) / 2, y: H - 8, "text-anchor": "middle" }, "wavelength (µm)");
  [0, 0.5, 1].forEach((f) => add("text", { x: L - 8, y: py(f * ymax) + 4, "text-anchor": "end" },
    (f * ymax).toPrecision(2)));
  add("text", { x: L, y: 18 }, `pixel (${x}, ${y}) · ${d.label} · radiance W/(m²·sr·µm)`);
  series.forEach(([name, vals, col, dash], i) => {
    add("polyline", { points: vals.map((v, k) => `${px(d.wavelengths_um[k])},${py(v)}`).join(" "),
      fill: "none", stroke: col, "stroke-width": 2.2, "stroke-dasharray": dash });
    vals.forEach((v, k) => add("circle", { cx: px(d.wavelengths_um[k]), cy: py(v), r: 3, fill: col }));
    add("text", { x: W - R - 6, y: T + 4 + i * 16, "text-anchor": "end", fill: col }, name);
  });
  $("spectrum-plot").replaceChildren(svg);
}

document.addEventListener("click", async (e) => {
  const f = e.target.closest(".frame");
  if (!f || !token) return;
  const r = f.getBoundingClientRect();
  const x = Math.min(511, Math.max(0, Math.floor((e.clientX - r.left) / r.width * 512)));
  const y = Math.min(511, Math.max(0, Math.floor((e.clientY - r.top) / r.height * 512)));
  try {
    const d = await api(`/api/night/spectrum?token=${encodeURIComponent(token)}&x=${x}&y=${y}`);
    $("spectrum").hidden = false;
    plot(d, d.x ?? x, d.y ?? y);
  } catch (_) { /* capture expired: ignore */ }
});

loadScenes().catch((e) => status("Could not reach the server: " + e.message));
