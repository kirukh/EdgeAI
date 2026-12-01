// Parts overview: every inspected part from the database, filtered by part type / result / batch,
// with the picture of a part and marking of defects by hand.
const STATUS = { OK: ["OK", "good"], NOK: ["NOK", "bad"], NO_PART: ["No part", ""], NOT_INSPECTED: ["Not inspected", "warn"] };
const PAGE = 200;
function setView() { setupToken = ""; try { sessionStorage.removeItem("qc-setup"); } catch (e) {} }  // api(): setup locked
let rows = [], selected = null, filters = null, box = null, drag = null;

function resultBadge(p) {
  if (p.unsure) return `<span class="pill warn" title="Close to the limit – rated ${esc(p.status)}">Unsure · ${esc(p.status)}</span>`;
  const [text, cls] = STATUS[p.status] || [p.status, ""];
  return `<span class="pill ${cls}">${esc(text)}</span>`;
}

function query(offset = 0) {
  const q = new URLSearchParams({ model: $("fModel").value || "", status: $("fStatus").value, batch: $("fBatch").value || "all",
                                  limit: PAGE, offset });
  return `api/parts?${q}`;
}

async function loadFilters() {
  filters = await (await fetch("api/parts/filters")).json();
  const keep = $("fModel").value;
  $("fModel").innerHTML = `<option value="">All part types</option>` + filters.models.map((m) =>
    `<option value="${esc(m.model)}">${esc(m.model)} (${m.parts})</option>`).join("");
  $("fModel").value = filters.models.some((m) => m.model === keep) ? keep : "";
  const keepB = $("fBatch").value || "current";
  $("fBatch").innerHTML = `<option value="current">Current batch</option><option value="all">All batches</option>` +
    filters.batches.filter((b) => b.finished).map((b) =>
      `<option value="${b.id}">${esc(b.name || "batch")} · ${esc((b.finished || "").replace("T", " ").slice(0, 16))} (${b.parts})</option>`).join("");
  $("fBatch").value = [...$("fBatch").options].some((o) => o.value === keepB) ? keepB : "current";
  const labels = new Set(["Edge contour / radius deviates", "Edge not clean", "Chamfer / deburring deviates", "Hole mispositioned",
                          "Wrong hole diameter", "Scratch", "Burr", "Edge too long"]);
  $("dLabels").innerHTML = [...labels].map((l) => `<option value="${esc(l)}">`).join("");
}

async function load(append = false) {
  const data = await (await fetch(query(append ? rows.length : 0))).json();
  rows = append ? rows.concat(data.parts) : data.parts;
  const c = data.counts;
  $("pCounts").innerHTML = `<div><b>${c.total}</b>parts</div><div class="ok"><b>${c.ok}</b>OK</div>` +
    `<div class="nok"><b>${c.nok}</b>NOK</div><div class="unsure"><b>${c.unsure}</b>unsure</div>`;
  $("pRows").innerHTML = rows.map((p) => `<tr data-id="${p.id}" class="${selected?.id === p.id ? "sel" : ""}">
      <td class="num">${p.id}</td><td class="num">${esc((p.time || "").replace("T", " ").slice(5, 19))}</td>
      <td>${esc(p.model)}${p.model_version ? ` <span class="hint">v${p.model_version}</span>` : ""}</td>
      <td>${resultBadge(p)}</td><td>${esc(p.reason || "")}</td>
      <td class="num">${p.margin != null && ["OK", "NOK"].includes(p.status) ? (p.margin > 2 ? "> 200 %" : Math.round(p.margin * 100) + " %") : ""}</td>
      <td>${p.feedback ? `<span class="fb ${/false|missed/.test(p.feedback) ? "bad" : "good"}">${esc(p.feedback.replace("_", " "))}</span>` : ""}</td></tr>`).join("");
  $("pMore").classList.toggle("hidden", rows.length >= c.total);
  $("pInfo").textContent = `${rows.length} of ${c.total} shown – newest first`;
}

// ---------------------------------------------------------------- detail view of one part
const STATUS_TEXT = { ok: ["OK", "good"], position: ["position", "bad"], diameter: ["diameter", "bad"], shape: ["shape", "bad"],
  missing: ["missing", "bad"], blind: ["not through", "bad"], extra: ["extra hole", "bad"], outline: ["outline", "bad"],
  contour: ["contour", "bad"], rough: ["not clean", "bad"], band: ["chamfer", "bad"], surface: ["deviation", "bad"], anomaly: ["anomaly", "bad"] };

function unitMm() { return selected?.mm_per_px && $("dUnit").value === "mm"; }
function len(px, digits = 2) {  // a length in the chosen unit
  if (px == null) return "–";
  return unitMm() ? `${(px * selected.mm_per_px).toFixed(digits + 1)} mm` : `${px.toFixed(digits)} px`;
}
function area(px) {
  if (px == null) return "–";
  return unitMm() ? `${(px * selected.mm_per_px ** 2).toFixed(2)} mm²` : `${Math.round(px)} px²`;
}
function signed(px) { return px == null ? "–" : (px >= 0 ? "+" : "−") + len(Math.abs(px)); }
function stat(code) { const [t, c] = STATUS_TEXT[code] || [code, ""]; return `<span class="fb ${c}">${esc(t)}</span>`; }
function pct(v, tol) {  // share of the tolerance used, as a small bar
  if (v == null || !tol) return "";
  const r = Math.abs(v) / tol, w = Math.min(100, r * 100);
  return `<span class="p-bar ${r >= 1 ? "over" : r >= 0.8 ? "near" : ""}" title="${Math.round(r * 100)} % of the tolerance"><i style="width:${w}%"></i></span>`;
}

function measurementTables(methods) {
  const all = methods.flatMap((m) => (m.measurements || []).map((x) => ({ ...x, method: m.method })));
  if (!all.length) return `<p class="hint">No measured values stored for this part (inspected with an earlier version).</p>`;
  const holes = all.filter((x) => x.kind === "hole"), edges = all.filter((x) => x.kind === "edge");
  const rest = all.filter((x) => x.kind !== "hole" && x.kind !== "edge");
  let html = "";
  if (holes.length) html += `<h3>Holes <span class="hint">(H1, H2 … in the picture)</span></h3><table class="p-meas"><thead><tr>
      <th>Hole</th><th>Ø nominal</th><th>Ø measured</th><th>Δ Ø</th><th>tol ±</th><th></th><th>Offset</th><th>tol</th><th></th><th>Status</th></tr></thead><tbody>` +
    holes.map((h) => `<tr class="${h.status !== "ok" ? "bad" : ""}"><td>${esc(h.feature.replace("Hole ", "H"))}</td>
      <td class="num">${len(h.d_nominal)}</td><td class="num">${len(h.d)}</td><td class="num">${signed(h.d_dev)}</td>
      <td class="num">${len(h.d_tol)}</td><td>${pct(h.d_dev, h.d_tol)}</td>
      <td class="num" title="${h.dx != null ? `x ${signed(h.dx)}, y ${signed(h.dy)}` : ""}">${len(h.pos_dev)}</td>
      <td class="num">${len(h.pos_tol)}</td><td>${pct(h.pos_dev, h.pos_tol)}</td><td>${stat(h.status)}</td></tr>`).join("") + "</tbody></table>";
  if (edges.length) html += `<h3>Edges <span class="hint">(largest value along each contour)</span></h3><table class="p-meas"><thead><tr>
      <th>Contour</th><th title="Edge position against the nominal contour (+ material standing proud, − missing)">Contour</th><th>tol</th><th></th>
      <th title="Jitter of the edge (RMS)">Roughness</th><th>tol</th><th></th><th title="Brightness of the band behind the edge, share of the part contrast">Chamfer band</th><th>tol</th><th></th><th>Status</th></tr></thead><tbody>` +
    edges.map((e) => `<tr class="${e.status !== "ok" ? "bad" : ""}"><td>${esc(e.feature.replace(" edge", ""))}</td>
      <td class="num">${signed(e.contour)}</td><td class="num">${len(e.contour_tol)}</td><td>${pct(e.contour, e.contour_tol)}</td>
      <td class="num">${len(e.rough)}</td><td class="num">${len(e.rough_tol)}</td><td>${pct(e.rough, e.rough_tol)}</td>
      <td class="num">${(e.band * 100).toFixed(1)} %</td><td class="num">${(e.band_tol * 100).toFixed(1)} %</td><td>${pct(e.band, e.band_tol)}</td>
      <td>${stat(e.status)}</td></tr>`).join("") + "</tbody></table>";
  if (rest.length) html += `<h3>Surface and outline</h3><table class="p-meas"><thead><tr><th>Check</th><th>Measured</th><th>Limit</th><th></th><th>Status</th></tr></thead><tbody>` +
    rest.map((x) => x.kind === "area"
      ? `<tr class="${x.status !== "ok" ? "bad" : ""}"><td>${esc(x.feature)}</td><td class="num" title="largest deviating area">${area(x.area)}</td>
         <td class="num">${area(x.area_tol)}</td><td>${pct(x.area, x.area_tol)}</td><td>${stat(x.status)}</td></tr>`
      : `<tr class="${x.status !== "ok" ? "bad" : ""}"><td>${esc(x.feature)}</td><td class="num">${x.value.toFixed(3)}</td>
         <td class="num">${x.tol.toFixed(3)}</td><td>${pct(x.value, x.tol)}</td><td>${stat(x.status)}</td></tr>`).join("") + "</tbody></table>";
  return html;
}

function renderDetail() {
  const p = selected;
  $("dTitle").textContent = `Part ${p.id} · ${p.model}`;
  $("dBadge").innerHTML = resultBadge(p);
  $("dUnitWrap").classList.toggle("hidden", !p.mm_per_px);
  const fb = p.feedback ? esc(p.feedback.replace("_", " ")) : "–";
  $("dSummary").innerHTML = [
    ["Time", esc((p.time || "").replace("T", " ").slice(0, 19))], ["Part type", `${esc(p.model)} · version ${p.model_version ?? "–"}`],
    ["Result", `${esc(p.status)}${p.unsure ? " · unsure" : ""}`], ["Reason", esc(p.reason || "–")],
    ["Closest to the limit", p.margin != null && ["OK", "NOK"].includes(p.status) ? `${p.margin > 2 ? "> 200" : Math.round(p.margin * 100)} % of the decision level` : "–"],
    ["Pictures", esc(p.shots || "–")], ["Scale", p.mm_per_px ? `${p.mm_per_px.toFixed(4)} mm/px` : "pixels (camera not calibrated)"],
    ["Supervisor", fb], ["Inspection time", p.duration_ms != null ? `${Math.round(p.duration_ms)} ms` : "–"],
  ].map(([k, v]) => `<span>${k}</span><span>${v}</span>`).join("");
  $("dDefectsWrap").classList.toggle("hidden", !(p.defects || []).length);
  $("dDefects").innerHTML = (p.defects || []).map((d) => `<li><b>${esc(d.label)}</b> ${esc(d.detail || "")}</li>`).join("");
  $("dMeasure").innerHTML = measurementTables(p.methods || []);
  $("dScores").innerHTML = (p.methods || []).length ? `<table class="p-scores"><thead><tr><th>Method</th>
      <th title="Score relative to the method's tolerance (100 % = at the limit)">Score</th><th>Decides alone at</th></tr></thead><tbody>` +
    p.methods.map((m) => `<tr class="${m.decisive ? "dec" : ""}"><td>${esc(m.label)}</td>
      <td class="num">${m.score > 9.99 ? "> 999" : Math.round(m.score * 100)} %</td><td class="num">${Math.round(m.standalone * 100)} %</td></tr>`).join("") +
    "</tbody></table>" : "";
}

async function show(id) {
  const r = await fetch(`api/parts/${id}`);
  if (!r.ok) return;
  selected = await r.json();
  stopMarking();
  document.querySelectorAll("#pRows tr").forEach((tr) => tr.classList.toggle("sel", +tr.dataset.id === id));
  $("pDetail").classList.remove("hidden");
  document.body.classList.add("p-noscroll");
  renderDetail();
  const img = $("dImg");
  $("dNoImg").textContent = "";
  img.onload = () => { $("dImgWrap").classList.remove("hidden"); $("dActions").classList.remove("hidden"); };
  img.onerror = () => {
    $("dImgWrap").classList.add("hidden");
    $("dActions").classList.add("hidden");
    $("dNoImg").textContent = "Picture not kept – OK parts are only kept while they are in the recent history " +
      "(or with storage.save_ok_images). The measured values are below.";
  };
  img.src = `api/parts/${id}/marked.img?t=${Date.now()}`;
  $("dOrig").href = `api/parts/${id}/original.img`;
  const i = rows.findIndex((x) => x.id === id);
  $("dPrev").disabled = i <= 0; $("dNext").disabled = i < 0 || i >= rows.length - 1;
}
function closeDetail() { $("pDetail").classList.add("hidden"); document.body.classList.remove("p-noscroll"); stopMarking(); }
function step(d) {
  const i = rows.findIndex((x) => x.id === selected?.id);
  if (i >= 0 && rows[i + d]) show(rows[i + d].id);
}

// ---------------------------------------------------------------- marking a defect (drag a box)
function startMarking() {
  const img = $("dImg"), cv = $("dCanvas");
  cv.width = img.naturalWidth; cv.height = img.naturalHeight;
  cv.classList.remove("hidden");
  $("dMarkBox").classList.remove("hidden");
  $("dActions").classList.add("hidden");
  box = null; draw();
}
function stopMarking() {
  $("dCanvas").classList.add("hidden");
  $("dMarkBox").classList.add("hidden");
  if (selected) $("dActions").classList.remove("hidden");
  box = null; drag = null; $("dSave").disabled = true; $("dBoxInfo").textContent = "";
}
function point(e) {
  const cv = $("dCanvas"), r = cv.getBoundingClientRect(), t = e.touches ? e.touches[0] : e;
  return [(t.clientX - r.left) * cv.width / r.width, (t.clientY - r.top) * cv.height / r.height];
}
function draw() {
  const cv = $("dCanvas"), g = cv.getContext("2d");
  g.clearRect(0, 0, cv.width, cv.height);
  if (!box) return;
  g.lineWidth = Math.max(2, cv.width / 320);
  g.strokeStyle = "#f2c230"; g.setLineDash([8, 5]);
  g.strokeRect(box[0], box[1], box[2], box[3]);
  g.fillStyle = "rgba(242, 194, 48, .18)"; g.fillRect(box[0], box[1], box[2], box[3]);
}
function onDown(e) { e.preventDefault(); drag = point(e); box = [drag[0], drag[1], 0, 0]; draw(); }
function onMove(e) {
  if (!drag) return;
  e.preventDefault();
  const [x, y] = point(e);
  box = [Math.min(x, drag[0]), Math.min(y, drag[1]), Math.abs(x - drag[0]), Math.abs(y - drag[1])];
  draw();
}
function onUp() {
  if (!drag) return;
  drag = null;
  const okBox = box && box[2] > 3 && box[3] > 3;
  $("dSave").disabled = !okBox;
  $("dBoxInfo").textContent = okBox ? `box ${Math.round(box[2])} × ${Math.round(box[3])} px` : "drag a larger box";
}

async function unlock() {
  if (setupToken) return true;
  $("pinModal").classList.remove("hidden"); $("pinInput").value = ""; $("pinInput").focus();
  return new Promise((resolve) => {
    $("pinCancel").onclick = () => { $("pinModal").classList.add("hidden"); resolve(false); };
    $("pinOk").onclick = async () => {
      try {
        const r = await api("api/setup/unlock", "POST", { pin: $("pinInput").value });
        setupToken = r.token || ""; try { sessionStorage.setItem("qc-setup", setupToken); } catch (e) {}
        $("pinModal").classList.add("hidden"); resolve(true);
      } catch (e) { /* toast shown by api() */ }
    };
    $("pinInput").onkeydown = (e) => { if (e.key === "Enter") $("pinOk").click(); };
  });
}

async function save() {
  const label = $("dLabel").value.trim();
  if (!label) return toast("Please give the defect a name.");
  if (!box || !(await unlock())) return;
  $("dSave").disabled = true;
  try {
    const r = await api(`api/parts/${selected.id}/mark`, "POST", { box: box.map((v) => Math.round(v * 10) / 10), label });
    const rule = r.rule;
    toast(rule.detected_before ? `“${rule.label}” was already detected – defects there are now called by this name`
      : rule.factor ? `“${rule.label}” learned – that place is checked ${rule.factor}× more strictly`
      : `“${rule.label}” could not be told apart from good parts at that place – kept as a test part`, rule.factor || rule.detected_before ? "ok" : undefined);
    stopMarking();
  } catch (e) {
    $("dSave").disabled = false;
    if (/locked|PIN/i.test(e.message || "")) { setupToken = ""; try { sessionStorage.removeItem("qc-setup"); } catch (x) {} }
  }
}

// ---------------------------------------------------------------- charts sheet
let sheet = "parts";
function chartQuery() {
  return new URLSearchParams({ model: $("fModel").value || "", batch: $("fBatch").value || "all" }).toString();
}
async function loadCharts() {
  const q = chartQuery();
  const [stats, ...svgs] = await Promise.all([
    fetch(`api/parts/stats?${q}`).then((r) => r.json()),
    ...["results", "defects", "timeline"].map((n) => fetch(`api/parts/charts/${n}.svg?${q}`).then((r) => r.text())),
  ]);
  const t = stats.by_model.reduce((a, r) => ({ total: a.total + r.total, ok: a.ok + r.ok, nok: a.nok + r.nok, unsure: a.unsure + r.unsure }),
                                  { total: 0, ok: 0, nok: 0, unsure: 0 });
  const judged = t.ok + t.nok + t.unsure;
  $("cCounts").innerHTML = `<div><b>${t.total}</b>parts</div><div class="ok"><b>${t.ok}</b>OK</div>` +
    `<div class="nok"><b>${t.nok}</b>NOK</div><div class="unsure"><b>${t.unsure}</b>unsure</div>` +
    `<div><b>${judged ? (100 * t.nok / judged).toFixed(1) : "–"} %</b>NOK rate</div>`;
  [["chResults", "dlResults"], ["chDefects", "dlDefects"], ["chTimeline", "dlTimeline"]].forEach(([box, dl], i) => {
    $(box).innerHTML = svgs[i];  // SVG made by the server from the database (no user markup)
    $(dl).href = `api/parts/charts/${["results", "defects", "timeline"][i]}.svg?${q}`;
  });
}
function showSheet(name) {
  sheet = name;
  document.querySelectorAll(".p-sheets button").forEach((b) => b.classList.toggle("on", b.dataset.sheet === name));
  document.querySelectorAll("[data-sheet-pane]").forEach((p) => p.classList.toggle("hidden", p.dataset.sheetPane !== name));
  $("fStatus").disabled = name === "charts";  // the charts always show every result
  try { localStorage.setItem("qc-sheet", name); } catch (e) {}
  if (name === "charts") loadCharts(); else load();
}
document.querySelectorAll(".p-sheets button").forEach((b) => { b.onclick = () => showSheet(b.dataset.sheet); });

// ---------------------------------------------------------------- wiring
$("pRows").onclick = (e) => { const tr = e.target.closest("tr[data-id]"); if (tr) show(+tr.dataset.id); };
for (const id of ["fModel", "fStatus", "fBatch"]) $(id).onchange = () => (sheet === "charts" ? loadCharts() : load());
$("pMore").onclick = () => load(true);
$("dMark").onclick = startMarking;
$("dCancel").onclick = stopMarking;
$("dSave").onclick = save;
$("dBack").onclick = closeDetail;
$("dPrev").onclick = () => step(-1);
$("dNext").onclick = () => step(1);
$("dUnit").onchange = renderDetail;
document.addEventListener("keydown", (e) => {
  if ($("pDetail").classList.contains("hidden") || e.target.tagName === "INPUT") return;
  if (e.key === "Escape") closeDetail();
  if (e.key === "ArrowLeft") step(-1);
  if (e.key === "ArrowRight") step(1);
});
const cv = $("dCanvas");
cv.addEventListener("mousedown", onDown); cv.addEventListener("mousemove", onMove); window.addEventListener("mouseup", onUp);
cv.addEventListener("touchstart", onDown, { passive: false }); cv.addEventListener("touchmove", onMove, { passive: false });
window.addEventListener("touchend", onUp);

(async () => {
  await loadFilters();
  let start = "parts";
  try { start = localStorage.getItem("qc-sheet") || "parts"; } catch (e) {}
  showSheet(start === "charts" ? "charts" : "parts");
  // the current batch grows while parts are inspected – refresh unless a part is open
  setInterval(async () => {
    if ($("fBatch").value !== "current" || !$("pDetail").classList.contains("hidden") || document.hidden) return;
    const before = rows[0]?.id;
    if (sheet === "charts") await loadCharts();
    else await load();
    if (sheet === "parts" && rows[0]?.id !== before) loadFilters();
  }, 3000);
})();
