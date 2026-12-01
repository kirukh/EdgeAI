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

async function show(id) {
  const r = await fetch(`api/parts/${id}`);
  if (!r.ok) return;
  selected = await r.json();
  stopMarking();
  document.querySelectorAll("#pRows tr").forEach((tr) => tr.classList.toggle("sel", +tr.dataset.id === id));
  $("dTitle").textContent = `Part ${selected.id} · ${selected.model}`;
  $("dHint").textContent = `${(selected.time || "").replace("T", " ").slice(0, 19)} · ${selected.reason || selected.status}` +
    (selected.shots ? ` · shots ${selected.shots}` : "");
  const img = $("dImg");
  img.onload = () => { $("dImgWrap").classList.remove("hidden"); $("dActions").classList.remove("hidden"); };
  img.onerror = () => {
    $("dImgWrap").classList.add("hidden");
    $("dActions").classList.add("hidden");
    $("dHint").textContent += " · picture not kept (OK parts only while they are in the recent history)";
  };
  img.src = `api/parts/${id}/marked.img?t=${Date.now()}`;
  $("dOrig").href = `api/parts/${id}/original.img`;
  $("dDefects").innerHTML = (selected.defects || []).map((d) => `<li><b>${esc(d.label)}</b> ${esc(d.detail || "")}</li>`).join("");
  $("dScores").innerHTML = (selected.methods || []).length ? `<table class="p-scores"><thead><tr><th>Method</th>
      <th title="Score relative to the method's tolerance (100 % = at the limit)">Score</th><th>Decides alone at</th></tr></thead><tbody>` +
    selected.methods.map((m) => `<tr class="${m.decisive ? "dec" : ""}"><td>${esc(m.label)}</td>
      <td class="num">${m.score > 9.99 ? "> 999" : Math.round(m.score * 100)} %</td><td class="num">${Math.round(m.standalone * 100)} %</td></tr>`).join("") +
    "</tbody></table>" : "";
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

// ---------------------------------------------------------------- wiring
$("pRows").onclick = (e) => { const tr = e.target.closest("tr[data-id]"); if (tr) show(+tr.dataset.id); };
for (const id of ["fModel", "fStatus", "fBatch"]) $(id).onchange = () => load();
$("pMore").onclick = () => load(true);
$("dMark").onclick = startMarking;
$("dCancel").onclick = stopMarking;
$("dSave").onclick = save;
const cv = $("dCanvas");
cv.addEventListener("mousedown", onDown); cv.addEventListener("mousemove", onMove); window.addEventListener("mouseup", onUp);
cv.addEventListener("touchstart", onDown, { passive: false }); cv.addEventListener("touchmove", onMove, { passive: false });
window.addEventListener("touchend", onUp);

(async () => {
  await loadFilters();
  await load();
  // the current batch grows while parts are inspected – refresh unless a defect is being marked
  setInterval(async () => {
    if ($("fBatch").value !== "current" || !$("dCanvas").classList.contains("hidden") || document.hidden) return;
    const before = rows[0]?.id;
    await load();
    if (rows[0]?.id !== before) loadFilters();
  }, 3000);
})();
