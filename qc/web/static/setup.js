// Setup area (PIN): live view with scores, history, models (sensitivity, report), camera/focus, drift, simulator.
// ---------------------------------------------------------------- tabs
document.querySelectorAll(".tabs button").forEach((b) => b.onclick = () => {
  document.querySelectorAll(".tabs button").forEach((x) => x.classList.toggle("on", x === b));
  document.querySelectorAll("[data-pane]").forEach((p) => p.classList.toggle("hidden", p.dataset.pane !== b.dataset.tab));
  try { localStorage.setItem("qc-tab", b.dataset.tab); } catch (e) {}
});
try { const t = localStorage.getItem("qc-tab"); if (t) document.querySelector(`.tabs button[data-tab="${t}"]`)?.click(); } catch (e) {}


function showConfigStatus(message, level = "ok") {
  const el = $("configStatus");
  if (!el) return;
  el.textContent = message;
  el.className = "meta " + (level === "ok" ? "good" : "bad");
  el.classList.remove("hidden");
  clearTimeout(window._configStatusTimer);
  window._configStatusTimer = setTimeout(() => el.classList.add("hidden"), 8000);
}

// ---------------------------------------------------------------- result
function showResult(r) {
  if (!r) return;
  shownResult = r;
  $("resBadge").className = "badge " + r.status;
  $("resBadge").textContent = r.status === "NO_PART" ? "no part" : r.status;
  $("resTitle").textContent = `Model: ${r.model}`;
  const gt = r.ground_truth ? ` · Expected: ${r.ground_truth}` : "";
  $("resMeta").textContent = `#${r.image_id} · ${r.timestamp.replace("T", " ").slice(0, 19)} · ${r.time_ms} ms${gt}`;
  $("resShots").innerHTML = (r.shots || []).length > 1 ? r.shots.map((s) => `<span class="${s}">${s === "NO_PART" ? "–" : s}</span>`).join("") : "";
  $("resImgs").innerHTML = r.has_image ? `<div class="imgs"><img src="api/results/${r.image_id}/overlay.jpg" alt="">
      <img src="api/results/${r.image_id}/detail.jpg" alt=""></div>` : "";
  $("resDefects").innerHTML = r.defects.map((d) =>
    `<li><b>${esc(d.label)}</b> <span class="d">– ${esc(d.detail)} (${esc(opts.methods[d.method] || d.method)})</span></li>`).join("");
  $("resScores").innerHTML = r.methods.map((m) => {
    const w = Math.min(100, m.score * 50);
    const cls = m.decisive ? "bad" : m.score >= 1 ? "over" : "";
    const marks = `<b style="left:50%"></b>` + (m.standalone > 1 ? `<b style="left:${Math.min(99, m.standalone * 50)}%"></b>` : "");
    const note = m.score >= 1 && !m.decisive ? `<div class="note">below its stand-alone level ${m.standalone} – not confirmed by a 2nd method</div>` : "";
    return `<span>${esc(m.label)}${note}</span><div class="bar"><i class="${cls}" style="width:${w}%"></i>${marks}</div><span>${m.score.toFixed(2)}</span>`;
  }).join("");
  const canFb = r.status === "OK" || r.status === "NOK";
  $("feedback").classList.toggle("hidden", !canFb);
  if (canFb) {
    $("fbWrong").textContent = r.status === "NOK" ? "✗ Within tolerance – accept as OK (learn)" : "✗ Was NOK – missed defect";
    const f = FB[r.feedback];
    $("fbState").textContent = f ? f[0] : "";
    $("fbState").className = "fb " + (f ? f[1] : "");
  }
}

async function sendFeedback(correct) {
  const r = shownResult; if (!r) return;
  const verdict = correct ? r.status.toLowerCase() : (r.status === "NOK" ? "ok" : "nok");
  const res = await api(`api/results/${r.image_id}/feedback`, "POST", { verdict });
  r.feedback = res.outcome;
  showResult(r); loadHistory(); lastModelsKey = "";
  if (res.outcome === "false_alarm" && res.waiting) toast(`Accepted – ${res.waiting} part(s) waiting for the next model update`, "ok");
}
$("fbCorrect").onclick = () => sendFeedback(true);
$("fbWrong").onclick = () => sendFeedback(false);

// ---------------------------------------------------------------- render
function render(s) {
  status = s;
  $("mode").textContent = MODE[s.mode] || s.mode;
  $("mode").className = "pill " + s.mode;
  $("cam").textContent = `${s.camera} · ${s.fps} fps`;
  $("activeModel").textContent = s.model ? `Model: ${s.model.name}` : "no model loaded";
  $("scalePill").textContent = s.mm_per_px ? `${s.mm_per_px.toFixed(4)} mm/px` : "scale: px";
  $("scalePill").className = "pill " + (s.mm_per_px ? "good" : "");
  const dw = s.drift.warnings;
  $("driftPill").textContent = `Drift: ${dw.length} warning${dw.length > 1 ? "s" : ""}`;
  $("driftPill").className = "pill warn" + (dw.length ? "" : " hidden");
  const banner = dw.map((w) => "Image quality drift: " + w + " – check lighting/camera.");
  $("banner").innerHTML = banner.map((b) => `<div>⚠ ${esc(b)}</div>`).join("");
  $("banner").classList.toggle("hidden", !banner.length);

  $("triggerHint").textContent = s.continuous
    ? (s.mode === "idle" ? "Trigger inactive (start learning or inspection mode first)"
      : s.trigger_mode === "manual" ? "Manual check – lay a part under the camera and press “Manual capture”"
      : s.armed ? (s.trigger_mode === "still" ? "Trigger armed – waiting for a part to stop in the centre" : "Trigger armed – waiting for the next part")
      : "Part captured – waiting until it leaves the image")
    : "Image folder: automatic in inspection mode, click to capture in learning mode";
  $("btnCapture").disabled = !["learning", "inspecting"].includes(s.mode);

  const c = s.counts, total = c.OK + c.NOK, f = s.feedback;
  $("cOK").textContent = c.OK; $("cNOK").textContent = c.NOK;
  $("cRate").textContent = total ? `${(100 * c.NOK / total).toFixed(1)} %` : "–";
  const rev = f.confirmed + f.false_alarm + f.missed;
  $("fbStats").textContent = rev ? `Supervisor review of ${rev} result(s): ${f.confirmed} confirmed, ${f.false_alarm} false alarm(s), ` +
    `${f.missed} missed defect(s) → ${(100 * f.confirmed / rev).toFixed(0)} % correct` : "No supervisor review yet – use “Supervisor check” below a result.";

  $("inspInfo").textContent = `Always ${s.settings.shots_per_part} images per part with majority vote; the further images are only `
    + `evaluated when the first one is not clearly good. Rotation search: ${s.settings.rotation_search}. Methods and tolerances: config.json → "method".`;
  const cst = s.camera_state || {};
  $("camInfo").textContent = (s.camera_info || s.camera) + (cst.exposure_us ? ` · now: exposure ${(cst.exposure_us / 1000).toFixed(2)} ms, gain ${(+cst.gain).toFixed(2)}` : "")
    + ` · zoom ${cst.zoom}× · belt axis ${cst.axis}` + (cst.auto ? " (automatic camera profile of this part)" : "");
  if (document.activeElement !== $("beltAxis")) $("beltAxis").value = cst.axis || "x";
  if (document.activeElement !== $("trigMode")) $("trigMode").value = s.trigger_mode || "pass";
  renderCalib(s.calibration);
  for (const id of ["beltAxis", "trigMode"]) {
    $(id).disabled = s.mode !== "idle";
    $(id).title = s.mode !== "idle" ? "Stop the inspection / teach-in first" : "";
  }
  const fa = s.focus_assist;
  $("btnFocus").textContent = fa ? "Focus assistant off" : "Focus assistant on";
  $("btnFocus").className = fa ? "" : "primary";
  $("focusVal").textContent = fa ? `sharpness ${fa.value.toFixed(0)} · best ${fa.best.toFixed(0)} · ${fa.best ? Math.round(100 * fa.value / fa.best) : 0} %` : "";
  $("driftRows").innerHTML = s.drift.rows.length ? s.drift.rows.map((r) => `<tr><td>${esc(r.label)}</td><td>${r.reference}</td>
      <td>${r.current}</td><td class="${r.warning ? "warn" : ""}">${esc(r.deviation)}${r.warning ? " ⚠" : ""}</td></tr>`).join("")
    : `<tr><td colspan="4" class="hint">No data yet – inspect some parts.</td></tr>`;

  $("simCard").classList.toggle("hidden", !s.sim);
  $("gtHead").classList.toggle("hidden", !s.sim);
  if (s.sim && document.activeElement?.closest("#simCard") == null) {
    $("simLight").value = s.sim.lighting; $("simPart").value = s.sim.part_type; $("simAngle").value = s.sim.any_angle ? "1" : "0";
    $("simRate").value = s.sim.defect_rate; $("simRateVal").textContent = Math.round(s.sim.defect_rate * 100) + " %";
  }
  $("msgs").innerHTML = s.messages.map((m) => `<div class="${m.level}">${m.t} · ${esc(m.text)}</div>`).join("");

  if (s.last_result && s.last_result.image_id !== lastImageId && !selectedResult) {
    lastImageId = s.last_result.image_id; showResult(s.last_result); loadHistory();
  }
  const imp = s.improvement || {};
  const key = (s.model?.slug || "") + s.mode + JSON.stringify(s.model?.sensitivity || {}) + (s.model?.version ?? "")
    + imp.running + (imp.last?.time || "") + (s.feedback.false_alarm + s.feedback.missed + s.feedback.confirmed);
  if (key !== lastModelsKey && view === "expert") { lastModelsKey = key; loadModels(); loadArchives(); }
}

async function loadHistory() {
  const h = await (await fetch("api/results")).json();
  $("history").innerHTML = h.map((r, i) => {
    const f = FB[r.feedback];
    return `<tr data-i="${i}">
      <td>${r.timestamp.slice(11, 19)}</td><td><span class="tag ${r.status}">${r.status}</span></td>
      <td>${esc(r.defects.map((d) => d.label).join(", "))}</td>
      <td>${f ? `<span class="fb ${f[1]}">${f[0]}</span>` : ""}</td>
      <td class="${status?.sim ? "" : "hidden"}">${esc(r.ground_truth || "")}</td><td>${r.time_ms.toFixed(0)}</td></tr>`;
  }).join("");
  $("history").onclick = (e) => {
    const tr = e.target.closest("tr"); if (!tr) return;
    selectedResult = h[+tr.dataset.i]; showResult(selectedResult);
    clearTimeout(window._selT); window._selT = setTimeout(() => { selectedResult = null; }, 30000);
  };
}

const fmtSize = (b) => b > 1048576 ? (b / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(b / 1024)) + " KB";
async function loadArchives() {
  const d = await (await fetch("api/archives")).json();
  $("archiveList").innerHTML = d.archives.map((a) => {
    const s = a.summary;
    const info = s ? `${s.inspected} parts · ${s.nok} NOK${s.nok_rate_percent != null ? ` (${s.nok_rate_percent} %)` : ""} · ` : "";
    return `<div class="a">
      <div><div class="n">${esc(a.file)}</div><div class="s">${info}${fmtSize(a.size_bytes)} · ${a.created.replace("T", " ")}</div></div>
      <div class="row"><a class="btn" href="api/archives/${encodeURIComponent(a.file)}" download>Download</a>
        <button class="danger" data-f="${esc(a.file)}">Delete</button></div></div>`;
  }).join("");
}
$("archiveList").addEventListener("click", async (e) => {
  const b = e.target.closest("button[data-f]"); if (!b) return;
  if (confirm(`Permanently delete the archive ${b.dataset.f}?`)) { await api(`api/archives/${encodeURIComponent(b.dataset.f)}`, "DELETE"); loadArchives(); }
});

// ---------------------------------------------------------------- models
async function loadModels() {
  const models = await (await fetch("api/models")).json();
  const active = status?.model?.slug;
  $("models").innerHTML = models.length ? models.map((m) => {
    const meth = m.methods.map((x) => esc(opts.methods[x] || x)).join(", ");
    const sens = m.methods.map((k) => `<span>${esc(opts.methods[k])}</span>
        <input type="range" min="0.5" max="2" step="0.05" value="${m.sensitivity[k] ?? 1}" data-sens="${k}" data-s="${m.slug}">
        <span id="sv-${m.slug}-${k}">×${(m.sensitivity[k] ?? 1).toFixed(2)}</span>`).join("");
    const excl = m.excluded.length ? ` · reference(s) ${m.excluded.map((i) => i + 1).join(", ")} left out` : "";
    return `<div class="m ${m.slug === active ? "active" : ""}">
      <div class="n">${esc(m.name)} <span class="hint">· version ${m.version}</span></div>
      <div class="s">${m.n_samples} references (${m.accepted} accepted by the operator)${excl} · ${meth}<br>comparison: ${esc(m.diff_representation)} · ML: ${esc(m.pca_representation)}
        · ${m.mm_per_px ? `${m.mm_per_px.toFixed(4)} mm/px` : "px"} · ${m.created.replace("T", " ")}</div>
      <div class="sens">${sens}</div>
      ${improvementCard(m)}
      ${rulesCard(m)}
      <div class="row" style="margin-top:8px">
        <button class="small" data-a="sens" data-s="${m.slug}">Save sensitivity</button>
        <button class="small" data-a="report" data-s="${m.slug}">Training report</button>
        <button class="small danger" data-a="delete" data-s="${m.slug}">Delete</button>
      </div></div>`;
  }).join("") : `<p class="hint">No models yet.</p>`;
}

// Continuous improvement (qc/learning.py): accepted parts waiting, test parts, version history
function rulesCard(m) {
  const rules = m.rules || [];
  if (!rules.length) return "";
  const what = (r) => r.detected_before ? "already detected – named" : r.factor ? `checked ${r.factor}× more strictly there` : "not separable – only named";
  return `<div class="hint" style="margin-top:8px"><b>Defects marked by hand</b> (Parts overview):</div>` + rules.map((r, i) =>
    `<div class="row" style="margin-top:2px"><span>${esc(r.label)}</span><span class="hint">${what(r)}</span>
       <button class="small" data-a="rule-del" data-s="${m.slug}" data-i="${i}">Remove</button></div>`).join("");
}

function improvementCard(m) {
  const running = status?.improvement?.running;
  const hist = (m.history || []).slice(-5).reverse().map((h) => `<div class="res good">v${h.version_after} · ${h.time.replace("T", " ").slice(0, 16)}
      · ${h.accepted_parts} accepted part(s) learned · test parts ${h.known_bad_still_detected}/${h.known_bad_checked} still detected
      ${h.still_nok.length ? ` · <span style="color:var(--warn)">${h.still_nok.length} still NOK</span>` : ""}</div>`).join("");
  const last = status?.improvement?.last;
  const rejected = last && !last.released && last.model === m.name
    ? `<div class="res bad">✗ ${last.time.replace("T", " ").slice(0, 16)}: update rejected – ${esc(last.reasons.join(" "))}</div>` : "";
  return `<div class="sl"><b>Continuous improvement</b> · ${m.waiting} accepted part(s) waiting · ${m.known_bad} test part(s) (confirmed defective)
    ${running ? `<div class="res">⟳ update running …</div>` : ""}${rejected}${hist}
    <div class="row" style="margin-top:6px">
      <button class="small ${m.waiting ? "primary" : ""}" data-a="update" data-s="${m.slug}" ${m.waiting && !running ? "" : "disabled"}
        title="Learn the accepted parts now – the new version is only used if every test part is still detected">Update now (+${m.waiting})</button>
      <button class="small" data-a="waiting" data-s="${m.slug}" ${m.waiting ? "" : "disabled"}>Show accepted parts</button>
      ${m.has_previous ? `<button class="small" data-a="undo" data-s="${m.slug}" title="Back to the previous version (can be undone the same way)">Undo last update</button>` : ""}
    </div><div class="thumbs hidden" id="w-${m.slug}"></div></div>`;
}

// thumbnails need the setup token → fetched with headers and shown as blob URLs
async function showWaiting(slug) {
  const box = $(`w-${slug}`), parts = await api(`api/models/${slug}/waiting`);
  box.innerHTML = parts.map((p) => `<figure style="margin:0"><img data-n="${esc(p.name)}" alt="">
    <figcaption class="hint">${esc((p.defects || []).join(", ") || p.result)}<br>
    <button class="small danger" data-a="discard" data-s="${slug}" data-n="${esc(p.name)}">Discard</button></figcaption></figure>`).join("");
  box.classList.remove("hidden");
  for (const img of box.querySelectorAll("img")) {
    const r = await fetch(`api/models/${slug}/waiting/${encodeURIComponent(img.dataset.n)}.png`, { headers: headers() });
    if (r.ok) img.src = URL.createObjectURL(await r.blob());
  }
}

$("models").addEventListener("input", (e) => {
  const i = e.target.closest("input[data-sens]"); if (!i) return;
  $(`sv-${i.dataset.s}-${i.dataset.sens}`).textContent = "×" + (+i.value).toFixed(2);
});
$("models").addEventListener("click", async (e) => {
  const b = e.target.closest("button"); if (!b) return;
  const slug = b.dataset.s;
  if (b.dataset.a === "report") {
    const r = await api(`api/models/${slug}`);
    $("report").textContent = (r.warnings.length ? "Warnings:\n- " + r.warnings.join("\n- ") + "\n\n" : "") + JSON.stringify(r.report, null, 2);
    $("report").classList.remove("hidden");
  } else if (b.dataset.a === "sens") {
    const vals = {};
    b.closest(".m").querySelectorAll("input[data-sens]").forEach((i) => vals[i.dataset.sens] = +i.value);
    await api(`api/models/${slug}/sensitivity`, "POST", vals); toast("Sensitivity saved", "ok");
  } else if (b.dataset.a === "update") {
    await api(`api/models/${slug}/update`, "POST"); toast("Model update started – see Messages", "ok");
  } else if (b.dataset.a === "waiting") {
    showWaiting(slug);
  } else if (b.dataset.a === "discard" && confirm("Discard this accepted part? It will not be learned.")) {
    await api(`api/models/${slug}/waiting/${encodeURIComponent(b.dataset.n)}`, "DELETE"); lastModelsKey = "";
  } else if (b.dataset.a === "undo" && confirm("Go back to the previous version of this model? (This can be undone the same way.)")) {
    await api(`api/models/${slug}/undo`, "POST"); lastModelsKey = ""; toast("Previous version restored", "ok");
  } else if (b.dataset.a === "rule-del" && confirm("Remove this marked defect? The place is then checked as before.")) {
    await api(`api/models/${slug}/rules/${b.dataset.i}`, "DELETE"); lastModelsKey = "";
  } else if (b.dataset.a === "delete" && confirm("Really delete this model?")) {
    await api(`api/models/${slug}`, "DELETE"); lastModelsKey = "";
  }
});

// ---------------------------------------------------------------- camera calibration
function renderCalib(c) {
  if (!c) return;
  $("calSupport").textContent = c.supported ? "" : "(only for USB cameras)";
  for (const id of ["calView", "calLensBtn", "calScaleBtn", "calFlatBtn", "calRemove"]) $(id).disabled = !c.supported;
  $("calLens").textContent = c.lens ? `corrected – error ${c.lens.rms_px.toFixed(2)} px (${c.lens.views} pictures)` : "not corrected";
  $("calFlat").textContent = c.flat ? "recorded" : "not recorded";
  $("calScale").textContent = c.mm_per_px ? `${c.mm_per_px.toFixed(4)} mm per camera pixel` : "not measured (dimensions in px)";
  const v = c.session;
  $("calViews").textContent = v.views ? `${v.views} picture(s), at least ${v.needed} – picture area covered ${Math.round(v.coverage * 100)} %` : "";
  $("calLensBtn").disabled = !c.supported || v.views < v.needed;
}
async function calib(action, extra = {}) {
  const square = +$("calSquare").value;
  const r = await api(`api/calibration/${action}`, "POST", { square_mm: square, ...extra });
  renderCalib(r.calibration);
  return r;
}
$("calView").onclick = () => calib("view").then(() => toast("Board found – next position", "ok"));
$("calLensBtn").onclick = () => calib("lens").then((r) => toast(`Lens corrected (error ${r.calibration.lens.rms_px.toFixed(2)} px)`, "ok"));
$("calScaleBtn").onclick = () => calib("scale").then((r) => toast(`Scale: ${r.calibration.mm_per_px.toFixed(4)} mm/px`, "ok"));
$("calFlatBtn").onclick = () => calib("flat").then(() => toast("Flat field recorded", "ok"));
$("calRemove").onclick = () => confirm("Remove the whole camera calibration?") && calib("remove", { what: "all" });

// ---------------------------------------------------------------- actions
$("btnCapture").onclick = () => api("api/capture", "POST");
$("btnReset").onclick = () => api("api/counters/reset", "POST").then(() => { lastImageId = null; $("history").innerHTML = ""; });
$("btnFocus").onclick = () => api("api/focus", "POST", { on: !status.focus_assist });
$("trigMode").onchange = (e) => api("api/trigger-mode", "POST", { mode: e.target.value }).catch(() => { e.target.value = status.trigger_mode || "pass"; });
$("beltAxis").onchange = (e) => api("api/belt-axis", "POST", { axis: e.target.value }).catch(() => { e.target.value = status.camera_state?.axis || "x"; });
$("simLight").onchange = (e) => api("api/sim", "POST", { lighting: e.target.value });
$("simPart").onchange = (e) => api("api/sim", "POST", { part_type: e.target.value });
$("simAngle").onchange = (e) => api("api/sim", "POST", { any_angle: e.target.value === "1" });
$("simRate").oninput = (e) => $("simRateVal").textContent = Math.round(e.target.value * 100) + " %";
$("simRate").onchange = (e) => api("api/sim", "POST", { defect_rate: +e.target.value });


// ---------------------------------------------------------------- per-part tuning lab
// Industrial vision systems commonly keep inspection settings as per-part recipes/variants.
// This panel intentionally exposes the parameters that are useful for controlled experiments,
// while the model folder remains the source of truth and every change is persisted.
(function initTuningLab() {
  const tabs = document.querySelector(".tabs");
  const setupPane = document.querySelector('[data-pane="setup"]');
  if (!tabs || !setupPane || document.querySelector('[data-tab="tuning"]')) return;

  const tab = document.createElement("button");
  tab.dataset.tab = "tuning";
  tab.textContent = "Tuning Lab";
  tabs.appendChild(tab);

  const pane = document.createElement("div");
  pane.className = "col hidden";
  pane.dataset.pane = "tuning";
  pane.innerHTML = `
    <section class="card">
      <h2>Per-part tuning lab</h2>
      <p class="hint">Each part type is its own recipe. Change a value, save it, and test again with real or simulator parts.
        Runtime parameters take effect immediately. Changing the image representation rebuilds the model from its stored good references.
        Working resolution is deliberately locked here: to gain real detail, select the new resolution and teach the part in again.</p>
      <label class="settings">Part recipe
        <select id="tModel"></select>
      </label>
      <div id="tStatus" class="hint"></div>
    </section>

    <section class="card">
      <h2>Camera / FPS</h2>
      <p class="hint">Target FPS is the requested camera rate. Measured FPS is the rate actually delivered by the camera/pipeline. These values are independent of the browser preview FPS.</p>
      <div class="settings">
        <label>Target FPS <input type="number" id="tCameraFps" min="1" max="60" step="1"></label>
        <div id="tFpsStatus" class="hint">Measured: – fps</div>
      </div>
      <div class="row" style="margin-top:10px">
        <button class="primary" id="tApplyFps">Apply FPS live</button>
        <button id="tSaveFps">💾 Save FPS to config.json</button>
      </div>
      <p class="hint" id="tFpsNote"></p>
    </section>

    <section class="card">
      <h2>Image / localization</h2>
      <div class="settings">
        <label>Working resolution <select id="tWorkWidth">
          <option value="640">640 px</option><option value="800">800 px</option>
          <option value="960">960 px</option><option value="1280">1280 px</option>
        </select></label>
        <label>Detection blur <select id="tDetectionBlur">
          <option value="0">0 — off</option><option value="3">3 px</option><option value="5">5 px</option>
          <option value="7">7 px</option><option value="9">9 px</option><option value="11">11 px</option>
        </select></label>
        <label>Rotation search <select id="tRotation">
          <option value="full">Full 360°</option><option value="flip">Guided / flip</option><option value="off">Off</option>
        </select></label>
        <label>ECC datum <select id="tEcc">
          <option value="auto">Auto</option><option value="outline">Outline</option><option value="all">All pixels</option>
        </select></label>
      </div>
      <div class="row" style="margin-top:12px"><button class="primary" id="tApplyImage">Apply image/localization live</button><button id="tSaveImage">💾 Save image/localization</button></div><p class="hint" id="tImageNote"></p>
    </section>

    <section class="card">
      <h2>Representations</h2>
      <p class="hint">These are learned representations. Changing one rebuilds this part recipe from its stored references.</p>
      <div class="settings">
        <label>Diff representation <select id="tDiffRep"></select></label>
        <label>PCA representation <select id="tPcaRep"></select></label>
        <label>Decision rule <select id="tDecision"><option value="fusion">Fusion — require agreement unless a method is clearly decisive</option>
          <option value="or">OR — any method at threshold makes NOK</option></select></label>
      </div>
      <div class="row" style="margin-top:12px"><button class="primary" id="tApplyRep">Apply representations live</button><button id="tSaveRep">💾 Save representations</button></div><p class="hint" id="tRepNote"></p>
    </section>

    <section class="card">
      <h2>Diff / surface</h2>
      <div class="settings">
        <label>Diff blur <input type="number" id="tDiffBlur" min="1" max="31" step="2"></label>
        <label>Diff z threshold <input type="number" id="tDiffZ" min="0.5" max="50" step="0.1"></label>
        <label>Minimum defect area (px) <input type="number" id="tDiffArea" min="1" max="10000" step="1"></label>
      </div>
      <div class="row" style="margin-top:12px"><button class="primary" id="tApplyDiff">Apply Diff live</button><button id="tSaveDiff">💾 Save Diff</button></div><p class="hint" id="tDiffNote"></p>
    </section>

    <section class="card">
      <h2>Geometry / edge / PCA</h2>
      <div class="settings">
        <label>Geometry position tolerance (px) <input type="number" id="tGeoPos" min="0.1" max="100" step="0.1"></label>
        <label>Geometry diameter tolerance (%) <input type="number" id="tGeoDia" min="0.1" max="100" step="0.1"></label>
        <label>Edge position tolerance (px) <input type="number" id="tEdgeTol" min="0.05" max="20" step="0.05"></label>
        <label>Edge roughness tolerance (px) <input type="number" id="tEdgeRough" min="0.01" max="20" step="0.01"></label>
        <label>Edge band tolerance <input type="number" id="tEdgeBand" min="0.001" max="1" step="0.005"></label>
        <label>PCA margin <input type="number" id="tPcaMargin" min="0.1" max="10" step="0.05"></label>
        <label>PCA residual threshold <input type="number" id="tPcaResidual" min="0.001" max="2" step="0.01"></label>
      </div>
      <div class="row" style="margin-top:12px"><button class="primary" id="tApplyGEP">Apply Geometry/Edge/PCA live</button><button id="tSaveGEP">💾 Save Geometry/Edge/PCA</button></div><p class="hint" id="tGEPNote"></p>
    </section>

    <section class="card">
      <h2>Method stand-alone levels</h2>
      <p class="hint">1.0 means the method can decide at the normal threshold. Higher values make it less likely to decide alone.</p>
      <div class="settings">
        <label>Geometry <input type="number" id="tGeoStandalone" min="1" max="5" step="0.05"></label>
        <label>Edge <input type="number" id="tEdgeStandalone" min="1" max="5" step="0.05"></label>
        <label>PCA <input type="number" id="tPcaStandalone" min="1" max="8" step="0.05"></label>
      </div>
      <div class="row" style="margin-top:12px"><button class="primary" id="tApplyStandalone">Apply stand-alone live</button><button id="tSaveStandalone">💾 Save stand-alone levels</button></div><p class="hint" id="tStandaloneNote"></p>
      <div class="row" style="margin-top:12px"><button class="primary" id="tSave">Apply all sections live</button>
        <button id="tSaveConfig">💾 Save to config.json</button>
        <button id="tReload">Reload</button>
        <button id="tConfigReload">↻ Reload config.json live</button>
      </div>
      <p class="hint" id="tSaveNote"></p>
    </section>

    <section class="card">
      <h2>Experiment log</h2>
      <p class="hint">Save a measured test run here. Use TP/TN/FP/FN for a labelled batch; runtime is average ms/part.</p>
      <div class="settings">
        <label>Note <input type="text" id="tExpNote" maxlength="240" placeholder="e.g. real parts, burrs + scratches"></label>
        <div class="row">
          <label>TP <input type="number" id="tTP" min="0" step="1"></label>
          <label>TN <input type="number" id="tTN" min="0" step="1"></label>
          <label>FP <input type="number" id="tFP" min="0" step="1"></label>
          <label>FN <input type="number" id="tFN" min="0" step="1"></label>
          <label>Runtime ms <input type="number" id="tRT" min="0" step="0.1"></label>
        </div>
        <label>Comment <input type="text" id="tExpComment" maxlength="500" placeholder="What changed / what did you observe?"></label>
      </div>
      <div class="row" style="margin-top:10px"><button id="tSaveExp">Save experiment snapshot</button></div>
      <div id="tExperiments" style="margin-top:10px"></div>
    </section>
  `;
  setupPane.parentNode.insertBefore(pane, setupPane);

  const reps = ["norm","gray","clahe","edges","scharr","canny","binary","adaptive","lab_l","lab_ab","hsv_s","hsv_v"];
  const repLabels = {norm:"Normalized grayscale",gray:"Grayscale",clahe:"CLAHE",edges:"Sobel magnitude",
    scharr:"Scharr magnitude",canny:"Canny",binary:"Binary",adaptive:"Adaptive threshold",
    lab_l:"Lab L",lab_ab:"Lab a/b",hsv_s:"HSV saturation",hsv_v:"HSV value"};
  for (const id of ["tDiffRep","tPcaRep"]) {
    $(id).innerHTML = reps.map(r => `<option value="${r}">${repLabels[r]}</option>`).join("");
  }

  function setVal(id, v) { const el = $(id); if (el) el.value = v; }
  function n(id) { return +$(id).value; }
  let currentSlug = "";

  async function loadTuning(slug) {
    if (!slug) return;
    currentSlug = slug;
    const d = await api(`api/models/${encodeURIComponent(slug)}/tuning`);
    const t = d.tuning, l = t.localization, m = t.method;
    setVal("tCameraFps", status?.camera_fps_target ?? 20); setVal("tWorkWidth", l.work_width); setVal("tDetectionBlur", l.detection_blur);
    setVal("tRotation", l.rotation_search); setVal("tEcc", l.ecc_datum);
    setVal("tDiffRep", m.diff_representation); setVal("tPcaRep", m.pca_representation); setVal("tDecision", m.decision);
    setVal("tDiffBlur", m.diff_blur); setVal("tDiffZ", m.diff_z_threshold); setVal("tDiffArea", m.diff_min_area_px);
    setVal("tGeoPos", m.geometry_pos_tol_px); setVal("tGeoDia", m.geometry_dia_tol_ratio * 100);
    setVal("tEdgeTol", m.edge_tol_px); setVal("tEdgeRough", m.edge_rough_px); setVal("tEdgeBand", m.edge_band_tol);
    setVal("tPcaMargin", m.pca_margin); setVal("tPcaResidual", m.pca_residual_threshold);
    setVal("tGeoStandalone", m.geometry_standalone); setVal("tEdgeStandalone", m.edge_standalone); setVal("tPcaStandalone", m.pca_standalone);
    $( "tStatus").textContent = `${t.name} · recipe version ${t.version} · ${t.methods.join(", ")} · working ${l.work_width}px`;
    renderExperiments(d.experiments || []);
  }

  function renderExperiments(rows) {
    const box = $("tExperiments");
    box.innerHTML = rows.slice().reverse().map(r => {
      const x = r.results || {};
      const vals = ["tp","tn","fp","fn"].map(k => x[k] == null ? "–" : x[k]).join(" / ");
      const total = [x.tp,x.tn,x.fp,x.fn].every(v => v != null) ? (+x.tp + +x.tn + +x.fp + +x.fn) : 0;
      const precision = total && (+x.tp + +x.fp) ? (100 * +x.tp / (+x.tp + +x.fp)).toFixed(1) + "%" : "–";
      const recall = total && (+x.tp + +x.fn) ? (100 * +x.tp / (+x.tp + +x.fn)).toFixed(1) + "%" : "–";
      return `<div class="sl"><b>#${r.id}</b> · ${esc(r.time.replace("T"," "))}
        · ${esc(r.note || "unnamed")}<br>
        TP/TN/FP/FN: ${vals} · precision ${precision} · recall ${recall}
        ${x.runtime_ms != null ? ` · ${x.runtime_ms} ms` : ""}<br>
        <span class="hint">${esc(x.comment || "")}</span></div>`;
    }).join("") || '<div class="hint">No experiment snapshots yet.</div>';
  }

  async function refreshModels() {
    const models = await (await fetch("api/models")).json();
    $("tModel").innerHTML = models.map(m => `<option value="${esc(m.slug)}">${esc(m.name)}</option>`).join("");
    const preferred = currentSlug || status?.model?.slug || models[0]?.slug || "";
    if (preferred) { $("tModel").value = preferred; await loadTuning(preferred); }
  }

  tab.onclick = async () => {
    document.querySelectorAll(".tabs button").forEach(x => x.classList.toggle("on", x === tab));
    document.querySelectorAll("[data-pane]").forEach(p => p.classList.toggle("hidden", p !== pane));
    try { localStorage.setItem("qc-tab", "tuning"); } catch (e) {}
    await refreshModels();
  };

  $("tModel").onchange = () => loadTuning($("tModel").value);

  function sectionPayload(section) {
    const all = {work_width:n("tWorkWidth"),detection_blur:n("tDetectionBlur"),rotation_search:$("tRotation").value,ecc_datum:$("tEcc").value,diff_representation:$("tDiffRep").value,pca_representation:$("tPcaRep").value,decision:$("tDecision").value,diff_blur:n("tDiffBlur"),diff_z_threshold:n("tDiffZ"),diff_min_area_px:n("tDiffArea"),geometry_pos_tol_px:n("tGeoPos"),geometry_dia_tol_ratio:n("tGeoDia")/100,edge_tol_px:n("tEdgeTol"),edge_rough_px:n("tEdgeRough"),edge_band_tol:n("tEdgeBand"),pca_margin:n("tPcaMargin"),pca_residual_threshold:n("tPcaResidual"),geometry_standalone:n("tGeoStandalone"),edge_standalone:n("tEdgeStandalone"),pca_standalone:n("tPcaStandalone")};
    const groups={image:["work_width","detection_blur","rotation_search","ecc_datum"],rep:["diff_representation","pca_representation","decision"],diff:["diff_blur","diff_z_threshold","diff_min_area_px"],gep:["geometry_pos_tol_px","geometry_dia_tol_ratio","edge_tol_px","edge_rough_px","edge_band_tol","pca_margin","pca_residual_threshold"],standalone:["geometry_standalone","edge_standalone","pca_standalone"],all:Object.keys(all)};
    return Object.fromEntries(groups[section].map(k=>[k,all[k]]));
  }
  async function applySection(section, save) {
    if (!currentSlug) return;
    try {
      const r=await api("api/models/"+encodeURIComponent(currentSlug)+"/tuning","POST",Object.assign({},sectionPayload(section),{save_to_config:!!save}));
      const id={image:"tImageNote",rep:"tRepNote",diff:"tDiffNote",gep:"tGEPNote",standalone:"tStandaloneNote",all:"tSaveNote"}[section];
      $(id).textContent=(r.rebuilt?"Rezept neu aufgebaut – ":"")+(save
        ? "config.json gespeichert + verifiziert, live angewendet; Kamera neu gestartet."
        : "live angewendet.");
      if (save) showConfigStatus("✓ config.json geladen · Rezept verifiziert · Kamera neu gestartet", "ok");
      await loadTuning(currentSlug); lastModelsKey="";
    } catch(e) { showConfigStatus("✗ Speichern fehlgeschlagen: " + e.message, "bad"); }
  }
  $("tApplyImage").onclick=()=>applySection("image",false); $("tSaveImage").onclick=()=>applySection("image",true);
  $("tApplyRep").onclick=()=>applySection("rep",false); $("tSaveRep").onclick=()=>applySection("rep",true);
  $("tApplyDiff").onclick=()=>applySection("diff",false); $("tSaveDiff").onclick=()=>applySection("diff",true);
  $("tApplyGEP").onclick=()=>applySection("gep",false); $("tSaveGEP").onclick=()=>applySection("gep",true);
  $("tApplyStandalone").onclick=()=>applySection("standalone",false); $("tSaveStandalone").onclick=()=>applySection("standalone",true);
  $("tApplyFps").onclick = async () => { const fps = n("tCameraFps"); try { await api("api/camera-fps", "POST", { fps }); $("tFpsNote").textContent = "Camera target changed to " + fps + " fps and is active live."; } catch (e) {} };

  $("tSaveFps").onclick = async () => {
    const fps = n("tCameraFps");
    try {
      const r = await api("api/camera-fps", "POST", { fps, save_to_config: true });
      $("tFpsNote").textContent = r.saved && r.verified
        ? "✓ " + fps + " fps saved, config.json verified and camera restarted."
        : "Applied live, but config.json was not verified.";
      showConfigStatus(r.saved && r.verified
        ? "✓ config.json geladen · FPS verifiziert · Kamera neu gestartet"
        : "⚠ FPS live, config.json nicht verifiziert", r.saved && r.verified ? "ok" : "bad");
    } catch (e) { showConfigStatus("✗ FPS speichern fehlgeschlagen: " + e.message, "bad"); }
  };


  $("tSave").onclick = async () => {
    if (!currentSlug) return;
    const payload = {
      work_width: n("tWorkWidth"), detection_blur: n("tDetectionBlur"), rotation_search: $("tRotation").value, ecc_datum: $("tEcc").value,
      diff_representation: $("tDiffRep").value, pca_representation: $("tPcaRep").value, decision: $("tDecision").value,
      diff_blur: n("tDiffBlur"), diff_z_threshold: n("tDiffZ"), diff_min_area_px: n("tDiffArea"),
      geometry_pos_tol_px: n("tGeoPos"), geometry_dia_tol_ratio: n("tGeoDia") / 100,
      edge_tol_px: n("tEdgeTol"), edge_rough_px: n("tEdgeRough"), edge_band_tol: n("tEdgeBand"),
      pca_margin: n("tPcaMargin"), pca_residual_threshold: n("tPcaResidual"),
      geometry_standalone: n("tGeoStandalone"), edge_standalone: n("tEdgeStandalone"), pca_standalone: n("tPcaStandalone")
    };
    const oldRep = $("tDiffRep").value;
    try {
      const r = await api(`api/models/${encodeURIComponent(currentSlug)}/tuning`, "POST", payload);
      $( "tSaveNote").textContent = r.rebuilt
        ? "Saved. The learned representation changed, so the recipe was rebuilt from its stored good references."
        : "Saved. Runtime parameters are active immediately.";
      await loadTuning(currentSlug);
      lastModelsKey = "";
    } catch (e) {}
  };

  $("tSaveConfig").onclick = async () => {
    if (!currentSlug) return;
    const payload = {
      work_width: n("tWorkWidth"), detection_blur: n("tDetectionBlur"), rotation_search: $("tRotation").value, ecc_datum: $("tEcc").value,
      diff_representation: $("tDiffRep").value, pca_representation: $("tPcaRep").value, decision: $("tDecision").value,
      diff_blur: n("tDiffBlur"), diff_z_threshold: n("tDiffZ"), diff_min_area_px: n("tDiffArea"),
      geometry_pos_tol_px: n("tGeoPos"), geometry_dia_tol_ratio: n("tGeoDia") / 100,
      edge_tol_px: n("tEdgeTol"), edge_rough_px: n("tEdgeRough"), edge_band_tol: n("tEdgeBand"),
      pca_margin: n("tPcaMargin"), pca_residual_threshold: n("tPcaResidual"),
      geometry_standalone: n("tGeoStandalone"), edge_standalone: n("tEdgeStandalone"), pca_standalone: n("tPcaStandalone"),
      save_to_config: true
    };
    try {
      const r = await api(`api/models/${encodeURIComponent(currentSlug)}/tuning`, "POST", payload);
      $("tSaveNote").textContent = r.saved && r.verified
        ? "✓ Saved to config.json, verified, applied live; camera restarted."
        : "Applied live, but config.json was not verified.";
      showConfigStatus(r.saved && r.verified
        ? "✓ config.json geladen · Tuning verifiziert · Kamera neu gestartet"
        : "⚠ Tuning live, config.json nicht verifiziert", r.saved && r.verified ? "ok" : "bad");
      await loadTuning(currentSlug);
      lastModelsKey = "";
    } catch (e) {}
  };

  $("tConfigReload").onclick = async () => {
    if (!currentSlug) return;
    try {
      const r = await api(`api/models/${encodeURIComponent(currentSlug)}/tuning/config-reload`, "POST");
      $("tSaveNote").textContent = r.rebuilt
        ? "✓ config.json reloaded, recipe rebuilt and camera restarted."
        : "✓ config.json reloaded, recipe applied and camera restarted.";
      showConfigStatus("✓ config.json geladen · Rezept aktiv · Kamera neu gestartet", "ok");
      await loadTuning(currentSlug);
      lastModelsKey = "";
    } catch (e) {}
  };

  $("tReload").onclick = () => loadTuning(currentSlug);
  $("tSaveExp").onclick = async () => {
    if (!currentSlug) return;
    const payload = {
      note: $("tExpNote").value,
      tp: $("tTP").value === "" ? null : n("tTP"), tn: $("tTN").value === "" ? null : n("tTN"),
      fp: $("tFP").value === "" ? null : n("tFP"), fn: $("tFN").value === "" ? null : n("tFN"),
      runtime_ms: $("tRT").value === "" ? null : n("tRT"), comment: $("tExpComment").value
    };
    const r = await api(`api/models/${encodeURIComponent(currentSlug)}/tuning/experiment`, "POST", payload);
    renderExperiments(r.experiments || []);
    toast("Experiment snapshot saved", "ok");
  };

  // Make the dynamic tab participate in the initial localStorage tab selection.
  setInterval(() => { const measured = status?.fps; const target = status?.camera_fps_target; $("tFpsStatus").textContent = measured == null ? "Measured: – fps" : "Measured: " + Number(measured).toFixed(1) + " fps · target " + Number(target ?? 0).toFixed(1); }, 500);

  const initial = (() => { try { return localStorage.getItem("qc-tab"); } catch (e) { return null; } })();
  if (initial === "tuning") tab.click();
})();
