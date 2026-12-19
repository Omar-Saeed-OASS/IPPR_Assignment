// Front end of the group prototype. One view at a time, chosen by the URL hash:
//   #remy, #aslam, #omar, #waled  -> that student's pipeline (6 images, validation, classification)
//   #all                          -> all organs on one slice
//   #classifier                   -> fixed offline evaluation of the group classifier

const $ = (id) => document.getElementById(id);
let META = null;
const state = { case: {}, slice: {} };        // chosen case and slice, per view (each student has their own test set)
let runId = 0;                                // ignore responses of runs that were superseded

const FEATURES = ["intensity_mean", "intensity_variance", "intensity_skewness", "area_ratio", "circularity",
                  "solidity", "glcm_contrast", "glcm_homogeneity", "glcm_energy", "glcm_correlation"];
const SLICE_NAME = { tumor: "Tumour slice", kidney: "Kidney slice" };

// ------------------------------------------------------------------ helpers
const fmt = (v, d = 3) => (v === null || v === undefined ? "–" : Number(v).toFixed(d));
const pct = (v) => (v === null || v === undefined ? "–" : (100 * v).toFixed(1) + "%");
const caseName = (c) => "Case " + Number(c.slice(5));
const student = (key) => META.students.find((s) => s.key === key);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function api(path, body) {
  const res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" },
                                         body: JSON.stringify(body) } : {});
  let data;
  try { data = await res.json(); } catch { throw new Error(`Server error (${res.status})`); }
  if (!res.ok) throw new Error(data.error || `Server error (${res.status})`);
  return data;
}

function fillSelect(sel, items, value) {
  sel.innerHTML = items.map((i) => `<option value="${esc(i.value)}">${esc(i.label)}</option>`).join("");
  if (value !== undefined) sel.value = value;
}

function segmented(container, value, onPick, available = ["kidney", "tumor"]) {
  container.innerHTML = Object.keys(SLICE_NAME).reverse().map((k) =>
    `<button type="button" data-v="${k}" class="${k === value ? "on" : ""}" ${available.includes(k) ? "" :
      'disabled title="This case has no separate slice of this kind"'}>${SLICE_NAME[k]}</button>`).join("");
  container.onclick = (e) => {
    const b = e.target.closest("button");
    if (!b || b.classList.contains("on")) return;
    container.querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b));
    onPick(b.dataset.v);
  };
}

function setImage(slot, src, alt, emptyText) {
  slot.innerHTML = src ? `<img src="${src}" alt="${esc(alt)}">` : `<div class="na">${esc(emptyText)}</div>`;
}

function table(el, cols, rows) {
  el.innerHTML = "<thead><tr>" + cols.map((c) => `<th class="${c.num ? "num" : ""}">${esc(c.label)}</th>`).join("") +
    "</tr></thead><tbody>" + rows.map((r) => `<tr class="${r._cls || ""}">` +
      cols.map((c) => `<td class="${c.num ? "num" : ""} ${c.cls ? c.cls(r) : ""}">${c.html ? c.html(r) : esc(c.get(r))}</td>`).join("") +
      "</tr>").join("") + "</tbody>";
}

document.addEventListener("click", (e) => {                       // click any image to enlarge it
  if (e.target.matches(".tile img")) {
    $("zoom").querySelector("img").src = e.target.src;
    $("zoom").hidden = false;
  }
});
$("zoom").onclick = () => ($("zoom").hidden = true);
document.addEventListener("keydown", (e) => { if (e.key === "Escape") $("zoom").hidden = true; });

// ------------------------------------------------------------------ routing
function route() {
  const key = location.hash.slice(1) || META.students[0].key;
  document.querySelectorAll("#tabs a").forEach((a) => a.classList.toggle("active", a.hash === "#" + key));
  $("view-student").hidden = !student(key);
  $("view-all").hidden = key !== "all";
  $("view-clf").hidden = key !== "classifier";
  if (student(key)) showStudent(key);
  else if (key === "all") showAll();
  else if (key !== "classifier") location.hash = META.students[0].key;
}

// ------------------------------------------------------------------ student view
let current = null;

function showStudent(key) {
  const s = student(key);
  current = key;
  $("s-name").textContent = s.name;
  $("s-organ").textContent = s.organ;
  $("s-organ").className = "badge " + s.organ;
  $("s-phase1").textContent = s.phase1;
  $("s-best").textContent = s.best;
  $("s-second").textContent = s.second || "Not provided (one segmentation algorithm only)";
  $("s-data").textContent = s.dataset_note;
  if (!state.case[key]) state.case[key] = s.cases[0]?.case;
  fillSelect($("s-case"), s.cases.map((c) => ({ value: c.case, label: caseName(c.case) })), state.case[key]);
  studentSlices();
  runStudent();
}

// Slice buttons: only the slices this case has (Omar's extraction skips a tumour slice equal to the kidney slice)
function studentSlices() {
  const key = current, s = student(key);
  const available = s.cases.find((c) => c.case === state.case[key])?.slices || [];
  let kind = state.slice[key] || s.default_slice;
  if (!available.includes(kind)) kind = available[0];
  state.slice[key] = kind;
  segmented($("s-slice"), kind, (v) => { state.slice[key] = v; runStudent(); }, available);
}

async function runStudent() {
  const key = current, s = student(key);
  const kind = state.slice[key] || s.default_slice;
  const id = ++runId;
  $("s-grid").classList.add("loading");
  $("s-status").className = "status busy";
  $("s-status").textContent = `Running ${s.name}'s pipeline…`;
  $("s-message").hidden = true;
  try {
    const r = await api("/api/run", { case: state.case[key], student: key, slice: kind });
    if (id !== runId) return;
    renderStudent(r);
    $("s-status").className = "status";
    $("s-status").textContent = r.error ? "" : `${caseName(r.case)} · ${SLICE_NAME[r.slice]} · ${r.seconds.toFixed(1)} s`;
  } catch (e) {
    if (id !== runId) return;
    $("s-status").className = "status";
    $("s-status").textContent = "";
    showMessage(e.message, true);
  } finally {
    if (id === runId) $("s-grid").classList.remove("loading");
  }
}

function showMessage(text, isError = false) {
  $("s-message").textContent = text;
  $("s-message").className = "message" + (isError ? " error" : "");
  $("s-message").hidden = false;
}

function renderStudent(r) {
  const s = r.student, im = r.images;
  const failed = r.error ? "Pipeline did not run on this slice" : "Empty";
  const none2 = s.second ? failed : "Not provided (one algorithm only)";
  const noGt = `No ${s.organ} on this slice`;
  const slot = (k) => document.querySelector(`#s-grid [data-img="${k}"]`);

  setImage(slot("original"), im.original, "Original", "");
  setImage(slot("best"), im.best, "Best mask", failed);
  setImage(slot("second"), im.second, "Second-best mask", none2);
  setImage(slot("gt"), im.gt, "Ground truth", noGt);
  setImage(slot("overlay_best"), im.overlay_best, "Overlay best", failed);
  setImage(slot("overlay_second"), im.overlay_second, "Overlay second best", none2);
  document.querySelector('[data-cap="best"]').textContent = s.best;
  document.querySelector('[data-cap="second"]').textContent = s.second || "–";
  document.querySelector('[data-cap="gt"]').textContent = s.gt_rule;
  const dice = (m) => (m && m.dice !== undefined && m.dice !== null ? `Dice ${fmt(m.dice)}` : "");
  document.querySelector('[data-dice="best"]').textContent = dice(r.metrics.best);
  document.querySelector('[data-dice="second"]').textContent = dice(r.metrics.second);

  if (r.error) showMessage(r.error);
  else if (!r.has_gt) showMessage(`There is no ${s.organ} in the ground truth of this slice, so Dice cannot be measured.`);

  const rows = [{ name: s.best, ...(r.metrics.best || {}) }];
  if (s.second) rows.push({ name: s.second, ...(r.metrics.second || {}) });
  table($("s-metrics"), [
    { label: "Algorithm", get: (x) => x.name },
    { label: "Dice", num: true, get: (x) => fmt(x.dice) },
    { label: "IoU", num: true, get: (x) => fmt(x.iou) },
    { label: "Precision", num: true, get: (x) => fmt(x.precision) },
    { label: "Recall", num: true, get: (x) => fmt(x.recall) },
  ], rows);

  const c = r.classification;
  if (!c) {
    $("s-class").innerHTML = `<p class="muted">Not classified: the pipeline did not run on this slice.</p>`;
  } else {
    const ok = c.label === c.true_label;
    $("s-class").innerHTML =
      `<div class="pred">
         <div><div class="lab">Predicted</div><div class="val">${esc(c.class_name)}</div></div>
         <div><div class="lab">True</div><div class="val">${esc(c.true_name)}</div></div>
         <span class="pill ${ok ? "ok" : "bad"}">${ok ? "Correct" : "Wrong"}</span>
       </div>` +
      c.probabilities.map((p) => `<div class="bar"><span>${esc(p.class_name)}</span>
         <div class="track"><div class="fill" style="width:${(100 * p.p).toFixed(1)}%"></div></div>
         <span class="num">${pct(p.p)}</span></div>`).join("");
  }
  table($("s-features"), [{ label: "Feature", get: (x) => x }, { label: "Value", num: true, get: (x) => fmt(r.features?.[x], 4) }],
        r.features ? FEATURES : []);
}

// ------------------------------------------------------------------ all organs view
// The slice comes from the tumour student's test set; the kidney student's pipeline runs on that same slice.
function showAll() {
  const t = student($("a-tumour").value);
  if (!t.cases.some((c) => c.case === state.case.all)) state.case.all = t.cases[0]?.case;
  fillSelect($("a-case"), t.cases.map((c) => ({ value: c.case, label: caseName(c.case) })), state.case.all);
  const available = t.cases.find((c) => c.case === state.case.all)?.slices || [];
  if (!available.includes(state.slice.all)) state.slice.all = available.includes("tumor") ? "tumor" : available[0];
  segmented($("a-slice"), state.slice.all, (v) => { state.slice.all = v; runAll(); }, available);
  runAll();
}

async function runAll() {
  const id = ++runId;
  $("a-status").className = "status busy";
  $("a-status").textContent = "Running…";
  try {
    const r = await api("/api/combined", { case: state.case.all, slice: state.slice.all,
                                           kidney: $("a-kidney").value, tumour: $("a-tumour").value });
    if (id !== runId) return;
    setImage($("a-img"), r.image, "All organs", "");
    table($("a-table"), [
      { label: "Organ", get: (x) => x.organ },
      { label: "Student", get: (x) => x.student },
      { label: "Dice", num: true, get: (x) => (x.error ? "not run" : fmt(x.dice)) },
      { label: "IoU", num: true, get: (x) => (x.error ? "–" : fmt(x.iou)) },
    ], r.rows);
    $("a-status").className = "status";
    $("a-status").textContent = r.rows.find((x) => x.error)?.error || "";
  } catch (e) {
    if (id !== runId) return;
    $("a-status").className = "status";
    $("a-status").textContent = e.message;
  }
}

// ------------------------------------------------------------------ classifier view (fixed)
function renderClassifier(c) {
  const params = Object.entries(c.params).map(([k, v]) => `${k.replace("classifier__", "")} = ${v}`).join(", ");
  $("c-desc").textContent = `${c.model_name} (${params}). Classes: 0 healthy kidney, 1 renal tumour, 2 unknown. ` +
    `Trained on ${c.n_train} rows with 5-fold grouped cross-validation; evaluated once on the held-out ${c.n_test} rows (70/30 split by patient).`;
  $("c-kpis").innerHTML = [["Accuracy", c.accuracy], ["Recall (macro)", c.macro_recall],
    ["Specificity (macro)", c.macro_specificity], ["F1 (macro)", c.macro_f1]]
    .map(([k, v]) => `<div class="kpi"><div class="v">${pct(v)}</div><div class="k">${k}</div></div>`).join("");

  const ids = Object.keys(c.class_names).map(Number);
  $("c-cm").innerHTML = `<thead><tr><th>True \\ Predicted</th>${ids.map((j) => `<th class="num">${j}</th>`).join("")}</tr></thead><tbody>` +
    c.confusion_matrix.map((row, i) => `<tr><th>${ids[i]} · ${esc(c.class_names[ids[i]])}</th>` +
      row.map((v, j) => `<td class="${i === j ? "diag" : ""}">${v}</td>`).join("") + "</tr>").join("") + "</tbody>";
  table($("c-per"), [
    { label: "Class", get: (x) => `${x.class_id} · ${x.class_name}` },
    { label: "Support", num: true, get: (x) => x.support },
    { label: "Recall", num: true, get: (x) => fmt(x.recall) },
    { label: "Specificity", num: true, get: (x) => fmt(x.specificity) },
    { label: "F1", num: true, get: (x) => fmt(x.f1) },
  ], c.per_class);
  table($("c-cmp"), [
    { label: "Model", get: (x) => x.model },
    { label: "CV F1 (macro)", num: true, get: (x) => `${fmt(x.cv_macro_f1_mean)} ± ${fmt(x.cv_macro_f1_std)}` },
    { label: "Test accuracy", num: true, get: (x) => fmt(x.test_accuracy) },
    { label: "Test F1 (macro)", num: true, get: (x) => fmt(x.test_macro_f1) },
    { label: "Tumour recall", num: true, get: (x) => fmt(x.test_tumor_sensitivity) },
  ], c.comparison.map((x) => ({ ...x, _cls: x.model === c.model_name ? "sel" : "" })));
}

// ------------------------------------------------------------------ start
async function init() {
  META = await api("/api/meta");
  $("tabs").innerHTML = META.students.map((s) =>
      `<a href="#${s.key}">${esc(s.name)} <small>${s.organ}</small></a>`).join("") +
    `<span class="sep"></span><a href="#all">All organs</a><a href="#classifier">Classifier</a>`;

  fillSelect($("a-kidney"), META.students.filter((s) => s.organ === "kidney").map((s) => ({ value: s.key, label: s.name })));
  fillSelect($("a-tumour"), META.students.filter((s) => s.organ === "tumour").map((s) => ({ value: s.key, label: s.name })));

  $("s-case").onchange = (e) => { state.case[current] = e.target.value; studentSlices(); runStudent(); };
  $("a-case").onchange = (e) => { state.case.all = e.target.value; showAll(); };
  $("a-kidney").onchange = runAll;
  $("a-tumour").onchange = showAll;           // a different tumour student has a different test set

  renderClassifier(META.classifier);
  window.addEventListener("hashchange", route);
  route();
}

init().catch((e) => {
  document.querySelector("main").innerHTML =
    `<div class="message error">Could not load the app: ${esc(e.message)}. Is <code>python app/server.py</code> running?</div>`;
});
