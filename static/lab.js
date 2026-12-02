"use strict";

const byId = id => document.getElementById(id);
const create = (tag, content, className) => {
  const node = document.createElement(tag);
  if (content !== undefined) node.textContent = content;
  if (className) node.className = className;
  return node;
};
const ui = {
  catalog: {captures: [], saved: [], operations: [], demos: []},
  capture: null, event: null, frame: null, run: null, layer: null,
  plane: "original", busy: false, sourceChecked: null, archiveChecked: null
};
const eventOperations = new Set([
  "acquisition-audit", "induction-map", "saturation-map", "flux-ledger", "polarity-regions",
  "repeat", "meter-return", "native-pair-line", "native-field-line", "capture-source", "original-coverage"
]);
const twoCaptureOperations = new Set(["repeat", "meter-return"]);
const fieldHelp = {
  "acquisition-audit": "Read the native balanced intensity and phase alongside detector support and control exposures.",
  "film-calibration": "Build the signed response using the zero reference, known field standards and kept-aside standards.",
  "induction-map": "Read perpendicular magnetic induction and its uncertainty on the original indicator grid.",
  "saturation-map": "Locate detector clipping separately from indicator-film saturation and out-of-range states.",
  "flux-ledger": "Integrate supported signed field over detector cell area. Supply a region or a measured background if needed.",
  "polarity-regions": "Compare contiguous patches of supported polarity at two physical acquisitions.",
  "field-loop": "Use acquired ascending and descending branches with shared, bracketed applied-field support.",
  "coercive-crossing": "Find witnessed zero-crossing intervals for each branch and their measured separation.",
  "zero-remanence": "Compare independent zero-applied-field exposures from opposite preparation branches.",
  "repeat": "Apply independent indicator calibrations to two returns at the same physical field history.",
  "height-read": "Compare actual stand-off planes in a common grid. A spatial period can be supplied in mm.",
  "modulation-read": "Read the first and higher harmonics from the original exposure clock and known drive frequency.",
  "blank-witness": "Read independent zero-field reference pairs at the beginning and end of the run.",
  "pickup-winding": "Build the realizable series-opposed two-lobe winding from bounded flux over fully supported post faces.",
  "meter-return": "Calibrate the independent R27 terminal meter from its own references and compare its signed voltage with the adopted winding prediction.",
  "source-check": "Inspect native detector support and registered geometry. Choose an additional detector check."
};

async function api(path, values) {
  const options = values instanceof FormData ? {method: "POST", body: values} : values !== undefined
    ? {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(values)} : {};
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || "The laboratory could not complete this operation.");
  return data;
}

function notice(message, error = false) {
  const target = byId("notice");
  target.hidden = !message;
  target.dataset.error = error;
  target.textContent = message || "";
}

async function action(button, work) {
  button.disabled = true;
  try {
    await work();
  } catch (error) {
    notice(error.message, true);
  } finally {
    button.disabled = false;
    buttonState();
  }
}

function buttonState() {
  const operation = byId("operation-select").value;
  const second = byId("repeat-capture");
  byId("measure").disabled = ui.busy || !ui.capture
    || (twoCaptureOperations.has(operation) && !second?.value);
  byId("save").disabled = ui.busy || !ui.run || ui.run.status === "saved";
  byId("save-assembled").disabled = !ui.sourceChecked;
  byId("restore-archive").disabled = !ui.archiveChecked;
}

function valueText(value) {
  if (value === null || value === undefined) return "Unavailable";
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : String(Number(value.toPrecision(5)));
  if (Array.isArray(value)) return value.every(item => typeof item !== "object") ? value.join(", ") : JSON.stringify(value);
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

const readable = key => key.replaceAll("_", " ");
const capturePath = (id = ui.capture?.id) => "/api/captures/" + id;
const resultPath = id => "/api/results/" + id;
const resultLayer = (id, layer) => resultPath(id) + "/layers/" + layer + ".png";

function labeledOptions(target, rows, chosen, placeholder) {
  target.replaceChildren();
  if (placeholder) target.append(new Option(placeholder, ""));
  rows.forEach(row => target.append(new Option(row.label ?? row.title ?? row.id, row.id)));
  if ([...target.options].some(option => option.value === chosen)) target.value = chosen;
  target.disabled = rows.length === 0;
}

function propertyList(target, entries) {
  target.replaceChildren(...entries.flatMap(([label, value]) =>
    value === null || value === undefined ? [] : [create("dt", label), create("dd", valueText(value))]));
}

function downloadLink(label, address) {
  const link = create("a", label);
  link.href = address;
  return link;
}

function setLink(target, address) {
  target.hidden = !address;
  if (address) target.href = address;
  else target.removeAttribute("href");
}

function defaultEvent(capture, operation) {
  if (!capture) return null;
  const events = capture.optical_pairs;
  const named = {
    "saturation-map": "snapshot-range",
    "polarity-regions": "up-p00"
  }[operation];
  return events.find(row => row.id === named) || events.find(row => row.id === "snapshot-zero")
    || events.find(row => ["snapshot", "return"].includes(row.purpose)) || events[0];
}

function inspectEvent(eventId) {
  const capture = ui.capture;
  ui.event = capture?.optical_pairs.find(row => row.id === eventId) || null;
  const direct = new Set([ui.event?.plus, ui.event?.minus]);
  const frames = capture?.frames.filter(frame => direct.has(frame.id) || ["dark", "open"].includes(frame.role)) || [];
  labeledOptions(byId("frame-select"), frames, ui.event?.plus, frames.length ? "" : "No original");
  ui.frame = frames.find(row => row.id === byId("frame-select").value) || null;
  showSource();
}

function showSource() {
  const {capture, frame, event} = ui;
  propertyList(byId("source-details"), [
    ["Applied μ₀H", event ? valueText(event.external_mT) + " mT" : null],
    ["Branch", event?.branch], ["Clock", event ? valueText(event.second) + " s" : null],
    ["Known Bz", event?.known_mT != null ? valueText(event.known_mT) + " mT" : null],
    ["Stand-off", event?.height_um != null ? valueText(event.height_um) + " µm" : null],
    ["Native support", frame ? frame.present + " of " + capture.width * capture.height : null],
    ["Analyzer", frame?.analyzer_deg != null ? frame.analyzer_deg + "°" : null],
    ["Sensor", capture?.sensor_id]
  ]);
  const frameURL = frame ? capturePath() + "/frames/" + frame.id : null;
  setLink(byId("download-image"), frameURL && frameURL + "/raw.png");
  setLink(byId("download-mask"), frameURL && frameURL + "/mask.png");
  setLink(byId("download-case"), capture && capturePath() + "/original.zip");
  populateFiles();
  renderPlane();
}

function chooseCapture(identity) {
  const capture = ui.catalog.captures.find(row => row.id === identity) || null;
  ui.capture = capture;
  byId("case-select").value = capture?.id || "";
  byId("case-origin").textContent = capture?.source_label || "Workbench";
  byId("case-title").textContent = capture?.title || "Inspect a magnetic field";
  const operation = byId("operation-select").value;
  const start = defaultEvent(capture, operation);
  labeledOptions(byId("pair-select"), capture?.optical_pairs || [], start?.id, capture ? "" : "Choose a study");
  clearResult();
  inspectEvent(start?.id);
  operationFields();
}

function captureOptions(captures) {
  return captures.map(row => ({id: row.id, label: row.title}));
}

function operationFields() {
  const host = byId("operation-fields");
  const previousRepeat = byId("repeat-capture")?.value;
  host.replaceChildren();
  const operation = byId("operation-select").value;
  const capture = ui.capture;
  byId("operation-help").textContent = fieldHelp[operation] || "Read this measurement on the bound native detector grid.";
  if (!capture) return buttonState();

  function select(id, label, values, selected, placeholder) {
    const choice = create("select");
    choice.id = id;
    labeledOptions(choice, values, selected, placeholder);
    const title = create("label", label);
    title.htmlFor = id;
    host.append(title, choice);
    return choice;
  }

  if (twoCaptureOperations.has(operation)) {
    const matching = ui.catalog.captures.filter(row => row.id !== capture.id && row.specimen_id === capture.specimen_id);
    const preferred = operation === "meter-return"
      ? matching.find(row => row.revision === "r27")?.id
      : matching.find(row => row.revision === "repeat")?.id;
    const label = operation === "meter-return" ? "Independent R27 return with terminal meter" : "Independent return study";
    const repeat = select("repeat-capture", label, captureOptions(matching),
      previousRepeat || preferred, "Choose a return study");
    if (operation === "repeat") {
      const events = select("repeat-event", "Return observation", [], "", "Choose a return study");
      const assignReturn = () => {
        const later = matching.find(row => row.id === repeat.value);
        labeledOptions(events, later?.optical_pairs || [], defaultEvent(later, operation)?.id, later ? "" : "Choose a return study");
        buttonState();
      };
      repeat.addEventListener("change", assignReturn);
      assignReturn();
    }
  }
  if (operation === "polarity-regions") {
    const sample = ui.event;
    const comparison = capture.optical_pairs.find(row => row.id !== sample?.id && row.cycle === sample?.cycle
      && row.branch !== sample?.branch && row.external_mT === sample?.external_mT);
    select("comparison-event", "Second physical observation", capture.optical_pairs, comparison?.id, "Use corresponding observation");
  }
  if (["field-loop", "coercive-crossing", "zero-remanence", "native-activity"].includes(operation)) {
    const cycles = [...new Set(capture.optical_pairs.filter(row => row.purpose === "sweep").map(row => row.cycle))];
    if (cycles.length) select("cycle", "Applied-field sequence", cycles.map(id => ({id})), cycles[0]);
  }
  if (["height-read", "modulation-read"].includes(operation)) {
    const purpose = operation === "height-read" ? "height" : "modulation";
    const series = [...new Set(capture.optical_pairs.filter(row => row.purpose === purpose).map(row => row.cycle))];
    if (series.length) select("sequence", "Measured sequence", series.map(id => ({id})), series[0]);
  }
  if (operation === "source-check") {
    select("source-check", "Detector check", ui.catalog.source_checks || [], "", "Choose a detector check");
  }
  buttonState();
}

function refreshCatalog(incoming) {
  Object.assign(ui.catalog, incoming);
  const {captures, saved, operations, demos} = ui.catalog;
  const operation = byId("operation-select");
  const previous = operation.value;
  operation.replaceChildren();
  [...new Set(operations.map(row => row.group))].forEach(group => {
    const optgroup = create("optgroup");
    optgroup.label = group;
    operations.filter(row => row.group === group)
      .forEach(row => optgroup.append(new Option(row.title, row.id)));
    operation.append(optgroup);
  });
  operation.value = previous || "induction-map";
  if (demos.length && !byId("teaching-scene").options.length) {
    labeledOptions(byId("teaching-scene"), [
      {id: "both", title: "Field cycle and independent return"}, ...demos
    ], "both");
  }
  labeledOptions(byId("case-select"), captureOptions(captures), ui.capture?.id, captures.length ? "" : "No study loaded");
  byId("saved-count").textContent = saved.length ? saved.length : "";
  const savedList = byId("saved-list");
  savedList.replaceChildren();
  if (!saved.length) savedList.append(create("p", "Saved measurements appear here.", "muted"));
  saved.forEach(row => {
    const button = create("button");
    button.type = "button";
    button.dataset.finding = row.id;
    button.append(create("strong", row.label), create("span", row.saved_at?.slice(0, 10), "muted"));
    button.addEventListener("click", () => action(button, async () => {
      const result = await api(resultPath(row.id));
      renderReport(result, byId("saved-report"), true);
      notice("");
    }));
    savedList.append(button);
  });
}

function clearResult() {
  ui.run = null;
  ui.layer = null;
  byId("current-report").hidden = true;
  ui.plane = "original";
  buttonState();
}

function renderPlane() {
  const {capture, frame, layer, run, plane} = ui;
  const image = byId("stage-image");
  let address = "/api/demo-preview.png";
  let origin = "Synthetic preview";
  let title = "Perpendicular magnetic field";
  if (plane === "result" && layer) {
    address = resultLayer(run.id, layer.id);
    origin = "Derived on the native grid";
    title = layer.title;
  } else if (frame) {
    address = capturePath() + "/frames/" + frame.id + (plane === "support" ? "/support-preview.png" : "/preview.png");
    title = frame.label;
    origin = plane === "support" ? "Independent support mask" : "Original · " + frame.id;
  }
  if (image.getAttribute("src") !== address) image.src = address;
  const isClass = plane === "result" && layer?.palette === "zones";
  byId("preview-legend").hidden = plane !== "result" || !layer || isClass;
  const classLegend = byId("class-legend");
  classLegend.hidden = !isClass;
  if (isClass) {
    const legend = run.result.summary.legend;
    const labels = typeof legend === "object" && legend ? legend
      : Object.fromEntries(Array.from({length:layer.display_max - layer.display_min + 1},
        (_, offset) => [layer.display_min + offset, "Class " + (layer.display_min + offset)]));
    classLegend.replaceChildren(...Object.entries(labels).map(([key, label]) => {
      const item = create("span");
      const swatch = create("i");
      swatch.dataset.code = key;
      item.append(swatch, document.createTextNode(label));
      return item;
    }));
  }
  if (layer) {
    byId("scale-min").textContent = valueText(layer.display_min) + " " + layer.unit;
    byId("scale-max").textContent = valueText(layer.display_max) + " " + layer.unit;
    byId("preview-legend").dataset.palette = layer.palette;
  }
  byId("stage-origin").textContent = origin;
  byId("stage-title").textContent = title;
  byId("stage-coordinate").textContent = capture ? capture.width + " × " + capture.height + " original cells · "
    + valueText(capture.spacing_mm * 1000) + " µm / cell" : "Open a study or import untouched originals";
  byId("stage-cursor").textContent = capture ? "Click a native cell" : "";
  byId("point-detail").hidden = true;
  document.querySelectorAll("[data-plane]").forEach(button => {
    button.setAttribute("aria-pressed", String(button.dataset.plane === plane));
    button.disabled = button.dataset.plane === "result" ? !layer : !capture;
  });
}

function runSettings() {
  const operation = byId("operation-select").value;
  const text = byId("advanced-json").value.trim();
  let custom;
  try { custom = text ? JSON.parse(text) : {}; }
  catch { throw new Error("Enter a valid JSON object for advanced measurement settings."); }
  if (!custom || typeof custom !== "object" || Array.isArray(custom)) {
    throw new Error("Advanced settings must be a JSON object.");
  }
  const options = {};
  if (eventOperations.has(operation) && ui.event) options.event = ui.event.id;
  if (operation === "capture-source" && ui.frame) options.frame_id = ui.frame.id;
  const fields = {
    "repeat-event": "repeat_event", "comparison-event": "compare_event", cycle: "cycle",
    sequence: "sequence_id", "source-check": "check_id"
  };
  Object.entries(fields).forEach(([id, name]) => {
    const value = byId(id)?.value;
    if (value) options[name] = value;
  });
  return {
    capture_id: ui.capture.id, operation, options: {...options, ...custom},
    repeat_capture_id: byId("repeat-capture")?.value
  };
}

function selectedRun(run) {
  ui.run = run;
  ui.layer = run.result.layers[0] || null;
  ui.plane = ui.layer ? "result" : "original";
  renderReport(run, byId("current-report"), false);
  renderPlane();
  buttonState();
}

function addNumbers(target, entries) {
  if (!entries.length) return;
  const region = create("div", undefined, "statistics");
  entries.forEach(([label, value]) => {
    const card = create("div");
    card.append(create("span", readable(label)), create("strong", valueText(value)));
    region.append(card);
  });
  target.append(region);
}

function reportTable(title, rows) {
  const host = create("div", undefined, "table-scroll");
  const table = create("table");
  table.append(create("caption", readable(title)));
  const columns = [...new Set(rows.flatMap(Object.keys))];
  const header = table.createTHead().insertRow();
  columns.forEach(column => header.append(create("th", readable(column))));
  const body = table.createTBody();
  rows.slice(0, 180).forEach(values => {
    const row = body.insertRow();
    columns.forEach(column => row.append(create("td", valueText(values[column]))));
  });
  host.append(table);
  return host;
}

function drawLoop(rows) {
  const markup = create("canvas", "Measured ascending and descending field loop", "loop-chart");
  markup.width = 810;
  markup.height = 184;
  markup.setAttribute("aria-label", "Applied field in mT versus mean measured Bz in mT, with two actual acquisition branches");
  const ctx = markup.getContext("2d");
  const values = rows.filter(row => row.mean_bz_mT !== null);
  if (!values.length) return markup;
  const dx = Math.max(1, ...values.map(row => Math.abs(row.applied_mT)));
  const dy = Math.max(1, ...values.map(row => Math.abs(row.mean_bz_mT)));
  const x = value => 405 + 352 * value / dx;
  const y = value => 82 - 61 * value / dy;
  ctx.strokeStyle = "#567080";
  ctx.beginPath();
  ctx.moveTo(40, y(0));
  ctx.lineTo(771, y(0));
  ctx.moveTo(x(0), 13);
  ctx.lineTo(x(0), 148);
  ctx.stroke();
  ctx.font = "13px system-ui";
  ctx.fillStyle = "#c4d8dd";
  ctx.fillText("Mean Bz (mT)", 15, 16);
  ctx.fillText("Applied μ₀H (mT)", 667, 174);
  for (const [branch, color, start] of [["ascending", "#80e4d8", 16], ["descending", "#f4af8a", 114]]) {
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    let started = false;
    values.filter(row => row.branch === branch).forEach(row => {
      if (started) ctx.lineTo(x(row.applied_mT), y(row.mean_bz_mT));
      else ctx.moveTo(x(row.applied_mT), y(row.mean_bz_mT));
      started = true;
    });
    ctx.stroke();
    values.filter(row => row.branch === branch).forEach(row => {
      ctx.beginPath();
      ctx.arc(x(row.applied_mT), y(row.mean_bz_mT), 2, 0, Math.PI * 2);
      ctx.fill();
    });
    ctx.fillText(branch, start, 174);
  }
  return markup;
}

function renderReport(run, host, savedView) {
  const {result} = run;
  const summary = result.summary;
  const root = resultPath(run.id);
  host.replaceChildren();
  const title = create("div", undefined, "report-title");
  title.append(create("h2", savedView ? run.label : summary.title),
    create("span", readable(summary.decision || run.status), "state"));
  host.append(title);
  if (savedView && run.notes) host.append(create("p", run.notes, "muted"));
  host.append(create("p", summary.acquisition_provenance.join(" · "), "muted"));
  addNumbers(host, Object.entries(summary.statistics || {}).filter(([, value]) => typeof value !== "object" || value === null));
  addNumbers(host, Object.entries(summary).filter(([key, value]) =>
    !["title", "notes", "decision"].includes(key) && typeof value !== "object"));
  if (summary.trace_samples) host.append(drawLoop(summary.trace_samples));
  const layers = result.layers;
  const links = create("div", undefined, "links");
  links.append(downloadLink("Measurement CSV", root + "/report.csv"),
    downloadLink("Calculation receipt", root + "/receipt.json"),
    downloadLink("Numerical results ZIP", root + "/analysis.zip"));
  if (run.result.operation === "pickup-winding" || run.result.operation === "meter-return") {
    const windingLink = create("a", "Planar winding drawing (SVG)");
    windingLink.href = root + "/winding.svg";
    windingLink.target = "_blank";
    links.append(windingLink);
  }
  if (run.status === "saved") links.append(downloadLink("Saved evidence ZIP", root + "/evidence.zip"));
  if (layers.length) {
    const label = create("label", "Result layer");
    const select = create("select");
    select.setAttribute("aria-label", "Result layer");
    labeledOptions(select, layers, ui.layer?.id, "");
    label.append(select);
    host.append(label);
    const pixelLink = downloadLink("Native-grid CSV", root + "/pixels/" + select.value + ".csv");
    links.append(pixelLink);
    const preview = create("img", undefined, "report-image");
    const detail = create("p", undefined, "muted");
    host.append(detail);
    if (savedView) host.append(preview);
    function showLayer() {
      const layer = layers.find(item => item.id === select.value);
      if (!layer) return;
      pixelLink.href = root + "/pixels/" + layer.id + ".csv";
      const min = layer.statistics.minimum;
      const max = layer.statistics.maximum;
      detail.textContent = layer.pixels_supported + " supported cells · " + layer.pixels_unavailable
        + " unavailable · observed " + valueText(min) + " to " + valueText(max) + " " + layer.unit;
      if (savedView) {
        preview.src = resultLayer(run.id, layer.id);
        preview.alt = layer.title;
      } else {
        ui.layer = layer;
        ui.plane = "result";
        renderPlane();
      }
    }
    select.addEventListener("change", showLayer);
    showLayer();
  }
  if (run.status === "saved") {
    const replay = create("button", "Recompute from originals");
    replay.type = "button";
    replay.addEventListener("click", () => action(replay, async () => {
      const review = await api(root + "/replay", {});
      notice(review.ok ? "Recomputed report, values and support agree with the frozen finding."
        : "Recomputed values or support differ from the frozen finding.", !review.ok);
    }));
    links.append(replay);
  }
  host.append(links);
  if (summary.notes) host.append(create("p", valueText(summary.notes), "muted"));
  for (const [key, value] of Object.entries(summary)) {
    if (Array.isArray(value) && value.length && value.every(row => row && typeof row === "object" && !Array.isArray(row))) {
      const details = create("details");
      details.open = ["trace_samples", "references", "held_out", "standards", "profiles"].includes(key);
      details.append(create("summary", readable(key) + " (" + value.length + ")"), reportTable(key, value));
      host.append(details);
    } else if (value && typeof value === "object" && !Array.isArray(value) && !["recipe", "statistics"].includes(key)) {
      const pairs = Object.entries(value).filter(([, item]) => typeof item !== "object" || item === null);
      if (!pairs.length) continue;
      const details = create("details");
      details.append(create("summary", readable(key)));
      addNumbers(details, pairs);
      host.append(details);
    }
  }
  host.hidden = false;
}

function populateFiles() {
  const links = byId("case-files");
  links.replaceChildren();
  if (!ui.capture) return;
  for (const [label, path] of [["Untouched native ZIP", "original.zip"], ["Independent source packet", "source-packet.zip"],
    ["Native contact sheet", "contact-sheet.zip"]]) {
    links.append(downloadLink(label, capturePath() + "/" + path));
  }
}

function navigate(view) {
  for (const name of ["experiment", "findings", "files"]) byId(name + "-view").hidden = name !== view;
  document.querySelectorAll("[data-view]").forEach(button => {
    if (button.dataset.view === view) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  });
  notice("");
}

function detectorCoordinate(event) {
  const image = byId("stage-image");
  const {width, height} = ui.capture;
  const box = image.getBoundingClientRect();
  const css = getComputedStyle(image);
  const innerWidth = box.width - parseFloat(css.paddingLeft) - parseFloat(css.paddingRight);
  const innerHeight = box.height - parseFloat(css.paddingTop) - parseFloat(css.paddingBottom);
  const scale = Math.min(innerWidth / width, innerHeight / height);
  const column = Math.floor((event.clientX - box.x - (box.width - width * scale) / 2) / scale);
  const row = Math.floor((event.clientY - box.y - (box.height - height * scale) / 2) / scale);
  return column >= 0 && column < width && row >= 0 && row < height ? {column, row} : null;
}

async function readPoint(event) {
  if (!ui.capture) return;
  const point = detectorCoordinate(event);
  if (!point) return;
  const params = new URLSearchParams(point);
  if (ui.frame) params.append("frame", ui.frame.id);
  const onField = ui.plane === "result";
  const route = onField ? resultPath(ui.run.id) : capturePath();
  const output = await api(route + "/point?" + params);
  const host = byId("point-detail");
  host.replaceChildren(create("strong", "Native cell " + point.column + ", " + point.row));
  const rows = onField ? output.measurements || {} : output.raw_observations || [];
  if (Array.isArray(rows) && rows.length) host.append(reportTable(onField ? "Field and support" : "Untouched detector code", rows));
  if (!Array.isArray(rows)) addNumbers(host, Object.entries(rows).map(([key, row]) =>
    [key, row.value === null ? row.reasons : valueText(row.value) + " " + row.unit]));
  byId("stage-cursor").textContent = "(" + valueText(output.x_mm) + ", " + valueText(output.y_mm) + ") mm";
  host.hidden = false;
}

function bindEvents() {
  document.querySelectorAll("[data-view]").forEach(button =>
    button.addEventListener("click", () => navigate(button.dataset.view)));
  document.querySelectorAll("[data-plane]").forEach(button => button.addEventListener("click", () => {
    ui.plane = button.dataset.plane;
    renderPlane();
  }));
  byId("case-select").addEventListener("change", event => chooseCapture(event.target.value));
  byId("pair-select").addEventListener("change", event => {
    ui.plane = "original";
    inspectEvent(event.target.value);
    operationFields();
  });
  byId("frame-select").addEventListener("change", event => {
    ui.frame = ui.capture.frames.find(row => row.id === event.target.value);
    ui.plane = "original";
    showSource();
  });
  byId("operation-select").addEventListener("change", () => {
    const operation = byId("operation-select").value;
    if (ui.capture?.revision === "initial" && ["polarity-regions", "saturation-map", "repeat"].includes(operation)) {
      const next = defaultEvent(ui.capture, operation);
      byId("pair-select").value = next.id;
      ui.plane = "original";
      inspectEvent(next.id);
    }
    operationFields();
  });
  byId("stage-image").addEventListener("click", event => {
    readPoint(event).catch(error => notice(error.message, true));
  });
  byId("case-import").addEventListener("click", () => byId("upload-dialog").showModal());
  byId("close-upload").addEventListener("click", () => byId("upload-dialog").close());
  byId("upload-form").addEventListener("submit", event => {
    event.preventDefault();
    action(event.submitter, async () => {
      const receipt = await api("/api/captures", new FormData(event.target));
      refreshCatalog(await api("/api/library"));
      chooseCapture(receipt.capture.id);
      navigate("experiment");
      byId("upload-dialog").close();
      notice(receipt.new ? "Original detector images and independent supports are in the library." : "This exact native case is already in the library.");
    });
  });
  byId("load-study").addEventListener("click", event => action(event.target, async () => {
    const data = await api("/api/captures/demo", {revision: byId("teaching-scene").value});
    refreshCatalog(data.library);
    chooseCapture(data.captures[0].id);
    navigate("experiment");
    notice("Synthetic teaching originals loaded.");
  }));
  byId("measure").addEventListener("click", event => action(event.target, async () => {
    try {
      ui.busy = true;
      buttonState();
      notice("Reading original observations.");
      selectedRun(await api("/api/results", runSettings()));
      notice("Measurement ready.");
    } finally {
      ui.busy = false;
    }
  }));
  byId("save").addEventListener("click", event => action(event.target, async () => {
    const run = ui.run;
    const name = window.prompt("Finding name", run.result.summary.title);
    if (!name?.trim()) return;
    const result = await api(resultPath(run.id) + "/save", {label: name.trim()});
    refreshCatalog(result.library);
    selectedRun(result);
    notice("Finding saved with its exact original inputs.");
  }));
  for (const type of ["source", "archive"]) bindExchange(type);
}

function bindExchange(type) {
  const assembling = type === "source";
  const form = byId(assembling ? "assemble-form" : "archive-form");
  const promote = byId(assembling ? "save-assembled" : "restore-archive");
  const status = byId(type + "-verification");
  const key = type + "Checked";
  form.addEventListener("change", () => {
    ui[key] = null;
    status.replaceChildren();
    buttonState();
  });
  const exchangePath = assembling ? "/api/intake/" : "/api/exchange/";
  form.addEventListener("submit", event => {
    event.preventDefault();
    action(event.submitter, async () => {
      const inspected = await api(exchangePath + "inspect", new FormData(form));
      ui[key] = inspected;
      status.replaceChildren(create("p", assembling ? "Independent source bytes checked." : "Exact originals and numerical replay verified.", "muted"));
      addNumbers(status, assembling
        ? [["Detector frames", inspected.originals.length], ["Native assembly SHA-256", inspected.assembled_sha256]]
        : [["Finding", inspected.label], ["Matching replay", inspected.replay.ok], ["Archive SHA-256", inspected.sha256]]);
      notice("");
    });
  });
  promote.addEventListener("click", () => action(promote, async () => {
    const imported = await api(exchangePath + (assembling ? "import" : "restore"), new FormData(form));
    refreshCatalog(await api("/api/library"));
    if (assembling) chooseCapture(imported.capture.id);
    notice(assembling ? "The checked originals are in the case library." : "The verified finding is available under Saved findings.");
  }));
}

bindEvents();
api("/api/library").then(catalog => {
  refreshCatalog(catalog);
  chooseCapture(catalog.captures[0]?.id);
}).catch(error => notice(error.message, true));
