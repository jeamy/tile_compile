// js/pages/input-scan.js – Sub-Tab: Input & Scan

import { el, clear } from "../utils/dom.js";
import { createPathInput } from "../components/path-input.js";
import { createQueueEditor } from "../components/queue-editor.js";
import { createCalibrationPanel } from "../components/calibration-panel.js";
import { createScanResultCard } from "../components/scan-result-card.js";
import { api } from "../api/client.js";
import { API_ENDPOINTS } from "../api/endpoints.js";
import { toast, toastError, toastSuccess } from "../components/toast.js";
import { getScanState, setScanState } from "../state/scan-state.js";
import { getStore } from "../state/store.js";
import { getConfigState } from "../state/config-state.js";
import { setRunState } from "../state/run-state.js";
import { refreshGuardrails } from "../services/guardrail-service.js";
import { pollJob } from "../utils/poll.js";
import { goToSubTab } from "../utils/navigation.js";
import { t } from "../i18n/i18n.js";
import { raisedQueue } from "../utils/queue-rows.js";

const inputStore = getStore("input-scan", {
  scanData: { input_dir: "", pattern: "*.fits", runs_dir: "", run_name: "", object_name: "", color_mode: "OSC", frame_min: 30, max_frames: 0, sort: "numeric", with_checksums: false },
  queueItems: [],
  calValues: {},
});
const raised = raisedQueue(inputStore.getState());
if (raised) inputStore.setState(raised);

let backendRunsDir = "";

const OBJECT_NAME_OPTIONS = [
  ...Array.from({ length: 110 }, (_, i) => `M${i + 1}`),
  ...Array.from({ length: 7840 }, (_, i) => `NGC ${i + 1}`),
];

async function ensureRunsDir() {
  if (backendRunsDir) return backendRunsDir;
  try {
    const appState = await api.get(API_ENDPOINTS.app.state);
    backendRunsDir = appState?.project?.runs_dir || "";
    if (backendRunsDir) {
      const sd = getScanData();
      const storedRunsDir = (sd.runs_dir || "").trim();
      if (!storedRunsDir || !storedRunsDir.startsWith(backendRunsDir)) {
        setScanData({ runs_dir: backendRunsDir });
        const runsInput = document.querySelector('input[data-field="runs_dir"]');
        if (runsInput) runsInput.value = backendRunsDir;
      }
    }
  } catch {}
  return backendRunsDir;
}

export function getScanData() { return inputStore.getState().scanData; }
function setScanData(patch) { inputStore.setState({ scanData: { ...getScanData(), ...patch } }); }

// The backend creates the final run directory as <runs_dir>/<run_name>_<timestamp>.
// Keep the form's runs_dir at the configured root when a new input is selected;
// otherwise a previous run directory would be reused as the parent of the next run.
export function inferRunNameFromInput(inputDir) {
  const normalized = String(inputDir || "").replace(/[\\\\/]+$/, "");
  const leaf = normalized.split(/[\\\\/]/).filter(Boolean).pop() || "";
  return leaf.replace(/(?:[_ -]?lights?)$/i, "").trim() || leaf;
}

function updateRunsDirField(value) {
  const runsInput = document.querySelector('input[data-field="runs_dir"]');
  if (runsInput) runsInput.value = value;
}

async function selectInputDirectory(value) {
  const inputDir = String(value || "").trim();
  // Clear the old generated/selected directory immediately. ensureRunsDir()
  // fills the configured root once the app state has been read.
  setScanData({
    input_dir: inputDir,
    run_name: inferRunNameFromInput(inputDir),
    runs_dir: backendRunsDir || "",
  });
  const rnInput = document.getElementById("run-name-input");
  if (rnInput) rnInput.value = inferRunNameFromInput(inputDir);
  updateRunsDirField(backendRunsDir || "");

  const root = await ensureRunsDir();
  if (root && getScanData().input_dir === inputDir) {
    setScanData({ runs_dir: root });
    updateRunsDirField(root);
  }
}
export function getQueueItems() { return inputStore.getState().queueItems; }
function setQueueItems(items) { inputStore.setState({ queueItems: items }); }
export function getCalValues() { return inputStore.getState().calValues; }
function setCalValues(v) { inputStore.setState({ calValues: v }); }

// calValues is only populated once the user edits the calibration panel —
// until then the config draft is the source of truth, otherwise an untouched
// panel would display "all disabled" while the run still loads e.g. a master
// dark from the config. Config dir keys differ per type: bias_dir/darks_dir/
// flats_dir.
const CFG_CAL_DIR_KEYS = { bias: "bias_dir", dark: "darks_dir", flat: "flats_dir" };

function calBool(v) {
  if (v === true || v === "true") return true;
  if (v === false || v === "false") return false;
  return undefined;
}

function deriveCalValuesFromConfig(draft) {
  const cal = draft?.calibration;
  if (!cal || typeof cal !== "object") return {};
  const out = {};
  for (const type of ["bias", "dark", "flat"]) {
    const master = typeof cal[`${type}_master`] === "string" ? cal[`${type}_master`] : "";
    const dir = typeof cal[CFG_CAL_DIR_KEYS[type]] === "string" ? cal[CFG_CAL_DIR_KEYS[type]] : "";
    const useMaster = calBool(cal[`${type}_use_master`]) ??
      (Boolean(master.trim()) && !dir.trim());
    out[`${type}_enabled`] = calBool(cal[`use_${type}`]) === true;
    out[`${type}_source`] = useMaster ? "master" : "dir";
    out[`${type}_use_master`] = useMaster;
    out[`${type}_dir`] = dir;
    out[`${type}_master`] = master;
  }
  return out;
}

export function getEffectiveCalValues() {
  const cal = getCalValues();
  if (cal && Object.keys(cal).length > 0) return cal;
  return deriveCalValuesFromConfig(getConfigState().draft);
}

export function createInputScanPage() {
  ensureRunsDir();
  const page = el("div", { class: "tc-flex-col tc-gap-4" });

  // Input section
  const inputCard = el("div", { class: "tc-card" },
    el("div", { class: "tc-card-title" }, t("ui.title.input", "Input")),
    createPathInput({
      label: t("ui.field.input_dirs", "Eingabeordner"),
      placeholder: "/data/M31/lights",
      value: getScanData().input_dir,
      onInput: (v) => { selectInputDirectory(v); },
    }),
    el("div", { class: "tc-mt-2" },
      el("label", { class: "tc-label" }, t("ui.field.pattern", "Dateimuster")),
      el("input", { type: "text", class: "tc-input", value: getScanData().pattern, placeholder: "*.fits",
        oninput: (e) => setScanData({ pattern: e.target.value }) }),
    ),
    el("div", { class: "tc-mt-2" },
      createPathInput({
        label: t("ui.field.runs_dir", "Ausgabeordner"),
        field: "runs_dir",
        placeholder: "/data/runs",
        value: getScanData().runs_dir,
        onInput: (v) => setScanData({ runs_dir: v }),
      }),
    ),
    el("div", { class: "tc-mt-2" },
      el("label", { class: "tc-label" }, t("ui.field.run_name", "Run Name")),
      el("input", { type: "text", class: "tc-input", id: "run-name-input", value: getScanData().run_name, placeholder: "M31_altaz_test",
        oninput: (e) => setScanData({ run_name: e.target.value }) }),
    ),
    el("div", { class: "tc-mt-2" },
      el("label", { class: "tc-label" }, t("ui.field.object_name", "Objektname")),
      el("input", {
        type: "text",
        class: "tc-input",
        id: "object-name-input",
        list: "object-name-options",
        value: getScanData().object_name || "",
        placeholder: "M31, NGC 7000, IC 434",
        title: t("ui.tooltip.input_scan.object_name", "Name des Zielobjekts. Wird als Referenz für den Scan und den Run verwendet."),
        oninput: (e) => setScanData({ object_name: e.target.value }),
      }),
      el("datalist", { id: "object-name-options" },
        ...OBJECT_NAME_OPTIONS.map(name => el("option", { value: name })),
      ),
    ),
  );

  // Parameters
  const paramCard = el("div", { class: "tc-card" },
    el("div", { class: "tc-card-title" }, t("ui.title.parameters", "Parameter")),
    el("div", { class: "tc-grid-2" },
      el("div", {},
        el("label", { class: "tc-label" }, t("ui.field.frame_min", "Frames Minimum")),
        el("input", { type: "number", class: "tc-input", value: String(getScanData().frame_min),
          oninput: (e) => setScanData({ frame_min: parseInt(e.target.value) || 0 }) }),
      ),
      el("div", {},
        el("label", { class: "tc-label" }, t("ui.field.max_frames", "Max. Frames (0=unbegrenzt)")),
        el("input", { type: "number", class: "tc-input", value: String(getScanData().max_frames),
          oninput: (e) => setScanData({ max_frames: parseInt(e.target.value) || 0 }) }),
      ),
      el("div", {},
        el("label", { class: "tc-label" }, t("ui.field.sort", "Sortierung")),
        el("select", { class: "tc-select", onchange: (e) => setScanData({ sort: e.target.value }) },
          el("option", { value: "numeric", ...(getScanData().sort === "numeric" ? { selected: true } : {}) }, "numeric"),
          el("option", { value: "alphabetic", ...(getScanData().sort === "alphabetic" ? { selected: true } : {}) }, "alphabetic"),
          el("option", { value: "timestamp", ...(getScanData().sort === "timestamp" ? { selected: true } : {}) }, "timestamp"),
        ),
      ),
      el("div", {},
        el("label", { class: "tc-label" }, t("ui.field.color_mode", "Farbmodus")),
        el("select", { class: "tc-select", onchange: (e) => setScanData({ color_mode: e.target.value }) },
          el("option", { value: "MONO", ...(getScanData().color_mode === "MONO" ? { selected: true } : {}) }, "MONO"),
          el("option", { value: "OSC", ...(getScanData().color_mode === "OSC" ? { selected: true } : {}) }, "OSC"),
        ),
      ),
    ),
    el("div", { class: "tc-mt-2" },
      el("label", { class: "tc-checkbox" },
        el("input", { type: "checkbox", checked: getScanData().with_checksums, onchange: (e) => setScanData({ with_checksums: e.target.checked }) }),
        t("ui.field.with_checksums", "Checksummen berechnen"),
      ),
    ),
  );

  // Queue editor (for MONO)
  const queueEditor = createQueueEditor({
    items: getQueueItems(),
    onChange: (items) => { setQueueItems(items); },
    currentInputDir: () => getScanData().input_dir,
  });

  // Calibration panel
  const calPanel = createCalibrationPanel({
    values: getEffectiveCalValues(),
    onChange: (v) => { setCalValues(v); },
  });

  // Scan result card
  const resultCard = el("div", { id: "scan-result-slot" });
  if (getScanState().lastScan) {
    resultCard.appendChild(createScanResultCard(getScanState().lastScan));
  } else {
    resultCard.appendChild(createScanResultCard(null));
  }

  // Actions
  const actions = el("div", { class: "tc-flex tc-gap-3 tc-mt-2" },
    el("button", {
      class: "tc-btn tc-btn-primary",
      onclick: () => doScan(),
    }, t("ui.button.scan", "Scan starten")),
    el("button", {
      class: "tc-btn",
      onclick: () => goToSubTab("processing", "parameter"),
    }, "\u25b6 " + t("ui.button.next", "Next")),
  );

  page.append(inputCard, paramCard, queueEditor, calPanel, resultCard, actions);
  return page;
}

async function doScan() {
  try {
    const sd = getScanData();
    setRunState({ currentRunId: null, currentRunDir: null, status: null, phases: [], resumeActive: false, resumePending: false });
    toast(t("ui.toast.scan_starting", "Scan wird gestartet..."), "", "info");
    const effectiveInputDir = sd.input_dir || sd.runs_dir || backendRunsDir || "";
    const payload = {
      input_dir: effectiveInputDir,
      pattern: sd.pattern,
      runs_dir: sd.runs_dir || backendRunsDir || "",
      run_name: sd.run_name,
      object_name: sd.object_name || "",
      target: sd.object_name || "",
      color_mode: sd.color_mode,
      frame_min: sd.frame_min,
      max_frames: sd.max_frames,
      sort: sd.sort,
      with_checksums: sd.with_checksums,
      queue: getQueueItems(),
      calibration: getEffectiveCalValues(),
    };
    const jobResult = await api.post(API_ENDPOINTS.scan.root, payload);
    const jobId = jobResult?.job_id;
    if (!jobId) {
      throw new Error("No job_id returned");
    }

    const slot = document.getElementById("scan-result-slot");
    if (slot) {
      clear(slot);
      slot.appendChild(el("div", { class: "tc-card" },
        el("div", { class: "tc-card-title" }, t("ui.title.scan_results", "Scan-Ergebnis")),
        el("div", { class: "tc-text-muted tc-text-sm" }, t("ui.state.loading", "Lädt...")),
      ));
    }

    const finalResult = await pollScanJob(jobId);
    setScanState({ lastScan: finalResult });
    const frameCount = finalResult?.frames_detected || finalResult?.frame_count || 0;
    toastSuccess(t("ui.toast.scan_completed", "Scan abgeschlossen"), `${frameCount} ${t("ui.label.frames_detected", "Frames erkannt")}`);

    if (slot) {
      clear(slot);
      slot.appendChild(createScanResultCard(finalResult));
    }
    refreshGuardrails();
  } catch (e) {
    toastError(t("ui.toast.scan_failed", "Scan starten fehlgeschlagen"), e.message);
  }
}

async function pollScanJob(jobId) {
  return pollJob(jobId, {
    endpoint: API_ENDPOINTS.scan.jobStatus,
    intervalMs: 1000,
    timeoutMs: 120000,
    errorLabel: "Scan",
    onDone: async () => api.get(API_ENDPOINTS.scan.latest),
  });
}
