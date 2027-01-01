// js/pages/run-monitor.js – Sub-Tab: Run Monitor

import { el, clear } from "../utils/dom.js";
import { t } from "../i18n/i18n.js";
import { createPhaseList, setPhaseList, updatePhaseState, setPhaseClickHandler, getSelectedPhase, clearSelectedPhase, resetPhasesForResume, getPhasesForConfig } from "../components/phase-list.js";
import { createLogViewer } from "../components/log-viewer.js";
import { connectWebSocket, disconnectWebSocket, onWebSocketMessage } from "../components/ws-manager.js";
import { api } from "../api/client.js";
import { API_ENDPOINTS } from "../api/endpoints.js";
import { toast, toastSuccess, toastError } from "../components/toast.js";
import { getRunState, setRunState } from "../state/run-state.js";
import { CLEARED_RESUME, isActiveRunStatus, isTerminalRunStatus, reconcileBackendStatus, reconcileRunEvent, restoreRunDecision } from "../state/run-status-sync.js";
import { getStore } from "../state/store.js";
import { getUiState } from "../state/ui-state.js";
import { getConfigState, validateConfig, getOutgoingConfig } from "../state/config-state.js";
import { pollJob } from "../utils/poll.js";
import { openStatsFolder, openStatsReport } from "../utils/stats-utils.js";
import { normalizeLogLevel } from "../utils/log.js";
import { onPageUnmount } from "../utils/page-lifecycle.js";
import { promptGrantRoot } from "../components/path-picker-modal.js";
import { openHmsPreview } from "../components/hms-preview.js";
import { openBgePreview } from "../components/bge-preview.js";
import { getEffectiveCalValues } from "./input-scan.js";
import { runFrameLimit } from "../utils/scan-form.js";
import { createRunImagePreviewPanel, loadRunImagePreview } from "../components/run-image-preview.js";

export function createRunMonitorPage() {
  const page = el("div", { class: "tc-flex-col tc-gap-4" });

  // Run control
  const startBtn = el("button", { class: "tc-btn tc-btn-primary", id: "run-start-btn", onclick: () => startRun() }, t("ui.button.run_start", "Start"));
  const stopBtn = el("button", { class: "tc-btn", id: "run-stop-btn", disabled: true, onclick: () => stopRun() }, t("ui.button.stop", "Stop"));
  const resumeBtn = el("button", { class: "tc-btn", id: "run-resume-btn", onclick: () => resumeRun() }, t("ui.button.resume", "Resume"));
  const dashboardBtn = el("button", {
    class: "tc-btn",
    id: "run-dashboard-btn",
    onclick: () => {
      const { currentRunId, currentRunDir } = getRunState();
      if (!currentRunId && !currentRunDir) return;
      const rd = currentRunDir ? `&run_dir=${encodeURIComponent(currentRunDir)}` : "";
      window.open(`/v3/run_dashboard.html?run=${encodeURIComponent(currentRunId || "")}${rd}`, "_blank");
    },
  }, t("ui.button.open_dashboard", "Live-Dashboard"));
  const control = el("div", { class: "tc-card" },
    el("div", { class: "tc-card-title" }, t("ui.title.run_control", "Run Control")),
    el("div", { class: "tc-flex tc-gap-3" }, startBtn, stopBtn, resumeBtn, dashboardBtn),
  );

  // Run info box
  const runInfo = el("div", { class: "tc-card", id: "run-info-card" },
    el("div", { class: "tc-card-title" }, t("ui.title.run_info", "Run Info")),
    el("div", { class: "tc-grid-2", id: "run-info-grid" },
      el("div", {}, el("div", { class: "tc-label" }, t("ui.label.run_id", "Run ID")), el("div", { class: "tc-text-sm tc-mono", id: "info-run-id" }, "\u2014")),
      el("div", {}, el("div", { class: "tc-label" }, t("ui.label.run_dir", "Verzeichnis")), el("div", { class: "tc-text-sm tc-mono", id: "info-run-dir" }, "\u2014")),
      el("div", {}, el("div", { class: "tc-label" }, t("ui.label.run_name", "Run Name")), el("div", { class: "tc-text-sm", id: "info-run-name" }, "\u2014")),
      el("div", {}, el("div", { class: "tc-label" }, t("ui.label.status", "Status")), el("div", { class: "tc-text-sm", id: "info-status" }, "\u2014")),
      el("div", {}, el("div", { class: "tc-label" }, t("ui.label.frames", "Frames")), el("div", { class: "tc-text-sm", id: "info-frames" }, "\u2014")),
      el("div", {}, el("div", { class: "tc-label" }, t("ui.label.color_mode", "OSC/Mono")), el("div", { class: "tc-text-sm", id: "info-color-mode" }, "\u2014")),
      el("div", {}, el("div", { class: "tc-label" }, t("ui.label.pipeline", "Pipeline")), el("div", { class: "tc-text-sm", id: "info-pipeline" }, "\u2014")),
      el("div", {}, el("div", { class: "tc-label" }, t("ui.label.output_dir", "Ausgabeordner")), el("div", { class: "tc-text-sm tc-mono", id: "info-output-dir" }, "\u2014")),
    ),
  );

  // Phase progress (component-based) — use phases matching current config
  const configPhases = getPhasesForConfig(getConfigState().draft);
  const phases = createPhaseList(configPhases);

  // Resume panel (hidden until phase selected)
  const resumePanel = el("div", { class: "tc-card", id: "resume-panel", style: "display:none" },
    el("div", { class: "tc-card-title tc-flex tc-items-center tc-justify-between" },
      el("span", {}, t("ui.title.resume", "Resume")),
      el("div", { class: "tc-flex tc-gap-2 tc-items-center" },
        el("button", { class: "tc-btn tc-btn-sm", id: "resume-hms-config-btn", style: "display:none", onclick: () => openSelectedHmsPreview() }, t("ui.button.hms_configure", "HMS konfigurieren")),
        el("button", { class: "tc-btn tc-btn-sm", id: "resume-bge-config-btn", style: "display:none", onclick: () => openSelectedBgePreview() }, t("ui.button.bge_configure", "BGE konfigurieren")),
        el("span", { class: "tc-badge tc-badge-info", id: "resume-phase-badge" }, ""),
      ),
    ),
    el("div", { class: "tc-mt-2" },
      el("label", { class: "tc-label" }, t("ui.label.config_yaml", "Config YAML")),
      el("div", { class: "tc-config-section-nav", id: "resume-config-sections" }),
      el("textarea", {
        class: "tc-input tc-mono",
        id: "resume-config-yaml",
        rows: 16,
        style: "width:100%;font-size:0.85em;resize:vertical",
        spellcheck: false,
        oninput: (e) => updateResumeConfigSectionHighlights(e.target.value),
      }),
    ),
    el("div", { class: "tc-mt-2 tc-flex tc-gap-2 tc-items-center tc-flex-wrap" },
      el("label", { class: "tc-label" }, t("ui.label.config_revision", "Config Revision")),
      el("select", { class: "tc-select", id: "resume-config-revision", style: "flex:1 1 auto;min-width:200px" },
        el("option", { value: "" }, t("ui.option.current", "Aktuell")),
      ),
    ),
    el("div", { class: "tc-mt-4 tc-flex tc-gap-3 tc-items-center" },
      el("button", { class: "tc-btn tc-btn-primary", id: "resume-execute-btn", onclick: () => resumeRun() }, t("ui.button.resume_from", "Resume")),
      el("button", { class: "tc-btn", id: "resume-load-revision-btn", onclick: () => loadRevisionIntoEditor() }, t("ui.button.load_revision", "Revision laden")),
      el("span", { class: "tc-text-muted tc-text-sm", id: "resume-hint" }, ""),
    ),
  );

  // Stats panel
  const statsGenerateBtn = el("button", { class: "tc-btn tc-btn-sm", id: "stats-generate-btn", disabled: true, onclick: () => generateStats() }, t("ui.button.generate_stats", "Generate Stats"));
  const statsOpenBtn = el("button", { class: "tc-btn tc-btn-sm", id: "stats-open-btn", disabled: true, onclick: () => { const rid = getRunState().currentRunId; if (rid) openStatsFolder(rid); } }, t("ui.button.open_stats_folder", "Open Stats Folder"));
  const statsReportBtn = el("button", { class: "tc-btn tc-btn-sm", id: "stats-report-btn", disabled: true, onclick: () => { const rid = getRunState().currentRunId; if (rid) openStatsReport(rid); } }, t("ui.button.open_stats_report", "Open Report"));
  const stats = el("div", { class: "tc-card" },
    el("div", { class: "tc-card-title tc-flex tc-items-center tc-justify-between" },
      el("span", {}, t("ui.title.stats", "Stats")),
      el("div", { class: "tc-flex tc-gap-2" }, statsGenerateBtn, statsOpenBtn, statsReportBtn),
    ),
    el("div", { class: "tc-grid-2", id: "run-stats" },
      el("div", {}, el("div", { class: "tc-label" }, t("ui.label.run_id", "Run ID")), el("div", { class: "tc-text-sm tc-mono", id: "stat-run-id" }, "\u2014")),
      el("div", {}, el("div", { class: "tc-label" }, t("ui.label.status", "Status")), el("div", { class: "tc-text-sm", id: "stat-status" }, "\u2014")),
      el("div", {}, el("div", { class: "tc-label" }, t("ui.label.elapsed", "Elapsed")), el("div", { class: "tc-text-sm tc-mono", id: "stat-elapsed" }, "\u2014")),
      el("div", {}, el("div", { class: "tc-label" }, t("ui.label.frames", "Frames")), el("div", { class: "tc-text-sm", id: "stat-frames" }, "\u2014")),
    ),
  );

  const runPreview = createRunImagePreviewPanel("run-monitor-image-preview");

  // Log viewer (component-based)
  const logViewer = createLogViewer();
  activeLogViewer = logViewer;
  const runMonitorTabs = createRunMonitorTabs(resumePanel, logViewer.wrapper);

  // Warning banner — collects calibration/run warnings and shows them as a batch
  const warningBanner = el("div", { id: "run-warning-banner", class: "tc-card", style: "display:none" },
    el("div", { class: "tc-card-title tc-flex tc-items-center tc-gap-2" },
      el("span", { class: "tc-badge tc-badge-warning" }, "⚠"),
      el("span", {}, t("ui.title.warnings", "Warnungen")),
    ),
    el("div", { id: "run-warning-list", class: "tc-flex-col tc-gap-1" }),
  );
  activeWarningBanner = warningBanner;

  page.append(control, runInfo, phases, warningBanner, stats, runPreview, runMonitorTabs);

  // WebSocket listener; released with the page, together with its timers and
  // socket (restoreCurrentRun reconnects and polls again on the next mount).
  const unsubscribeWs = onWebSocketMessage((event) => {
    if (event.type === "ws:message") {
      handleWsMessage(event.data, logViewer, phases, warningBanner);
    } else if (event.type === "ws:open") {
      toast(t("ui.toast.ws_connected", "WebSocket verbunden"), "", "info");
    } else if (event.type === "ws:close") {
      toast(t("ui.toast.ws_disconnected", "WebSocket getrennt"), "", "warning");
    }
  });

  setPhaseClickHandler((phase) => onPhaseSelected(phase, logViewer));
  onPageUnmount(() => {
    unsubscribeWs();
    stopPolling();
    disconnectWebSocket();
    if (activeLogViewer === logViewer) activeLogViewer = null;
    if (activeWarningBanner === warningBanner) activeWarningBanner = null;
  });

  // Defer until the page element is mounted in the DOM. createRunMonitorPage
  // returns the page node which the caller appends — any getElementById calls
  // before that (e.g. setRunButtonsActive) silently find nothing. Yielding via
  // setTimeout(0) guarantees the caller has appended the page before we try
  // to manipulate button elements.
  setTimeout(() => restoreCurrentRun(), 0);
  return page;
}

let pollTimer = null;
let logTailTimer = null;
let logTailSnapshot = null;
let resumePendingTimer = null;
let lastImagePreviewKey = "";
let activeLogViewer = null;
let activeWarningBanner = null;
let replayedRunLogEvents = new Set();
let resumeFeasibilitySeq = 0;
const RESUME_PENDING_TIMEOUT_MS = 120000;
// Kept in sync with the top-level keys of the config schema
// (tile_compile_cpp/tile_compile.schema.json properties) -- every top-level
// section gets a jump-chip, not just a hand-picked subset.
const RESUME_CONFIG_SECTIONS = [
  { key: "output", label: "OUTPUT" },
  { key: "data", label: "DATA" },
  { key: "calibration", label: "CAL" },
  { key: "normalization", label: "NORM" },
  { key: "dithering", label: "DITHER" },
  { key: "linearity", label: "LIN" },
  { key: "registration", label: "REG" },
  { key: "global_metrics", label: "GMETRICS" },
  { key: "chroma_denoise", label: "CHROMA" },
  { key: "astrometry", label: "ASTRO" },
  { key: "stacking", label: "STACKING" },
  { key: "bge", label: "BGE" },
  { key: "pcc", label: "PCC" },
  { key: "hypermetric_stretch", label: "HMS" },
  { key: "runtime_limits", label: "RUNTIME" },
  { key: "reconstruction", label: "RECON" },
];

// Returns the most specific run key for API calls: full path if known, else run_id.
// This allows the backend to locate runs on network drives or non-default runs_dir.
function getRunApiKey() { const { currentRunDir, currentRunId } = getRunState(); return currentRunDir || currentRunId || ""; }

function getResumePending() { return getRunState().resumePending || false; }
function setResumePending(v) { setRunState({ resumePending: v }); }
function getResumeActive() { return getRunState().resumeActive || false; }
function setResumeActive(v) { setRunState({ resumeActive: v }); }
function getResumeFromPhase() { return getRunState().resumeFromPhase || ""; }
function setResumeFromPhase(v) { setRunState({ resumeFromPhase: v || "" }); }

// Sequence of `/status` requests; `resumeStatusEpoch` is the last one issued
// before the current resume request returned (see reconcileBackendStatus).
let statusRequestSeq = 0;
let resumeStatusEpoch = 0;

// Ends the local resume marker. Called when the backend (or the runner's own
// `run_end`) says the resume is over; the runner does not write `resume_end`.
function clearResumeMarker() {
  if (resumePendingTimer) { clearTimeout(resumePendingTimer); resumePendingTimer = null; }
  setRunState({ ...CLEARED_RESUME });
}

// The run is over: stop following it and offer what a finished run offers.
function settleFinishedRun(runId) {
  setRunButtonsActive(false);
  stopPolling();
  disconnectWebSocket();
  if (runId) enableStatsButtons(runId);
  refreshCurrentImagePreview(true);
}

function resumeErrorPayload(error) {
  const payload = error?.payload || {};
  return {
    code: payload.code || payload.error?.code || "",
    message: payload.message || payload.error?.message || error?.message || "",
    details: payload.details || payload.error?.details || {},
  };
}

function currentResumeCachePath(value) {
  const path = String(value || "");
  const legacySuffix = "/.prewarped_cache";
  if (!path.endsWith(legacySuffix)) return path;
  return `${path.slice(0, -legacySuffix.length)}/cache/prewarped_frames`;
}

function currentResumeMessage(value) {
  return String(value || "").replace(/\.prewarped_cache\b/g, "cache/prewarped_frames");
}

// Something already works in the run's directory (409 RUN_ACTIVE), or a stop found nothing to end.
function runActivityMessage(code, details = {}) {
  const en = getUiState().locale === "en";
  if (code === "RUN_ACTIVE" && details.reason === "job_stopping") {
    return en ? "The run was stopped, but its process has not ended yet. Try again in a moment."
      : "Der Run wurde gestoppt, sein Prozess ist aber noch nicht beendet. Bitte gleich noch einmal versuchen.";
  }
  if (code === "RUN_ACTIVE" && details.reason === "being_deleted") {
    return en ? "The run's files are being deleted." : "Die Dateien des Runs werden gerade gelöscht.";
  }
  if (code === "RUN_ACTIVE" && details.reason === "log_recent") {
    return en ? "The run's log was written a short while ago and has no end. Another machine or a container may still compute it. Try again later if you know that nothing does."
      : "Das Protokoll des Runs wurde vor Kurzem noch geschrieben und hat kein Ende. Vielleicht rechnet ihn ein anderer Rechner oder ein Container. Wenn sicher nichts mehr rechnet, später noch einmal versuchen.";
  }
  if (code === "RUN_ACTIVE" && details.reason === "process_unknown_run") {
    return en ? "A runner started on the command line computes a run in this folder, and which one can't be told. Wait until it ends."
      : "Ein auf der Kommandozeile gestarteter Runner rechnet in diesem Ordner, und welcher Run es ist, lässt sich nicht feststellen. Bitte sein Ende abwarten.";
  }
  if (code === "RUN_ACTIVE") {
    return en ? "The run is still being computed or resumed. Wait until it ends, or stop it first."
      : "Der Run rechnet noch oder wird gerade fortgesetzt. Das Ende abwarten oder ihn zuerst stoppen.";
  }
  // Why a filter queue is not started; nothing was written then.
  if (code === "FLAT_PER_FILTER_REQUIRED") {
    const missing = (details.filters || []).join(", ");
    return en ? `Flats are switched on and the queue has several filters. Each filter needs flats of its own (missing: ${missing}). Set a flat folder, flat master or flat pattern in each queue row under Input & Scan.`
      : `Flats sind eingeschaltet und die Queue hat mehrere Filter. Jeder Filter braucht eigene Flats (fehlen für: ${missing}). Bitte unter Input & Scan in jeder Queue-Zeile einen Flat-Ordner, Flat-Master oder ein Flat-Muster angeben.`;
  }
  if (code === "QUEUE_ALL_DISABLED") {
    return en ? "Every queue row is switched off." : "Alle Queue-Zeilen sind ausgeschaltet.";
  }
  if (code === "QUEUE_TARGET_EXISTS" || code === "RUN_TARGET_EXISTS") {
    return en ? `A run or folder of this name exists already: ${details.run_dir || ""}. Choose another run name.`
      : `Ein Lauf oder Ordner dieses Namens besteht bereits: ${details.run_dir || ""}. Bitte einen anderen Run-Namen wählen.`;
  }
  if (code === "QUEUE_PATTERN_NO_MATCH") {
    return en ? `The pattern ${details.pattern} of filter ${details.filter} matches no file in ${details.input_dir}.`
      : `Das Muster ${details.pattern} des Filters ${details.filter} trifft keine Datei in ${details.input_dir}.`;
  }
  if (code === "QUEUE_DUPLICATE_ID") {
    return en ? `Two queue rows would be the run ${details.run_id}. Name their filters differently.`
      : `Zwei Queue-Zeilen ergäben den Lauf ${details.run_id}. Bitte die Filter verschieden benennen.`;
  }
  if (code === "RUN_NOT_ACTIVE") {
    return en ? "This run is not active. Nothing was stopped." : "Dieser Run ist nicht aktiv. Es wurde nichts gestoppt.";
  }
  if (code === "RUN_STOP_AMBIGUOUS") {
    return `${en ? "More than one active run matches. Nothing was stopped." : "Mehrere aktive Runs passen. Es wurde nichts gestoppt."}\n${(details.run_dirs || []).join("\n")}`.trim();
  }
  return "";
}

function formatResumeError(error, phase) {
  const parsed = resumeErrorPayload(error);
  const details = parsed.details || {};
  let title = currentResumeMessage(parsed.message || error?.message || t("ui.error.unknown", "Unbekannter Fehler"));
  let body = "";
  if (parsed.code === "RUN_ACTIVE") {
    title = t("ui.error.resume_not_feasible", "Resume ab {phase} nicht möglich", { phase });
    body = runActivityMessage(parsed.code, details);
  }
  if (parsed.code === "RESUME_PHASE_NOT_FEASIBLE") {
    title = t("ui.error.resume_not_feasible", "Resume ab {phase} nicht möglich", { phase });
    body = currentResumeMessage(parsed.message || "");
    if (details.reason) {
      body += `\nGrund: ${details.reason}`;
    }
    if (details.effective_runner_phase && details.effective_runner_phase !== phase) {
      body += `\nRunner-Phase: ${details.effective_runner_phase}`;
    }
    if (details.cache_dir) {
      body += `\nCache: ${currentResumeCachePath(details.cache_dir)}`;
    }
    if (Array.isArray(details.missing_files) && details.missing_files.length) {
      body += "\n" + t("ui.error.missing_files", "Fehlende Dateien: {files}", {
        files: details.missing_files.join(", ")
      });
    }
    if (Array.isArray(details.feasible_phases) && details.feasible_phases.length) {
      body += "\n" + t("ui.error.feasible_phases", "Mögliche Resume-Phasen: {phases}", {
        phases: details.feasible_phases.join(", ")
      });
    }
  }
  return { title, body: body.trim() };
}

function activateRunMonitorTab(tabId) {
  const root = document.getElementById("run-monitor-work-tabs");
  if (!root) return;
  for (const btn of root.querySelectorAll(".tc-tab")) {
    btn.classList.toggle("active", btn.dataset.workTab === tabId);
    btn.setAttribute("aria-selected", btn.dataset.workTab === tabId ? "true" : "false");
  }
  for (const panel of root.querySelectorAll("[data-work-tab-panel]")) {
    panel.style.display = panel.dataset.workTabPanel === tabId ? "" : "none";
  }
}

function createRunMonitorTabs(resumePanel, logPanel) {
  const tabs = [
    { id: "resume", label: t("ui.title.resume", "Resume"), node: resumePanel },
    { id: "log", label: t("ui.title.live_log", "Live Log"), node: logPanel },
  ];
  const tabButtons = tabs.map((tab, index) => el("button", {
    class: `tc-tab${index === 0 ? " active" : ""}`,
    "data-work-tab": tab.id,
    role: "tab",
    "aria-selected": index === 0 ? "true" : "false",
    onclick: () => activateRunMonitorTab(tab.id),
  }, tab.label));
  const panels = tabs.map((tab, index) => el("div", {
    "data-work-tab-panel": tab.id,
    style: index === 0 ? "" : "display:none",
  }, tab.node));
  return el("div", { class: "tc-flex-col tc-gap-3", id: "run-monitor-work-tabs" },
    el("div", { class: "tc-subtab-bar" },
      el("div", { class: "tc-subtab-list tc-tabs", role: "tablist" }, ...tabButtons),
    ),
    ...panels,
  );
}

function findYamlTopLevelSectionLine(yaml, key) {
  const lines = String(yaml || "").split(/\r?\n/);
  const re = new RegExp(`^${key.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}:\\s*(?:#.*)?$`);
  for (let i = 0; i < lines.length; i++) {
    if (re.test(lines[i])) return i;
  }
  return -1;
}

function focusResumeConfigSection(key) {
  const editor = document.getElementById("resume-config-yaml");
  if (!editor) return;
  const lines = String(editor.value || "").split(/\r?\n/);
  const line = findYamlTopLevelSectionLine(editor.value, key);
  if (line < 0) return;
  let start = 0;
  for (let i = 0; i < line; i++) start += lines[i].length + 1;
  const end = start + lines[line].length;
  editor.focus();
  editor.setSelectionRange(start, end);
  const lineHeight = 18;
  editor.scrollTop = Math.max(0, line * lineHeight - editor.clientHeight * 0.25);
}

function updateResumeConfigSectionHighlights(yaml = "") {
  const container = document.getElementById("resume-config-sections");
  if (!container) return;
  clear(container);
  const found = RESUME_CONFIG_SECTIONS
    .map(section => ({ ...section, line: findYamlTopLevelSectionLine(yaml, section.key) }))
    .filter(section => section.line >= 0);
  if (!found.length) {
    container.appendChild(el("span", { class: "tc-text-muted tc-text-sm" },
      t("ui.state.no_config_sections", "Keine Config-Abschnitte erkannt")));
    return;
  }
  container.appendChild(el("span", { class: "tc-text-muted tc-text-sm" },
    t("ui.label.config_sections", "Config-Abschnitte")));
  for (const section of found) {
    container.appendChild(el("button", {
      class: "tc-config-section-chip",
      title: t("ui.tooltip.config_section_jump", "Springt zum YAML-Abschnitt {section}.", { section: section.label }),
      onclick: () => focusResumeConfigSection(section.key),
    }, section.label));
  }
}

function phaseIndexInCurrentList(phaseName) {
  const phases = getRunState().phases;
  if (!Array.isArray(phases) || !phaseName) return -1;
  return phases.findIndex(p => {
    const name = typeof p === "string" ? p : (p.phase || p.name || "");
    return name === phaseName;
  });
}

function isBeforeResumePhase(phaseName) {
  const resumePhase = getResumeFromPhase();
  if (!resumePhase || !phaseName) return false;
  const phaseIdx = phaseIndexInCurrentList(phaseName);
  const resumeIdx = phaseIndexInCurrentList(resumePhase);
  return phaseIdx >= 0 && resumeIdx >= 0 && phaseIdx < resumeIdx;
}

function refreshCurrentImagePreview(force = false) {
  const { currentRunId, currentRunDir } = getRunState();
  if (!currentRunId) return;
  const key = `${currentRunId}|${currentRunDir || ""}`;
  const body = document.getElementById("run-monitor-image-preview-body");
  if (!force && key === lastImagePreviewKey && body?._previewBuiltKey === key) return;
  lastImagePreviewKey = key;
  loadRunImagePreview(currentRunId, currentRunDir || "", null, "run-monitor-image-preview");
}

function setRunButtonsActive(isRunning) {
  const startBtn = document.getElementById("run-start-btn");
  const stopBtn = document.getElementById("run-stop-btn");
  const resumeBtn = document.getElementById("run-resume-btn");
  const resumeExecBtn = document.getElementById("resume-execute-btn");
  if (startBtn) startBtn.disabled = isRunning;
  if (stopBtn) stopBtn.disabled = !isRunning;
  if (resumeBtn) resumeBtn.disabled = isRunning;
  if (resumeExecBtn) resumeExecBtn.disabled = isRunning;
}

function startPolling(runId) {
  stopPolling();
  startLogTailPolling(runId, getRunState().currentRunDir || "");
  pollTimer = setInterval(async () => {
    await refreshRunStatus(runId);
    // refreshRunStatus applies the backend's status and ends a resume marker
    // once the backend reports a terminal state; the marker alone must not
    // keep the poll (and the disabled buttons) alive.
    if (getResumePending() || getResumeActive()) return;
    const { status: runStatus } = getRunState();
    if (isTerminalRunStatus(runStatus)) {
      stopPolling();
      setRunButtonsActive(false);
      disconnectWebSocket();
    }
  }, 3000);
}

function stopPolling() {
  if (pollTimer) {
    clearInterval(pollTimer);
    pollTimer = null;
  }
  stopLogTailPolling();
}

function savePhaseToStore(phaseName, status, pct) {
  const { phases } = getRunState();
  if (!Array.isArray(phases)) return;
  const updated = phases.map(p => {
    const name = typeof p === "string" ? p : (p.phase || p.name || "");
    if (name === phaseName) {
      if (typeof p === "string") return { phase: p, status, pct };
      return { ...p, status, pct };
    }
    return p;
  });
  setRunState({ phases: updated });
}

function resetRunMonitorNoRun() {
  stopPolling();
  disconnectWebSocket();
  logTailSnapshot = null;
  clearSelectedPhase();
  const neutralPhases = getPhasesForConfig(getConfigState().draft)
    .map(p => ({ ...p, status: "pending", pct: 0 }));
  setPhaseList(neutralPhases);
  setRunState({
    currentRunId: null,
    currentRunDir: null,
    status: null,
    phases: [],
    resumeActive: false,
    resumePending: false,
    resumeFromPhase: "",
  });
  setRunButtonsActive(false);
  for (const [id, value] of [
    ["stat-run-id", "\u2014"],
    ["stat-status", "\u2014"],
    ["stat-elapsed", "\u2014"],
    ["stat-frames", "\u2014"],
    ["info-run-id", "\u2014"],
    ["info-run-dir", "\u2014"],
    ["info-run-name", "\u2014"],
    ["info-status", "\u2014"],
    ["info-pipeline", "\u2014"],
  ]) {
    updateStat(id, value);
  }
  if (activeLogViewer) activeLogViewer.clearLines();
  const preview = document.getElementById("run-monitor-image-preview");
  if (preview) {
    const status = preview.querySelector("[data-preview-status]");
    if (status) status.textContent = t("ui.state.no_run_selected", "Kein Run ausgewählt");
  }
}

async function restoreCurrentRun() {
  try {
    const appState = await api.get(API_ENDPOINTS.app.state);
    const storedRun = getRunState();
    // The backend decides which run is current and whether it is active; the
    // run state persisted in localStorage (status, resume marker) cannot pin
    // a run as running (restoreRunDecision).
    const current = restoreRunDecision(appState?.run?.current, storedRun);
    const scan = appState?.scan?.last_scan;

    // Always show scan info immediately, even without active run
    if (scan) {
      const frames = scan.frames_detected || scan.frames_total || 0;
      if (frames > 0) updateStat("info-frames", frames);
      if (scan.input_path) updateStat("info-output-dir", scan.input_path);
      if (scan.color_mode) updateStat("info-color-mode", scan.color_mode);
    }

    // Also check input-scan store for immediate display
    const inputStore = getStore("input-scan", { scanData: {}, queueItems: [] });
    const sd = inputStore.getState().scanData || {};
    if (sd.input_dir && (!scan || !scan.input_path)) updateStat("info-output-dir", sd.input_dir);
    if (sd.color_mode && (!scan || !scan.color_mode)) updateStat("info-color-mode", sd.color_mode);
    if (sd.run_name) updateStat("info-run-name", sd.run_name);

    if (current?.runId) {
      const runDir = current.runDir || "";
      if (!current.keepResume && (getResumeActive() || getResumePending())) {
        clearResumeMarker();
      }
      setRunState({ currentRunId: current.runId, currentRunDir: runDir || null, status: current.status });
      setRunButtonsActive(current.running);
      updateStat("stat-run-id", current.runId);
      updateStat("stat-status", current.status);
      updateStat("info-run-id", current.runId);
      updateStat("info-status", current.status);
      if (runDir) updateStat("info-run-dir", runDir);
      const runName = current.runId.replace(/_\d{4}-\d{2}-\d{2}.*$/, "");
      updateStat("info-run-name", runName);
      await refreshRunStatus(current.runId);
      refreshCurrentImagePreview();
      // The run's own `/status` is the last word (it also answers when the
      // backend has no current run, e.g. after a restart).
      const isRunning = isActiveRunStatus(getRunState().status);
      setRunButtonsActive(isRunning);
      // Load existing logs from REST endpoint
      await loadInitialLogs(current.runId, activeLogViewer, activeWarningBanner, runDir || getRunState().currentRunDir || "");
      if (isRunning) {
        connectWebSocket(current.runId, getResumeActive() || getResumePending(), runDir || getRunState().currentRunDir || "");
        startPolling(current.runId);
      } else {
        enableStatsButtons(current.runId);
      }
    } else {
      resetRunMonitorNoRun();
    }
  } catch (e) {
    console.error("Run monitor restore failed:", e);
  }
}

function normalizeLogLine(line) {
  return typeof line === "string" ? line : JSON.stringify(line);
}

function formatEventTimestamp(value) {
  const raw = String(value || "");
  const isoMatch = raw.match(/T(\d{2}:\d{2}:\d{2})/);
  if (isoMatch) return isoMatch[1];
  const timeMatch = raw.match(/^(\d{2}:\d{2}:\d{2})/);
  return timeMatch ? timeMatch[1] : (raw || formatTime());
}

function normalizedEventPercent(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return null;
  return numeric >= 0 && numeric <= 1 ? numeric * 100 : numeric;
}

function eventDedupeKey(event) {
  const payload = event?.payload || event || {};
  const values = [
    event?.run_id || payload.run_id || "",
    event?.ts || payload.ts || "",
    event?.type || payload.type || "",
    event?.phase_name || event?.phase || payload.phase_name || payload.phase || "",
    event?.current ?? payload.current ?? "",
    event?.total ?? payload.total ?? "",
    event?.pass || payload.pass || "",
    event?.substep || payload.substep || "",
    event?.status || payload.status || "",
  ];
  return `event:${values.map(value => String(value)).join("|")}`;
}

function addStructuredLogLine(logViewer, event, level, text) {
  if (!logViewer) return;
  const payload = event?.payload || event || {};
  const timestamp = formatEventTimestamp(event?.ts || payload.ts);
  logViewer.addLine(timestamp, level, text, eventDedupeKey(event));
}

function findLogTailStart(previousLines, currentLines) {
  if (!previousLines || previousLines.length === 0) return 0;
  const samePrefix = previousLines.length <= currentLines.length &&
    previousLines.every((line, index) => line === currentLines[index]);
  if (samePrefix) return previousLines.length;

  const maxOverlap = Math.min(previousLines.length, currentLines.length);
  for (let overlap = maxOverlap; overlap > 0; overlap--) {
    let matches = true;
    for (let index = 0; index < overlap; index++) {
      if (previousLines[previousLines.length - overlap + index] !== currentLines[index]) {
        matches = false;
        break;
      }
    }
    if (matches) return overlap;
  }
  return 0;
}

async function loadInitialLogs(runId, logViewer, warningBanner, runDir = "") {
  try {
    const logs = await api.get(API_ENDPOINTS.runs.logs(runId, 250, runDir));
    if (!logs || !Array.isArray(logs.lines)) return;
    const currentLines = logs.lines.map(normalizeLogLine);
    const sameRun = logTailSnapshot &&
      logTailSnapshot.runId === runId &&
      logTailSnapshot.runDir === runDir;
    const firstNewLine = sameRun
      ? findLogTailStart(logTailSnapshot.lines, currentLines)
      : 0;
    logTailSnapshot = { runId, runDir, lines: currentLines };

    for (const line of logs.lines.slice(firstNewLine)) {
      let ts = formatTime();
      let level = "INFO";
      let text = "";
      let evType = "";
      let parsedEvent = null;
      if (typeof line === "string") {
        try {
          const ev = JSON.parse(line);
          parsedEvent = ev;
          ts = formatEventTimestamp(ev.ts);
          level = ev.type === "error" ? "ERROR" : ev.type === "warning" ? "WARN" : "INFO";
          evType = ev.type || "";
          text = formatEventMessage(ev);
        } catch {
          text = line;
        }
      } else {
        ts = line.ts || line.time || formatTime();
        level = normalizeLogLevel(line.level);
        evType = line.type || "";
        text = line.message || line.text || "";
      }
      if (logViewer) {
        if (parsedEvent) addStructuredLogLine(logViewer, parsedEvent, level, text);
        else logViewer.addLine(formatEventTimestamp(ts), level, text);
      } else {
        const body = document.getElementById("log-viewer-body");
        if (!body) continue;
        // Log text is run data: build the row from text nodes, never innerHTML.
        body.appendChild(el("div", { class: "tc-log-line" },
          el("span", { class: "tc-log-time" }, String(ts)),
          el("span", { class: `tc-log-level tc-log-level-${level}` }, level),
          el("span", { class: "tc-log-msg" }, String(text)),
        ));
        body.scrollTop = body.scrollHeight;
      }
      // Feed warnings/errors into the warning banner
      if (warningBanner && (evType === "warning" || evType === "error" || level === "WARN" || level === "ERROR")) {
        addRunWarning(warningBanner, text, evType === "error" || level === "ERROR" ? "error" : "warning");
      }
      if ((getResumePending() || getResumeActive()) && parsedEvent && shouldReplayResumeLogEvent(parsedEvent)) {
        const key = typeof line === "string" ? line : JSON.stringify(parsedEvent);
        if (!replayedRunLogEvents.has(key)) {
          replayedRunLogEvents.add(key);
          handleWsMessage(parsedEvent, activeLogViewer || logViewer, null, activeWarningBanner || warningBanner);
        }
      }
    }
  } catch {}
}

function shouldReplayResumeLogEvent(ev) {
  const type = ev?.type || "";
  return type === "resume_start" ||
    type === "resume_end" ||
    type === "phase_start" ||
    type === "phase_progress" ||
    type === "phase_end" ||
    type === "warning" ||
    type === "error";
}

function startLogTailPolling(runId, runDir = "") {
  stopLogTailPolling();
  if (!runId || !activeLogViewer) return;
  const refresh = () => loadInitialLogs(runId, activeLogViewer, null, runDir || getRunState().currentRunDir || "");
  refresh();
  logTailTimer = setInterval(refresh, 5000);
}

function stopLogTailPolling() {
  if (!logTailTimer) return;
  clearInterval(logTailTimer);
  logTailTimer = null;
}

function formatEventMessage(ev) {
  const type = ev.type || "";
  const payload = ev.payload || ev;
  const phase = String(ev.phase_name || ev.phase || payload.phase_name || payload.phase || "");
  if (type === "phase_start") return `${phase} | ${t("monitor.log.start", "start")}`;
  if (type === "phase_progress") {
    const pctValue = normalizedEventPercent(ev.pct ?? payload.pct ?? ev.progress ?? payload.progress);
    const pct = pctValue != null ? ` (${Math.round(pctValue)}%)` : "";
    const detail = payload.substep || ev.substep || "";
    return `${phase} | ${t("monitor.log.progress", "progress")}${pct}${detail ? ` | ${detail}` : ""}`;
  }
  if (type === "phase_end") {
    const status = payload.status || ev.status || "ok";
    const reason = payload.reason || ev.reason ? ` (${payload.reason || ev.reason})` : "";
    return `${phase} | ${t(`monitor.log.status.${status}`, status)}${reason}`;
  }
  if (type === "run_start") return t("monitor.log.run_started", "Run started");
  if (type === "run_end") return `${t("monitor.log.run_finished", "Run finished")} | ${t(`monitor.log.status.${payload.status || ev.status || "ok"}`, payload.status || ev.status || "ok")}`;
  if (type === "resume_start") {
    const fromPhase = payload.from_phase || ev.from_phase || "";
    return `${t("monitor.log.resume", "Resume")} | ${t("monitor.log.start", "start")} | ${fromPhase}`;
  }
  if (type === "resume_end") {
    const ok = payload.success ?? ev.success ?? false;
    const fromPhase = payload.from_phase || ev.from_phase || "";
    return `${t("monitor.log.resume", "Resume")} | ${ok ? t("monitor.log.ok", "OK") : t("monitor.log.error", "ERROR")} | ${fromPhase}`;
  }
  if (type === "queue_progress") return payload.message || ev.message || t("monitor.log.queue_progress", "Queue progress");
  if (ev.message) return ev.message;
  return type || JSON.stringify(ev).slice(0, 200);
}

function getEventPhaseName(data, payload) {
  const candidates = [
    data?.phase_name,
    payload?.phase_name,
    data?.phase,
    payload?.phase,
  ];
  return candidates.find((value) =>
    typeof value === "string" && value.length > 0 && value !== "null"
  ) || "";
}

async function refreshRunStatus(runId) {
  try {
    const requestSeq = ++statusRequestSeq;
    // With its directory a run outside the default runs folder is found after a backend restart too.
    const { currentRunId, currentRunDir } = getRunState();
    const status = await api.get(API_ENDPOINTS.runs.status(runId, currentRunId === runId ? currentRunDir : ""));
    if (!status) return;

    // The backend's status is authoritative. The only answer ignored is a
    // terminal one to a request sent before the resume request returned: it
    // describes the run before the resume. The backend marks the resume job
    // running before it answers the resume request, so every later terminal
    // status means the resume is over -- the runner writes no `resume_end`.
    const decision = reconcileBackendStatus(getRunState(), status.status, { requestSeq, resumeEpoch: resumeStatusEpoch });
    if (decision.action === "ignore") {
      if (status.run_dir) setRunState({ currentRunDir: status.run_dir });
      return;
    }
    if (decision.clearResume) clearResumeMarker();

    // Resume events and the log-tail replay are the authoritative live source
    // for the phase list. The in-place runner has historically emitted a
    // normal `run_start`; do not let a stale reconstructed snapshot replace
    // newer local phase progress while a resume is active.
    const keepLiveResumePhases = getResumePending() || getResumeActive();
    if (status.phases && Array.isArray(status.phases) && !keepLiveResumePhases) {
      // Merge backend statuses into the canonical phase order; out-of-order or
      // stale phase names from older runs must not appear at the bottom.
      const basePhases = getPhasesForConfig();
      const statusMap = new Map();
      for (const p of status.phases) {
        const name = p.phase || p.phase_name || "";
        if (name) statusMap.set(name, p);
      }
      const mergedPhases = basePhases.map(p => {
        const s = statusMap.get(p.phase);
        return {
          phase: p.phase,
          label: p.label,
          status: s?.status || "pending",
          pct: s?.pct ?? s?.progress ?? 0,
        };
      });
      setPhaseList(mergedPhases);
      setRunState({ phases: mergedPhases });
    }

    updateStat("info-run-id", status.run_id || runId);
    updateStat("info-run-dir", status.run_dir || "\u2014");
    updateStat("info-status", status.status || "\u2014");
    setRunState({
      status: status.status || getRunState().status || null,
      currentRunDir: status.run_dir || getRunState().currentRunDir || null,
    });
    updateStat("info-color-mode", status.color_mode || "\u2014");
    updateStat("info-pipeline", "Forward Drizzle");

    if (status.run_dir) {
      updateStat("info-output-dir", status.run_dir + "/outputs");
      refreshCurrentImagePreview();
    }

    const runName = (status.run_id || runId).replace(/_\d{4}-\d{2}-\d{2}.*$/, "");
    updateStat("info-run-name", runName);

    const queue = status.queue;
    if (Array.isArray(queue) && queue.length > 0) {
      let totalInputs = 0;
      for (const item of queue) {
        if (item.input_dir) totalInputs++;
      }
      if (totalInputs > 0) updateStat("info-frames", `${queue.length} Queue Items`);
    }

    updateStat("stat-run-id", status.run_id || runId);
    updateStat("stat-status", status.status || "\u2014");
    setRunButtonsActive(decision.running);
    if (decision.wasResuming && decision.clearResume) {
      settleFinishedRun(status.run_id || runId);
      const panel = document.getElementById("resume-panel");
      if (panel) panel.style.display = "none";
    }

    if (status.status === "running" || status.status === "completed") {
      const appState = await api.get(API_ENDPOINTS.app.state).catch(() => null);
      const scan = appState?.scan?.last_scan;
      if (scan) {
        const frames = scan.frames_detected || scan.frames_total || 0;
        if (frames > 0) updateStat("info-frames", frames);
      }
    }
  } catch {}
}

async function startRun() {
  try {
    const inputStore = getStore("input-scan", { scanData: {}, queueItems: [] });
    const sd = inputStore.getState().scanData || {};
    const queue = inputStore.getState().queueItems || [];

    if (!sd.input_dir && (!queue || queue.length === 0)) {
      toastError(t("ui.toast.run_start_failed", "Start fehlgeschlagen"), t("ui.error.no_input_dir", "Kein Eingabeordner festgelegt. Bitte zuerst unter Input & Scan konfigurieren."));
      return;
    }

    // Validate config before starting
    toast(t("ui.toast.validating", "Validiere Config..."), "", "info");
    const validation = await validateConfig();
    if (validation?.errors?.length > 0) {
      const firstError = validation.errors[0];
      const errMsg = typeof firstError === "string" ? firstError : `${firstError.path || firstError.field || ""}: ${firstError.message || firstError.msg || ""}`.trim();
      toastError(t("ui.toast.run_start_failed", "Start fehlgeschlagen"), t("ui.error.config_invalid", "Config ungültig") + ` (${validation.errors.length} Fehler): ${errMsg}`);
      return;
    }

    const pccStore = getStore("pcc", { pccData: {} });
    const pccCatalogDir = pccStore.getState().pccData?.catalog_dir || "";

    const astroStore = getStore("astrometry", {});
    const astapDataDir = astroStore.getState().astapDataDir || "";

    let configYaml = getOutgoingConfig().yaml || getConfigState().configYaml || "";
    if (configYaml && pccCatalogDir) {
      configYaml = injectSirilCatalogDir(configYaml, pccCatalogDir);
    }
    if (configYaml && astapDataDir) {
      configYaml = injectAstapDataDir(configYaml, astapDataDir);
    }

    // Inject calibration settings from Input & Scan tab into config YAML.
    // Effective = panel state if the user touched it, else derived from the
    // config draft itself — an untouched panel must not silently drop a
    // calibration block (or keep one the UI shows as disabled).
    const calValues = getEffectiveCalValues();
    if (configYaml && calValues && Object.keys(calValues).length > 0) {
      configYaml = injectCalibrationIntoYaml(configYaml, calValues);
    }

    // Re-check the configured paths on the YAML the run will actually get
    // (after the Input & Scan / ASTAP / catalog injections above). A path
    // whose data the run needs and that has no standard replacement stops
    // the start here; the runner repeats the same check authoritatively.
    const pathIssues = await checkRunConfigPaths(configYaml);
    const blockingPaths = pathIssues.filter(i => i.blocking);
    if (blockingPaths.length) {
      clearRunWarnings();
      showPathIssuesInBanner(pathIssues);
      toastError(t("ui.toast.run_start_failed", "Start fehlgeschlagen"),
        t("ui.error.path_issues_blocking", "Der Run braucht Daten aus Pfaden, die auf diesem Rechner nicht existieren: {details}",
          { details: blockingPaths.map(i => i.key).join(", ") }));
      return;
    }

    const payload = {
      input_dir: sd.input_dir || "",
      runs_dir: sd.runs_dir || "",
      run_name: sd.run_name || "",
      object_name: sd.object_name || "",
      target: sd.object_name || "",
      color_mode: sd.color_mode || "",
      ...runFrameLimit(sd),
      queue: queue.length > 0 ? queue : undefined,
      config_yaml: configYaml || undefined,
    };

    toast(t("ui.toast.run_starting", "Run wird gestartet..."), "", "info");
    clearRunWarnings();
    if (pathIssues.length) {
      showPathIssuesInBanner(pathIssues);
      toast(t("ui.toast.path_issues_warning", "Pfad-Warnungen"),
        t("ui.path_check.run_warning", "{count} konfigurierte Pfade fehlen; Standardpfad oder Ersatz wird verwendet.", { count: pathIssues.length }),
        "warning");
    }
    let result;
    try {
      result = await api.post(API_ENDPOINTS.runs.start, payload);
    } catch (startErr) {
      if (startErr.status === 403 &&
          startErr.payload?.code === "PATH_NOT_ALLOWED") {
        const deniedPath = startErr.payload?.details?.path ||
                           startErr.payload?.details?.denied_path ||
                           sd.input_dir || "";
        const granted = await promptGrantRoot(deniedPath,
                                              startErr.payload?.details?.allowed_roots);
        if (granted) {
          result = await api.post(API_ENDPOINTS.runs.start, payload);
        } else {
          throw startErr;
        }
      } else {
        throw startErr;
      }
    }
    const runId = result?.run_id || result?.id;
    if (runId) {
      replayedRunLogEvents = new Set();
      const newPhases = getPhasesForConfig(getConfigState().draft).map(p => ({ phase: p.phase, status: "pending", pct: 0, label: p.label }));
      setRunState({ currentRunId: runId, currentRunDir: result?.run_dir || null, status: "running", phases: newPhases, resumeActive: false, resumePending: false, resumeFromPhase: "" });
      setRunButtonsActive(true);
      updateStat("stat-run-id", runId);
      updateStat("stat-status", "running");
      setPhaseList(newPhases);
      connectWebSocket(runId, false, result?.run_dir || "");
      startPolling(runId);
      toastSuccess(t("ui.toast.run_started", "Run gestartet"), runId);
      refreshRunStatus(runId);
    }
  } catch (e) {
    const parsed = resumeErrorPayload(e);
    toastError(t("ui.toast.run_start_failed", "Start fehlgeschlagen"), runActivityMessage(parsed.code, parsed.details) || e.message);
  }
}

async function stopRun() {
  const { currentRunId, currentRunDir } = getRunState();
  if (!currentRunId) return;
  try {
    const result = await api.post(API_ENDPOINTS.runs.stop(currentRunId), currentRunDir ? { run_dir: currentRunDir } : {});
    if (result?.ok === false) {
      toastError(t("ui.toast.stop_failed", "Stop fehlgeschlagen"), runActivityMessage(result.reason) || result.message || "");
      await refreshRunStatus(currentRunId);
      return;
    }
    setRunState({ status: "stopped", resumeFromPhase: "" });
    setRunButtonsActive(false);
    updateStat("stat-status", "stopped");
    updateStat("info-status", "stopped");
    stopPolling();
    disconnectWebSocket();
    toastSuccess(t("ui.toast.run_stopped", "Run gestoppt"));
  } catch (e) {
    const parsed = resumeErrorPayload(e);
    toastError(t("ui.toast.stop_failed", "Stop fehlgeschlagen"), runActivityMessage(parsed.code, parsed.details) || e.message);
  }
}

async function resumeRun() {
  const { currentRunId } = getRunState();
  if (!currentRunId) {
    toastError(t("ui.toast.resume_failed", "Resume fehlgeschlagen"), t("ui.error.no_run", "Kein Run ausgewählt"));
    return false;
  }
  const phase = getSelectedPhase();
  if (!phase) {
    toastError(t("ui.toast.resume_failed", "Resume fehlgeschlagen"), t("ui.error.no_phase", "Bitte eine Phase anklicken um Resume zu starten"));
    return false;
  }
  const configYaml = document.getElementById("resume-config-yaml")?.value || "";
  try {
    const payload = {
      from_phase: phase,
      config_yaml: configYaml,
    };
    const { currentRunDir } = getRunState();
    if (currentRunDir) payload.run_dir = currentRunDir;
    const revSelect = document.getElementById("resume-config-revision");
    if (revSelect?.value) payload.config_revision_id = revSelect.value;
    toast(t("ui.toast.resuming", `Resume ab ${phase}...`), "", "info");
    if (activeLogViewer) activeLogViewer.addLine(formatTime(), "INFO", `Resume | queued | ${phase}`);
    const result = await api.post(API_ENDPOINTS.runs.resume(currentRunId), payload);
    const jobId = result?.job_id;
    // Status requests sent until now describe the run before this resume.
    resumeStatusEpoch = statusRequestSeq;
    replayedRunLogEvents = new Set();
    setResumePending(true);
    setResumeFromPhase(phase);
    if (resumePendingTimer) clearTimeout(resumePendingTimer);
    resumePendingTimer = setTimeout(() => {
      if (getResumePending() && activeLogViewer) {
        activeLogViewer.addLine(formatTime(), "WARN", `Resume | waiting for live events | ${phase}`);
      }
    }, RESUME_PENDING_TIMEOUT_MS);
    setRunState({ status: "running" });
    setRunButtonsActive(true);
    updateStat("stat-status", "running");
    updateStat("info-status", `running — ${phase}`);
    const newPhases = resetPhasesForResume(phase);
    if (newPhases.length > 0) {
      // resetPhasesForResume updates the visible list optimistically. Render the
      // same state explicitly as well, so the DOM and persisted monitor state
      // cannot diverge when a resume is initiated after navigation/restoration.
      setPhaseList(newPhases);
      setRunState({ phases: newPhases });
    }
    refreshRunStatus(currentRunId);
    connectWebSocket(currentRunId, true, currentRunDir || "");
    startPolling(currentRunId);
    if (jobId) monitorResumeStartup(jobId, phase, currentRunId);
    activateRunMonitorTab("log");
    toastSuccess(t("ui.toast.run_resumed", "Run fortgesetzt"), `${phase}`);
    return true;
  } catch (e) {
    const formatted = formatResumeError(e, phase);
    toastError(t("ui.toast.resume_failed", "Resume fehlgeschlagen"), formatted.body || formatted.title);
    return false;
  }
}

async function monitorResumeStartup(jobId, phase, runId) {
  for (let attempt = 0; attempt < 20 && getResumePending(); attempt++) {
    await new Promise(resolve => setTimeout(resolve, 500));
    let job;
    try {
      job = await api.get(API_ENDPOINTS.jobs.byId(jobId));
    } catch {
      continue;
    }
    const state = String(job?.state || "").toLowerCase();
    if (state === "ok" || state === "completed") {
      // A short resume can finish before any poll; let the backend's status
      // end the resume marker.
      await refreshRunStatus(runId);
      return;
    }
    if (!["error", "failed", "cancelled"].includes(state)) continue;

    setResumePending(false);
    setResumeActive(false);
    setResumeFromPhase("");
    if (resumePendingTimer) {
      clearTimeout(resumePendingTimer);
      resumePendingTimer = null;
    }
    stopPolling();
    disconnectWebSocket();
    setRunButtonsActive(false);
    const detail = String(job?.data?.stderr || job?.data?.stdout || job?.error ||
      t("ui.toast.resume_failed", "Resume fehlgeschlagen")).trim();
    if (activeLogViewer) activeLogViewer.addLine(formatTime(), "ERROR", `Resume | failed | ${phase} | ${detail}`);
    // The reason first: warnings about migrated config keys are not why the resume failed.
    const zeilen = detail.split(/\r?\n/).map((z) => z.trim()).filter(Boolean);
    const warnungen = zeilen.filter((z) => z.startsWith("[CONFIG-MIGRATION] WARN"));
    const grund = zeilen.filter((z) => !z.startsWith("[CONFIG-MIGRATION] WARN")).join("\n");
    toastError(t("ui.toast.resume_failed", "Resume fehlgeschlagen"),
      grund && warnungen.length
        ? `${grund}\n${t("ui.toast.resume_failed_warnings", "({n} Hinweise zu alten Config-Schlüsseln stehen im Log.)", { n: warnungen.length })}`
        : detail);
    await refreshRunStatus(runId);
    return;
  }
}

async function checkResumeFeasibility(phase) {
  const seq = ++resumeFeasibilitySeq;
  const { currentRunId, currentRunDir, status } = getRunState();
  const hint = document.getElementById("resume-hint");
  const resumeExecBtn = document.getElementById("resume-execute-btn");
  if (!phase || !currentRunId) return false;

  if (resumeExecBtn) resumeExecBtn.disabled = true;
  if (hint) hint.textContent = t("ui.message.resume_checking", "Prüfe Resume-Möglichkeit...");

  try {
    const payload = { from_phase: phase, dry_run: true };
    if (currentRunDir) payload.run_dir = currentRunDir;
    const editor = document.getElementById("resume-config-yaml");
    if (editor?.value?.trim()) payload.config_yaml = editor.value;
    const revSelect = document.getElementById("resume-config-revision");
    if (revSelect?.value) payload.config_revision_id = revSelect.value;

    await api.post(API_ENDPOINTS.runs.resume(currentRunId), payload);
    if (seq !== resumeFeasibilitySeq || getSelectedPhase() !== phase) return false;
    if (hint) hint.textContent = t("ui.message.resume_feasible", "Resume ab {phase} ist möglich.", { phase });
    if (resumeExecBtn) resumeExecBtn.disabled = status === "running";
    return true;
  } catch (e) {
    if (seq !== resumeFeasibilitySeq || getSelectedPhase() !== phase) return false;
    const formatted = formatResumeError(e, phase);
    if (hint) hint.textContent = formatted.body || formatted.title;
    if (resumeExecBtn) resumeExecBtn.disabled = true;
    toastError(formatted.title, formatted.body || e.message);
    return false;
  }
}

async function onPhaseSelected(phase, logViewer) {
  activateRunMonitorTab("resume");
  const panel = document.getElementById("resume-panel");
  const badge = document.getElementById("resume-phase-badge");
  const hint = document.getElementById("resume-hint");
  const hmsButton = document.getElementById("resume-hms-config-btn");
  const bgeButton = document.getElementById("resume-bge-config-btn");
  const resumeExecBtn = document.getElementById("resume-execute-btn");
  if (!phase) {
    ++resumeFeasibilitySeq;
    if (panel) panel.style.display = "none";
    if (hmsButton) hmsButton.style.display = "none";
    if (bgeButton) bgeButton.style.display = "none";
    if (resumeExecBtn) resumeExecBtn.disabled = getRunState().status === "running";
    return;
  }
  if (panel) panel.style.display = "";
  if (badge) badge.textContent = phase;
  if (hmsButton) hmsButton.style.display = phase === "HYPERMETRIC_STRETCH" ? "" : "none";
  if (bgeButton) bgeButton.style.display = phase === "BGE" ? "" : "none";
  if (hint) hint.textContent = t("ui.message.resume_hint", "Config wird geladen...");
  if (resumeExecBtn) resumeExecBtn.disabled = true;
  await loadRunConfig(phase);
  await checkResumeFeasibility(phase);
  loadConfigRevisions();
}

function openSelectedHmsPreview() {
  const { currentRunId, currentRunDir } = getRunState();
  const editor = document.getElementById("resume-config-yaml");
  if (!currentRunId || !editor?.value.trim()) {
    toastError(t("ui.toast.hms_preview_failed", "HMS-Vorschau fehlgeschlagen"), t("ui.error.no_config", "Config YAML ist leer"));
    return;
  }
  openHmsPreview({
    runId: currentRunId, runDir: currentRunDir, yaml: editor.value,
    onApply: async (updatedYaml) => { editor.value = updatedYaml; updateResumeConfigSectionHighlights(updatedYaml); if (!await resumeRun()) throw new Error("Resume failed"); },
  });
}

function openSelectedBgePreview() {
  const { currentRunId, currentRunDir } = getRunState();
  const editor = document.getElementById("resume-config-yaml");
  if (!currentRunId || !editor?.value.trim()) {
    toastError(t("ui.toast.bge_preview_failed", "BGE-Vorschau fehlgeschlagen"), t("ui.error.no_config", "Config YAML ist leer"));
    return;
  }
  openBgePreview({
    runId: currentRunId, runDir: currentRunDir, yaml: editor.value,
    onApply: async (updatedYaml) => { editor.value = updatedYaml; updateResumeConfigSectionHighlights(updatedYaml); if (!await resumeRun()) throw new Error(t("ui.toast.resume_failed", "Resume failed")); },
  });
}

async function loadRunConfig(phase) {
  const { currentRunId } = getRunState();
  if (!currentRunId) return;
  try {
    const resp = await api.get(API_ENDPOINTS.runs.config(getRunApiKey()));
    const yaml = resp?.config_yaml || resp?.config || "";
    const editor = document.getElementById("resume-config-yaml");
    if (editor) {
      editor.value = yaml;
      updateResumeConfigSectionHighlights(yaml);
    }
    const hint = document.getElementById("resume-hint");
    if (hint) hint.textContent = yaml ? t("ui.message.resume_ready", "Bereit zum Resume") : t("ui.message.resume_no_config", "Keine Config gefunden");
    return true;
  } catch (e) {
    const hint = document.getElementById("resume-hint");
    if (hint) hint.textContent = `Error: ${e.message}`;
    return false;
  }
}

async function loadConfigRevisions() {
  const { currentRunId } = getRunState();
  if (!currentRunId) return;
  try {
    const resp = await api.get(API_ENDPOINTS.runs.configRevisions(getRunApiKey()));
    const select = document.getElementById("resume-config-revision");
    if (!select) return;
    select.innerHTML = "";
    select.appendChild(el("option", { value: "" }, t("ui.option.current", "Aktuell")));
    const items = resp?.items || [];
    for (const item of items) {
      const id = item.revision_id || item.id || "";
      const label = item.label || item.source || id;
      const created = item.created_at ? ` (${item.created_at.split("T")[0]})` : "";
      select.appendChild(el("option", { value: id }, `${label}${created}`));
    }
  } catch {}
}

async function loadRevisionIntoEditor() {
  const { currentRunId } = getRunState();
  if (!currentRunId) return;
  const select = document.getElementById("resume-config-revision");
  const revId = select?.value;
  if (!revId) {
    if (await loadRunConfig(getSelectedPhase()))
      toastSuccess(t("ui.toast.config_loaded", "Config geladen"));
    return;
  }
  try {
    const resp = await api.get(API_ENDPOINTS.runs.configRevision(getRunApiKey(), revId));
    const yaml = resp?.config || "";
    const editor = document.getElementById("resume-config-yaml");
    if (editor) {
      editor.value = yaml;
      updateResumeConfigSectionHighlights(yaml);
    }
    toastSuccess(t("ui.toast.revision_loaded", "Revision geladen"));
  } catch (e) {
    toastError(t("ui.toast.revision_load_failed", "Revision laden fehlgeschlagen"), e.message);
    return;
  }
  // The loaded revision can differ from the config the last feasibility
  // check ran against (or from the run-start config the button's current
  // enabled/disabled state reflects) -- re-check against what is now
  // actually in the editor so the button state and hint match it, instead
  // of silently keeping a stale result from before the revision was loaded.
  const phase = getSelectedPhase();
  if (phase) await checkResumeFeasibility(phase);
}

function handleWsMessage(data, logViewer, phases, warningBanner) {
  if (!data) return;

  const type = data.type || "";
  const payload = data.payload || data;

  // Log lines — backend sends type "log_line" with message in payload.message
  if (type === "log_line" || type === "log") {
    const msg = payload.message || payload.text || data.message || data.text || "";
    const level = payload.level || data.level || (type === "error" || type === "warning" ? type.toUpperCase() : "INFO");
    addStructuredLogLine(logViewer, data, level, msg);
  }

  // Warning / error events also go to log and warning banner
  if (type === "warning" || type === "error") {
    const msg = payload.message || payload.text || data.message || data.text || JSON.stringify(payload);
    addStructuredLogLine(logViewer, data, type.toUpperCase(), msg);
    if (warningBanner) addRunWarning(warningBanner, msg, type);
  }

  // Phase events: phase_start, phase_progress, phase_end
  // Backend sends both a numeric phase id and a readable phase_name. Prefer
  // the readable name so it can address the phase-list entry directly.
  if (type === "phase_start" || type === "phase_progress" || type === "phase_end") {
    const phaseName = getEventPhaseName(data, payload);
    if (!phaseName || phaseName === "null") return;
    // The resume WebSocket cursor starts at the resume boundary, so these
    // events belong to the resumed execution even before `resume_start` is
    // observed. Do not discard an early phase event while the runner is
    // starting; it is the only live progress signal in that interval.
    const pct = normalizedEventPercent(data.pct ?? payload.pct ?? payload.progress ?? data.progress) ?? 0;
    const label = payload.label || null;
    if (getResumeActive() && isBeforeResumePhase(phaseName)) {
      addStructuredLogLine(logViewer, data, "INFO", formatEventMessage(data));
      return;
    }
    if ((getResumePending() || getResumeActive()) && type === "phase_start") {
      const existing = getRunState().phases;
      if (Array.isArray(existing) && existing.length > 0) {
        setPhaseList(existing);
      }
    }
    const status = type === "phase_start" ? "running" : type === "phase_end" ? (payload.status || "ok") : (payload.status || "running");
    updatePhaseState(phaseName, status, pct, label);
    savePhaseToStore(phaseName, status, pct);
    if (payload.elapsed || data.elapsed) updateStat("stat-elapsed", payload.elapsed || data.elapsed);
    // Also log phase events through the shared localized formatter.
    addStructuredLogLine(logViewer, data, "INFO", formatEventMessage(data));
  }

  // Run status with full phase array. The socket is opened after the resume
  // request returned, so its snapshot is the backend's authoritative state: a
  // terminal one ends the resume marker (the runner writes no `resume_end`).
  if (type === "run_status") {
    const runStatus = data.state || payload.status || data.status || "";
    const sync = reconcileRunEvent(getRunState(), data);
    if (sync.settle) clearResumeMarker();
    const acceptSnapshot = (!getResumePending() && !getResumeActive()) || runStatus === "running";
    if (acceptSnapshot) {
      // Live phase events (or the REST log-tail fallback) advance the visible
      // resume state. Do not overwrite them with a snapshot while the resume
      // marker is active; this also protects old runs that lack that marker.
      if (payload.phases && Array.isArray(payload.phases) &&
          !getResumePending() && !getResumeActive()) {
        setPhaseList(payload.phases);
        setRunState({ phases: payload.phases });
      }
      if (runStatus) {
        updateStat("stat-status", runStatus);
        updateStat("info-status", runStatus);
        setRunState({ status: runStatus });
        setRunButtonsActive(runStatus === "running");
      }
      const currentPhase = payload.current_phase || data.phase || "";
      if (currentPhase && currentPhase !== "null" && runStatus === "running") {
        updateStat("info-status", `${runStatus} — ${currentPhase}`);
      }
    }
    if (sync.settle) {
      settleFinishedRun(getRunState().currentRunId);
      const panel = document.getElementById("resume-panel");
      if (panel) panel.style.display = "none";
    }
  }

  // Resume events
  if (type === "resume_start") {
    setResumePending(false);
    setResumeActive(true);
    if (resumePendingTimer) { clearTimeout(resumePendingTimer); resumePendingTimer = null; }
    const fromPhase = payload.from_phase || data.from_phase || "";
    setResumeFromPhase(fromPhase);
    addStructuredLogLine(logViewer, data, "INFO", formatEventMessage(data));
    if (fromPhase) {
      updatePhaseState(fromPhase, "running", 0);
      savePhaseToStore(fromPhase, "running", 0);
      updateStat("info-status", `running — ${fromPhase}`);
    }
    setRunState({ status: "running" });
    setRunButtonsActive(true);
  }
  if (type === "resume_end") {
    setResumePending(false);
    setResumeActive(false);
    setResumeFromPhase("");
    if (resumePendingTimer) { clearTimeout(resumePendingTimer); resumePendingTimer = null; }
    const success = payload.success ?? data.success ?? false;
    const fromPhase = payload.from_phase || data.from_phase || "";
    addStructuredLogLine(logViewer, data, success ? "INFO" : "ERROR", formatEventMessage(data));
    if (success) {
      if (fromPhase) {
        updatePhaseState(fromPhase, "ok", 100);
        savePhaseToStore(fromPhase, "ok", 100);
      }
      updateStat("stat-status", "completed");
      updateStat("info-status", "completed");
      setRunState({ status: "completed" });
      setRunButtonsActive(false);
      stopPolling();
      disconnectWebSocket();
      toastSuccess(t("ui.toast.run_done", "Run abgeschlossen"));
      enableStatsButtons(getRunState().currentRunId);
      clearSelectedPhase();
      refreshCurrentImagePreview();
      const panel = document.getElementById("resume-panel");
      if (panel) panel.style.display = "none";
      // Refresh full status from backend to get all final phase states
      refreshRunStatus(getRunState().currentRunId);
    } else {
      updateStat("stat-status", "failed");
      updateStat("info-status", "failed");
      setRunState({ status: "failed" });
      setRunButtonsActive(false);
      stopPolling();
      const err = payload.error || data.error || "";
      toastError(t("ui.toast.resume_failed", "Resume fehlgeschlagen"), err || fromPhase);
    }
  }

  // Queue progress
  if (type === "queue_progress" && payload) {
    if (payload.message) logViewer.addLine(data.ts || formatTime(), "INFO", payload.message);
  }

  // A resumed runner ends with `run_end` (with `resume_from`), not with
  // `resume_end`. The resume socket's cursor starts at the resume boundary, so
  // a `run_end` on it belongs to this resume and ends the marker.
  let runEnd = null;
  if (type === "run_end") {
    runEnd = reconcileRunEvent(getRunState(), data);
    if (runEnd.settle) clearResumeMarker();
  }

  // Other terminal events while a resume is pending or active describe the
  // run before the resume; skip them.
  if ((getResumePending() || getResumeActive()) && type !== "resume_end") {
    return;
  }
  const terminalStatuses = ["completed", "failed", "cancelled", "aborted", "error", "done", "finished", "ok"];
  // A phase's or the downstream block's own `status: "ok"` is not the run's.
  const ownStatusEvent = type.startsWith("phase_") || type === "downstream_end";
  const statusStr = ownStatusEvent ? "" : String(data.status || payload.status || payload.state || "").toLowerCase();
  if (type === "run_end" || type === "run_start" || terminalStatuses.includes(statusStr)) {
    if (type === "run_start") {
      logViewer.addLine(data.ts || formatTime(), "INFO", "Run gestartet");
      return;
    }
    // `run_end.status` is the runner's outcome word (`final_image_ready`), not
    // a run status; the `/status` refresh below brings the backend's value.
    const finalStatus = runEnd ? runEnd.status : (data.status || payload.status || payload.state || "completed");
    updateStat("stat-status", finalStatus);
    updateStat("info-status", finalStatus);
    setRunState({ status: finalStatus });
    setRunButtonsActive(false);
    stopPolling();
    if (type === "run_end") {
      if (runEnd?.settle) {
        clearSelectedPhase();
        const panel = document.getElementById("resume-panel");
        if (panel) panel.style.display = "none";
      }
      disconnectWebSocket();
      toastSuccess(t("ui.toast.run_done", "Run abgeschlossen"));
      enableStatsButtons(getRunState().currentRunId);
      refreshCurrentImagePreview();
      if (getRunState().currentRunId) refreshRunStatus(getRunState().currentRunId);
    }
  }
}

function updateStat(id, value) {
  const el = document.getElementById(id);
  if (el) el.textContent = String(value);
}

function formatTime() {
  const d = new Date();
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}:${String(d.getSeconds()).padStart(2, "0")}`;
}

const runWarnings = new Set();

function addRunWarning(banner, msg, type) {
  if (!msg || !banner) return;
  const key = `${type}:${msg}`;
  if (runWarnings.has(key)) return;
  runWarnings.add(key);

  const list = banner.querySelector("#run-warning-list");
  if (!list) return;

  const isError = type === "error";
  const item = el("div", {
    class: `tc-text-sm tc-flex tc-items-start tc-gap-2 ${isError ? "tc-text-error" : "tc-text-warning"}`,
    style: "padding:4px 0",
  },
    el("span", { style: "flex-shrink:0" }, isError ? "✖" : "⚠"),
    el("span", {}, msg),
  );
  list.appendChild(item);
  banner.style.display = "";
}

async function checkRunConfigPaths(configYaml) {
  if (!configYaml) return [];
  try {
    const res = await api.post(API_ENDPOINTS.config.validate, { yaml: configYaml });
    return Array.isArray(res?.path_issues) ? res.path_issues : [];
  } catch {
    // The runner performs the same check before any phase and aborts itself.
    return [];
  }
}

function showPathIssuesInBanner(issues) {
  const banner = document.getElementById("run-warning-banner");
  for (const i of issues) {
    // Same text as the runner's warning event, so addRunWarning de-duplicates.
    addRunWarning(banner, `Config path ${i.key}: ${i.message}`, i.blocking ? "error" : "warning");
  }
}

function clearRunWarnings() {
  runWarnings.clear();
  const banner = document.getElementById("run-warning-banner");
  if (banner) {
    banner.style.display = "none";
    const list = banner.querySelector("#run-warning-list");
    if (list) list.innerHTML = "";
  }
}

function injectCalibrationIntoYaml(yaml, cal) {
  if (!yaml || !cal) return yaml;

  const normPath = (p) => (p || "").replace(/\\/g, '/');

  const sourceFor = (type) => {
    const explicitSource = cal[`${type}_source`];
    if (explicitSource === "master" || explicitSource === "dir") return explicitSource;
    const explicitUseMaster = cal[`${type}_use_master`];
    if (typeof explicitUseMaster === "boolean") return explicitUseMaster ? "master" : "dir";
    const hasMaster = Boolean((cal[`${type}_master`] || "").trim());
    const hasDir = Boolean((cal[`${type}_dir`] || "").trim());
    return hasMaster && !hasDir ? "master" : "dir";
  };

  const effective = (type) => {
    const source = sourceFor(type);
    const master = normPath((cal[`${type}_master`] || "").trim());
    const dir = normPath(cal[`${type}_dir`] || "");
    return {
      useMaster: source === "master",
      dir: source === "master" ? "" : dir,
      master: source === "master" ? master : "",
    };
  };

  const bias = effective("bias");
  const dark = effective("dark");
  const flat = effective("flat");

  const entries = [
    ["use_bias", cal.bias_enabled ? "true" : "false"],
    ...(cal.bias_enabled ? [
      ["bias_use_master", bias.useMaster ? "true" : "false"],
      ["bias_dir", bias.dir],
      ["bias_master", bias.master],
    ] : [
      ["bias_use_master", "false"],
      ["bias_dir", ""],
      ["bias_master", ""],
    ]),
    ["use_dark", cal.dark_enabled ? "true" : "false"],
    ...(cal.dark_enabled ? [
      ["dark_use_master", dark.useMaster ? "true" : "false"],
      ["darks_dir", dark.dir],
      ["dark_master", dark.master],
    ] : [
      ["dark_use_master", "false"],
      ["darks_dir", ""],
      ["dark_master", ""],
    ]),
    ["use_flat", cal.flat_enabled ? "true" : "false"],
    ...(cal.flat_enabled ? [
      ["flat_use_master", flat.useMaster ? "true" : "false"],
      ["flats_dir", flat.dir],
      ["flat_master", flat.master],
    ] : [
      ["flat_use_master", "false"],
      ["flats_dir", ""],
      ["flat_master", ""],
    ]),
  ];

  for (const [yamlKey, rawVal] of entries) {
    if (rawVal === undefined || rawVal === null) continue;
    const strVal = typeof rawVal === "string" ? `"${rawVal}"` : String(rawVal);
    const replaceRegex = new RegExp(`^(\\s*)${yamlKey}:\\s*.*$`, "m");
    if (replaceRegex.test(yaml)) {
      yaml = yaml.replace(replaceRegex, `$1${yamlKey}: ${strVal}`);
    } else {
      // Key doesn't exist yet — insert under calibration: section
      yaml = insertKeyUnderSection(yaml, "calibration", yamlKey, strVal);
    }
  }
  return yaml;
}

function insertKeyUnderSection(yaml, section, key, value) {
  const sectionRegex = new RegExp(`^(${section}:\\s*\\n)`, "m");
  if (sectionRegex.test(yaml)) {
    return yaml.replace(sectionRegex, `$1  ${key}: ${value}\n`);
  }
  // Section doesn't exist — append it
  return yaml + `\n${section}:\n  ${key}: ${value}\n`;
}

function injectAstapDataDir(yaml, dataDir) {
  if (!yaml || !dataDir) return yaml;
  const safeDir = dataDir.replace(/\\/g, '/');
  // Replace any existing astap_data_dir value (empty, null, or existing path)
  if (/astap_data_dir:/m.test(yaml)) {
    return yaml.replace(/astap_data_dir:.*$/m, `astap_data_dir: "${safeDir}"`);
  }
  if (/^astrometry:/m.test(yaml)) {
    return yaml.replace(/^astrometry:/m, `astrometry:\n  astap_data_dir: "${safeDir}"`);
  }
  return yaml + `\nastrometry:\n  astap_data_dir: "${safeDir}"\n`;
}

function injectSirilCatalogDir(yaml, catalogDir) {
  if (!yaml || !catalogDir) return yaml;
  const safeCatalogDir = catalogDir.replace(/\\/g, '/');
  if (/siril_catalog_dir:\s*(?:~|null|""|'')\s*$/m.test(yaml)) {
    return yaml.replace(/siril_catalog_dir:\s*(?:~|null|""|'')\s*$/m, `siril_catalog_dir: "${safeCatalogDir}"`);
  }
  if (!/siril_catalog_dir:/m.test(yaml)) {
    if (/^pcc:/m.test(yaml)) {
      return yaml.replace(/^pcc:/m, `pcc:\n  siril_catalog_dir: "${safeCatalogDir}"`);
    }
    return yaml + `\npcc:\n  siril_catalog_dir: "${safeCatalogDir}"\n`;
  }
  return yaml;
}

function enableStatsButtons(runId) {
  const genBtn = document.getElementById("stats-generate-btn");
  const openBtn = document.getElementById("stats-open-btn");
  const reportBtn = document.getElementById("stats-report-btn");
  if (genBtn) genBtn.disabled = !runId;
  if (openBtn) openBtn.disabled = true;
  if (reportBtn) reportBtn.disabled = true;
  if (runId) checkStatsAvailable(runId);
}

async function checkStatsAvailable(runId) {
  try {
    const status = await api.get(API_ENDPOINTS.runs.statsStatus(runId));
    const openBtn = document.getElementById("stats-open-btn");
    const reportBtn = document.getElementById("stats-report-btn");
    const hasReport = !!status?.report_path;
    if (openBtn) openBtn.disabled = !hasReport;
    if (reportBtn) reportBtn.disabled = !hasReport;
  } catch {}
}

async function generateStats() {
  const runId = getRunState().currentRunId;
  if (!runId) return;
  const genBtn = document.getElementById("stats-generate-btn");
  if (genBtn) genBtn.disabled = true;
  try {
    toast(t("ui.toast.stats_generating", "Stats werden generiert..."), "", "info");
    const result = await api.post(API_ENDPOINTS.runs.stats(runId), {});
    const jobId = result?.job_id;
    if (jobId) {
      await pollJob(jobId, { intervalMs: 1000, timeoutMs: 120000 });
      toastSuccess(t("ui.toast.stats_done", "Stats generiert"));
      await checkStatsAvailable(runId);
    } else {
      await checkStatsAvailable(runId);
    }
  } catch (e) {
    toastError(t("ui.toast.stats_failed", "Stats-Generierung fehlgeschlagen"), e.message);
  } finally {
    if (genBtn) genBtn.disabled = false;
  }
}
