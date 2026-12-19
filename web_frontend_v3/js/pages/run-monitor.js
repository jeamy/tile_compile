// js/pages/run-monitor.js – Sub-Tab: Run Monitor

import { el, clear } from "../utils/dom.js";
import { t } from "../i18n/i18n.js";
import { createPhaseList, setPhaseList, updatePhaseState, setPhaseClickHandler, getSelectedPhase, clearSelectedPhase, selectPhase, resetPhasesForResume, getPhasesForConfig } from "../components/phase-list.js";
import { createLogViewer } from "../components/log-viewer.js";
import { connectWebSocket, disconnectWebSocket, onWebSocketMessage } from "../components/ws-manager.js";
import { api } from "../api/client.js";
import { API_ENDPOINTS } from "../api/endpoints.js";
import { loadAiTrafficLines } from "../components/ai-traffic.js";
import { toast, toastSuccess, toastError } from "../components/toast.js";
import { getRunState, setRunState } from "../state/run-state.js";
import { CLEARED_RESUME, isActiveRunStatus, isTerminalRunStatus, reconcileBackendStatus, reconcileRunEvent, restoreRunDecision } from "../state/run-status-sync.js";
import { setAiState } from "../state/ai-state.js";
import { getStore } from "../state/store.js";
import { getConfigState, setConfigState, validateConfig, getOutgoingConfig } from "../state/config-state.js";
import { parseYaml } from "../utils/yaml-parse.js";
import { pollJob } from "../utils/poll.js";
import { openStatsFolder, openStatsReport } from "../utils/stats-utils.js";
import { normalizeLogLevel } from "../utils/log.js";
import { onPageUnmount } from "../utils/page-lifecycle.js";
import { promptGrantRoot } from "../components/path-picker-modal.js";
import { openHmsPreview } from "../components/hms-preview.js";
import { openBgePreview } from "../components/bge-preview.js";
import { getEffectiveCalValues } from "./input-scan.js";
import { createPostRunAdvicePanel } from "../components/post-run-advice.js";
import { createRunImagePreviewPanel, loadRunImagePreview } from "../components/run-image-preview.js";
import { getFeatureFlags } from "../state/feature-flags.js";

function createCompletionAnalysisPanel() {
  const trafficId = "completion-analysis-traffic";
  const trafficArrow = el("span", { "aria-hidden": "true" }, "\u25be");
  const trafficHeader = el("div", {
    class: "tc-accordion-header",
    role: "button",
    tabindex: "0",
    "aria-expanded": "true",
    onclick: toggleTraffic,
    onkeydown: (event) => {
      if (event.key !== "Enter" && event.key !== " ") return;
      event.preventDefault();
      toggleTraffic();
    },
  }, trafficArrow, " " + t("ui.title.ai_traffic", "KI-Datenverkehr"));
  function toggleTraffic() {
    const open = traffic.classList.toggle("open");
    trafficArrow.textContent = open ? "\u25be" : "\u25b8";
    trafficHeader.setAttribute("aria-expanded", String(open));
  }
  const traffic = el("div", { class: "tc-accordion open", id: "completion-analysis-traffic-panel" },
    trafficHeader,
    el("div", { class: "tc-accordion-body" },
      el("div", { class: "tc-flex tc-gap-2 tc-items-center tc-mb-2" },
        el("button", {
          class: "tc-btn tc-btn-sm",
          title: t("ui.tooltip.ai.refresh_traffic", "Lädt den persistenten PI/KI-Traffic-Log aus dem Sidecar."),
          onclick: () => loadCompletionAnalysisTrafficLog(),
        }, t("ui.button.refresh", "Aktualisieren")),
        el("span", { class: "tc-text-muted tc-text-sm", id: `${trafficId}-status` },
          t("ui.state.not_loaded", "nicht geladen")),
      ),
      el("div", { class: "tc-log-viewer", id: trafficId, style: { maxHeight: "260px" } },
        el("div", { class: "tc-text-muted" }, t("ui.state.no_traffic", "Keine Daten")),
      ),
    ),
  );

  return el("div", { class: "tc-card", id: "run-completion-analysis", style: "display:none" },
    el("div", { class: "tc-card-title tc-flex tc-items-center tc-justify-between tc-gap-2" },
      el("span", {}, t("ui.title.completion_analysis", "KI-Ergebnisanalyse")),
      el("button", {
        class: "tc-btn tc-btn-sm tc-btn-primary",
        id: "completion-analysis-refresh",
        onclick: () => requestCompletionAnalysis(),
      }, t("ui.button.create_analysis", "KI-Analyse erstellen")),
    ),
    el("div", { class: "tc-text-sm tc-text-muted", id: "completion-analysis-status" },
      t("ui.state.completion_analysis_waiting", "Wartet auf einen abgeschlossenen Run.")),
    el("div", { class: "tc-flex-col tc-gap-3 tc-mt-3", id: "completion-analysis-content" }),
    el("div", { class: "tc-mt-3" }, traffic),
  );
}

export function createRunMonitorPage() {
  // A page rebuild (including browser navigation back to this tab) only resets
  // UI polling. The server-side completion job continues independently.
  stopCompletionAnalysisPolling();
  stopCompletionAnalysisTrafficPolling();
  completionAnalysisCacheLoads.clear();
  completionAnalysisLoading = false;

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
      window.open(`/ui/run_dashboard.html?run=${encodeURIComponent(currentRunId || "")}${rd}`, "_blank");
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

  const { aiEnabled, jevEnabled } = getFeatureFlags();
  const runPreview = createRunImagePreviewPanel("run-monitor-image-preview");
  const completionAnalysis = aiEnabled ? createCompletionAnalysisPanel() : null;
  const postRunAdvice = jevEnabled ? createPostRunAdvicePanel("post-run-advice", { onApply: applyPostRunAdvice }) : null;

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

  page.append(...[control, runInfo, phases, warningBanner, stats, completionAnalysis, postRunAdvice, runPreview, runMonitorTabs].filter(Boolean));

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
let completionAnalysisPollTimer = null;
let completionAnalysisTrafficTimer = null;
let completionAnalysisPollInFlight = false;
let completionAnalysisPollGeneration = 0;
let completionAnalysisNotifiedId = "";
let replayedRunLogEvents = new Set();
let resumeFeasibilitySeq = 0;
let currentCompletionAnalysis = null;
let completionAnalysisLoading = false;
const completionAnalysisCacheLoads = new Set();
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

// Dock handoff only changes the visible draft. Saving and Resume remain separate user actions.
window.addEventListener("tc-assistant-resume-draft", event => {
  const detail = event.detail;
  const editor = document.getElementById("resume-config-yaml");
  if (!detail || editor !== detail.editor || getRunApiKey() !== detail.ref || editor?.value !== detail.baseline || typeof detail.yaml !== "string") return;
  editor.value = detail.yaml;
  updateResumeConfigSectionHighlights(detail.yaml);
  const panel = document.getElementById("resume-panel");
  if (panel) panel.style.display = "";
  const hint = document.getElementById("resume-hint");
  if (hint) hint.textContent = t("ui.message.resume_ready", "Bereit zum Resume");
  detail.accepted = true;
});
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

function completionAnalysisText(value, fallback = "") {
  if (typeof value === "string") return value;
  if (!value || typeof value !== "object") return fallback;
  return String(value.title || value.message || value.text || value.reason || fallback);
}

function renderCompletionAnalysis(analysis) {
  const panel = document.getElementById("run-completion-analysis");
  const status = document.getElementById("completion-analysis-status");
  const content = document.getElementById("completion-analysis-content");
  const actionButton = document.getElementById("completion-analysis-refresh");
  if (!panel || !status || !content) return;
  panel.style.display = "";
  const analysisStatus = String(analysis?.status || "").toLowerCase();
  const isRunning = analysisStatus === "running" || analysisStatus === "pending";
  clear(content);
  currentCompletionAnalysis = analysis?.has_analysis ? analysis : null;
  if (actionButton) actionButton.disabled = completionAnalysisLoading || isRunning;

  if (isRunning) {
    if (actionButton) actionButton.textContent = t("ui.button.analyze_again", "Erneut analysieren");
    status.textContent = `${t("ui.state.completion_analysis_running", "KI analysiert stacked_rgb.fits...")} ${t("ui.state.background_running", "(läuft im Hintergrund)")}`;
    return;
  }

  if (!analysis?.has_analysis) {
    if (actionButton) {
      actionButton.textContent = t("ui.button.create_analysis", "KI-Analyse erstellen");
      actionButton.disabled = completionAnalysisLoading;
    }
    if (analysisStatus === "error") {
      const message = analysis?.error?.message || t("ui.state.completion_analysis_failed", "Ergebnisanalyse fehlgeschlagen.");
      status.textContent = message;
      content.appendChild(el("div", { class: "tc-text-sm tc-text-error" }, message));
    } else {
      status.textContent = analysis?.status === "AI_DISABLED"
        ? t("ui.state.completion_analysis_disabled", "KI-Analyse ist deaktiviert.")
        : t("ui.state.completion_analysis_unavailable", "Noch keine Ergebnisanalyse verfügbar.");
    }
    return;
  }

  if (actionButton) {
    actionButton.textContent = t("ui.button.analyze_again", "Erneut analysieren");
    actionButton.disabled = false;
  }
  status.textContent = t("ui.state.completion_analysis_ready", "Analyse von {artifact} abgeschlossen.", {
    artifact: analysis?.source_artifact?.path || "outputs/stacked_rgb.fits",
  });
  if (analysis.summary) content.appendChild(el("div", { class: "tc-text-sm" }, analysis.summary));

  const findings = Array.isArray(analysis.findings) ? analysis.findings : [];
  if (findings.length) {
    const list = el("div", { class: "tc-flex-col tc-gap-2" });
    for (const finding of findings) {
      const title = completionAnalysisText(finding, t("ui.label.finding", "Befund"));
      const evidence = finding && typeof finding === "object" ? completionAnalysisText(finding.evidence) : "";
      const recommendation = finding && typeof finding === "object" ? completionAnalysisText(finding.recommendation) : "";
      list.appendChild(el("div", { class: "tc-run-chat-list-item" },
        el("div", { class: "tc-text-sm" }, title),
        evidence ? el("div", { class: "tc-text-sm tc-text-muted" }, evidence) : null,
        recommendation ? el("div", { class: "tc-text-sm" }, recommendation) : null,
      ));
    }
    content.appendChild(el("div", {},
      el("div", { class: "tc-label" }, t("ui.title.findings", "Befunde")),
      list,
    ));
  }

  const updates = Array.isArray(analysis.validated_updates) ? analysis.validated_updates : [];
  if (updates.length) {
    const list = el("div", { class: "tc-flex-col tc-gap-1" });
    for (const update of updates) {
      list.appendChild(el("div", { class: "tc-run-chat-list-item" },
        el("div", { class: "tc-text-sm tc-mono" }, `${update.path}: ${JSON.stringify(update.value)}`),
        update.reason ? el("div", { class: "tc-text-sm tc-text-muted" }, update.reason) : null,
      ));
    }
    content.appendChild(el("div", {},
      el("div", { class: "tc-label" }, t("ui.title.validated_parameter_updates", "Validierte Parameterverbesserungen")),
      list,
    ));
  }

  const resume = analysis.resume_recommendation || {};
  if (resume.from_phase) {
    content.appendChild(el("div", {},
      el("div", { class: "tc-label" }, t("ui.title.resume_recommendation", "Resume-Empfehlung")),
      el("div", { class: "tc-text-sm tc-mono" }, resume.from_phase),
      resume.reason ? el("div", { class: "tc-text-sm tc-text-muted" }, resume.reason) : null,
      el("div", { class: "tc-text-sm tc-text-warning" },
        t("ui.message.resume_requires_dry_run", "Die Machbarkeit wird vor dem Resume per Dry-Run geprüft.")),
    ));
  } else if (resume.reason) {
    content.appendChild(el("div", {},
      el("div", { class: "tc-label" }, t("ui.title.resume_recommendation", "Resume-Empfehlung")),
      el("div", { class: "tc-text-sm tc-text-warning" }, resume.reason),
    ));
  }

  content.appendChild(el("div", { class: "tc-flex tc-gap-2 tc-flex-wrap" },
    el("button", {
      class: "tc-btn tc-btn-primary",
      disabled: !analysis.config_yaml || updates.length === 0,
      onclick: () => applyCompletionConfigToNewRun(),
    }, t("ui.button.apply_for_new_run", "Für neuen Run übernehmen")),
    el("button", {
      class: "tc-btn",
      disabled: !analysis.config_yaml || !resume.from_phase,
      onclick: () => prepareCompletionResume(false),
    }, t("ui.button.prepare_resume", "Parameter übernehmen & Resume vorbereiten")),
    el("button", {
      class: "tc-btn",
      disabled: !analysis.config_yaml || !resume.from_phase,
      onclick: () => prepareCompletionResume(true),
    }, t("ui.button.apply_and_resume", "Übernehmen & Resume")),
  ));
}

function completionAnalysisIsRunning(analysis) {
  const status = String(analysis?.status || "").toLowerCase();
  return status === "running" || status === "pending";
}

function renderCompletionAnalysisTrafficLog(items) {
  const container = document.getElementById("completion-analysis-traffic");
  if (!container) return;
  clear(container);
  if (!Array.isArray(items) || items.length === 0) {
    container.appendChild(el("div", { class: "tc-text-muted" }, t("ui.state.no_traffic", "Keine Daten")));
    return;
  }
  for (const line of items.slice(-100)) {
    container.appendChild(el("div", { class: "tc-text-sm tc-mono" }, String(line)));
  }
  container.scrollTop = container.scrollHeight;
}

async function loadCompletionAnalysisTrafficLog() {
  try {
    renderCompletionAnalysisTrafficLog(
      await loadAiTrafficLines(document.getElementById("completion-analysis-traffic-status")));
  } catch {
    // The status line shows the error; the poll tries again.
  }
}

function startCompletionAnalysisTrafficPolling() {
  stopCompletionAnalysisTrafficPolling();
  loadCompletionAnalysisTrafficLog();
  completionAnalysisTrafficTimer = setInterval(() => loadCompletionAnalysisTrafficLog(), 1500);
}

function stopCompletionAnalysisTrafficPolling() {
  if (!completionAnalysisTrafficTimer) return;
  clearInterval(completionAnalysisTrafficTimer);
  completionAnalysisTrafficTimer = null;
}

async function pollCompletionAnalysisState(generation = completionAnalysisPollGeneration) {
  if (generation !== completionAnalysisPollGeneration || completionAnalysisPollInFlight) return;
  const { currentRunId, status: runStatus } = getRunState();
  if (!currentRunId || runStatus !== "completed") {
    stopCompletionAnalysisPolling();
    stopCompletionAnalysisTrafficPolling();
    return;
  }
  completionAnalysisPollInFlight = true;
  try {
    const result = await api.get(API_ENDPOINTS.runs.completionAnalysis(currentRunId));
    if (generation !== completionAnalysisPollGeneration ||
        getRunState().currentRunId !== currentRunId) return;
    renderCompletionAnalysis(result);
    if (completionAnalysisIsRunning(result)) {
      if (!completionAnalysisTrafficTimer) startCompletionAnalysisTrafficPolling();
      return;
    }
    stopCompletionAnalysisPolling();
    stopCompletionAnalysisTrafficPolling();
    loadCompletionAnalysisTrafficLog();
    const notificationId = String(result?.analysis_id || "");
    if (result?.has_analysis && notificationId && notificationId !== completionAnalysisNotifiedId) {
      completionAnalysisNotifiedId = notificationId;
      toastSuccess(t("ui.toast.completion_analysis_done", "Ergebnisanalyse abgeschlossen"));
    } else if (String(result?.status || "").toLowerCase() === "error" &&
               notificationId !== completionAnalysisNotifiedId) {
      completionAnalysisNotifiedId = notificationId;
      toastError(
        t("ui.toast.completion_analysis_failed", "Ergebnisanalyse fehlgeschlagen"),
        result?.error?.message || t("ui.state.completion_analysis_failed", "Ergebnisanalyse fehlgeschlagen."),
      );
    }
  } catch {
    // A transient GET failure must not stop the backend job or status polling.
  } finally {
    completionAnalysisPollInFlight = false;
  }
}

function startCompletionAnalysisPolling() {
  stopCompletionAnalysisPolling();
  const generation = ++completionAnalysisPollGeneration;
  pollCompletionAnalysisState(generation);
  completionAnalysisPollTimer = setInterval(() => pollCompletionAnalysisState(generation), 1500);
}

function stopCompletionAnalysisPolling() {
  completionAnalysisPollGeneration += 1;
  if (!completionAnalysisPollTimer) return;
  clearInterval(completionAnalysisPollTimer);
  completionAnalysisPollTimer = null;
}

async function requestCompletionAnalysis() {
  const { currentRunId, currentRunDir, status: runStatus } = getRunState();
  if (!currentRunId || runStatus !== "completed" || completionAnalysisLoading) return;
  const panel = document.getElementById("run-completion-analysis");
  const status = document.getElementById("completion-analysis-status");
  const actionButton = document.getElementById("completion-analysis-refresh");
  if (panel) panel.style.display = "";
  if (status) status.textContent = `${t("ui.state.completion_analysis_running", "KI analysiert stacked_rgb.fits...")} ${t("ui.state.background_running", "(läuft im Hintergrund)")}`;
  if (actionButton) actionButton.disabled = true;
  completionAnalysisLoading = true;
  let continuesInBackground = false;
  startCompletionAnalysisTrafficPolling();
  try {
    const payload = { force: true };
    if (currentRunDir) payload.run_dir = currentRunDir;
    const result = await api.post(API_ENDPOINTS.runs.completionAnalysis(currentRunId), payload);
    continuesInBackground = completionAnalysisIsRunning(result);
    renderCompletionAnalysis(result);
    if (continuesInBackground) {
      startCompletionAnalysisPolling();
    } else if (result?.has_analysis) {
      completionAnalysisNotifiedId = String(result?.analysis_id || "");
      toastSuccess(t("ui.toast.completion_analysis_done", "Ergebnisanalyse abgeschlossen"));
    }
  } catch (error) {
    currentCompletionAnalysis = null;
    if (status) status.textContent = error.message || t("ui.state.completion_analysis_failed", "Ergebnisanalyse fehlgeschlagen.");
    toastError(t("ui.toast.completion_analysis_failed", "Ergebnisanalyse fehlgeschlagen"), error.message);
  } finally {
    completionAnalysisLoading = false;
    if (!continuesInBackground) {
      stopCompletionAnalysisTrafficPolling();
      loadCompletionAnalysisTrafficLog();
      if (actionButton) actionButton.disabled = false;
    }
  }
}

async function maybeLoadCompletionAnalysis(status) {
  if (!getFeatureFlags().aiEnabled) return;  // the panel does not exist; do not request AI data for it either
  const { currentRunId, currentRunDir } = getRunState();
  const panel = document.getElementById("run-completion-analysis");
  if (status !== "completed" || !currentRunId) {
    stopCompletionAnalysisPolling();
    stopCompletionAnalysisTrafficPolling();
    if (panel) panel.style.display = "none";
    return;
  }
  if (panel) panel.style.display = "";
  const key = `${currentRunId}|${currentRunDir || ""}`;
  if (completionAnalysisCacheLoads.has(key)) return;
  completionAnalysisCacheLoads.add(key);
  try {
    const cached = await api.get(API_ENDPOINTS.runs.completionAnalysis(currentRunId));
    if (getRunState().currentRunId !== currentRunId) return;
    renderCompletionAnalysis(cached);
    loadCompletionAnalysisTrafficLog();
    if (completionAnalysisIsRunning(cached)) {
      startCompletionAnalysisTrafficPolling();
      startCompletionAnalysisPolling();
    }
  } catch {
    renderCompletionAnalysis({ has_analysis: false });
  }
}

async function applyCompletionConfigToNewRun() {
  const yaml = currentCompletionAnalysis?.config_yaml || "";
  if (!yaml) return false;
  const parsed = parseYaml(yaml);
  setConfigState({ draft: parsed, draftYaml: yaml, dirty: true, validation: currentCompletionAnalysis.validation || null });
  const validation = await validateConfig();
  if (validation?.valid === false || validation?.errors?.length) {
    toastError(t("ui.toast.config_invalid", "Config ungültig"), t("ui.error.completion_config_revalidation_failed", "Die übernommene Config konnte nicht erneut validiert werden."));
    return false;
  }
  toastSuccess(t("ui.toast.parameters_applied_for_new_run", "Parameter für neuen Run übernommen"));
  return true;
}

async function prepareCompletionResume(startImmediately) {
  const analysis = currentCompletionAnalysis;
  const phase = analysis?.resume_recommendation?.from_phase || "";
  if (!analysis?.config_yaml || !phase) return false;
  await applyResumeRecommendation(phase);
  const editor = document.getElementById("resume-config-yaml");
  if (editor) {
    editor.value = analysis.config_yaml;
    updateResumeConfigSectionHighlights(editor.value);
  }
  const feasible = await checkResumeFeasibility(phase);
  if (!feasible || !startImmediately) return feasible;
  const confirmed = window.confirm(t("ui.confirm.apply_and_resume", "Validierte Parameter übernehmen und den Run ab {phase} fortsetzen?", { phase }));
  return confirmed ? resumeRun() : false;
}

// Wired into the post-run-advice card (Jev-Nachbetrachtung): "resumeMode"/"minResumePhase" were already combined there
// from the selected suggestions against `advice.resume_phase_order`. Mirrors prepareCompletionResume/
// applyCompletionConfigToNewRun above -- same two actions the KI-Ergebnisanalyse card already offers, just fed from Jev's
// suggestions instead. Never starts anything itself: a full-run patch only fills the config draft (Start stays a separate
// click in Run Control); a resume patch only fills and dry-run-checks the Resume tab (Resume stays a separate click there).
async function applyPostRunAdvice({ patchedYaml, resumeMode, minResumePhase }) {
  if (resumeMode === "full_run") {
    setConfigState({ draft: parseYaml(patchedYaml), draftYaml: patchedYaml, dirty: true });
    const validation = await validateConfig();
    if (validation?.valid === false || validation?.errors?.length) {
      toastError(t("ui.toast.config_invalid", "Config ungültig"), t("ui.post_run.revalidation_failed", "Die übernommene Config konnte nicht erneut validiert werden."));
      return;
    }
    toastSuccess(t("ui.toast.parameters_applied_for_new_run", "Parameter für neuen Run übernommen"));
    return;
  }
  if (!minResumePhase) return;
  await applyResumeRecommendation(minResumePhase);
  const editor = document.getElementById("resume-config-yaml");
  if (editor) {
    editor.value = patchedYaml;
    updateResumeConfigSectionHighlights(editor.value);
  }
  const feasible = await checkResumeFeasibility(minResumePhase);
  if (feasible) {
    toastSuccess(t("ui.post_run.resume_prepared", "Resume ab {phase} vorbereitet.", { phase: minResumePhase }));
    activateRunMonitorTab("resume");
  }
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

function formatResumeError(error, phase) {
  const parsed = resumeErrorPayload(error);
  const details = parsed.details || {};
  let title = currentResumeMessage(parsed.message || error?.message || t("ui.error.unknown", "Unbekannter Fehler"));
  let body = "";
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

async function applyResumeRecommendation(phase, statusEl = null) {
  if (!phase) return;
  selectPhase(phase, { notify: false });
  await onPhaseSelected(phase, activeLogViewer);
  if (statusEl) statusEl.textContent = t("ui.message.phase_selected", "Phase ausgewählt");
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
  stopCompletionAnalysisPolling();
  stopCompletionAnalysisTrafficPolling();
  completionAnalysisCacheLoads.clear();
  completionAnalysisLoading = false;
  completionAnalysisPollInFlight = false;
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
  currentCompletionAnalysis = null;
  const completionPanel = document.getElementById("run-completion-analysis");
  if (completionPanel) completionPanel.style.display = "none";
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
    const status = await api.get(API_ENDPOINTS.runs.status(runId));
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
    maybeLoadCompletionAnalysis(status.status);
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
      queue: queue.length > 0 ? queue : undefined,
      config_yaml: configYaml || undefined,
      jev_saved_proposal_id: !getConfigState().dirty ? getConfigState().jevSavedProposalId || undefined : undefined,
    };

    toast(t("ui.toast.run_starting", "Run wird gestartet..."), "", "info");
    setAiState({ currentAnalysis: null });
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
      setRunState({ currentRunId: runId, currentRunDir: result?.run_dir || getRunState().currentRunDir || null, status: "running", phases: newPhases, resumeActive: false, resumePending: false, resumeFromPhase: "" });
      setRunButtonsActive(true);
      updateStat("stat-run-id", runId);
      updateStat("stat-status", "running");
      setPhaseList(newPhases);
      connectWebSocket(runId, false, result?.run_dir || getRunState().currentRunDir || "");
      startPolling(runId);
      toastSuccess(t("ui.toast.run_started", "Run gestartet"), runId);
      refreshRunStatus(runId);
    }
  } catch (e) {
    const jevConflict = e.status === 409 &&
      ["JEV_PROPOSAL_STALE", "JEV_PROPOSAL_UNSUPPORTED"].includes(e.payload?.error?.code);
    if (jevConflict) setConfigState({ jevSavedProposalId: "" });
    toastError(t("ui.toast.run_start_failed", "Start fehlgeschlagen"), jevConflict
      ? t("ui.jev.run_link_conflict", "Jev-Zuordnung passt nicht mehr. Vorschlag und Eingaben prüfen oder ohne Jev-Zuordnung erneut starten.")
      : e.message);
  }
}

async function stopRun() {
  const { currentRunId } = getRunState();
  if (!currentRunId) return;
  try {
    await api.post(API_ENDPOINTS.runs.stop(currentRunId), {});
    setRunState({ status: "stopped", resumeFromPhase: "" });
    setRunButtonsActive(false);
    updateStat("stat-status", "stopped");
    updateStat("info-status", "stopped");
    stopPolling();
    disconnectWebSocket();
    toastSuccess(t("ui.toast.run_stopped", "Run gestoppt"));
  } catch (e) {
    toastError(t("ui.toast.stop_failed", "Stop fehlgeschlagen"), e.message);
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
    toastError(t("ui.toast.resume_failed", "Resume fehlgeschlagen"), detail);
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
