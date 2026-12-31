import { api } from "../api/client.js";
import { API_ENDPOINTS } from "../api/endpoints.js";
import { zeigenKnopf } from "../ki/zeigen.js";
import { eingabeDialog, frage, meldung } from "../utils/dialog.js";
import { t } from "../i18n/i18n.js";

const FEATURE_PHASE = 2;

const OPERATION_LABELS = {
  sharpen: ["liveImage.operation.sharpen", "Sharpen"],
  denoise: ["liveImage.operation.denoise", "Reduce noise"],
  rmgreen: ["liveImage.operation.rmgreen", "Remove green cast"],
  clahe: ["liveImage.operation.clahe", "Apply local contrast (CLAHE)"],
  bilateral: ["liveImage.operation.bilateral", "Edge-preserving noise smoothing"],
  threshold: ["liveImage.operation.threshold", "Set black and white point"],
  invert: ["liveImage.operation.invert", "Invert image"],
  crop: ["liveImage.operation.crop", "Crop image"],
  crop_rotated: ["liveImage.operation.cropRotated", "Rotate and crop image"],
  reset: ["liveImage.operation.reset", "Reset image"],
  unpurple: ["liveImage.operation.unpurple", "Remove purple fringing"],
  fixbanding: ["liveImage.operation.fixbanding", "Reduce banding"],
  star_desaturation: ["liveImage.operation.starDesaturation", "Desaturate bright stars"],
  dehaze: ["liveImage.operation.dehaze", "Reduce haze"],
  levels: ["liveImage.operation.levels", "Adjust levels"],
  curves: ["liveImage.operation.curves", "Adjust curves"],
  shadow_recovery: ["liveImage.operation.shadowRecovery", "Recover shadows"],
  highlight_recovery: ["liveImage.operation.highlightRecovery", "Recover highlights"],
  color_balance: ["liveImage.operation.colorBalance", "Adjust color balance"],
  local_contrast: ["liveImage.operation.localContrast", "Increase local contrast"],
  chroma_denoise: ["liveImage.operation.chromaDenoise", "Reduce color noise"],
  config_optimization: ["liveImage.operation.configOptimization", "Apply configuration optimization"],
};

function signedOperationLabel(type, params) {
  const value = Number(
    type === "brightness"
      ? (params.midtones ?? params.shadows ?? params.highlights ?? 0)
      : (params.amount ?? 0)
  );
  if (type === "brightness") {
    if (Number(params.shadows) > 0) return ["liveImage.operation.shadowsUp", "Brighten shadows"];
    if (Number(params.highlights) < 0) return ["liveImage.operation.highlightsDown", "Darken highlights"];
    return value < 0
      ? ["liveImage.operation.brightnessDown", "Decrease brightness"]
      : ["liveImage.operation.brightnessUp", "Increase brightness"];
  }
  if (type === "contrast") {
    return value < 0
      ? ["liveImage.operation.contrastDown", "Decrease contrast"]
      : ["liveImage.operation.contrastUp", "Increase contrast"];
  }
  if (type === "saturation") {
    return value < 0
      ? ["liveImage.operation.saturationDown", "Decrease saturation"]
      : ["liveImage.operation.saturationUp", "Increase saturation"];
  }
  if (type === "vibrance") {
    return value < 0
      ? ["liveImage.operation.vibranceDown", "Decrease vibrance"]
      : ["liveImage.operation.vibranceUp", "Increase vibrance"];
  }
  return value < 0
    ? ["liveImage.operation.temperatureCool", "Cool colors"]
    : ["liveImage.operation.temperatureWarm", "Warm colors"];
}

export function liveImageOperationLabel(operation, translate = t) {
  const type = String(operation?.type || "").trim();
  if (!type) return translate("liveImage.operationUnknown", "the last operation");
  const params = operation?.params && typeof operation.params === "object"
    ? operation.params
    : {};
  const label = ["brightness", "contrast", "saturation", "vibrance", "color_temperature"].includes(type)
    ? signedOperationLabel(type, params)
    : OPERATION_LABELS[type];
  if (label) return translate(label[0], label[1]);
  return type
    .replace(/_/g, " ")
    .replace(/\b\w/g, (character) => character.toUpperCase());
}

// Text of an assistant message: a message key from the backend (with its
// parameters) is shown in the GUI's language; model answers and entries of
// older backends carry only text.
export function liveImageSummaryText(entry, translate = t) {
  const text = String(entry?.summary ?? entry?.content ?? entry?.text ?? "");
  const key = typeof entry?.summary_key === "string" ? entry.summary_key : "";
  if (!key) return text;
  const params = entry.summary_params && typeof entry.summary_params === "object"
    ? { ...entry.summary_params }
    : {};
  const operations = Array.isArray(entry.operations) ? entry.operations : [];
  const operation = operations[0] || (params.operation_type ? { type: params.operation_type } : null);
  params.operation = liveImageOperationLabel(operation, translate);
  delete params.operation_type;
  return translate(key, text, params);
}

// GUI commands. Each one sends a structured operation (type and params) to
// the chat endpoint, which applies it without the AI model or the text
// parser: the result is the same with and without a model. adjustStep makes
// the +/- buttons available (+ adds a step, - removes one); dialog types
// (levels, shadow_recovery, highlight_recovery, color_balance,
// local_contrast, chroma_denoise) open their parameter dialog first;
// suggest asks the backend for image-derived starting values.
function presetCommand(id, category, phase, spec) {
  return {
    id,
    category,
    phase,
    label: `liveImage.cmd.${id}`,
    help: `liveImage.cmd.${id}.help`,
    ...spec,
  };
}

const brightnessParams = (midtones, shadows, highlights) => ({ midtones, shadows, highlights });

export const PRESET_COMMANDS = [
  presetCommand("brightnessUp", "brightness", 1, {
    operation: { type: "brightness", params: brightnessParams(0.12, 0, 0) },
    adjustStep: { type: "brightness", params: brightnessParams(0.04, 0, 0) },
  }),
  presetCommand("brightnessDown", "brightness", 1, {
    operation: { type: "brightness", params: brightnessParams(-0.12, 0, 0) },
    adjustStep: { type: "brightness", params: brightnessParams(-0.04, 0, 0) },
  }),
  presetCommand("shadowsUp", "brightness", 1, {
    operation: { type: "brightness", params: brightnessParams(0, 0.15, 0) },
    adjustStep: { type: "brightness", params: brightnessParams(0, 0.05, 0) },
  }),
  presetCommand("highlightsDown", "brightness", 1, {
    operation: { type: "brightness", params: brightnessParams(0, 0, -0.15) },
    adjustStep: { type: "brightness", params: brightnessParams(0, 0, -0.05) },
  }),
  presetCommand("contrastUp", "brightness", 1, {
    operation: { type: "contrast", params: { amount: 0.1 } },
    adjustStep: { type: "contrast", params: { amount: 0.05 } },
  }),
  presetCommand("contrastDown", "brightness", 1, {
    operation: { type: "contrast", params: { amount: -0.1 } },
    adjustStep: { type: "contrast", params: { amount: -0.05 } },
  }),
  presetCommand("blackLevel", "brightness", 1, {
    operation: { type: "levels", params: { black: 0.02, white: 1, gamma: 1 } },
    suggest: "black_point",
  }),
  presetCommand("saturationUp", "color", 1, {
    operation: { type: "saturation", params: { amount: 0.15 } },
    adjustStep: { type: "saturation", params: { amount: 0.075 } },
  }),
  presetCommand("saturationDown", "color", 1, {
    operation: { type: "saturation", params: { amount: -0.15 } },
    adjustStep: { type: "saturation", params: { amount: -0.075 } },
  }),
  presetCommand("rmgreen", "color", 1, { operation: { type: "rmgreen", params: { strength: 0.8 } } }),
  presetCommand("denoise", "noise", 1, { operation: { type: "denoise", params: { strength: 0.5, luminance: false } } }),
  presetCommand("bilateral", "noise", 1, {
    operation: { type: "bilateral", params: { d: 7, sigma_color: 40, sigma_space: 40 } },
  }),
  presetCommand("sharpen", "noise", 1, {
    operation: { type: "sharpen", params: { amount: 0.3, radius: 2.0 } },
    repeatable: true,
  }),
  presetCommand("invert", "misc", 1, { operation: { type: "invert", params: {} } }),
  presetCommand("reset", "misc", 1, { action: "reset" }),
  presetCommand("vibrance", "color", 2, {
    operation: { type: "vibrance", params: { amount: 0.1 } },
    adjustStep: { type: "vibrance", params: { amount: 0.05 } },
  }),
  presetCommand("temperatureWarm", "color", 2, {
    operation: { type: "color_temperature", params: { amount: 0.1 } },
    adjustStep: { type: "color_temperature", params: { amount: 0.05 } },
  }),
  presetCommand("unpurple", "color", 2, { operation: { type: "unpurple", params: { amount: 0.6 } } }),
  presetCommand("fixbanding", "details", 2, { operation: { type: "fixbanding", params: { amount: 0.5, sigma: 2.0 } } }),
  presetCommand("starDesaturation", "details", 2, { operation: { type: "star_desaturation", params: { amount: 0.5 } } }),
  presetCommand("dehaze", "details", 2, { operation: { type: "dehaze", params: { amount: 0.4 } } }),
  presetCommand("levels", "brightness", 2, {
    operation: { type: "levels", params: { black: 0, white: 1, gamma: 1 } },
    suggest: "levels",
  }),
  presetCommand("shadowRecovery", "brightness", 2, { operation: { type: "shadow_recovery", params: { strength: 0.45 } } }),
  presetCommand("highlightRecovery", "brightness", 2, { operation: { type: "highlight_recovery", params: { strength: 0.45 } } }),
  presetCommand("colorBalance", "color", 2, { operation: { type: "color_balance", params: { red: 0, green: 0, blue: 0 } } }),
  presetCommand("localContrast", "details", 2, { operation: { type: "local_contrast", params: { strength: 0.4, radius: 3.0 } } }),
  presetCommand("chromaDenoise", "noise", 2, {
    operation: { type: "chroma_denoise", params: { strength: 0.5, protect: 0.5, mode: "soft" } },
  }),
  presetCommand("curves", "details", 2, { action: "curves" }),
  presetCommand("crop", "misc", 1, { action: "crop" }),
];

// Operation types whose command opens a parameter dialog before anything is
// applied (pi_routes.cpp requires_parameter_dialog).
export const DIALOG_OPERATION_TYPES = [
  "levels", "shadow_recovery", "highlight_recovery", "color_balance", "local_contrast", "chroma_denoise",
];

// The structured request a GUI command sends to the chat endpoint.
export function presetChatRequest(command, sessionId, translate = t, locale = "") {
  const request = {
    session_id: sessionId,
    operation: JSON.parse(JSON.stringify(command.operation)),
    label_key: command.label,
    message: translate(command.label, command.label),
  };
  if (command.adjustStep) request.adjust_step = JSON.parse(JSON.stringify(command.adjustStep));
  if (command.suggest) request.suggest = command.suggest;
  if (command.repeatable) request.repeatable = true;
  if (locale) request.locale = locale;
  return request;
}

function uiLocale() {
  const lang = globalThis.document?.documentElement?.lang;
  return typeof lang === "string" ? lang : "";
}

// The backend evicts sessions (30 minutes idle, more than five open); every
// call then answers SESSION_NOT_FOUND.
export function isLiveSessionGone(err) {
  if (err?.payload?.code === "SESSION_NOT_FOUND") return true;
  return err?.status === 404 && /^session not found$/i.test(String(err?.message || "").trim());
}

// Another editor has saved steps for the same run: nothing of this session was applied.
export function isLiveSessionOutdated(err) {
  return err?.payload?.code === "LIVE_SESSION_OUTDATED";
}

// What an earlier session left can't be said to be of the run's result: the text for it and the ways to go on,
// each with what has to be sent for it. null for any other error.
export function liveEditChoice(err, translate = t) {
  const details = err?.payload?.details;
  if (err?.payload?.code !== "LIVE_EDIT_CHOICE_REQUIRED" || !details) return null;
  const reasons = {
    source_changed: ["liveImage.choice.sourceChanged", "The run was computed again since it was edited. The saved picture is of the earlier result."],
    unknown_origin: ["liveImage.choice.unknownOrigin", "Origin unknown: nothing tells which result the saved picture was made of."],
    copy_and_steps_differ: ["liveImage.choice.differ", "The saved picture and the saved steps are of different states."],
    other_folder: ["liveImage.choice.otherFolder", "The saved steps belong to another run with the same id."],
  };
  const reason = reasons[details.reason] || reasons.unknown_origin;
  const steps = Array.isArray(details.operations) ? details.operations.length : 0;
  const text = [translate(reason[0], reason[1])];
  if (steps > 0) text.push(translate("liveImage.choice.steps", "Saved steps: {count}.", { count: steps }));
  if (steps > 0 && details.steps_complete === false)
    text.push(translate("liveImage.choice.incomplete", "Not all steps were saved, so the picture can't be made anew of them."));
  if (details.failed_step) {
    text.push(translate("liveImage.choice.failed", "Step {step} can't be applied to the result: {error}",
      { step: details.failed_step.step, error: details.failed_step.error || "" }));
  }
  const ways = [];
  const way = (choice, label) => ways.push({ label, request: { choice, choice_token: details.choice_token } });
  if (details.can_rebuild) way("rebuild", translate("liveImage.choice.rebuild", "Apply the steps to the present result"));
  if (details.can_keep) way("keep", translate("liveImage.choice.keep", "Go on with the saved picture"));
  way("fresh", translate("liveImage.choice.fresh", "Begin with the present result, without the steps"));
  return { text: text.join(" "), ways, hasCopy: details.copy_modified !== undefined };
}

function localizedErrorMessage(err) {
  const code = err?.payload?.code;
  if (code === "LIVE_EDIT_MEMORY") {
    const unsaved = err.payload.details?.unsaved;
    return t("liveImage.memory", "Not enough memory: the backend holds editors whose last steps could not be saved ({runs}). Make room on the disk and try again.",
      { runs: Array.isArray(unsaved) ? unsaved.map((one) => one.run_id).join(", ") : "" });
  }
  if (code === "OLD_COPY_IN_USE") return t("liveImage.oldCopies.inUse", "in use");
  if (code === "CONFLICT") return t("liveImage.presetExists", "A preset with this name already exists.");
  if (code === "PRESET_NOT_FOUND") return t("liveImage.presetNotFound", "The preset no longer exists.");
  if (code === "RESULT_AMBIGUOUS" || code === "RESULT_MISSING") {
    const files = err.payload.details?.candidates;
    return t(code === "RESULT_MISSING" ? "liveImage.resultMissing" : "liveImage.resultAmbiguous",
      code === "RESULT_MISSING" ? "The run's result is not in its directory: {files}" : "It is not certain which file is the run's result: {files}",
      { files: Array.isArray(files) ? files.join(", ") : "" });
  }
  return String(err?.message || err || "");
}

// Bytes in the unit a person reads.
export function sizeText(bytes) {
  const size = Number(bytes) || 0;
  return size >= 1e9 ? `${(size / 1e9).toFixed(1)} GB` : `${Math.max(1, Math.round(size / 1e6))} MB`;
}

// A warning of the backend: a text, or an object with a code when something
// could not be saved.
export function warningText(warning) {
  if (warning && typeof warning === "object") {
    const detail = String(warning.message || warning.code || "");
    if (warning.code === "LIVE_SESSION_UNSAVED")
      return t("liveImage.warning.unsaved", "An earlier editor of this run is still open in the backend, with {steps} steps that could not all be saved: {detail}", { steps: warning.steps ?? "?", detail: warning.reason || detail });
    if (warning.code === "LIVE_EDIT_SOURCE_CHANGED")
      return t("liveImage.warning.sourceChanged", "The run's result was written again since the editor was opened: the picture edited here is of the earlier one. Reset leads to the present one.");
    if (warning.code === "LIVE_EDIT_REBUILT" && warning.reason === "interrupted")
      return t("liveImage.warning.interrupted", "Saving was interrupted last time. The working copy was made anew from the saved steps.");
    if (warning.code === "LIVE_EDIT_REBUILT" && warning.reason === "missing")
      return t("liveImage.warning.missing", "The working copy was not there and was made anew from the saved steps.");
    return warning.code === "LIVE_EDIT_REBUILT"
      ? t("liveImage.warning.rebuilt", "The working copy could not be read and was made anew from the steps. {detail}", { detail })
      : t("liveImage.warning.notSaved", "Not saved: {detail}. The change counts in the open editor; saving is tried again with the next step.", { detail });
  }
  const text = String(warning ?? "");
  const match = text.match(/^invalid_operation:\s*(.*)$/s);
  if (match) return t("liveImage.warning.invalidOperation", "Operation rejected: {detail}", { detail: match[1] });
  return text;
}

export function createLiveImageViewer(runId, runDir, onClose) {
  const state = {
    sessionId: null,
    currentImageSrc: null,
    previousImageSrc: null,
    showingPrevious: false,
    pendingBeforeImageSrc: null,
    adjustActive: false,
    adjustLabel: "",
    adjustCount: 0,
    repeatActive: false,
    canUndo: false,
    canRedo: false,
    nextUndo: null,
    nextRedo: null,
    chatHistory: [],
    isLoading: false,
    scale: 1,
    panX: 0,
    panY: 0,
    isDragging: false,
    hasDragged: false,
    dragStartX: 0,
    dragStartY: 0,
    selectedPresetId: "",
    previewBaseSrc: null,
    previewRequestId: 0,
    previewTimer: null,
    previewEnabled: true,
    editorOperationProvider: null,
    sessionExpired: false,
  };

  const overlay = document.createElement("div");
  overlay.className = "live-image-viewer-overlay";

  const viewer = document.createElement("div");
  viewer.className = "live-image-viewer";

  // --- Toolbar ---
  const toolbar = document.createElement("div");
  toolbar.className = "live-image-viewer__toolbar";

  const titleEl = document.createElement("span");
  titleEl.className = "live-image-viewer__title";
  titleEl.textContent = t("liveImage.title", "Live Image Editor");
  toolbar.appendChild(titleEl);

  const toolbarBtns = document.createElement("div");
  toolbarBtns.className = "live-image-viewer__toolbar-btns";

  const undoBtn = document.createElement("button");
  undoBtn.className = "live-image-viewer__btn live-image-viewer__btn--undo";
  undoBtn.textContent = t("liveImage.undo", "Undo");
  undoBtn.title = t("liveImage.undoUnavailable", "Nothing to undo");
  undoBtn.disabled = true;
  undoBtn.addEventListener("click", () => doUndo());
  toolbarBtns.appendChild(undoBtn);

  const redoBtn = document.createElement("button");
  redoBtn.className = "live-image-viewer__btn live-image-viewer__btn--redo";
  redoBtn.textContent = t("liveImage.redo", "Redo");
  redoBtn.title = t("liveImage.redoUnavailable", "Nothing to redo");
  redoBtn.disabled = true;
  redoBtn.addEventListener("click", () => doRedo());
  toolbarBtns.appendChild(redoBtn);

  // Das Zeige-Werkzeug der KI: Der Knopf im Kopf der Seite liegt unter dem Editor.
  const zeigenBtn = document.createElement("button");
  zeigenBtn.className = "live-image-viewer__btn live-image-viewer__btn--zeigen";
  zeigenBtn.textContent = `\u2726 ${t("ui.ki.point.button", "Zeigen")}`;
  zeigenBtn.dataset.zeigenFrei = "";
  zeigenBtn.title = t("liveImage.pointTitle", "Auf einen Schritt, einen Befehl oder das Bild zeigen und die KI dazu fragen (Alt+Z)");
  zeigenBtn.addEventListener("click", () => {
    zeigenKnopf();
    // The commands are only pointable in their list: show it together with the tool.
    commandsEl.open = true;
  });
  toolbarBtns.appendChild(zeigenBtn);

  const resetBtn = document.createElement("button");
  resetBtn.className = "live-image-viewer__btn live-image-viewer__btn--reset";
  resetBtn.textContent = t("liveImage.reset", "Reset");
  resetBtn.addEventListener("click", () => doReset());
  toolbarBtns.appendChild(resetBtn);

  const closeBtn = document.createElement("button");
  closeBtn.className = "live-image-viewer__btn live-image-viewer__btn--close";
  closeBtn.textContent = "\u00d7";
  closeBtn.title = t("liveImage.close", "Close");
  closeBtn.addEventListener("click", () => doClose());
  toolbarBtns.appendChild(closeBtn);

  toolbar.appendChild(toolbarBtns);
  viewer.appendChild(toolbar);

  // --- Main content area ---
  const content = document.createElement("div");
  content.className = "live-image-viewer__content";

  // --- Image container ---
  const imageWrap = document.createElement("div");
  imageWrap.className = "live-image-viewer__image-wrap";

  const imgEl = document.createElement("img");
  imgEl.className = "live-image-viewer__image";
  imgEl.alt = t("liveImage.previewAlt", "Live preview of the edited image");
  imgEl.draggable = false;
  imageWrap.appendChild(imgEl);

  const compareBtn = document.createElement("button");
  compareBtn.type = "button";
  compareBtn.className = "live-image-viewer__compare-badge";
  compareBtn.style.display = "none";
  compareBtn.addEventListener("click", (e) => {
    e.stopPropagation();
    toggleComparison();
  });
  imageWrap.appendChild(compareBtn);

  imgEl.addEventListener("click", () => {
    if (state.hasDragged) {
      state.hasDragged = false;
      return;
    }
    toggleComparison();
  });

  const loadingOverlay = document.createElement("div");
  loadingOverlay.className = "live-image-viewer__loading";
  loadingOverlay.style.display = "none";
  const spinner = document.createElement("div");
  spinner.className = "live-image-viewer__spinner";
  loadingOverlay.appendChild(spinner);
  const loadingText = document.createElement("span");
  loadingText.textContent = t("liveImage.loading", "Loading...");
  loadingOverlay.appendChild(loadingText);
  imageWrap.appendChild(loadingOverlay);

  // Zoom/pan
  imgEl.addEventListener("wheel", (e) => {
    e.preventDefault();
    const delta = e.deltaY > 0 ? 0.9 : 1.1;
    state.scale = Math.max(0.1, Math.min(10, state.scale * delta));
    applyTransform();
  });

  imgEl.addEventListener("mousedown", (e) => {
    if (e.button !== 0) return;
    state.isDragging = true;
    state.hasDragged = false;
    state.dragStartX = e.clientX - state.panX;
    state.dragStartY = e.clientY - state.panY;
    imgEl.style.cursor = "grabbing";
  });

  // Window-level drag listeners live as long as the viewer; doClose() aborts them.
  const windowListeners = new AbortController();
  window.addEventListener("mousemove", (e) => {
    if (!state.isDragging) return;
    if (Math.abs(e.clientX - state.dragStartX - state.panX) > 3 ||
        Math.abs(e.clientY - state.dragStartY - state.panY) > 3) state.hasDragged = true;
    state.panX = e.clientX - state.dragStartX;
    state.panY = e.clientY - state.dragStartY;
    applyTransform();
  }, { signal: windowListeners.signal });

  window.addEventListener("mouseup", () => {
    if (state.isDragging) {
      state.isDragging = false;
      imgEl.style.cursor = "grab";
    }
  }, { signal: windowListeners.signal });

  function applyTransform() {
    imgEl.style.transform = `translate(${state.panX}px, ${state.panY}px) scale(${state.scale})`;
    if (cropOverlayEl && cropOverlayEl._refreshGeometry) cropOverlayEl._refreshGeometry();
  }

  function renderDisplayedImage() {
    const src = state.showingPrevious ? state.previousImageSrc : state.currentImageSrc;
    if (src) imgEl.src = src;
    compareBtn.style.display = state.previousImageSrc ? "block" : "none";
    compareBtn.textContent = state.showingPrevious
      ? t("liveImage.compareAfter", "CURRENT")
      : t("liveImage.compareBefore", "BEFORE");
    compareBtn.title = state.showingPrevious
      ? t("liveImage.compareAfterTitle", "Show current image")
      : t("liveImage.compareBeforeTitle", "Show image before the last operation");
  }

  function toggleComparison() {
    if (!state.previousImageSrc || state.isLoading) return;
    state.showingPrevious = !state.showingPrevious;
    renderDisplayedImage();
  }

  function beginOperation() {
    if (state.showingPrevious) {
      state.showingPrevious = false;
      renderDisplayedImage();
    }
    state.pendingBeforeImageSrc = state.currentImageSrc;
    return state.pendingBeforeImageSrc;
  }

  function commitOperation(base64, beforeSrc) {
    state.previousImageSrc = beforeSrc || null;
    state.pendingBeforeImageSrc = null;
    state.currentImageSrc = base64 ? `data:image/jpeg;base64,${base64}` : state.currentImageSrc;
    state.showingPrevious = false;
    renderDisplayedImage();
  }

  function cancelOperation() {
    state.pendingBeforeImageSrc = null;
  }

  content.appendChild(imageWrap);

  // --- Chat panel ---
  const chatPanel = document.createElement("div");
  chatPanel.className = "live-image-viewer__chat";

  // Die angewendeten Schritte der Sitzung; jeder ist eine Stelle für das Zeige-Werkzeug (live:<sitzung>:<index>).
  const stepsEl = document.createElement("details");
  stepsEl.className = "live-image-viewer__steps";
  stepsEl.open = true;
  const stepsSummary = document.createElement("summary");
  const stepsList = document.createElement("div");
  stepsList.className = "live-image-viewer__steps-list";
  stepsEl.append(stepsSummary, stepsList);
  chatPanel.appendChild(stepsEl);

  stepsSummary.dataset.zeigenFrei = "";   // stays usable while the pointing tool is on

  // One list of commands: a click runs the command, with the pointing tool on it asks about it
  // (a native dropdown offers no place to point).
  function renderCommandList() {
    const commands = PRESET_COMMANDS.filter((cmd) => cmd.phase <= FEATURE_PHASE);
    commandsSummary.textContent = t("liveImage.commands", "Befehle ({n})", { n: commands.length });
    commandsList.innerHTML = "";
    let category = "";
    for (const cmd of commands) {
      if (cmd.category !== category) {
        category = cmd.category;
        const kopf = document.createElement("div");
        kopf.className = "live-image-viewer__command-group";
        kopf.textContent = t(`liveImage.category.${category}`, category);
        commandsList.appendChild(kopf);
      }
      const zeile = document.createElement("button");
      zeile.type = "button";
      zeile.className = "live-image-viewer__step live-image-viewer__command";
      const name = t(cmd.label, cmd.id);
      const help = t(cmd.help, "");
      zeile.textContent = name;
      zeile.title = help;
      zeile.dataset.command = cmd.id;
      if (state.sessionId && !state.sessionExpired) {
        zeile.dataset.bezug = `live:${state.sessionId}:befehl`;
        zeile.dataset.auswahl = help ? `${name}: ${help}` : name;
      }
      commandsList.appendChild(zeile);
    }
    // The image itself stands for the session with all its steps.
    if (state.sessionId && !state.sessionExpired) imageWrap.dataset.bezug = `live:${state.sessionId}:bild`;
    else delete imageWrap.dataset.bezug;
  }
  let stepsToken = 0;

  function renderSteps(operations) {
    const ops = Array.isArray(operations) ? operations : [];
    stepsSummary.textContent = t("liveImage.steps", "Schritte ({n})", { n: ops.length });
    stepsList.innerHTML = "";
    if (!ops.length) {
      const leer = document.createElement("div");
      leer.className = "live-image-viewer__steps-empty";
      leer.textContent = t("liveImage.stepsEmpty", "Noch kein Schritt angewendet.");
      stepsList.appendChild(leer);
      return;
    }
    ops.forEach((op, index) => {
      const zeile = document.createElement("div");
      zeile.className = "live-image-viewer__step";
      zeile.dataset.bezug = `live:${state.sessionId}:${index}`;
      zeile.textContent = `${index + 1}. ${liveImageOperationLabel(op)}`;
      stepsList.appendChild(zeile);
    });
    stepsList.scrollTop = stepsList.scrollHeight;
  }

  /** Liest die Schritte neu; nur die letzte Anfrage zählt. */
  async function refreshSteps() {
    const token = ++stepsToken;
    renderCommandList();
    if (!state.sessionId || state.sessionExpired) { renderSteps([]); return; }
    try {
      const resp = await api.get(`${API_ENDPOINTS.pi.liveImageChat.state}?session_id=${encodeURIComponent(state.sessionId)}`);
      if (token === stepsToken) renderSteps(resp.operations);
    } catch {
      if (token === stepsToken) renderSteps([]);
    }
  }

  const chatHistoryEl = document.createElement("div");
  chatHistoryEl.className = "live-image-viewer__chat-history";
  chatPanel.appendChild(chatHistoryEl);

  // Adjust controls
  const adjustRow = document.createElement("div");
  adjustRow.className = "live-image-viewer__adjust";
  adjustRow.style.display = "none";

  const adjustDown = document.createElement("button");
  adjustDown.className = "live-image-viewer__adjust-btn";
  adjustDown.textContent = "\u2212";
  adjustDown.title = t("liveImage.adjustDecreaseTitle", "Remove the last + step");
  adjustDown.addEventListener("click", () => doAdjust("decrease"));

  const adjustLabelEl = document.createElement("span");
  adjustLabelEl.className = "live-image-viewer__adjust-label";

  const adjustUp = document.createElement("button");
  adjustUp.className = "live-image-viewer__adjust-btn";
  adjustUp.textContent = "+";
  adjustUp.title = t("liveImage.adjustIncreaseTitle", "Add one more step");
  adjustUp.addEventListener("click", () => doAdjust("increase"));

  adjustRow.appendChild(adjustDown);
  adjustRow.appendChild(adjustLabelEl);
  adjustRow.appendChild(adjustUp);
  chatPanel.appendChild(adjustRow);

  const repeatRow = document.createElement("div");
  repeatRow.className = "live-image-viewer__repeat";
  repeatRow.style.display = "none";
  const repeatBtn = document.createElement("button");
  repeatBtn.type = "button";
  repeatBtn.className = "live-image-viewer__btn live-image-viewer__btn--repeat";
  repeatBtn.textContent = t("liveImage.repeat", "Apply again");
  repeatBtn.addEventListener("click", () => doRepeat());
  repeatRow.appendChild(repeatBtn);
  chatPanel.appendChild(repeatRow);

  // Shown when what an earlier session left can't be gone on with unasked.
  const choiceRow = document.createElement("div");
  choiceRow.className = "live-image-viewer__choice";
  choiceRow.setAttribute("role", "alert");
  choiceRow.hidden = true;
  chatPanel.appendChild(choiceRow);

  function askChoice({ text, ways, hasCopy }) {
    const said = document.createElement("p");
    said.textContent = text;
    const buttons = ways.map(({ label, request }) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "live-image-viewer__btn";
      button.dataset.choice = request.choice;
      button.textContent = label;
      button.addEventListener("click", () => { if (!state.isLoading) startSession(request); });
      return button;
    });
    const kept = document.createElement("p");
    kept.hidden = !hasCopy;
    kept.textContent = t("liveImage.choice.kept", "The saved picture stays in outputs/ under another name either way.");
    choiceRow.replaceChildren(said, ...buttons, kept);
    choiceRow.hidden = false;
    buttons[0].focus();
  }

  // The earlier working copies in outputs/: how many, how large, and each to be deleted by itself.
  const oldCopiesEl = document.createElement("details");
  oldCopiesEl.className = "live-image-viewer__old-copies";
  oldCopiesEl.hidden = true;
  chatPanel.appendChild(oldCopiesEl);

  function showOldCopies(copies) {
    const all = Array.isArray(copies) ? copies : [];
    oldCopiesEl.hidden = all.length === 0;
    const summary = document.createElement("summary");
    summary.textContent = t("liveImage.oldCopies.summary", "Earlier pictures kept: {count} ({size})",
      { count: all.length, size: sizeText(all.reduce((sum, one) => sum + (Number(one.bytes) || 0), 0)) });
    const list = document.createElement("ul");
    for (const { file, bytes, modified, in_use: inUse } of all) {
      const row = document.createElement("li");
      const text = document.createElement("span");
      text.textContent = `${new Date(modified * 1000).toLocaleString(uiLocale() || undefined)}, ${sizeText(bytes)}`;
      text.title = file;
      row.appendChild(text);
      if (inUse) {
        const used = document.createElement("em");
        used.textContent = t("liveImage.oldCopies.inUse", "in use");
        row.appendChild(used);
      } else {
        const button = document.createElement("button");
        button.type = "button";
        button.className = "live-image-viewer__btn";
        button.dataset.deleteCopy = file;
        button.textContent = t("liveImage.oldCopies.delete", "Delete");
        button.addEventListener("click", () => deleteOldCopy(file));
        row.appendChild(button);
      }
      list.appendChild(row);
    }
    oldCopiesEl.replaceChildren(summary, list);
  }

  async function deleteOldCopy(file) {
    if (state.isLoading) return;
    if (!await frage(t("liveImage.oldCopies.confirm", "Delete {file}? This cannot be undone.", { file }))) return;
    setLoading(true);
    try {
      const resp = await api.post(API_ENDPOINTS.pi.liveImageChat.oldCopyDelete, { run_id: runId, ...(runDir ? { run_dir: runDir } : {}), file });
      showOldCopies(resp.old_copies);
    } catch (err) {
      alertError(err);
    } finally {
      setLoading(false);
    }
  }

  // Shown when the backend has evicted the session.
  const expiredRow = document.createElement("div");
  expiredRow.className = "live-image-viewer__expired";
  expiredRow.setAttribute("role", "alert");
  expiredRow.style.cssText = "display:none;gap:8px;align-items:center;flex-wrap:wrap;padding:6px 8px;"
    + "border:1px solid #f59e0b;border-radius:4px;color:#fde68a;font-size:12px;";
  const expiredText = document.createElement("span");
  expiredText.textContent = t("liveImage.sessionExpired", "The editing session has expired. Your edits so far are saved.");
  const reopenBtn = document.createElement("button");
  reopenBtn.type = "button";
  reopenBtn.className = "live-image-viewer__btn live-image-viewer__btn--reopen";
  reopenBtn.textContent = t("liveImage.reopen", "Reopen");
  reopenBtn.addEventListener("click", () => reopenSession());
  expiredRow.append(expiredText, reopenBtn);
  chatPanel.appendChild(expiredRow);

  const operationEditor = document.createElement("div");
  operationEditor.className = "live-image-viewer__operation-editor";
  operationEditor.style.display = "none";
  imageWrap.appendChild(operationEditor);

  let editorDrag = null;
  operationEditor.addEventListener("pointerdown", (event) => {
    const handle = event.target.closest(".live-image-viewer__operation-editor-header");
    if (!handle) return;
    const rect = operationEditor.getBoundingClientRect();
    editorDrag = { dx: event.clientX - rect.left, dy: event.clientY - rect.top };
    operationEditor.style.left = `${rect.left}px`;
    operationEditor.style.top = `${rect.top}px`;
    operationEditor.style.right = "auto";
    operationEditor.style.transform = "none";
    handle.setPointerCapture(event.pointerId);
  });
  operationEditor.addEventListener("pointermove", (event) => {
    if (!editorDrag) return;
    const maxLeft = Math.max(0, window.innerWidth - operationEditor.offsetWidth);
    const maxTop = Math.max(0, window.innerHeight - operationEditor.offsetHeight);
    operationEditor.style.left = `${Math.max(0, Math.min(maxLeft, event.clientX - editorDrag.dx))}px`;
    operationEditor.style.top = `${Math.max(0, Math.min(maxTop, event.clientY - editorDrag.dy))}px`;
  });
  const stopEditorDrag = () => { editorDrag = null; };
  operationEditor.addEventListener("pointerup", stopEditorDrag);
  operationEditor.addEventListener("pointercancel", stopEditorDrag);
  operationEditor.addEventListener("lostpointercapture", stopEditorDrag);

  const presetRow = document.createElement("div");
  presetRow.className = "live-image-viewer__presets";
  const presetSelect = document.createElement("select");
  presetSelect.className = "live-image-viewer__dropdown live-image-viewer__preset-select";
  const presetPlaceholder = document.createElement("option");
  presetPlaceholder.value = "";
  presetPlaceholder.textContent = t("liveImage.presetSelect", "Select preset...");
  presetSelect.appendChild(presetPlaceholder);
  const presetApplyBtn = document.createElement("button");
  presetApplyBtn.type = "button";
  presetApplyBtn.className = "live-image-viewer__btn";
  presetApplyBtn.textContent = t("liveImage.presetApply", "Apply");
  const presetSaveBtn = document.createElement("button");
  presetSaveBtn.type = "button";
  presetSaveBtn.className = "live-image-viewer__btn";
  presetSaveBtn.textContent = t("liveImage.presetSave", "Save");
  const presetSaveAsBtn = document.createElement("button");
  presetSaveAsBtn.type = "button";
  presetSaveAsBtn.className = "live-image-viewer__btn";
  presetSaveAsBtn.textContent = t("liveImage.presetSaveAs", "Save as");
  const presetControls = document.createElement("div");
  presetControls.className = "live-image-viewer__preset-controls";
  const presetSaveActions = document.createElement("div");
  presetSaveActions.className = "live-image-viewer__preset-save-actions";
  presetSaveActions.append(presetSaveBtn, presetSaveAsBtn);
  presetControls.append(presetSelect, presetSaveActions);
  presetRow.append(presetControls, presetApplyBtn);

  // Help box
  const helpBox = document.createElement("div");
  helpBox.className = "live-image-viewer__help";
  helpBox.style.display = "none";
  chatPanel.appendChild(helpBox);

  // Commands
  const commandsEl = document.createElement("details");
  commandsEl.className = "live-image-viewer__steps live-image-viewer__commands";
  const commandsSummary = document.createElement("summary");
  commandsSummary.dataset.zeigenFrei = "";
  const commandsList = document.createElement("div");
  commandsList.className = "live-image-viewer__steps-list";
  commandsEl.append(commandsSummary, commandsList);
  chatPanel.appendChild(commandsEl);
  chatPanel.appendChild(presetRow);   // presets below the commands


  // Export buttons
  const exportRow = document.createElement("div");
  exportRow.className = "live-image-viewer__export-row";

  const exportPngBtn = document.createElement("button");
  exportPngBtn.className = "live-image-viewer__btn";
  exportPngBtn.textContent = t("liveImage.exportPng", "Export PNG");
  exportPngBtn.addEventListener("click", () => doExport("png"));

  const exportFitsBtn = document.createElement("button");
  exportFitsBtn.className = "live-image-viewer__btn";
  exportFitsBtn.textContent = t("liveImage.exportFits", "Export FITS");
  exportFitsBtn.addEventListener("click", () => doExport("fits"));

  exportRow.appendChild(exportPngBtn);
  exportRow.appendChild(exportFitsBtn);
  chatPanel.appendChild(exportRow);

  content.appendChild(chatPanel);
  viewer.appendChild(content);
  overlay.appendChild(viewer);

  // Command handler
  commandsList.addEventListener("click", (e) => {
    const zeile = e.target instanceof Element ? e.target.closest("[data-command]") : null;
    if (zeile) runCommand(zeile.dataset.command);
  });

  // The KI asks the editor to run one of its commands (tool tc_live_editor, operation befehl):
  // it runs like a click, after the answer that asked for it has ended.
  let pendingCommand = null;   // {id, werte}
  function runPendingCommand() {
    if (!pendingCommand || state.isLoading || !state.sessionId) return;
    const { id, werte } = pendingCommand;
    pendingCommand = null;
    runCommand(id, werte);
  }
  function onKiOberflaeche(e) {
    const auftrag = e.detail || {};
    if (auftrag.aktion !== "live_befehl" || auftrag.sitzung !== state.sessionId) return;
    pendingCommand = { id: String(auftrag.befehl || ""), werte: auftrag.werte && typeof auftrag.werte === "object" ? auftrag.werte : null };
    runPendingCommand();
  }
  window.addEventListener("tc-ki-oberflaeche", onKiOberflaeche, { signal: windowListeners.signal });
  // After an answer in the global KI chat: the model may have worked on this session.
  window.addEventListener("tc-ki-antwort-fertig", async () => {
    const sessionId = state.sessionId;
    if (!sessionId || state.isLoading || state.sessionExpired) return;
    const beforeSrc = beginOperation();
    try {
      const resp = await api.get(`${API_ENDPOINTS.pi.liveImageChat.state}?session_id=${encodeURIComponent(sessionId)}&image=1`);
      if (state.sessionId !== sessionId) return;
      const changed = resp.image_base64 && `data:image/jpeg;base64,${resp.image_base64}` !== beforeSrc;
      if (changed) commitOperation(resp.image_base64, beforeSrc); else cancelOperation();
      updateUndoRedo(resp.can_undo === true, resp.can_redo === true, resp.next_undo, resp.next_redo);
    } catch { cancelOperation(); }
    runPendingCommand();
  }, { signal: windowListeners.signal });

  // `werte` ({type, params}, from the KI): the command's dialog opens with these values instead of its defaults.
  function runCommand(id, werte = null) {
    const command = PRESET_COMMANDS.find((item) => item.id === id && item.phase <= FEATURE_PHASE);
    if (command) {
      helpBox.textContent = t(command.help, command.help);
      helpBox.style.display = "block";
    }
    if (!command) return;
    if (command.action === "crop") {
      openCropOverlay();
    } else if (command.action === "curves") {
      openCurvesEditor();
    } else if (command.action === "reset") {
      doReset();
    } else if (command.operation) {
      const request = presetChatRequest(command, state.sessionId, t, uiLocale());
      if (werte && werte.type === command.operation.type && werte.params && typeof werte.params === "object") {
        request.operation = { type: werte.type, params: { ...command.operation.params, ...werte.params } };
        delete request.suggest;   // the proposed values stand, no image-derived ones
      }
      sendStructured(request, command.label);
    }
  }

  // --- Functions ---

  function setLoading(loading) {
    state.isLoading = loading;
    compareBtn.disabled = loading;
    loadingOverlay.style.display = loading ? "flex" : "none";
  }

  function beginOperationDialog(title) {
    operationEditor.innerHTML = "";
    operationEditor.classList.remove("live-image-viewer__operation-editor--curves");
    operationEditor.style.left = "50%";
    operationEditor.style.top = "50%";
    operationEditor.style.right = "auto";
    operationEditor.style.transform = "translate(-50%, -50%)";
    const header = document.createElement("div");
    header.className = "live-image-viewer__operation-editor-header";
    header.textContent = title;
    operationEditor.appendChild(header);
    state.previewEnabled = true;
    state.editorOperationProvider = null;
    state.previewBaseSrc = state.currentImageSrc;
  }

  function appendOperationDialogFooter(onApply) {
    const footer = document.createElement("div");
    footer.className = "live-image-viewer__operation-editor-footer";
    const previewLabel = document.createElement("label");
    previewLabel.className = "live-image-viewer__preview-toggle";
    const previewCheckbox = document.createElement("input");
    previewCheckbox.type = "checkbox";
    previewCheckbox.checked = true;
    const previewText = document.createElement("span");
    previewText.textContent = t("liveImage.previewToggle", "Live preview");
    previewLabel.append(previewCheckbox, previewText);
    previewCheckbox.addEventListener("change", () => {
      state.previewEnabled = previewCheckbox.checked;
      if (state.previewEnabled && state.editorOperationProvider) {
        previewOperation(state.editorOperationProvider());
      } else {
        if (state.previewTimer) window.clearTimeout(state.previewTimer);
        state.previewTimer = null;
        state.previewRequestId += 1;
        restoreCurrentEditorImage();
      }
    });
    const actions = document.createElement("div");
    actions.className = "live-image-viewer__operation-editor-actions";
    const apply = document.createElement("button");
    apply.type = "button";
    apply.className = "live-image-viewer__btn";
    apply.textContent = t("liveImage.apply", "Apply");
    apply.addEventListener("click", onApply);
    const cancel = document.createElement("button");
    cancel.type = "button";
    cancel.className = "live-image-viewer__btn";
    cancel.textContent = t("liveImage.cancel", "Cancel");
    cancel.addEventListener("click", clearOperationPreview);
    actions.append(apply, cancel);
    footer.append(previewLabel, actions);
    operationEditor.appendChild(footer);
  }

  function openCurvesEditor() {
    beginOperationDialog(t("liveImage.cmd.curves", "Curves"));
    operationEditor.classList.add("live-image-viewer__operation-editor--curves");
    const defaultPts = () => [[0, 0], [0.25, 0.25], [0.5, 0.5], [0.75, 0.75], [1, 1]];
    const curves = { all: defaultPts(), r: null, g: null, b: null };
    let activeChannel = "all";
    const channelColors = { all: "#60a5fa", r: "#ef4444", g: "#22c55e", b: "#3b82f6" };
    const channelKeys = ["all", "r", "g", "b"];
    const channelLabels = {
      all: t("liveImage.curves.channelAll", "All"),
      r: t("liveImage.curves.channelR", "R"),
      g: t("liveImage.curves.channelG", "G"),
      b: t("liveImage.curves.channelB", "B"),
    };
    const getActivePoints = () => activeChannel === "all" ? curves.all : (curves[activeChannel] ?? curves.all);
    const buildOperation = () => {
      const params = { points: curves.all.map((p) => [...p]) };
      if (curves.r) params.points_r = curves.r.map((p) => [...p]);
      if (curves.g) params.points_g = curves.g.map((p) => [...p]);
      if (curves.b) params.points_b = curves.b.map((p) => [...p]);
      return { type: "curves", params };
    };
    const canvas = document.createElement("canvas"); canvas.width = 360; canvas.height = 260; canvas.className = "live-image-viewer__curves-canvas";
    const ctx = canvas.getContext("2d");
    const pad = 28; const plotW = canvas.width - pad - 10; const plotH = canvas.height - pad - 10;
    const toCanvas = (p) => [pad + p[0] * plotW, 10 + (1 - p[1]) * plotH];
    const fromCanvas = (x, y) => [Math.max(0, Math.min(1, (x - pad) / plotW)), Math.max(0, Math.min(1, 1 - (y - 10) / plotH))];
    const drawCurve = (pts, color, lineWidth, drawPoints) => {
      const sorted = [...pts].sort((a, b) => a[0] - b[0]);
      ctx.strokeStyle = color; ctx.lineWidth = lineWidth; ctx.beginPath();
      for (let i = 0; i <= 100; i++) {
        const x = i / 100; let j = 1;
        while (j < sorted.length && x > sorted[j][0]) j++;
        j = Math.min(j, sorted.length - 1);
        const a = sorted[j - 1], b = sorted[j];
        const t = b[0] > a[0] ? (x - a[0]) / (b[0] - a[0]) : 0;
        const yPrev = j > 1 ? sorted[j - 2][1] : a[1];
        const yNext = j + 1 < sorted.length ? sorted[j + 1][1] : b[1];
        const t2 = t * t, t3 = t2 * t;
        const y = Math.max(0, Math.min(1, 0.5 * ((2 * a[1]) + (-yPrev + b[1]) * t
          + (2 * yPrev - 5 * a[1] + 4 * b[1] - yNext) * t2
          + (-yPrev + 3 * a[1] - 3 * b[1] + yNext) * t3)));
        const [cx, cy] = toCanvas([x, y]);
        if (i === 0) ctx.moveTo(cx, cy); else ctx.lineTo(cx, cy);
      }
      ctx.stroke();
      if (drawPoints) {
        for (const p of sorted) { const [x, y] = toCanvas(p); ctx.fillStyle = "#f8fafc"; ctx.beginPath(); ctx.arc(x, y, 5, 0, Math.PI * 2); ctx.fill(); ctx.strokeStyle = color; ctx.stroke(); }
      }
    };
    const draw = () => {
      ctx.clearRect(0, 0, canvas.width, canvas.height); ctx.fillStyle = "#111827"; ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.strokeStyle = "rgba(255,255,255,.18)"; ctx.lineWidth = 1;
      for (let i = 0; i <= 4; i++) { const x = pad + i * plotW / 4; const y = 10 + i * plotH / 4; ctx.beginPath(); ctx.moveTo(x, 10); ctx.lineTo(x, 10 + plotH); ctx.stroke(); ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(pad + plotW, y); ctx.stroke(); }
      // Ghost curves for inactive channels
      for (const ch of channelKeys) {
        if (ch === activeChannel) continue;
        const pts = curves[ch] ?? curves.all;
        drawCurve(pts, channelColors[ch] + "55", 1, false);
      }
      const activePts = getActivePoints();
      drawCurve(activePts, channelColors[activeChannel], 2, true);
    };
    let dragging = null;
    const nearest = (x, y) => { let best = null; let dist = 14; for (const p of getActivePoints()) { const [px, py] = toCanvas(p); const d = Math.hypot(px - x, py - y); if (d < dist) { best = p; dist = d; } } return best; };
    const eventPoint = (event) => {
      const r = canvas.getBoundingClientRect();
      if (r.width <= 0 || r.height <= 0) return null;
      return [(event.clientX - r.left) * canvas.width / r.width, (event.clientY - r.top) * canvas.height / r.height];
    };
    const updateFromPointer = (event) => { const pos = eventPoint(event); if (!pos || !dragging) return; const [x, y] = fromCanvas(pos[0], pos[1]); dragging[0] = x; dragging[1] = y; draw(); previewOperation(buildOperation()); };
    canvas.addEventListener("pointerdown", (event) => { const pos = eventPoint(event); if (!pos) return; const [x, y] = pos; const pts = getActivePoints(); dragging = nearest(x, y); if (!dragging && pts.length < 32) { const p = fromCanvas(x, y); pts.push(p); dragging = p; draw(); previewOperation(buildOperation()); } if (dragging) canvas.setPointerCapture(event.pointerId); });
    canvas.addEventListener("pointermove", (event) => { if (dragging) updateFromPointer(event); });
    canvas.addEventListener("pointerup", () => { dragging = null; });
    canvas.addEventListener("pointercancel", () => { dragging = null; });
    canvas.addEventListener("lostpointercapture", () => { dragging = null; });
    canvas.addEventListener("dblclick", (event) => { const pos = eventPoint(event); if (!pos) return; const pts = getActivePoints(); const p = nearest(pos[0], pos[1]); if (p && p[0] !== 0 && p[0] !== 1 && pts.length > 2) { pts.splice(pts.indexOf(p), 1); draw(); previewOperation(buildOperation()); } });
    canvas.addEventListener("contextmenu", (event) => { event.preventDefault(); const pos = eventPoint(event); if (!pos) return; const pts = getActivePoints(); const p = nearest(pos[0], pos[1]); if (p && p[0] !== 0 && p[0] !== 1 && pts.length > 2) { pts.splice(pts.indexOf(p), 1); draw(); previewOperation(buildOperation()); } });
    // Channel selector
    const channelBar = document.createElement("div");
    channelBar.className = "live-image-viewer__curves-channels";
    const channelBtns = {};
    const switchChannel = (ch) => {
      activeChannel = ch;
      if (ch !== "all" && curves[ch] === null) curves[ch] = curves.all.map((p) => [...p]);
      for (const k of channelKeys) {
        channelBtns[k].classList.toggle("live-image-viewer__curves-channel--active", k === ch);
        channelBtns[k].style.borderColor = k === ch ? channelColors[k] : "";
        channelBtns[k].style.color = k === ch ? channelColors[k] : "";
      }
      draw();
    };
    for (const ch of channelKeys) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "live-image-viewer__curves-channel";
      btn.textContent = channelLabels[ch];
      btn.addEventListener("click", () => switchChannel(ch));
      channelBtns[ch] = btn;
      channelBar.appendChild(btn);
    }
    switchChannel("all");
    operationEditor.appendChild(channelBar);
    operationEditor.appendChild(canvas); draw();
    state.editorOperationProvider = () => buildOperation();
    appendOperationDialogFooter(() => {
      const operation = state.editorOperationProvider();
      clearOperationPreview();
      sendOperationDirect(operation);
    });
    operationEditor.style.display = "flex";
  }

  async function sendOperationDirect(operation) {
    if (!state.sessionId || state.isLoading) return;
    const beforeSrc = beginOperation(); setLoading(true);
    try {
      const resp = await api.post(API_ENDPOINTS.pi.liveImageChat.reapply, { session_id: state.sessionId, operations: [operation], origin: "dialog" });
      const ops = resp.operations || [operation];
      addChatBubble("assistant", t("liveImage.operationApplied", "Operation applied."), ops);
      showWarnings(resp);
      commitOperation(resp.image_base64, beforeSrc); updateUndoRedo(resp.can_undo === true, resp.can_redo === true, resp.next_undo, resp.next_redo);
      updateAdjustControls(false, "", 0);
      updateRepeatControl(false);
    } catch (err) { cancelOperation(); reportError(err); }
    finally { setLoading(false); }
  }

  function updateImage(jpegBase64) {
    imgEl.style.opacity = "0";
    setTimeout(() => {
      state.currentImageSrc = `data:image/jpeg;base64,${jpegBase64}`;
      state.showingPrevious = false;
      renderDisplayedImage();
      imgEl.style.opacity = "1";
    }, 150);
  }

  function addChatBubble(role, text, operations = null) {
    const bubble = document.createElement("div");
    bubble.className = `live-image-viewer__chat-bubble live-image-viewer__chat-bubble--${role}`;
    bubble.textContent = text;
    if (role === "assistant" && Array.isArray(operations) && operations.length > 0) {
      bubble.classList.add("live-image-viewer__chat-bubble--reapply");
      bubble.title = t("liveImage.reapplyTitle", "Click to apply this command again");
      bubble.addEventListener("click", () => reapplyOperations(operations));
    }
    chatHistoryEl.appendChild(bubble);
    chatHistoryEl.scrollTop = chatHistoryEl.scrollHeight;
  }

  function restoreChatHistory(history) {
    if (!Array.isArray(history)) return;
    chatHistoryEl.innerHTML = "";
    for (const entry of history) {
      if (!entry || !entry.role) continue;
      const text = entry.role === "user"
        ? (entry.label_key ? t(entry.label_key, entry.content || "") : (entry.content || entry.text || ""))
        : liveImageSummaryText(entry);
      addChatBubble(entry.role, text, entry.operations);
    }
  }

  async function reapplyOperations(operations, askConfirmation = true, origin = "") {
    if (!state.sessionId || state.isLoading || !Array.isArray(operations) || !operations.length) return;
    if (askConfirmation && !await frage(t("liveImage.reapplyConfirm", "Apply this command again?"))) return;
    const beforeSrc = beginOperation();
    setLoading(true);
    try {
      const resp = await api.post(API_ENDPOINTS.pi.liveImageChat.reapply, {
        session_id: state.sessionId,
        operations,
        ...(origin ? { origin } : {}),
      });
      const text = origin === "dialog"
        ? t("liveImage.operationApplied", "Operation applied.")
        : t("liveImage.repeatDone", "Operation applied again.");
      addChatBubble("assistant", text, resp.operations || operations);
      commitOperation(resp.image_base64, beforeSrc);
      showWarnings(resp);
      updateUndoRedo(resp.can_undo === true, resp.can_redo === true, resp.next_undo, resp.next_redo);
      updateAdjustControls(false, "", 0);
      updateRepeatControl(false);
    } catch (err) {
      cancelOperation();
      reportError(err);
    } finally {
      setLoading(false);
    }
  }

  function updateAdjustControls(show, label, count) {
    state.adjustActive = show;
    state.adjustLabel = label || "";
    state.adjustCount = count || 0;
    adjustRow.style.display = show ? "flex" : "none";
    adjustLabelEl.textContent = show ? `${state.adjustLabel} (${state.adjustCount})` : "";
  }

  function updateRepeatControl(show) {
    state.repeatActive = show;
    repeatRow.style.display = show ? "flex" : "none";
  }

  function renderOperationEditor(operations) {
    const op = Array.isArray(operations) && operations.length ? operations[0] : null;
    if (!op || op.type === "curves" || !op.params || typeof op.params !== "object") { operationEditor.style.display = "none"; return; }
    beginOperationDialog(liveImageOperationLabel(op));
    const controls = [];
    const boundsFor = (type, key) => {
      if (type === "brightness" || type === "color_balance") return [-1, 1, 0.01];
      if (["contrast", "saturation", "vibrance", "color_temperature"].includes(type) && key === "amount") return [-1, 1, 0.01];
      if (["unpurple", "star_desaturation", "dehaze", "fixbanding"].includes(type) && key === "amount") return [0, 1, 0.01];
      if (["denoise", "rmgreen", "shadow_recovery", "highlight_recovery", "local_contrast", "chroma_denoise"].includes(type) && ["strength", "protect"].includes(key)) return [0, 1, 0.01];
      if (type === "sharpen" && key === "amount") return [0, 1, 0.01];
      if (type === "sharpen" && key === "radius") return [0.5, 5, 0.1];
      if (type === "local_contrast" && key === "radius") return [0.5, 10, 0.1];
      if (type === "fixbanding" && key === "sigma") return [0.5, 5, 0.1];
      if (type === "levels" && ["black", "white"].includes(key)) return [0, 1, 0.01];
      if (type === "levels" && key === "gamma") return [0.1, 5, 0.05];
      if (type === "threshold" && ["black_point", "white_point"].includes(key)) return [0, 1, 0.01];
      if (type === "clahe" && key === "cliplimit") return [1, 10, 0.1];
      if (type === "clahe" && key === "tilesize") return [8, 64, 1];
      if (type === "bilateral" && key === "d") return [3, 15, 1];
      if (type === "bilateral" && ["sigma_color", "sigma_space"].includes(key)) return [10, 150, 1];
      return null;
    };
    const operationWithControls = () => {
      const adjusted = JSON.parse(JSON.stringify(op));
      for (const control of controls) {
        adjusted.params[control.key] = control.kind === "number" ? Number(control.input.value)
          : control.kind === "boolean" ? control.input.checked : control.input.value;
      }
      if (adjusted.type === "levels" && adjusted.params.black >= adjusted.params.white) {
        adjusted.params.black = Math.min(0.99, adjusted.params.black);
        adjusted.params.white = Math.max(adjusted.params.black + 0.01, adjusted.params.white);
      }
      if (adjusted.type === "threshold" && adjusted.params.black_point >= adjusted.params.white_point) {
        adjusted.params.black_point = Math.min(0.99, adjusted.params.black_point);
        adjusted.params.white_point = Math.max(adjusted.params.black_point + 0.01, adjusted.params.white_point);
      }
      return adjusted;
    };
    for (const [key, value] of Object.entries(op.params)) {
      const row = document.createElement("label");
      row.className = "live-image-viewer__operation-editor-row";
      const title = document.createElement("span");
      title.textContent = t(`liveImage.param.${op.type}.${key}.label`, key);
      const helpKey = `liveImage.param.${op.type}.${key}.help`;
      const help = t(helpKey, "");  // t() answers a missing key with the key itself
      if (help && help !== helpKey) row.title = help;
      const input = document.createElement(typeof value === "string" ? "select" : "input");
      const valueEl = document.createElement("output");
      if (typeof value === "number") {
        const bounds = boundsFor(op.type, key);
        if (!bounds) continue;
        input.type = "range"; input.min = bounds[0]; input.max = bounds[1]; input.step = bounds[2]; input.value = value;
        valueEl.textContent = Number(value).toFixed(bounds[2] >= 1 ? 0 : 2);
        controls.push({ key, input, kind: "number" });
        input.addEventListener("input", () => { valueEl.textContent = Number(input.value).toFixed(bounds[2] >= 1 ? 0 : 2); previewOperation(operationWithControls()); });
      } else if (typeof value === "boolean") {
        input.type = "checkbox"; input.checked = value; valueEl.textContent = "";
        controls.push({ key, input, kind: "boolean" });
        input.addEventListener("change", () => previewOperation(operationWithControls()));
      } else if (op.type === "chroma_denoise" && key === "mode") {
        for (const mode of ["soft", "strong"]) { const option = document.createElement("option"); option.value = mode; option.textContent = t(`liveImage.mode.${mode}`, mode); input.appendChild(option); }
        input.value = value; valueEl.textContent = "";
        controls.push({ key, input, kind: "string" });
        input.addEventListener("change", () => previewOperation(operationWithControls()));
      } else {
        continue;
      }
      row.append(title, input, valueEl); operationEditor.appendChild(row);
    }
    if (!controls.length) { operationEditor.style.display = "none"; return; }
    state.editorOperationProvider = operationWithControls;
    appendOperationDialogFooter(() => {
      const operation = operationWithControls();
      clearOperationPreview();
      reapplyOperations([operation], false, "dialog");
    });
    operationEditor.style.display = "flex";
  }

  function previewOperation(operation) {
    if (!state.sessionId || state.isLoading || !state.previewEnabled) return;
    if (state.previewTimer) window.clearTimeout(state.previewTimer);
    const snapshot = JSON.parse(JSON.stringify(operation));
    state.previewTimer = window.setTimeout(() => requestOperationPreview(snapshot), 120);
  }

  async function requestOperationPreview(operation) {
    if (!state.sessionId || state.isLoading) return;
    state.previewTimer = null;
    if (!state.previewBaseSrc) state.previewBaseSrc = state.currentImageSrc;
    const requestId = ++state.previewRequestId;
    try {
      const resp = await api.post(API_ENDPOINTS.pi.liveImageChat.previewOperation, { session_id: state.sessionId, operation });
      if (requestId === state.previewRequestId && resp.image_base64) imgEl.src = `data:image/jpeg;base64,${resp.image_base64}`;
    } catch (err) {
      if (requestId !== state.previewRequestId) return;
      if (isLiveSessionGone(err)) { clearOperationPreview(); showSessionExpired(); return; }
      addChatBubble("assistant", t("liveImage.previewFailed", "Live preview failed: {message}", { message: localizedErrorMessage(err) }));
    }
  }

  function clearOperationPreview() {
    if (state.previewTimer) window.clearTimeout(state.previewTimer);
    state.previewTimer = null;
    state.previewRequestId += 1;
    restoreCurrentEditorImage();
    state.previewBaseSrc = null;
    state.previewEnabled = true;
    state.editorOperationProvider = null;
    operationEditor.classList.remove("live-image-viewer__operation-editor--curves");
    operationEditor.style.display = "none";
  }

  function restoreCurrentEditorImage() {
    state.showingPrevious = false;
    if (state.currentImageSrc) {
      imgEl.src = state.currentImageSrc;
      renderDisplayedImage();
    }
  }

  function populatePresets(items) {
    presetSelect.innerHTML = "";
    presetSelect.appendChild(presetPlaceholder);
    for (const item of (Array.isArray(items) ? items : [])) {
      const option = document.createElement("option");
      option.value = item.id || "";
      option.textContent = `${item.name || item.id} (${item.operation_count || 0})`;
      presetSelect.appendChild(option);
    }
    presetSelect.value = state.selectedPresetId;
    if (presetSelect.value !== state.selectedPresetId) state.selectedPresetId = "";
  }

  async function loadPresets() {
    try {
      const resp = await api.get(API_ENDPOINTS.pi.liveImageChat.presets);
      populatePresets(resp.items || []);
    } catch (err) {
      reportError(err);
    }
  }

  presetSelect.addEventListener("change", () => { state.selectedPresetId = presetSelect.value; });
  async function doSavePresetAs() {
    if (!state.sessionId || state.isLoading) return;
    const name = await eingabeDialog(t("liveImage.presetNamePrompt", "Preset name:"));
    if (!name || !name.trim()) return;
    try {
      const resp = await api.post(API_ENDPOINTS.pi.liveImageChat.presetSaveAs, { session_id: state.sessionId, name: name.trim() });
      state.selectedPresetId = resp.preset?.id || "";
      await loadPresets();
      presetSelect.value = state.selectedPresetId;
    } catch (err) { alertError(err); }
  }
  presetSaveAsBtn.addEventListener("click", () => doSavePresetAs());
  presetSaveBtn.addEventListener("click", async () => {
    if (!state.sessionId) return;
    if (!state.selectedPresetId) { await doSavePresetAs(); return; }
    if (!await frage(t("liveImage.presetOverwriteConfirm", "Overwrite the selected preset with all editing steps of this session?"))) return;
    try { await api.post(API_ENDPOINTS.pi.liveImageChat.presetSave, { session_id: state.sessionId, preset_id: state.selectedPresetId }); await loadPresets(); }
    catch (err) { alertError(err); }
  });
  presetApplyBtn.addEventListener("click", () => doApplyPreset());

  function updateUndoRedo(canUndo, canRedo, nextUndo = null, nextRedo = null) {
    state.canUndo = canUndo;
    state.canRedo = canRedo;
    state.nextUndo = nextUndo || null;
    state.nextRedo = nextRedo || null;
    refreshSteps();
    undoBtn.disabled = !canUndo;
    redoBtn.disabled = !canRedo;
    undoBtn.title = canUndo
      ? t("liveImage.undoNext", "Undo: {operation}", { operation: liveImageOperationLabel(nextUndo) })
      : t("liveImage.undoUnavailable", "Nothing to undo");
    redoBtn.title = canRedo
      ? t("liveImage.redoNext", "Redo: {operation}", { operation: liveImageOperationLabel(nextRedo) })
      : t("liveImage.redoUnavailable", "Nothing to redo");
  }

  async function open() {
    document.body.appendChild(overlay);
    await startSession();
  }

  async function startSession(choice = null) {
    setLoading(true);
    choiceRow.hidden = true;
    try {
      const resp = await api.post(API_ENDPOINTS.pi.liveImageChat.create, { run_id: runId, ...(runDir ? { run_dir: runDir } : {}), ...(choice || {}) });
      state.sessionId = resp.session_id;
      state.sessionExpired = false;
      expiredRow.style.display = "none";
      updateImage(resp.image_base64);
      imgEl.style.cursor = "grab";

      chatHistoryEl.innerHTML = "";
      if (resp.chat_history) {
        restoreChatHistory(resp.chat_history);
      }
      showOldCopies(resp.old_copies);
      if (resp.kept_copy === true)
        addChatBubble("assistant", t("liveImage.keptCopy", "This picture is of an earlier result of the run. Its earlier steps can't be taken back one by one; Reset leads to the present result."));
      showWarnings(resp);

      updateUndoRedo(resp.can_undo === true, resp.can_redo === true, resp.next_undo, resp.next_redo);
      await loadPresets();
    } catch (err) {
      const asked = liveEditChoice(err);
      if (asked) { expiredRow.style.display = "none"; askChoice(asked); }
      else reportError(err);
    } finally {
      setLoading(false);
    }
  }

  function showSessionExpired(outdated = false) {
    if (state.sessionExpired) return;
    expiredText.textContent = outdated
      ? t("liveImage.sessionOutdated", "Another editor has changed this run. The last command was not applied. Reopen to go on with the saved state.")
      : t("liveImage.sessionExpired", "The editing session has expired. Your edits so far are saved.");
    // It holds memory, and nothing of it can be saved any more.
    if (outdated && state.sessionId) api.post(API_ENDPOINTS.pi.liveImageChat.close, { session_id: state.sessionId }).catch(() => {});
    state.sessionExpired = true;
    state.sessionId = null;
    closeCropOverlay();
    if (operationEditor.style.display !== "none") clearOperationPreview();
    updateUndoRedo(false, false);
    undoBtn.title = t("liveImage.sessionExpiredShort", "Session expired");
    redoBtn.title = undoBtn.title;
    updateAdjustControls(false, "", 0);
    updateRepeatControl(false);
    expiredRow.style.display = "flex";
  }

  async function reopenSession() {
    if (state.isLoading) return;
    state.previousImageSrc = null;
    state.pendingBeforeImageSrc = null;
    state.showingPrevious = false;
    await startSession();
  }

  function reportError(err) {
    if (isLiveSessionGone(err) || isLiveSessionOutdated(err)) { showSessionExpired(isLiveSessionOutdated(err)); return; }
    addChatBubble("assistant", t("liveImage.error", "Error: {message}", { message: localizedErrorMessage(err) }));
  }

  function alertError(err) {
    if (isLiveSessionGone(err) || isLiveSessionOutdated(err)) { showSessionExpired(isLiveSessionOutdated(err)); return; }
    meldung(localizedErrorMessage(err));
  }

  async function doApplyPreset() {
    if (!state.sessionId || state.isLoading) return;
    if (!state.selectedPresetId) { meldung(t("liveImage.presetNoSelection", "Please select a preset first.")); return; }
    const beforeSrc = beginOperation();
    setLoading(true);
    try {
      const resp = await api.post(API_ENDPOINTS.pi.liveImageChat.presetApply, { session_id: state.sessionId, preset_id: state.selectedPresetId });
      addChatBubble("assistant", t("liveImage.presetApplied", "Preset applied."));
      commitOperation(resp.image_base64, beforeSrc);
      showWarnings(resp);
      updateUndoRedo(resp.can_undo === true, resp.can_redo === true, resp.next_undo, resp.next_redo);
      updateAdjustControls(false, "", 0);
      updateRepeatControl(false);
    } catch (err) { cancelOperation(); reportError(err); }
    finally { setLoading(false); }
  }

  // A GUI command: a structured operation, the same with and without a model.
  async function sendStructured(request, labelKey) {
    if (!state.sessionId || state.isLoading) return;
    await postChat({ ...request, session_id: state.sessionId }, t(labelKey, labelKey));
  }

  // What the backend could not save, or had to make anew.
  function showWarnings(resp) {
    if (!Array.isArray(resp?.warnings)) return;
    for (const w of resp.warnings) addChatBubble("assistant", `\u26a0 ${warningText(w)}`);
  }

  async function postChat(body, userText) {
    const beforeSrc = beginOperation();
    addChatBubble("user", userText);
    setLoading(true);
    updateAdjustControls(false, "", 0);
    updateRepeatControl(false);
    try {
      const resp = await api.post(API_ENDPOINTS.pi.liveImageChat.chat, body);
      const summary = liveImageSummaryText(resp);
      if (resp.requires_confirmation === true) {
        if (summary) addChatBubble("assistant", summary);
        cancelOperation();
        renderOperationEditor(resp.operations);
        window.setTimeout(() => {
          if (state.editorOperationProvider) previewOperation(state.editorOperationProvider());
        }, 0);
      } else {
        if (summary) addChatBubble("assistant", summary, resp.operations);
        commitOperation(resp.image_base64, beforeSrc);
      }
      updateUndoRedo(resp.can_undo === true, resp.can_redo === true, resp.next_undo, resp.next_redo);

      if (resp.adjustable) {
        const step = resp.adjust_step || (Array.isArray(resp.operations) ? resp.operations[0] : null);
        const label = step ? liveImageOperationLabel(step) : t("liveImage.adjustStep", "Adjust");
        updateAdjustControls(true, label, 0);
      }
      updateRepeatControl(resp.repeatable === true && !resp.adjustable);

      showWarnings(resp);
    } catch (err) {
      cancelOperation();
      reportError(err);
    } finally {
      setLoading(false);
    }
  }

  async function doAdjust(direction) {
    if (!state.sessionId || state.isLoading) return;
    const beforeSrc = beginOperation();
    setLoading(true);
    try {
      const resp = await api.post(API_ENDPOINTS.pi.liveImageChat.adjust, {
        session_id: state.sessionId,
        direction,
      });
      commitOperation(resp.image_base64, beforeSrc);
      showWarnings(resp);
      updateAdjustControls(true, state.adjustLabel, resp.adjust_count || 0);
      updateUndoRedo(resp.can_undo === true, resp.can_redo === true, resp.next_undo, resp.next_redo);
    } catch (err) {
      cancelOperation();
      reportError(err);
    } finally {
      setLoading(false);
    }
  }

  async function doRepeat() {
    if (!state.sessionId || state.isLoading || !state.repeatActive) return;
    const beforeSrc = beginOperation();
    setLoading(true);
    try {
      const resp = await api.post(API_ENDPOINTS.pi.liveImageChat.repeat, {
        session_id: state.sessionId,
      });
      addChatBubble("assistant", t("liveImage.repeatDone", "Operation applied again."), resp.operations);
      commitOperation(resp.image_base64, beforeSrc);
      showWarnings(resp);
      updateUndoRedo(resp.can_undo === true, resp.can_redo === true, resp.next_undo, resp.next_redo);
      updateRepeatControl(resp.repeatable !== false);
    } catch (err) {
      cancelOperation();
      reportError(err);
    } finally {
      setLoading(false);
    }
  }

  // 409 (NOTHING_TO_UNDO/REDO; older backends: 404 with another text) only
  // means the stack is empty; a vanished session is reported.
  function stackIsEmpty(err) {
    return !isLiveSessionGone(err) && !isLiveSessionOutdated(err) && (err?.status === 409 || err?.status === 404);
  }

  async function doUndo() {
    if (!state.sessionId || state.isLoading) return;
    closeCropOverlay();
    const beforeSrc = beginOperation();
    setLoading(true);
    try {
      const resp = await api.post(API_ENDPOINTS.pi.liveImageChat.undo, {
        session_id: state.sessionId,
      });
      commitOperation(resp.image_base64, beforeSrc);
      showWarnings(resp);
      updateUndoRedo(resp.can_undo, resp.can_redo, resp.next_undo, resp.next_redo);
    } catch (err) {
      cancelOperation();
      if (stackIsEmpty(err)) {
        updateUndoRedo(false, state.canRedo, null, state.nextRedo);
      } else {
        reportError(err);
      }
    } finally {
      setLoading(false);
    }
  }

  async function doRedo() {
    if (!state.sessionId || state.isLoading) return;
    const beforeSrc = beginOperation();
    setLoading(true);
    try {
      const resp = await api.post(API_ENDPOINTS.pi.liveImageChat.redo, {
        session_id: state.sessionId,
      });
      commitOperation(resp.image_base64, beforeSrc);
      showWarnings(resp);
      updateUndoRedo(resp.can_undo, resp.can_redo, resp.next_undo, resp.next_redo);
    } catch (err) {
      cancelOperation();
      if (stackIsEmpty(err)) {
        updateUndoRedo(state.canUndo, false, state.nextUndo, null);
      } else {
        reportError(err);
      }
    } finally {
      setLoading(false);
    }
  }

  async function doReset() {
    if (!state.sessionId || state.isLoading) return;
    if (!await frage(t("liveImage.confirmReset", "Delete all editing steps, undo/redo and the chat history and restore the original image? This cannot be undone."))) return;
    setLoading(true);
    try {
      const resp = await api.post(API_ENDPOINTS.pi.liveImageChat.reset, {
        session_id: state.sessionId,
      });
      state.currentImageSrc = `data:image/jpeg;base64,${resp.image_base64}`;
      state.previousImageSrc = null;
      state.showingPrevious = false;
      renderDisplayedImage();
      updateUndoRedo(false, false);
      updateAdjustControls(false, "", 0);
      updateRepeatControl(false);
      chatHistoryEl.innerHTML = "";
      showWarnings(resp);
      if (typeof onClose === "function") onClose();
    } catch (err) {
      reportError(err);
    } finally {
      setLoading(false);
    }
  }

  async function doExport(format) {
    if (!state.sessionId) return;
    setLoading(true);
    try {
      const resp = await api.post(API_ENDPOINTS.pi.liveImageChat.export, {
        session_id: state.sessionId,
        format,
      });
      addChatBubble("assistant", t("liveImage.exportDone", "Exported: {path}", { path: resp.path || "" }));
      showWarnings(resp);
    } catch (err) {
      if (isLiveSessionGone(err) || isLiveSessionOutdated(err)) { showSessionExpired(isLiveSessionOutdated(err)); return; }
      addChatBubble("assistant", t("liveImage.exportError", "Export failed: {message}", { message: localizedErrorMessage(err) }));
    } finally {
      setLoading(false);
    }
  }

  // --- Crop overlay (with rotation) ---
  let cropOverlayEl = null;

  function openCropOverlay() {
    if (!state.sessionId || !imgEl.naturalWidth) return;
    if (cropOverlayEl) closeCropOverlay();

    const rect = imgEl.getBoundingClientRect();
    const wrapRect = imageWrap.getBoundingClientRect();
    let imgLeft = rect.left - wrapRect.left;
    let imgTop = rect.top - wrapRect.top;
    let imgW = rect.width;
    let imgH = rect.height;

    function visibleImageBounds() {
      const wrapW = imageWrap.clientWidth;
      const wrapH = imageWrap.clientHeight;
      const left = Math.max(0, imgLeft);
      const top = Math.max(0, imgTop);
      const right = Math.min(wrapW, imgLeft + imgW);
      const bottom = Math.min(wrapH, imgTop + imgH);
      return {
        left,
        top,
        right: Math.max(left, right),
        bottom: Math.max(top, bottom),
      };
    }

    const margin = 0.05;
    const initialBounds = visibleImageBounds();
    let cropCx = (initialBounds.left + initialBounds.right) / 2;
    let cropCy = (initialBounds.top + initialBounds.bottom) / 2;
    let cropW = (initialBounds.right - initialBounds.left) * (1 - 2 * margin);
    let cropH = (initialBounds.bottom - initialBounds.top) * (1 - 2 * margin);
    let cropAngle = 0;

    cropOverlayEl = document.createElement("div");
    cropOverlayEl.className = "live-image-viewer__crop-overlay";

    // SVG dark mask with a rotated-rect hole
    const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
    svg.setAttribute("class", "live-image-viewer__crop-svg");
    svg.style.position = "absolute";
    svg.style.left = "0";
    svg.style.top = "0";
    svg.style.width = "100%";
    svg.style.height = "100%";
    svg.style.pointerEvents = "none";
    cropOverlayEl.appendChild(svg);

    const defs = document.createElementNS("http://www.w3.org/2000/svg", "defs");
    svg.appendChild(defs);
    const maskEl = document.createElementNS("http://www.w3.org/2000/svg", "mask");
    maskEl.setAttribute("id", "cropMaskDyn");
    maskEl.setAttribute("maskUnits", "userSpaceOnUse");
    defs.appendChild(maskEl);

    const maskBg = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    maskBg.setAttribute("fill", "white");
    maskEl.appendChild(maskBg);

    let maskHole = document.createElementNS("http://www.w3.org/2000/svg", "polygon");
    maskHole.setAttribute("fill", "black");
    maskEl.appendChild(maskHole);

    const maskRect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    maskRect.setAttribute("fill", "rgba(0,0,0,0.55)");
    maskRect.setAttribute("mask", "url(#cropMaskDyn)");
    svg.appendChild(maskRect);

    // Crop box (rotated via CSS transform)
    const cropBox = document.createElement("div");
    cropBox.className = "live-image-viewer__crop-box";
    cropOverlayEl.appendChild(cropBox);

    const hintLabel = document.createElement("div");
    hintLabel.className = "live-image-viewer__crop-hint";
    hintLabel.textContent = t("liveImage.cropHint", "Drag handles to define the crop region");
    cropOverlayEl.appendChild(hintLabel);

    const btnRow = document.createElement("div");
    btnRow.className = "live-image-viewer__crop-buttons";
    const okBtn = document.createElement("button");
    okBtn.className = "live-image-viewer__btn live-image-viewer__btn--crop-ok";
    okBtn.textContent = t("liveImage.cropOk", "OK");
    okBtn.addEventListener("click", (e) => { e.stopPropagation(); applyCrop(); });
    const cancelBtn = document.createElement("button");
    cancelBtn.className = "live-image-viewer__btn live-image-viewer__btn--crop-cancel";
    cancelBtn.textContent = t("liveImage.cropCancel", "Cancel");
    cancelBtn.addEventListener("click", (e) => { e.stopPropagation(); closeCropOverlay(); });
    btnRow.appendChild(cancelBtn);
    btnRow.appendChild(okBtn);
    cropOverlayEl.appendChild(btnRow);

    // Rotation handle
    const rotHandle = document.createElement("div");
    rotHandle.className = "live-image-viewer__crop-rot-handle";
    rotHandle.textContent = "\u21ba";
    cropOverlayEl.appendChild(rotHandle);

    const rotLine = document.createElement("div");
    rotLine.className = "live-image-viewer__crop-rot-line";
    cropOverlayEl.appendChild(rotLine);

    imageWrap.appendChild(cropOverlayEl);

    // 8 resize handles
    const handles = [];
    const handlePositions = ["nw", "n", "ne", "e", "se", "s", "sw", "w"];
    for (const pos of handlePositions) {
      const h = document.createElement("div");
      h.className = `live-image-viewer__crop-handle live-image-viewer__crop-handle--${pos}`;
      h.dataset.pos = pos;
      cropOverlayEl.appendChild(h);
      handles.push(h);
    }

    function rotPt(x, y, cx, cy, deg) {
      const rad = deg * Math.PI / 180;
      const cos = Math.cos(rad), sin = Math.sin(rad);
      return {
        x: cx + (x - cx) * cos - (y - cy) * sin,
        y: cy + (x - cx) * sin + (y - cy) * cos,
      };
    }

    function updateCropVisuals() {
      const wrapW = imageWrap.clientWidth;
      const wrapH = imageWrap.clientHeight;
      maskBg.setAttribute("x", "0");
      maskBg.setAttribute("y", "0");
      maskBg.setAttribute("width", wrapW);
      maskBg.setAttribute("height", wrapH);

      const hx = cropCx - cropW / 2;
      const hy = cropCy - cropH / 2;
      const corners = [
        rotPt(hx, hy, cropCx, cropCy, cropAngle),
        rotPt(hx + cropW, hy, cropCx, cropCy, cropAngle),
        rotPt(hx + cropW, hy + cropH, cropCx, cropCy, cropAngle),
        rotPt(hx, hy + cropH, cropCx, cropCy, cropAngle),
      ];
      maskHole.setAttribute("points", corners.map(c => `${c.x},${c.y}`).join(" "));

      cropBox.style.left = `${hx}px`;
      cropBox.style.top = `${hy}px`;
      cropBox.style.width = `${cropW}px`;
      cropBox.style.height = `${cropH}px`;
      cropBox.style.transform = `rotate(${cropAngle}deg)`;

      for (const h of handles) {
        const pos = h.dataset.pos;
        let lx, ly;
        if (pos.includes("w")) lx = hx;
        else if (pos.includes("e")) lx = hx + cropW;
        else lx = hx + cropW / 2;
        if (pos.includes("n")) ly = hy;
        else if (pos.includes("s")) ly = hy + cropH;
        else ly = hy + cropH / 2;
        const rp = rotPt(lx, ly, cropCx, cropCy, cropAngle);
        h.style.left = `${rp.x - 6}px`;
        h.style.top = `${rp.y - 6}px`;
      }

      // Rotation handle above top-center
      const topMid = rotPt(cropCx, hy - 30, cropCx, cropCy, cropAngle);
      rotHandle.style.left = `${topMid.x - 12}px`;
      rotHandle.style.top = `${topMid.y - 12}px`;
      const lineEnd = rotPt(cropCx, hy, cropCx, cropCy, cropAngle);
      const lineLen = Math.hypot(lineEnd.x - topMid.x, lineEnd.y - topMid.y);
      const lineAng = Math.atan2(lineEnd.y - topMid.y, lineEnd.x - topMid.x) * 180 / Math.PI;
      rotLine.style.left = `${topMid.x}px`;
      rotLine.style.top = `${topMid.y}px`;
      rotLine.style.width = `${lineLen}px`;
      rotLine.style.height = "1px";
      rotLine.style.transformOrigin = "0 0";
      rotLine.style.transform = `rotate(${lineAng}deg)`;

      // Buttons are fixed by CSS at the viewport's top-right corner. They do
      // not move with the transformed image or the crop rectangle.
      btnRow.style.left = "";
      btnRow.style.top = "";

      // Hint above top-center
      const hintPos = rotPt(cropCx, hy - 4, cropCx, cropCy, cropAngle);
      hintLabel.style.left = `${hintPos.x - 100}px`;
      hintLabel.style.top = `${hintPos.y - 24}px`;
    }

    function clampCrop() {
      const bounds = visibleImageBounds();
      const boundsW = Math.max(20, bounds.right - bounds.left);
      const boundsH = Math.max(20, bounds.bottom - bounds.top);
      cropW = Math.max(20, Math.min(cropW, boundsW));
      cropH = Math.max(20, Math.min(cropH, boundsH));
      cropCx = Math.max(bounds.left + cropW / 2,
        Math.min(cropCx, bounds.right - cropW / 2));
      cropCy = Math.max(bounds.top + cropH / 2,
        Math.min(cropCy, bounds.bottom - cropH / 2));
    }

    function syncImageGeometry() {
      const oldW = imgW;
      const oldH = imgH;
      const oldRelCx = oldW > 0 ? (cropCx - imgLeft) / oldW : 0.5;
      const oldRelCy = oldH > 0 ? (cropCy - imgTop) / oldH : 0.5;
      const oldRelW = oldW > 0 ? cropW / oldW : 0.9;
      const oldRelH = oldH > 0 ? cropH / oldH : 0.9;
      const currentRect = imgEl.getBoundingClientRect();
      const currentWrap = imageWrap.getBoundingClientRect();
      imgLeft = currentRect.left - currentWrap.left;
      imgTop = currentRect.top - currentWrap.top;
      imgW = currentRect.width;
      imgH = currentRect.height;
      cropCx = imgLeft + oldRelCx * imgW;
      cropCy = imgTop + oldRelCy * imgH;
      cropW = oldRelW * imgW;
      cropH = oldRelH * imgH;
    }

    function refreshAll() {
      syncImageGeometry();
      clampCrop();
      updateCropVisuals();
    }

    refreshAll();

    // --- Dragging ---
    let dragMode = null;
    let dragStartX = 0, dragStartY = 0;
    let startCx = 0, startCy = 0, startW = 0, startH = 0;

    for (const h of handles) {
      h.addEventListener("mousedown", (e) => {
        e.preventDefault();
        e.stopPropagation();
        dragMode = h.dataset.pos;
        dragStartX = e.clientX;
        dragStartY = e.clientY;
        startCx = cropCx; startCy = cropCy;
        startW = cropW; startH = cropH;
      });
    }

    cropBox.addEventListener("mousedown", (e) => {
      e.preventDefault();
      e.stopPropagation();
      dragMode = "move";
      dragStartX = e.clientX;
      dragStartY = e.clientY;
      startCx = cropCx; startCy = cropCy;
    });

    rotHandle.addEventListener("mousedown", (e) => {
      e.preventDefault();
      e.stopPropagation();
      dragMode = "rotate";
      dragStartX = e.clientX;
      dragStartY = e.clientY;
    });

    function onMouseMove(e) {
      if (!dragMode) return;
      const dx = e.clientX - dragStartX;
      const dy = e.clientY - dragStartY;

      if (dragMode === "move") {
        cropCx = startCx + dx;
        cropCy = startCy + dy;
      } else if (dragMode === "rotate") {
        const wr = imageWrap.getBoundingClientRect();
        const mx = e.clientX - wr.left;
        const my = e.clientY - wr.top;
        cropAngle = Math.atan2(my - cropCy, mx - cropCx) * 180 / Math.PI + 90;
      } else {
        const rad = -cropAngle * Math.PI / 180;
        const cos = Math.cos(rad), sin = Math.sin(rad);
        const ldx = dx * cos - dy * sin;
        const ldy = dx * sin + dy * cos;
        if (dragMode.includes("w")) cropW = Math.max(20, startW - ldx);
        if (dragMode.includes("e")) cropW = Math.max(20, startW + ldx);
        if (dragMode.includes("n")) cropH = Math.max(20, startH - ldy);
        if (dragMode.includes("s")) cropH = Math.max(20, startH + ldy);
      }
      refreshAll();
    }

    function onMouseUp() { dragMode = null; }

    window.addEventListener("mousemove", onMouseMove);
    window.addEventListener("mouseup", onMouseUp);

    cropOverlayEl._cleanup = () => {
      window.removeEventListener("mousemove", onMouseMove);
      window.removeEventListener("mouseup", onMouseUp);
    };

    function closeCropOverlay() {
      if (!cropOverlayEl) return;
      if (cropOverlayEl._cleanup) cropOverlayEl._cleanup();
      cropOverlayEl.remove();
      cropOverlayEl = null;
    }

    function applyCrop() {
      if (!state.sessionId) { closeCropOverlay(); return; }
      const scaleX = imgEl.naturalWidth / imgW;
      const scaleY = imgEl.naturalHeight / imgH;
      const px = Math.round((cropCx - imgLeft) * scaleX);
      const py = Math.round((cropCy - imgTop) * scaleY);
      const pw = Math.round(cropW * scaleX);
      const ph = Math.round(cropH * scaleY);

      closeCropOverlay();

      // Pixel coordinates of the working image (the preview is 1:1).
      const natW = imgEl.naturalWidth;
      const natH = imgEl.naturalHeight;
      const clampInt = (v, lo, hi) => Math.max(lo, Math.min(hi, Math.round(v)));
      const angle = Number(((((cropAngle + 180) % 360) + 360) % 360 - 180).toFixed(1));
      let operation;
      if (Math.abs(angle) < 0.5) {
        const x = clampInt(px - pw / 2, 0, natW - 1);
        const y = clampInt(py - ph / 2, 0, natH - 1);
        operation = { type: "crop", params: {
          x, y, w: clampInt(pw, 1, natW - x), h: clampInt(ph, 1, natH - y),
        } };
      } else {
        operation = { type: "crop_rotated", params: {
          cx: clampInt(px, 0, natW - 1), cy: clampInt(py, 0, natH - 1),
          w: clampInt(pw, 1, natW), h: clampInt(ph, 1, natH),
          angle,
        } };
      }
      sendStructured({
        operation,
        label_key: "liveImage.cmd.crop",
        message: t("liveImage.cmd.crop", "Crop"),
      }, "liveImage.cmd.crop");
    }

    cropOverlayEl._closeCropOverlay = closeCropOverlay;
    cropOverlayEl._applyCrop = applyCrop;
    cropOverlayEl._refreshGeometry = () => {
      syncImageGeometry();
      clampCrop();
      updateCropVisuals();
    };
  }


  function closeCropOverlay() {
    if (cropOverlayEl && cropOverlayEl._closeCropOverlay) cropOverlayEl._closeCropOverlay();
  }

  function applyCrop() {
    if (cropOverlayEl && cropOverlayEl._applyCrop) cropOverlayEl._applyCrop();
  }

  async function doClose() {
    if (state.sessionId) {
      try {
        await api.post(API_ENDPOINTS.pi.liveImageChat.close, {
          session_id: state.sessionId,
        });
      } catch (err) {
        // The backend keeps a session it could not save, until it expires.
        if (isLiveSessionOutdated(err)) {
          if (!await frage(t("liveImage.closeOutdated", "Another editor has changed this run, and the last steps of this one could never be saved. Close and drop them?"))) return;
          await api.post(API_ENDPOINTS.pi.liveImageChat.close, { session_id: state.sessionId, discard: true }).catch(() => {});
        }
        if (err?.payload?.code === "LIVE_EDIT_WRITE_FAILED" || err?.payload?.code === "LIVE_SESSION_PERSIST_FAILED")
          meldung(t("liveImage.closeNotSaved", "The last steps could not be saved: {detail}", { detail: localizedErrorMessage(err) }));
      }
    }
    windowListeners.abort();
    if (cropOverlayEl && cropOverlayEl._cleanup) cropOverlayEl._cleanup();
    overlay.remove();
    if (typeof onClose === "function") onClose();
  }

  return { open, doUndo, doRedo, doReset, doClose };
}
