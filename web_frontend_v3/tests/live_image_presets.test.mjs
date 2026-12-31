// The Live Image Editor's commands send structured operations (type and
// params) instead of German text: they must not depend on an AI model or the
// backend's text parser, and each must land on the operation its label names.
// No DOM, no network.
import test from "node:test";
import assert from "node:assert/strict";

globalThis.window = { location: { protocol: "http:", host: "localhost:8080", hostname: "localhost", port: "8080" } };
globalThis.localStorage = { getItem() { return null; }, setItem() {} };

const {
  PRESET_COMMANDS,
  DIALOG_OPERATION_TYPES,
  presetChatRequest,
  liveImageOperationLabel,
  liveImageSummaryText,
  isLiveSessionGone,
  isLiveSessionOutdated,
  liveEditChoice,
  warningText,
} = await import("../js/components/live-image-viewer.js");

// Parameter ranges of validate_op (web_backend_cpp/src/services/pi/pi_image_ops.cpp).
const RANGES = {
  brightness: { midtones: [-1, 1], shadows: [-1, 1], highlights: [-1, 1] },
  contrast: { amount: [-1, 1] },
  saturation: { amount: [-1, 1] },
  vibrance: { amount: [-1, 1] },
  color_temperature: { amount: [-1, 1] },
  sharpen: { amount: [0, 1], radius: [0.5, 5] },
  denoise: { strength: [0, 1], luminance: "boolean" },
  rmgreen: { strength: [0, 1] },
  bilateral: { d: [3, 15, "int"], sigma_color: [10, 150], sigma_space: [10, 150] },
  invert: {},
  unpurple: { amount: [0, 1] },
  star_desaturation: { amount: [0, 1] },
  dehaze: { amount: [0, 1] },
  fixbanding: { amount: [0, 1], sigma: [0.5, 5] },
  levels: { black: [0, 1], white: [0, 1], gamma: [0.1, 5] },
  shadow_recovery: { strength: [0, 1] },
  highlight_recovery: { strength: [0, 1] },
  local_contrast: { strength: [0, 1], radius: [0.5, 10] },
  color_balance: { red: [-1, 1], green: [-1, 1], blue: [-1, 1] },
  chroma_denoise: { strength: [0, 1], protect: [0, 1], mode: "string" },
};

function assertValidOperation(op, where) {
  const spec = RANGES[op.type];
  assert.ok(spec, `${where}: ${op.type} is a known operation type`);
  for (const [key, range] of Object.entries(spec)) {
    const value = op.params[key];
    if (range === "boolean") { assert.equal(typeof value, "boolean", `${where}: ${key}`); continue; }
    if (range === "string") { assert.equal(typeof value, "string", `${where}: ${key}`); continue; }
    assert.equal(typeof value, "number", `${where}: ${key} is a number`);
    assert.ok(value >= range[0] && value <= range[1], `${where}: ${key}=${value} within [${range[0]}, ${range[1]}]`);
    if (range[2] === "int") assert.ok(Number.isInteger(value), `${where}: ${key} is an integer`);
  }
  if (op.type === "levels") assert.ok(op.params.black < op.params.white, `${where}: black < white`);
}

// The operation label each command must land on (OPERATION_LABELS /
// signedOperationLabel in live-image-viewer.js).
const EXPECTED_OPERATION_LABEL = {
  brightnessUp: "liveImage.operation.brightnessUp",
  brightnessDown: "liveImage.operation.brightnessDown",
  shadowsUp: "liveImage.operation.shadowsUp",
  highlightsDown: "liveImage.operation.highlightsDown",
  contrastUp: "liveImage.operation.contrastUp",
  contrastDown: "liveImage.operation.contrastDown",
  blackLevel: "liveImage.operation.levels",
  saturationUp: "liveImage.operation.saturationUp",
  saturationDown: "liveImage.operation.saturationDown",
  rmgreen: "liveImage.operation.rmgreen",
  denoise: "liveImage.operation.denoise",
  bilateral: "liveImage.operation.bilateral",
  sharpen: "liveImage.operation.sharpen",
  invert: "liveImage.operation.invert",
  vibrance: "liveImage.operation.vibranceUp",
  temperatureWarm: "liveImage.operation.temperatureWarm",
  unpurple: "liveImage.operation.unpurple",
  fixbanding: "liveImage.operation.fixbanding",
  starDesaturation: "liveImage.operation.starDesaturation",
  dehaze: "liveImage.operation.dehaze",
  levels: "liveImage.operation.levels",
  shadowRecovery: "liveImage.operation.shadowRecovery",
  highlightRecovery: "liveImage.operation.highlightRecovery",
  colorBalance: "liveImage.operation.colorBalance",
  localContrast: "liveImage.operation.localContrast",
  chromaDenoise: "liveImage.operation.chromaDenoise",
};

const keyOnly = (key) => key;

test("every command is a structured operation or a GUI action, never free text", () => {
  for (const command of PRESET_COMMANDS) {
    assert.equal(command.command, undefined, `${command.id} sends no text command`);
    assert.equal(command.label, `liveImage.cmd.${command.id}`);
    assert.equal(command.help, `liveImage.cmd.${command.id}.help`);
    if (command.action) {
      assert.ok(["crop", "curves", "reset"].includes(command.action), `${command.id} action`);
      assert.equal(command.operation, undefined);
    } else {
      assert.ok(command.operation && typeof command.operation.type === "string", `${command.id} has an operation`);
    }
  }
  const ids = PRESET_COMMANDS.map((command) => command.id);
  assert.equal(new Set(ids).size, ids.length, "command ids are unique");
});

test("command operations and adjust steps are within the backend's ranges", () => {
  for (const command of PRESET_COMMANDS.filter((item) => item.operation)) {
    assertValidOperation(command.operation, command.id);
    if (command.adjustStep) {
      assertValidOperation(command.adjustStep, `${command.id} adjust step`);
      assert.equal(command.adjustStep.type, command.operation.type, `${command.id}: step has the operation's type`);
      for (const [key, value] of Object.entries(command.operation.params)) {
        const step = command.adjustStep.params[key];
        if (typeof value === "number" && value !== 0) {
          assert.equal(Math.sign(step), Math.sign(value), `${command.id}: step ${key} has the operation's sign`);
          assert.ok(Math.abs(step) < Math.abs(value), `${command.id}: step ${key} is smaller than the first application`);
        } else if (typeof value === "number") {
          assert.equal(step, 0, `${command.id}: step leaves ${key} alone`);
        }
      }
    }
  }
});

test("each command lands on the operation its label names", () => {
  for (const command of PRESET_COMMANDS.filter((item) => item.operation)) {
    assert.equal(liveImageOperationLabel(command.operation, keyOnly), EXPECTED_OPERATION_LABEL[command.id],
      `${command.id} -> ${command.operation.type}`);
  }
  const byId = Object.fromEntries(PRESET_COMMANDS.map((command) => [command.id, command]));
  assert.equal(byId.temperatureWarm.operation.type, "color_temperature");
  assert.equal(byId.bilateral.operation.type, "bilateral");
  assert.equal(byId.localContrast.operation.type, "local_contrast");
  assert.equal(byId.blackLevel.operation.type, "levels");
  assert.equal(byId.blackLevel.suggest, "black_point", "black level asks for a raised black point");
  assert.equal(byId.levels.suggest, "levels");
  assert.equal(byId.shadowsUp.operation.type, "brightness", "shadows up is not the shadow recovery dialog");
  assert.equal(byId.highlightsDown.operation.type, "brightness", "highlights down is not the highlight recovery dialog");
  assert.equal(byId.reset.action, "reset", "reset asks for confirmation through the reset button's path");
});

test("dialog commands are exactly those of the parameter dialog types", () => {
  const dialogIds = PRESET_COMMANDS
    .filter((command) => command.operation && DIALOG_OPERATION_TYPES.includes(command.operation.type))
    .map((command) => command.id)
    .sort();
  assert.deepEqual(dialogIds, [
    "blackLevel", "chromaDenoise", "colorBalance", "highlightRecovery", "levels", "localContrast", "shadowRecovery",
  ]);
  for (const command of PRESET_COMMANDS.filter((item) => item.operation)) {
    if (DIALOG_OPERATION_TYPES.includes(command.operation.type)) {
      assert.equal(command.adjustStep, undefined, `${command.id}: a dialog command has no +/- step`);
    }
  }
});

test("the request carries the operation, the label key and the localized label", () => {
  const command = PRESET_COMMANDS.find((item) => item.id === "brightnessUp");
  const english = (key) => (key === "liveImage.cmd.brightnessUp" ? "Increase brightness" : key);
  const request = presetChatRequest(command, "s1", english, "en");
  assert.equal(request.session_id, "s1");
  assert.deepEqual(request.operation, command.operation);
  assert.notEqual(request.operation, command.operation, "the request has its own copy");
  assert.deepEqual(request.adjust_step, command.adjustStep);
  assert.equal(request.label_key, "liveImage.cmd.brightnessUp");
  assert.equal(request.message, "Increase brightness", "the chat shows the label in the UI language");
  assert.equal(request.locale, "en");

  const black = presetChatRequest(PRESET_COMMANDS.find((item) => item.id === "blackLevel"), "s1", keyOnly);
  assert.equal(black.suggest, "black_point");
  assert.equal(black.adjust_step, undefined);
  const sharpen = presetChatRequest(PRESET_COMMANDS.find((item) => item.id === "sharpen"), "s1", keyOnly);
  assert.equal(sharpen.repeatable, true);
});

test("backend summaries with a key are shown in the UI language", () => {
  const translate = (key, fallback, params) => {
    const texts = {
      "liveImage.summary.applied": "Applied: {operation}",
      "liveImage.summary.proposed": "{operation}: adjust the values, then Apply.",
      "liveImage.operation.brightnessUp": "Increase brightness",
      "liveImage.operation.levels": "Adjust levels",
    };
    let text = texts[key] ?? fallback ?? key;
    for (const [name, value] of Object.entries(params || {})) text = text.replaceAll(`{${name}}`, String(value));
    return text;
  };
  assert.equal(liveImageSummaryText({
    summary: "Helligkeit erhöht.",
    summary_key: "liveImage.summary.applied",
    operations: [{ type: "brightness", params: { midtones: 0.1, shadows: 0, highlights: 0 } }],
  }, translate), "Applied: Increase brightness");
  // A chat history entry of a dialog proposal has no operations, only the type.
  assert.equal(liveImageSummaryText({
    content: "Werte im Dialog einstellen",
    summary_key: "liveImage.summary.proposed",
    summary_params: { operation_type: "levels" },
  }, translate), "Adjust levels: adjust the values, then Apply.");
  // Model answers have no key and are shown as they are.
  assert.equal(liveImageSummaryText({ summary: "Brightened the midtones." }, translate), "Brightened the midtones.");
  assert.equal(liveImageSummaryText({ content: "Alter Eintrag" }, translate), "Alter Eintrag");
});

test("an evicted session is told apart from other errors", () => {
  assert.equal(isLiveSessionGone({ status: 404, payload: { code: "SESSION_NOT_FOUND" }, message: "session not found" }), true);
  assert.equal(isLiveSessionGone({ status: 404, message: "session not found" }), true);
  assert.equal(isLiveSessionGone({ status: 404, message: "session not found or nothing to undo" }), false,
    "an older backend's empty undo stack is not an expired session");
  assert.equal(isLiveSessionGone({ status: 409, payload: { code: "NOTHING_TO_UNDO" } }), false);
  assert.equal(isLiveSessionGone({ status: 404, payload: { code: "PRESET_NOT_FOUND" }, message: "preset not found" }), false);
});

test("the KI tool knows exactly the editor's commands", async () => {
  const { readFile } = await import("node:fs/promises");
  const cpp = await readFile(new URL("../../web_backend_cpp/src/services/werkzeuge/schreibwerkzeuge.cpp", import.meta.url), "utf8");
  const block = cpp.slice(cpp.indexOf("kLiveBefehle ="), cpp.indexOf(";", cpp.indexOf("kLiveBefehle =")));
  const ids = [...block.matchAll(/"([^"]*)"/g)].flatMap((m) => m[1].trim().split(/\s+/)).filter(Boolean);
  assert.deepEqual(ids, PRESET_COMMANDS.map((command) => command.id));
});

test("a warning that something was not saved is told with its reason", () => {
  const lost = warningText({ code: "LIVE_EDIT_WRITE_FAILED", message: "no space left" });
  assert.match(lost, /Not saved: no space left/);
  assert.match(warningText({ code: "LIVE_EDIT_REBUILT", message: "end of file" }), /made anew from the steps/);
  assert.match(warningText("invalid_operation: no such type"), /Operation rejected: no such type/);
});

test("what an earlier session left is asked about with its reason and only the ways there are", () => {
  const translate = (key, fallback, params = {}) => fallback.replace(/\{(\w+)\}/g, (_, name) => String(params[name] ?? ""));
  const asked = (details) => liveEditChoice({ status: 409, payload: { code: "LIVE_EDIT_CHOICE_REQUIRED", details } }, translate);
  const changed = asked({
    reason: "source_changed", can_rebuild: true, can_keep: true, steps_complete: true, choice_token: "abc",
    operations: [{ type: "contrast" }, { type: "invert" }], failed_step: null, copy_modified: 1,
  });
  assert.match(changed.text, /computed again.*Saved steps: 2\./);
  assert.deepEqual(changed.ways.map(({ request }) => request), ["rebuild", "keep", "fresh"].map((choice) => ({ choice, choice_token: "abc" })));
  const unknown = asked({ reason: "unknown_origin", can_rebuild: false, can_keep: false, steps_complete: false, choice_token: "abc",
    operations: [{ type: "crop" }], failed_step: { step: 1, error: "too large" } });
  assert.match(unknown.text, /^Origin unknown.*Not all steps.*Step 1 can't be applied to the result: too large/);
  assert.deepEqual(unknown.ways.map(({ request }) => request.choice), ["fresh"]);
  assert.equal(unknown.hasCopy, false);
  assert.equal(liveEditChoice({ payload: { code: "RESULT_AMBIGUOUS", details: {} } }, translate), null);
  assert.equal(isLiveSessionOutdated({ status: 409, payload: { code: "LIVE_SESSION_OUTDATED" } }), true);
  assert.equal(isLiveSessionOutdated({ status: 409, payload: { code: "NOTHING_TO_UNDO" } }), false);
});

test("each warning of the working copy says what happened", () => {
  assert.match(warningText({ code: "LIVE_EDIT_SOURCE_CHANGED", message: "x" }), /written again/);
  assert.match(warningText({ code: "LIVE_EDIT_REBUILT", reason: "interrupted", message: "x" }), /interrupted/);
  assert.match(warningText({ code: "LIVE_EDIT_REBUILT", reason: "missing", message: "x" }), /was not there/);
});
