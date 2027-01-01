// What the scan page, the header and the plate solve say and send: each field has an effect, each display a source.
// No DOM, no network.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

import { guardrailSummary } from "../js/utils/guardrails.js";
import { runFrameLimit, SCAN_FORM_DEFAULTS, scanPayload } from "../js/utils/scan-form.js";
import { solutionFields } from "../js/utils/solution.js";

const source = (path) => readFile(new URL(`../js/${path}`, import.meta.url), "utf8");

test("the scan is sent just what its route reads", async () => {
  const form = { ...SCAN_FORM_DEFAULTS, object_name: "M31", frames_min: "50", with_checksums: true };
  const sent = scanPayload(form, "/made-up/lights");
  assert.deepEqual(sent, { input_dir: "/made-up/lights", object_name: "M31", frames_min: 50, with_checksums: true });
  const route = await readFile(new URL("../../web_backend_cpp/src/routes/scan_routes.cpp", import.meta.url), "utf8");
  for (const key of Object.keys(sent)) assert.ok(route.includes(`body.value("${key}"`), key);
  for (const frames_min of ["", "0", "-3", "x"]) assert.equal(scanPayload({ ...form, frames_min }, "").frames_min, 1);
});

test("a limit of frames goes into the run's start, and none when there is none", async () => {
  assert.deepEqual(runFrameLimit({ run_max_frames: "20" }), { max_frames: 20 });
  for (const run_max_frames of [0, "", "-1", undefined]) assert.deepEqual(runFrameLimit({ run_max_frames }), {});
  assert.match(await source("pages/run-monitor.js"), /\.\.\.runFrameLimit\(sd\)/);
});

test("the header says how the checks stand", async () => {
  const checks = (...list) => ({ checks: list.map(([id, status]) => ({ id, status, label: id })) });
  assert.deepEqual(guardrailSummary(null), { status: "unknown", open: [] });
  assert.deepEqual(guardrailSummary(checks(["scan", "ok"], ["config", "ok"])), { status: "ok", open: [] });
  assert.deepEqual(guardrailSummary(checks(["scan", "check"], ["config", "ok"])), { status: "check", open: ["scan"] });
  assert.deepEqual(guardrailSummary(checks(["scan", "check"], ["config", "error"])), { status: "error", open: ["scan", "config"] });
  assert.doesNotMatch(await source("components/header.js"), /tc-badge-success/, "no badge of the header is always green");
});

test("a solution is shown by the names the backend gives it", () => {
  const solution = { ra_deg: 83.82208, dec_deg: -5.39111, pixel_scale_arcsec: 2.4, rotation_deg: 12.5 };
  assert.deepEqual(solutionFields(solution).map(([, value]) => value), ["83.82208\u00b0", "-5.39111\u00b0", "2.400\u2033/px", "12.50\u00b0"]);
  const none = { ra_deg: null, dec_deg: null, pixel_scale_arcsec: 0, rotation_deg: 0 };
  assert.ok(solutionFields(none).every(([, value]) => value === "\u2014"));
});
