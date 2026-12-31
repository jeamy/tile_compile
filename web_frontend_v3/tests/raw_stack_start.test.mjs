// What the raw stack page sends, what it refuses itself, and what it asks before a start. No DOM, no network.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

import {
  mayStartRawStack, RAW_STACK_DEFAULTS, rawStackPayload, rawStackProblems, REJECTION_METHODS,
} from "../js/utils/raw-stack-start.js";

const STACK = {
  input_dir: " /made-up/lights ", lights_pattern: "light_*.fits;*.fit", runs_dir: "/made-up/runs", run_name: "M42",
  // As a number field gives them.
  rejection_method: "winsor", sigma_low: "2.5", sigma_high: "4",
};
const CAL = {
  bias_enabled: true, bias_use_master: true, bias_master: " /made-up/bias.fits ", bias_dir: "/made-up/bias",
  dark_enabled: true, dark_use_master: false, dark_master: "/made-up/dark.fits", dark_dir: "/made-up/darks",
  flat_enabled: false, flat_use_master: true, flat_master: "/made-up/flat.fits", flat_dir: "/made-up/flats",
};

test("every setting is sent under the runner's name", async () => {
  // The runner's own test feeds this very body to the runner and finds each value in its config.
  const fixture = JSON.parse(await readFile(new URL("fixtures/raw_stack_start.json", import.meta.url), "utf8"));
  assert.deepEqual(rawStackPayload(STACK, CAL), fixture);
});

test("the switches are sent also when nothing was touched, and no folder for the runs is no empty one", () => {
  const { calibration, lights_pattern, ...rest } = rawStackPayload({ ...RAW_STACK_DEFAULTS, lights_pattern: " " });
  assert.equal(lights_pattern, "*");
  assert.equal("runs_dir" in rest, false);
  for (const type of ["bias", "dark", "flat"]) {
    assert.deepEqual([calibration[`use_${type}`], calibration[`${type}_use_master`]], [false, false]);
  }
});

test("what the runner would refuse is named before anything is sent", () => {
  assert.deepEqual(rawStackProblems(RAW_STACK_DEFAULTS), []);
  for (const rejection_method of REJECTION_METHODS) assert.deepEqual(rawStackProblems({ ...STACK, rejection_method }), []);
  assert.deepEqual(rawStackProblems({ ...STACK, rejection_method: "average" }), ["rejection_method"]);
  for (const wrong of ["", "0", "-1", "x", Number.NaN, "Infinity"]) {
    assert.deepEqual(rawStackProblems({ ...STACK, sigma_low: wrong }), ["sigma_low"], String(wrong));
    assert.deepEqual(rawStackProblems({ ...STACK, sigma_high: wrong }), ["sigma_high"], String(wrong));
  }
});

function asked(path_issues, answer = true) {
  const said = [];
  return {
    said,
    ways: {
      check: async (payload) => { said.push(["check", payload]); return { path_issues }; },
      ask: async (text) => { said.push(["ask", text]); return answer; },
      refuse: (text) => said.push(["refuse", text]),
    },
  };
}
const UNUSED = { key: "flats_dir", message: "set but not used", blocking: false };

test("what is left aside is shown before the start, and a no starts nothing", async () => {
  for (const answer of [true, false]) {
    const { said, ways } = asked([UNUSED], answer);
    assert.equal(await mayStartRawStack({ a: 1 }, ways), answer);
    assert.deepEqual(said, [["check", { a: 1 }], ["ask", "flats_dir: set but not used"]]);
  }
});

test("a missing source stops the start without a question; with nothing to tell nobody is asked", async () => {
  const blocked = asked([{ key: "darks_dir", message: "not found", blocking: true }]);
  assert.equal(await mayStartRawStack({}, blocked.ways), false);
  assert.deepEqual(blocked.said.at(-1), ["refuse", "darks_dir: not found"]);
  const clean = asked([]);
  assert.equal(await mayStartRawStack({}, clean.ways), true);
  assert.equal(clean.said.length, 1);
});
