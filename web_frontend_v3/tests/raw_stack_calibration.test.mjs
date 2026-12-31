// What the raw stack page sends of the calibration panel, and what it asks before a start. No DOM, no network.
import test from "node:test";
import assert from "node:assert/strict";

import { mayStartRawStack, rawStackCalibration } from "../js/utils/raw-stack-calibration.js";

const CAL = {
  bias_enabled: true, bias_use_master: true, bias_master: " /m/bias.fits ", bias_dir: "/m/bias",
  dark_enabled: true, dark_use_master: false, dark_master: "/m/old.fits", dark_dir: "/m/darks",
  flat_enabled: false, flat_use_master: true, flat_master: "/m/flat.fits", flat_dir: "/m/flats",
};

test("the switches and all that is filled in are sent, but the folder of a type that is off", () => {
  assert.deepEqual(rawStackCalibration(CAL), {
    // Named, a folder alone would switch its type on.
    bias_dir: "/m/bias", darks_dir: "/m/darks", flats_dir: "",
    calibration: {
      use_bias: true, bias_use_master: true, bias_master: "/m/bias.fits",
      use_dark: true, dark_use_master: false, dark_master: "/m/old.fits",
      use_flat: false, flat_use_master: false, flat_master: "/m/flat.fits",
    },
  });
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
const UNUSED = { key: "calibration.dark_master", message: "set but not used", blocking: false };

test("what is left aside is shown before the start, the folder held back too, and a no starts nothing", async () => {
  for (const answer of [true, false]) {
    const { said, ways } = asked([UNUSED], answer);
    assert.equal(await mayStartRawStack({ a: 1 }, CAL, ways), answer);
    assert.deepEqual(said.map(([what]) => what), ["check", "ask"]);
    assert.match(said[1][1], /calibration\.dark_master: set but not used/);
    assert.match(said[1][1], /flats_dir: .*\/m\/flats.*calibration\.use_flat is off/);
  }
});

test("a missing source stops the start without a question; with nothing to tell nobody is asked", async () => {
  const blocked = asked([{ key: "darks_dir", message: "not found", blocking: true }]);
  assert.equal(await mayStartRawStack({}, {}, blocked.ways), false);
  assert.deepEqual(blocked.said.at(-1), ["refuse", "darks_dir: not found"]);
  const clean = asked([]);
  assert.equal(await mayStartRawStack({}, {}, clean.ways), true);
  assert.equal(clean.said.length, 1);
});
