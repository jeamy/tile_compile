// What the raw stack page sends of the calibration panel. No DOM, no network.
import test from "node:test";
import assert from "node:assert/strict";

import { rawStackCalibration } from "../js/utils/raw-stack-calibration.js";

test("a master file is sent with both switches, a folder at the place the runner reads", () => {
  const sent = rawStackCalibration({
    bias_enabled: true, bias_use_master: true, bias_master: " /m/bias.fits ", bias_dir: "/m/bias",
    dark_enabled: true, dark_use_master: false, dark_master: "/m/old.fits", dark_dir: "/m/darks",
  });
  assert.deepEqual(sent, {
    bias_dir: "", darks_dir: "/m/darks", flats_dir: "",
    calibration: {
      use_bias: true, bias_use_master: true, bias_master: "/m/bias.fits",
      use_dark: true, dark_use_master: false, dark_master: "",
      use_flat: false, flat_use_master: false, flat_master: "",
    },
  });
});

test("a type that is off names nothing, whatever its fields still hold", () => {
  const { darks_dir, calibration } = rawStackCalibration({
    dark_enabled: false, dark_use_master: true, dark_master: "/m/old.fits", dark_dir: "/m/darks",
  });
  assert.equal(darks_dir, "");
  assert.deepEqual([calibration.use_dark, calibration.dark_use_master, calibration.dark_master], [false, false, ""]);
});
