// js/utils/raw-stack-calibration.js – Was der Raw Stack von der Kalibrierungs-Karte erhält

/**
 * The calibration panel's values as the preprocessing config names them. A type that is off names nothing; one that is
 * on names its folder or its master file, never both. The runner uses a master only with both switches on.
 */
export function rawStackCalibration(cal = {}) {
  const dirs = {};
  const calibration = {};
  for (const [type, dirKey] of [["bias", "bias_dir"], ["dark", "darks_dir"], ["flat", "flats_dir"]]) {
    const on = Boolean(cal[`${type}_enabled`]);
    const useMaster = on && Boolean(cal[`${type}_use_master`]);
    calibration[`use_${type}`] = on;
    calibration[`${type}_use_master`] = useMaster;
    calibration[`${type}_master`] = useMaster ? (cal[`${type}_master`] || "").trim() : "";
    dirs[dirKey] = on && !useMaster ? (cal[`${type}_dir`] || "").trim() : "";
  }
  return { ...dirs, calibration };
}
