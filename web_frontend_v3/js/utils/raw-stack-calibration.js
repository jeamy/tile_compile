// js/utils/raw-stack-calibration.js – Was der Raw Stack von der Kalibrierungs-Karte erhält

const TYPES = [["bias", "bias_dir"], ["dark", "darks_dir"], ["flat", "flats_dir"]];
const typed = (value) => (value || "").trim();

/**
 * The calibration panel's values as the preprocessing config names them, unused ones too: the runner tells what it leaves
 * aside. Only the folder of a type that is off is held back, as a folder alone switches its type on there.
 */
export function rawStackCalibration(cal = {}) {
  const dirs = {};
  const calibration = {};
  for (const [type, dirKey] of TYPES) {
    const on = Boolean(cal[`${type}_enabled`]);
    calibration[`use_${type}`] = on;
    calibration[`${type}_use_master`] = on && Boolean(cal[`${type}_use_master`]);
    calibration[`${type}_master`] = typed(cal[`${type}_master`]);
    dirs[dirKey] = on ? typed(cal[`${type}_dir`]) : "";
  }
  return { ...dirs, calibration };
}

/** The folders `rawStackCalibration` holds back, as the check reports the others. */
export function heldBackFolders(cal = {}) {
  return TYPES.flatMap(([type, dirKey]) => {
    const configured = typed(cal[`${type}_dir`]);
    return cal[`${type}_enabled`] || configured === "" ? [] : [{
      key: dirKey, configured, status: "unused", blocking: false,
      message: `set but not used: ${configured} (calibration.use_${type} is off)`,
    }];
  });
}

/**
 * Has the backend look at `payload` and shows what speaks against it, before anything is started. Resolves to whether to
 * start. `ask` shows a question, `refuse` the reason of a no.
 */
export async function mayStartRawStack(payload, cal, { check, ask, refuse }) {
  const told = await check(payload);
  const issues = [...(told?.path_issues || []), ...heldBackFolders(cal)];
  const lines = (list) => list.map(({ key, message }) => `${key}: ${message}`).join("\n");
  const blocking = issues.filter((issue) => issue.blocking);
  if (blocking.length > 0) {
    refuse(lines(blocking));
    return false;
  }
  return issues.length === 0 || ask(lines(issues));
}
