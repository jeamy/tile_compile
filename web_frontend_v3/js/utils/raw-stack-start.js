// js/utils/raw-stack-start.js – Was die Raw-Stack-Seite dem Runner schickt, und was vor dem Start zu sagen ist

/** The runner's `rejection.method`: outliers clipped, replaced by the clip bound, or the median of all. */
export const REJECTION_METHODS = ["sigma", "winsor", "median"];
export const RAW_STACK_DEFAULTS = {
  input_dir: "", lights_pattern: "*", runs_dir: "", run_name: "",
  rejection_method: "sigma", sigma_low: 3.0, sigma_high: 3.0,
};

const TYPES = [["bias", "bias_dir"], ["dark", "darks_dir"], ["flat", "flats_dir"]];
const typed = (value) => String(value ?? "").trim();

/** The calibration panel's values as the preprocessing config names them, unused ones too: the runner tells of those. */
function calibrationOf(cal) {
  const dirs = {};
  const calibration = {};
  for (const [type, dirKey] of TYPES) {
    calibration[`use_${type}`] = Boolean(cal[`${type}_enabled`]);
    calibration[`${type}_use_master`] = Boolean(cal[`${type}_use_master`]);
    calibration[`${type}_master`] = typed(cal[`${type}_master`]);
    dirs[dirKey] = typed(cal[`${type}_dir`]);
  }
  return { ...dirs, calibration };
}

/** The start's body. Every setting of the page stands in it under the name the runner reads. */
export function rawStackPayload(stack, cal = {}) {
  const runsDir = typed(stack.runs_dir);
  return {
    lights_dir: typed(stack.input_dir),
    lights_pattern: typed(stack.lights_pattern) || RAW_STACK_DEFAULTS.lights_pattern,
    run_name: typed(stack.run_name),
    // Without one the backend takes its own.
    ...(runsDir === "" ? {} : { runs_dir: runsDir }),
    rejection: { method: stack.rejection_method, low: Number(stack.sigma_low), high: Number(stack.sigma_high) },
    ...calibrationOf(cal),
  };
}

/** The settings the runner would refuse, by their names on the page. */
export function rawStackProblems({ rejection_method, sigma_low, sigma_high }) {
  const isSigma = (value) => typed(value) !== "" && Number.isFinite(Number(value)) && Number(value) > 0;
  return [
    ...(REJECTION_METHODS.includes(rejection_method) ? [] : ["rejection_method"]),
    ...(isSigma(sigma_low) ? [] : ["sigma_low"]),
    ...(isSigma(sigma_high) ? [] : ["sigma_high"]),
  ];
}

/**
 * Has the backend look at `payload` and shows what speaks against it, before anything is started. Resolves to whether to
 * start. `ask` shows a question, `refuse` the reason of a no.
 */
export async function mayStartRawStack(payload, { check, ask, refuse }) {
  const issues = (await check(payload))?.path_issues || [];
  const lines = (list) => list.map(({ key, message }) => `${key}: ${message}`).join("\n");
  const blocking = issues.filter((issue) => issue.blocking);
  if (blocking.length > 0) {
    refuse(lines(blocking));
    return false;
  }
  return issues.length === 0 || ask(lines(issues));
}
