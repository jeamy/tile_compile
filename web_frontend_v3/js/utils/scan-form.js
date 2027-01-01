// js/utils/scan-form.js – Was die Seite "Input & Scan" beim Scan und beim Start mitschickt

export const SCAN_FORM_DEFAULTS = {
  input_dir: "", runs_dir: "", run_name: "", object_name: "", color_mode: "OSC",
  frames_min: 1, run_max_frames: 0, with_checksums: false,
};

const whole = (value, least) => Math.max(least, Math.trunc(Number(value)) || least);

/** The scan's body: what /api/scan reads, and nothing else. */
export function scanPayload(form, inputDir) {
  return {
    input_dir: inputDir,
    object_name: form.object_name || "",
    frames_min: whole(form.frames_min, 1),
    with_checksums: Boolean(form.with_checksums),
  };
}

/** How many frames a run takes at most, as /api/runs/start reads it; nothing for all of them. */
export function runFrameLimit(form) {
  const most = whole(form.run_max_frames, 0);
  return most > 0 ? { max_frames: most } : {};
}
