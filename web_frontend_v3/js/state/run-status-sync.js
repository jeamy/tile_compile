// js/state/run-status-sync.js – how the run monitor follows the backend's run
// status. Pure decisions, no DOM and no network, so they can be tested alone.
//
// The backend is the authority on whether a run is active. Its status comes
// from the run's event log, overlaid with the state of the latest run job
// (`run`, `resume`, `run_queue`): a resume job is marked running before
// `POST /api/runs/<id>/resume` returns, so from then on `/status` and the
// WebSocket `run_status` say `running` until that job ends, and a terminal
// status after that point means the resume is over.
//
// The runner's in-place resume (`resume-reconstruction`) does not write
// `resume_start` / `resume_end`; it writes the phase events, `downstream_end`
// and a `run_end` carrying `resume_from` and `status: "final_image_ready"`.
// A resume therefore must not wait for `resume_end` to finish.

const TERMINAL = new Set(["completed", "failed", "stopped", "cancelled", "error", "aborted", "unknown"]);
const ACTIVE = new Set(["running", "pending"]);
const FAILED = new Set(["failed", "error", "aborted", "cancelled", "stopped"]);

export function normalizeRunStatus(status) {
  return String(status || "").trim().toLowerCase();
}

export function isTerminalRunStatus(status) {
  return TERMINAL.has(normalizeRunStatus(status));
}

export function isActiveRunStatus(status) {
  return ACTIVE.has(normalizeRunStatus(status));
}

export function isResuming(local) {
  return Boolean(local?.resumePending || local?.resumeActive);
}

export function sameRunIdentity(a, b, aDir = "", bDir = "") {
  if (!a || !b || a !== b) return false;
  if (!aDir || !bDir) return true;
  return aDir === bDir;
}

/// Patch for the run state that ends a local resume marker.
export const CLEARED_RESUME = Object.freeze({ resumePending: false, resumeActive: false, resumeFromPhase: "" });

/// Decides what a backend status (REST `/status`, `/app/state` or a WebSocket
/// `run_status`) does to the local run state.
///
/// `requestSeq` is the sequence number of the request that produced the
/// status, `resumeEpoch` the last sequence number issued before the resume
/// request returned. A terminal answer to a request sent before that point
/// describes the run before the resume and is ignored; every later answer is
/// authoritative. WebSocket snapshots come from a socket opened after the
/// resume returned, so they omit `requestSeq` and are always authoritative.
///
/// Returns { action: "ignore" } or { action: "apply", status, running,
/// terminal, clearResume, wasResuming }.
export function reconcileBackendStatus(local, backendStatus, { requestSeq = Infinity, resumeEpoch = 0 } = {}) {
  const status = normalizeRunStatus(backendStatus);
  if (!status) return { action: "ignore", reason: "empty" };
  const resuming = isResuming(local);
  const terminal = isTerminalRunStatus(status);
  if (resuming && terminal && requestSeq <= resumeEpoch) {
    return { action: "ignore", reason: "issued_before_resume" };
  }
  const running = isActiveRunStatus(status);
  return {
    action: "apply",
    status,
    running,
    terminal,
    clearResume: resuming && !running,
    wasResuming: resuming,
  };
}

/// The status a `run_end` event stands for. Its own `status` is the runner's
/// outcome word (`final_image_ready`, ...), not a run status; the backend's
/// `/status` is asked afterwards for the authoritative value.
export function runEndStatus(event) {
  const payload = event?.payload || event || {};
  const success = event?.success ?? payload.success;
  const raw = normalizeRunStatus(event?.status || payload.status);
  if (FAILED.has(raw)) return raw;
  return success === false ? "failed" : "completed";
}

/// Decides what a run-stream event does to a local resume marker.
/// Returns { settle: bool, status?: string, refresh: bool }.
///  - `resume_end`: the resume ended (older runners); handled by the caller.
///  - `run_end`: the resumed runner finished; the WebSocket cursor of a resume
///    starts at the resume boundary, so a `run_end` it delivers belongs to
///    this resume. The backend is asked for the final status.
///  - `run_status`: see reconcileBackendStatus.
export function reconcileRunEvent(local, event) {
  const type = event?.type || "";
  const payload = event?.payload || event || {};
  if (type === "run_end") {
    return { settle: isResuming(local), status: runEndStatus(event), refresh: true };
  }
  if (type === "run_status") {
    const decision = reconcileBackendStatus(local, event?.state || payload.status || event?.status);
    if (decision.action !== "apply") return { settle: false, refresh: false };
    return { settle: decision.clearResume, status: decision.status, running: decision.running, refresh: false };
  }
  return { settle: false, refresh: false };
}

/// Which run the monitor shows after a page load, and whether it is active.
/// `backendCurrent` is `/api/app/state` → `run.current`; `stored` the run
/// state persisted in localStorage. The backend decides: a stored `running`
/// or resume marker never makes a run active on its own.
export function restoreRunDecision(backendCurrent, stored = {}) {
  if (backendCurrent?.run_id) {
    const status = normalizeRunStatus(backendCurrent.status) || "unknown";
    const runDir = backendCurrent.run_dir || (stored.currentRunId === backendCurrent.run_id ? stored.currentRunDir || "" : "");
    const running = isActiveRunStatus(status);
    const sameRun = sameRunIdentity(stored.currentRunId, backendCurrent.run_id, stored.currentRunDir || "", runDir || "");
    return {
      runId: backendCurrent.run_id,
      runDir,
      status,
      running,
      keepResume: sameRun && running && isResuming(stored),
      source: "backend",
    };
  }
  if (stored?.currentRunId) {
    // No current run on the backend (e.g. it restarted): show the stored run,
    // but its status stays unknown until the backend's `/status` answers.
    return {
      runId: stored.currentRunId,
      runDir: stored.currentRunDir || "",
      status: "unknown",
      running: false,
      keepResume: false,
      source: "stored",
    };
  }
  return null;
}
