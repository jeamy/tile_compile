// Regression test for "after a successful resume the run monitor stays at
// `running — <phase>` and Resume / Run starten stay disabled, even after a
// reload" (2026-12-19). No DOM, no network.
//
// Recorded on run 20261219_205317_bea87a5c (m42_web): three resumes (jobs
// job_3 HYPERMETRIC_STRETCH 4 s, job_4 BGE 52 s, job_5 BGE 46 s), all `ok`.
// The runner's `resume-reconstruction` writes no `resume_start`/`resume_end`;
// it ends with `downstream_end` and a `run_end` carrying `resume_from` and
// `status: "final_image_ready"`. The monitor only left its resume marker on
// `resume_end`, and while the marker was set it dropped the terminal
// `/status`, the terminal WebSocket `run_status` and the `run_end`.
import test from "node:test";
import assert from "node:assert/strict";

const {
  reconcileBackendStatus, reconcileRunEvent, restoreRunDecision, runEndStatus,
  isTerminalRunStatus, isActiveRunStatus, CLEARED_RESUME,
} = await import("../js/state/run-status-sync.js");

const RUN_ID = "20261219_205317_bea87a5c";
const RUN_DIR = "/media/tc_500/tc_ssd_2026-12-16/m42_web/20261219_205317_bea87a5c";

// logs/run_events.jsonl lines 654-667 (payloads trimmed): the end of the
// previous run_end is line 653; job_3 resumed with cursor 653, job_4 with 657.
const JOB3_EVENTS = [
  { phase: 17, phase_name: "HYPERMETRIC_STRETCH", run_id: RUN_ID, ts: "2026-12-19T21:04:05.506Z", type: "phase_start" },
  { phase: 17, phase_name: "HYPERMETRIC_STRETCH", run_id: RUN_ID, status: "ok", ts: "2026-12-19T21:04:08.714Z", type: "phase_end" },
  { run_id: RUN_ID, status: "ok", success: true, ts: "2026-12-19T21:04:08.714Z", type: "downstream_end" },
  { execution_scope: "forward_drizzle_m1_m3", resume_from: "HYPERMETRIC_STRETCH", run_id: RUN_ID, status: "final_image_ready", success: true, ts: "2026-12-19T21:04:09.667Z", type: "run_end" },
];
const JOB4_EVENTS = [
  { phase: 14, phase_name: "ASTROMETRY", run_id: RUN_ID, ts: "2026-12-19T21:09:00.796Z", type: "phase_start" },
  { phase: 14, phase_name: "ASTROMETRY", run_id: RUN_ID, status: "ok", ts: "2026-12-19T21:09:01.808Z", type: "phase_end" },
  { phase: 15, phase_name: "BGE", run_id: RUN_ID, ts: "2026-12-19T21:09:14.663Z", type: "phase_start" },
  { phase: 15, phase_name: "BGE", run_id: RUN_ID, status: "skipped", success: false, ts: "2026-12-19T21:09:32.152Z", type: "phase_end" },
  { phase: 16, phase_name: "PCC", run_id: RUN_ID, ts: "2026-12-19T21:09:32.153Z", type: "phase_start" },
  { phase: 16, phase_name: "PCC", run_id: RUN_ID, status: "ok", ts: "2026-12-19T21:09:48.456Z", type: "phase_end" },
  { phase: 17, phase_name: "HYPERMETRIC_STRETCH", run_id: RUN_ID, ts: "2026-12-19T21:09:48.457Z", type: "phase_start" },
  { phase: 17, phase_name: "HYPERMETRIC_STRETCH", run_id: RUN_ID, status: "ok", ts: "2026-12-19T21:09:51.069Z", type: "phase_end" },
  { run_id: RUN_ID, status: "ok", success: true, ts: "2026-12-19T21:09:51.069Z", type: "downstream_end" },
  { execution_scope: "forward_drizzle_m1_m3", resume_from: "BGE", run_id: RUN_ID, status: "final_image_ready", success: true, ts: "2026-12-19T21:09:52.080Z", type: "run_end" },
];

// GET /api/runs/<id>/status (phases/events dropped) during and after job_5.
const STATUS_RUNNING = { run_id: RUN_ID, run_dir: RUN_DIR, status: "running", current_phase: "PCC", progress: 0.8 };
const STATUS_COMPLETED = {
  run_id: RUN_ID, run_dir: RUN_DIR, status: "completed", current_phase: null, progress: 1.0,
  resume_attempt: { state: "ok", exit_code: 0, started_at: "2026-12-19T21:10:23Z", ended_at: "2026-12-19T21:11:09Z" },
};
// GET /api/app/state -> run.current after job_5 (note: no run_dir).
const APP_CURRENT_COMPLETED = { run_id: RUN_ID, status: "completed", current_phase: null, progress: 1.0 };
// WebSocket run_status snapshots of the resume socket.
const WS_STATUS_RUNNING = { type: "run_status", run_id: RUN_ID, state: "running", phase: "PCC", payload: { status: "running", current_phase: "PCC" } };
const WS_STATUS_COMPLETED = { type: "run_status", run_id: RUN_ID, state: "completed", phase: null, payload: { status: "completed", current_phase: null } };
// gui3.run-state in localStorage right after "Fortsetzen" from BGE.
const STORED_AFTER_RESUME = {
  currentRunId: RUN_ID, currentRunDir: RUN_DIR, status: "running",
  resumePending: true, resumeActive: false, resumeFromPhase: "BGE",
};

// The run monitor's wiring of these decisions (run-monitor.js: resumeRun,
// refreshRunStatus, handleWsMessage, startPolling), without the DOM.
function createMonitor(stored = {}) {
  const m = {
    state: { currentRunId: null, currentRunDir: null, status: null, resumePending: false, resumeActive: false, resumeFromPhase: "", ...stored },
    seq: 0, epoch: 0, polling: false, socket: false, buttonsRunning: false, infoStatus: "—", refreshes: 0,
  };
  const settle = () => { m.buttonsRunning = false; m.polling = false; m.socket = false; };
  m.resumeRequested = (phase) => {
    m.epoch = m.seq;
    Object.assign(m.state, { resumePending: true, resumeFromPhase: phase, status: "running" });
    m.buttonsRunning = true; m.polling = true; m.socket = true;
    m.infoStatus = `running — ${phase}`;
  };
  m.sendStatusRequest = () => ++m.seq;
  m.statusAnswer = (requestSeq, body) => {
    const d = reconcileBackendStatus(m.state, body.status, { requestSeq, resumeEpoch: m.epoch });
    if (d.action === "ignore") return d;
    if (d.clearResume) Object.assign(m.state, CLEARED_RESUME);
    m.state.status = d.status;
    m.infoStatus = body.status;
    m.buttonsRunning = d.running;
    if (d.wasResuming && d.clearResume) settle();
    return d;
  };
  m.refresh = (body) => { m.refreshes++; return m.statusAnswer(m.sendStatusRequest(), body); };
  m.wsEvent = (ev) => {
    const resuming = () => m.state.resumePending || m.state.resumeActive;
    if (ev.type === "run_status") {
      const sync = reconcileRunEvent(m.state, ev);
      if (sync.settle) Object.assign(m.state, CLEARED_RESUME);
      if (!resuming() || ev.state === "running") {
        m.state.status = ev.state;
        m.buttonsRunning = ev.state === "running";
        m.infoStatus = ev.state === "running" && ev.phase ? `running — ${ev.phase}` : ev.state;
      }
      if (sync.settle) settle();
      return;
    }
    if (ev.type === "run_end") {
      const r = reconcileRunEvent(m.state, ev);
      if (r.settle) Object.assign(m.state, CLEARED_RESUME);
      if (resuming()) return;
      m.state.status = r.status; m.infoStatus = r.status;
      settle();
      m.refresh(STATUS_COMPLETED);
    }
  };
  m.pollTick = (body) => {
    m.refresh(body);
    if (m.state.resumePending || m.state.resumeActive) return;
    if (isTerminalRunStatus(m.state.status)) settle();
  };
  return m;
}

function assertSettledCompleted(m) {
  assert.equal(m.state.resumePending, false, "resume marker cleared");
  assert.equal(m.state.resumeActive, false);
  assert.equal(m.state.resumeFromPhase, "");
  assert.equal(m.state.status, "completed");
  assert.equal(m.infoStatus, "completed");
  assert.equal(m.buttonsRunning, false, "Run starten / Resume enabled");
  assert.equal(m.polling, false);
  assert.equal(m.socket, false);
}

test("the recorded resume ends with run_end, never resume_end", () => {
  for (const ev of [...JOB3_EVENTS, ...JOB4_EVENTS]) {
    assert.notEqual(ev.type, "resume_start");
    assert.notEqual(ev.type, "resume_end");
  }
  assert.equal(runEndStatus(JOB4_EVENTS.at(-1)), "completed", "final_image_ready is not a run status");
  assert.equal(runEndStatus({ type: "run_end", status: "final_image_ready", success: false }), "failed");
  assert.equal(runEndStatus({ type: "run_end", status: "aborted" }), "aborted");
});

test("(a) resume over the WebSocket: the recorded sequence ends completed with the buttons enabled", () => {
  const m = createMonitor({ currentRunId: RUN_ID, currentRunDir: RUN_DIR, status: "completed" });
  m.resumeRequested("BGE");
  m.refresh(STATUS_RUNNING);              // refreshRunStatus right after the 202
  assert.equal(m.state.resumePending, true, "a running answer keeps the marker");
  assert.equal(m.buttonsRunning, true);
  m.wsEvent(WS_STATUS_RUNNING);
  for (const ev of JOB4_EVENTS) m.wsEvent(ev);
  assertSettledCompleted(m);
  assert.ok(m.refreshes >= 2, "run_end asks the backend for the final status");
});

test("(a') the terminal run_status snapshot alone also ends the resume", () => {
  const m = createMonitor({ currentRunId: RUN_ID, currentRunDir: RUN_DIR, status: "completed" });
  m.resumeRequested("BGE");
  m.wsEvent(WS_STATUS_RUNNING);
  m.wsEvent(WS_STATUS_COMPLETED);
  assertSettledCompleted(m);
});

test("(b) a 4 s resume (job_3): the first poll already sees completed and never saw running", () => {
  const m = createMonitor({ currentRunId: RUN_ID, currentRunDir: RUN_DIR, status: "completed" });
  m.resumeRequested("HYPERMETRIC_STRETCH");
  assert.equal(m.infoStatus, "running — HYPERMETRIC_STRETCH");
  m.pollTick(STATUS_COMPLETED);
  assertSettledCompleted(m);
});

test("(c) reload with the stored resume marker while the backend reports completed", () => {
  const decision = restoreRunDecision(APP_CURRENT_COMPLETED, STORED_AFTER_RESUME);
  assert.equal(decision.runId, RUN_ID);
  assert.equal(decision.runDir, RUN_DIR, "app/state has no run_dir: the stored one of the same run is kept");
  assert.equal(decision.status, "completed");
  assert.equal(decision.running, false);
  assert.equal(decision.keepResume, false);

  // Reload during the resume: the marker survives only while the backend
  // says running, and the next terminal poll ends it.
  const during = restoreRunDecision({ ...APP_CURRENT_COMPLETED, status: "running" }, STORED_AFTER_RESUME);
  assert.equal(during.running, true);
  assert.equal(during.keepResume, true);
  const m = createMonitor(STORED_AFTER_RESUME);
  m.buttonsRunning = true; m.polling = true; m.socket = true; m.infoStatus = "running — PCC";
  m.pollTick(STATUS_RUNNING);
  assert.equal(m.buttonsRunning, true);
  m.pollTick(STATUS_COMPLETED);
  assertSettledCompleted(m);
});

test("(d) a terminal answer to a request sent before the resume returned is ignored", () => {
  const m = createMonitor({ currentRunId: RUN_ID, currentRunDir: RUN_DIR, status: "completed" });
  const early = m.sendStatusRequest();     // a poll in flight when "Fortsetzen" is pressed
  m.resumeRequested("BGE");
  const ignored = m.statusAnswer(early, STATUS_COMPLETED);
  assert.equal(ignored.action, "ignore");
  assert.equal(m.state.resumePending, true);
  assert.equal(m.buttonsRunning, true);
  // The same answer to a later request ends the resume.
  m.statusAnswer(m.sendStatusRequest(), STATUS_COMPLETED);
  assertSettledCompleted(m);
});

test("(e) no backend current run: a stored running status does not count as running", () => {
  const decision = restoreRunDecision({}, STORED_AFTER_RESUME);
  assert.equal(decision.runId, RUN_ID);
  assert.equal(decision.status, "unknown");
  assert.equal(decision.running, false);
  assert.equal(decision.keepResume, false);
  assert.equal(restoreRunDecision(null, {}), null);
  // Another run is current on the backend: the stored marker does not carry over.
  const other = restoreRunDecision({ run_id: "other_run", status: "running", run_dir: "/x/other_run" }, STORED_AFTER_RESUME);
  assert.equal(other.keepResume, false);
  assert.equal(other.runDir, "/x/other_run");
});

test("status helpers", () => {
  assert.equal(isActiveRunStatus("RUNNING"), true);
  assert.equal(isActiveRunStatus("pending"), true);
  assert.equal(isTerminalRunStatus("completed"), true);
  assert.equal(isTerminalRunStatus("final_image_ready"), false);
  assert.deepEqual(reconcileBackendStatus({}, ""), { action: "ignore", reason: "empty" });
  const plain = reconcileBackendStatus({ status: "running" }, "completed");
  assert.equal(plain.clearResume, false);
  assert.equal(plain.running, false);
});

test("the wiring before the fix reproduces the bug on the recorded sequence", () => {
  // run-monitor.js before the fix: refreshRunStatus returned early on any
  // non-running status while resuming, run_status snapshots were accepted
  // only when running, and every other event was dropped while resuming;
  // only resume_end cleared the marker.
  const s = { ...STORED_AFTER_RESUME };
  let info = "running — BGE";
  let buttonsRunning = true;
  const resuming = () => s.resumePending || s.resumeActive;
  const refresh = (body) => { if (resuming() && body.status !== "running") return; s.status = body.status; info = body.status; };
  const ws = (ev) => {
    if (ev.type === "run_status" && (!resuming() || ev.state === "running")) { s.status = ev.state; buttonsRunning = ev.state === "running"; }
    if (ev.type === "resume_end") Object.assign(s, CLEARED_RESUME);
    if (resuming()) return;
    if (ev.type === "run_end") { s.status = ev.status; buttonsRunning = false; }
  };
  refresh(STATUS_RUNNING);
  ws(WS_STATUS_RUNNING);
  for (const ev of JOB4_EVENTS) ws(ev);
  ws(WS_STATUS_COMPLETED);
  refresh(STATUS_COMPLETED);
  assert.equal(s.resumePending, true, "the marker was never cleared");
  assert.equal(buttonsRunning, true, "Resume / Run starten stayed disabled");
  assert.equal(info, "running", "the status stayed at running");
});
