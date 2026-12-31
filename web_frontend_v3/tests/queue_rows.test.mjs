// The queue editor's rows. No DOM.
import test from "node:test";
import assert from "node:assert/strict";

import { raisedQueue, updateRow } from "../js/utils/queue-rows.js";

test("every keystroke of a field reaches its row, also after the first", () => {
  const row = { pattern: "", enabled: true };
  const rows = [row, { pattern: "x" }];
  for (const pattern of ["*", "*_", "*_L", "*_L_*"]) updateRow(rows, row, { pattern });
  updateRow(rows, row, { flats_dir: "/flats/L" });
  assert.deepEqual(rows, [{ pattern: "*_L_*", enabled: true, flats_dir: "/flats/L" }, { pattern: "x" }]);
  assert.equal(rows.indexOf(row), 0, "the row's remove button still finds it");
});

test("rows stored before are switched on once; what is switched off later stays off", () => {
  const old = { queueItems: [{ filter: "L", enabled: false }, { filter: "R", enabled: true, run_id: "x" }] };
  const raised = raisedQueue(old);
  assert.deepEqual(raised, {
    queueItems: [{ filter: "L", enabled: true }, { filter: "R", enabled: true, run_id: "x" }],
    queueVersion: 2,
  });
  assert.equal(raisedQueue({ ...raised, queueItems: [{ filter: "L", enabled: false }] }), null);
  assert.deepEqual(raisedQueue({}), { queueItems: [], queueVersion: 2 });
});
