// node --test web_frontend_v3/tests/altbestand.test.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { raeumeAltbestand } from "../js/state/altbestand.js";

function fakeStorage(entries = {}) {
  const map = new Map(Object.entries(entries));
  return {
    map,
    getItem: (key) => (map.has(key) ? map.get(key) : null),
    setItem: (key, value) => { map.set(key, String(value)); },
    removeItem: (key) => { map.delete(key); },
  };
}

test("removes the entries of the removed stores", () => {
  const storage = fakeStorage({
    "gui3.ai-state": JSON.stringify({ aiFormData: { apiKey: "sk-secret" } }),
    "gui3.ai-config": "{}",
    "gui3.run-chat": "not json",
    "gui3.feature-flags": JSON.stringify({ aiEnabled: true }),
    "gui3.assistant-dock": "{}",
    "gui3.ki-chat": JSON.stringify({ offen: true }),
    "gui3.run-state": JSON.stringify({ currentRunId: "r1" }),
    "other.key": "x",
  });
  const changed = raeumeAltbestand(storage);
  assert.deepEqual(changed, ["gui3.ai-state", "gui3.ai-config", "gui3.run-chat", "gui3.feature-flags", "gui3.assistant-dock"]);
  assert.deepEqual([...storage.map.keys()].sort(), ["gui3.ki-chat", "gui3.run-state", "other.key"]);
  assert.ok(![...storage.map.values()].some(value => value.includes("sk-secret")), "the plaintext key is gone");
});

test("deletes the old fields inside kept stores and keeps the rest", () => {
  const storage = fakeStorage({
    "gui3.ui-state": JSON.stringify({
      locale: "en", theme: "light", paramView: "jev", jevObjectClass: "galaxy", jevLockedPathsText: "a.b",
      jevProposalIds: ["p1"], activeSubTab: { tools: "ai-settings", processing: "parameter" }, selectedCategory: "bge",
    }),
    "gui3.config-state": JSON.stringify({
      draftYaml: "data: OSC", dirty: true, jevAppliedProposalId: "p1", jevSavedProposalId: "p2", loadedConfigSha256: "abc",
    }),
  });
  assert.deepEqual(raeumeAltbestand(storage), ["gui3.ui-state", "gui3.config-state"]);
  assert.deepEqual(JSON.parse(storage.map.get("gui3.ui-state")), {
    locale: "en", theme: "light", activeSubTab: { processing: "parameter" }, selectedCategory: "bge",
  });
  assert.deepEqual(JSON.parse(storage.map.get("gui3.config-state")), { draftYaml: "data: OSC", dirty: true });
});

test("keeps another tools sub-tab and writes nothing when nothing is old", () => {
  const ui = JSON.stringify({ locale: "de", activeSubTab: { tools: "ki-mcp" } });
  const storage = fakeStorage({ "gui3.ui-state": ui, "gui3.config-state": JSON.stringify({ dirty: false }) });
  let writes = 0;
  const setItem = storage.setItem;
  storage.setItem = (...args) => { writes += 1; setItem(...args); };
  assert.deepEqual(raeumeAltbestand(storage), []);
  assert.equal(writes, 0);
  assert.equal(storage.map.get("gui3.ui-state"), ui);
});

test("a second run changes nothing", () => {
  const storage = fakeStorage({
    "gui3.ai-state": "{}",
    "gui3.ui-state": JSON.stringify({ paramView: "ai", activeSubTab: { tools: "ai-settings" } }),
  });
  assert.equal(raeumeAltbestand(storage).length, 2);
  assert.deepEqual(raeumeAltbestand(storage), []);
  assert.deepEqual(JSON.parse(storage.map.get("gui3.ui-state")), { activeSubTab: {} });
});

test("tolerates broken JSON and entries that are not objects", () => {
  const storage = fakeStorage({
    "gui3.ui-state": "{broken",
    "gui3.config-state": JSON.stringify(["jevSavedProposalId"]),
    "gui3.ai-state": "{also broken",
  });
  assert.deepEqual(raeumeAltbestand(storage), ["gui3.ai-state"]);
  assert.equal(storage.map.get("gui3.ui-state"), "{broken");
  assert.equal(storage.map.get("gui3.config-state"), JSON.stringify(["jevSavedProposalId"]));

  const odd = fakeStorage({ "gui3.ui-state": JSON.stringify({ paramView: "ai", activeSubTab: "ai-settings" }) });
  assert.deepEqual(raeumeAltbestand(odd), ["gui3.ui-state"]);
  assert.deepEqual(JSON.parse(odd.map.get("gui3.ui-state")), { activeSubTab: "ai-settings" });
});

test("tolerates a missing storage and one that throws", () => {
  assert.deepEqual(raeumeAltbestand(undefined), []);
  assert.deepEqual(raeumeAltbestand(null), []);
  const blocked = {
    getItem: () => { throw new Error("SecurityError"); },
    setItem: () => { throw new Error("SecurityError"); },
    removeItem: () => { throw new Error("SecurityError"); },
  };
  assert.deepEqual(raeumeAltbestand(blocked), []);

  // Reading works, writing does not (quota, private mode): the call still returns.
  const readOnly = fakeStorage({ "gui3.ai-state": "{}", "gui3.ui-state": JSON.stringify({ paramView: "ai" }) });
  readOnly.setItem = () => { throw new Error("QuotaExceededError"); };
  readOnly.removeItem = () => { throw new Error("SecurityError"); };
  assert.deepEqual(raeumeAltbestand(readOnly), []);
});
