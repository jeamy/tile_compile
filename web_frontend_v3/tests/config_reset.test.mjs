// Reset on the parameter page: what is saved afterwards is the default config, not the answer it came in.
// No DOM, no network.
import test from "node:test";
import assert from "node:assert/strict";

globalThis.window = { location: { protocol: "http:", host: "localhost:8080", hostname: "localhost", port: "8080" } };
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
const { api } = await import("../js/api/client.js");
const { getConfigState, resetToDefaults, saveConfig, setConfigState } = await import("../js/state/config-state.js");

const ANSWER = {
  ok: true,
  config: { data: { color_mode: "OSC" }, pcc: { k_max: 2.5 } },
  yaml: "data:\n  color_mode: OSC\npcc:\n  k_max: 2.5\n",
};

test("the defaults are taken out of the answer, and saved as they are", async () => {
  let sent;
  api.get = async () => structuredClone(ANSWER);
  api.post = async (_path, body) => { sent = body; return { saved: true }; };
  setConfigState({ draft: { pcc: { k_max: 9 } }, draftYaml: "pcc:\n  k_max: 9\n" });
  await resetToDefaults();
  const { config, draft, dirty } = getConfigState();
  assert.deepEqual([config, draft], [ANSWER.config, ANSWER.config]);
  assert.equal(dirty, true, "not saved yet: the file isn't read over it when the page is opened again");
  await saveConfig();
  assert.deepEqual(sent, { yaml: ANSWER.yaml });
  assert.equal(getConfigState().dirty, false);
});

test("an answer without a config changes nothing", async () => {
  const before = getConfigState();
  for (const answer of [null, {}, { ok: false, error: "x" }, { config: "text" }, { config: {} }]) {
    api.get = async () => answer;
    await assert.rejects(resetToDefaults());
  }
  assert.deepEqual(getConfigState(), before);
});
