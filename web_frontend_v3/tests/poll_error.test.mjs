// Which words of a failed job a page shows. No DOM, no network.
import test from "node:test";
import assert from "node:assert/strict";

globalThis.window = { location: { protocol: "http:", host: "localhost:8080", hostname: "localhost", port: "8080" } };
globalThis.localStorage = { getItem: () => null, setItem() {}, removeItem() {} };
const { api } = await import("../js/api/client.js");
const { pollJob } = await import("../js/utils/poll.js");

const failed = { state: "error", error: "Too few stars for the fit", data: { stderr: "[PCC] Measuring 3 catalog stars" } };
api.get = async () => failed;

test("a job whose log goes to stderr is told by its own error", async () => {
  await assert.rejects(pollJob("1", { intervalMs: 1, errorFirst: true }), { message: failed.error });
});

test("others are told by their output as before", async () => {
  await assert.rejects(pollJob("1", { intervalMs: 1 }), { message: failed.data.stderr });
});

test("the PCC page asks for the job's own error", async () => {
  const { readFile } = await import("node:fs/promises");
  const page = await readFile(new URL("../js/pages/pcc.js", import.meta.url), "utf8");
  assert.match(page, /pollJob\(jobId, \{[^}]*errorFirst: true[^}]*errorLabel: "PCC"/);
});
