// What a phone reads when something is done at the computer only.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

globalThis.window = { location: { protocol: "http:", host: "192.168.1.5:8080", hostname: "192.168.1.5", port: "8080", pathname: "/ui/" } };
const { ownMachineMessage, api } = await import("../js/api/client.js");
const answer = (code, details = {}) => ({ error: { code, message: "raw text", details } });

test("it is told in words", async () => {
  const plain = ownMachineMessage(answer("OWN_MACHINE_ONLY")), program = ownMachineMessage(answer("OWN_MACHINE_ONLY", { field: "astap_bin" }));
  assert.ok(plain.includes("127.0.0.1") && program.includes("127.0.0.1") && plain !== program);
  for (const other of [null, {}, answer("RUN_ACTIVE"), { error: true, code: "X" }, { error: "text" }]) assert.equal(ownMachineMessage(other), "");
  for (const locale of ["de", "en"]) {
    const texts = JSON.parse(await readFile(new URL(`../i18n/${locale}.json`, import.meta.url), "utf8"));
    assert.ok(texts["ui.error.own_machine"] && texts["ui.error.own_machine_program"], locale);
  }
});

test("the pages get it as the message of the error", async () => {
  globalThis.fetch = async () => new Response(JSON.stringify(answer("OWN_MACHINE_ONLY")), { status: 403 });
  await assert.rejects(api.post("/api/fs/grant-root", {}), (error) => {
    assert.equal(error.status, 403);
    assert.equal(error.message, ownMachineMessage(error.payload));
    assert.equal(error.payload.error.message, error.message);
    return true;
  });
  globalThis.fetch = async () => new Response(JSON.stringify(answer("RUN_ACTIVE")), { status: 409 });
  await assert.rejects(api.get("/api/runs"), { message: "raw text" });
});
