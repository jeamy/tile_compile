// What a paired phone reads when it may not do something.
import test from "node:test";
import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";

globalThis.window = { location: { protocol: "http:", host: "192.168.1.5:8080", hostname: "192.168.1.5", port: "8080", pathname: "/ui/" } };
const { accessMessage, api } = await import("../js/api/client.js");
const answer = (code, details = {}) => ({ error: { code, message: "raw text", details } });

test("each refusal is told in words", async () => {
  const cases = [answer("ACCESS_LEVEL", { needed: "operate" }), answer("ACCESS_LEVEL", { needed: "local" }), answer("ACCESS_KI"), answer("PROGRAM_PATH_LOCAL_ONLY"), answer("ACCESS_REQUIRED")];
  const told = cases.map(accessMessage);
  assert.equal(new Set(told).size, cases.length);
  for (const text of told) assert.ok(text.length > 20 && !text.includes("raw"));
  for (const other of [null, {}, answer("RUN_ACTIVE"), { error: true, code: "X" }, { error: "text" }]) assert.equal(accessMessage(other), "");
  for (const locale of ["de", "en"]) {
    const texts = JSON.parse(await readFile(new URL(`../i18n/${locale}.json`, import.meta.url), "utf8"));
    for (const key of ["operate", "local", "ki", "program", "required"]) assert.ok(texts[`ui.error.access_${key}`], `${locale} ${key}`);
  }
});

test("the pages get it as the message of the error", async () => {
  globalThis.fetch = async () => new Response(JSON.stringify(answer("ACCESS_LEVEL", { needed: "local" })), { status: 403 });
  await assert.rejects(api.post("/api/runs/x/delete", {}), (error) => {
    assert.equal(error.status, 403);
    assert.equal(error.message, accessMessage(error.payload));
    assert.equal(error.payload.error.message, error.message);
    assert.equal(error.payload.error.code, "ACCESS_LEVEL");
    return true;
  });
  globalThis.fetch = async () => new Response(JSON.stringify(answer("RUN_ACTIVE")), { status: 409 });
  await assert.rejects(api.get("/api/runs"), { message: "raw text" });
});
