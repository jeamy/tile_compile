// Where the page sends its calls: to the backend that serves it, on any port and name.
import test from "node:test";
import assert from "node:assert/strict";

let n = 0;
async function urls(href) {
  const { protocol, host, hostname, port, pathname } = new URL(href);
  globalThis.window = { location: { protocol, host, hostname, port, pathname } };
  const { api } = await import(`../js/api/client.js?${n++}`);
  return [api.httpUrl("/api/runs"), api.wsUrl("/api/ws/system")];
}

test("the page of the backend stays on its own origin", async () => {
  for (const host of ["127.0.0.1:8080", "localhost:8080", "localhost:18123", "192.168.1.5:9000"]) {
    const [http, ws] = await urls(`http://${host}/v3/`);
    assert.equal(new URL(http, `http://${host}/v3/`).href, `http://${host}/api/runs`);
    assert.equal(ws, `ws://${host}/api/ws/system`);
  }
  const [, ws] = await urls("https://nas.example/v3/index.html");
  assert.equal(ws, "wss://nas.example/api/ws/system");
});

test("a dev server of its own asks the backend on 8080", async () => {
  const [http, ws] = await urls("http://localhost:5173/index.html");
  assert.equal(http, "http://localhost:8080/api/runs");
  assert.equal(ws, "ws://localhost:8080/api/ws/system");
});
