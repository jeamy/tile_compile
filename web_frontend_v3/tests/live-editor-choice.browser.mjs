// The Live Editor when an earlier working copy is not of the run's present result, and when another editor has gone on
// with the run: it asks, sends what was chosen, and never goes on by itself. No backend.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE_PATH || "playwright");
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const FIXTURE = `<!doctype html><html lang="de"><head><meta name="viewport" content="width=device-width">${["tokens", "base", "layout", "components"].map(x => `<link rel="stylesheet" href="/ui/css/${x}.css">`).join("")}</head>
<body><script type="module">
import { loadLocale } from '/ui/js/i18n/i18n.js';
import { createLiveImageViewer } from '/ui/js/components/live-image-viewer.js';
await loadLocale('de');
window.__viewer = createLiveImageViewer('run1', '/runs/run1', () => {});
await window.__viewer.open();
window.__bereit = true;
</script></body></html>`;
const refusal = {
  error: true, code: "LIVE_EDIT_CHOICE_REQUIRED", message: "made up",
  details: { reason: "source_changed", operations: [{ type: "invert", params: {} }], steps_complete: true, can_rebuild: true,
    can_keep: true, failed_step: null, copy_modified: 1, choice_token: "t1" },
};
const STATE = { can_undo: true, can_redo: false, next_undo: { type: "invert" }, next_redo: null, image_base64: "QUFBQQ==" };

const browser = await chromium.launch({ headless: true, ...(process.env.PLAYWRIGHT_CHROMIUM ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM } : {}) });
try {
  for (const viewport of [{ width: 1280, height: 900 }, { width: 390, height: 844 }]) {
    const page = await browser.newPage({ viewport });
    const errors = []; page.on("pageerror", e => errors.push(e.message));
    const creates = [], closes = [], deletes = [];
    let copies = [
      { file: "outputs/live_edit.fits.1.old", bytes: 174e6, modified: 1893456000, in_use: false },
      { file: "outputs/live_edit.fits.2.old", bytes: 174e6, modified: 1893459600, in_use: true },
    ];
    await page.route("**/*", async route => {
      const req = route.request(); const p = new URL(req.url()).pathname;
      const json = (body, status = 200) => route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
      if (p === "/fixture") return route.fulfill({ contentType: "text/html", body: FIXTURE });
      if (p.startsWith("/ui/")) {
        const type = p.endsWith(".js") ? "text/javascript" : p.endsWith(".json") ? "application/json" : "text/css";
        return route.fulfill({ contentType: type, body: await fs.readFile(path.join(root, p.slice(4))) });
      }
      if (p.startsWith("/i18n/")) return route.fulfill({ contentType: "application/json", body: await fs.readFile(path.join(root, p)) });
      const call = p.replace("/api/pi/live-image-chat", "");
      if (call === "/create") {
        const body = req.postDataJSON();
        creates.push(body);
        return body.choice || creates.length > 2 ? json({ session_id: `s${creates.length}`, old_copies: copies, kept_copy: body.choice === "keep", ...STATE }) : json(refusal, 409);
      }
      if (call === "/old-copies/delete") { deletes.push(req.postDataJSON()); copies = copies.slice(1); return json({ ok: true, old_copies: copies }); }
      if (call === "/undo") return json({ error: true, code: "LIVE_SESSION_OUTDATED", message: "made up" }, 409);
      if (call === "/close") { closes.push(req.postDataJSON()); return json({ ok: true, outdated: true }); }
      if (call === "/presets") return json({ items: [] });
      return json({ operations: [], ...STATE });
    });
    await page.goto("https://live.test/fixture");
    await page.waitForFunction(() => window.__bereit === true);
    const choice = page.locator(".live-image-viewer__choice");
    assert.match(await choice.innerText(), /seit der Bearbeitung neu berechnet.*Gespeicherte Schritte: 1\./s);
    assert.deepEqual(await choice.locator("button").evaluateAll(all => all.map(one => one.dataset.choice)), ["rebuild", "keep", "fresh"]);
    assert.equal(creates.length, 1, "nothing is chosen by itself");
    const box = await choice.boundingBox();
    assert.ok(box.x >= 0 && box.x + box.width <= viewport.width, "it fits");
    if (process.env.SHOTS) await page.screenshot({ path: path.join(process.env.SHOTS, `live-choice-${viewport.width}.png`) });
    await choice.locator("[data-choice=keep]").click();
    await page.waitForFunction(() => document.querySelector(".live-image-viewer__choice").hidden);
    assert.deepEqual(creates[1], { run_id: "run1", run_dir: "/runs/run1", choice: "keep", choice_token: "t1" });
    await page.waitForFunction(() => document.querySelector(".live-image-viewer__chat-history").innerText.includes("früheren Ergebnis des Laufs"));

    // Earlier pictures: told with their size, one deleted after a question, none that is in use.
    const old = page.locator(".live-image-viewer__old-copies");
    assert.match(await old.locator("summary").innerText(), /frühere Bilder: 2 \(348 MB\)/);
    await old.locator("summary").click();
    assert.equal(await old.locator("[data-delete-copy]").count(), 1);
    await old.locator("[data-delete-copy]").click();
    assert.deepEqual(deletes, []);
    if (process.env.SHOTS) await page.screenshot({ path: path.join(process.env.SHOTS, `live-old-${viewport.width}.png`) });
    await page.locator("[data-dialog-ok]").click();
    await page.waitForFunction(() => document.querySelector(".live-image-viewer__old-copies summary").textContent.includes(": 1 ("));
    assert.deepEqual(deletes, [{ run_id: "run1", run_dir: "/runs/run1", file: "outputs/live_edit.fits.1.old" }]);

    // An undo that comes too late is not taken for an empty list of steps.
    await page.locator(".live-image-viewer__btn--undo").click();
    await page.waitForFunction(() => document.querySelector(".live-image-viewer__expired").innerText.includes("Ein anderer Editor hat diesen Lauf geändert"));
    assert.deepEqual(closes, [{ session_id: "s2" }]);
    await page.locator(".live-image-viewer__btn--reopen").click();
    await page.waitForFunction(() => document.querySelector(".live-image-viewer__expired").style.display === "none");
    assert.equal(creates[2].choice, undefined, "opened again as at first");
    assert.deepEqual(errors, []);
    await page.close();
  }
  console.log("ok");
} finally {
  await browser.close();
}
