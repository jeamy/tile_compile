// Free text of the Live Editor (plan M5): with a KI that is on and a usable model it goes
// to /ws/ki with `bereich: live_editor` and the session, and the viewer reloads image and undo
// state afterwards; otherwise it goes to the text parser route. No backend, no provider.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE_PATH || "playwright");
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const G = "g_" + "7".repeat(32);
const BILD_A = "QUFBQQ==", BILD_B = "QkJCQg==";
const fragen = [];           // `frage` messages on /ws/ki
const posts = [];            // bodies posted to the text parser route
let bild = BILD_A, schritte = 0;
let gespraechDa = true;
const einstellungen = {
  modus: "schreiben", modus_wirksam: "schreiben",
  angebote: [{ kennung: "anthropic", name: "Anthropic", key_noetig: true }],
  wahl: { angebot: "anthropic", modell: "claude-sonnet-5-5" },
  keys: { anthropic: { zustand: "gespeichert" } },
};
const zustand = () => ({ can_undo: schritte > 0, can_redo: false, next_undo: schritte > 0 ? "stretch" : null, next_redo: null });

const FIXTURE = `<!doctype html><html lang="de"><head>${["tokens", "base", "layout", "components"].map(x => `<link rel="stylesheet" href="/ui/css/${x}.css">`).join("")}</head>
<body><div id="toast-container"></div>
<script type="module">
import { loadLocale } from '/ui/js/i18n/i18n.js';
import { createLiveImageViewer } from '/ui/js/components/live-image-viewer.js';
await loadLocale('de');
window.__viewer = createLiveImageViewer('run1', '', () => {});
await window.__viewer.open();
window.__bereit = true;
</script></body></html>`;

const browser = await chromium.launch({ headless: true, ...(process.env.PLAYWRIGHT_CHROMIUM ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM } : {}) });
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const errors = []; page.on("pageerror", e => errors.push(e.message));
  await page.routeWebSocket(/\/ws\/ki$/, ws => {
    ws.onMessage(roh => {
      const n = JSON.parse(roh);
      if (n.typ !== "frage") return;
      fragen.push(n);
      // The model calls the tool; the tool changes the session behind the viewer's back.
      bild = BILD_B; schritte += 1;
      for (const m of [
        { typ: "gespraech", gespraech_id: G, quelle: "modell" },
        { typ: "werkzeug_aufruf", aufruf_id: "t1", werkzeug: "tc_live_editor", kurz: { operation: "setzen" } },
        { typ: "werkzeug_ergebnis", aufruf_id: "t1", ok: true },
        { typ: "text", text: "Ich habe das Bild gestreckt." },
        { typ: "fertig", grund: "ende" },
      ]) ws.send(JSON.stringify(m));
    });
    ws.send(JSON.stringify({ typ: "bereit", modus: "schreiben", angebot: "anthropic", modell: "claude-sonnet-5-5", nutzbar: true }));
  });
  const liste = [];      // steps the state route reports
  const bezuege = [];    // bodies of POST /api/ki/bezug
  await page.route("**/*", async route => {
    const req = route.request(); const url = new URL(req.url()); const p = url.pathname;
    const json = (body, status = 200) => route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
    if (p === "/fixture") return route.fulfill({ contentType: "text/html", body: FIXTURE });
    if (p.startsWith("/ui/")) {
      const file = path.join(root, p.slice(4));
      return route.fulfill({ contentType: file.endsWith(".js") ? "text/javascript" : file.endsWith(".json") ? "application/json" : "text/css", body: await fs.readFile(file) });
    }
    if (p.startsWith("/i18n/")) return route.fulfill({ contentType: "application/json", body: await fs.readFile(path.join(root, p)) });
    if (p === "/api/ki/einstellungen") return json(einstellungen);
    if (p === `/api/ki/gespraeche/${G}`) {
      return gespraechDa
        ? json({ gespraech_id: G, titel: "Nebel", nachrichten: [
          { rolle: "person", quelle: "lokal", teile: [{ typ: "text", text: "Mach den Nebel heller" }] },
          { rolle: "modell", quelle: "modell", teile: [{ typ: "text", text: "Gespeicherte Antwort des Modells." }] }], karten: [] })
        : json({ error: { code: "GESPRAECH_UNBEKANNT", message: "Dieses Gespräch gibt es nicht." } }, 404);
    }
    if (p === "/api/ki/bezug" && req.method() === "POST") {
      bezuege.push(req.postDataJSON());
      return json({ bezug_id: `b_${"4".repeat(32)}_${"0".repeat(15)}1`, gespraech_id: "g_" + "4".repeat(32), form: req.postDataJSON().form,
        aufgeloest: { art: "live_schritt", sitzung: "s1", index: 1, schritt: 2, schritte: 2, ist_letzter: true, operation: "contrast", werte: { type: "contrast", params: { amount: 0.1 } } } });
    }
    if (p === "/api/pi/live-image-chat/close") return json({ ok: true });
    if (p === "/api/pi/live-image-chat/create") return json({ session_id: "s1", run_id: "run1", resumed: false, image_base64: bild, image_width: 4, image_height: 4, ...zustand() });
    if (p === "/api/pi/live-image-chat/presets") return json({ presets: [] });
    if (p === "/api/pi/live-image-chat/state") {
      assert.equal(url.searchParams.get("session_id"), "s1");
      // Without image=1 the editor reads its list of steps.
      if (url.searchParams.get("image") !== "1") return json({ session_id: "s1", operation_count: liste.length, operations: liste, ...zustand() });
      return json({ session_id: "s1", operation_count: schritte, operations: [], image_base64: bild, ...zustand() });
    }
    if (p === "/api/pi/live-image-chat" && req.method() === "POST") {
      posts.push(req.postDataJSON());
      return json({ mode: "local_fallback", summary: "Lokal verstanden.", operations: [], image_base64: bild, ...zustand() });
    }
    throw new Error(`Unexpected request ${req.method()} ${p}`);
  });
  const src = () => page.getAttribute(".live-image-viewer img", "src");
  const frage = async text => {
    await page.fill(".live-image-viewer__input", text);
    await page.press(".live-image-viewer__input", "Enter");
  };

  await page.goto("https://ki.test/fixture");
  await page.waitForFunction(() => window.__bereit === true);
  await page.waitForFunction(b => document.querySelector(".live-image-viewer img")?.src.endsWith(b), BILD_A);

  // The KI may write and has a model: the question goes to /ws/ki for this session.
  await frage("Mach den Nebel heller");
  await page.waitForSelector(".live-image-viewer__chat-history .tc-ki-antwort[data-fertig]");
  assert.equal(fragen.length, 1);
  assert.equal(fragen[0].bereich, "live_editor");
  assert.equal(fragen[0].sitzung, "s1");
  assert.equal(fragen[0].gespraech_id, "");
  assert.equal(fragen[0].text, "Mach den Nebel heller");
  assert.equal(posts.length, 0);
  assert.match(await page.textContent(".live-image-viewer__chat-history"), /Ich habe das Bild gestreckt\./);
  assert.equal(await page.locator(".live-image-viewer__chat-history .tc-ki-aufruf").count(), 1);
  // Image and undo state come from the session afterwards.
  await page.waitForFunction(b => document.querySelector(".live-image-viewer img")?.src.endsWith(b), BILD_B);
  assert.equal((await src()).endsWith(BILD_B), true);

  // The second question continues the same conversation.
  await frage("Noch etwas mehr");
  await page.waitForFunction(() => document.querySelectorAll(".live-image-viewer__chat-history .tc-ki-antwort[data-fertig]").length === 2);
  assert.equal(fragen[1].gespraech_id, G);
  assert.equal(fragen[1].sitzung, "s1");

  // A KI that may only read still gets the question; the backend then offers no tool and the
  // model proposes in text (the mock answers as before).
  einstellungen.modus_wirksam = "lesen";
  await frage("Was würdest du tun?");
  await page.waitForFunction(() => document.querySelectorAll(".live-image-viewer__chat-history .tc-ki-antwort[data-fertig]").length === 3);
  assert.equal(fragen.length, 3);
  assert.equal(fragen[2].bereich, "live_editor");
  assert.equal(posts.length, 0);

  // Without a usable offering, and with the KI off, the text parser reads the text.
  for (const aendern of [() => { einstellungen.modus_wirksam = "schreiben"; einstellungen.keys.anthropic.zustand = "fehlt"; },
    () => { einstellungen.modus_wirksam = "aus"; einstellungen.keys.anthropic.zustand = "gespeichert"; }]) {
    aendern();
    const vorher = posts.length;
    await frage("stretch");
    await page.waitForFunction(k => document.querySelectorAll(".live-image-viewer__chat-bubble--assistant").length >= k, vorher + 1);
    assert.equal(posts.length, vorher + 1);
    assert.equal(posts[vorher].session_id, "s1");
    assert.equal(posts[vorher].message, "stretch");
  }
  assert.equal(fragen.length, 3);

  // The conversation is remembered for the run: a reopened editor shows it again and continues it.
  einstellungen.modus_wirksam = "schreiben";
  assert.equal(await page.evaluate(() => JSON.parse(localStorage.getItem("gui3.live-editor-ki"))["run1"]), G);
  await page.evaluate(async () => {
    await window.__viewer.doClose();
    const m = await import('/ui/js/components/live-image-viewer.js');
    window.__viewer = m.createLiveImageViewer('run1', '', () => {});
    await window.__viewer.open();
  });
  await page.waitForFunction(() => /Gespeicherte Antwort des Modells\./.test(document.querySelector(".live-image-viewer__chat-history")?.textContent || ""));
  await frage("Und weiter?");
  for (let i = 0; i < 200 && fragen.length < 4; i += 1) await page.waitForTimeout(50);
  await page.waitForFunction(() => !document.querySelector(".live-image-viewer__input")?.disabled);
  await page.waitForTimeout(300);
  assert.equal(fragen[3].gespraech_id, G);

  // The applied steps are listed; each is a place for the pointing tool, which works above the editor.
  liste.push({ type: "brightness", params: { midtones: 0.1 } }, { type: "contrast", params: { amount: 0.1 } });
  await page.evaluate(async () => {
    await window.__viewer.doClose();
    const m = await import('/ui/js/components/live-image-viewer.js');
    window.__viewer = m.createLiveImageViewer('run1', '', () => {});
    await window.__viewer.open();
  });
  await page.waitForFunction(() => document.querySelectorAll(".live-image-viewer__step:not(.live-image-viewer__command)").length === 2);
  assert.deepEqual(await page.$$eval(".live-image-viewer__step:not(.live-image-viewer__command)", els => els.map(e => e.dataset.bezug)), ["live:s1:0", "live:s1:1"]);
  assert.match(await page.textContent(".live-image-viewer__steps summary"), /Schritte \(2\)/);
  await page.click(".live-image-viewer__btn--zeigen");
  assert.equal(await page.evaluate(() => document.body.classList.contains("tc-zeigen-an")), true, "the button in the editor switches the tool on");
  await page.click('.live-image-viewer__step[data-bezug="live:s1:1"]');
  await page.waitForSelector(".tc-ki-lokal [data-schnellfrage]");
  assert.equal(bezuege.at(-1).form, "live:s1:1");
  assert.equal(await page.textContent(".tc-ki-lokal .tc-ki-chip"), "Live-Editor-Schritt 2");
  assert.equal(await page.locator(".tc-ki-lokal [data-lokal-chat]").count(), 0, "the conversation stays in this window");
  assert.equal(await page.evaluate(() => {
    const r = document.querySelector(".tc-ki-lokal").getBoundingClientRect();
    return Boolean(document.elementFromPoint(r.left + 20, r.top + 20)?.closest(".tc-ki-lokal"));
  }), true, "the window lies above the editor");
  await page.click(".tc-ki-lokal [data-lokal-zu]");

  // A command and the image can be pointed at as well, also without any step.
  const zeigeAn = async () => {
    if (!(await page.evaluate(() => document.body.classList.contains("tc-zeigen-an")))) await page.click(".live-image-viewer__btn--zeigen");
  };
  await zeigeAn();
  await page.evaluate(() => { document.querySelector(".live-image-viewer__commands").open = true; });
  const befehl = page.locator(".live-image-viewer__command").first();
  assert.equal(await befehl.getAttribute("data-bezug"), "live:s1:befehl");
  await befehl.click();
  await page.waitForSelector(".tc-ki-lokal [data-schnellfrage]");
  assert.equal(bezuege.at(-1).form, "live:s1:befehl");
  assert.ok(bezuege.at(-1).auswahl && bezuege.at(-1).auswahl.length > 3, "the command's name and help go along");
  assert.equal(await page.textContent(".tc-ki-lokal .tc-ki-chip"), "Live-Editor-Befehl");
  assert.equal(await page.textContent(".tc-ki-lokal [data-schnellfrage]"), "Was macht dieser Befehl?");
  await page.click(".tc-ki-lokal [data-lokal-zu]");
  await zeigeAn();
  assert.equal(await page.getAttribute(".live-image-viewer__image-wrap", "data-bezug"), "live:s1:bild");
  await page.click(".live-image-viewer__image-wrap", { position: { x: 30, y: 30 } });
  await page.waitForFunction(() => document.querySelector(".tc-ki-lokal .tc-ki-chip")?.textContent === "Live-Editor-Bild");
  assert.equal(bezuege.at(-1).form, "live:s1:bild");
  await page.click(".tc-ki-lokal [data-lokal-zu]");
  liste.length = 0;

  // A conversation that no longer exists is forgotten.
  gespraechDa = false;
  await page.evaluate(async () => {
    await window.__viewer.doClose();
    const m = await import('/ui/js/components/live-image-viewer.js');
    window.__viewer = m.createLiveImageViewer('run1', '', () => {});
    await window.__viewer.open();
  });
  await page.waitForFunction(() => !(JSON.parse(localStorage.getItem("gui3.live-editor-ki") || "{}").run1));

  assert.deepEqual(errors, []);
  console.log("live-editor-ki page: ok");
} finally {
  await browser.close();
}
