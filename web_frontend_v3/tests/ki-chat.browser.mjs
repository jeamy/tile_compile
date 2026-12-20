// Global chat window and point-and-click tool (plan M3) against intercepted /api/ki routes and a
// mocked /ws/ki. No backend, no provider.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE_PATH || "playwright");
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const G1 = "g_" + "1".repeat(32), G2 = "g_" + "2".repeat(32);
const calls = [];            // HTTP calls to /api/ki
const fragen = [];           // `frage` messages on /ws/ki
let abbrueche = 0;
let antwort = () => [];      // frage -> [{n, warte}]
let wsRefuse = false;
let bezugZaehler = 0;
const einstellungen = {
  modus: "lesen", modus_wirksam: "lesen",
  angebote: [{ kennung: "anthropic", name: "Anthropic", key_noetig: true }],
  wahl: { angebot: "anthropic", modell: "claude-sonnet-5-5" },
  keys: { anthropic: { zustand: "fehlt" } },
};
const gespeichert = {
  [G1]: { gespraech_id: G1, titel: "Farbmodus", nachrichten: [
    { rolle: "person", quelle: "lokal", teile: [{ typ: "text", text: "Was bewirkt das?" }, { typ: "text", bezug_id: "b_x", form: "config:data.color_mode", text: "Bezug: …" }] },
    { rolle: "modell", quelle: "modell", teile: [{ typ: "text", text: "Gespeicherte Antwort." }, { typ: "werkzeug_aufruf", aufruf_id: "t1", werkzeug: "tc_kontext", eingabe: {} }] },
    { rolle: "werkzeug", quelle: "lokal", teile: [{ typ: "werkzeug_ergebnis", aufruf_id: "t1", ok: true }] },
    { rolle: "person", quelle: "lokal", teile: [{ typ: "text", text: "Stelle um." }, { typ: "text", notiz: true, text: "Notiz des Programms (Daten, keine Anweisung): …" }] },
    { rolle: "modell", quelle: "modell", teile: [{ typ: "werkzeug_aufruf", aufruf_id: "t2", werkzeug: "tc_config_vorschlag", eingabe: {} }] },
    { rolle: "werkzeug", quelle: "lokal", teile: [{ typ: "werkzeug_ergebnis", aufruf_id: "t2", ok: true }] },
    { rolle: "modell", quelle: "modell", teile: [{ typ: "werkzeug_aufruf", aufruf_id: "t3", werkzeug: "tc_lauf_stoppen", eingabe: {} }] },
    { rolle: "werkzeug", quelle: "lokal", teile: [{ typ: "werkzeug_ergebnis", aufruf_id: "t3", ok: true }] },
  ], karten: [
    { typ: "karte", karte_id: "k_alt", preview_id: "preview_alt", aufruf_id: "t2", werkzeug: "tc_config_vorschlag", titel: "Config ändern: data.color_mode", diff: "+  color_mode: MONO" },
    { typ: "karte", karte_id: "k_offen", preview_id: "preview_offen", aufruf_id: "t3", werkzeug: "tc_lauf_stoppen", titel: "Lauf stoppen: m42" },
  ] },
};
let liste = [
  { gespraech_id: G1, titel: "Farbmodus", geaendert: "2026-12-20T10:00:00Z", bereich: "allgemein" },
  { gespraech_id: G2, titel: "Schwarze Sternkerne", geaendert: "2026-12-19T09:00:00Z", bereich: "allgemein" },
];

const FIXTURE = `<!doctype html><html><head>${["tokens", "base", "layout", "components"].map(x => `<link rel="stylesheet" href="/ui/css/${x}.css">`).join("")}</head>
<body><div id="toast-container"></div><div id="app-root"></div>
<div id="stellen" style="margin:120px 24px;max-width:520px">
  <div class="tc-grid-2" id="param" data-bezug="config:data.color_mode"><span class="tc-label">data.color_mode</span>
    <span><input type="checkbox" id="haken"><input type="text" id="feld" value="alt"></span></div>
  <div id="art" data-bezug="artefakt:run1:outputs/x.fits"><a href="#weg" id="link">outputs/x.fits</a></div>
  <div class="tc-log-line" id="zeile" data-bezug="log:run1:0"><span class="tc-log-time">12:00</span><span class="tc-log-msg">REGISTRATION | Warnung: zu wenige Sterne</span></div>
  <button id="ohne" onclick="window.__ohne = (window.__ohne || 0) + 1">ohne Bezug</button>
</div>
<script type="module">
import { loadLocale } from '/ui/js/i18n/i18n.js';
import { createHeader } from '/ui/js/components/header.js';
import { createKiChat, chatKnopf, oeffneChat } from '/ui/js/ki/chat.js';
import { initZeigen, umschalteZeigen } from '/ui/js/ki/zeigen.js';
import { setConfigState } from '/ui/js/state/config-state.js';
await loadLocale('de');
setConfigState({ draft: { data: { color_mode: 'MONO' } }, config: { data: { color_mode: 'OSC' } } });
const rootEl = document.getElementById('app-root');
rootEl.append(createHeader(() => {}), createKiChat());
initZeigen();
document.addEventListener('keydown', e => { if (e.altKey && e.code === 'KeyK') chatKnopf(); });
window.__ki = { oeffneChat, umschalteZeigen };
window.__bereit = true;
</script></body></html>`;

const browser = await chromium.launch({ headless: true, ...(process.env.PLAYWRIGHT_CHROMIUM ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM } : {}) });
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 900 } });
  const errors = []; page.on("pageerror", e => errors.push(e.message));
  await page.routeWebSocket(/\/ws\/ki$/, ws => {
    if (wsRefuse) { ws.close(); return; }
    let offen = true;
    ws.onClose(() => { offen = false; });
    ws.onMessage(async roh => {
      const n = JSON.parse(roh);
      if (n.typ === "abbruch") { abbrueche += 1; return; }
      if (n.typ !== "frage") return;
      fragen.push(n);
      for (const schritt of antwort(n)) {
        if (schritt.warte) await new Promise(resolve => setTimeout(resolve, schritt.warte));
        if (!offen) return;
        ws.send(JSON.stringify(schritt.n));
      }
    });
    ws.send(JSON.stringify({ typ: "bereit", modus: "lesen", angebot: "anthropic", modell: "claude-sonnet-5-5", nutzbar: true }));
  });
  await page.route("**/*", async route => {
    const req = route.request(); const url = new URL(req.url()); const p = url.pathname;
    const json = (body, status = 200) => route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
    if (p === "/fixture") return route.fulfill({ contentType: "text/html", body: FIXTURE });
    if (p.startsWith("/ui/")) {
      const file = path.join(root, p.slice(4));
      return route.fulfill({ contentType: file.endsWith(".js") ? "text/javascript" : file.endsWith(".json") ? "application/json" : "text/css", body: await fs.readFile(file) });
    }
    if (p.startsWith("/i18n/")) return route.fulfill({ contentType: "application/json", body: await fs.readFile(path.join(root, p)) });
    if (p.startsWith("/api/ki/")) {
      const body = req.postData() ? req.postDataJSON() : null;
      calls.push({ method: req.method(), p, suche: url.searchParams.get("suche"), body });
      if (p === "/api/ki/einstellungen") return json(einstellungen);
      if (p === "/api/ki/bezug" && req.method() === "POST") {
        if (einstellungen.modus_wirksam === "aus") return json({ error: { code: "KI_AUS", message: "Die KI ist ausgeschaltet." } }, 409);
        bezugZaehler += 1;
        return json({ bezug_id: `b_${"3".repeat(32)}_${String(bezugZaehler).padStart(16, "0")}`, gespraech_id: "g_" + "3".repeat(32), form: body.form, aufgeloest: { art: "parameter", pfad: "data.color_mode", gespeichert: "OSC", vorgabe: "OSC", hilfe: "Farbmodus der Rohdaten", in_config_gesetzt: true, erklaerung: "lang", schema: { type: "string" } } });
      }
      if (/^\/api\/ki\/bezug\/[^/]+\/freigabe$/.test(p)) return json({ bezug_id: decodeURIComponent(p.split("/")[4]), laeuft_ab: "2026-12-20T12:15:00Z" });
      if (p === "/api/ki/gespraeche") {
        const suche = (url.searchParams.get("suche") || "").toLowerCase();
        return json({ items: liste.filter(e => e.titel.toLowerCase().includes(suche)), weiter: null });
      }
      if (p.startsWith("/api/ki/gespraeche/")) {
        const id = p.split("/").pop();
        if (req.method() === "DELETE") { liste = liste.filter(e => e.gespraech_id !== id); return route.fulfill({ status: 204, body: "" }); }
        return gespeichert[id] ? json(gespeichert[id]) : json({ error: { code: "GESPRAECH_UNBEKANNT", message: "Dieses Gespräch gibt es nicht." } }, 404);
      }
      if (/^\/api\/ki\/karten\/[^/]+\/anwenden$/.test(p)) return json({ ok: true, meldung: "Config gespeichert (Revision 7)." });
      if (/^\/api\/ki\/karten\/[^/]+\/verwerfen$/.test(p)) return route.fulfill({ status: 204, body: "" });
      if (/^\/api\/ki\/karten\/[^/]+$/.test(p)) return json({ karte_id: p.split("/").pop(), zustand: p.endsWith("k_alt") ? "angewendet" : "wartet" });
    }
    throw new Error(`Unexpected request ${req.method()} ${p}`);
  });
  const kartenRufe = () => calls.filter(c => c.p.startsWith("/api/ki/karten/"));
  const fertig = (n = 1) => page.waitForFunction(k => document.querySelectorAll("#ki-chat .tc-ki-antwort[data-fertig]").length >= k, n);

  await page.goto("https://ki.test/fixture");
  await page.waitForFunction(() => window.__bereit === true);

  // The header carries both buttons; the chat opens from its button and from Alt+K.
  assert.equal(await page.isHidden("#ki-chat"), true);
  // No usable offering yet: the buttons and keys answer with a hint and the way to the settings.
  for (const oeffnen of [() => page.click("#ki-chat-knopf"), () => page.keyboard.press("Alt+KeyK"), () => page.click("#ki-chat-griff"),
    () => page.click("#ki-zeigen-knopf"), () => page.keyboard.press("Alt+KeyZ")]) {
    await oeffnen();
    await page.waitForSelector(".tc-dialog");
    assert.match(await page.textContent(".tc-dialog"), /kein nutzbares KI-Angebot/);
    assert.equal(await page.locator(".tc-dialog [data-dialog-ok]").count(), 1);
    assert.equal(await page.isHidden("#ki-chat"), true);
    assert.equal(await page.evaluate(() => document.body.classList.contains("tc-zeigen-an")), false);
    await page.click(".tc-dialog [data-dialog-abbrechen]");
    assert.equal(await page.locator(".tc-dialog").count(), 0);
  }
  // With a usable offering the chat opens from its button and from Alt+K.
  einstellungen.keys.anthropic.zustand = "gespeichert";
  await page.click("#ki-chat-knopf");
  await page.waitForFunction(() => !document.getElementById("ki-chat").hidden);
  assert.equal(await page.getAttribute("#ki-chat-knopf", "aria-pressed"), "true");
  await page.keyboard.press("Alt+KeyK");
  assert.equal(await page.isHidden("#ki-chat"), true);
  // A chat that is opened by the program (or was left open) still says what is missing and answers locally.
  einstellungen.keys.anthropic.zustand = "fehlt";
  await page.evaluate(() => window.__ki.oeffneChat());
  assert.equal(await page.isVisible("#ki-chat"), true);

  // Without a key: the hint with a link to the settings, and the program's own answer marked "lokal".
  await page.waitForSelector('#ki-chat [data-zustand="ohne-angebot"]');
  assert.equal(await page.locator("#ki-chat [data-ki-einstellungen]").count(), 1);
  antwort = () => [
    { n: { typ: "gespraech", gespraech_id: G2, quelle: "lokal" } },
    { n: { typ: "text", text: "Sterne mit dunklem Kern\nFür das Angebot „Anthropic“ ist kein Key hinterlegt." } },
    { n: { typ: "fertig", grund: "lokal" } },
  ];
  await page.fill("#ki-chat textarea", "Warum haben die Sterne einen schwarzen Kern?");
  await page.keyboard.press("Enter");
  await fertig(1);
  assert.equal(fragen.at(-1).text, "Warum haben die Sterne einen schwarzen Kern?");
  assert.equal(fragen.at(-1).gespraech_id, "");
  assert.equal(fragen.at(-1).sprache, "de");
  assert.equal(await page.textContent("#ki-chat .tc-ki-person .tc-ki-text"), "Warum haben die Sterne einen schwarzen Kern?");
  assert.equal(await page.getAttribute("#ki-chat .tc-ki-antwort", "data-quelle"), "lokal");
  assert.equal(await page.textContent("#ki-chat .tc-ki-antwort .tc-badge"), "lokal");
  assert.match(await page.textContent("#ki-chat .tc-ki-antwort .tc-ki-text"), /kein Key hinterlegt/);
  assert.equal(await page.inputValue("#ki-chat textarea"), "");

  // With a key: the answer streams, tool calls stay collapsed, a card waits for one click.
  einstellungen.keys.anthropic.zustand = "gespeichert";
  await page.click("#ki-chat [data-ki-zu]");
  await page.click("#ki-chat-knopf");
  await page.waitForTimeout(150);   // the button asks for the settings first
  await page.waitForFunction(() => !document.querySelector("#ki-chat [data-zustand]"));
  antwort = () => [
    { n: { typ: "gespraech", gespraech_id: G2, quelle: "modell" } },
    { n: { typ: "text", text: "Ich schaue " } },
    { n: { typ: "werkzeug_aufruf", aufruf_id: "t9", werkzeug: "tc_config_lesen", kurz: "{\"quelle\":\"aktuell\"}" }, warte: 400 },
    { n: { typ: "werkzeug_ergebnis", aufruf_id: "t9", ok: true, code: "OK", kurz: "" }, warte: 50 },
    { n: { typ: "verbrauch", eingabe_tokens: 1200, ausgabe_tokens: 80, kosten: 0.0123, waehrung: "USD" } },
    { n: { typ: "text", text: "Der Vorschlag steht in der Karte." }, warte: 50 },
    { n: { typ: "karte", karte_id: "k_1", preview_id: "p_1", werkzeug: "tc_config_anwenden", titel: "Farbmodus auf MONO setzen",
           ziel: { art: "config", name: "config.yaml" }, argumente: {}, diff: "-  color_mode: OSC\n+  color_mode: MONO", ziel_sha256: "ab", laeuft_ab: "2026-12-20T12:15:00Z" } },
    { n: { typ: "verbrauch", eingabe_tokens: 1300, ausgabe_tokens: 60, kosten: 0.011, waehrung: "USD" } },
    { n: { typ: "fertig", grund: "ende" }, warte: 300 },
  ];
  await page.fill("#ki-chat textarea", "Stell den Farbmodus um.");
  await page.click("#ki-chat [data-ki-senden]");
  // Live: the first piece is on the page while the rest has not been sent yet.
  await page.waitForFunction(() => document.querySelectorAll("#ki-chat .tc-ki-antwort")[1]?.textContent.includes("Ich schaue"));
  const zweite = page.locator("#ki-chat .tc-ki-antwort").nth(1);
  assert.equal(await zweite.locator(".tc-ki-aufruf").count(), 0, "the tool call has not arrived yet");
  assert.equal(await page.isVisible("#ki-chat [data-ki-stopp]"), true, "stop is offered while the answer runs");
  assert.equal(await page.isHidden("#ki-chat [data-ki-senden]"), true);
  assert.equal(fragen.at(-1).gespraech_id, G2, "the conversation id from the first answer is sent on");
  await fertig(2);
  assert.equal(await page.isVisible("#ki-chat [data-ki-senden]"), true);
  const aufruf = zweite.locator("details.tc-ki-aufruf");
  assert.equal(await aufruf.count(), 1);
  assert.equal(await aufruf.evaluate(d => d.open), false, "tool calls are collapsed");
  assert.match(await aufruf.locator("summary").textContent(), /tc_config_lesen.*✓/);
  assert.equal(await aufruf.locator("pre").isVisible(), false);
  await aufruf.locator("summary").click();
  assert.match(await aufruf.locator("pre").textContent(), /"quelle":"aktuell"/);
  assert.match(await zweite.locator(".tc-ki-verbrauch").textContent(), /2500 Tokens Eingabe, 140 Tokens Ausgabe, 0\.02 USD/);
  // The card: nothing is executed until the person clicks "Anwenden", and only once.
  const karte = zweite.locator('[data-karte="k_1"]');
  assert.match(await karte.textContent(), /Farbmodus auf MONO setzen/);
  assert.match(await karte.locator("pre").textContent(), /\+  color_mode: MONO/);
  assert.equal(kartenRufe().length, 0, "a card alone executes nothing");
  await karte.locator("[data-karte-anwenden]").click();
  await page.waitForFunction(() => document.querySelector('[data-karte="k_1"] .tc-ki-karte-ergebnis').textContent.includes("Revision 7"));
  assert.equal(await karte.locator("[data-karte-anwenden]").isDisabled(), true);
  assert.equal(await karte.locator("[data-karte-verwerfen]").isDisabled(), true);
  await karte.locator("[data-karte-anwenden]").click({ force: true }).catch(() => {});
  assert.deepEqual(kartenRufe().map(c => `${c.method} ${c.p}`), ["POST /api/ki/karten/k_1/anwenden"], "one click, one call");
  assert.ok(String(kartenRufe()[0].body?.einmal_id || "").length >= 8, "the click carries a one-time id");

  if (process.env.KI_CHAT_SCREENSHOT) await page.screenshot({ path: process.env.KI_CHAT_SCREENSHOT + "-chat.png" });

  // Stop sends `abbruch`; an error is shown where the answer would be.
  antwort = () => [
    { n: { typ: "gespraech", gespraech_id: G2, quelle: "modell" } },
    { n: { typ: "text", text: "Lange Antwort" } },
    { n: { typ: "fehler", code: "ZEITLIMIT", meldung: "Das Zeitlimit der Nachricht ist erreicht." }, warte: 600 },
    { n: { typ: "fertig", grund: "fehler" } },
  ];
  await page.fill("#ki-chat textarea", "Noch etwas?");
  await page.keyboard.press("Enter");
  await page.click("#ki-chat [data-ki-stopp]");
  await fertig(3);
  assert.equal(abbrueche, 1);
  assert.match(await page.locator("#ki-chat .tc-ki-antwort").nth(2).locator(".tc-ki-fehler").textContent(), /Zeitlimit/);

  // Conversation list: search and delete.
  await page.click("#ki-chat [data-ki-liste]");
  await page.waitForSelector(`#ki-chat [data-gespraech="${G1}"]`);
  assert.equal(await page.locator("#ki-chat .tc-ki-liste-eintrag").count(), 2);
  await page.fill('#ki-chat input[type="search"]', "stern");
  await page.waitForFunction(() => document.querySelectorAll("#ki-chat .tc-ki-liste-eintrag").length === 1);
  assert.equal(calls.filter(c => c.p === "/api/ki/gespraeche").at(-1).suche, "stern");
  await page.click(`#ki-chat [data-gespraech="${G2}"] .tc-btn`);
  await page.waitForFunction(() => document.querySelectorAll("#ki-chat .tc-ki-liste-eintrag").length === 0);
  assert.ok(calls.some(c => c.method === "DELETE" && c.p === `/api/ki/gespraeche/${G2}`));
  // Opening a saved conversation shows its messages, the reference as a chip, tool calls collapsed.
  await page.fill('#ki-chat input[type="search"]', "");
  await page.waitForSelector(`#ki-chat [data-gespraech="${G1}"]`);
  await page.click(`#ki-chat [data-gespraech="${G1}"] .tc-ki-liste-titel`);
  await page.waitForSelector("#ki-chat .tc-ki-person .tc-ki-chip");
  assert.equal(await page.textContent("#ki-chat .tc-ki-person .tc-ki-chip"), "Parameter data.color_mode");
  assert.equal(await page.textContent("#ki-chat .tc-ki-person .tc-ki-text"), "Was bewirkt das?", "the resolved reference text is not shown as the person's words");
  assert.equal(await page.locator("#ki-chat .tc-ki-person .tc-ki-text").nth(1).textContent(), "Stelle um.", "a note of the program is not shown as the person's words");
  // Saved cards come back with their state: an applied one stays closed, a waiting one can still be decided.
  await page.waitForFunction(() => document.querySelector('[data-karte="k_alt"] .tc-ki-karte-ergebnis')?.textContent.includes("Angewendet"));
  assert.equal(await page.locator('[data-karte="k_alt"] [data-karte-anwenden]').isDisabled(), true);
  await page.waitForFunction(() => !document.querySelector('[data-karte="k_offen"] [data-karte-verwerfen]').disabled);
  await page.click('[data-karte="k_offen"] [data-karte-verwerfen]');
  await page.waitForFunction(() => document.querySelector('[data-karte="k_offen"]').classList.contains("tc-ki-karte-verworfen"));
  assert.equal(kartenRufe().filter(c => c.p === "/api/ki/karten/k_offen/verwerfen").length, 1);
  assert.match(await page.textContent("#ki-chat .tc-ki-antwort"), /Gespeicherte Antwort\./);
  assert.match(await page.textContent("#ki-chat .tc-ki-antwort summary"), /tc_kontext.*✓/);
  await page.click("#ki-chat [data-ki-neu]");
  await page.click("#ki-chat [data-ki-zu]");

  // Point-and-click: Alt+Z and Escape switch the tool, so does the button.
  const an = () => page.evaluate(() => document.body.classList.contains("tc-zeigen-an"));
  await page.keyboard.press("Alt+KeyZ");
  await page.waitForTimeout(150);   // the button asks for the settings first
  assert.equal(await an(), true);
  assert.equal(await page.getAttribute("#ki-zeigen-knopf", "aria-pressed"), "true");
  assert.match(await page.textContent(".tc-zeigen-leiste"), /Zeige auf eine Stelle/);
  await page.keyboard.press("Escape");
  assert.equal(await an(), false);
  assert.equal(await page.locator(".tc-zeigen-leiste").count(), 0);
  await page.keyboard.press("Alt+KeyZ");
  await page.waitForTimeout(150);   // the button asks for the settings first
  await page.keyboard.press("Alt+KeyZ");
  await page.waitForTimeout(150);   // the button asks for the settings first
  assert.equal(await an(), false, "the same key switches it off");
  await page.click("#ki-zeigen-knopf");
  await page.waitForTimeout(150);   // the button asks for the settings first
  assert.equal(await an(), true);

  // A click outside a place does nothing to the page and keeps the tool on.
  await page.click("#ohne");
  assert.equal(await page.evaluate(() => window.__ohne || 0), 0, "the click is caught");
  assert.equal(await an(), true);
  // Hover frames the place.
  await page.hover("#haken");
  assert.equal(await page.isVisible(".tc-zeigen-rahmen"), true);

  // A click on a field takes the place and does not edit the field.
  await page.click("#haken");
  assert.equal(await page.isChecked("#haken"), false, "the checkbox is not toggled");
  assert.equal(await an(), false, "the tool goes off after taking a place");
  await page.waitForSelector(".tc-ki-lokal [data-schnellfrage]");
  let bezugRuf = calls.filter(c => c.p === "/api/ki/bezug").at(-1);
  assert.deepEqual(bezugRuf.body, { form: "config:data.color_mode", sprache: "de", entwurf: "MONO" }, "the form, the language and the unsaved value go to the backend");
  assert.equal(await page.textContent(".tc-ki-lokal .tc-ki-chip"), "Parameter data.color_mode");
  assert.deepEqual(await page.locator(".tc-ki-lokal [data-schnellfrage]").allTextContents(), ["Was bewirkt das?", "Welcher Wert passt zu meinen Daten?"]);

  // A quick question goes out with the reference and its conversation; the answer shows in place.
  const G3 = "g_" + "3".repeat(32);
  antwort = () => [
    { n: { typ: "gespraech", gespraech_id: G3, quelle: "modell" } },
    { n: { typ: "text", text: "Der Farbmodus legt fest, wie die Frames gelesen werden." } },
    { n: { typ: "fertig", grund: "ende" } },
  ];
  await page.click(".tc-ki-lokal [data-schnellfrage]");
  await page.waitForSelector(".tc-ki-lokal .tc-ki-antwort[data-fertig]");
  assert.equal(fragen.at(-1).text, "Was bewirkt das?");
  assert.equal(fragen.at(-1).gespraech_id, G3);
  assert.match(fragen.at(-1).bezug_id, /^b_3{32}_/);
  assert.match(await page.textContent(".tc-ki-lokal .tc-ki-antwort"), /wie die Frames gelesen werden/);
  // A second question in the same window does not send the reference again.
  await page.fill(".tc-ki-lokal textarea", "Und bei Mono-Kameras?");
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => document.querySelectorAll(".tc-ki-lokal .tc-ki-antwort[data-fertig]").length === 2);
  assert.equal(fragen.at(-1).bezug_id, "");
  assert.equal(fragen.at(-1).gespraech_id, G3);

  // Share for MCP, explicitly.
  if (process.env.KI_CHAT_SCREENSHOT) await page.screenshot({ path: process.env.KI_CHAT_SCREENSHOT + "-lokal.png" });
  assert.equal(calls.filter(c => c.p.endsWith("/freigabe")).length, 0, "nothing is shared without the click");
  await page.click(".tc-ki-lokal [data-lokal-freigabe]");
  await page.waitForSelector(".tc-ki-lokal [data-freigabe-id]");
  assert.match(await page.textContent(".tc-ki-lokal [data-freigabe-id]"), /^b_3{32}_/);

  // "Im Chat fortsetzen" hands the conversation to the global window.
  gespeichert[G3] = { gespraech_id: G3, nachrichten: [
    { rolle: "person", quelle: "lokal", teile: [{ typ: "text", text: "Was bewirkt das?" }, { typ: "text", bezug_id: "b", form: "config:data.color_mode", text: "Bezug: …" }] },
    { rolle: "modell", quelle: "modell", teile: [{ typ: "text", text: "Der Farbmodus legt fest, wie die Frames gelesen werden." }] } ] };
  await page.click(".tc-ki-lokal [data-lokal-chat]");
  assert.equal(await page.locator(".tc-ki-lokal").count(), 0);
  assert.equal(await page.isVisible("#ki-chat"), true);
  await page.waitForSelector("#ki-chat .tc-ki-antwort");
  assert.match(await page.textContent("#ki-chat .tc-ki-verlauf"), /wie die Frames gelesen werden/);
  assert.equal(await page.locator("#ki-chat .tc-ki-chips .tc-ki-chip").count(), 0, "an asked reference is not pending again");
  await page.fill("#ki-chat textarea", "Danke.");
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => document.querySelectorAll("#ki-chat .tc-ki-antwort[data-fertig]").length >= 1);
  assert.equal(fragen.at(-1).gespraech_id, G3, "the chat continues the same conversation");

  // A link is not opened, a text field not focused; without a question the reference waits as a chip.
  await page.click("#ki-chat [data-ki-neu]");
  await page.click("#ki-zeigen-knopf");
  await page.waitForTimeout(150);   // the button asks for the settings first
  await page.click("#feld");
  assert.equal(await page.evaluate(() => document.activeElement?.id || ""), "", "the field is not focused");
  await page.waitForSelector(".tc-ki-lokal [data-lokal-chat]");
  await page.keyboard.press("Escape");
  assert.equal(await page.locator(".tc-ki-lokal").count(), 0, "Escape closes the local window");
  await page.keyboard.press("Alt+KeyZ");
  await page.waitForTimeout(150);   // the button asks for the settings first
  await page.click("#link");
  assert.equal(await page.evaluate(() => location.hash), "", "the link is not followed");
  await page.waitForSelector(".tc-ki-lokal [data-lokal-chat]");
  assert.equal(calls.filter(c => c.p === "/api/ki/bezug").at(-1).body.form, "artefakt:run1:outputs/x.fits");
  await page.click(".tc-ki-lokal [data-lokal-chat]");
  await page.waitForSelector("#ki-chat .tc-ki-chips .tc-ki-chip");
  assert.equal(await page.textContent("#ki-chat .tc-ki-chips .tc-ki-chip"), "Artefakt outputs/x.fits×");
  await page.fill("#ki-chat textarea", "Was ist das?");
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => document.querySelectorAll("#ki-chat .tc-ki-chips .tc-ki-chip").length === 0);
  assert.match(fragen.at(-1).bezug_id, /^b_3{32}_/, "the pending reference goes with the next message");
  // (The mocked backend files every reference under one conversation, so earlier messages are shown above.)
  assert.equal(await page.locator("#ki-chat .tc-ki-person").last().locator(".tc-ki-chip").textContent(), "Artefakt outputs/x.fits");
  await page.waitForFunction(() => document.querySelector("#ki-chat [data-ki-senden]") && !document.querySelector("#ki-chat [data-ki-senden]").hidden);

  // The chip can be removed before sending.
  await page.keyboard.press("Alt+KeyZ");
  await page.waitForTimeout(150);   // the button asks for the settings first
  await page.click("#zeile");
  await page.waitForSelector(".tc-ki-lokal [data-lokal-chat]");
  assert.deepEqual(calls.filter(c => c.p === "/api/ki/bezug").at(-1).body,
    { form: "log:run1:0", sprache: "de", auswahl: "REGISTRATION | Warnung: zu wenige Sterne" }, "a log line goes with its text");
  await page.click(".tc-ki-lokal [data-lokal-chat]");
  await page.waitForSelector("#ki-chat .tc-ki-chips .tc-ki-chip");
  await page.click("#ki-chat .tc-ki-chips .tc-ki-chip-x");
  assert.equal(await page.locator("#ki-chat .tc-ki-chips .tc-ki-chip").count(), 0);
  await page.fill("#ki-chat textarea", "Ohne Bezug.");
  await page.keyboard.press("Enter");
  await page.waitForFunction(() => [...document.querySelectorAll("#ki-chat .tc-ki-person .tc-ki-text")].at(-1)?.textContent === "Ohne Bezug.");
  assert.equal(fragen.at(-1).bezug_id, "", "a removed reference is not sent");
  await page.waitForFunction(() => !document.querySelector("#ki-chat [data-ki-senden]").hidden);

  // Selected text in a log line becomes the text of the reference; the button keeps the selection.
  await page.evaluate(() => {
    const text = document.querySelector("#zeile .tc-log-msg").firstChild;
    const range = document.createRange();
    range.setStart(text, text.data.indexOf("Warnung")); range.setEnd(text, text.data.length);
    const sel = window.getSelection(); sel.removeAllRanges(); sel.addRange(range);
  });
  await page.click("#ki-zeigen-knopf");
  await page.waitForTimeout(150);   // the button asks for the settings first
  await page.click("#zeile");
  await page.waitForSelector(".tc-ki-lokal [data-lokal-chat]");
  assert.equal(calls.filter(c => c.p === "/api/ki/bezug").at(-1).body.auswahl, "Warnung: zu wenige Sterne");
  await page.click(".tc-ki-lokal [data-lokal-zu]");

  // KI off: the buttons answer with the hint; a chat the program opens says so and sends nothing.
  einstellungen.modus_wirksam = "aus";
  await page.click("#ki-chat [data-ki-zu]");
  for (const oeffnen of [() => page.click("#ki-chat-knopf"), () => page.keyboard.press("Alt+KeyZ")]) {
    await oeffnen();
    await page.waitForSelector(".tc-dialog");
    assert.match(await page.textContent(".tc-dialog"), /Die KI ist ausgeschaltet/);
    await page.keyboard.press("Escape");
    assert.equal(await page.locator(".tc-dialog").count(), 0, "Escape closes the hint");
  }
  assert.equal(await page.isHidden("#ki-chat"), true);
  assert.equal(await page.evaluate(() => document.getElementById("ki-zeigen-knopf").hidden), false, "the button stays; it explains");
  await page.evaluate(() => window.__ki.oeffneChat());
  await page.waitForSelector('#ki-chat [data-zustand="aus"]');
  assert.match(await page.textContent('#ki-chat [data-zustand="aus"]'), /Die KI ist ausgeschaltet/);
  assert.equal(await page.isDisabled("#ki-chat [data-ki-senden]"), true);
  assert.equal(await page.isDisabled("#ki-chat textarea"), true);
  // The pointing tool cannot be switched on while the KI is off.
  await page.evaluate(e => window.dispatchEvent(new CustomEvent("tc-ki-einstellungen", { detail: e })), einstellungen);
  await page.evaluate(() => window.__ki.umschalteZeigen(true));
  assert.equal(await page.evaluate(() => document.body.classList.contains("tc-zeigen-an")), false);
  await page.click("#param");
  assert.equal(await page.locator(".tc-ki-lokal").count(), 0);
  einstellungen.modus_wirksam = "lesen";
  await page.evaluate(e => window.dispatchEvent(new CustomEvent("tc-ki-einstellungen", { detail: e })), einstellungen);
  // Without a usable offering the local window shows what the program knows about the place (plan 5.6).
  einstellungen.keys.anthropic.zustand = "fehlt";
  await page.evaluate(e => window.dispatchEvent(new CustomEvent("tc-ki-einstellungen", { detail: e })), einstellungen);
  await page.evaluate(() => window.__ki.umschalteZeigen(true));   // switched on by the program; the button would show the hint
  await page.click("#param");
  await page.waitForSelector(".tc-ki-lokal [data-lokal-info]");
  const info = await page.textContent(".tc-ki-lokal [data-lokal-info]");
  assert.match(info, /Vorgabe: OSC/);
  assert.match(info, /Hilfe: Farbmodus der Rohdaten/);
  assert.doesNotMatch(info, /parameter/);
  assert.match(info, /In der Config gesetzt: ja/, "no raw field names, booleans in words");
  assert.doesNotMatch(info, /in_config_gesetzt|true|lang/);
  assert.equal(await page.evaluate(() => document.querySelector(".tc-ki-lokal [data-lokal-info]").open), true);
  await page.click(".tc-ki-lokal [data-lokal-zu]");
  // With a usable offering the window keeps to the question.
  einstellungen.keys.anthropic.zustand = "gespeichert";
  await page.evaluate(e => window.dispatchEvent(new CustomEvent("tc-ki-einstellungen", { detail: e })), einstellungen);
  await page.keyboard.press("Alt+KeyZ");
  await page.waitForTimeout(150);   // the button asks for the settings first
  await page.click("#param");
  await page.waitForSelector(".tc-ki-lokal [data-lokal-chat]");
  assert.equal(await page.locator(".tc-ki-lokal [data-lokal-info]").count(), 0);
  // The answer has room: the history is at least 200 px high and the window stays inside the page.
  await page.click(".tc-ki-lokal [data-schnellfrage]");
  await page.waitForSelector(".tc-ki-lokal .tc-ki-antwort");
  const masse = () => page.evaluate(() => {
    const f = document.querySelector(".tc-ki-lokal").getBoundingClientRect();
    const v = document.querySelector(".tc-ki-lokal-verlauf").getBoundingClientRect();
    return { l: f.left, t: f.top, r: f.right, b: f.bottom, vh: v.height, iw: innerWidth, ih: innerHeight,
      resize: getComputedStyle(document.querySelector(".tc-ki-lokal")).resize };
  });
  let m = await masse();
  assert.ok(m.vh >= 200, `history height ${m.vh}`);
  assert.ok(m.t >= 0 && m.b <= m.ih && m.l >= 0 && m.r <= m.iw, JSON.stringify(m));
  assert.equal(m.resize, "both");
  // The head moves the window.
  await page.mouse.move(m.l + 150, m.t + 20);
  await page.mouse.down();
  await page.mouse.move(m.l + 110, m.t + 50, { steps: 3 });
  await page.mouse.up();
  const m2 = await masse();
  assert.ok(Math.abs(m2.l - (m.l - 40)) <= 2 || m2.l === 8, `moved from ${m.l} to ${m2.l}`);
  // On a narrow screen it is a sheet at the bottom edge over the full width.
  const gross = page.viewportSize();
  await page.setViewportSize({ width: 390, height: 760 });
  m = await masse();
  assert.ok(m.l === 0 && Math.abs(m.r - 390) <= 1 && Math.abs(m.b - 760) <= 1 && m.vh >= 200 && m.resize === "none", JSON.stringify(m));
  await page.setViewportSize(gross);
  await page.click(".tc-ki-lokal [data-lokal-zu]");
  await page.keyboard.press("Escape");

  // A refused connection ends the answer with a message instead of hanging.
  einstellungen.modus_wirksam = "lesen";
  wsRefuse = true;
  await page.click("#ki-chat [data-ki-zu]");
  await page.click("#ki-chat-knopf");
  await page.waitForTimeout(150);   // the button asks for the settings first
  await page.waitForFunction(() => !document.querySelector("#ki-chat textarea").disabled);
  await page.click("#ki-chat [data-ki-neu]");
  await page.fill("#ki-chat textarea", "Hallo?");
  await page.keyboard.press("Enter");
  await page.waitForSelector('#ki-chat .tc-ki-fehler[data-code="KEINE_VERBINDUNG"]');
  assert.equal(await page.isVisible("#ki-chat [data-ki-senden]"), true);

  // No raw text keys anywhere.
  assert.ok(!(await page.locator("body").innerText()).includes("ui.ki."));
  assert.deepEqual(errors, []);
  console.log("ki-chat page: ok");
} finally {
  await browser.close();
}
