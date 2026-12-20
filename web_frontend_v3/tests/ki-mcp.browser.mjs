// Settings page "KI & MCP" against intercepted /api/ki routes. No backend, no provider.
import assert from "node:assert/strict";
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";
const { chromium } = await import(process.env.PLAYWRIGHT_MODULE_PATH || "playwright");
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

const KEY = "sk-schein-SEITE-0123456789";
const calls = [];
let unreachable = false;
const storage = { storage_dir: "/fixture/.pi_memory", configured: false };
const state = {
  schema: "tc.ki-einstellungen.v1", modus: "lesen", modus_wirksam: "lesen", obergrenze: "schreiben",
  angebote: [{ kennung: "anthropic", umsetzung: "anthropic", name: "Anthropic", adresse: "https://api.anthropic.com",
               modelle: ["claude-sonnet-5-5", "claude-opus-5-5"], key_noetig: true, bilder: true, effort_feld: "" }],
  wahl: { angebot: "anthropic", modell: "claude-sonnet-5-5", effort: "medium" },
  grenzen: { max_runden: 12, max_ausgabe_tokens: 16000, zeitlimit_s: 300 },
  preise: { "claude-sonnet-5-5": { eingabe: 2, ausgabe: 10, cache_schreiben: null, cache_lesen: null } },
  budget: { monat_usd: null },
  keys: { anthropic: { zustand: "fehlt", variable: "TILE_COMPILE_KI_ANTHROPIC_KEY" } },
  mcp: { adresse: "http://127.0.0.1:8080/mcp", token_noetig: false, container: false },
};

// PLAYWRIGHT_CHROMIUM names a browser binary when Playwright has none of its own installed.
const browser = await chromium.launch({ headless: true, ...(process.env.PLAYWRIGHT_CHROMIUM ? { executablePath: process.env.PLAYWRIGHT_CHROMIUM } : {}) });
try {
  const page = await browser.newPage({ viewport: { width: 1280, height: 1000 } });
  const errors = []; page.on("pageerror", e => errors.push(e.message));
  await page.route("**/*", async route => {
    const req = route.request(); const url = new URL(req.url()); const p = url.pathname;
    const json = (body, status = 200) => route.fulfill({ status, contentType: "application/json", body: JSON.stringify(body) });
    if (p === "/fixture") return route.fulfill({ contentType: "text/html", body: `<!doctype html><html><head>${["tokens", "base", "layout", "components"].map(x => `<link rel="stylesheet" href="/ui/css/${x}.css">`).join("")}</head><body><div id="toast-container"></div><div id="host"></div><script type="module">import { loadLocale } from '/ui/js/i18n/i18n.js';import { createKiMcpPage } from '/ui/js/pages/ki-mcp.js';await loadLocale('de');document.getElementById('host').append(createKiMcpPage());</script></body></html>` });
    if (p.startsWith("/ui/")) {
      const file = path.join(root, p.slice(4));
      return route.fulfill({ contentType: file.endsWith(".js") ? "text/javascript" : file.endsWith(".json") ? "application/json" : "text/css", body: await fs.readFile(file) });
    }
    if (p.startsWith("/i18n/")) return route.fulfill({ contentType: "application/json", body: await fs.readFile(path.join(root, p)) });
    if (p.startsWith("/api/ki/")) {
      const body = req.postData() ? req.postDataJSON() : null;
      calls.push({ method: req.method(), p, body });
      if (unreachable) return json({ error: { code: "NOT_FOUND", message: "Not Found" } }, 404);
      if (p === "/api/ki/einstellungen" && req.method() === "GET") return json(state);
      if (p === "/api/ki/einstellungen" && req.method() === "PUT") {
        if (body.grenzen.max_runden > 40) return json({ error: { code: "INVALID_ARGUMENTS", message: "grenzen.max_runden liegt zwischen 1 und 40" } }, 400);
        Object.assign(state, body, { modus_wirksam: body.modus });
        for (const a of state.angebote) state.keys[a.kennung] ||= { zustand: "fehlt", variable: `TILE_COMPILE_KI_${a.kennung.toUpperCase()}_KEY` };
        return json(state);
      }
      if (p.startsWith("/api/ki/key/")) {
        const k = p.split("/").pop();
        state.keys[k].zustand = req.method() === "PUT" ? "gespeichert" : "fehlt";
        return json({ zustand: state.keys[k].zustand });
      }
      if (p === "/api/ki/modelle") return json({ ok: true, code: "OK", meldung: "", modelle: [
        { id: "claude-haiku-5-5", name: "Claude Haiku 5.5" }, { id: "claude-opus-5-5", name: "" }, { id: "claude-sonnet-5-5", name: "" }] });
      if (p === "/api/ki/pruefen") return json({ ok: true, code: "OK", meldung: "", dauer_ms: 123 });
      // Slower than the probe: a result written before the redraw has finished would be lost.
      if (p === "/api/ki/verbrauch") await new Promise(resolve => setTimeout(resolve, 150));
      if (p === "/api/ki/verbrauch") return json({ monat: "2026-12", waehrung: "USD", kosten: 0.5, runden_ohne_preis: false, budget_monat_usd: state.budget.monat_usd, reserviert: 0,
        modelle: [{ angebot: "anthropic", modell: "claude-sonnet-5-5", runden: 3, eingabe_tokens: 1000, ausgabe_tokens: 200, cache_schreiben_tokens: 0, cache_lesen_tokens: 0, geschaetzte_runden: 1, kosten: 0.5, runden_ohne_preis: 0 }] });
    }
    if (p === "/api/pi/storage") {
      const body = req.postData() ? req.postDataJSON() : null;
      calls.push({ method: req.method(), p, body });
      if (req.method() === "POST") { storage.storage_dir = body.storage_dir; storage.configured = true; }
      return json(storage);
    }
    throw new Error(`Unexpected request ${req.method()} ${p}`);
  });
  await page.goto("https://ki.test/fixture");
  await page.waitForSelector("#ki-modus");

  // What is shown.
  assert.equal(await page.inputValue("#ki-modus"), "lesen");
  // Nothing above the environment's limit can be chosen; the warning about MCP without a token
  // appears only in write mode.
  assert.equal(await page.locator('#ki-modus option[disabled]').count(), 0);
  assert.equal(await page.locator("#ki-mcp-warnung").count(), 0);
  assert.equal(await page.inputValue("#ki-wahl-modell"), "claude-sonnet-5-5");
  assert.match(await page.textContent("#ki-mcp-adresse"), /127\.0\.0\.1:8080\/mcp/);
  assert.match(await page.textContent("#ki-verbrauch"), /3 \(1 geschätzt\)/);
  assert.equal(await page.getAttribute("[data-key-zustand]", "data-key-zustand"), "fehlt");

  // Setting a key: the settings are saved first (the key is bound to the address in the form),
  // the field is emptied and the page keeps no trace of the value.
  await page.fill('[data-angebot="anthropic"] input[type="password"]', KEY);
  await page.click('[data-angebot="anthropic"] button:has-text("Key setzen")');
  await page.waitForSelector('[data-key-zustand="gespeichert"]');
  const order = calls.filter(c => c.method === "PUT").map(c => c.p);
  assert.deepEqual(order.slice(-2), ["/api/ki/einstellungen", "/api/ki/key/anthropic"]);
  assert.deepEqual(calls.find(c => c.p === "/api/ki/key/anthropic").body, { key: KEY });
  assert.ok(!(await page.content()).includes(KEY), "the key is not in the page after saving");
  assert.equal(await page.inputValue('[data-angebot="anthropic"] input[type="password"]'), "");
  assert.ok(!calls.some(c => c.p === "/api/ki/einstellungen" && c.body && JSON.stringify(c.body).includes(KEY)), "the key is never part of the settings");

  // Probe.
  await page.click('button:has-text("Verbindung prüfen")');
  await page.waitForFunction(() => /123 ms/.test(document.getElementById("ki-probe-anthropic")?.textContent || ""));
  // The result stays: no later redraw of the page wipes it.
  await page.waitForTimeout(500);
  assert.match(await page.textContent("#ki-probe-anthropic"), /123 ms/);
  assert.deepEqual(calls.filter(c => c.p === "/api/ki/pruefen").pop().body, { angebot: "anthropic", modell: "claude-sonnet-5-5" });

  // Budget and mode are saved as typed values.
  await page.fill("#ki-budget", "12,5");
  await page.dispatchEvent("#ki-budget", "change");
  await page.click("#ki-speichern");
  await page.waitForFunction(() => document.getElementById("ki-budget")?.value === "12.5");
  assert.equal(state.budget.monat_usd, 12.5);
  await page.selectOption("#ki-modus", "schreiben");
  await page.waitForSelector("#ki-mcp-warnung");
  assert.match(await page.textContent("#ki-mcp-warnung"), /TILE_COMPILE_MCP_TOKEN/);
  state.obergrenze = "lesen";
  await page.selectOption("#ki-modus", "aus");
  await page.waitForSelector("text=Im Modus „aus“ ist MCP nicht erreichbar.");
  assert.equal(state.modus, "aus");
  assert.equal(await page.locator("#ki-mcp-warnung").count(), 0);
  assert.deepEqual(await page.locator("#ki-modus option[disabled]").evaluateAll(n => n.map(o => o.value)), ["schreiben"]);
  state.obergrenze = "schreiben";

  // A second offering gets its own id and no key field before it is saved.
  await page.click('button:has-text("+ OpenAI-kompatibel")');
  await page.waitForSelector('[data-angebot="openai"]');
  assert.match(await page.textContent('[data-angebot="openai"]'), /Erst speichern/);
  await page.click("#ki-speichern");
  await page.waitForSelector('[data-angebot="openai"] input[type="password"]');
  assert.equal(state.angebote.length, 2);
  assert.equal(state.angebote[1].key_noetig, false);

  // Models: chips, a list from the provider, a name by hand. Saving keeps the scroll position.
  {
    const karte = '[data-angebot="anthropic"]';
    const chips = () => page.$$eval(`${karte} [data-modell]`, els => els.map(e => e.dataset.modell));
    await page.click(`${karte} [data-modell-laden]`);
    await page.waitForSelector(`${karte} [data-modell-wahl]`);
    assert.deepEqual(calls.filter(c => c.p === "/api/ki/modelle").at(-1).body, { angebot: "anthropic" });
    const vorher = await chips();
    const optionen = await page.$$eval(`${karte} [data-modell-wahl] option`, els => els.map(e => e.value).filter(Boolean));
    assert.ok(optionen.includes("claude-haiku-5-5") && !optionen.some(o => vorher.includes(o)), "the list offers what is not chosen yet: " + optionen);
    assert.match(await page.textContent(`${karte} [data-modell-wahl]`), /claude-haiku-5-5 \(Claude Haiku 5\.5\)/);
    await page.selectOption(`${karte} [data-modell-wahl]`, "claude-haiku-5-5");
    await page.waitForSelector(`${karte} [data-modell="claude-haiku-5-5"]`);
    await page.fill(`${karte} [data-modell-eigen]`, " eigenes-modell ");
    await page.press(`${karte} [data-modell-eigen]`, "Enter");
    await page.waitForSelector(`${karte} [data-modell="eigenes-modell"]`);
    await page.click(`${karte} [data-modell="eigenes-modell"] button`);
    await page.waitForFunction(() => !document.querySelector('[data-modell="eigenes-modell"]'));
    assert.deepEqual(await chips(), [...vorher, "claude-haiku-5-5"]);
    await page.evaluate(() => document.getElementById("ki-speichern").scrollIntoView({ block: "center" }));
    const oben = await page.evaluate(() => scrollY);
    assert.ok(oben > 100, `the page is scrolled: ${oben}`);
    await page.click("#ki-speichern");
    await page.waitForSelector("text=Gespeichert");
    assert.deepEqual(calls.filter(c => c.p === "/api/ki/einstellungen" && c.method === "PUT").at(-1).body.angebote[0].modelle, [...vorher, "claude-haiku-5-5"]);
    // The new model adds a row to the price table above the button; the page must not go back to the top.
    await page.waitForTimeout(400);
    const danach = await page.evaluate(() => scrollY);
    assert.ok(danach >= oben - 2 && danach <= oben + 120, `saving keeps the place on the page: ${oben} -> ${danach}`);
  }

  // Settings that used to be reachable only in the file: eager tool input and cache prices.
  {
    assert.equal(await page.isChecked('[data-angebot="anthropic"] [data-eager]'), true);
    await page.uncheck('[data-angebot="anthropic"] [data-eager]');
    const zeile = '[data-preis="claude-sonnet-5-5"] input';
    assert.equal(await page.locator(zeile).count(), 4, "input, output, cache write, cache read");
    await page.locator(zeile).nth(2).fill("3.75");
    await page.locator(zeile).nth(2).dispatchEvent("change");
    await page.click("#ki-speichern");
    await page.waitForFunction(() => document.querySelector('[data-angebot="anthropic"] [data-eager]')?.checked === false);
    const rumpf = calls.filter(c => c.p === "/api/ki/einstellungen" && c.method === "PUT").at(-1).body;
    assert.equal(rumpf.angebote[0].eager_input_streaming, false);
    assert.equal(rumpf.preise["claude-sonnet-5-5"].cache_schreiben, 3.75);
  }

  // The MCP command for one folder or, on request, for the whole user account.
  assert.doesNotMatch(await page.textContent("#ki-mcp-befehl"), /--scope/);
  await page.check("#ki-mcp-fuer-alle");
  await page.waitForFunction(() => /^claude mcp add --scope user --transport http tile-compile http/.test(document.getElementById("ki-mcp-befehl").textContent));
  assert.equal(await page.isChecked("#ki-mcp-fuer-alle"), true);

  // A rejected save keeps the form and says why.
  const before = calls.length;
  await page.evaluate(() => { const i = document.querySelector('input[max="40"]'); i.value = "99"; i.dispatchEvent(new Event("change")); });
  await page.click("#ki-speichern");
  await page.waitForSelector("text=grenzen.max_runden liegt zwischen 1 und 40");
  assert.ok(calls.length > before);

  // The PI storage card is the last card; it shows the directory and saves a new one.
  assert.equal(await page.evaluate(() => document.getElementById("ki-mcp-page").lastElementChild.id), "ki-speicher");
  assert.equal(await page.inputValue("#ki-speicher-ordner"), "/fixture/.pi_memory");
  assert.match(await page.textContent("#ki-speicher-zustand"), /^Vorgabe: \/fixture\/\.pi_memory$/);
  await page.fill("#ki-speicher-ordner", " /fixture/other ");
  await page.click("#ki-speicher-speichern");
  await page.waitForFunction(() => document.getElementById("ki-speicher-zustand").textContent === "fest eingestellt: /fixture/other");
  assert.deepEqual(calls.filter(c => c.p === "/api/pi/storage").pop(), { method: "POST", p: "/api/pi/storage", body: { storage_dir: "/fixture/other" } });

  if (process.env.KI_MCP_SCREENSHOT) await page.screenshot({ path: process.env.KI_MCP_SCREENSHOT, fullPage: true });

  // Not reachable in this setup (LAN bind): the page says so instead of failing.
  unreachable = true;
  await page.reload();
  await page.waitForSelector("text=KI und MCP sind in diesem Betrieb nicht erreichbar");
  // The storage card does not depend on the KI routes.
  await page.waitForFunction(() => document.getElementById("ki-speicher-ordner")?.value === "/fixture/other");
  assert.deepEqual(errors, []);
  console.log("ki-mcp page: ok");
} finally {
  await browser.close();
}
