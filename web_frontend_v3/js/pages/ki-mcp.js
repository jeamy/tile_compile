// js/pages/ki-mcp.js – Einstellungen „KI & MCP“ (docs/api/ki_mcp_contract_de.md, 9.2 und 10.2).
// Die Seite kennt einen Key nur, solange er im Feld steht; danach zeigt sie den Zustand.

import { api } from "../api/client.js";
import { el, clear } from "../utils/dom.js";
import { t } from "../i18n/i18n.js";
import { toastError, toastSuccess } from "../components/toast.js";
import { API_ENDPOINTS } from "../api/endpoints.js";
import { fehlerText } from "../ki/strom.js";

const EFFORTS = ["", "low", "medium", "high", "xhigh", "max"];
const MODI = ["aus", "lesen", "schreiben"];

const put = (path, body) => api._request("PUT", path, body);
const del = (path) => api._request("DELETE", path);

function feld(label, control, hint) {
  return el("div", {},
    el("label", { class: "tc-label" }, label),
    control,
    hint ? el("div", { class: "tc-text-sm tc-text-muted" }, hint) : null,
  );
}

function zahl(value) {
  const text = String(value ?? "").trim().replace(",", ".");
  if (text === "") return null;
  const n = Number(text);
  return Number.isFinite(n) ? n : null;
}

/**
 * Card for the PI storage directory (memories, run learning data and other PI data). It does not
 * depend on the KI settings: it is built once and stays the last card of the page across redraws.
 */
function speicherKarte() {
  const eingabe = el("input", { type: "text", class: "tc-input tc-mono", id: "ki-speicher-ordner", style: { flex: "1 1 auto", minWidth: "0" },
    placeholder: t("ui.ki.storage.placeholder", "z. B. /media/tc_500/.pi_memory"), "aria-label": t("ui.ki.storage.title", "PI-Speicherort") });
  const zustand = el("div", { class: "tc-text-sm tc-text-muted tc-mt-2", id: "ki-speicher-zustand", role: "status" }, "");
  const zeige = (antwort) => {
    eingabe.value = antwort?.storage_dir || "";
    zustand.textContent = `${antwort?.configured ? t("ui.ki.storage.configured", "fest eingestellt") : t("ui.ki.storage.default", "Vorgabe")}: ${antwort?.storage_dir || ""}`;
  };
  async function lade() {
    zustand.textContent = t("ui.state.loading", "Lädt...");
    try {
      zeige(await api.get(API_ENDPOINTS.pi.storage));
    } catch (e) {
      zustand.textContent = String(e.message || e);
    }
  }
  async function speichere() {
    const ordner = eingabe.value.trim();
    if (!ordner) {
      toastError(t("ui.ki.save_failed", "Nicht gespeichert"), t("ui.ki.storage.required", "Der PI-Speicherort fehlt."));
      return;
    }
    try {
      const antwort = await api.post(API_ENDPOINTS.pi.storage, { storage_dir: ordner });
      zeige({ configured: true, ...antwort, storage_dir: antwort?.storage_dir || ordner });
      toastSuccess(t("ui.ki.saved", "Gespeichert"), "");
    } catch (e) {
      toastError(t("ui.ki.save_failed", "Nicht gespeichert"), String(e.message || e));
    }
  }
  lade();
  return el("div", { class: "tc-card", id: "ki-speicher" },
    el("div", { class: "tc-card-title" }, t("ui.ki.storage.title", "PI-Speicherort")),
    el("div", { class: "tc-text-sm tc-text-muted" }, t("ui.ki.storage.hint", "Ordner für PI-Memories, Run-Lerndaten und weitere PI-Daten.")),
    el("div", { class: "tc-flex tc-items-center tc-gap-2 tc-mt-2" },
      eingabe,
      el("button", { class: "tc-btn", id: "ki-speicher-speichern", style: { flexShrink: "0" }, onclick: speichere }, t("ui.button.save", "Speichern")),
      el("button", { class: "tc-btn", style: { flexShrink: "0" }, onclick: lade }, t("ui.button.refresh", "Aktualisieren"))),
    zustand,
  );
}

function geld(n) {
  return n === null || n === undefined ? "–" : `${Number(n).toFixed(4)} USD`;
}

export function createKiMcpPage() {
  const root = el("div", { class: "tc-flex-col tc-gap-4", id: "ki-mcp-page" },
    el("div", { class: "tc-card" }, el("div", { class: "tc-text-sm tc-text-muted" }, t("ui.ki.loading", "Einstellungen werden geladen …"))));
  const speicher = speicherKarte();
  root.appendChild(speicher);
  let stand = null;   // Antwort von GET /api/ki/einstellungen, wird beim Bearbeiten veraendert
  // Was der Anbieter eines Angebots an Modellen nennt: kennung -> { zustand: "laedt" | "da" | "fehler", modelle, meldung }.
  const modellListen = new Map();
  let listenGeholt = false;
  let mcpFuerAlle = false;   // den Befehl mit --scope user zeigen

  /** Fragt die Modell-Liste des Anbieters ab. Das Backend liest das gespeicherte Angebot. */
  async function ladeModelle(kennung) {
    modellListen.set(kennung, { zustand: "laedt", modelle: [], meldung: "" });
    try {
      const r = await api.post("/api/ki/modelle", { angebot: kennung });
      modellListen.set(kennung, r.ok
        ? { zustand: "da", modelle: r.modelle || [], meldung: "" }
        : { zustand: "fehler", modelle: [], meldung: `${r.code}: ${fehlerText(r.code, r.meldung)}` });
    } catch (e) {
      // 404: ein Backend von vor dieser Route.
      modellListen.set(kennung, { zustand: e.status === 404 ? "alt" : "fehler", modelle: [], meldung: String(e.message || e) });
    }
  }

  /** Einmal je Seite: die Listen aller Angebote, die schon erreichbar sind (Key vorhanden oder nicht nötig). */
  function holeListenEinmal() {
    if (listenGeholt || stand.modus_wirksam === "aus") return;
    listenGeholt = true;
    const bereit = stand.angebote.filter((a) => stand.keys?.[a.kennung] && (!a.key_noetig || stand.keys[a.kennung].zustand !== "fehlt"));
    if (!bereit.length) return;
    Promise.all(bereit.map((a) => ladeModelle(a.kennung))).then(() => zeichne());
  }

  async function lade() {
    try {
      stand = await api.get("/api/ki/einstellungen");
      await zeichne();
      holeListenEinmal();
    } catch (e) {
      clear(root);
      root.appendChild(el("div", { class: "tc-card" },
        el("div", { class: "tc-card-title" }, t("ui.ki.title", "KI & MCP")),
        el("div", { class: "tc-text-sm tc-text-warning" },
          e.status === 404
            ? t("ui.ki.unreachable", "KI und MCP sind in diesem Betrieb nicht erreichbar. Sie laufen nur, wenn das Programm auf diesem Rechner lauscht (127.0.0.1) und im Browser über 127.0.0.1 oder localhost geöffnet ist.")
            : String(e.message || e))));
      root.appendChild(speicher);
    }
  }

  async function speichere(meldung = true) {
    const rumpf = { modus: stand.modus, angebote: stand.angebote, wahl: stand.wahl, grenzen: stand.grenzen, preise: stand.preise, budget: stand.budget };
    try {
      stand = await put("/api/ki/einstellungen", rumpf);
      if (meldung) toastSuccess(t("ui.ki.saved", "Gespeichert"), "");
      // Erst fertig zeichnen: Wer danach ein Ergebnis in die Seite schreibt, trifft die neue.
      await zeichne();
      return true;
    } catch (e) {
      toastError(t("ui.ki.save_failed", "Nicht gespeichert"), String(e.message || e));
      return false;
    }
  }

  function modusKarte() {
    const begrenzt = stand.modus !== stand.modus_wirksam;
    const obergrenze = MODI.includes(stand.obergrenze) ? MODI.indexOf(stand.obergrenze) : MODI.length - 1;
    return el("div", { class: "tc-card" },
      el("div", { class: "tc-card-title" }, t("ui.ki.mode.title", "Rechte")),
      feld(t("ui.ki.mode.label", "Was KI und MCP dürfen"),
        el("select", { class: "tc-select", id: "ki-modus", onchange: (e) => { stand.modus = e.target.value; speichere(); } },
          // Was über der Grenze der Umgebung liegt, lässt sich nicht wählen (Plan 5.4).
          ...MODI.map((m) => el("option", {
            value: m, ...(stand.modus === m ? { selected: true } : {}),
            ...(MODI.indexOf(m) > obergrenze && stand.modus !== m ? { disabled: true } : {}),
          }, t(`ui.ki.mode.${m}`, m)))),
        begrenzt
          ? t("ui.ki.mode.capped", "Die Umgebung (TILE_COMPILE_KI_MODUS) begrenzt auf: {mode}", { mode: stand.modus_wirksam })
          : t("ui.ki.mode.hint", "aus: keine KI, kein MCP. lesen: nur ansehen. schreiben: Änderungen vorschlagen, die du einzeln bestätigst.")),
    );
  }

  function angebotZeile(angebot, index) {
    const key = stand.keys?.[angebot.kennung] || { zustand: "fehlt", variable: "" };
    const neu = !stand.keys?.[angebot.kennung];
    const keyFeld = el("input", { type: "password", class: "tc-input", style: { flex: "1 1 auto", minWidth: "0" }, autocomplete: "off",
      placeholder: t("ui.ki.key.placeholder", "Key eingeben (wird nicht wieder angezeigt)") });
    const probe = el("span", { class: "tc-text-sm tc-text-muted" }, "");
    const zustandText = {
      fehlt: t("ui.ki.key.missing", "kein Key"),
      umgebung: t("ui.ki.key.env", "Key vorhanden (aus Umgebung {name})", { name: key.variable }),
      gespeichert: t("ui.ki.key.stored", "Key vorhanden (gespeichert)"),
    }[key.zustand] || key.zustand;

    async function setzeKey() {
      if (!keyFeld.value) return;
      // Erst speichern: Der Key wird an die Adresse gebunden, die gerade im Formular steht.
      if (!(await speichere(false))) return;
      try {
        await put(`/api/ki/key/${angebot.kennung}`, { key: keyFeld.value });
        keyFeld.value = "";
        toastSuccess(t("ui.ki.key.saved", "Key gespeichert"), "");
        await lade();
      } catch (e) {
        toastError(t("ui.ki.key.failed", "Key nicht gespeichert"), String(e.message || e));
      }
    }
    async function pruefe() {
      if (!(await speichere(false))) return;
      const zeige = (text) => { const ziel = document.getElementById(`ki-probe-${angebot.kennung}`); if (ziel) ziel.textContent = text; };
      zeige(t("ui.ki.probe.running", "prüfe …"));
      try {
        const modell = stand.wahl.angebot === angebot.kennung ? stand.wahl.modell : (angebot.modelle[0] || "");
        const r = await api.post("/api/ki/pruefen", { angebot: angebot.kennung, modell });
        zeige(r.ok ? t("ui.ki.probe.ok", "Verbindung steht ({ms} ms)", { ms: r.dauer_ms }) : `${r.code}: ${fehlerText(r.code, r.meldung)}`);
      } catch (e) {
        zeige(String(e.message || e));
      }
    }
    probe.id = `ki-probe-${angebot.kennung}`;

    // Modelle des Angebots: gewählte als Marken, weitere aus der Liste des Anbieters oder von Hand.
    const gewaehlt = angebot.modelle || [];
    const liste = modellListen.get(angebot.kennung);
    const nimm = (name) => {
      const sauber = String(name || "").trim();
      if (!sauber || gewaehlt.includes(sauber)) return;
      angebot.modelle = [...gewaehlt, sauber];
      if (stand.wahl.angebot === angebot.kennung && !stand.wahl.modell) stand.wahl.modell = sauber;
      zeichne();
    };
    const eigen = el("input", { class: "tc-input", style: { flex: "1 1 160px", minWidth: "0" }, "data-modell-eigen": "",
      placeholder: t("ui.ki.offer.model_other", "anderer Modellname"), "aria-label": t("ui.ki.offer.model_other", "anderer Modellname"),
      onkeydown: (e) => { if (e.key === "Enter") { e.preventDefault(); nimm(eigen.value); } } });
    const frei = liste?.zustand === "da" ? liste.modelle.filter((m) => !gewaehlt.includes(m.id)) : [];
    const modellFeld = el("div", { "data-modelle": "" },
      el("label", { class: "tc-label" }, t("ui.ki.offer.models", "Modelle")),
      el("div", { class: "tc-flex tc-gap-1", style: { flexWrap: "wrap" } },
        ...gewaehlt.map((m) => el("span", { class: "tc-ki-chip", "data-modell": m }, m,
          el("button", { class: "tc-ki-chip-x", type: "button", title: t("ui.ki.offer.model_remove", "Modell entfernen"),
            "aria-label": `${t("ui.ki.offer.model_remove", "Modell entfernen")}: ${m}`,
            onclick: () => {
              angebot.modelle = gewaehlt.filter((x) => x !== m);
              if (stand.wahl.angebot === angebot.kennung && stand.wahl.modell === m) stand.wahl.modell = angebot.modelle[0] || "";
              zeichne();
            } }, "×"))),
        gewaehlt.length ? null : el("span", { class: "tc-text-sm tc-text-muted" }, t("ui.ki.offer.models_none", "noch kein Modell"))),
      el("div", { class: "tc-flex tc-items-center tc-gap-2 tc-mt-2", style: { flexWrap: "wrap" } },
        liste?.zustand === "da"
          ? el("select", { class: "tc-select", style: { flex: "1 1 200px", minWidth: "0" }, "data-modell-wahl": "",
              "aria-label": t("ui.ki.offer.model_add", "Modell aus der Liste hinzufügen …"),
              onchange: (e) => nimm(e.target.value) },
              el("option", { value: "" }, t("ui.ki.offer.model_add", "Modell aus der Liste hinzufügen …")),
              ...frei.map((m) => el("option", { value: m.id }, m.name && m.name !== m.id ? `${m.id} (${m.name})` : m.id)))
          : null,
        eigen,
        el("button", { class: "tc-btn", type: "button", style: { flexShrink: "0" }, onclick: () => nimm(eigen.value) }, t("ui.ki.offer.model_add_button", "Hinzufügen")),
        neu ? null : el("button", { class: "tc-btn", type: "button", style: { flexShrink: "0" }, "data-modell-laden": "",
          ...(liste?.zustand === "laedt" ? { disabled: true } : {}),
          onclick: async () => {
            // Erst speichern: Das Backend fragt mit der gespeicherten Adresse und dem gespeicherten Key.
            if (!(await speichere(false))) return;
            await ladeModelle(angebot.kennung);
            zeichne();
          } }, t("ui.ki.offer.model_load", "Liste vom Anbieter laden"))),
      el("div", { class: "tc-text-sm tc-text-muted", "data-modell-stand": "" },
        liste?.zustand === "laedt" ? t("ui.ki.offer.model_loading", "Liste wird geladen …")
          : liste?.zustand === "alt" ? t("ui.ki.offer.model_old_backend", "Das laufende Backend kennt die Abfrage der Modell-Liste noch nicht. Starte das Backend neu; bis dahin lässt sich der Name von Hand eintragen.")
          : liste?.zustand === "fehler" ? t("ui.ki.offer.model_failed", "Liste nicht geladen ({reason}). Der Name lässt sich von Hand eintragen.", { reason: liste.meldung })
          : liste?.zustand === "da" ? t("ui.ki.offer.model_count", "{n} Modelle beim Anbieter.", { n: liste.modelle.length })
          : t("ui.ki.offer.model_hint", "Die Liste kommt vom Anbieter, sobald ein Key gesetzt ist; der Name lässt sich auch von Hand eintragen.")));

    return el("div", { class: "tc-card", "data-angebot": angebot.kennung },
      el("div", { class: "tc-flex tc-items-center tc-gap-2" },
        el("div", { class: "tc-card-title", style: { flex: "1 1 auto", marginBottom: "0" } }, `${angebot.name || angebot.kennung} (${angebot.umsetzung})`),
        el("button", { class: "tc-btn tc-btn-sm tc-btn-danger", onclick: () => { stand.angebote.splice(index, 1); speichere(); } }, t("ui.ki.offer.remove", "Angebot entfernen")),
      ),
      el("div", { class: "tc-grid-2 tc-mt-2" },
        feld(t("ui.ki.offer.name", "Name"), el("input", { class: "tc-input", value: angebot.name, onchange: (e) => { angebot.name = e.target.value; } })),
        feld(t("ui.ki.offer.address", "Adresse"), el("input", { class: "tc-input", value: angebot.adresse, onchange: (e) => { angebot.adresse = e.target.value.trim(); } }),
          angebot.umsetzung === "anthropic"
            ? t("ui.ki.offer.address_hint_anthropic", "ohne /v1, z. B. https://api.anthropic.com")
            : t("ui.ki.offer.address_hint_openai", "mit Versionsteil, z. B. https://api.openai.com/v1 oder http://127.0.0.1:11434/v1")),
      ),
      el("div", { class: "tc-grid-2 tc-mt-2" },
        modellFeld,
        angebot.umsetzung === "openai_kompatibel"
          ? el("div", {},
              el("label", { class: "tc-label" }, t("ui.ki.offer.options", "Eigenschaften")),
              el("label", { class: "tc-text-sm tc-flex tc-items-center tc-gap-2" },
                el("input", { type: "checkbox", class: "tc-checkbox", checked: angebot.key_noetig, onchange: (e) => { angebot.key_noetig = e.target.checked; } }), t("ui.ki.offer.key_needed", "braucht einen Key")),
              el("label", { class: "tc-text-sm tc-flex tc-items-center tc-gap-2" },
                el("input", { type: "checkbox", class: "tc-checkbox", checked: angebot.bilder, onchange: (e) => { angebot.bilder = e.target.checked; } }), t("ui.ki.offer.images", "versteht Bilder")),
              el("label", { class: "tc-label tc-mt-2" }, t("ui.ki.offer.effort_field", "Feld für die Gründlichkeit (leer = nicht senden)")),
              el("input", { class: "tc-input", "data-effort-feld": "", maxlength: "40", value: angebot.effort_feld || "", placeholder: "reasoning_effort",
                onchange: (e) => { angebot.effort_feld = e.target.value.trim(); } }),
              el("div", { class: "tc-text-sm tc-text-muted" }, t("ui.ki.offer.effort_field_hint", "Name des Felds, in dem dieser Server die gewählte Gründlichkeit erwartet, bei OpenAI reasoning_effort. Leer lassen, wenn der Server das Feld ablehnt.")))
          : el("div", {},
              el("label", { class: "tc-label" }, t("ui.ki.offer.options", "Eigenschaften")),
              el("label", { class: "tc-text-sm tc-flex tc-items-center tc-gap-2" },
                el("input", { type: "checkbox", class: "tc-checkbox", "data-eager": "", checked: angebot.eager_input_streaming !== false,
                  onchange: (e) => { angebot.eager_input_streaming = e.target.checked; } }),
                t("ui.ki.offer.eager", "Werkzeug-Eingaben schon beim Entstehen empfangen")),
              el("div", { class: "tc-text-sm tc-text-muted" }, t("ui.ki.offer.eager_hint", "Abschalten, wenn ein Proxy vor dem Anbieter das Feld eager_input_streaming ablehnt."))),
      ),
      neu
        ? el("div", { class: "tc-text-sm tc-text-muted tc-mt-2" }, t("ui.ki.offer.save_first", "Erst speichern, dann lässt sich ein Key setzen."))
        : el("div", { class: "tc-mt-2" },
            el("div", { class: "tc-flex tc-items-center tc-gap-2" },
              el("span", { class: `tc-badge ${key.zustand === "fehlt" ? "tc-badge-warning" : "tc-badge-success"}`, style: { flexShrink: "0", whiteSpace: "nowrap" }, "data-key-zustand": key.zustand }, zustandText),
              keyFeld,
              el("button", { class: "tc-btn", style: { flexShrink: "0" }, onclick: setzeKey }, t("ui.ki.key.set", "Key setzen")),
              key.zustand === "gespeichert"
                ? el("button", { class: "tc-btn tc-btn-danger", style: { flexShrink: "0" }, onclick: async () => { await del(`/api/ki/key/${angebot.kennung}`); await lade(); } }, t("ui.ki.key.remove", "Entfernen"))
                : null,
            ),
            el("div", { class: "tc-text-sm tc-text-muted" }, t("ui.ki.key.hint", "Der Key liegt in einer Datei deines Benutzerkontos und gilt nur für diese Adresse. Änderst du die Adresse, musst du ihn neu eingeben.")),
            el("div", { class: "tc-flex tc-items-center tc-gap-2 tc-mt-2" },
              el("button", { class: "tc-btn", onclick: pruefe }, t("ui.ki.probe.button", "Verbindung prüfen")), probe),
          ),
    );
  }

  function neuesAngebot(umsetzung) {
    let n = 1;
    const basis = umsetzung === "anthropic" ? "anthropic" : "openai";
    let kennung = basis;
    while (stand.angebote.some((a) => a.kennung === kennung)) kennung = `${basis}_${++n}`;
    stand.angebote.push(umsetzung === "anthropic"
      ? { kennung, umsetzung, name: "Anthropic", adresse: "https://api.anthropic.com", modelle: ["claude-sonnet-5-5"], key_noetig: true, bilder: true, effort_feld: "" }
      : { kennung, umsetzung, name: t("ui.ki.offer.new_openai", "OpenAI-kompatibel"), adresse: "http://127.0.0.1:11434/v1", modelle: [], key_noetig: false, bilder: false, effort_feld: "" });
    zeichne();
  }

  function wahlKarte() {
    const angebot = stand.angebote.find((a) => a.kennung === stand.wahl.angebot);
    const modelle = angebot?.modelle || [];
    return el("div", { class: "tc-card" },
      el("div", { class: "tc-card-title" }, t("ui.ki.choice.title", "Womit das Chatfenster arbeitet")),
      el("div", { class: "tc-grid-2" },
        feld(t("ui.ki.choice.offer", "Angebot"),
          el("select", { class: "tc-select", id: "ki-wahl-angebot", onchange: (e) => {
            stand.wahl.angebot = e.target.value;
            stand.wahl.modell = stand.angebote.find((a) => a.kennung === e.target.value)?.modelle?.[0] || "";
            zeichne();
          } },
            ...stand.angebote.map((a) => el("option", { value: a.kennung, ...(a.kennung === stand.wahl.angebot ? { selected: true } : {}) }, a.name || a.kennung)))),
        feld(t("ui.ki.choice.model", "Modell"),
          el("select", { class: "tc-select", id: "ki-wahl-modell", onchange: (e) => { stand.wahl.modell = e.target.value; } },
            ...(modelle.includes(stand.wahl.modell) || !stand.wahl.modell ? modelle : [stand.wahl.modell, ...modelle])
              .map((m) => el("option", { value: m, ...(m === stand.wahl.modell ? { selected: true } : {}) }, m)))),
      ),
      el("div", { class: "tc-grid-2 tc-mt-2" },
        feld(t("ui.ki.choice.effort", "Gründlichkeit (Effort)"),
          el("select", { class: "tc-select", onchange: (e) => { stand.wahl.effort = e.target.value; } },
            ...EFFORTS.map((v) => el("option", { value: v, ...(v === (stand.wahl.effort || "") ? { selected: true } : {}) }, v || t("ui.ki.choice.effort_default", "dem Modell überlassen")))),
          t("ui.ki.choice.effort_hint", "Höher heißt gründlicher, langsamer und teurer.")),
        el("div", {}),
      ),
      el("div", { class: "tc-grid-2 tc-mt-2" },
        feld(t("ui.ki.limits.rounds", "Werkzeugrunden je Nachricht (1–40)"), el("input", { class: "tc-input", type: "number", min: "1", max: "40", value: stand.grenzen.max_runden, onchange: (e) => { stand.grenzen.max_runden = Math.round(zahl(e.target.value) ?? 12); } })),
        feld(t("ui.ki.limits.time", "Zeitlimit je Nachricht in Sekunden (30–1800)"), el("input", { class: "tc-input", type: "number", min: "30", max: "1800", value: stand.grenzen.zeitlimit_s, onchange: (e) => { stand.grenzen.zeitlimit_s = Math.round(zahl(e.target.value) ?? 300); } })),
      ),
      el("div", { class: "tc-grid-2 tc-mt-2" },
        feld(t("ui.ki.limits.output", "Ausgabe-Tokens je Runde (1024–64000)"), el("input", { class: "tc-input", type: "number", min: "1024", max: "64000", value: stand.grenzen.max_ausgabe_tokens, onchange: (e) => { stand.grenzen.max_ausgabe_tokens = Math.round(zahl(e.target.value) ?? 16000); } })),
        el("div", {}),
      ),
    );
  }

  function kostenKarte(verbrauch) {
    const modelle = [...new Set(stand.angebote.flatMap((a) => a.modelle || []))];
    const preisFeld = (modell, art) => el("input", { class: "tc-input", style: { width: "110px" }, value: stand.preise?.[modell]?.[art] ?? "",
      onchange: (e) => {
        stand.preise = stand.preise || {};
        stand.preise[modell] = { eingabe: null, ausgabe: null, cache_schreiben: null, cache_lesen: null, ...(stand.preise[modell] || {}) };
        stand.preise[modell][art] = zahl(e.target.value);
      } });
    // Preisstufen lassen sich hier nur lesen; beim Speichern bleiben sie erhalten.
    const stufenZeilen = (modell) => (stand.preise?.[modell]?.stufen || []).map((s) => el("tr", { "data-preis-stufe": modell },
      el("td", { class: "tc-text-sm tc-text-muted" }, t("ui.ki.cost.tier", "ab {n} Tokens Eingabe je Anfrage", { n: s.ab_eingabe_tokens })),
      ...["eingabe", "ausgabe", "cache_schreiben", "cache_lesen"].map((art) => el("td", { class: "tc-text-sm tc-text-muted" }, String(s[art] ?? "–")))));
    return el("div", { class: "tc-card" },
      el("div", { class: "tc-card-title" }, t("ui.ki.cost.title", "Kosten")),
      feld(t("ui.ki.cost.budget", "Monatsbudget in USD (leer = keins)"),
        el("input", { class: "tc-input", id: "ki-budget", style: { maxWidth: "200px" }, value: stand.budget?.monat_usd ?? "", onchange: (e) => { stand.budget = { monat_usd: zahl(e.target.value) }; } }),
        t("ui.ki.cost.budget_hint", "Ist das Budget erreicht, antwortet die KI nicht mehr. Mit Budget braucht jedes Modell einen Eingabe- und Ausgabepreis.")),
      el("div", { class: "tc-label tc-mt-2" }, t("ui.ki.cost.prices", "Preise in USD je Million Tokens")),
      el("table", { class: "tc-frame-table" },
        el("thead", {}, el("tr", {}, el("th", {}, t("ui.ki.cost.model", "Modell")), el("th", {}, t("ui.ki.cost.input", "Eingabe")), el("th", {}, t("ui.ki.cost.output", "Ausgabe")),
          el("th", {}, t("ui.ki.cost.cache_write", "Cache schreiben")), el("th", {}, t("ui.ki.cost.cache_read", "Cache lesen")))),
        el("tbody", {}, ...modelle.flatMap((m) => [el("tr", { "data-preis": m }, el("td", { class: "tc-mono" }, m), el("td", {}, preisFeld(m, "eingabe")), el("td", {}, preisFeld(m, "ausgabe")),
          el("td", {}, preisFeld(m, "cache_schreiben")), el("td", {}, preisFeld(m, "cache_lesen"))), ...stufenZeilen(m)]))),
      el("div", { class: "tc-text-sm tc-text-muted" }, t("ui.ki.cost.cache_hint", "Cache-Preise sind freiwillig: Ohne sie zählen Cache-Tokens zum Eingabepreis.")),
      el("div", { class: "tc-label tc-mt-2" }, t("ui.ki.cost.month", "Verbrauch im Monat {month}", { month: verbrauch?.monat || "" })),
      !verbrauch || verbrauch.modelle.length === 0
        ? el("div", { class: "tc-text-sm tc-text-muted" }, t("ui.ki.cost.none", "noch nichts"))
        : el("table", { class: "tc-frame-table", id: "ki-verbrauch" },
            el("thead", {}, el("tr", {}, ...[t("ui.ki.cost.model", "Modell"), t("ui.ki.cost.rounds", "Runden"), t("ui.ki.cost.input", "Eingabe"), t("ui.ki.cost.output", "Ausgabe"), t("ui.ki.cost.sum", "Kosten")].map((h) => el("th", {}, h)))),
            el("tbody", {},
              ...verbrauch.modelle.map((m) => el("tr", {},
                // Dasselbe Modell über zwei Angebote: Der Name des Angebots unterscheidet die Zeilen.
                el("td", { class: "tc-mono" }, m.modell,
                  verbrauch.modelle.filter((x) => x.modell === m.modell).length > 1
                    ? el("span", { class: "tc-text-muted", "data-verbrauch-angebot": "" }, ` · ${stand.angebote.find((x) => x.kennung === m.angebot)?.name || m.angebot}`)
                    : null),
                el("td", {}, `${m.runden}${m.geschaetzte_runden ? ` (${m.geschaetzte_runden} ${t("ui.ki.cost.estimated", "geschätzt")})` : ""}`),
                el("td", {}, String(m.eingabe_tokens + m.cache_schreiben_tokens + m.cache_lesen_tokens)), el("td", {}, String(m.ausgabe_tokens)),
                el("td", {}, m.runden_ohne_preis === m.runden ? "–" : geld(m.kosten)))),
              el("tr", {}, el("td", { colspan: "4" }, t("ui.ki.cost.total", "Summe") + (verbrauch.budget_monat_usd !== null ? ` / ${t("ui.ki.cost.of_budget", "Budget")} ${geld(verbrauch.budget_monat_usd)}` : "")), el("td", {}, geld(verbrauch.kosten))))),
    );
  }

  function mcpKarte() {
    const adresse = stand.mcp?.adresse || "";
    const bereich = mcpFuerAlle ? "--scope user " : "";
    const befehl = stand.mcp?.token_noetig
      ? `claude mcp add ${bereich}--transport http tile-compile ${adresse} --header "Authorization: Bearer $TILE_COMPILE_MCP_TOKEN"`
      : `claude mcp add ${bereich}--transport http tile-compile ${adresse}`;
    return el("div", { class: "tc-card" },
      el("div", { class: "tc-card-title" }, t("ui.ki.mcp.title", "MCP: einen eigenen KI-Client verbinden")),
      el("div", { class: "tc-text-sm tc-text-muted" }, t("ui.ki.mcp.hint", "Ein MCP-Client auf diesem Rechner (z. B. Claude Code) sieht dieselben Werkzeuge wie das Chatfenster. Adresse:")),
      el("div", { class: "tc-mono tc-text-sm tc-mt-2", id: "ki-mcp-adresse" }, adresse),
      el("div", { class: "tc-flex tc-items-center tc-gap-2 tc-mt-2" },
        el("code", { class: "tc-mono tc-text-sm", id: "ki-mcp-befehl", style: { flex: "1 1 auto", minWidth: "0", overflowWrap: "anywhere" } }, befehl),
        el("button", { class: "tc-btn", style: { flexShrink: "0" }, onclick: () => navigator.clipboard?.writeText(befehl).then(() => toastSuccess(t("ui.ki.mcp.copied", "Kopiert"), "")) }, t("ui.ki.mcp.copy", "Befehl kopieren"))),
      el("label", { class: "tc-text-sm tc-flex tc-items-center tc-gap-2 tc-mt-2" },
        el("input", { type: "checkbox", class: "tc-checkbox", id: "ki-mcp-fuer-alle", checked: mcpFuerAlle, onchange: (e) => { mcpFuerAlle = e.target.checked; zeichne(); } }),
        t("ui.ki.mcp.scope_user", "für alle Ordner eintragen (--scope user)")),
      el("div", { class: "tc-text-sm tc-text-muted" }, t("ui.ki.mcp.scope_hint", "Ohne diese Angabe gilt der Eintrag nur für den Ordner, in dem du den Befehl ausführst: Claude Code sieht den Server dann nur, wenn es dort gestartet wird. Eine schon laufende Sitzung sieht ihn erst nach einem Neustart oder nach /mcp.")),
      stand.mcp?.token_noetig
        ? el("div", { class: "tc-text-sm tc-text-muted tc-mt-2" }, t("ui.ki.mcp.token", "Dieser Betrieb verlangt ein Token. Es steht in der Datei .tile_compile_mcp_token neben dem Start-Skript."))
        : null,
      stand.modus_wirksam === "aus" ? el("div", { class: "tc-text-sm tc-text-warning tc-mt-2" }, t("ui.ki.mcp.off", "Im Modus „aus“ ist MCP nicht erreichbar.")) : null,
      // Ohne Token kann jedes Programm dieses Rechners die Werkzeuge aufrufen (Plan 7, „Lokale Prozesse“).
      stand.modus_wirksam === "schreiben" && !stand.mcp?.token_noetig
        ? el("div", { class: "tc-text-sm tc-text-warning tc-mt-2", id: "ki-mcp-warnung" },
          t("ui.ki.mcp.no_token", "Im Modus „schreiben“ ohne Token kann jedes Programm auf diesem Rechner über MCP Änderungen vorschlagen und nach seiner eigenen Bestätigung ausführen. Mit TILE_COMPILE_MCP_TOKEN verlangt MCP ein Token."))
        : null,
    );
  }

  async function zeichne() {
    let verbrauch = null;
    try { verbrauch = await api.get("/api/ki/verbrauch"); } catch { /* die Karte zeigt dann nichts */ }
    // Jeder neue Stand (Modus, Wahl, Key) geht an das Zeige-Werkzeug.
    window.dispatchEvent(new CustomEvent("tc-ki-einstellungen", { detail: stand }));
    // Die Höhe bleibt während des Neuzeichnens stehen: Sonst schrumpft die Seite und springt an den Anfang.
    // Ein echter Klick gibt dem Knopf den Fokus; verschwindet er beim Neuzeichnen, setzt der Browser
    // die Seite an den Anfang. Darum: Lage merken und wiederherstellen, Fokus auf den neuen Knopf.
    root.style.minHeight = `${root.offsetHeight}px`;
    const lage = { x: window.scrollX, y: window.scrollY };
    const fokusId = root.contains(document.activeElement) ? document.activeElement.id : "";
    clear(root);
    root.appendChild(modusKarte());
    root.appendChild(wahlKarte());
    root.appendChild(el("div", { class: "tc-flex tc-items-center tc-gap-2" },
      el("div", { class: "tc-card-title", style: { flex: "1 1 auto", marginBottom: "0" } }, t("ui.ki.offer.title", "Angebote")),
      el("button", { class: "tc-btn", onclick: () => neuesAngebot("anthropic") }, t("ui.ki.offer.add_anthropic", "+ Anthropic")),
      el("button", { class: "tc-btn", onclick: () => neuesAngebot("openai_kompatibel") }, t("ui.ki.offer.add_openai", "+ OpenAI-kompatibel"))));
    stand.angebote.forEach((a, i) => root.appendChild(angebotZeile(a, i)));
    root.appendChild(kostenKarte(verbrauch));
    root.appendChild(el("div", {}, el("button", { class: "tc-btn tc-btn-primary", id: "ki-speichern", onclick: () => speichere() }, t("ui.ki.save", "Einstellungen speichern"))));
    root.appendChild(mcpKarte());
    root.appendChild(speicher);
    if (fokusId) document.getElementById(fokusId)?.focus({ preventScroll: true });
    if (window.scrollX !== lage.x || window.scrollY !== lage.y) window.scrollTo(lage.x, lage.y);
    root.style.minHeight = "";
  }

  lade();
  return root;
}
