// js/ki/chat.js – das globale Chatfenster der eingebauten KI (Plan 5.5). Es bleibt ueber
// Seitenwechsel bestehen; Gespraeche liegen im Backend (`ki_gespraeche/`).

import { api } from "../api/client.js";
import { el, clear } from "../utils/dom.js";
import { t } from "../i18n/i18n.js";
import { goToSubTab } from "../utils/navigation.js";
import { mitKi } from "./hinweis.js";
import { bezugChip, neueAntwort, stelleFrage, zeigeGespeichert, zeigePerson } from "./strom.js";

const SPEICHER = "gui3.ki-chat";

let fenster = null;
let griff = null;
let verlauf = null;
let liste = null;
let hinweis = null;
let chipZeile = null;
let eingabe = null;
let sendeKnopf = null;
let stoppKnopf = null;

let gespraechId = "";
let bezug = null;          // {bezug_id, form} fuer die naechste Nachricht
let laufend = null;        // {abbrechen} der laufenden Antwort
let kiAus = false;

function merke() {
  try {
    localStorage.setItem(SPEICHER, JSON.stringify({ offen: !fenster.hidden, gespraech_id: gespraechId }));
  } catch { /* ohne Speicher bleibt das Fenster nur fuer diese Sitzung */ }
}

function gemerkt() {
  try {
    const wert = JSON.parse(localStorage.getItem(SPEICHER) || "{}");
    return wert && typeof wert === "object" ? wert : {};
  } catch {
    return {};
  }
}

function zeichneChip() {
  clear(chipZeile);
  if (bezug) chipZeile.appendChild(bezugChip(bezug.form, () => { bezug = null; zeichneChip(); }));
}

function zeigeLeer() {
  clear(verlauf);
  verlauf.appendChild(el("div", { class: "tc-text-muted tc-text-sm tc-ki-leer" },
    t("ui.ki.chat.empty", "Stelle eine Frage. Mit dem Zeige-Werkzeug (Alt+Z) nimmst du eine Stelle der Oberfläche dazu.")));
}

/** Hinweis ueber dem Verlauf: KI aus, oder kein nutzbares Angebot. */
async function pruefeZustand() {
  clear(hinweis);
  kiAus = false;
  let einstellungen;
  try {
    einstellungen = await api.get("/api/ki/einstellungen");
  } catch {
    return;   // ein altes Backend: Die Antwort selbst meldet, was fehlt
  }
  const zuEinstellungen = el("a", {
    href: "#tools", "data-ki-einstellungen": "",
    onclick: (e) => { e.preventDefault(); goToSubTab("tools", "ki-mcp"); },
  }, t("ui.ki.chat.to_settings", "Einstellungen „KI & MCP“"));
  if (einstellungen?.modus_wirksam === "aus") {
    kiAus = true;
    hinweis.append(el("div", { class: "tc-ki-hinweis-text", "data-zustand": "aus" },
      t("ui.ki.chat.off", "Die KI ist ausgeschaltet."), " ", zuEinstellungen));
  } else {
    const wahl = einstellungen?.wahl || {};
    const angebot = (einstellungen?.angebote || []).find(a => a.kennung === wahl.angebot);
    const key = einstellungen?.keys?.[wahl.angebot]?.zustand;
    const nutzbar = angebot && wahl.modell && (angebot.key_noetig === false || (key && key !== "fehlt"));
    if (!nutzbar) {
      hinweis.append(el("div", { class: "tc-ki-hinweis-text", "data-zustand": "ohne-angebot" },
        t("ui.ki.chat.no_offering", "Es ist kein nutzbares KI-Angebot gewählt. Das Programm antwortet selbst, soweit es kann."),
        " ", zuEinstellungen));
    }
  }
  setzeBeschaeftigt(Boolean(laufend));
}

function setzeBeschaeftigt(an) {
  sendeKnopf.hidden = an;
  stoppKnopf.hidden = !an;
  sendeKnopf.disabled = kiAus;
  eingabe.disabled = kiAus;
}

/** Die Form des offenen Live Editors (`live:<sitzung>:bild`), sonst "". */
function editorForm() {
  return document.querySelector(".live-image-viewer__image-wrap[data-bezug]")?.dataset.bezug || "";
}

async function sende() {
  const text = eingabe.value.trim();
  if (!text || laufend || kiAus) return;
  // Ist der Live Editor offen und keine andere Stelle gewählt, geht sein Bild als Bezug mit:
  // So kennt das Modell die Sitzung und kann sie mit seinem Werkzeug lesen und bearbeiten.
  if (!bezug && editorForm()) {
    laufend = { abbrechen() {} };
    try {
      const angelegt = await api.post("/api/ki/bezug", { form: editorForm(), ...(gespraechId ? { gespraech_id: gespraechId } : {}) });
      gespraechId = angelegt.gespraech_id || gespraechId;
      bezug = { bezug_id: angelegt.bezug_id, form: angelegt.form || editorForm() };
    } catch { /* ohne Bezug: Die Frage geht trotzdem hinaus */ }
    laufend = null;
  }
  if (verlauf.querySelector(".tc-ki-leer")) clear(verlauf);
  zeigeListe(false);
  const mitBezug = bezug;
  zeigePerson(verlauf, text, mitBezug?.form);
  eingabe.value = "";
  bezug = null;
  zeichneChip();
  const antwort = neueAntwort(verlauf);
  laufend = stelleFrage({
    text, gespraechId, bezugId: mitBezug?.bezug_id || "", antwort,
    onGespraech: (id) => { gespraechId = id; merke(); },
    onFertig: () => {
      laufend = null;
      setzeBeschaeftigt(false);
      eingabe.focus();
      // Der Live Editor liest danach Bild und Schritte neu (das Modell kann sie geändert haben).
      window.dispatchEvent(new CustomEvent("tc-ki-antwort-fertig"));
    },
  });
  setzeBeschaeftigt(true);
}

async function ladeGespraech(id) {
  gespraechId = id;
  merke();
  clear(verlauf);
  try {
    zeigeGespeichert(verlauf, await api.get(`/api/ki/gespraeche/${encodeURIComponent(id)}`));
  } catch {
    // Noch ohne Datei (nur ein Bezug) oder geloescht: ein leeres Gespraech mit dieser Kennung.
  }
  if (!verlauf.firstChild) zeigeLeer();
}

function neuesGespraech() {
  if (laufend) return;
  gespraechId = "";
  bezug = null;
  zeichneChip();
  zeigeListe(false);
  zeigeLeer();
  merke();
  eingabe.focus();
}

let suchTimer = null;

async function ladeListe(suche = "") {
  const eintraege = liste.querySelector(".tc-ki-liste-eintraege");
  clear(eintraege);
  let antwort;
  try {
    antwort = await api.get(`/api/ki/gespraeche?anzahl=100&suche=${encodeURIComponent(suche)}`);
  } catch (e) {
    eintraege.appendChild(el("div", { class: "tc-ki-fehler" }, e.message || String(e)));
    return;
  }
  const items = antwort?.items || [];
  if (items.length === 0) {
    eintraege.appendChild(el("div", { class: "tc-text-muted tc-text-sm" },
      suche ? t("ui.ki.chat.list.none_found", "Kein Gespräch gefunden.") : t("ui.ki.chat.list.none", "Noch kein Gespräch gespeichert.")));
    return;
  }
  for (const item of items) {
    const zeile = el("div", { class: "tc-ki-liste-eintrag", "data-gespraech": item.gespraech_id },
      el("button", {
        class: "tc-ki-liste-titel", type: "button",
        onclick: () => { zeigeListe(false); ladeGespraech(item.gespraech_id); },
      },
        el("span", {}, item.titel || item.gespraech_id),
        el("span", { class: "tc-text-sm tc-text-muted" }, String(item.geaendert || "").replace("T", " ").replace("Z", "")),
      ),
      el("button", {
        class: "tc-btn tc-btn-sm", type: "button",
        title: t("ui.ki.chat.list.delete", "Gespräch löschen"),
        "aria-label": t("ui.ki.chat.list.delete", "Gespräch löschen"),
        onclick: async () => {
          try {
            await api._request("DELETE", `/api/ki/gespraeche/${encodeURIComponent(item.gespraech_id)}`);
          } catch (e) {
            zeile.appendChild(el("div", { class: "tc-ki-fehler" }, e.message || String(e)));
            return;
          }
          zeile.remove();
          if (item.gespraech_id === gespraechId) { gespraechId = ""; zeigeLeer(); merke(); }
        },
      }, "×"),
    );
    eintraege.appendChild(zeile);
  }
}

function zeigeListe(an) {
  liste.hidden = !an;
  verlauf.hidden = an;
  if (an) {
    const suche = liste.querySelector("input");
    suche.value = "";
    ladeListe("");
    suche.focus();
  }
}

/** Erzeugt das Fenster einmal; main.js haengt es an die Seite. */
export function createKiChat() {
  if (fenster) return fenster;
  hinweis = el("div", { class: "tc-ki-hinweis" });
  verlauf = el("div", { class: "tc-ki-verlauf" });
  liste = el("div", { class: "tc-ki-liste", hidden: true },
    el("input", {
      class: "tc-input", type: "search",
      placeholder: t("ui.ki.chat.list.search", "Gespräche durchsuchen"),
      "aria-label": t("ui.ki.chat.list.search", "Gespräche durchsuchen"),
      oninput: (e) => {
        clearTimeout(suchTimer);
        const wert = e.target.value;
        suchTimer = setTimeout(() => ladeListe(wert), 200);
      },
    }),
    el("div", { class: "tc-ki-liste-eintraege" }),
  );
  chipZeile = el("div", { class: "tc-ki-chips" });
  eingabe = el("textarea", {
    class: "tc-input tc-ki-eingabe", rows: "3",
    placeholder: t("ui.ki.chat.placeholder", "Frage an die KI"),
    "aria-label": t("ui.ki.chat.placeholder", "Frage an die KI"),
    onkeydown: (e) => {
      if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); sende(); }
    },
  });
  sendeKnopf = el("button", { class: "tc-btn tc-btn-primary tc-btn-sm", type: "button", "data-ki-senden": "", onclick: sende },
    t("ui.ki.chat.send", "Senden"));
  stoppKnopf = el("button", {
    class: "tc-btn tc-btn-sm", type: "button", hidden: true, "data-ki-stopp": "",
    onclick: () => laufend?.abbrechen(),
  }, t("ui.ki.chat.stop", "Stopp"));

  griff = el("button", {
    class: "tc-ki-griff", id: "ki-chat-griff", type: "button", "aria-pressed": "false", "data-zeigen-frei": "",
    title: t("ui.ki.chat.open_title", "KI-Chat öffnen oder schließen (Alt+K)"),
    onclick: () => chatKnopf(),
  }, "\u2726 " + t("ui.ki.chat.title", "KI-Chat"));
  document.body.appendChild(griff);
  fenster = el("aside", { class: "tc-ki-chat", id: "ki-chat", hidden: true, "data-zeigen-frei": "", "aria-label": t("ui.ki.chat.title", "KI-Chat") },
    el("div", { class: "tc-ki-chat-kopf" },
      el("strong", {}, t("ui.ki.chat.title", "KI-Chat")),
      el("div", { class: "tc-flex tc-gap-1" },
        el("button", { class: "tc-btn tc-btn-sm", type: "button", "data-ki-neu": "", onclick: neuesGespraech }, t("ui.ki.chat.new", "Neu")),
        el("button", { class: "tc-btn tc-btn-sm", type: "button", "data-ki-liste": "", onclick: () => zeigeListe(liste.hidden) },
          t("ui.ki.chat.list.title", "Gespräche")),
        el("button", {
          class: "tc-btn tc-btn-sm", type: "button", "data-ki-zu": "",
          title: t("ui.ki.chat.close", "Schließen"), "aria-label": t("ui.ki.chat.close", "Schließen"),
          onclick: () => schliesseChat(),
        }, "×"),
      ),
    ),
    hinweis, liste, verlauf,
    el("div", { class: "tc-ki-chat-fuss" },
      chipZeile, eingabe,
      el("div", { class: "tc-flex tc-justify-between tc-items-center tc-gap-2" },
        el("span", { class: "tc-text-sm tc-text-muted" }, t("ui.ki.chat.enter", "Enter sendet, Umschalt+Enter macht eine neue Zeile")),
        el("div", {}, sendeKnopf, stoppKnopf),
      ),
    ),
  );
  zeigeLeer();
  const alt = gemerkt();
  if (alt.offen) oeffneChat({ gespraechId: typeof alt.gespraech_id === "string" ? alt.gespraech_id : "" });
  return fenster;
}

/**
 * Oeffnet das Fenster. `gespraechId` uebernimmt ein Gespraech (etwa aus dem lokalen Fenster des
 * Zeige-Werkzeugs), `bezug` ({bezug_id, form}) steht als Chip ueber der Eingabe.
 */
export function oeffneChat(opts = {}) {
  if (!fenster) return;
  fenster.hidden = false;
  document.body.classList.add("tc-ki-chat-offen");
  document.getElementById("ki-chat-knopf")?.setAttribute("aria-pressed", "true");
  griff?.setAttribute("aria-pressed", "true");
  if (opts.gespraechId && opts.gespraechId !== gespraechId && !laufend) ladeGespraech(opts.gespraechId);
  if (opts.bezug) { bezug = opts.bezug; zeichneChip(); }
  pruefeZustand();
  merke();
  eingabe.focus();
}

export function schliesseChat() {
  if (!fenster) return;
  fenster.hidden = true;
  document.body.classList.remove("tc-ki-chat-offen");
  document.getElementById("ki-chat-knopf")?.setAttribute("aria-pressed", "false");
  griff?.setAttribute("aria-pressed", "false");
  merke();
}

export function umschalteChat() {
  if (!fenster) return;
  if (fenster.hidden) oeffneChat(); else schliesseChat();
}

/** Der Knopf und die Taste der Person: Schließen geht immer, Öffnen nur mit einer nutzbaren KI (sonst der Hinweis). */
export function chatKnopf() {
  if (!fenster) return;
  if (!fenster.hidden) schliesseChat(); else mitKi(() => oeffneChat());
}
