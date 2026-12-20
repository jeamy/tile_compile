// js/ki/zeigen.js – „KI an einer Stelle fragen“ (Plan 5.6): Werkzeug an, auf eine Stelle mit
// `data-bezug` zeigen, klicken. Der Klick wird abgefangen; das Backend loest den Bezug auf.

import { api } from "../api/client.js";
import { el } from "../utils/dom.js";
import { t } from "../i18n/i18n.js";
import { getConfigState } from "../state/config-state.js";
import { getUiState } from "../state/ui-state.js";
import { oeffneChat } from "./chat.js";
import { mitKi } from "./hinweis.js";
import { angebotNutzbar, bezugArt, bezugChip, neueAntwort, stelleFrage, zeigePerson } from "./strom.js";

const MAX_AUSWAHL = 4000;
const FREI = "[data-zeigen-frei]";   // bleibt bedienbar, waehrend das Werkzeug an ist

let an = false;
let leiste = null;
let rahmen = null;
let lokal = null;       // das offene lokale Fenster
let eingerichtet = false;
let kiAus = false;       // Modus `aus`: Das Werkzeug ist ausgeblendet (Plan 5.4)
let kiNutzbar = true;    // ohne nutzbares Angebot zeigt das lokale Fenster, was das Programm zur Stelle weiss

/** Übernimmt die Einstellungen der KI: blendet das Werkzeug im Modus `aus` aus. */
function uebernimmKi(einstellungen) {
  if (!einstellungen) return;
  kiAus = einstellungen.modus_wirksam === "aus";
  kiNutzbar = angebotNutzbar(einstellungen);
  if (kiAus) {
    if (an) umschalteZeigen(false);
    schliesseLokal();
  }
}

async function pruefeKi() {
  try { uebernimmKi(await api.get("/api/ki/einstellungen")); } catch { /* ein altes Backend: Das Werkzeug bleibt, die Antwort meldet, was fehlt */ }
}

// Die Felder eines aufgelösten Bezugs, die das Fenster zeigt, in dieser Reihenfolge, mit ihrem Namen.
const WERT_NAMEN = [
  ["name", "ui.ki.point.info.name", "Name"], ["pfad", "ui.ki.point.info.path", "Pfad"], ["lauf", "ui.ki.point.info.run", "Lauf"],
  ["phase", "ui.ki.point.info.phase", "Phase"], ["metrik", "ui.ki.point.info.metric", "Kennzahl"],
  ["schritt", "ui.ki.point.info.step", "Schritt"], ["schritte", "ui.ki.point.info.steps", "Schritte in der Sitzung"],
  ["operation", "ui.ki.point.info.operation", "Operation"],
  ["hilfe", "ui.ki.point.info.help", "Hilfe"],
  ["gespeichert", "ui.ki.point.info.saved", "Gespeichert"], ["entwurf", "ui.ki.point.info.draft", "Im Formular"],
  ["vorgabe", "ui.ki.point.info.default", "Vorgabe"], ["in_config_gesetzt", "ui.ki.point.info.set", "In der Config gesetzt"],
  ["status", "ui.ki.point.info.status", "Status"], ["lauf_status", "ui.ki.point.info.run_status", "Status des Laufs"],
  ["aktuelle_phase", "ui.ki.point.info.current_phase", "Aktuelle Phase"], ["dauer_s", "ui.ki.point.info.duration", "Dauer (s)"],
  ["wert", "ui.ki.point.info.value", "Wert"], ["zeile", "ui.ki.point.info.line", "Zeile"], ["angezeigt", "ui.ki.point.info.line", "Zeile"],
  ["zeilennummer", "ui.ki.point.info.line_no", "Zeilennummer"], ["dateiart", "ui.ki.point.info.kind", "Art der Datei"],
  ["groesse", "ui.ki.point.info.size", "Größe (Bytes)"], ["geaendert", "ui.ki.point.info.changed", "Geändert"],
  ["auswahl", "ui.ki.point.info.selection", "Markiert"],
];

/** Was das Programm zur Stelle weiss, ohne Modell: die benannten einfachen Werte des aufgelösten Bezugs. */
function lokaleInfo(aufgeloest) {
  const zeilen = [];
  for (const [name, schluessel, vorgabe] of WERT_NAMEN) {
    const wert = aufgeloest?.[name];
    if (wert === undefined || wert === null || wert === "" || typeof wert === "object") continue;
    const text = typeof wert === "boolean" ? (wert ? t("ui.ki.point.info.yes", "ja") : t("ui.ki.point.info.no", "nein")) : String(wert);
    zeilen.push(el("div", { class: "tc-ki-lokal-info-zeile" },
      el("span", { class: "tc-text-muted" }, `${name === "auswahl" && aufgeloest.art === "live_befehl" ? t("ui.ki.point.info.command", "Befehl") : t(schluessel, vorgabe)}: `),
      el("span", { class: name === "hilfe" || name === "name" || typeof wert === "boolean" || (name === "auswahl" && aufgeloest.art === "live_befehl") ? "" : "tc-mono" }, text.length > 600 ? `${text.slice(0, 600)} …` : text)));
  }
  if (!zeilen.length) return null;
  // Aufklappbar: Nach der ersten Frage klappt der Block zu und gibt der Antwort den Platz.
  return el("details", { class: "tc-ki-lokal-info tc-text-sm", "data-lokal-info": "", open: "" },
    el("summary", {}, t("ui.ki.point.info.title", "Daten dieser Stelle")),
    el("div", { class: "tc-ki-lokal-info-inhalt" }, ...zeilen));
}

function schnellfragen(art) {
  return {
    config: [t("ui.ki.point.q.config1", "Was bewirkt das?"), t("ui.ki.point.q.config2", "Welcher Wert passt zu meinen Daten?")],
    lauf: [t("ui.ki.point.q.run1", "Wie ist der Stand?"), t("ui.ki.point.q.run2", "Was ist schiefgegangen?")],
    phase: [t("ui.ki.point.q.phase1", "Was macht diese Phase?"), t("ui.ki.point.q.phase2", "Warum ist das so?")],
    log: [t("ui.ki.point.q.log1", "Was bedeutet diese Zeile?"), t("ui.ki.point.q.log2", "Ist das ein Problem?")],
    artefakt: [t("ui.ki.point.q.artifact1", "Was ist das für eine Datei?"), t("ui.ki.point.q.artifact2", "Was sagt sie über den Lauf?")],
    live: [t("ui.ki.point.q.live1", "Was macht dieser Schritt?"), t("ui.ki.point.q.live2", "Sind diese Werte sinnvoll?")],
    live_bild: [t("ui.ki.point.q.liveImage1", "Was würdest du als Nächstes tun?"), t("ui.ki.point.q.liveImage2", "Welche Schritte sind bisher angewendet?")],
    live_befehl: [t("ui.ki.point.q.liveCmd1", "Was macht dieser Befehl?"), t("ui.ki.point.q.liveCmd2", "Wann ist er sinnvoll?")],
    scan: [t("ui.ki.point.q.scan1", "Was bedeutet diese Kennzahl?"), t("ui.ki.point.q.scan2", "Ist dieser Wert gut?")],
  }[art] || [t("ui.ki.point.q.any", "Was ist das?")];
}

/** Der ungespeicherte Wert eines Parameters aus dem Formular; undefined, wenn es keinen gibt. */
function entwurfVon(form) {
  if (bezugArt(form) !== "config") return undefined;
  let knoten = getConfigState()?.draft;
  for (const teil of form.slice("config:".length).split(".")) {
    if (knoten === null || typeof knoten !== "object") return undefined;
    knoten = knoten[teil];
  }
  return knoten === null || ["string", "number", "boolean"].includes(typeof knoten) ? knoten : undefined;
}

/** Markierter Text in der Stelle, sonst bei einer Logzeile ihr Text. */
function auswahlVon(ziel, form) {
  const sel = window.getSelection?.();
  if (sel && !sel.isCollapsed && sel.rangeCount && sel.containsNode(ziel, true)) {
    return sel.toString().slice(0, MAX_AUSWAHL);
  }
  if (ziel.dataset.auswahl) return ziel.dataset.auswahl.slice(0, MAX_AUSWAHL);
  if (bezugArt(form) === "log") return (ziel.querySelector(".tc-log-msg") || ziel).textContent.slice(0, MAX_AUSWAHL);
  return "";
}

function setzeRahmen(ziel) {
  if (!ziel) { rahmen.hidden = true; return; }
  const r = ziel.getBoundingClientRect();
  Object.assign(rahmen.style, { left: `${r.left - 3}px`, top: `${r.top - 3}px`, width: `${r.width + 6}px`, height: `${r.height + 6}px` });
  rahmen.hidden = false;
}

function schliesseLokal() {
  lokal?.laufend?.abbrechen();
  lokal?.el.remove();
  lokal = null;
}

/** Das kleine Fenster an der Stelle: Chip, Schnellfragen, Eingabe, Antwort. */
async function oeffneLokal(ziel, form) {
  schliesseLokal();
  const stelle = ziel.getBoundingClientRect();
  const verlauf = el("div", { class: "tc-ki-verlauf tc-ki-lokal-verlauf" });
  const fragen = el("div", { class: "tc-ki-lokal-fragen" });
  const eingabe = el("textarea", {
    class: "tc-input tc-ki-eingabe", rows: "2", disabled: true,
    placeholder: t("ui.ki.point.placeholder", "Frage zu dieser Stelle"),
    "aria-label": t("ui.ki.point.placeholder", "Frage zu dieser Stelle"),
  });
  const freigabe = el("div", { class: "tc-text-sm tc-ki-lokal-freigabe", role: "status" });
  const fenster = el("div", { class: "tc-ki-lokal", role: "dialog", "aria-label": t("ui.ki.point.title", "KI zu dieser Stelle") },
    el("div", { class: "tc-flex tc-justify-between tc-items-center tc-gap-2 tc-ki-lokal-kopf", "data-lokal-kopf": "" },
      bezugChip(form),
      el("button", {
        class: "tc-btn tc-btn-sm", type: "button", "data-lokal-zu": "",
        title: t("ui.ki.chat.close", "Schließen"), "aria-label": t("ui.ki.chat.close", "Schließen"),
        onclick: schliesseLokal,
      }, "×"),
    ),
    fragen, verlauf, eingabe, freigabe,
  );
  document.body.appendChild(fenster);
  // Unter der Stelle, aber so weit oben, dass eine Antwort Platz hat: Das Fenster darf die Stelle
  // ueberdecken. Es waechst mit der Antwort bis zum unteren Bildrand, laesst sich am Kopf
  // verschieben und an der Ecke in der Groesse aendern. Auf schmalen Schirmen ist es ein Blatt
  // am unteren Rand (CSS), die Lage hier gilt dort nicht.
  const setze = (links, oben) => {
    const l = Math.max(8, Math.min(links, window.innerWidth - fenster.offsetWidth - 8));
    const o = Math.max(8, Math.min(oben, window.innerHeight - 120));
    fenster.style.left = `${l}px`;
    fenster.style.top = `${o}px`;
    fenster.style.maxHeight = `${window.innerHeight - o - 8}px`;
    fenster.style.maxWidth = `${window.innerWidth - l - 8}px`;
  };
  const platz = Math.min(640, window.innerHeight - 16);
  setze(stelle.left, Math.min(stelle.bottom + 8, window.innerHeight - 8 - platz));
  const kopf = fenster.querySelector("[data-lokal-kopf]");
  kopf.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 || (e.target instanceof Element && e.target.closest("button"))) return;
    const r = fenster.getBoundingClientRect();
    const dx = e.clientX - r.left, dy = e.clientY - r.top;
    const zieh = (m) => setze(m.clientX - dx, m.clientY - dy);
    const ende = () => {
      kopf.removeEventListener("pointermove", zieh);
      kopf.removeEventListener("pointerup", ende);
      kopf.removeEventListener("pointercancel", ende);
    };
    kopf.setPointerCapture(e.pointerId);
    kopf.addEventListener("pointermove", zieh);
    kopf.addEventListener("pointerup", ende);
    kopf.addEventListener("pointercancel", ende);
    e.preventDefault();
  });

  const zustand = { el: fenster, laufend: null, gespraechId: "", bezugId: "", gefragt: false };
  lokal = zustand;

  let angelegt;
  try {
    const rumpf = { form, sprache: getUiState().locale === "en" ? "en" : "de" };
    const entwurf = entwurfVon(form);
    if (entwurf !== undefined) rumpf.entwurf = entwurf;
    const auswahl = auswahlVon(ziel, form);
    if (auswahl) rumpf.auswahl = auswahl;
    angelegt = await api.post("/api/ki/bezug", rumpf);
  } catch (e) {
    if (lokal !== zustand) return;
    verlauf.appendChild(el("div", { class: "tc-ki-fehler", role: "alert" },
      e.status === 409 ? t("ui.ki.chat.off", "Die KI ist ausgeschaltet.") : (e.message || String(e))));
    return;
  }
  if (lokal !== zustand) return;   // inzwischen geschlossen
  zustand.gespraechId = angelegt.gespraech_id;
  zustand.bezugId = angelegt.bezug_id;
  fenster.dataset.bezugId = angelegt.bezug_id;
  // Ohne nutzbares Angebot: die lokalen Informationen zum Bezug (Plan 5.6).
  // Bei einem Befehl des Live Editors immer: sein Hilfetext ist die Auskunft, auch ohne Frage.
  if (!kiNutzbar || angelegt.aufgeloest?.art === "live_befehl") {
    const info = lokaleInfo(angelegt.aufgeloest);
    if (info) fenster.insertBefore(info, fragen);
  }

  const frage = (text) => {
    if (!text || zustand.laufend) return;
    // Der Bezug steht in der ersten Nachricht; danach kennt ihn das Gespraech.
    fenster.querySelector("[data-lokal-info]")?.removeAttribute("open");
    zeigePerson(verlauf, text, zustand.gefragt ? "" : form);
    const antwort = neueAntwort(verlauf);
    zustand.laufend = stelleFrage({
      text, gespraechId: zustand.gespraechId, bezugId: zustand.gefragt ? "" : zustand.bezugId, antwort,
      onGespraech: (id) => { zustand.gespraechId = id; },
      onFertig: () => { zustand.laufend = null; },
    });
    zustand.gefragt = true;
    eingabe.value = "";
  };
  for (const text of schnellfragen(form.startsWith("live:") && /:(bild|befehl)$/.test(form) ? `live_${form.slice(form.lastIndexOf(":") + 1)}` : bezugArt(form))) {
    fragen.appendChild(el("button", { class: "tc-btn tc-btn-sm", type: "button", "data-schnellfrage": "", onclick: () => frage(text) }, text));
  }
  eingabe.disabled = false;
  eingabe.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); frage(eingabe.value.trim()); }
  });
  fenster.appendChild(el("div", { class: "tc-flex tc-gap-2 tc-mt-2 tc-ki-lokal-knoepfe" },
    // Im Live Editor liegt das Chatfenster unter dem Editor; das Gespräch bleibt in diesem Fenster.
    bezugArt(form) === "live" ? null : el("button", {
      class: "tc-btn tc-btn-sm tc-btn-primary", type: "button", "data-lokal-chat": "",
      onclick: () => {
        // Das Gespraech geht ins globale Fenster; ohne gestellte Frage wartet dort der Bezug als Chip.
        const uebergabe = { gespraechId: zustand.gespraechId, bezug: zustand.gefragt ? null : { bezug_id: zustand.bezugId, form } };
        lokal = null;
        fenster.remove();
        oeffneChat(uebergabe);
      },
    }, t("ui.ki.point.to_chat", "Im Chat fortsetzen")),
    el("button", {
      class: "tc-btn tc-btn-sm", type: "button", "data-lokal-freigabe": "",
      title: t("ui.ki.point.share_title", "Ein MCP-Client darf diese Stelle 15 Minuten lang mit tc_kontext lesen."),
      onclick: async () => {
        try {
          const r = await api.post(`/api/ki/bezug/${encodeURIComponent(zustand.bezugId)}/freigabe`, {});
          const bis = new Date(r.laeuft_ab);
          freigabe.replaceChildren(
            t("ui.ki.point.shared", "Für MCP freigegeben bis {time}. Kennung:", { time: bis.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" }) }),
            " ", el("code", { class: "tc-mono", "data-freigabe-id": "" }, r.bezug_id),
          );
        } catch (e) {
          freigabe.textContent = e.message || String(e);
        }
      },
    }, t("ui.ki.point.share", "Für MCP freigeben")),
  ));
  eingabe.focus();
}

function nimm(ziel) {
  const form = ziel.getAttribute("data-bezug");
  umschalteZeigen(false);
  if (form) oeffneLokal(ziel, form);
}

/** Faengt Maus-Ereignisse ab, solange das Werkzeug an ist: kein Feld wird bearbeitet, kein Link geoeffnet. */
function abfangen(e) {
  if (!an) return;
  if (e.target instanceof Element && e.target.closest(FREI)) return;
  e.preventDefault();
  e.stopImmediatePropagation();
  if (e.type !== "click") return;
  const ziel = e.target instanceof Element ? e.target.closest("[data-bezug]") : null;
  if (ziel) nimm(ziel);
}

function einrichten() {
  if (eingerichtet) return;
  eingerichtet = true;
  for (const typ of ["pointerdown", "mousedown", "mouseup", "click", "dblclick", "contextmenu"]) {
    document.addEventListener(typ, abfangen, true);
  }
  document.addEventListener("mousemove", (e) => {
    if (!an) return;
    setzeRahmen(e.target instanceof Element && !e.target.closest(FREI) ? e.target.closest("[data-bezug]") : null);
  }, true);
  document.addEventListener("scroll", () => { if (an) setzeRahmen(null); }, true);
  document.addEventListener("keydown", (e) => {
    // Alt+Z ueber die Taste, nicht das Zeichen: Am Mac ergibt ⌥Z ein anderes Zeichen.
    if (e.altKey && !e.ctrlKey && !e.metaKey && e.code === "KeyZ") {
      e.preventDefault();
      zeigenKnopf();
    } else if (e.key === "Escape" && an) {
      e.preventDefault();
      e.stopImmediatePropagation();
      umschalteZeigen(false);
    } else if (e.key === "Escape" && lokal) {
      schliesseLokal();
    }
  }, true);
}

/** Schaltet das Werkzeug; ohne Argument wechselt es. */
export function umschalteZeigen(soll) {
  einrichten();
  const neu = soll === undefined ? !an : Boolean(soll);
  if (neu === an || (neu && kiAus)) return;
  an = neu;
  document.body.classList.toggle("tc-zeigen-an", an);
  document.getElementById("ki-zeigen-knopf")?.setAttribute("aria-pressed", an ? "true" : "false");
  if (an) {
    pruefeKi();   // der Modus kann sich seit dem Laden geändert haben
    schliesseLokal();
    rahmen = rahmen || document.body.appendChild(el("div", { class: "tc-zeigen-rahmen", hidden: true }));
    leiste = document.body.appendChild(el("div", { class: "tc-zeigen-leiste", role: "status", "data-zeigen-frei": "" },
      el("span", {}, t("ui.ki.point.hint", "Zeige auf eine Stelle und klicke: Parameter, Lauf, Phase, Logzeile, Artefakt oder Scan-Wert. Escape beendet.")),
      el("button", { class: "tc-btn tc-btn-sm", type: "button", onclick: () => umschalteZeigen(false) }, t("ui.ki.point.end", "Beenden")),
    ));
  } else {
    leiste?.remove();
    leiste = null;
    if (rahmen) rahmen.hidden = true;
  }
}

/** Der Knopf und die Taste der Person: Ausschalten geht immer, Einschalten nur mit einer nutzbaren KI (sonst der Hinweis). */
export function zeigenKnopf() {
  if (an) umschalteZeigen(false); else mitKi(() => umschalteZeigen(true));
}

export function zeigenAn() {
  return an;
}

/** Richtet die Taste Alt+Z ein; main.js ruft das einmal beim Start. */
export function initZeigen() {
  einrichten();
  pruefeKi();
  // Die Seite „KI & MCP“ meldet jede gespeicherte Änderung.
  window.addEventListener("tc-ki-einstellungen", (e) => uebernimmKi(e.detail));
}
