// js/ki/strom.js – eine Frage an /ws/ki und die Anzeige ihrer Antwort
// (docs/api/ki_mcp_contract_de.md, Abschnitt 3). Das Chatfenster und das lokale Fenster des
// Zeige-Werkzeugs benutzen beide diese Teile.

import { api } from "../api/client.js";
import { el } from "../utils/dom.js";
import { t } from "../i18n/i18n.js";
import { getUiState } from "../state/ui-state.js";

/** Art eines Bezugs: der Teil der Form vor dem ersten Doppelpunkt. */
export function bezugArt(form) {
  return String(form || "").split(":")[0];
}

/**
 * Text einer Fehlermeldung des Backends. Das Backend schreibt deutsch; bei englischer Oberfläche
 * steht für die bekannten Codes der englische Text, sonst die Meldung des Backends.
 */
export function fehlerText(code, meldung) {
  if (getUiState().locale !== "en" || !code) return meldung || code || "";
  return t(`ui.ki.error.${code}`, meldung || code);
}

/** Lesbarer Name eines Bezugs fuer den Chip. */
export function bezugName(form) {
  const text = String(form || "");
  const art = bezugArt(text);
  const rest = text.slice(art.length + 1);
  if (art === "config") return t("ui.ki.ref.config", "Parameter {name}", { name: rest });
  if (art === "lauf") return t("ui.ki.ref.run", "Lauf {name}", { name: rest });
  if (art === "phase") {
    const i = rest.lastIndexOf(":");
    return t("ui.ki.ref.phase", "Phase {phase} ({run})", { phase: rest.slice(i + 1), run: rest.slice(0, i) });
  }
  if (art === "log") return t("ui.ki.ref.log", "Logzeile ({run})", { run: rest.slice(0, rest.lastIndexOf(":")) });
  if (art === "artefakt") {
    const i = rest.indexOf(":");
    return t("ui.ki.ref.artifact", "Artefakt {name}", { name: rest.slice(i + 1) });
  }
  if (art === "scan") return t("ui.ki.ref.scan", "Scan-Kennzahl {name}", { name: rest });
  if (art === "live") {
    const ende = rest.slice(rest.lastIndexOf(":") + 1);
    if (ende === "bild") return t("ui.ki.ref.liveImage", "Live-Editor-Bild");
    if (ende === "befehl") return t("ui.ki.ref.liveCommand", "Live-Editor-Befehl");
    const index = Number(ende);
    return t("ui.ki.ref.live", "Live-Editor-Schritt {n}", { n: Number.isInteger(index) ? index + 1 : "?" });
  }
  return text;
}

/** Chip eines Bezugs; mit `onRemove` bekommt er einen Knopf zum Entfernen. */
export function bezugChip(form, onRemove) {
  const chip = el("span", { class: "tc-ki-chip", "data-form": form, title: form }, bezugName(form));
  if (onRemove) {
    chip.appendChild(el("button", {
      class: "tc-ki-chip-x", type: "button",
      "aria-label": t("ui.ki.ref.remove", "Bezug entfernen"),
      title: t("ui.ki.ref.remove", "Bezug entfernen"),
      onclick: onRemove,
    }, "×"));
  }
  return chip;
}

function haengeAn(ziel, knoten) {
  ziel.appendChild(knoten);
  ziel.scrollTop = ziel.scrollHeight;
  return knoten;
}

/** Nachricht der Person. */
export function zeigePerson(ziel, text, form) {
  const node = el("div", { class: "tc-ki-nachricht tc-ki-person" });
  if (form) node.appendChild(bezugChip(form));
  node.appendChild(el("div", { class: "tc-ki-text" }, text));
  return haengeAn(ziel, node);
}

function formatKosten(kosten, waehrung) {
  if (typeof kosten !== "number") return t("ui.ki.chat.cost_unknown", "Kosten unbekannt");
  return `${kosten < 0.01 ? kosten.toFixed(4) : kosten.toFixed(2)} ${waehrung || "USD"}`;
}

/** Vorschlagskarte (Vertrag 6.2). Erst der Klick auf „Anwenden" fuehrt aus, genau einmal. */
function einmalId() {
  if (globalThis.crypto?.randomUUID) return globalThis.crypto.randomUUID();
  return `e_${Date.now().toString(16)}_${Math.random().toString(16).slice(2)}${Math.random().toString(16).slice(2)}`;
}

function karteEl(karte, gespeichert = false) {
  // Eine Kennung je Karte: Kommt dieselbe Bestaetigung zweimal an, fuehrt das Backend sie einmal aus.
  const einmal_id = einmalId();
  const ergebnis = el("div", { class: "tc-ki-karte-ergebnis tc-text-sm", role: "status" });
  const anwenden = el("button", { class: "tc-btn tc-btn-primary tc-btn-sm", type: "button", "data-karte-anwenden": karte.karte_id },
    t("ui.ki.card.apply", "Anwenden"));
  const verwerfen = el("button", { class: "tc-btn tc-btn-sm", type: "button", "data-karte-verwerfen": karte.karte_id },
    t("ui.ki.card.dismiss", "Verwerfen"));
  const erledigt = () => { anwenden.disabled = true; verwerfen.disabled = true; };
  const rufe = async (aktion, fertigText) => {
    erledigt();   // vor der Anfrage: Ein zweiter Klick sendet nichts mehr.
    try {
      const antwort = await api.post(`/api/ki/karten/${encodeURIComponent(karte.karte_id)}/${aktion}`,
        aktion === "anwenden" ? { einmal_id } : {});
      ergebnis.textContent = antwort?.meldung || fertigText;
      node.classList.add(aktion === "anwenden" ? "tc-ki-karte-angewendet" : "tc-ki-karte-verworfen");
    } catch (e) {
      ergebnis.textContent = t("ui.ki.card.failed", "Nicht ausgeführt: {message}", { message: e.message || String(e) });
      node.classList.add("tc-ki-karte-fehler");
    }
  };
  anwenden.addEventListener("click", () => rufe("anwenden", t("ui.ki.card.applied", "Angewendet.")));
  verwerfen.addEventListener("click", () => rufe("verwerfen", t("ui.ki.card.dismissed", "Verworfen.")));
  const node = el("div", { class: "tc-ki-karte", "data-karte": karte.karte_id },
    el("div", { class: "tc-ki-karte-titel" }, karte.titel || karte.werkzeug || ""),
    karte.ziel?.name ? el("div", { class: "tc-text-sm tc-text-muted" }, `${karte.ziel.art || ""}: ${karte.ziel.name}`) : null,
    karte.diff ? el("pre", { class: "tc-ki-karte-diff" }, karte.diff) : null,
    el("div", { class: "tc-flex tc-gap-2 tc-mt-2" }, anwenden, verwerfen),
    ergebnis,
  );
  if (gespeichert) {
    // Nach dem Neuladen zeigt die Karte, was aus ihr geworden ist; nur eine wartende bleibt bedienbar.
    erledigt();
    api.get(`/api/ki/karten/${encodeURIComponent(karte.karte_id)}`).then((stand) => {
      const zustand = stand?.zustand || "";
      if (zustand === "wartet") { anwenden.disabled = false; verwerfen.disabled = false; return; }
      const texte = {
        angewendet: t("ui.ki.card.applied", "Angewendet."),
        verworfen: t("ui.ki.card.dismissed", "Verworfen."),
        abgelaufen: t("ui.ki.card.expired", "Abgelaufen."),
        laeuft: t("ui.ki.card.running", "Wird angewendet …"),
      };
      ergebnis.textContent = texte[zustand] || "";
      if (zustand === "angewendet") node.classList.add("tc-ki-karte-angewendet");
      else if (zustand === "verworfen" || zustand === "abgelaufen") node.classList.add("tc-ki-karte-verworfen");
    }).catch(() => { ergebnis.textContent = t("ui.ki.card.expired", "Abgelaufen."); });
  }
  return node;
}

/**
 * Antwortblock, der die Nachrichten aus /ws/ki aufnimmt: Text als Stream, Werkzeugaufrufe
 * eingeklappt, Karten, Verbrauchszeile, Fehler.
 */
// Die wenigen Auszeichnungen, die Modelle von sich aus schreiben: **fett**,
// `Code` und Überschriften. Alles andere bleibt Text, es entsteht kein HTML
// aus der Antwort.
export function auszeichnung(text) {
  const knoten = [];
  const zeilen = String(text).split("\n");
  zeilen.forEach((zeile, i) => {
    const kopf = /^#{1,6}\s+(.*)$/.exec(zeile);
    const inhalt = kopf ? kopf[1] : zeile;
    const teile = [];
    const muster = /\*\*([^*\n]+)\*\*|`([^`\n]+)`/g;
    let ende = 0, m;
    while ((m = muster.exec(inhalt))) {
      if (m.index > ende) teile.push(inhalt.slice(ende, m.index));
      teile.push(m[1] !== undefined ? el("strong", {}, m[1]) : el("code", { class: "tc-mono" }, m[2]));
      ende = m.index + m[0].length;
    }
    if (ende < inhalt.length) teile.push(inhalt.slice(ende));
    if (kopf) knoten.push(el("strong", {}, ...teile)); else knoten.push(...teile);
    if (i < zeilen.length - 1) knoten.push("\n");
  });
  return knoten;
}

export function neueAntwort(ziel) {
  const kopf = el("div", { class: "tc-ki-kopf" });
  const node = el("div", { class: "tc-ki-nachricht tc-ki-antwort", "aria-live": "polite" }, kopf);
  let textEl = null;
  const aufrufe = new Map();
  const summe = { eingabe: 0, ausgabe: 0, kosten: 0, kostenBekannt: true, runden: 0 };
  let verbrauchEl = null;
  let roh = "";
  haengeAn(ziel, node);
  const rolle = () => { ziel.scrollTop = ziel.scrollHeight; };

  return {
    el: node,
    quelle(quelle) {
      node.dataset.quelle = quelle;
      if (quelle === "lokal" && !kopf.firstChild) {
        kopf.appendChild(el("span", { class: "tc-badge", title: t("ui.ki.chat.local_title", "Vom Programm selbst, ohne Modell") },
          t("ui.ki.chat.local", "lokal")));
      }
    },
    text(stueck) {
      if (!textEl) { textEl = node.appendChild(el("div", { class: "tc-ki-text" })); roh = ""; }
      roh += stueck;
      textEl.replaceChildren(...auszeichnung(roh));
      rolle();
    },
    aufruf(n) {
      textEl = null;   // Text nach einem Aufruf steht unter ihm
      const status = el("span", { class: "tc-ki-aufruf-status" }, "…");
      const kurz = typeof n.kurz === "string" ? n.kurz : JSON.stringify(n.kurz ?? {});
      const inhalt = el("pre", { class: "tc-ki-aufruf-inhalt" }, kurz);
      const details = el("details", { class: "tc-ki-aufruf", "data-aufruf": n.aufruf_id || "" },
        el("summary", {}, el("span", { class: "tc-mono" }, n.werkzeug || ""), " ", status),
        inhalt,
      );
      aufrufe.set(n.aufruf_id, { status, inhalt, details });
      node.appendChild(details);
      rolle();
    },
    ergebnis(n) {
      const a = aufrufe.get(n.aufruf_id);
      if (!a) return;
      a.status.textContent = n.ok ? "✓" : `✗ ${n.code || ""}`;
      a.details.classList.toggle("tc-ki-aufruf-fehler", !n.ok);
      if (n.kurz) a.inhalt.append(`\n→ ${typeof n.kurz === "string" ? n.kurz : JSON.stringify(n.kurz)}`);
    },
    karte(n, gespeichert = false) {
      textEl = null;
      node.appendChild(karteEl(n, gespeichert));
      rolle();
    },
    verbrauch(n) {
      summe.runden += 1;
      // Was aus dem Cache kommt oder hineingeht, ist auch Eingabe.
      summe.eingabe += Number(n.eingabe_tokens || 0) + Number(n.cache_schreiben_tokens || 0) + Number(n.cache_lesen_tokens || 0);
      summe.ausgabe += Number(n.ausgabe_tokens || 0);
      if (typeof n.kosten === "number") summe.kosten += n.kosten; else summe.kostenBekannt = false;
      if (!verbrauchEl) verbrauchEl = el("div", { class: "tc-ki-verbrauch tc-text-sm tc-text-muted" });
      verbrauchEl.textContent = t("ui.ki.chat.usage", "{in} Tokens Eingabe, {out} Tokens Ausgabe, {cost}", {
        in: summe.eingabe, out: summe.ausgabe,
        cost: formatKosten(summe.kostenBekannt ? summe.kosten : null, n.waehrung),
      });
      node.appendChild(verbrauchEl);   // bleibt die letzte Zeile des Blocks
    },
    fehler(n) {
      node.appendChild(el("div", { class: "tc-ki-fehler", role: "alert", "data-code": n.code || "" },
        fehlerText(n.code, n.meldung) || t("ui.ki.chat.failed", "Die Antwort ist fehlgeschlagen.")));
      rolle();
    },
    fertig(grund) {
      node.dataset.fertig = grund || "";
      const hinweis = {
        abgeschnitten: t("ui.ki.chat.end.cut", "Die Antwort wurde an der Längengrenze abgeschnitten."),
        abbruch: t("ui.ki.chat.end.stopped", "Abgebrochen."),
        runden_grenze: t("ui.ki.chat.end.rounds", "Die Grenze der Werkzeugrunden ist erreicht."),
        abgelehnt: t("ui.ki.chat.end.refused", "Das Modell hat die Antwort abgelehnt."),
      }[grund];
      if (hinweis) node.appendChild(el("div", { class: "tc-text-sm tc-text-muted" }, hinweis));
      if (verbrauchEl) node.appendChild(verbrauchEl);
      rolle();
    },
  };
}

/** Ob das gewählte Angebot nutzbar ist: Modell gewählt, Key vorhanden oder nicht nötig. */
export function angebotNutzbar(einstellungen) {
  const wahl = einstellungen?.wahl || {};
  const angebot = (einstellungen?.angebote || []).find(a => a.kennung === wahl.angebot);
  const key = einstellungen?.keys?.[wahl.angebot]?.zustand;
  return Boolean(angebot && wahl.modell && (angebot.key_noetig === false || (key && key !== "fehlt")));
}

/**
 * Stellt eine Frage auf einer eigenen Verbindung. `bereich: "live_editor"` mit `sitzung`
 * beschränkt das Modell auf das Werkzeug des Live Editors (Vertrag 4.5). Die Nachrichten gehen an `antwort`
 * (von `neueAntwort`). `onGespraech(id)` meldet die Kennung, `onFertig(grund)` das Ende,
 * genau einmal. Liefert `{abbrechen}`.
 */
export function stelleFrage({ text, gespraechId = "", bezugId = "", bereich = "", sitzung = "", antwort, onGespraech, onFertig }) {
  let beendet = false;
  const ende = (grund) => {
    if (beendet) return;
    beendet = true;
    antwort.fertig(grund);
    onFertig?.(grund);
  };
  let socket;
  try {
    socket = new WebSocket(api.wsUrl("/ws/ki"));
  } catch {
    antwort.fehler({ code: "KEINE_VERBINDUNG", meldung: t("ui.ki.chat.no_connection", "Keine Verbindung zur KI. Ist sie ausgeschaltet?") });
    ende("fehler");
    return { abbrechen() {} };
  }
  socket.onmessage = (ev) => {
    let n;
    try { n = JSON.parse(ev.data); } catch { return; }
    if (n.typ === "bereit") {
      socket.send(JSON.stringify({
        typ: "frage", text, gespraech_id: gespraechId, bezug_id: bezugId,
        sprache: getUiState().locale === "en" ? "en" : "de",
        ...(bereich ? { bereich } : {}),
        ...(sitzung ? { sitzung } : {}),
      }));
    } else if (n.typ === "gespraech") {
      antwort.quelle(n.quelle);
      onGespraech?.(n.gespraech_id);
    } else if (n.typ === "text") antwort.text(n.text || "");
    else if (n.typ === "werkzeug_aufruf") antwort.aufruf(n);
    else if (n.typ === "werkzeug_ergebnis") {
      antwort.ergebnis(n);
      // Ein Auftrag an die Oberfläche (etwa: der Live Editor führt einen Befehl aus).
      if (n.oberflaeche && typeof n.oberflaeche === "object") window.dispatchEvent(new CustomEvent("tc-ki-oberflaeche", { detail: n.oberflaeche }));
    }
    else if (n.typ === "karte") antwort.karte(n);
    else if (n.typ === "verbrauch") antwort.verbrauch(n);
    else if (n.typ === "fehler") antwort.fehler(n);
    else if (n.typ === "fertig") {
      ende(n.grund);
      socket.close();
    }
  };
  socket.onclose = () => {
    if (beendet) return;
    // Ohne `fertig` geschlossen: abgelehnt (KI aus, fremder Ursprung) oder abgerissen.
    antwort.fehler({ code: "KEINE_VERBINDUNG", meldung: t("ui.ki.chat.no_connection", "Keine Verbindung zur KI. Ist sie ausgeschaltet?") });
    ende("fehler");
  };
  return {
    abbrechen() {
      if (!beendet && socket.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ typ: "abbruch" }));
    },
  };
}

/** Zeigt ein gespeichertes Gespraech (GET /api/ki/gespraeche/<id>). */
export function zeigeGespeichert(ziel, gespraech) {
  let antwort = null;
  for (const nachricht of gespraech?.nachrichten || []) {
    const teile = Array.isArray(nachricht.teile) ? nachricht.teile : [];
    if (nachricht.rolle === "person") {
      const bezug = teile.find(teil => teil.bezug_id);
      const text = teile.filter(teil => teil.typ === "text" && !teil.bezug_id && !teil.notiz).map(teil => teil.text || "").join("");
      zeigePerson(ziel, text, bezug?.form);
      antwort = null;
    } else if (nachricht.rolle === "modell") {
      // Die Runden einer Antwort stehen in einem Block, wie beim Stream.
      if (!antwort) { antwort = neueAntwort(ziel); antwort.quelle(nachricht.quelle || "modell"); }
      for (const teil of teile) {
        if (teil.typ === "text") antwort.text(teil.text || "");
        else if (teil.typ === "werkzeug_aufruf") antwort.aufruf({ aufruf_id: teil.aufruf_id, werkzeug: teil.werkzeug, kurz: teil.eingabe });
      }
    } else if (nachricht.rolle === "werkzeug" && antwort) {
      for (const teil of teile) {
        if (teil.typ !== "werkzeug_ergebnis") continue;
        antwort.ergebnis({ aufruf_id: teil.aufruf_id, ok: teil.ok !== false, code: teil.code });
        for (const karte of gespraech.karten || []) {
          if (karte.aufruf_id === teil.aufruf_id) antwort.karte(karte, true);
        }
      }
    }
  }
  ziel.scrollTop = ziel.scrollHeight;
}
