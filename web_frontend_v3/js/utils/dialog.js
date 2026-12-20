// js/utils/dialog.js – Rückfragen, Meldungen und kurze Eingaben als Dialog im Aussehen der App
// statt als Dialog des Browsers. Jeder liefert ein Promise; es liegt über allem, auch über dem
// Live Image Editor.

import { el } from "./dom.js";
import { t } from "../i18n/i18n.js";

function zeige({ titel = "", text = "", ok, abbrechen, feld = null }) {
  return new Promise((fertig) => {
    let overlay = null;
    const vorher = document.activeElement;
    const ende = (wert) => {
      overlay.remove();
      if (vorher instanceof HTMLElement && document.contains(vorher)) vorher.focus();
      fertig(wert);
    };
    const eingabe = feld === null ? null : el("input", {
      class: "tc-input", type: "text", value: feld, "data-dialog-eingabe": "", "aria-label": text, style: { width: "100%" },
    });
    const ja = () => ende(eingabe ? eingabe.value : true);
    const nein = () => ende(eingabe ? null : false);
    const okKnopf = el("button", { class: "tc-btn tc-btn-primary", type: "button", "data-dialog-ok": "", onclick: ja },
      ok || t("ui.dialog.ok", "OK"));
    overlay = el("div", {
      class: "tc-modal-overlay tc-dialog", "data-zeigen-frei": "", role: "dialog", "aria-modal": "true", "aria-label": titel || text,
      onclick: (e) => { if (e.target === overlay) nein(); },
      onkeydown: (e) => {
        if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); nein(); }
        else if (e.key === "Enter" && eingabe && e.target === eingabe) { e.preventDefault(); ja(); }
      },
    },
      el("div", { class: "tc-modal" },
        titel ? el("div", { class: "tc-modal-header" }, el("div", { class: "tc-modal-title" }, titel)) : null,
        el("div", { class: "tc-modal-body" }, el("div", { class: "tc-dialog-text" }, text), eingabe),
        el("div", { class: "tc-modal-footer" },
          abbrechen === null ? null : el("button", { class: "tc-btn", type: "button", "data-dialog-abbrechen": "", onclick: nein },
            abbrechen || t("ui.dialog.cancel", "Abbrechen")),
          okKnopf,
        ),
      ),
    );
    document.body.appendChild(overlay);
    (eingabe || okKnopf).focus();
  });
}

/** Rückfrage: true bei OK, false bei Abbrechen, Escape oder Klick daneben. */
export function frage(text, opts = {}) {
  return zeige({ text, ...opts });
}

/** Meldung mit einem Knopf. */
export function meldung(text, opts = {}) {
  return zeige({ text, ...opts, abbrechen: null });
}

/** Kurze Eingabe: der Text, oder null bei Abbrechen. */
export function eingabeDialog(text, vorgabe = "", opts = {}) {
  return zeige({ text, ...opts, feld: vorgabe });
}
