// js/ki/hinweis.js – die Knöpfe der KI (Chat, Zeigen) prüfen vor dem Öffnen, ob die KI an ist und
// ein Angebot mit Modell nutzbar ist. Wenn nicht, sagt ein Dialog, was fehlt, und führt zu den
// Einstellungen.

import { api } from "../api/client.js";
import { frage } from "../utils/dialog.js";
import { t } from "../i18n/i18n.js";
import { goToSubTab } from "../utils/navigation.js";
import { angebotNutzbar } from "./strom.js";

/** Zeigt den Hinweis; `grund` ist "aus" oder "ohne-angebot". */
export async function zeigeKiHinweis(grund) {
  const text = grund === "aus"
    ? t("ui.ki.inactive.off", "Die KI ist ausgeschaltet. Schalte sie unter Tools → KI & MCP ein und wähle dort ein Angebot und ein Modell.")
    : t("ui.ki.inactive.no_offering", "Es ist kein nutzbares KI-Angebot gewählt. Wähle unter Tools → KI & MCP ein Angebot und ein Modell und trage den Key ein.");
  const zu = await frage(text, {
    titel: t("ui.ki.inactive.title", "KI ist nicht aktiv"),
    ok: t("ui.ki.inactive.settings", "Zu den Einstellungen"),
  });
  if (zu) goToSubTab("tools", "ki-mcp");
}

/**
 * Führt `aktion` aus, wenn die KI an ist und ein Angebot nutzbar ist; sonst zeigt es den Hinweis.
 * Ein Backend, das die Einstellungen nicht liefert, hält nichts auf: Die Antwort meldet dann, was fehlt.
 */
export async function mitKi(aktion) {
  let einstellungen = null;
  try { einstellungen = await api.get("/api/ki/einstellungen"); } catch { /* altes Backend */ }
  if (einstellungen && einstellungen.modus_wirksam === "aus") { zeigeKiHinweis("aus"); return; }
  if (einstellungen && !angebotNutzbar(einstellungen)) { zeigeKiHinweis("ohne-angebot"); return; }
  aktion();
}
