// js/components/guardrail-badges.js – Guardrail-Status-Badges in Sub-Tab-Leiste, und alle zusammen im Kopf

import { el } from "../utils/dom.js";
import { badgeClass, GUARDRAILS, guardrailSummary } from "../utils/guardrails.js";
import { t } from "../i18n/i18n.js";

const DOT = "\u25cf";

export function createGuardrailBadges(statuses = {}) {
  const wrapper = el("div", { class: "tc-guardrail-badges" });
  for (const g of GUARDRAILS) {
    wrapper.appendChild(el("span", { class: badgeClass(statuses[g.id]), "data-guardrail": g.id }, `${DOT} ${g.label}`));
  }
  return wrapper;
}

/** The one badge of the header: unknown until the backend has answered. */
export function createGuardrailSummary() {
  return showSummary(el("span", { "data-guardrail-summary": "" }), guardrailSummary(null));
}

function showSummary(badge, { status, open }) {
  const words = {
    ok: t("ui.badge.guardrails_ok", "Guardrails OK"),
    check: t("ui.badge.guardrails_check", "Guardrails: {count} offen", { count: open.length }),
    error: t("ui.badge.guardrails_error", "Guardrails: Fehler"),
    unknown: t("ui.badge.guardrails_unknown", "Guardrails unbekannt"),
  };
  badge.className = badgeClass(status);
  badge.textContent = `${DOT} ${words[status]}`;
  badge.title = open.join(", ");
  return badge;
}

/** `answer`: of /api/guardrails, null when there is none. */
export function updateGuardrailBadges(answer) {
  const statuses = Object.fromEntries((answer?.checks || []).map(({ id, status }) => [id, status]));
  for (const g of GUARDRAILS) {
    const badge = document.querySelector(`[data-guardrail="${g.id}"]`);
    if (badge) badge.className = badgeClass(statuses[g.id]);
  }
  const summary = document.querySelector("[data-guardrail-summary]");
  if (summary) showSummary(summary, guardrailSummary(answer));
}
