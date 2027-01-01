// js/components/header.js – Top-Bar mit Logo, Tabs, Status, Locale, Theme-Toggle

import { el } from "../utils/dom.js";
import { api } from "../api/client.js";
import { getUiState, setUiState } from "../state/ui-state.js";
import { t } from "../i18n/i18n.js";
import { createGuardrailSummary } from "./guardrail-badges.js";
import { chatKnopf } from "../ki/chat.js";
import { zeigenKnopf } from "../ki/zeigen.js";

export function createHeader(onTabChange) {
  const ui = getUiState();

  const header = el("header", { class: "tc-header" },
    el("div", { class: "tc-header-logo" }, "Tile Compile"),
    el("div", { class: "tc-header-tabs tc-tabs", id: "header-tabs", role: "tablist" },
      createTab("processing", t("ui.tab.processing", "Processing"), ui.activeTab === "processing", onTabChange),
      createTab("tools", t("ui.tab.tools", "Tools"), ui.activeTab === "tools", onTabChange),
      createTab("history", t("ui.tab.history", "History"), ui.activeTab === "history", onTabChange),
    ),
    el("div", { class: "tc-header-right" },
      createNewUiLink(),
      el("div", { class: "tc-header-status" },
        createGuardrailSummary(),
      ),
      el("div", { class: "tc-header-ki" },
        el("button", {
          class: "tc-btn tc-btn-sm", id: "ki-chat-knopf", type: "button", "aria-pressed": "false",
          title: t("ui.ki.chat.open_title", "KI-Chat öffnen oder schließen (Alt+K)"),
          onclick: () => chatKnopf(),
        }, "\u2726 " + t("ui.ki.chat.open", "KI")),
        el("button", {
          class: "tc-btn tc-btn-sm", id: "ki-zeigen-knopf", type: "button", "aria-pressed": "false", "data-zeigen-frei": "",
          title: t("ui.ki.point.title_button", "KI an einer Stelle fragen: Werkzeug einschalten, dann auf die Stelle klicken (Alt+Z)"),
          // Die Markierung in Log oder Report bleibt beim Druecken des Knopfs stehen.
          onmousedown: (e) => e.preventDefault(),
          onclick: () => zeigenKnopf(),
        }, "\u2726 " + t("ui.ki.point.button", "Zeigen")),
      ),
      el("div", { class: "tc-locale-switch" },
        el("button", {
          class: `tc-locale-btn${ui.locale === "de" ? " active" : ""}`,
          onclick: () => {
            if (getUiState().locale !== "de") {
              setUiState({ locale: "de" });
              window.location.reload();
            }
          },
        }, "DE"),
        el("span", { class: "tc-locale-sep" }, "|"),
        el("button", {
          class: `tc-locale-btn${ui.locale === "en" ? " active" : ""}`,
          onclick: () => {
            if (getUiState().locale !== "en") {
              setUiState({ locale: "en" });
              window.location.reload();
            }
          },
        }, "EN"),
      ),
      el("button", {
        class: "tc-theme-toggle",
        title: t("ui.theme.toggle", "Theme wechseln"),
        onclick: () => toggleTheme(),
      }, getUiState().theme === "dark" ? "\u2600" : "\u263d"),
    ),
  );

  return header;
}

/** The way to the new interface, shown once it is known to be installed. */
function createNewUiLink() {
  const href = api.httpUrl("/ui/");
  const link = el("a", { class: "tc-header-new-ui", href, hidden: true }, t("ui.header.new_ui", "Neue Oberfläche"));
  fetch(href, { method: "HEAD" }).then((response) => { link.hidden = !response.ok; }, () => {});
  return link;
}

export function updateActiveTab(tabId) {
  const bar = document.getElementById("header-tabs");
  if (!bar) return;
  for (const btn of bar.querySelectorAll(".tc-tab")) {
    const active = btn.getAttribute("data-tab") === tabId;
    btn.classList.toggle("active", active);
    btn.setAttribute("aria-selected", active ? "true" : "false");
  }
}

function createTab(id, label, active, onTabChange) {
  return el("button", {
    class: `tc-tab${active ? " active" : ""}`,
    "data-tab": id,
    role: "tab",
    "aria-selected": active ? "true" : "false",
    onclick: () => {
      updateActiveTab(id);
      setUiState({ activeTab: id });
      onTabChange(id);
    },
  }, label);
}

function toggleTheme() {
  const current = getUiState().theme;
  const next = current === "dark" ? "light" : "dark";
  setUiState({ theme: next });
  document.documentElement.setAttribute("data-theme", next);
  const btn = document.querySelector(".tc-theme-toggle");
  if (btn) btn.textContent = next === "dark" ? "\u2600" : "\u263d";
}
