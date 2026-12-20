// js/state/altbestand.js – removes what the removed AI integration left in the browser's storage.
//
// Runs on every page start, before a store reads its saved state (state/store.js calls it once
// when it is loaded). It has no marker: every step only removes what is there.

// Whole entries of stores that no longer exist. `gui3.ai-state` held an API key in plain text.
const REMOVED_KEYS = ["gui3.ai-state", "gui3.ai-config", "gui3.run-chat", "gui3.feature-flags", "gui3.assistant-dock"];

// Fields of stores that still exist.
const REMOVED_FIELDS = {
  "gui3.ui-state": ["paramView", "jevObjectClass", "jevLockedPathsText", "jevProposalIds"],
  "gui3.config-state": ["jevAppliedProposalId", "jevSavedProposalId", "loadedConfigSha256"],
};

function isPlainObject(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/**
 * Cleans `storage` (a Storage like `localStorage`) and returns the keys it removed or rewrote.
 * A missing or blocked storage and entries that are not JSON objects are left alone.
 */
export function raeumeAltbestand(storage) {
  const changed = [];
  if (!storage) return changed;

  for (const key of REMOVED_KEYS) {
    try {
      if (storage.getItem(key) === null) continue;
      storage.removeItem(key);
      changed.push(key);
    } catch {
      // Blocked storage: nothing to do for this key.
    }
  }

  for (const [key, fields] of Object.entries(REMOVED_FIELDS)) {
    try {
      const raw = storage.getItem(key);
      if (raw === null) continue;
      const state = JSON.parse(raw);
      if (!isPlainObject(state)) continue;
      let dirty = false;
      for (const field of fields) {
        if (field in state) { delete state[field]; dirty = true; }
      }
      // The sub-tab "AI & API" is gone; the tools tab opens its first page again.
      if (key === "gui3.ui-state" && isPlainObject(state.activeSubTab) && state.activeSubTab.tools === "ai-settings") {
        delete state.activeSubTab.tools;
        dirty = true;
      }
      if (!dirty) continue;
      storage.setItem(key, JSON.stringify(state));
      changed.push(key);
    } catch {
      // Broken JSON or blocked storage: the store itself falls back to its defaults.
    }
  }
  return changed;
}
