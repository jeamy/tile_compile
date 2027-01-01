// js/services/guardrail-service.js – Fetch guardrail status from backend and update badges

import { api } from "../api/client.js";
import { API_ENDPOINTS } from "../api/endpoints.js";
import { updateGuardrailBadges } from "../components/guardrail-badges.js";

export async function refreshGuardrails() {
  // Without an answer the old state may be wrong by now: it shows as unknown.
  const answer = await api.get(API_ENDPOINTS.guardrails.root).catch(() => null);
  updateGuardrailBadges(answer);
}
