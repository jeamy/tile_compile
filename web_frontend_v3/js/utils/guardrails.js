// js/utils/guardrails.js – Der Stand von /api/guardrails als Anzeige

export const GUARDRAILS = [
  { id: "scan", label: "Scan" },
  { id: "config", label: "Config" },
  { id: "calibration", label: "Cal" },
  { id: "bge_pcc", label: "BGE/PCC" },
];

const BADGES = { ok: "tc-badge-success", error: "tc-badge-error", check: "tc-badge-warning" };
export const badgeClass = (status) => `tc-badge ${BADGES[status] || "tc-badge-info"}`;

/** All checks as one: `open` names those that aren't met. Without an answer nothing is known, and that is what it says. */
export function guardrailSummary(answer) {
  const checks = Array.isArray(answer?.checks) ? answer.checks : [];
  if (checks.length === 0) return { status: "unknown", open: [] };
  const open = checks.filter(({ status }) => status !== "ok")
    .map(({ id, label }) => label || GUARDRAILS.find((one) => one.id === id)?.label || id);
  const status = checks.some((check) => check.status === "error") ? "error" : open.length > 0 ? "check" : "ok";
  return { status, open };
}
