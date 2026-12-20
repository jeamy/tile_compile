#!/usr/bin/env bash
# Looks in the ACTIVE documentation for instructions that still belong to the old AI
# integration (start the Node sidecar, enter keys on the old "AI & API" card, use the removed
# views). Exit code 1 if something is found.
#
#   scripts/pruefe_doku_ki.sh
#
# Searched: every *.md under docs/, README.md, README_de.md and mkdocs.yml.
# Not searched: the places in AUSGENOMMEN below, each with its reason. A line that only says
# that something is gone (see ERLAUBT) is not a hit. The plan and measurement records in
# MIT_HINWEIS are not searched either, but each of them must carry the dated note at its top.
# The counterpart for code, start scripts and packaging is scripts/pruefe_alte_ki.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

MUSTER='agent_service|sidecar|jev|AI Empfehlung|AI & API|KI & API|ai-empfehlung|:3001|run-chat|AI_AGENT|pi-coding-agent|KI-Empfehlung|AI recommendation|/api/ai/|completion-analysis'

# Path prefixes (from the repository root) that are not active documentation.
AUSGENOMMEN=(
  # archives of superseded documents
  'docs/attic/'
  'docs/PI/attic/'
  'docs/AQMH/attic/'
  # history: the changelog has to name what was removed
  'docs/changelog/'
  # plan and contract of the change itself: they describe the old state on purpose
  'docs/PI/mcp_umstellung_plan_2026-12-19_de.md'
  'docs/api/ki_mcp_contract_de.md'
  # generated C++ API pages
  'docs/api/cpp/html/'
  # dated analyses and plans, kept as records of their day
  'docs/code_audit_'
  'docs/frontend_redesign_plan_'
  'docs/m42_large_scale_contrast_'
  # dated measurement record; names run folders of the test archive "jev-test"
  'docs/hms_anchor_reference_'
)

# Plans and measurement records that stay valid in part. They describe the old integration in
# places and say so in a note at their top; the note is required, the text is not searched.
HINWEIS='Hinweis (2026-12-20)'
MIT_HINWEIS=(
  'docs/PI/pi_local_learning_plan_de.md'
  'docs/PI/pi_memory_ablauf_de.md'
  'docs/PI/pi_scan_pre_rules_de.md'
  'docs/PI/pi_live_image_chat_plan.md'
  'docs/PI/DECISIONTRACE/pi_run_learning_archive_de.md'
  'docs/PI/DECISIONTRACE/pi_retention_policy_de.md'
  'docs/PI/attic/pi_jev_bestaetigung_pixfrac_clip_20260926_de.md'
  'docs/PI/attic/pi_jev_effektgroessen_nachgelagert_20260926.md'
  'docs/PI/attic/pi_jev_effektgroessen_rekonstruktion_20260926.md'
  'docs/PI/attic/pi_jev_hms_effektgroessen_20260925.md'
  'docs/PI/attic/pi_jev_m5_evaluation_de.md'
  'docs/PI/attic/pi_jev_nachgelagert_bestaetigung_vorschlag_de.md'
)

# A line with one of these words states that the old part is gone; it instructs nobody.
ERLAUBT='nicht mehr|entfernt|entfällt|ersatzlos|früher|aus einem älteren Paket|no longer|removed|former|older package|no replacement'

funde=0

for datei in "${MIT_HINWEIS[@]}"; do
  if [[ ! -f "${datei}" ]]; then
    echo "${datei}: fehlt (Liste MIT_HINWEIS anpassen)"
    funde=$((funde + 1))
  elif ! head -n 5 "${datei}" | grep -Fq -- "${HINWEIS}"; then
    echo "${datei}: der Hinweis \"${HINWEIS}\" fehlt am Anfang"
    funde=$((funde + 1))
  fi
done

while IFS= read -r zeile; do
  datei="${zeile%%:*}"
  rest="${zeile#*:}"; text="${rest#*:}"
  uebergehen=0
  for pfad in "${AUSGENOMMEN[@]}" "${MIT_HINWEIS[@]}"; do
    if [[ "${datei}" == "${pfad}"* ]]; then uebergehen=1; break; fi
  done
  if [[ "${uebergehen}" == 0 ]] && grep -Eiq -- "${ERLAUBT}" <<<"${text}"; then uebergehen=1; fi
  if [[ "${uebergehen}" == 0 ]]; then
    echo "${zeile}"
    funde=$((funde + 1))
  fi
done < <({ grep -rnIiE --include='*.md' -- "${MUSTER}" docs || true
           grep -nIiE -H -- "${MUSTER}" README.md README_de.md mkdocs.yml || true; })

if [[ "${funde}" -gt 0 ]]; then
  echo "pruefe_doku_ki: ${funde} Fundstelle(n) der alten KI-Integration in der aktiven Dokumentation." >&2
  exit 1
fi
echo "pruefe_doku_ki: die aktive Dokumentation nennt die alte KI-Integration nicht mehr."
