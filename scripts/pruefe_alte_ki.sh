#!/usr/bin/env bash
# Looks for active remains of the old AI integration (Node sidecar, Jev, scan AI analysis,
# run chat) in code, start scripts and packaging. Exit code 1 if something is found.
#
#   scripts/pruefe_alte_ki.sh
#
# Not searched: documentation (docs/, website/, *.md), run data, build output, the legacy
# frontend web_frontend/. Exempt by name: the start cleanup of the old data and its tests,
# which have to name what they delete, and the lines listed in ERLAUBT below.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

MUSTER='3001|agent_service|sidecar_url|AI_AGENT|/api/ai/|completion-analysis|scan/analysis|run-chat|jev'

ORTE=(
  web_backend_cpp/src web_backend_cpp/include web_backend_cpp/tools web_backend_cpp/tests
  web_backend_cpp/scripts web_backend_cpp/config web_backend_cpp/CMakeLists.txt
  web_frontend_v3/js web_frontend_v3/css web_frontend_v3/i18n web_frontend_v3/tests web_frontend_v3/index.html
  docker packaging .github .tangled scripts
  start_backend.sh start_backend.bat start_gui3_docker.sh start_gui3_docker.bat
  .env.example docs/env.example
)

# file:pattern pairs (extended regex on the matching line) that are allowed to stay.
ERLAUBT=(
  # the start cleanup and its tests name the old places
  'web_backend_cpp/src/services/ki/ki_altbestand.cpp:.'
  'web_backend_cpp/tests/test_ki_altbestand.cpp:.'
  'web_frontend_v3/js/state/altbestand.js:.'
  'web_frontend_v3/tests/altbestand.test.mjs:.'
  # tombstones written before schema v10 may still name the removed reset categories
  'web_backend_cpp/src/services/pi/pi_retention_store.cpp:category == "decision_records" \|\| category == "jev"'
  'web_backend_cpp/tests/test_pi_retention_store.cpp:reset\(\{"jev"\}'
  # text keys and model names of the local decision rules that stay
  'web_backend_cpp/src/services/pi/pi_decision_policy.cpp:pi\.jev\.rationale'
  'web_backend_cpp/tests/test_pi_decision_policy.cpp:.'
  'web_backend_cpp/config/pi_decisions/:.'
  # an installed copy of an older package is cleared of its agent_service folder
  'packaging/gui3/start_gui3.sh:rm -rf .*agent_service'
  'packaging/gui3/start_gui3.ps1:\$AppDirs = '
  # this script and its counterpart for the documentation
  'scripts/pruefe_alte_ki.sh:.'
  'scripts/pruefe_doku_ki.sh:.'
)

vorhanden=()
for ort in "${ORTE[@]}"; do [[ -e "${ort}" ]] && vorhanden+=("${ort}"); done

funde=0
while IFS= read -r zeile; do
  datei="${zeile%%:*}"
  rest="${zeile#*:}"; text="${rest#*:}"
  erlaubt=0
  for paar in "${ERLAUBT[@]}"; do
    pfad="${paar%%:*}"; muster="${paar#*:}"
    if [[ "${datei}" == "${pfad}"* ]] && grep -Eq -- "${muster}" <<<"${text}"; then erlaubt=1; break; fi
  done
  if [[ "${erlaubt}" == 0 ]]; then
    echo "${zeile}"
    funde=$((funde + 1))
  fi
done < <(grep -rnIiE --exclude-dir=node_modules --exclude-dir=__pycache__ --exclude-dir=build \
              --exclude='*.md' -- "${MUSTER}" "${vorhanden[@]}" || true)

if [[ "${funde}" -gt 0 ]]; then
  echo "pruefe_alte_ki: ${funde} Fundstelle(n) der alten KI-Integration." >&2
  exit 1
fi
echo "pruefe_alte_ki: keine Reste der alten KI-Integration."
