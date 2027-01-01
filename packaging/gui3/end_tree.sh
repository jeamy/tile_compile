#!/usr/bin/env bash
# Ends one process that the caller has started, and its children: the backend is a child of start_gui.sh.
# Never by name, that would hit another backend on this computer too. Runs with macOS' bash 3.2, without setsid.
# Usage: end_tree.sh <pid> [seconds], or source it and call end_tree.

# <pid> and all below it, one a line.
process_tree() {
  local child
  echo "$1"
  for child in $(pgrep -P "$1" 2>/dev/null || true); do process_tree "${child}"; done
}

# Asks them to end, and after the time limit (default 15 s) makes them.
end_tree() {
  local pids pid alive tries
  case "$1" in ''|*[!0-9]*|0|1) return 0 ;; esac
  # Collected first: once the parent is gone, nobody can tell whose children they were.
  pids="$(process_tree "$1")"
  for pid in ${pids}; do kill "${pid}" 2>/dev/null || true; done
  tries=$(( ${2:-15} * 5 ))
  while [ "${tries}" -gt 0 ]; do
    alive=""
    for pid in ${pids}; do if kill -0 "${pid}" 2>/dev/null; then alive="${alive} ${pid}"; fi; done
    if [ -z "${alive}" ]; then return 0; fi
    sleep 0.2
    tries=$(( tries - 1 ))
  done
  for pid in ${alive}; do kill -9 "${pid}" 2>/dev/null || true; done
}

if [ "${BASH_SOURCE[0]}" = "$0" ]; then end_tree "${1:?pid}" "${2:-15}"; fi
