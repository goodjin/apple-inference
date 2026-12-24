#!/usr/bin/env bash
# A04 reproducible offline build + test runner.
#
# Card A04 (docs/engine/tasks/A.md) requires a clean, reproducible build and an
# offline test entry point whose exit codes distinguish a valid from an invalid
# invocation. This script is the registered entry point: it configures from
# scratch, builds with a fixed parallelism, and runs the offline suite plus the
# positive/negative CLI checks, recording every command and its exit code.
#
# It performs no network access, installs nothing, and touches only this
# worktree's own build directory (created fresh per run) and its run log.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNS_DIR="${ROOT}/.runs"

# Use a fresh, per-run build directory instead of wiping a fixed one. We never
# rm -rf a path we did not create ourselves: the directory is namespaced by this
# script's PID and, before configuring, we refuse to touch it if it already
# exists as anything other than a directory we own. This prevents a stray
# symlink at the build path from ever being followed and overwritten.
BUILD_DIR="${ROOT}/build/a04-offline-$$"

mkdir -p "${RUNS_DIR}"
LOG="${RUNS_DIR}/a04_test_run.log"
: > "${LOG}"

step() {
  # Echo the command and append it to the log so the log is a faithful record.
  printf '+ %s\n' "$*" | tee -a "${LOG}"
}

run() {
  step "$@"
  set +e
  "$@" >> "${LOG}" 2>&1
  local rc=$?
  set -e
  printf '  exit=%d\n' "${rc}" | tee -a "${LOG}"
  return "${rc}"
}

fail=0

printf 'A04 reproducible offline build + test\n' | tee -a "${LOG}"
printf 'root=%s\n' "${ROOT}" | tee -a "${LOG}"

# --- Guard: the build path must be ours to create ---------------------------
# If something already sits at BUILD_DIR we do not own or is not a plain
# directory we made, abort rather than risk deleting or following an external
# file. A previous run's directory is removed only after confirming it is a
# real directory whose resolved path is still under this worktree.
if [[ -e "${BUILD_DIR}" || -L "${BUILD_DIR}" ]]; then
  if [[ ! -d "${BUILD_DIR}" || -L "${BUILD_DIR}" ]]; then
    echo "REFUSE: ${BUILD_DIR} exists and is not a directory we own" | tee -a "${LOG}"
    exit 1
  fi
  resolved="$(cd "${BUILD_DIR}" && pwd -P)"
  case "${resolved}" in
    "${ROOT}"/*) rm -rf "${BUILD_DIR}" ;;
    *)
      echo "REFUSE: ${BUILD_DIR} resolves outside the worktree (${resolved})" | tee -a "${LOG}"
      exit 1
      ;;
  esac
fi

# --- 1. Clean configure from scratch ----------------------------------------
if ! run cmake -S "${ROOT}" -B "${BUILD_DIR}" -G Ninja -DCMAKE_BUILD_TYPE=Release; then
  echo "CONFIGURE FAILED" | tee -a "${LOG}"
  exit 1
fi

# --- 2. Build (fixed parallelism, matching CMAKE_BUILD_PARALLEL_LEVEL) ------
if ! run cmake --build "${BUILD_DIR}" --parallel 2; then
  echo "BUILD FAILED" | tee -a "${LOG}"
  exit 1
fi

# --- 3. Offline unit suite (positive + negative + identity) -----------------
if ! run "${BUILD_DIR}/a04_selftest"; then
  echo "SELFTEST FAILED" | tee -a "${LOG}"
  fail=1
fi

# --- 3b. A05 bridge boundary / error-path selftest --------------------------
# review 9c57a9cc follow-up: input-length guards, zero-length without a GPU
# claim, no stale success residue, nil-string handling. Built from the same
# tree, run offline (no network, no install). On a machine with a Metal device
# it also drives the real GPU; without one the boundary cases still assert the
# rejection contract.
if ! run "${BUILD_DIR}/a05_bridge_bounds_selftest"; then
  echo "A05 BOUNDS SELFTEST FAILED" | tee -a "${LOG}"
  fail=1
fi

# --- 4. Positive CLI check: --version exits 0 and reports identity ----------
if ! run "${BUILD_DIR}/a04" --version; then
  echo "CLI --version FAILED" | tee -a "${LOG}"
  fail=1
fi

# --- 5. Positive CLI check: no input exits 0 -------------------------------
if ! run "${BUILD_DIR}/a04"; then
  echo "CLI no-input FAILED" | tee -a "${LOG}"
  fail=1
fi

# --- 6. Negative CLI check: unknown option exits with a distinct code -------
set +e
"${BUILD_DIR}/a04" --definitely-not-an-option >> "${LOG}" 2>&1
NEG_RC=$?
set -e
printf '+ %s --definitely-not-an-option\n' "${BUILD_DIR}/a04" | tee -a "${LOG}"
printf '  exit=%d\n' "${NEG_RC}" | tee -a "${LOG}"
if [[ "${NEG_RC}" -eq 0 ]]; then
  echo "NEGATIVE CHECK FAILED: unknown option accepted with exit 0" | tee -a "${LOG}"
  fail=1
fi

# --- 7. CTest registration (the suite the repo actually declares) -----------
if ! run ctest --test-dir "${BUILD_DIR}" --output-on-failure; then
  echo "CTEST FAILED" | tee -a "${LOG}"
  fail=1
fi

if [[ "${fail}" -ne 0 ]]; then
  echo "A04 RESULT: FAIL (see ${LOG})" | tee -a "${LOG}"
  exit 1
fi

echo "A04 RESULT: PASS (log: ${LOG})" | tee -a "${LOG}"
exit 0
