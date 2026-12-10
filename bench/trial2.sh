#!/usr/bin/env bash
# Trial run of any bench harness on its FIRST 2 TASKS ONLY (a smoke test before a long run).
#   bash bench/trial2.sh <harness> [label]        e.g.  bash bench/trial2.sh fresh      bash bench/trial2.sh freshc1 t2
# Harnesses: fresh freshb daily10 freshc1 freshc2 freshc3 (or any bench/<name>.py that honours ATLAS_FIRST / ATLAS_ONLY).
# The harnesses read ATLAS_FIRST=N (first N tasks) and ATLAS_ONLY=ID1,ID2 (these tasks); argv[2] (a task list) works as before.
# ATLAS_ONLY wins over ATLAS_FIRST when both are set. Results are written under the label "trial2-<label>", never over a real run.
# Pre-flight runs first: it stops the trial when something is wrong (not enough RAM, leftover engine, missing model...).
set -euo pipefail
cd "$(dirname "$0")/.."
name="${1:?usage: bash bench/trial2.sh <harness> [label]}"
label="trial2-${2:-$(date +%m%d-%H%M)}"
[ -f "bench/${name}.py" ] || { echo "no such harness: bench/${name}.py" >&2; exit 2; }
python -I bench/preflight.py "${ATLAS_FEATURES:-fast,codecheck,figures,limits,merge,ledger}" || { echo "pre-flight found problems: not starting" >&2; exit 1; }
if [ -z "${ATLAS_ONLY:-}" ]; then export ATLAS_FIRST="${ATLAS_FIRST:-2}"; fi
exec python -I "bench/${name}.py" "$label"
