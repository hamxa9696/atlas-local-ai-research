#!/usr/bin/env bash
# Experiment 1a: plain Qwen vs Atlas, four arms on the same sealed sets.   0 Claude tokens.
#   bash bench/run_four_arms.sh [set ...]         default sets: freshc1 freshc2 freshc3   (also fresh freshb daily10)
#   TAG=1a bash bench/run_four_arms.sh freshc1    labels become <TAG>-plain, <TAG>-speed, <TAG>-intel, <TAG>-both (TAG default: 1a)
# ATLAS_ONLY=ID1,ID2 / ATLAS_FIRST=N work for every arm (smoke test: ATLAS_FIRST=2 TAG=smoke bash bench/run_four_arms.sh freshc1).
#
# The arms
#   plain = bench/plain_qwen.py: the bare model, one prompt with all input files, no tools/checks/repairs (same model, profile, sampling)
#   speed = Atlas with ONLY the features that make it faster / write fewer words (answers should stay as good as before)
#   intel = Atlas with ONLY the features that make answers more correct / honest
#   both  = every feature
#
# Feature classification (atlas/config.py FEATURES; the default set is fast,codecheck,figures,limits,merge,ledger):
#   fast      SPEED  C1 fixed "read these, write those" plan instead of the model-driven step loop: far fewer calls and tokens
#   merge     SPEED  C6 in-place fixes: the model writes only the functions it changes and code merges them back: fewer written words
#   cache     SPEED  organised SSD cache: saved readings, reused extractions and finished pieces: nothing is read twice (no effect on content)
#   codecheck INTEL  C2 code is run against the task's own examples (clean-twice probe, tests from the task) and repaired when wrong
#   figures   INTEL  C3 counts and sums done by Python, not "in the model's head"
#   limits    INTEL  C4 per-output checklist from the request (length limits, platform limits, who it is for)
#   ledger    INTEL  fact ledger and the honest certificate ("Verified." / "Not verified: ...")
#   types     INTEL  typed steps: the form of the written file checked by code
#   escalate  INTEL  the 8B rewrites an output the 4B could not fix (slower, but it exists for correctness)
#   rows      INTEL  data tasks computed by code, the model only chooses (accuracy; saves words as a side effect)
#   lessons   INTEL  remembers repaired mistakes and shows the 3 most relevant before writing
#   agree     INTEL  second read of the key figures, disagreement reported as "unsure: ..."
#   select    INTEL  code: 2 candidates, kept by running the task's examples
#   compile   INTEL  Intelligence Compiler v1: plan per kind of text, facts assigned to sections, single-section rewrite. It also
#                    saves words, but it only runs together with 'limits' (an INTEL feature), so it cannot belong to the speed arm
# merge is gated in the code by "merge or codecheck" for in-place edits, and it protects untouched functions (a little accuracy too);
# it is counted as SPEED because the design's reason for it is fewer written words.
#
# Learned state:
# Each arm keeps its own learned state (plans, lessons, cases, cache) under data/arms/<TAG>-<arm> (ATLAS_STATE), so no arm
# profits from what another learned.
set -uo pipefail
cd "$(dirname "$0")/.."
TAG="${TAG:-1a}"
SETS=("$@"); [ ${#SETS[@]} -gt 0 ] || SETS=(freshc1 freshc2 freshc3)
SPEED="fast,merge,cache"
INTEL="${INTEL:-codecheck,figures,limits,ledger,types,escalate,rows,lessons,agree,select}"   # compile left out: it lost on Fresh-C step 4 (PROGRESS 2026-12-07)
BOTH="${BOTH:-fast,codecheck,figures,limits,merge,ledger,types,escalate,rows,lessons,agree,select,cache}"
export ATLAS_ENGINE_PROFILE=4b-card,kv8,diet ATLAS_DRAFT=off ATLAS_K=1

for s in "${SETS[@]}"; do
  [ -f "bench/$s.py" ] || { echo "no such set: bench/$s.py" >&2; exit 2; }
done
# pre-flight for the most demanding arm (both): stop here when something is wrong
python -I bench/preflight.py "$BOTH" || { echo "pre-flight found problems: not starting" >&2; exit 1; }

failed=0
for s in "${SETS[@]}"; do
  echo "=== $s: plain ==="
  python -I bench/plain_qwen.py "$s" "$TAG-plain" || { echo "FAILED: $s $TAG-plain" >&2; failed=1; }
  for arm in speed intel both; do
    case "$arm" in speed) F="$SPEED";; intel) F="$INTEL";; both) F="$BOTH";; esac
    echo "=== $s: $arm (features: $F) ==="
    ATLAS_STATE="data/arms/$TAG-$arm" ATLAS_FEATURES="$F" python -I "bench/$s.py" "$TAG-$arm" || { echo "FAILED: $s $TAG-$arm" >&2; failed=1; }
  done
done

echo "ALL DONE four arms ($TAG; failures: $failed)"
[ -f bench/score_freshc.py ] || { echo "bench/score_freshc.py is missing from this checkout: copy it in to see the comparison tables" >&2; exit $failed; }
for other in plain speed intel; do
  python -I bench/score_freshc.py "$TAG-$other" "$TAG-both" "${SETS[@]}"
done
exit $failed
