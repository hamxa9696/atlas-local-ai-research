#!/bin/sh
# Sealed exam Fresh-C: each set twice on the 4B on the card: before (no ledger) and after (ledger + certificate).
# Usage: sh bench/run_freshc.sh freshc2 freshc3 ...   (0 Claude tokens; local Qwen only)
export ATLAS_ENGINE_PROFILE=4b-card,kv8,diet ATLAS_DRAFT=off ATLAS_K=1
for s in "$@"; do
  ATLAS_FEATURES=fast,codecheck,figures,limits,merge python -I bench/$s.py v0.8-base-4b
  ATLAS_FEATURES=fast,codecheck,figures,limits,merge,ledger python -I bench/$s.py v0.8-ledger-4b
done
echo "ALL DONE: $*"
