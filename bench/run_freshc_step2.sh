#!/bin/sh
# After the v0.8 runs finish: bring in step 2 (fast-forward only) and run all Fresh-C sets with types+escalate+rows on.
# 0 Claude tokens; local Qwen only.
until grep -q "ALL DONE" bench/run_freshc-c1.log 2>/dev/null; do sleep 60; done
git merge --ff-only step2 || { echo "MERGE FAILED"; exit 1; }
export ATLAS_ENGINE_PROFILE=4b-card,kv8,diet ATLAS_DRAFT=off ATLAS_K=1
for s in freshc2 freshc3 freshc1; do
  ATLAS_FEATURES=fast,codecheck,figures,limits,merge,ledger,types,escalate,rows python -I bench/$s.py v0.9-step2-4b
done
echo "ALL DONE step2"
