#!/bin/sh
# After the step-2 runs: bring in step 3 (fast-forward only) and run all Fresh-C sets with every new flag on. 0 Claude tokens.
until grep -q "ALL DONE step2" bench/run_freshc-step2.log 2>/dev/null; do sleep 60; done
git merge --ff-only step3 || { echo "MERGE FAILED"; exit 1; }
export ATLAS_ENGINE_PROFILE=4b-card,kv8,diet ATLAS_DRAFT=off ATLAS_K=1
for s in freshc2 freshc3 freshc1; do
  ATLAS_FEATURES=fast,codecheck,figures,limits,merge,ledger,types,escalate,rows,lessons,agree,select python -I bench/$s.py v0.9-step3-4b
done
echo "ALL DONE step3"
