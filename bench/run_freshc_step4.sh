#!/bin/sh
# After the step-3 runs: bring in step 4 (Intelligence Compiler v1) and run all Fresh-C sets with every flag on. 0 Claude tokens.
until grep -q "ALL DONE step3" bench/run_freshc-step3.log 2>/dev/null; do sleep 60; done
git merge --ff-only step4 || { echo "MERGE FAILED"; exit 1; }
export ATLAS_ENGINE_PROFILE=4b-card,kv8,diet ATLAS_DRAFT=off ATLAS_K=1
for s in freshc2 freshc3 freshc1; do
  ATLAS_FEATURES=fast,codecheck,figures,limits,merge,ledger,types,escalate,rows,lessons,agree,select,compile python -I bench/$s.py v0.9-step4-4b
done
echo "ALL DONE step4"
