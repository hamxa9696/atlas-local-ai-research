#!/usr/bin/env bash
# Run 1c: same as run 1b (30B MoE, speed arm, 8 layers on the card) but 6 experts per word instead of 8
# (bench/moe_topk.md: ~45% faster writing, same answers on 3 short tasks). Compared with run 1b (8 experts: 63%, 2.8 h).
set -uo pipefail
cd "$(dirname "$0")/.."
TAG="${TAG:-1c}"
SETS=("$@"); [ ${#SETS[@]} -gt 0 ] || SETS=(freshc1 freshc2 freshc3)
export ATLAS_BRAIN="models/qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf" ATLAS_ENGINE_PROFILE=split,kv8,diet
export ATLAS_BRAIN_NGL=8 ATLAS_BRAIN_THREADS=4 ATLAS_BRAIN_EXPERTS=6 ATLAS_DRAFT=off ATLAS_K=1
export ATLAS_STATE="data/arms/$TAG-moe6-speed" ATLAS_FEATURES="fast,merge,cache"
for s in "${SETS[@]}"; do
  echo "=== $s: moe-speed ==="
  python -I "bench/$s.py" "$TAG-moe6-speed" || echo "FAILED: $s" >&2
done
python -I bench/score_freshc.py 1b-moe-speed "$TAG-moe6-speed" "${SETS[@]}"
