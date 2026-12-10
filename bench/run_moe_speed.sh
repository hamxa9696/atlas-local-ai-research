#!/usr/bin/env bash
# Run 1b: the "speed" arm (the winner of run 1a) with Qwen3-30B-A3B (MoE, 3B active) as the brain instead of the 4B.
# Brain: 8 layers on the AMD card (the most that fit), rest on the processor, streamed from the SSD by mmap
# (llama-bench 2026-12-08: reads 11.1, writes 5.0 words/s). Same exams, same features as 1a-speed (59%, 1.6 h).
set -uo pipefail
cd "$(dirname "$0")/.."
TAG="${TAG:-1b}"
SETS=("$@"); [ ${#SETS[@]} -gt 0 ] || SETS=(freshc1 freshc2 freshc3)
export ATLAS_BRAIN="models/qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf" ATLAS_ENGINE_PROFILE=split,kv8,diet
export ATLAS_BRAIN_NGL=8 ATLAS_BRAIN_THREADS=4 ATLAS_DRAFT=off ATLAS_K=1
export ATLAS_STATE="data/arms/$TAG-moe-speed" ATLAS_FEATURES="fast,merge,cache"
for s in "${SETS[@]}"; do
  echo "=== $s: moe-speed ==="
  python -I "bench/$s.py" "$TAG-moe-speed" || echo "FAILED: $s" >&2
done
python -I bench/score_freshc.py 1a-speed "$TAG-moe-speed" "${SETS[@]}"
