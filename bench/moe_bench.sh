#!/usr/bin/env bash
# Laptop speed test of the MoE smoke-test GGUFs (dense vs Mixture-of-Experts).
# Run AFTER copying the downloaded GGUFs from Kaggle into models/moe-smoke/ :
#   bash bench/moe_bench.sh
# Output: bench/moe_bench.md  (one llama-bench table per file/backend/thread count).
# Flags follow what bench/engine_ab.py already used on this laptop:
#   CPU build: -t N -ngl 0.   Vulkan build: -dev Vulkan1 -ngl 99 -nopo 1 (= --no-op-offload).
# NOT run automatically. Close other heavy programs first (RAM speed is the limit).
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
OUT="$ROOT/bench/moe_bench.md"

find_bin() {  # $1 = engine subfolder (cpu|vulkan); finds llama-bench(.exe) anywhere under engine/<sub>
  local f
  f="$(find "$ROOT/engine/$1" -type f \( -name 'llama-bench.exe' -o -name 'llama-bench' \) 2>/dev/null | head -n 1)"
  echo "$f"
}
CPU_BIN="$(find_bin cpu)"
VK_BIN="$(find_bin vulkan)"

shopt -s nullglob
FILES=("$ROOT"/models/moe-smoke/*.gguf)
if [ ${#FILES[@]} -eq 0 ]; then
  echo "No .gguf files in models/moe-smoke/ - copy the Kaggle output GGUFs there first."; exit 1
fi
if [ -z "$CPU_BIN" ]; then echo "llama-bench not found under engine/cpu"; exit 1; fi

{
  echo "# MoE smoke test: laptop speed (llama-bench, pp64 = reading 64 tokens, tg64 = writing 64 tokens, 3 repeats)"
  echo
  echo "Date: $(date '+%Y-%m-%d %H:%M')  |  CPU build: ${CPU_BIN#$ROOT/}  |  Vulkan build: ${VK_BIN:+${VK_BIN#$ROOT/}}"
  echo
} > "$OUT"

for f in "${FILES[@]}"; do
  name="$(basename "$f")"
  for t in 4 8; do
    echo "== CPU -t $t : $name"
    {
      echo "## $name  -  CPU, -t $t"; echo; echo '```'
      "$CPU_BIN" -m "$f" -t "$t" -ngl 0 -p 64 -n 64 -r 3 -o md 2>/dev/null
      echo '```'; echo
    } >> "$OUT"
  done
  if [ -n "$VK_BIN" ]; then
    echo "== Vulkan : $name"
    {
      echo "## $name  -  Vulkan (AMD card = Vulkan1), -ngl 99, --no-op-offload, -t 4"; echo; echo '```'
      "$VK_BIN" -m "$f" -dev Vulkan1 -t 4 -ngl 99 -nopo 1 -p 64 -n 64 -r 3 -o md 2>/dev/null
      echo '```'; echo
    } >> "$OUT"
  fi
done
echo "Done -> $OUT  (log the numbers in PROGRESS.md)"
