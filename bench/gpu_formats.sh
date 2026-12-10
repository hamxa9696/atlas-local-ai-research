#!/usr/bin/env bash
# Experiment 1e: GPU format sweep (EXECUTION-PLAN.md / ATLAS-COMPLETE-PLAN.md).
# Question: the AMD WX3200 writes the 4B at ~8.7 tok/s although its memory (~96 GB/s) would allow ~38.
# Is the weight format (how the numbers are packed) part of the reason? Its Vulkan driver has no fp16 / int-dot,
# so some formats may unpack much more cheaply on it than Q4_K_M.
#
# What it does (no download, 0 Claude tokens, ~1 hour):
#   1. re-packs models/qwen3-4b/Qwen3-4B-Q4_K_M.gguf into other formats with llama-quantize --allow-requantize
#      (re-packing an already 4-bit file loses a little quality: these files are for SPEED ONLY, never for exams)
#   2. llama-bench on the card for each: reading 512 tokens (pp512) and writing 128 tokens (tg128), 3 repeats
#   3. writes bench/gpu_formats.md
# Kill rule: best format < 1.15x the Q4_K_M writing speed -> the format is not the bottleneck; record and stop.
# If one passes: get the same format re-made from the original full-precision model (download > 1 GB: owner's OK)
# and test its quality on practice sets before any use.
#
# Run ONLY when nothing else uses the card (no exam, no Atlas):   bash bench/gpu_formats.sh
# Re-packed files go to models/qwen3-4b/sweep/ (~2.2-2.5 GB each, ~12 GB total; keep or delete later with the owner's OK).
set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
SRC="$ROOT/models/qwen3-4b/Qwen3-4B-Q4_K_M.gguf"
DIR="$ROOT/models/qwen3-4b/sweep"
OUT="$ROOT/bench/gpu_formats.md"
Q="$ROOT/engine/vulkan/llama-quantize.exe"
B="$ROOT/engine/vulkan/llama-bench.exe"
FORMATS="${FORMATS:-Q4_0 IQ4_NL Q4_K_S Q3_K_M}"

if tasklist 2>/dev/null | grep -qi "llama-server"; then
  echo "llama-server is running (an exam or Atlas uses the card). Run this later."; exit 1
fi
[ -f "$SRC" ] || { echo "missing $SRC"; exit 1; }
mkdir -p "$DIR"

for f in $FORMATS; do
  dst="$DIR/Qwen3-4B-$f.gguf"
  if [ ! -f "$dst" ]; then
    echo "== re-pack -> $f"
    "$Q" --allow-requantize "$SRC" "$dst" "$f" > "$DIR/quantize-$f.log" 2>&1 || { echo "re-pack $f failed (see $DIR/quantize-$f.log)"; rm -f "$dst"; }
  fi
done

{
  echo "# GPU format sweep (4B on the AMD WX3200, Vulkan1, all layers, flash attention, 8-bit KV, -t 8)"
  echo
  echo "Date: $(date '+%Y-%m-%d %H:%M'). pp512 = reading speed, tg128 = writing speed (tokens/s). Speed only: re-packed"
  echo "files have slightly lower quality than files made from the original model."
  echo
} > "$OUT"

for m in "$SRC" "$DIR"/Qwen3-4B-*.gguf; do
  [ -f "$m" ] || continue
  name="$(basename "$m")"
  echo "== bench $name"
  {
    echo "## $name ($(( $(stat -c %s "$m") / 1048576 )) MiB)"; echo; echo '```'
    "$B" -m "$m" -dev Vulkan1 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -nopo 1 -t 8 -p 512 -n 128 -r 3 -o md 2>&1 | grep -E '^\|' || echo "bench failed (out of card memory?)"
    echo '```'; echo
  } >> "$OUT"
done
echo "Done -> $OUT  (log the numbers in PROGRESS.md; kill rule: best tg128 < 1.15x Q4_K_M)"
