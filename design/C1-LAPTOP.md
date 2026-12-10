# C1 on this laptop: can we get the skip-neurons gain here, and how?

Written 2026-12-06, 00:10. Companion files: `bench/c1bench/c1bench.c` (the test program),
`bench/c1bench/run_c1bench.py` (builds and runs it), `bench/c1bench-results-night1.json` (raw
numbers), `design/hwsim.py --c1` (simulator, recalibrated). "Words" means tokens.

## In plain words

**Short answer: not with the recipe Colab tested. Measured on this laptop tonight, it changes the
writing speed by about 0% with 8 threads and about -12% with 4 threads, not the +29% the Colab
estimate promised.** The Colab result about *quality* stands: the model really can ignore about half of its
knowledge-layer neurons for each word. What did not survive is the *speed* estimate. It assumed
that looking at "2 of the 4.5 bits" of a neuron costs less than half the work. For the memory that
is true (we measured 32% fewer bytes fetched). For the processor it is false: the processor works
per number, not per bit, so the cheap "preview" costs as much processor work as reading the number
in full, and the neurons we keep get handled twice. On this laptop the processor is nearly as busy
as the memory, so the bytes we save are paid back in extra processor work.

What was measured is a small C program that copies the engine's inner loop on knowledge layers of
exactly the 8B's size. It is not the engine itself, and the laptop was 100% busy with the benchmark
sweep while it ran, so the test should be repeated once on a quiet laptop (2 minutes, one command).

**Recommendation: do not build the engine patch now.** A cheaper preview (look at one row per
neuron instead of two) measured +3% to +21% on the knowledge layers with 8 threads (about +8% per
written word), but nobody has tested whether that cheaper preview keeps the quality. That is one 20-minute Colab
run. Only if it passes is the engine work worth doing, and even then the prize is around +10%,
small next to saved reading (30x on known context) and the 4B on the card (2.2x).

No download was needed: a C compiler was already installed on this laptop.

## 1. What is possible on this laptop (checked, nothing installed)

| Question | Answer |
|---|---|
| C/C++ compiler? | **Yes, already installed**: Visual Studio 2019 Build Tools, MSVC 14.29.30133 (x64) with Windows SDK 10.0.19041. It is not on the PATH; `vcvars64.bat` switches it on for one command window. Visual Studio 2022 Build Tools is also there but has no C++ part. |
| gcc, clang, cmake, ninja, make, zig, tcc? | None. No MSYS or mingw folders. |
| Python extras? | No numpy. Not needed. |
| Build llama.cpp b12977 from source? | **Feasible, not done.** The tag exists on the official GitHub (commit 1579b02). Missing piece: CMake, as a portable zip that needs no installation: `cmake-4.5.1-windows-x86_64.zip`, 56.6 MB, official Kitware GitHub release, plus the source archive of tag b12977 from ggml-org/llama.cpp (tens of MB). Processor-only build: roughly 10-20 minutes here. |
| Vulkan (AMD card) build from source? | Harder: needs the Vulkan SDK (LunarG installer, a few hundred MB, system-wide, not a GitHub release). Needs the owner's OK. |
| w64devkit / LLVM-mingw? | Not needed, since MSVC is present. For the record: `w64devkit-x64-2.12.0.7z.exe` is 69.5 MB on skeeto's GitHub. |

Sizes were read from GitHub's release listings; nothing was downloaded.

## 2. The test (bench/c1bench)

One C file, compiled with `cl /O2 /arch:AVX2 /openmp /fp:fast`. It builds knowledge layers of
Qwen3-8B's exact shape (4096 -> 12288 -> 4096, 4.5 bits per weight, **84.9 MB per layer**, 2
layers, random numbers) and times one pass per layer with AVX2 loops of the same shape as
llama.cpp's 4-bit loop (`maddubs` + `madd`, 8-bit activations, scale per 32 weights). The program
checks itself first: the two bit-plane loops reproduce the 4-bit loop exactly, and the column loop
matches a plain reference on all 4,096 outputs.

Variants:

| Name | What it does |
|---|---|
| stock | Today's layout. Everything is read. |
| noskip | The C1 file layout, nothing skipped. Shows the cost of the new layout alone. |
| lite | Preview decides; skipped neurons skip the rest of their two input rows; the output matrix stays as today (all its bytes are read). |
| **full** | **What Colab (f) tested.** Skipped neurons also skip their column of the output matrix. Skipped neurons are scattered, chosen by the real preview score with a threshold. |
| block | Like full, but the skipped neurons form one contiguous block (best case). |
| gate1 | **Not tested in Colab.** Preview looks at the gate row only. Timing only. |

File layout used (per neuron, three separate arrays):
- preview record: top 2 bits of the gate row and of the up row, with their scales (2 x 1,152 bytes);
- rest record: low 2 bits of the same two rows (2 x 1,152 bytes). A weight is
  `scale x (4 x hi + lo - 8)`, so a kept neuron adds the low part to the preview sum and never
  re-reads the preview;
- column record: the neuron's column of the output matrix, 4-bit (2,304 bytes). The output matrix
  must be stored by column, otherwise a skipped neuron saves no bytes there.

### Results (speed of one knowledge layer relative to stock; above 1 = faster)

Skip 48%, writing (one word per pass). Each cell: best-of-100 and median ratios from two runs.

| Variant | Bytes read | 4 threads | 8 threads | Processor work only (4 threads, data in cache) |
|---|---|---|---|---|
| stock | 84.9 MB | 1.00 (4.3 ms, 19.5 GB/s) | 1.00 (3.4 ms, 24.8 GB/s) | 1.00 (2.8 ms) |
| noskip | 84.9 MB | 0.57-0.60 | 0.68-0.75 | 0.47-0.56 |
| lite | 71.3 MB | 0.80-0.84 | 0.91-1.07 | 0.69-0.84 |
| **full** | **57.8 MB (-32%)** | **0.80-0.86** | **0.91-1.07** | **0.66-0.80** |
| block | 57.8 MB | 0.84-0.88 | 0.98-1.15 | 0.67-0.82 |
| gate1 | 51.0 MB (-40%) | 0.93-1.02 | 1.03-1.21 | 0.81-0.90 |

Other settings (4 threads, geometric mean of best and median):

| Setting | full | gate1 |
|---|---|---|
| skip 30% | 0.76 | 0.87 |
| skip 48% | 0.83 | 0.97 |
| skip 70% (beyond what Colab passed) | 1.03-1.12 | 1.27-1.46 |
| **reading**, 8 words per pass, skip 48% | **0.72** | 0.84 |

Raw numbers: `bench/c1bench-results-night1.json`. The first run of the same set (overwritten,
shown in the session log) gave the same picture: full 0.83 / 1.01 / reading 0.66.

### What the numbers say

1. **The bytes are saved as promised.** 57.8 MB instead of 84.9 MB per layer, exactly the 32%
   the Colab formula predicts.
2. **The processor work goes up about 40% instead of down.** With all data in cache (no memory
   wait at all) the Colab recipe needs 1.25-1.5x the stock time. Reason: the stock loop handles 32
   weights per instruction whatever their bit width. The preview touches every weight of two rows
   once (2/3 of a stock layer's work), kept neurons touch the same weights a second time for the
   low bits, and adding a column into the result costs more than the stock row loop.
3. **This processor has little slack.** Stock streams 19-25 GB/s from RAM, and with the data in
   cache it manages only 30 GB/s-equivalent while the sweep runs (58 in one quiet moment). So
   the processor is not idling while it waits for memory; extra work per weight shows up in the
   time almost in full.
4. **Reading gets slower** (0.72x). Reading several words per pass re-uses each fetched row for
   every word, so there are no bytes to save, only extra work. C1 would be switched off for
   reading; the "+33.6% reading" in the Colab estimate does not apply on the processor.
5. Scattered versus contiguous skipping (full vs block) differs by only 3-7%, so the memory
   prefetcher is not the problem. Software prefetch and previewing 8 neurons ahead made no
   measurable difference under tonight's noise.
6. Two engineering steps mattered and are in the program: a first column loop in floating point
   made every variant slower than stock (noskip 0.58x, full 0.71-0.94x); it was replaced by a
   16-bit integer loop that handles two kept neurons at once. And storing the columns in the same
   record as the low bits made each pass step over the other's bytes; they are separate arrays now.

### Limits of this measurement (read before trusting it)

- **The laptop was not quiet.** The benchmark sweep's engine ran with 8 threads the whole time
  (processor load 80-100% before and after). That takes processor time from the test, which
  favours stock (the variant with the least processor work). On a quiet laptop C1 should look
  somewhat better than here; my guess is +0-15% on the knowledge layers for "full", not +47%.
  Re-run when nothing else is busy: `python bench/c1bench/run_c1bench.py --tag idle` (2 minutes),
  then `python design/hwsim.py --c1 --c1bench bench/c1bench-results-idle.json`.
- It is a stand-in loop, not llama.cpp. Random weights: timing is real, quality is not measured
  here (that is Colab's part). Attention layers and the word chooser are not in the test.
- The loops are a first serious attempt (one evening). A better column loop could recover some
  of the loss; it cannot remove the preview's cost, which is per weight.
- Nothing ran on the AMD card.

## 3. Simulator recalibrated (design/hwsim.py)

New: a `c1` setting (`none | paper | full | gate1`) that changes the knowledge-layer share of
the processor's time by the factor c1bench measured (4 threads / 8 threads / reading), and
`--c1bench <file>` to load a newer measurement. `python design/hwsim.py --c1` prints the table
below. "Paper" is the Colab assumption; it reproduces Colab's +29% (simulator: +28.5%).
Self-test still passes (calibration unchanged: 3.0% on fitted numbers).

Predicted speeds at 48% skip, anchored to today's measured speeds:

| Set-up | Today (measured) | C1, Colab paper estimate | **C1 as tested in Colab, measured loop** | C1 gate-only preview (quality untested) |
|---|---|---|---|---|
| 8B on the processor, 8 threads: writes | 4.07 w/s | 5.23 (+28.5%) | **4.04 (-0.7%)** | 4.40 (+8.1%) |
| same, 4 threads | about 3.9-4.2 | +29% | **about -12%** | about -2% |
| 8B split, 20 layers on the card: writes | 3.88 w/s | 4.88 (+25.8%) | **4.04 (+4.0%)** * | 4.34 (+11.8%) * |
| 4B fully on the card: writes | 8.66 w/s | 9.90 (+14.3%) | **8.93 (+3.1%)** * | 9.22 (+6.5%) * |
| Reading (any set-up) | | +0 to +27% | **slower on the processor (-15 to -20%): keep C1 off when reading** | -8 to -12% |

\* The card part is **assumed, not measured**: 32-40% fewer bytes streamed from the card's memory,
25% more fixed time per layer for the extra steps. The card has a large fixed cost per layer
(about 1 ms x 37), which C1 does not shrink, so even the paper estimate is only +14% there.

One consistency check came for free: the stock loop in cache took 1.47 ms per layer in a quiet
moment, i.e. 3.9e-11 core-seconds per weight; the simulator's fitted value from llama.cpp runs is
3.25e-11. The stand-in loop is within 20% of the real engine's cost.

## 4. If we ever build it: the patch design (not started)

- **Where.** In llama.cpp the knowledge layer is built in `build_ffn` (src/llama-graph.cpp) as
  five steps: up = W_up x h, gate = W_gate x h, silu, multiply, W_down x. Replace those five with
  one custom step (`ggml_map_custom3`, runs on the processor) for the layers that have C1 data.
  No change inside ggml's own loops is needed; the three loops from c1bench go into that step.
- **Data.** Three extra arrays per layer in the GGUF file (plain bytes): preview, rest, column,
  as in section 2, plus one threshold per layer from calibration. The two input matrices can be
  re-packed from the existing 4-bit file without changing a single weight (bit planes of the same
  codes; the real format also has a minimum per block, which goes into the "-8" term). **The
  output matrix cannot**: today it is quantised along rows, C1 needs it along columns, so it has
  to be quantised again from the original 16-bit model (about 16 GB download, owner's OK) or from the
  4-bit file (a second rounding; needs a quality check). A converter script is needed either way.
- **Where the preview runs.** Inside the same step, per thread, 8 neurons ahead of the exact
  computation, so the memory has time to fetch the kept neurons' bytes.
- **Card.** The custom step runs on the processor only. For layers on the AMD card a new Vulkan
  shader would be needed (and the Vulkan SDK to build it). Not planned.
- **Tools.** MSVC is here; CMake portable zip (56.6 MB) and the b12977 source are the only
  downloads. Effort: about 2-4 working sessions including the converter and quality checks.

## 5. What would make C1 pay (ideas, all unproven)

The rule this test teaches: **on this laptop a trick must save processor work per weight, not
just bits.** The preview has to be much cheaper than "touch every weight once".

1. **Gate-only preview** (measured here as gate1): half the preview work and bytes. With 8 threads
   +3% to +21% on the knowledge layers at 48% skip (4 threads: -7% to +2%); at 70% skip +27% to
   +46% (4 threads). Open question: how many neurons can it
   skip inside the same quality budget? Colab (g), about 20 minutes: same script as (f) with the
   preview score taken from the gate row only. Pass line: at least 45% skipped at no more KL than
   the 4-bit file.
2. **One-bit preview by counting bits**: keep only the sign of each input and the top bit of each
   weight; the preview becomes AND + popcount, roughly 3-5x less work than the current loop by
   instruction count. Quality unknown; can be tested in the same Colab run.
3. **Small trained predictor** (as in the Deja Vu paper): tiny extra matrix per layer that guesses
   the weak neurons. Needs training, so it belongs to a later phase.

## 6. Feasible tonight versus later

| | Status |
|---|---|
| Find a compiler, build and run a real kernel test | **Done tonight**, no download |
| Recalibrate the simulator with the measurement | **Done tonight** |
| Quiet-laptop re-run of c1bench | 2 minutes, when the sweep is over |
| Colab (g): quality of the cheaper previews | 20-30 minutes on a free T4 |
| llama.cpp source build (processor only) | Later; 56.6 MB CMake + source; about half an hour |
| C1 engine patch + converter | Later, **only if** Colab (g) passes and the quiet re-run shows at least +10% |
| C1 on the AMD card | Not planned (new shader, Vulkan SDK, gain capped near +14% even on paper) |
