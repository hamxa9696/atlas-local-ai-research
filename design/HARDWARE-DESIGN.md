# Atlas hardware design: getting the most out of the whole laptop

Written 2026-12-05 (night). Companion files: `design/hwsim.py` (simulator, standard library only) and
`design/hwsim_view.html` (one-page viewer made by the simulator). **No model was run to write this**:
the processor was busy. Every "predicted" number comes from the simulator, which is tuned on the
numbers already in PROGRESS.md and the bench files. "Words" below means tokens.

## In plain words

1. The brain's writing speed is **not** only a memory problem. One word costs 0.19 s of fetching
   weights from RAM **plus** 0.065 s of processor maths, and with the stock engine the two take
   turns instead of overlapping. That sum is the ~4 words/s ceiling.
2. Atlas's real work is half **reading**. Tonight each brain call read 242 new words (25 s) and wrote
   71 (28 s). Reading is processor-bound, and the AMD card makes it 2x faster. The earlier verdict
   "the card does not help" was about writing only.
3. Tonight the laptop is **out of memory**, mostly because of leftover engines. The model puts the
   cost at about 40% (section 0).
4. Predicted with flags we already have: average task ~180 s -> ~100 s (1.8x) with the cautious
   first step, ~88 s (2.06x) with the full set. None of it is measured yet; the tests in the
   appendix take under 10 minutes each.

## 0. Found tonight by reading only (process list, counters, logs)

| Finding | Evidence (read 21:20-22:01) | Why it matters |
|---|---|---|
| **Leftover engines; every new run talks to the oldest one.** | Brain PID 30676 and reflex PID 39548 were started at 18:58 by a process that no longer exists. `bench/daily10.py v0.6` (PID 60176, started 21:34) launched its own pair (PIDs 59264 and 53148), which sits idle with 6.9 GB, while its requests go to the 18:58 brain (`netstat`: 60176 is connected to 30676; both pairs LISTEN on 8091 / 8092). An earlier idle pair from 21:00 has gone. | (1) **Every run since 18:58 used the 18:58 engine**: any flag or model change made after that has not taken effect in tonight's results. (2) Each run wastes 6.9 GB. (3) The log `data/logs/brain.log` gets a hole of empty bytes (use `grep -a`). Cause: `Engine._launch` in `atlas/engine.py` accepts any healthy answer on the port, and Windows lets two programs listen on one port. |
| **RAM is over-full.** | 22:01: 0.34 GB free, 43.4 of 44.4 GB committed, 200-430 pages/s to disk (21:30: 3,500-6,200 pages/s, page file 10.3 GB). The working brain holds 13.2 GB: 3.0 GB short-term memory (`-c 20480`), 2.4 GB drafter memory (5 slots), and a prompt cache grown to its 8 GB default. | Tonight's log: 2.51 words/s with drafting; the same set-up measured 3.95 on 12-04. |
| **No turbo under load.** | Processor at 100% of its nominal 1.99 GHz. | Tests shorter than ~30 s run in turbo and look better than real work. |

Hardware read tonight: i7-8565U (4 cores / 8 threads, AVX2, L2 256 KB per core, L3 8 MB: the 4.7 GB
of weights is ~580x the L3, so every word streams from RAM); 2 x 8 GB DDR4 on two channels, running
at 2400 (the processor's maximum); AMD WX3200 4 GB (3.46 GB free, no half-precision maths);
Toshiba XG5 NVMe (restore 2.1 GB/s, save 0.46 GB/s measured); board takes 32 GB.

## (a) What the hardware really allows

```
seconds per pass = bytes fetched from RAM / 24.0 GB/s                  memory lane
                 + words in pass x weights x 3.25e-11 core-s / 4 cores  processor
                 + 18.6 microseconds x context length, per word         re-reading the context
```

For the 8B at 4 bits: 4.67 GB per word -> **0.194 s RAM + 0.065 s processor = 3.86 words/s**
(measured 3.45-4.35 over five runs). RAM is 75% of the time, the processor 25%.

| Roofline, one written word (8B) | words/s |
|---|---|
| RAM alone (24 GB/s fitted; the two channels could do 38.4 in theory) | 5.15 |
| Processor alone | 15.4 |
| **Stock llama.cpp: the two add up** (fitted overlap = 0) | **3.86** |
| Perfect overlap (fetch ahead while computing) | 5.15 |
| 3-bit file (Q3_K_M), stock / 2-bit file (Q2_K, quality not usable) | 4.23 / 5.37 |

Why the sum and not the larger of the two: four independent sets of data only fit that reading.
(1) Staircase: 2-bit has 34% fewer bytes but is only 39% faster (52% if bytes were everything); 3-bit
has 20% fewer and is 10% faster (25%). (2) Four writers at once give 8.4 words/s, which needs a per-word
cost that is not hidden inside the memory wait. (3) The same two constants predict the 1.5B (-9%) and
the 0.6B (-8%). (4) Left free between 0 and 1, the overlap knob settles at 0.

| Lever (8B, plain writing, short-test conditions) | words/s | Status |
|---|---|---|
| today | 3.86 | measured 3.45-4.35 |
| all 8 threads for writing | 4.07 (+5%) | measured once; the "+18%" in PROGRESS was mostly run-to-run noise |
| 3-bit file | 4.23 (+10%) | measured; its decode costs 1.42x, so reading gets slower |
| 14 / 20 layers on the card, op-offload **off** | 4.74 / 5.11 (+23% / +32%) | **predicted, never measured** |
| overlap kernel (fetch ahead, big pages) | up to 5.15 (+33%) | needs a compiler |
| shorter context | 4.04 at zero; -6% at 850 words, -13% at 2,000, -37% at 8,000 | measured slope |
| 4B brain on the processor / all on the card | 7.2 / 10.2 | predicted; 2.5 GB download; quality unknown |

Reading new text (processor-bound): 12.2 words/s today; 23-24 with 14-20 layers on the card and
op-offload on (measured 22.6, and 20.2 +-4.1, in Test A); 16-18 with op-offload off (predicted).

### The data-movement "protocols" (each is a searchable knob in `hwsim.py`)

| Protocol | Cost model | Verdict |
|---|---|---|
| Stream weights from RAM once per pass | bytes / 24 GB/s; once per 16 words when reading (`tile`) | today's 75% |
| Overlap fetch and maths (prefetch, 2 MB pages, tiles sized to L2) | hides up to 60% of the smaller of the two times (assumed) | +12% average task; compiler |
| Fewer bits per weight | bytes down; decode cost per format (2-bit 0.64x, 3-bit 1.42x, codebook 5.6x) | helps writing only; **hurts reading** when decode is dearer |
| Bit planes read on demand (experiment b) | -0.7 bit per weight, kernel cost x1.2 (assumed) | -7% to +3% average task: decided by the kernel cost |
| Compressed in RAM, unpacked in registers | bytes -10%, decode x6 (the measured codebook format already cost 5.6x) | **rejected: -67%** |
| Layers on the card | per layer 1.03 ms hand-off + bytes / 41 GB/s; reading 4.7e-12 s per weight | best single lever tonight |
| "Op offload" (card helps the processor layers) | reading x2.0, but 2.9 ms lost per processor layer per written word | on: best for reading; off: best for writing |
| Separate fast-reading engine, hand-over by saved reading | reads at op-offload speed; pays save + restore (147 KB per word at 0.46 / 2.1 GB/s) | 2.07x vs 2.06x for the plain split: not worth the complexity |
| Same weights for several words per pass (draft and check, parallel writers) | one RAM fetch + k processor parts + 0.196 s unexplained per draft round | pays only above ~70% acceptance |
| Short-term memory at 8 bits | halves 147 KB per word in RAM, on the card, on the SSD; speed effect unmeasured (neutral in the model) | use it for the memory it frees, after test T1b |
| SSD restore of saved reading | 2.1 GB/s = ~14,000 words/s | already the #1 lever; raise the hit rate |
| Threads | hyper-threads: +26% processor for small passes, nothing for reading (power-limited) | `-t 8`: +5%; pinning unmeasured, no credit |

### Which combination wins, and why (all predicted; today = 180 s per average task)

| Combination | reads | writes | average task | vs today |
|---|---|---|---|---|
| today (RAM over-full) | 12.5 | 2.51 | 180 s | 1.00x |
| memory diet only (`-c 8192 -np 2 --cache-ram 1024`) | 12.5 | 3.18 | 151 s | 1.19x |
| diet + 14 layers on the card, op-offload on, reflex on the processor | 23.7 | 4.03 | 100 s | 1.80x |
| same with op-offload off | 16.5 | 4.41 | 110 s | 1.64x |
| diet + 18 layers, on | 24.3 | 4.49 | 92 s | 1.97x |
| **A** 20 layers, on, 8-bit short-term memory, 6-word drafts | 24.6 | 4.84 | 88 s | 2.06x |
| **B** 20 layers, off, no drafter, separate reading engine | 21.1 | 4.97 | 87 s | 2.07x |
| **C** B + overlap kernel + 32-word tiles | 26.9 | 5.32 | 76 s | 2.37x |
| **D** C + custom bit allocation + all four GPU experiments pass | 28.4 | 6.26 | 73 s | 2.47x |
| **E** 4B brain entirely on the card (2.5 GB download) | 51.3 | 9.62 | 42 s | 4.32x |

Why A wins among things we can do tonight: (1) the diet ends the memory shortage; (2) moving 20
layers takes 2.3 GB off the RAM lane; (3) letting the card help doubles reading, and one brain call
is 242 words read + 71 written: op-offload on = 10.2 s + 17.6 s, off = 14.7 s + 16.1 s; (4) the
reflex model gives up 1.3 GB of card memory and loses almost nothing (7% of tasks). If the
saved-reading library later removes most reading, "off" becomes the better half of the split.
What loses: compression in RAM (-67%), planes with a dear kernel (-5%), 4 threads for multi-word
passes (-3%), drafter on the card (-1%, and it does not fit).

### Calibration (run `python design/hwsim.py --selftest`)

- **Tuned numbers: mean error 3.0%, worst 12%** (25 numbers, 18 knobs). Several knobs rest on one
  number each (three format costs, two memory-pressure knobs), so this figure flatters the model.
- **Held-back checks: mean 18%, median 10%, worst 81%** (17 numbers not used for tuning).
- Repeats of the same test differ by about +-10% (3.45-4.35): the floor for any model.
- Known misses: tiny 58-word prompts on the card (+81%: a fixed cost per request is not modelled);
  the 1.5B reading on the processor (-29%: a 6-second test, in turbo); 8 writers at once (+36%).
  Do not trust the model beyond 4 parallel writers or below ~100-word prompts.
- File sizes from the model shapes match the real files within 4%; parameter counts within 0.2%.

## (b) Ranked actions (gains for the average task; today 180 s)

Average task = measured mix: 80% brain tasks (4.1 calls, each 242 words read + 71 written at ~850
words of context), 6.7% reflex, 13.3% no AI. Brain task: 225 s in the model, 217 s in Daily-10.

**Can be verified tonight with existing flags, no downloads (commands in the appendix):**

| # | Action | Predicted | Cost | Risk |
|---|---|---|---|---|
| 1 | Stop the leftover engines, fix the launcher, memory diet | 1.19x (151 s); 1.26x with 8-bit memory; 1.40x is the ceiling if the shortage vanished | ~20 lines of Python, 3 flags | low; the size of the gain rests on one evening's log |
| 2 | Split the brain: 14-20 layers on the AMD card, reflex on the processor | with #1: 1.80x at 14 layers, 1.97x at 18, **2.06x** at 20 + 8-bit memory + 6-word drafts | flags only | medium: 18+ layers is within 0.25 GB of the card's limit; 8-bit memory on the card is untested |
| 3 | Draft only when it pays | writing +5-10% on mixed work, +28-60% on edits; removes a 14-29% loss on prose | flags + ~10 lines | low |
| 4 | Read less: raise the saved-reading hit rate, keep context short | +23% tonight, +36% once the shortage is gone, if half the new prompt comes from the SSD library | Atlas code (KV tree, planned) | low |

**Needs the owner's OK or new code:**

| # | Action | Predicted | Cost | Risk |
|---|---|---|---|---|
| 5 | Overlap kernel (fetch ahead, 2 MB pages) | +12% average task, up to +33% plain writing | compiler install, days of work | high: the 0.6 overlap is a guess; test T3 first |
| 6 | 4B brain entirely on the card | **4.3x** (42 s; writes ~10, reads ~50 words/s; 43 Wh per 100 tasks instead of 125) | 2.5 GB download | high on quality: must pass Fresh-B and Daily-10 first |

**1. Engines and memory.** (a) When tonight's run has finished, and with the owner's OK, stop the
leftover engines (PIDs 30676 and 39548). Not before: the running benchmark is being served by 30676.
(b) `atlas/engine.py`, `Engine._launch`: before starting an engine, ask `/health` on the port; if
something already answers, do not start a second one (stop with a clear message, or reuse it on
purpose); open the log with "a"; always stop child engines on exit. Until then run one Atlas at a
time. (c) `atlas/config.py`, `BRAIN_ARGS`: `-c 8192 -np 2 --cache-ram 1024` instead of
`-c 20480 -np 5`. `-c` is shared out over the slots, so this keeps today's 4,096 words per slot.
Tonight only slot 0 was used; `ATLAS_K` still defaults to 4 in `config.py` although PROGRESS decided
K=1. If best-of-4 writing is wanted, keep `-np 5 -c 20480` (each extra slot costs 1.1 GB). Keep the
prompt cache at 1 GB, not 0: it is saved reading in RAM (the simulator counts only its memory).
Expect the brain engine's private memory to fall from 13.2 GB to about 3-4 GB.

**2. Split.** Brain: add `-dev Vulkan1 -ngl 14` and drop `--no-op-offload`. Reflex: use today's
`REFLEX_ARGS_FALLBACK` (processor, 2 threads) so the card belongs to the brain. Then 18 layers.
20 layers only fit with 8-bit short-term memory (`-fa on --cache-type-k q8_0 --cache-type-v q8_0`),
and only if test T1b shows the card handles it; saved readings in `data/kv/` made before that
switch will not load and are simply read again once.

**3. Drafting.** Tonight: acceptance 38-100% per call, 75.5% overall, always 3 words per round. One
round costs 0.47 s of brain pass + 0.15 s of drafter + 0.20 s the model cannot explain, for 3.3
words. Break-even is ~70% acceptance: at 55% drafting loses 14%, at 40% it loses 29%. (i) Send prose
to a request without drafting (older builds: request field `speculative.n_max`; check this build's
server README), or raise `--spec-draft-p-min` to 0.9. (ii) For edits and code try
`--spec-draft-n-max 6` (model: 6.1 words/s at 99% acceptance against 4.9 with 3). (iii) Test whether
the 0.20 s is thread hand-over: `--poll 0 --spec-draft-poll 0`; if it goes, drafting gains 20-30% more.

**4. Reading less.** A word found in the SSD library costs 0.07 ms instead of 80 ms. Context also
costs: 18.6 microseconds per context word per written word, so a writer call carrying 2,000 words
of context writes 11% slower than one carrying 300.

## (c) New compression ideas (beyond experiments a-d)

A rule the fitted law gives for free: **skip beats thin.** Thinning bits shortens only the RAM part
(75% of a written word, almost none of reading or draft-checking). Skipping weights shortens both
parts in every lane. All four are unproven; none is a searchable knob yet (gains computed by hand
from the law).

**C1. Preview-then-skip neurons in the knowledge layers.** Known idea (Deja Vu, Apple's "LLM in a
flash"); new here: no retraining, a bit-plane preview as the predictor, and RAM bytes as the target.
- Maths: the knowledge layers are 70% of the bytes fetched per word. Neuron j adds
  x_j * W_down[:, j] with x_j = silu(W_gate[j,:] h) * (W_up[j,:] h). Compute a cheap preview of x_j
  from the top 2 bit planes of the two rows; if |x_j| * ||W_down[:, j]|| is under a per-layer
  threshold, drop the neuron: no more planes of its two rows, none of its column. A dropped neuron
  costs 2 x 2 bits instead of 3 x 4.5, so about 70% of its bytes and maths disappear.
- Gain: time x (1 - 0.70 x 0.68 x s) for skip rate s, in **both** lanes: s = 0.3 -> about +17%,
  0.5 -> +31%, 0.7 -> +50% on writing and on reading. Quality: the dropped terms are the smallest
  contributions by construction; a lossless floor exists (the engine already rounds x to 8-bit
  integers per block of 256, so anything under 1/254 of the block's largest value is exactly 0), but
  my guess is that floor is only a few percent, because this model's gate never outputs exact zeros.
- Cheapest falsification: Colab T4, +30 minutes inside experiment (b)'s data pass: drop the lowest
  30 / 50 / 70% of neurons per word, measure KL against the untouched model, and count how many of
  them a 2-plane preview finds. **Kill if 30% costs more KL than the 4-bit file itself costs.**

**C2. Certified short-list for the word chooser (output layer).** Exact. Known maths (exact
inner-product search with SVD bounds, e.g. FEXIPRO), new place.
- Maths: the output layer is 0.51 GB of the 4.67 GB fetched per written word (11%), read in full to
  score all 151,936 tokens, although Atlas only needs the best one (temperature 0). Keep a basis V
  (4096 x r) of the layer, c_i = V^T w_i in 8 bits, and rho_i = ||w_i - V c_i||. Per word:
  a = V^T h, preview p_i = c_i . a, upper bound u_i = p_i + rho_i ||h - V a||. Fetch the real row
  only while u_i can still beat the best real score found. The winner is provably the same token.
- Gain: with r = 256 the preview is 39 MB; if under 5% of rows are fetched, bytes per word fall 9.5%
  and maths 9%: plain writing +10%, with drafting ~+5%, average task +2-3%. Reading is untouched
  (the output layer is not used while reading).
- Cheapest falsification: Colab (CPU is enough), 15 minutes: the output matrix plus 5,000 hidden
  states from Atlas prompts; count rows that survive the bound at r = 64 / 128 / 256.
  **Kill if more than 30% survive at r = 256** (possible: these layers have slowly decaying spectra).

**C3. Short-term memory in the query's subspace (low-rank, 8-bit).** Known combination (Palu, LoRC,
Eigen Attention); the query-aware basis and the SSD-library use are ours.
- Maths: per layer and head keep a fixed basis B and store B^T k in 8 bits; attention needs only
  q.k = (B^T q).(B^T k). Choose B to minimise E[(q^T (I - B B^T) k)^2] (top eigenvectors of
  Sigma_q Sigma_k, not plain PCA); for values, align B with the output matrix, since v only matters
  through W_o v. Bytes per context word: 147 KB x (r/1024) x (8/16); r = 256 gives 18 KB (8x less).
- Gain: saved readings 8x smaller (312 MB -> 39 MB for the 2,100-word file) and the engine's 3 GB of
  short-term memory becomes 0.4 GB, which removes tonight's shortage at the root. Speed with long
  context: +5% at 850 words, +12% at 2,000, +43% at 8,000 **if** attention maths also shrinks.
- Catch: Qwen rotates keys by position (RoPE). A fixed basis commutes with that rotation only if it
  is built from whole rotation planes, so for keys either the basis is restricted (less compression)
  or keys are rebuilt before use (bytes saved, maths not). Values have no such limit.
- Cheapest falsification: Colab T4, 30 minutes: collect q, k, v on 64 Atlas prompts; project to
  r = 128 / 256 / 384 with 8-bit rounding, with and without the plane restriction; measure KL.
  **Kill if r = 256 costs more than one tenth of the 4-bit file's own KL.**

**C4. Two-resolution checking with a certificate.** Check drafted words with the top ~2.6 bits of
nested planes and re-run only doubtful positions at full precision (threshold chosen as in
experiment c). Ranked low: it shortens only the RAM part of a checking pass (0.19 s of ~0.8 s per
round), so even a perfect version gains under 15%. Free to falsify from experiment (c)'s logits.

Rejected by the model: entropy-coded weights (-67%), codebook formats (measured: 44% slower).

## (d) How the four GPU experiments plug in

`python design/hwsim.py --exp results.json` reads each notebook's own `results.json` (repeat `--exp`
for several). Until then the simulator uses each experiment's PASS line. Baseline for this table:
today's flags without the memory shortage (129 s, writes 4.01 with drafting, 3.80 plain).

| Experiment | Field read | Knob it sets | Average task at the PASS line | Writing |
|---|---|---|---|---|
| (a) Pulse decoding | `summary.pulse_vs_control_accept_points_k4` | acceptance +5 points | +2.0% | +4.6% |
| (c) Noise-floor acceptance | best `held_out.*.gain_pts` with fidelity loss <= 0.1 | acceptance +3 points | +1.2% | +2.8% |
| (b) Water-filling planes | `realized.cond*.saved_bits` nearest 3 bits | -0.7 bit fetched per weight; kernel cost x1.2 (assumed) | -7.0% (kernel x1.2) / +2.8% (x1.0) | plain: +7% (x1.2), +12% (x1.0), +20% at 1.1 bits |
| (d) Q3 + repair add-on | `gap_closed`, `adapter_mb` | allows the 3-bit file at 4-bit quality | **-8.9%** (3-bit decode is 1.42x dearer; reading -15%) | plain +9%; with drafting -2% |

Honest reading: on Atlas's measured mix each experiment is worth a few percent even if it passes,
because reading and draft-checking are processor-bound. (a) and (c) act only through drafting, so
they also need action 3. (b) is decided by the cost of a kernel that does not exist yet. (d) would
make the average task slower with today's 3-bit kernel. If GPU hours are short, the C2 (15 min) and
C1 (30 min) measurements come first.

## What is speculative

- Measured: every speed in the calibration list, memory sizes, tonight's process and memory readings.
- Predicted from measured parts: the split with op-offload on (Test A measured 14 and 22 layers).
- Predicted, never measured: the split with op-offload off; 6-word drafts; the memory diet's gain
  (the pressure knobs come from one evening's log); 8-bit memory on the card; everything about the
  4B; anything needing a kernel (the 0.6 overlap and the x1.2 planes kernel are guesses).
- Not modelled: the benefit of the prompt cache; more than 4 parallel writers; prompts under 100 words.
- Set-up D comes from a heuristic search over bit allocations; restarts gave 2.4x-2.7x. Its quality
  rule comes from the 0.6B sensitivity map: a ranking aid, not a promise.
- Energy uses estimated watts (25 W processor, +12 W card); the battery receipt is still pending.
- C1-C4: unproven ideas with kill lines; C1's and C2's gains could turn out to be zero.

## Appendix: tests for tonight, once the benchmarks have freed the processor (no downloads)

Run from the project folder in PowerShell, with Atlas's engines stopped so RAM and card are free.
Flag names were checked against the text inside this build's files (b12977) without running it;
confirm value spellings with `--help` first.

```powershell
$M = "$env:USERPROFILE\.ollama\models\blobs\sha256-a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f"

# T0 (10 s) who is alive and who listens. Expect ONE brain and ONE reflex engine.
Get-Process llama-server | Select-Object Id, StartTime, @{n='GB';e={[math]::Round($_.PrivateMemorySize64/1GB,1)}}
netstat -ano -p TCP | Select-String ":8091 |:8092 "

# T1 (8 min) the split, op-offload on (0) and off (1). 512 words read, 64 written. Vulkan1 = AMD card.
engine\vulkan\llama-bench.exe -m $M -dev Vulkan1 -t 4 -ngl 0,14,20 -nopo 0,1 -p 512 -n 64 -r 1 -o md
#   model, read / write:   ngl 0:  on 20.3 / 2.74   off 12.2 / 3.86
#                          ngl 14: on 23.0 / 3.61   off 16.1 / 4.74
#                          ngl 20: on 23.9 / 4.09   off 18.0 / 5.11
#   "off" idea passes if ngl 14 off writes >= 4.4; it is dead at <= 4.0.

# T1b (2 min) does the card handle 8-bit short-term memory? Compare with T1's "ngl 14, on" row.
engine\vulkan\llama-bench.exe -m $M -dev Vulkan1 -t 4 -ngl 14 -nopo 0 -fa 1 -ctk q8_0 -ctv q8_0 -p 512 -n 64 -r 1 -o md
#   pass: both numbers within 10% of that row. If either collapses, stay at 18 layers with normal memory.

# T2 (4 min) 4 against 8 threads, three repeats each. Model: 3.86 against 4.07 (+5%).
engine\cpu\llama-bench.exe -m $M -t 4,8 -p 0 -n 96 -r 3 -o md

# T3 (10 s, uses 2 GB of RAM) how fast can this RAM really move bytes with 1, 2 and 4 workers?
python design\hwsim.py --membench
#   if 4 workers move clearly more than 24 GB/s, the engine leaves memory speed unused: action 5 is worth more.

# T4 (2 min) after the diet (action 1): restart Atlas, run one task, then
Get-Process llama-server | Select-Object Id, @{n='GB';e={[math]::Round($_.PrivateMemorySize64/1GB,1)}}
Get-Counter '\Memory\Pages/sec','\Memory\Available MBytes' -SampleInterval 2 -MaxSamples 5
#   pass: brain engine about 3-4 GB (was 13.2), pages/s near zero, brain log back to ~4 words/s with drafting.
```

T5 (8 min) drafting. In `bench/testC.py`, put these three lines in the `setups` list in place of the
four `q3_...` lines (measured on 12-04; put them back afterwards), then run
`python bench/testC.py draft-q3`. Results are added to `bench/testC-results.json` under new names.

```python
("d_n3", NOPO + ["-md", str(DRAFT), "-ngld", "0", "--spec-type", "draft-simple", "--spec-draft-n-max", "3"]),
("d_n6", NOPO + ["-md", str(DRAFT), "-ngld", "0", "--spec-type", "draft-simple", "--spec-draft-n-max", "6"]),
("d_n6_poll0", NOPO + ["-md", str(DRAFT), "-ngld", "0", "--spec-type", "draft-simple", "--spec-draft-n-max", "6",
                       "--poll", "0", "--spec-draft-poll", "0"]),
```

Model (new code / edit, words per second): `d_n3` 4.0 / 4.1 (measured 3.95 / 4.16 on 12-04);
`d_n6` 4.1 / 4.9; `d_n6_poll0` up to 5.7 on the edit if the unexplained 0.2 s per round is thread
hand-over. If the log still shows 3 drafted words per round with `d_n6`, the round length is fixed
inside this build and part (ii) of action 3 is void.

After each test, put the measured number into `calibration_points()` in `hwsim.py` and re-run
`--selftest`: the model must stay within its error, or be corrected.
