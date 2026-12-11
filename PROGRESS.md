# Atlas: Progress Log

Newest entries at the bottom. Every result, failure and decision goes here.

---

## 2026-12-04: Step 0, Setup
- Created `CLAUDE.md` (vision + rules), this `PROGRESS.md`, local git repo.
- Decision: git is local only, never pushed.

## 2026-12-04: Step 1, Diagnose

### Hardware (HP ZBook 15u G6)
| Part | Value | What it means |
|---|---|---|
| CPU | Intel Core i7-8565U, 4 cores / 8 threads, 1.8 GHz base, L2 1 MB, L3 8 MB | 2018 low-power (15 W) laptop chip. Has AVX2 (good, llama.cpp uses it), no AVX-512. Slows down when hot. |
| RAM | 16 GB (15.8 usable) = 2 × 8 GB DDR4, **dual channel**, running at 2400 MT/s | Dual channel is good. 2400 is the CPU's max (the sticks are rated 2667). Theoretical bandwidth ≈ 38 GB/s. |
| RAM free at test time | 5.1 GB (Chrome was using ~3 GB) | An 8B model needs ~5–6 GB, so there's very little headroom. |
| Page file | 13 GB, peak use 3.1 GB | Windows has swapped to disk before. |
| Disk | Toshiba KXG50 512 GB **NVMe SSD**, 241 GB free | Fast. Plenty of room for models and KV-cache files. |
| GPU 1 | Intel UHD 620 (integrated) | Too weak; Ollama ignores it. |
| GPU 2 | **AMD Radeon Pro WX3200, 4 GB** | Small workstation GPU. Ollama uses it via Vulkan but only 14 of 37 model layers fit. |
| Power plan | Balanced | |

### Ollama (v0.40.16)
- Models: `qwen3:8b` (5.2 GB), `qwen2.5-coder:1.5b` (986 MB).
- `ollama ps`: nothing loaded right now.
- VS Code uses the **Continue** extension: chat/edit with `qwen3:8b` (context 8192), autocomplete with `qwen2.5-coder:1.5b`. Code indexing turned off.

### Why each VS Code answer takes 5–13 minutes (measured from Ollama's server.log, 11 Nov)
| Request | Prompt tokens read | Read time | Tokens written | Write time | Total |
|---|---|---|---|---|---|
| task 1923 | 1,988 | 152 s (13 tok/s) | 1,086 | 660 s (1.6 tok/s) | 13.5 min |
| task 3013 | 2,041 | 141 s (14 tok/s) | 1,300 | 670 s (1.9 tok/s) | 13.5 min |
| task 4317 | 3,752 | 307 s (12 tok/s) | 294 | 204 s (1.4 tok/s) | 8.5 min |
| task 86 | ~100 | ~7 s | 924 | 330 s (2.8 tok/s) | 5.6 min |

Causes, biggest first:
1. **Qwen3 "thinks out loud" before answering.** It writes 900–1,300 hidden thinking words per answer. Writing is the slowest part, so that alone is 5–11 minutes.
2. **Writing speed is very slow: 1.4–3 tokens/s.** The model is split: 14 layers on the small AMD GPU, 23 on the CPU, so every word bounces between them. Speed also dropped from 3.0 to 1.4 tok/s over the session, which points to the 15 W CPU **overheating and slowing down** and/or memory pressure (to be checked in Step 2).
3. **Continue sends a big prompt (2,000–5,700 tokens) and the model re-reads it every time.** Reading runs at only 12–27 tok/s, so that's 2.5–5 minutes before the first word. The log shows Ollama's prompt cache almost never matched (the start of the prompt kept changing), so nothing was reused. This is exactly the problem Atlas's "never re-read" idea targets.
4. **Model reloading: not the main problem.** But on 10 Nov Ollama spent ~7 minutes at start-up on a GPU detection step that timed out (once per Ollama start).

Conclusion: the time goes to **(thinking words × slow writing) + (big prompt × slow reading)**. Hypotheses to test in Step 2: thinking off, CPU-only vs GPU split, a coder model instead of a thinking model, temperature/throttling.

## 2026-12-04: Decisions (planning discussion)
- **Dev model gates:** Fable 5.2 = most ambitious/novel design · Opus 5.5 = judgment (plan, architecture, review) · Sonnet 5.5 = routine coding · Haiku 5.5 = mechanical (benchmark loops, log scans). Big outputs go to cheap helpers, which return summaries only.
- **Runtime gates (proposed, pending measurements):** 0 saved skill / seen-before → 1 Qwen3-0.6B → 2 Qwen3-4B → 3 Qwen 7–8B coder or Qwen3-Coder-30B-A3B → 4 cloud (off by default).
- **Focus: coding first.** Content/sales direction (voice print, taste engine, results loop) considered and parked for later.
- **Language:** Python for agent logic, llama.cpp for engine. Lower-level languages only as late polish (est. 10–30%), since the bottleneck is memory bandwidth.
- **Owner's benchmark:** native feel = <1 s to first visible response, 15–20 words/s streaming, instant repeats.
- **Key insight:** the AMD WX3200's memory (~96 GB/s) is 2.5–4× faster than system RAM, so the main brain should live on the GPU if drivers cooperate → Test A.
- Plan (PLAN.md) on hold until Test A and the expert-locality study (Test B) are done.

## 2026-12-04: Recovered lost VS Code code
- The 11 Nov Continue chat built a "Smart Waste Management" nature-themed landing page. File save failed ("no dirs provided": no folder open in VS Code), so it was never written to disk.
- Recovered 3 versions from the chat history into `recovered/`. The "live preview link" Qwen gave was invented (sandbox not found), an example of why Atlas must verify results.

## 2026-12-04: Test A setup (GPU vs CPU)
- llama.cpp build **b12977** (official ggml-org GitHub release; the release tagged "latest", v1.1.1, contained only a placeholder text file, so it was skipped). CPU-x64 and Vulkan-x64 zips, SHA-256 verified, in `engine/` (git-ignored).
- Vulkan sees: Intel UHD 620 (shares RAM, ignored) and **AMD WX3200, 3,464 MiB free**. Note: driver reports no fp16 and no int-dot support.
- Using the Ollama model files directly (no download): qwen2.5-coder:1.5b (0.92 GB), qwen3:8b (4.87 GB). Owner chose not to download Qwen3-4B for now.

## 2026-12-04: Test A results (llama-bench, 512-token read / 128-token write, 2 reps)
| Model | Setup | Reading (tok/s) | Writing (tok/s) |
|---|---|---|---|
| qwen2.5-coder 1.5B (0.93 GB) | AMD GPU, all layers | **132.2** | 18.3 |
| qwen2.5-coder 1.5B | CPU, 4 threads | 80.8 | **20.2** |
| qwen2.5-coder 1.5B | CPU, 8 threads | 81.5 | 19.5 |
| qwen3 8B (4.86 GB) | CPU, 4 threads | 12.4 | 4.23 |
| qwen3 8B | AMD GPU 14 layers (Ollama-like) | **22.6** | 3.68 |
| qwen3 8B | AMD GPU 22 layers | 20.2 (±4.1) | 4.31 (±0.6) |
| *qwen3 8B via Ollama/VS Code, 11 Nov log* | *14 layers GPU* | *12–27* | *1.4–3.0* |

**Verdict:**
- **Hypothesis "main brain on the GPU = native speed" is FALSE for this card.** The WX3200 reads prompts ~1.6–1.8× faster but does not write faster. Its Vulkan driver lacks fp16 and int-dot support, so it is compute-limited, not memory-limited. Corrects the "key insight" above.
- **The CPU is already at its memory-speed ceiling:** 8B writes 4.23 tok/s × 4.86 GB ≈ 20.5 GB/s; 1.5B ≈ 18.8 GB/s. The real RAM bandwidth is ~20 GB/s. No language, engine or setting will make the CPU write faster. Only **fewer bytes per word** will: smaller or compressed models, sparse experts, drafting, saved skills.
- Writing-speed predictions from this ceiling: Qwen3-4B Q4 (2.33 GB) ≈ 8–9 tok/s; native 15–20 tok/s needs ≤ ~1–1.3 GB read per word (or drafting).
- **4 threads = 8 threads** (use 4).
- **Clean llama.cpp on CPU already beats the Ollama setup:** 8B writes 4.2 vs 1.4–3 tok/s.
- **Where the GPU still helps:** (1) prompt reading (+60–80%); (2) running the **drafter** on its own memory, so drafting doesn't compete with the CPU for system RAM bandwidth (1.5B writes 18 tok/s there).
- Prompt reading stays slow even with the GPU (~20 tok/s for 8B → ~100 s for a 2,000-token prompt), so **saved reading (KV cache on SSD) is the most important speed lever**.

## 2026-12-04: Test C results (saved reading + drafting), qwen3:8b, thinking off
**Part 1, saved reading (KV cache to SSD), ~2,100-token Python file:**
| | Without | With saved reading (after full engine restart) |
|---|---|---|
| Reading the file | 108 s (19.4 tok/s) | **0.15 s** restore from SSD |
| New question answered (wall time) | 119 s | **12 s** (only 16 new tokens to read) |
| Save | — | 0.7 s, 312 MB file |
→ ~30× faster time-to-answer on known context. **Confirms "never re-read" as the #1 lever.**

**Part 2, writing 200 tokens (server runs; see correction below):**
| Setup | New code (tok/s) | Code edit (tok/s) | Notes |
|---|---|---|---|
| Plain 8B | 2.73 | 2.46 | |
| + copy-drafting (ngram-mod) | 2.66 | **3.20** | +30% on edits; 122/209 guesses accepted (58%). No gain on new code |
| + qwen2.5-coder 1.5B drafter on AMD GPU | — | — | **FAILED:** "target and draft vocabs are not compatible" (Qwen2.5 ≠ Qwen3) |

**Correction found by follow-up check:** not heat. The **Vulkan build slows CPU writing even with 0 GPU layers**: 8B tg64 = 4.35 tok/s (CPU build) vs 2.70 (Vulkan build, ngl 0). All Part 2 server speeds are ~38% too low; relative gains (copy-drafting +30%) still hold.

**Next actions (pending owner OK):** find the Vulkan setting that avoids the CPU slowdown (e.g. no op-offload); get a same-family drafter (Qwen3-0.6B, ~0.5 GB official) and measure real drafting.

## 2026-12-04: Fixes + real drafting test (qwen3:8b on CPU, 200 tokens, greedy)
**Fix 1:** `--no-op-offload` removes the Vulkan-build CPU slowdown (bench, 8B tg64: 2.47 → 3.64 tok/s; CPU build 3.36 in the same conditions, download running in parallel). Trade-off: op-offload is what made prompt *reading* faster on the GPU (~20 vs ~12–13 tok/s). Best would be op-offload for reading only (to investigate).
**Fix 2:** Qwen3-0.6B-Q8_0.gguf (610 MB, official Qwen HF, SHA-256 verified) in `models/` as a same-family drafter.

| Setup | New code (tok/s) | Code edit (tok/s) | Draft acceptance (new / edit) |
|---|---|---|---|
| 8B plain, fixed (no op-offload) | 3.60 | 3.43 | — |
| + Qwen3-0.6B drafter on AMD GPU | 3.44 (−4%) | 4.09 (+19%) | 70% / 99% |
| + Qwen3-0.6B drafter on CPU | **3.95 (+10%)** | 4.16 (+21%) | 74% / 99% |
| + GPU drafter + copy-drafting | 3.62 (0%) | **4.41 (+29%)** | 70% / 66% |
| *(earlier server baseline, before fix)* | *2.73* | *2.46* | |

**Verdict:**
- The fix alone gave +32–39% writing speed vs the earlier server runs.
- Drafting works now (Qwen3 pair; acceptance 70–99%) but **gains are capped at ~10–30% on this CPU**. Checking 3–4 drafted words at once costs the CPU ~3× a single word, because it is weak at batched maths (no fast int-dot instructions; same reason prompt reading is only ~12–20 tok/s). On a stronger machine the same acceptance rates would give ~2×.
- The GPU drafter is no better than a CPU drafter here (sync overhead); GPU + copy is best on edits.
- **Practical 8B ceiling on this laptop ≈ 4–4.4 tok/s.** Going beyond needs fewer bytes per word (smaller/sparse active core), confirming the Cartographer / small-core direction.
- **Estimated VS Code-style answer now:** known context restored (~4 s) + 300-token answer at ~4 tok/s ≈ **~80 s total, vs 8–13 min before** (~6–10× faster), before any model change.

## 2026-12-04: Step 4, Atlas prototype v0 built + live run (Test D)
**Built** (`atlas/`, Python standard library only):
- ladder (gate 0 seen-before → 1 crystal → 2 reflex Qwen3-0.6B on AMD GPU → 3 brain qwen3:8b on CPU),
- tools with safety in code (shell always asks; files only in `workspace/`, overwrite asks; http(s) links only),
- crystallization v0 with built-in self-test,
- saved reading of each brain's fixed instructions on SSD,
- grammar-forced JSON tool calls (engine writes the fixed JSON parts),
- SQLite task log, energy estimate.
- 13 unit tests (`python -m unittest tests.test_atlas`), all passing. pytest could not be installed (folder path too long for Windows, WinError 206), so tests use built-in unittest.

**Live run, real models** (owner "yes" simulated; browser dry run):
| Request | Gate | Time | AI words read/written |
|---|---|---|---|
| create a file hello.txt containing Hello Atlas | reflex | 2.05 s | 20 / 41 → skill learned |
| create a file notes.txt containing Buy milk | **crystal** | **0.002 s** | 0 / 0 |
| open github.com | brain (reflex said "not simple") | 28.3 s | 82 / 90 → skill learned |
| open python.org | **crystal** | **0.002 s** | 0 / 0 |
| what is the capital of France? | brain | 12.4 s | 32 / 45 → answer remembered |
| What is the capital of France | **seen-before** | **0.000 s** | 0 / 0 |
| list the files in the workspace | reflex | 1.79 s | 15 / 38 → skill learned |
| write is_prime(n) with docstring, save to prime.py | brain | 83.1 s | 260 / 273 → not crystallized (content made by AI: correct v0 refusal) |

- 8/8 succeeded; **37.5% of tasks needed no AI**. The generated `prime.py` is correct (primes < 30 verified).
- Repeats are **~1,000–14,000× faster** than the first run (0.002 s vs 2–28 s).
- Saved reading works: the brain read only 32–82 new words per request instead of its ~1,000-word instructions (first warm-up 19.8 s, saved to SSD).
- Engine start: reflex 2.6 s, brain 10.8 s.
- Reflex judgment is imperfect: it escalated "open github.com" and the France question to the 8B (safe but slow). Tuning the reflex is a Phase 2 target.
- **Safety fix after the run:** the skill "open {p0}" was too broad ("open my email settings" would match). Blanks that were one word in the example now only match one word. Test added.
- Energy figures are still estimates (time × typical watts); the battery-sensor receipt is pending.

## 2026-12-04: Step 5 input, owner's daily tasks + decisions
Owner's daily work: (1) operate AI for R&D + generate content, (2) post to Note.com, blogs, X, YouTube, Facebook/Meta, (3) draft documents, (4) use CRM, (5) coding, (6) open messages and respond.
- **Focus decision: BOTH coding and content/sales workflows** (same architecture; add tools/skills). Supersedes "coding first".
- **CRM:** owner's own CRM, **the owner's CRM** (connection method to be confirmed).
- **Messages:** Gmail/Outlook, WhatsApp, LinkedIn, Slack/Teams. Atlas drafts; sending always needs owner's yes.
- **Posting:** "Draft + I post". Atlas writes each channel's version and opens the posting page; the owner publishes.

## 2026-12-04: Step 5, Atlas-Daily-10 **baseline v0** (fixed sample inputs, `bench/daily10.py`)
Owner's daily work as 15 runs (9 task types; the owner's CRM CRM not tested yet). Automatic checks act as the owner's "did that work?". Results file: `bench/daily10-baseline-v0.json`.
| Run | Task | Gate | Check | Time |
|---|---|---|---|---|
| T1a/b | Research a Wikipedia page → 5 key points | brain | ✅ ✅ | 334 s / 315 s |
| T2a | Different posts for X (<280) + Facebook | brain | ❌ same 512-char text in both files | 265 s |
| T2b | Different posts for LinkedIn + Note.com | brain | ❌ stopped: too many steps | 206 s |
| T3 | Blog → X thread + YouTube outline | brain | ❌ too many steps | **1,030 s** |
| T4a/b | Copy draft to clipboard + open X compose | — | ❌ ❌ **Atlas bug**: `powershell` not found by Python (needs full path) | — |
| T5a | Proposal for Acme from template | reflex | ✅ but weak: 0.6B wrote a tiny file and skipped the template | 6 s |
| T5b | Proposal for Sakura (repeat) | crystal | ❌ **WRONG SKILL**: replay wrote to proposals/acme.md | 0.007 s |
| T6 | Meeting notes → report | brain | ❌ too many steps | 573 s |
| T8 | slugify() coding | brain | ❌ wrong regex (deletes most text) | 71 s |
| T9a/b | Replies to boss / friend | brain | ❌ ❌ too many steps | 215 s / 244 s |
| T10a | Open 4 morning tabs | brain | ✅ → skill | 71 s |
| T10b | Same (repeat) | **crystal** | ✅ | **0.002 s** |
**5/15 checks passed.** No-AI share 33%. Warm-up 85 s (brain saved-reading 36.7 s first time).

**Findings:**
1. **Wrong-skill failure (critical):** a weak first result + weak check → a skill whose file path stayed fixed. Fix: a value that appears verbatim in the request (file names!) must always become a blank; stricter checks.
2. **Atlas bugs (mine):** PowerShell path; brain loops until the 6-step limit on multi-file writing (cause unknown, so per-step logging is needed).
3. **Model gaps:** per-channel variants, long documents and correct code are unreliable and slow (4–17 min) for the 8B.
→ Fix the Atlas bugs, then rerun as **baseline v0.1** so the baseline measures the models, not my bugs.

## 2026-12-04: Fixes after v0 + **baseline v0.1** (the official "before" picture)
**Fixes:**
- PowerShell full path (clipboard/shell crash).
- Skill safety rule: request values (file names etc.) always become blanks; an echo of the request is refused. New test.
- Brain loop: the model invented non-existent templates and repeated the same failed call 5× (deterministic at temperature 0). Fixed with clearer instructions, a code-enforced repeat guard, and an empty "answer" on tool steps (less chatter). Diagnostic: reply task went from 6 failing steps to 3 clean steps (~3 min).
- Stricter proposal check; per-step logs saved in the results.

**Baseline v0.1 results** (`bench/daily10-baseline-v0.1.json`):
| Run | Task | Gate | Check | Time | Notes |
|---|---|---|---|---|---|
| T1a/b | Research → 5 key points | brain | ✅ ✅ | 172 s / 212 s | tried a non-existent template first, then wrote |
| T2a | X (<280) + Facebook posts | brain | ❌ | 264 s | X post 475 chars (too long) |
| T2b | LinkedIn + Note.com posts | brain | ❌ | 225 s | identical text in both |
| T3 | Blog → X thread + YouTube outline | brain | ❌ | 964 s | both written, ran out of steps |
| T4a | Copy draft + open X compose | brain | ✅ → skill | 73 s | included a pointless template step (now part of the skill) |
| T4b | Same for another draft | **crystal** | ✅ | **0.29 s** | |
| T5a/b | Proposals from template | brain | ✅ ✅ | 80 s / 152 s | fills template correctly; date wrong (2023, model doesn't know today), "$" lost; not saved as skill (ambiguous blanks) |
| T6 | Meeting report | brain | ✅ | 111 s | |
| T8 | slugify() coding | brain | ❌ | 64 s | same wrong regex again |
| T9a | Reply to boss | brain | ✅ | 142 s | good, answers both questions |
| T9b | Reply to friend | brain | ⚠️ **false pass** | 56 s | reply = copy of the friend's message; check too weak |
| T10a | Morning tabs | brain | ✅ → skill | 70 s | |
| T10b | Same (repeat) | **crystal** | ✅ | **0.002 s** | |
**Score: 11/15 by automatic checks → 10/15 after review** (v0: 5/15). Avg brain task 119 s. No-AI share 18% (2 of 11 successes).

**Remaining issues (next fixes, not yet done):** hide fill_template unless the owner mentions a template (the model over-uses it); give the model today's date; reply check must reject copying the input; T2 per-channel variants and T8 coding are model capability gaps (Weights Lab / Expert Forge targets).

## 2026-12-05: Weights Lab Round 1: sensitivity map + simulator vs standard quantization
**Setup:** Qwen3-0.6B, 8-bit file as reference. Damage = mean KL divergence vs the reference on 40k chars of unseen Python code (stdlib unittest/logging/concurrent/xml); importance matrix from different code (json/email/http/asyncio/collections). Each part squeezed alone to 2/3/4 bits: 22 groups × 3 levels = 66 measurements (~1.6 min each). Simulator = additive log-linear model + greedy "best quality per byte" allocation. All variants built from the 8-bit file with the same code importance matrix. Script `bench/wlab/round1.py`, data `bench/wlab/round1-results.json`, log `bench/wlab/round1.log`.

**Sensitivity map (damage at 2-bit, early / middle / late layers):** ffn_down 0.091/0.050/0.043 · ffn_up 0.074/0.055/0.045 · attn_v 0.072/0.047/0.027 · ffn_gate 0.069/0.032/0.034 · attn_output 0.057/0.055/0.018 · attn_q 0.034/0.030/0.028 · attn_k 0.033/0.026/0.024 · token_embd 0.241 (most fragile by far). Early layers 1.5–3× more fragile than late. Each extra bit cuts damage ~2.5–4×.

**Head-to-head at equal file size** (damage ↓, same-top-word % ↑):
| Size | Standard | llama.cpp auto (`--target-size`) | **Ours (simulator)** |
|---|---|---|---|
| 397 MB (Q4_K_M) | 0.061 / 90.4% | 0.046 / 91.9% | **0.038 / 91.9%** |
| 347 MB (Q3_K_M) | 0.197 / 83.2% | 0.079 / 89.1% | **0.076 / 89.3%** |
| 296 MB (Q2_K) | 0.684 / 67.8% | 0.198 / 82.4% | **0.197 / 82.6%** |
- Vs standard: **38% / 62% / 71% less damage** at the same size.
- Vs llama.cpp's own automatic allocator: 17% better at 4-bit, about equal at 3- and 2-bit. Honest reading: smart bit allocation is real but **not new**; llama.cpp already does a similar thing. Our edge is small.
- Simulator predictions 0.045 / 0.101 / 0.234 vs actual 0.038 / 0.076 / 0.197: always 16–33% pessimistic (damage adds up slightly less than linearly), but **the ranking is right**, so it is usable for choosing.
- Speed (writing, CPU, 4 threads): ours 47.4 vs standard 50.4 tok/s at 4-bit (−6%); 49.4 vs 53.2 at 2-bit (−7%). Cause: more q5_k/q6_k parts, which have slower kernels. Smaller file ≠ automatically faster on this CPU at 0.6B scale.
**Decision:** Round 1 = good tool (sensitivity map + simulator), modest gain. Breakthroughs must come from Round 2 methods (rotations, lattice codes, shared dictionary, memory table, self-speculation). Next: independent Fable design review using these numbers (owner cap: ≤20% of the Fable weekly allowance).

## 2026-12-05: Independent Fable design review (owner cap ≤20% of Fable weekly)
**Cost:** 73k tokens, ~2.7 min; Fable weekly meter still shows 0% (under 1%). No web, no experiments, read-only.
**Fable's headline: "Zoom weights"** (activation-conditional precision): store each FFN neuron as a 2-bit plane + refinement planes; per token, read refinement only for the ~20% of neurons that fire strongly (error scales with activation²; per-token reverse water-filling b_i = b̄ + ½·log2(a_i²‖d_i‖²/geo-mean)). Estimate ~1.6× fewer bytes per token overall. Labelled new as far as it knows (relatives: Deja Vu, CATS, Any-Precision LLM). Confidence 40%; needs a custom kernel (= compiler install, owner OK needed).
**Other components:** fixed-rate ~3-bit lattice codes (llama.cpp IQ3 now; known), zero-byte drafting (copying from context, grammar, crystals; known), MoE Qwen3-30B-A3B as the practical "read only what you need" (known; ~11–13 GB download needs owner OK, 16 GB RAM), knowledge outside weights (retrieval, KV cache, domain imatrix).
**Its verdict on my four-piece design (accepted):** framing good; piece 1 = QuIP#+SeedLM, "2-bit at 4-bit quality" over-claimed (3-bit is the near-lossless point); piece 2 fails a counting argument (cache-sized dictionary ≈ 0.2% of the stream); piece 3 is published (PKM, Memory Layers at Scale) and needs weeks of training; piece 4's byte arithmetic needs ≥90% acceptance, while our 2-bit models agree only 68–83%; cartographer/MoE is the best item. Nothing individually new in mine.
**Honest ceiling:** native feel on novel prose from a dense 8B is not reachable by weight maths alone on 20 GB/s RAM; it needs MoE, a smaller brain or crystals. ~2× on dense 8B is plausible; 15–25 tok/s on edit-heavy work with drafting.
**Proposed first test:** "byte-wall staircase" (requantize the 8B to Q2_K / IQ3_XXS / Q3_K_M / Q4_K_M, plot speed vs size) + batch elasticity (llama-bench at batch 1–16). <1 h, no download. Decides whether every byte saved really converts to speed on this CPU. Waiting for owner OK.

## 2026-12-05: Byte-wall staircase + batch elasticity (Fable's experiment 1+2)
Script `bench/wlab/bytewall.py`, results `bench/wlab/bytewall-results.json`, logs `bench/wlab/bytewall*.log`. qwen3:8b requantized from Ollama's Q4_K_M (speed only; quality of the smaller files not meaningful). CPU build, 4 threads, 64 tokens × 3 reps. IQ3_XXS needed an importance matrix: made a quick one (12 chunks of stdlib code).

**Staircase (writing speed vs file size):**
| Type | GB | tok/s | ×speed vs Q4 | ×predicted by bytes | effective GB/s |
|---|---|---|---|---|---|
| Q4_K_M | 5.23 | 3.82 | 1.00 | 1.00 | 19.9 |
| Q3_K_M | 4.12 | 4.19 | 1.10 | 1.27 | 17.3 |
| Q2_K | 3.28 | 5.31 | 1.39 | 1.59 | 17.4 |
| **IQ3_XXS (lattice-style)** | 3.37 | **2.12** | **0.56 (slower!)** | 1.55 | **7.2** |
- K-quants: ~70% of saved bytes become speed; mostly bandwidth-bound, some decode cost.
- **Lattice/codebook decoding is compute-bound on this CPU: a smaller file wrote 44% slower.** Fable's kill criterion hit → lattice-code ideas (my piece 1, Fable's component 2) are dead on this laptop with llama.cpp kernels. Simple, cheap-to-decode formats only.
- Q4_K_M ran 3.8 tok/s this time vs 4.2–4.4 earlier (laptop busier); all variants under the same conditions.

**Batch elasticity (8B Q4_K_M, time for one pass of k tokens vs 1):** 1 → 1.00 · 2 → 1.18 · **4 → 1.23** · 8 → 2.39 · 16 → 3.21. Batch-8 throughput 3.4× single (above Fable's 2× kill line).
- Checking up to 4 tokens costs about the same as 1 → draft-and-verify has room, if drafts are (nearly) free. Conservative vs real generation step (0.26 s): 4-token pass ≈ 1.8×, still a ~2× opportunity at 3+ accepted per pass.
**Decision:** priority shifts to (1) zero-byte drafting (copy unchanged code lines, grammar-forced JSON, crystal patterns) verified 4 at a time, (2) reading fewer weights (MoE / Fable's Zoom weights), (3) plain K-quant bit allocation from Round 1. Drop lattice codes and self-speculation with a 2-bit core.

## 2026-12-05: Fable round 2 (extra-high reasoning): maths + hardware mechanism
**Cost:** 103k tokens, ~8.8 min, pure reasoning; Fable weekly meter still 0% (under 1%). Total Fable use so far ≈ 176k tokens, meter <1% (owner cap 20%).
**Hardware recorded:** i7-8565U (4C/8T, AVX2, L3 8 MB) · 16 GB DDR4-2400 dual channel · AMD WX3200 4 GB GDDR5 (own memory lane) · Intel UHD 620 · Toshiba XG5 NVMe 512 GB.
**Core idea: "sweep economy + Intelligence Cartographer".**
- Cost model fit to our staircase: time per pass T = bytes/26.5 GB/s + 65 ms fixed (±10%). Fewer bits alone tops out near 6 tok/s; past that, touch fewer weights or settle more tokens per pass.
- Sweep law: tok/s = A(k,α)/(e(k)·T), A = (1−α^k)/(1−α); this CPU's knee k≈4 (our batch test).
- Tokens-only coupling: each device runs a whole stream on its own memory lane and devices exchange only tokens (splitting layers across devices adds times, which explains why the GPU split never helped). CPU+RAM = brain verifying 4–16 tokens per pass; WX3200+VRAM = 0.6B "scout" drafting + bulk prompt reading; SSD = KV snapshots, sleeping experts; CPU cache = zero-byte predictors (copy, grammar, router lookahead). iGPU deliberately unused (shares the RAM lane and the 15 W budget).
- Idle time: pre-read changed files into KV snapshots and predict the next task ("sleep-time reading").
- Weights maths: Zoom planes v2 (0/2/5 bits per neuron per token, table-lookup decode); **firing-conditional calibration** (separate calibration for when a neuron fires vs is quiet; new to its knowledge); error-compensating low-rank adapter (Q3 + LoRA ≈ Q4 quality, runs today via --lora); two-stage output head; usage-weighted MoE expert bits.
- Labelled new: the scheduling law (knee-matched sweep width + tokens-only coupling), firing-conditional calibration, Zoom planes on a bit-serial lookup kernel, choosing dense vs MoE per task by sweep amortisation. The rest is known (PowerInfer, LLM in a Flash, Deja Vu, EdgeMoE, MoE-Infinity, Fiddler, T-MAC, LQER, SpecInfer...).
**Estimates (roofline, unmeasured parts flagged):** 8B with scout 5–7 tok/s; copy spans in edits ≈15 tok/s; 16 parallel streams ≈19–21 tok/s aggregate; + Zoom ≈9–11; 30B-A3B MoE realistic 6–10 tok/s.
**Honest ceiling:** novel prose single stream 6–8 words/s best; 15–20 single-stream is impossible on this RAM with an 8B-class brain. Parallel prose 13–16 aggregate, code edits 10–15+, repeats instant, first visible words <0.5 s via scout.
**First experiment proposed:** two-lane scout: 8B on CPU, 0.6B drafter fully on the WX3200 (earlier Test D had the drafter on the CPU), draft-max 4. Pass ≥5.5 tok/s, kill ≤4.6. Stock binaries, no download, ~2 h. Waiting for owner OK.

## 2026-12-05: R&D Round 3: three Fable tracks at max reasoning (maths, hardware, quality)
Full synthesis: `RND-ROUND3.md`. Cost: ~760k Fable tokens (259k quality, 236k hardware, 265k maths); Fable weekly meter 1% → **6%** (cap 20%).
**Corrections verified against our files:** (1) slugify failure = NUL byte in `textutils.py` from code inside JSON (Atlas bug; logic was right); (2) strict Daily-10 score ≈ 5/15, not 10/15 (invented status/dates, copied posts); (3) GPU-drafter test was already done 12-04 (3.44 / 4.09 tok/s), my rerun proposal withdrawn; (4) 4-token check costs ~1.8× a real step, not ~1.2×; 8B tops out ~12–13 tok/s in any mode.
**Breakthrough candidates:** pulse decoding (8B steers the scout via hidden state; duplex variant new), stall harvesting via hyperthreads (new), answer-before-ask, contract tournament + "quality today becomes speed tomorrow" flywheel, conditional water-filling planes (Zoom generalised, Δr ≈ 0.9–1.3 bit law), noise-floor acceptance with exactness certificate (new), taste moat.
**Honest ceiling:** new text at exact quality ~7 w/s (8B) / ~13 (4B); 30+ visible only if pulse free-run works; replies often instant if pre-written; edits via patches; repeats instant.
**Recommended next (no approvals):** fix harness → strict tested checker → re-score → knee test → best-of-4 tournament on failed tasks. Then Kaggle (owner's account). Owner decisions pending: 4B download (2.5 GB), MoE (11–15 GB), compiler, sample texts, night runs.

## 2026-12-05: Round 3 steps 1–3 (owner OK: "start 1–4")
**Step 1, plumbing fixed** (commit 2c24f12): the brain now chooses the file + instructions; the text itself is written as plain text in a second call (never inside JSON → no NUL-byte bug); K candidates written at once in separate server slots (prompt read once, copied by slot save/restore; slot 0 reserved for the brain's own conversation; server now `-np 5 -c 20480`); contracts in code pick the best (X weighted length, not-a-copy of what was read, channels differ, numbers only from sources, code compiles, no control characters/placeholders); one repair attempt states the exact failed checks. Today's date given to the brain; template tool hidden unless the request mentions a template. 17 tests pass.
**Step 2, strict hidden checker** (`bench/strict_checks.py`, separate from Atlas's own contracts): must-have + must-not per task. Self-test: **68/68 known-bad outputs rejected, 11/11 reference answers pass**. Baseline v0.1 re-scored: **7/15 strict** (was 10/15 soft): T5a/T5b wrong year 2023 (+ T5a missing "$4,000"), T9a claims no risk although the YouTube script is missing, T9b copy of the friend's message; T2a/T2b/T3/T8 still fail. File `bench/daily10-baseline-v0.1-strict.json`.
**Step 3, knee test** (`bench/wlab/knee.py`, llama-batched-bench, 8B Q4_K_M CPU, one run per setting; the k=1 prompt pass is a warm-up artifact, ignored):
| Setting | gen step | 2-token pass | 4-token pass | 8 | 16 | 4 writers total | 8 writers |
|---|---|---|---|---|---|---|---|
| -t 4 -tb 4 | 0.290 s (3.45 tok/s) | 1.94× | 1.38× | 2.86× | 4.23× | 8.0 tok/s (2.32×) | 7.0 |
| **-t 4 -tb 8** (stall harvesting) | 0.261 s (3.84) | 1.13× | **1.13×** | 2.19× | 3.98× | 8.8 (2.29×) | 8.3 |
| -t 8 -tb 8 | **0.246 s (4.07)** | 1.68× | 1.19× | 1.93× | 2.57× | 8.3 (2.04×) | 9.2 |
- Using the second hyperthread for multi-token passes cut the 4-token pass from 1.38× to **1.13×** a normal step (Fable's pass line ≤1.35 → stall harvesting passes, single run so ±noise).
- -t 8 for writing itself: **+18% plain speed** (4.07 vs 3.45 tok/s) — a free win not yet applied (kept -t 4 so the K=1/K=4 comparison stays comparable to the baseline).
- 4 parallel writers ≈ 2.0–2.3× one writer's throughput → best-of-4 costs ≈1.75× the time of one; 8 writers add nothing.

## 2026-12-05: Round 3 step 4: best-of-1 vs best-of-4 on the 8 failed tasks
Strict hidden checker, same 8 tasks the baseline v0.1 failed (T2a T2b T3 T5a T5b T8 T9a T9b). Runs: `bench/daily10-fix-k1.json` / `-k4.json` (+ logs).
| Task | baseline v0.1 | K=1 (one draft) | K=4 (best of 4) |
|---|---|---|---|
| T2a X + Facebook post | fail | **pass** 159 s | fail 245 s (Facebook not longer than X, too similar) |
| T2b post from blog | fail | **pass** 269 s | **pass** 594 s |
| T3 thread | fail | fail 605 s (a post >280 chars, invented numbers) | **pass** 986 s |
| T5a Acme proposal | fail | fail 195 s | fail 213 s |
| T5b Sakura proposal | fail | fail 390 s | fail 394 s |
| T8 slugify code | fail | fail 77 s ('already-slug' wrong) | fail 84 s (same) |
| T9a campaign status | fail | fail 129 s (wrong status, claims no risk) | fail 160 s (same) |
| T9b reply to friend | fail | **pass** 118 s | **pass** 181 s |
| **Fixed / time** | 0/8 | **3/8, 1,942 s** | **3/8, 2,857 s (+47%)** |
- Two-channel writing + contracts fixed 4 of the 8 tasks between the two runs (T2a, T2b, T3, T9b); projected full score 10/15 strict (other 7 tasks not rerun yet).
- **Best-of-4 alone did not raise the score**: it won T3, lost T2a, cost +47% time. The remaining failures are the SAME in both runs → systematic, not luck. More candidates can't fix a broken tool or a missing check.
- Root causes found: **T5a/T5b**: real tool bug: `fill_template` only split pairs on ";" but the model writes commas → every key after the first was ignored; T5a looped 6× to "too many steps". **Fixed** (splits on ; , or newline, keeps "$4,000" whole) + test; 18 tests pass. T8: contract only checks the code compiles, not that it works on examples. T9a: reasoning/reading failure on the status file. T2a K=4: Atlas's own contract didn't require Facebook > X or enough difference.
**Decision:** default stays K=1; candidates only when the first draft fails a check (escalation), to be built. Next fixes: run code on examples, channel-length/difference contract, status-report rule; then full Daily-10 rerun.

## 2026-12-05: Daily-10 v0.2 and v0.3 (owner OK: "Yes, go ahead"): strict 7/15 → 8/15 → **12/15**
Changes v0.2: fill_template accepts comma-separated values; code self-test (model writes asserts from the task, run in a separate isolated Python process, temp folder, 20 s limit, asks permission; benchmark auto-approves "Run " like it does "Overwrite"); other channels must be ≥1.3× longer than the X post and <0.5 similar; brain sees the list of workspace files; brain uses -t 8 -tb 8.
**v0.2 result: 8/15 strict** (`bench/daily10-v0.2.json`). Causes found: self-test never ran (test-writer got the writer's "output only the code" instruction and echoed the code); repair returned identical code; T10a/b chose a shell command to open all tabs (declined → fail); T1a lines without bullets; T5a wrong field name then hand-rewrite with invented 2023 dates; T9a didn't read meeting notes, wrote "on track, no major risks".
Changes v0.3: test-writer gets only task + code; repair = one-line diagnosis per failing test then code block (up to 2 repairs); bullets when points/list asked; writer told today's date; template result lists exact field names; shell description "never for websites"; contract rejects status claims ("on track", "no risks", "as planned"...) that no source supports (general rule, but close to a hidden-checker item: flagged honestly).
**v0.3 result: 12/15 strict, 14/15 soft** (`bench/daily10-v0.3.json`):
| Task | base v0.1 | v0.2 | v0.3 | v0.3 s |
|---|---|---|---|---|
| T1a research | ✅ | ❌ | ✅ | 201 |
| T1b research | ✅ | ✅ | ✅ | 256 |
| T2a X + Facebook | ❌ | ✅ | ✅ | 190 |
| T2b LinkedIn + note | ❌ | ✅ | ✅ | 268 |
| T3 thread + script | ❌ | ❌ | ❌ (a thread post >280, invented "12") | 622 |
| T4a copy | ✅ | ✅ | ✅ (reflex) | 3.7 |
| T4b repeat | ✅ | ✅ | ✅ (skill, no AI) | 0.25 |
| T5a Acme proposal | ❌ | ❌ | ✅ | 69 |
| T5b Sakura proposal | ❌ | ✅ | ✅ | 65 |
| T6 meeting report | ✅ | ✅ | ✅ | 163 |
| T8 slugify | ❌ | ❌ | ✅ (but looped 4× on its own doubtful test → "too many steps", 753 s) | 753 |
| T9a boss reply | ❌ | ❌ | ❌ (still didn't read meeting notes, invented "85") | 148 |
| T9b friend reply | ❌ | ✅ | ✅ | 127 |
| T10a open tabs | ✅ | ❌ | ❌ (shell again, declined) | 97 |
| T10b open tabs | ✅ | ❌ | ✅ (open_url ×4) | 61 |
Remaining fixes: shell should refuse URLs itself and point to open_url; check each thread post ≤280; when the brain hasn't read files that may hold facts, push it to (T9a); stop re-writing when only the model's own test fails (T8 time).

## 2026-12-05: Daily-10 v0.4: strict **15/15** (owner OK: "Yes, go ahead")
Changes: shell refuses any command containing a website link and points to open_url (no owner prompt needed); X-thread contract: every blank-line-separated post ≤270 chars, writer told so up front; date hint now "only if needed" (it was stamping dates into posts → invented "12"); one reminder per reply/report task listing unread top-level text files before the first write; when only Atlas's own tests still fail after two repairs, it reports a note and tells the brain the file is finished (no rewrite loop). 26 tests pass.
**Result: 15/15 strict, 15/15 soft** (`bench/daily10-v0.4.json`). Progress today: 7 → 8 → 12 → **15**.
| Task | v0.3 | v0.4 | s |
|---|---|---|---|
| T3 thread + script | ❌ | ✅ | 410 (was 622) |
| T8 slugify | ✅ (753 s loop) | ✅ | 221 (own-test note, no loop) |
| T9a boss reply | ❌ | ✅ reads meeting notes: 70%, YouTube script pending, budget | 210 |
| T10a open tabs | ❌ | ✅ open_url ×4 | 141 |
| T10b repeat | ✅ brain 61 s | ✅ **saved skill, 0.004 s** | 0.004 |
Others unchanged ✅. Brain tasks avg 218 s (v0.3 197 s): the reminder adds a step on reply/report tasks (T9b 127 → 261 s).
**Honest limits:** these are the same 15 tasks the fixes were made against; the fixes are general rules, but a fresh set of unseen tasks is needed to prove they generalise. Speed is still far from "native feel" (~3.6 min per new AI task; repeats instant).

## 2026-12-05: Fresh-12 held-out test (owner: "Fresh tasks first"): **1/12 strict**
Built by an independent subagent (Sonnet) that was not allowed to read atlas/, tests/ or today's notes: `bench/fresh.py`, `bench/fresh_checks.py`, 26 inputs in `bench/fresh/inputs/` (6 distractors; some facts only in files the request doesn't name). Checker self-test: 12/12 references pass, 209/209 bad variants caught. I fixed one unfair rule before the run (F8 now also accepts the pre-discount subtotal ¥104,000). Atlas v0.4, K=1. Result `bench/fresh-v0.4.json`: **1/12 strict (8/12 loose "file exists")**.
| Task | Result | Cause |
|---|---|---|
| F1 parse_duration | ❌ 735 s | 3 hidden cases fail (e.g. "  1H 2M 3S " rejected) |
| F2 fix invoice_tools.py | ❌ 265 s | never wrote: re-read the same file 5× → too many steps |
| F3 clean_phone | ❌ 531 s | 1 hidden case ("(03)5555.1234") |
| F4 X + LinkedIn launch | ❌ 349 s | LinkedIn too short, left out price + speed fact, invented "2000" |
| F5 X thread | ✅ 396 s | |
| F6 newsletter | ❌ 4 s | **reflex (0.6B) took it**, wrote 24 words |
| F7 workshop EN + JP | ❌ 184 s | read both files, then said "final" without writing anything |
| F8 quote | ❌ 170 s | wandered into unrelated files (code, specs) → too many steps |
| F9 payment follow-up | ❌ 148 s | same wandering |
| F10 status update | ❌ 5 s | reflex took it |
| F11 reply to Sato | ❌ 3 s | reflex took it |
| F12 contacts CSV | ❌ 591 s | "copies the source" check fights a data-extraction task → 3 rewrites |
**Honest reading:** Daily-10 15/15 was partly fitted to those 15 tasks; on unseen tasks Atlas mostly fails, and 9 of 11 failures are **Atlas wiring flaws, not writing quality**: (1) reflex gate accepts whole writing tasks (3); (2) brain loops/wanders without writing; my "read every file that may hold facts" note and the unread-files reminder made it worse (4); (3) "final" accepted while a requested output file is missing (1); (4) copy check wrong for data extraction (1). Then quality: missing requested facts (F4), code edge cases (F1, F3).
**Plan (general fixes, then a NEW held-out set, since Fresh-12 now becomes a development set):** reflex never takes tasks that compose a file; any repeated identical call blocked; after 3 reads without writing → "write now"; refuse "final" while a requested output path is missing; list files but read only relevant ones; no copy check for CSV/JSON/table extraction; request-facts check ("mention X" must appear).

## 2026-12-05: Wiring fixes (v0.5) — results so far
Fixes applied (owner OK'd): reflex never composes a file; repeated identical read/list/web calls blocked; "write now" after 3 reads; "final" refused while a requested output is missing; read only relevant files; no copy check for CSV/JSON/table; "mention/include X" becomes a writer hint. 30 unit tests pass.
**Fresh-12 v0.5, F1–F6: 3/6 strict** (v0.4: 0/6 on these). ✅ F2 (now writes the fix), F5, F6 (reflex no longer grabs it). ❌ F1 + F3 code edge cases (4 hidden cases each), ❌ F4 X file missing + LinkedIn 3,301 chars > 3,000. Harness crashed at F7 on Japanese text (Windows console cp1252) → fixed with UTF-8 output; F7–F12 rerun as v0.5b (running).
**Daily-10 v0.5 regression check: 11/15 strict (v0.4: 15/15).** Failures:
- T2a: X and Facebook posts too similar (writer variance; our own 0.5 similarity check passed it, the strict one did not).
- T5a: price filled as "4000" instead of "$4,000" (template value not copied as written in the request).
- T5b: **brain wrote broken JSON once → task aborted** (no retry). Real robustness bug.
- T8: slugify("already-slug") wrong; its own self-tests missed this case.
Brain tasks avg 217 s. Honest reading: the wiring fixes help unseen tasks a lot, but one-shot fragility (no retry on a bad brain reply) and writer variance cost 4 old tasks. Proposed next: retry on broken brain JSON; keep money/number values exactly as written in the request; stricter channel-difference repair.
**Colab (experiment a, pulse decoding):** first run crashed after model load (transformers 5.24 dropped the `device` argument of Qwen3RotaryEmbedding) → patched (`_make_rotary`), kernel restarted, rerun in progress.

## 2026-12-05 night: 6-hour push (owner: "use it extensively, even Fable, extra high or max; get this done tonight")
Decision: the laptop CPU runs one benchmark at a time (Daily-10 ≈ 1 h, Fresh-12 ≈ 2 h), so the night is built around 2 sweeps; everything else runs in parallel.
- Hour 0–1: v0.6 fixes (retry broken brain JSON, keep "$4,000" format, similarity repair shows the other text; committed 1d59aca, 34 tests). In parallel: **Fable (max effort)** studies every failure log and writes design/NIGHT-DESIGN.md (≤ 6 ranked general changes); a Sonnet author builds **Fresh-B**, 12 brand-new unseen tasks + strict checker (independent, can't read Atlas code); kaggle-lab session ports Colab experiments (c) and (b). Colab runs (a) pulse decoding. Laptop finishes Fresh F7–F12 (v0.5b).
- Hour 1–2.5: implement Fable's top changes (unit-tested), then sweep 1: Daily-10 + Fresh-12. Colab: (c) noise-floor after (a).
- Hour ~3.5: all results → **Fable review** → fix round 2. Colab: (b) planes.
- Hour 4–6: final verdict run on **Fresh-B (never seen by anyone tuning Atlas)** + Daily-10 regression; log, checklist, report. (d) LoRA skipped tonight (longest, smallest win).
- Fresh-B ready (cb6ce4f): 12 tasks B1–B12 (4 coding incl. Japanese names/yen/wareki, 5 writing, 2 data, 1 multi-step; 4 tasks need facts from files the request doesn't name). Checker self-test: 12/12 references pass, 321/321 bad variants caught. Honesty rule for tonight: Fresh-B tasks are NOT shown to the Fable design agents and no Atlas change may target them; it is run once, as the final exam.
- **Fresh-12 v0.5 complete: 4/12 strict** (v0.4: 1/12). F7–F12 (v0.5b): only F9 ✅. F7/F8/F9 hit the step limit; F7 + F8 miss DERIVED numbers (seats left 12−5=7; discounted subtotal/tax/total) and F8 used the wrong price list; F10 not addressed to Dr. Kuroda; F11 reflex wrote the reply in 3 s by copying part of the request (guard hole → fixed 31df956: reflex writes only owner-dictated text, 35 tests); F12 CSV duplicate person + company in name column. Sent to the Fable design agent. Laptop now runs Daily-10 v0.6.
- **Fable designs done** (committed): design/NIGHT-DESIGN.md (v0.7: C1 fast path planner, C2 code checked against the task's own examples, C3 figures by code, C4 per-output checklist, C5 engine test, C6 merge-not-overwrite; est. Fresh-12 7–9/12, −35–50% time; being built by a Sonnet coder behind ATLAS_FEATURES) and design/HARDWARE-DESIGN.md + design/hwsim.py (+ hwsim_view.html). Simulator cost law: per written word 0.194 s RAM fetch + 0.065 s maths (additive) → 3.86 words/s; calibration error 3% on 25 tuned points, median 10% on 17 held-back. Predictions (NOT measured): brain with 14 layers on the AMD card without --no-op-offload ≈ 1.8× per task; leftover engine processes + full RAM cost ≈ 40%; smaller window (-c 8192 -np 2) ≈ 1.2×; 4B brain fully on the card ≈ 4.3× (needs 2.5 GB download, quality untested). GPU experiments worth only +1–2% per task per the model. Found: engines from 18:58 (PIDs 30676/39548) still serve tonight's runs; free RAM 0.3 GB. Stopping them needs the owner's OK.
- Colab (a) run 2 crashed at 56 min (transformers 5.x DynamicCache.crop) → fixed, rerun 3 resumed from saved data (88 hidden-state sets); facts so far: 8B int8 on T4 loads in 1.2 min / 8.9 GB, ~43 tok/s batched generation, int8 vs reference 3/5717 token mismatches, laptop-model baseline 3.83 words/s.
- 22:40 Owner: full permission tonight (downloads, accounts; "don't wait for me"); Fable unlimited until 03:00 local, then Opus medium only. Started: Fable engine implementer (GPU-offload/clean-launch/saved-reading/engine_ab.py), Fable Colab scripts for new compression ideas C1/C2. Downloading Qwen3-4B-Q4_K_M.gguf (official Qwen/Qwen3-4B-GGUF, 2.50 GB, sha256 9375c1fd…2e17) for the "4B fully on the AMD card" test. No accounts needed so far.
- **Daily-10 v0.6: 12/15 strict** (v0.5 11/15, v0.4 15/15). Fixed vs v0.5: T5a ($4,000 kept; 181 → 89 s). Still failing: T2a (Facebook written before X, not longer than X), T5b (1,382 s: brain reply ran away identically 3× — deterministic, so "ask again" repeats it; sent to the Fable v0.7 reviewer), T8 (slugify('already-slug'); v0.7 C2 target).
- 23:0x Stopped leftover engines PIDs 30676/39548 (started 18:58; owner OK). Free RAM 0.3 → 6.3 GB. Running Fable's GPU test 1: llama-bench 8B, -dev Vulkan1, -ngl 0/14/20 × op-offload on/off (bench/gpu-test1.md).
- **GPU test 1 (measured, 8B Q4_K_M, AMD WX3200 via Vulkan1, -t 4, free RAM 6 GB)** read (pp512) / write (tg64) tok/s vs Fable simulator prediction:
  | layers on card | op-offload | read | write | predicted read / write |
  |---|---|---|---|---|
  | 0 (today's setup) | off (--no-op-offload) | 13.13 | 3.87 | – |
  | 0 | on | 21.70 | 2.52 | – |
  | 14 | on | 22.56 | 3.93 | 23.0 / 3.61 |
  | 14 | off | 15.63 | 4.22 | 16.1 / 4.74 |
  | 20 | on | 22.95 | 3.88 | 23.9 / 4.09 |
  | 20 | off | 16.33 | **4.79** | 18.0 / 5.11 |
  Simulator within ~10% on all four predicted points. Per brain call (242 read + 71 written words): today 36.8 s → 20 layers/off 29.7 s (1.24×) or 14 on 28.8 s (1.28×). The predicted 1.8× per task was relative to the measured real-run writing of 2.45 tok/s, i.e. most of that gain came from the RAM squeeze (leftover engines), now removed. Test 2 running: 20/24/28 layers, 8-bit KV + flash attention, -t 4 vs 8.
- **GPU test 2:** 20 layers + flash attention + 8-bit KV, op-offload off: -t 4 = 15.53 / 4.89; **-t 8 = 16.47 read / 5.18 write tok/s** (writing +34% vs today's 3.87; first time above the "4.3 cap", which was a CPU-only cap). 24 and 28 layers: out of GPU memory (4 GB WX3200). Per brain call ≈ 28.4 s vs 36.8 s today (1.30×). Next: engine profile with drafter off the card, real Atlas run.
- **Colab experiment (a) Pulse-1: KILL** (finished at 45 min of run 3, before a ~22:50 connection drop). Draft acceptance at k=4: raw Qwen3-0.6B 44.9%, normally fine-tuned scout ("control") 48.0%, pulse scout 15.2%. Pulse vs control speed 0.69×, vs plain 8B 0.93× (slower). Pass needed 1.15× and +5 points. Conclusion: feeding the 8B's hidden state to the scout this way hurts; plain fine-tuning gives only +3 points. Drop the pulse line (as PLAN.md says on KILL: effort to bytes-per-word instead). Matches the simulator's low value for (a). Files on Colab: /content/atlas/results.json, pulse_scout_adapter.pt.
- Qwen3-4B-Q4_K_M.gguf downloaded (2,497,280,256 bytes; sha256 7485fe6f…fdf5 = HF API lfs oid; the "9375…" noted earlier was a CDN etag). **GPU test 3 (4B fully on the WX3200, -t 8, FA, q8 KV): read 45.95 / write 8.66 tok/s; 30 layers: 44.70 / 9.23.** Simulator predicted ~50 / ~10 (within ~10–15%). Per brain call ≈ 13 s vs 36.8 s today (2.8×) and vs 28.4 s for the best 8B setup. Quality on our tasks not yet tested.
- Fable wrote Colab tests for its new compression ideas (commits f1e4460, a8cdc66): **(e) C2 certified output short-list** (PASS ≤ 5% of 151,936 output rows fetched at r=256 with provably identical chosen word; KILL > 30%; ~5–10 min) and **(f) C1 skip neurons via 2-bit-plane preview** (PASS: skipping 30% of FFN neurons costs ≤ KL of the 4-bit file; KILL: even oracle skipping at 30% costs more; 15–25 min). Verified locally with pure-Python stand-ins only (no torch on the laptop). Fable's own guess: C2 likely KILL (bound loose). A helper agent is pasting/running them in Colab (clipboard/fetch paths are blocked; cell text set via the editor API and hash-verified).
- Fable engine work committed (fbfb2ef, 7f9dc74, 515e07a, 7e32f95; 54 engine tests + 103 Atlas tests pass): launcher never shares/leaves engines (**new default ATLAS_ENGINE_GUARD=refuse**: Atlas stops with a message if a port is taken or a leftover engine lives), Windows job object kills engines with Python; profiles via ATLAS_ENGINE_PROFILE (diet, kv8, split, candidate, 4b-card) + ATLAS_BRAIN, automatic layer step-down on GPU out-of-memory; saved-reading library (atlas/kvlib.py, off unless ATLAS_KV_LIB=1); bench/engine_ab.py (T0–T6 vs simulator). No switches = exactly the old options.
- 23:3x Mini-sweep 1 started: v0.7 (all features) + **4B on the card** (ATLAS_ENGINE_PROFILE=4b-card,kv8,diet, drafter off, K=1) on Daily-10 T2a,T5a,T5b,T8,T9a and Fresh F1,F3,F4,F7,F8,F10,F12.
- 23:4x **Mini-sweep 1 result (v0.7 + 4B on card)**: Daily-10 subset strict **4/5** (T2a fixed, T5b runaway fixed 1,382 s -> 31 s, T5a, T9a pass; T8 slugify still keeps punctuation), avg ~34 s/task. Fresh subset strict **1/7** (F3 pass; F1 wrong parser, F4 drops product/price, F7 writes 2:00 not 14:00, F8 misses line prices, F10 leaks private notes, F12 wrong email set/name); 45–192 s/task. 8B v0.5 passed 0 of these 7. Caveat: Fable reviewer committed 3 fixes during the run (mixed code).
- **Colab (e) C2 certified short-list for word chooser: KILL** — 96.7% of output rows must still be fetched at r=256 (pass line 5%); no speed gain.
- **Colab (f) C1 preview-then-skip neurons: PASS** — skipping ~48% of knowledge-layer (MLP) neurons chosen by a 2-bit preview costs KL 0.0898, *less* than the 4-bit file's own loss (0.0988); top-1 agreement 91.7%; oracle can skip 50%; preview finds 61% of oracle's neurons. Estimated usable gain writing **+29%**, reading +33.6% (38 texts, 7,977 words, Qwen3-8B, Colab T4). This is the night's first hardware-level win on paper; needs a llama.cpp kernel to realise on the laptop (not done).
- 23:4x Mini-sweep 2 started: same subsets with 8B ATLAS_ENGINE_PROFILE=candidate, K=1.
- 12-06 00:1x **C1 skip-neurons on the laptop: measured, NOT the +29% (design/C1-LAPTOP.md).** A C compiler was already installed (Visual Studio 2019 Build Tools, MSVC 14.29; no download). Built `bench/c1bench/c1bench.c`: knowledge layers of the 8B's exact size (84.9 MB per layer, random numbers), AVX2 loops shaped like llama.cpp's 4-bit loop, self-checked. At 48% skip the bytes do drop 32% (57.8 MB), but processor work rises ~40% (the preview touches every weight once whatever its bit width; kept neurons are touched twice). Knowledge-layer speed vs stock: **0.80-0.86x with 4 threads, 0.91-1.07x with 8 threads, reading 0.72x** (stock: 19.5 / 24.8 GB/s). Per written word: about -12% (4 threads), -0.7% (8 threads). Variant not tested in Colab, gate-only preview: 0.93-1.02x / 1.03-1.21x (about +8% per word with 8 threads; quality unknown). **Caveat: the sweep kept the processor 100% busy during the test**; re-run on a quiet laptop with `python bench/c1bench/run_c1bench.py --tag idle` (2 min). Simulator: new `c1` setting and `--c1` / `--c1bench` (self-test passes); predictions at 48% skip: 8B processor 4.07 -> 4.04 w/s (paper said 5.23), 8B split 3.88 -> 4.04, 4B on card 8.66 -> 8.93 (card parts assumed, not measured). Decision proposed: no engine patch now; next cheap test is Colab (g), quality of a gate-only / one-bit preview. llama.cpp source build is feasible later (CMake portable zip 56.6 MB from Kitware's GitHub + b12977 source); not needed tonight. Raw numbers: bench/c1bench-results-night1.json.
- 12-06 00:1x **Colab test (f2) built, not yet run: cheaper previews for skip-neurons.** Follow-up to the laptop finding above (the preview of (f) costs too much processor work). Compares, with (f)'s data, yardstick and pass rule: **gate2** (top 2 bit planes of the gate row only) and **gate1s** (1 bit plane of the gate row against only the sign of each input: bit counting on the laptop), each at 30/45/50/60/70% skip, plus (f)'s own preview at 50% as an anchor. PASS if either stays within the 4-bit file's KL at 30%; the deciding number is the largest skip share inside that budget (laptop line: gate2 really skipping about 45% or more). Files: `kaggle/experiments/f2_preview.py`, `kaggle/colab/build_f2.py` (build + checks), `kaggle/colab/atlas_f2_preview_colab.py`, `kaggle/colab/loader_cell_f2.txt` (one line, 25,829 characters, sha256 b07133ca95febf0a…, decodes byte for byte). Checked locally without torch: static checks and the kernel self-test on the stand-in pass; real torch runs the same self-test first thing in Colab. Budget 25 min hard stop; results in /content/atlas/f2_results.json.
- 00:4x **Colab f2 (cheaper preview for C1) NOT run**: the runtime had timed out, and Colab now refuses a GPU ("usage limits"). The f2 loader is verified in a new notebook cell (sha b07133ca95febf0a); it needs a GPU runtime later, with the cache re-downloaded. Experiment g (C3 memory compression) is being built for later too. Decision: no more GPU experiments tonight. Owner's weekly meter at 00:24: all models 43%, Fable 32%; the owner sees "up to 50% resets at 3 AM", so keep all-models under 50% before 3 AM.
- 12-06 00:5x **Colab test (g) built, not yet run: 8x smaller short-term memory (idea C3).** Today each context word costs 147 KB of short-term memory; the idea keeps 256 numbers per layer in 8 bits (18.6 KB), choosing the directions the model's own queries look at. Test on Qwen3-8B, held-out texts: 4-bit file as yardstick, 8-bit rounding alone, r = 128/256/384 with the free basis and with whole rotation planes (the RoPE catch), labels only, contents only, plain PCA. **PASS: r = 256 costs at most 1/10 of the 4-bit file's own KL; KILL: more than 1/10 in both variants.** Files: `kaggle/experiments/g_subspace.py`, `kaggle/colab/loader_cell_g.txt` (32,121 chars, sha256 89c5a03644f59f74), `kaggle/colab/check_g.py` (local checks pass: syntax, names, loader round trip, the maths in plain Python). Honest limit: the torch code has never run (no torch here); its self-test on a tiny random model runs first in Colab. Not run tonight: Colab's free GPU quota is used up. Details: kaggle/LOG.md.
- 12-06 00:3x **Crystals v1: saved skills get saved again (design/CRYSTALS-V1.md; atlas/crystals.py; tests/test_crystals.py, 24 tests).** Tonight v0 saved **0 of 12** benchmark tasks (4B mini-sweep: Daily T2a,T5a,T5b,T8,T9a + Fresh F1,F3,F4,F7,F8,F10,F12). Cause, found by re-running the old code on the logged steps: it took any run of letters of the request found anywhere in a step value as a blank ("at" inside "d-at-e" and "autom-at-ion" landed next to "$4,000"; "read", "price", "list", "email" found inside the AI's own text). v1: values are read by name (`client=...; price=...` is split like the tool splits it, names stay fixed), a blank must be whole words that are a whole value or a whole part of one, today's date becomes `{today}`, a step overwritten by a later step is dropped, text the AI composed is never stored. A crystal is saved only after 4 self-tests (reproduce / round-trip / no-leak / no-stored-text). Simulated on tonight's logs and then really replayed in a copy of the task files (no engine used):
  | | saved | of 12 run |
  |---|---|---|
  | v0 tonight | 0 | 0% |
  | v1 as committed (no ladder change) | 2 full (T5a, T5b) | **17%** |
  | v1 + ladder hook (written, tested on a copy, NOT applied) | 2 full + 5 half (T2a, F1, F3, F10, F12) | **58%** |
  **Replay: T5a 33.1 s -> 6 ms, T5b 30.7 s -> 6 ms (4-12 ms across runs), no AI, and the replayed file is letter for letter the file the AI wrote.** Half-crystals (reads replay with no AI, the writer is asked again): estimated from the logged call times T2a 34.3 -> 29.9 s (13%), F12 45.1 -> 41.0 (9%), F10 105.0 -> 99.8 (5%), F3 104.2 -> 99.8 (4%), F1 192.2 -> 188.9 (2%). **Honest finding: half-crystals save only 3-5 s per task**, because since v0.7 the planning is done by code and the writer is nearly all of the time; the expectation that "planning is most of the time" did not hold. Refused on purpose: T9a, F4, F7, F8 (the AI or a description like "the latest release notes" chose a file to read; that choice must be made again each time). T8 failed as a task. Also tightened: a short text the AI composed (60 characters or less, like tonight's F4 X post) can no longer be frozen as "fixed text"; an output file name the AI derived from the client name ("acme" from "Acme Corp") is caught by the no-leak test instead of being replayed onto the old client's file. Checked on 110 older logged traces: no crash, slowest analysis 0.06 s. Tests: `python -m unittest tests.test_crystals tests.test_atlas` = 142 pass. Decision needed from the owner: apply the 4-hunk ladder patch (in the design file) after the v0.7 review lands? Proposed next: "template crystals" (the AI writes a template once, after that the job is a full crystal).
- 00:3x **Mini-sweep 2 result (v0.7 + 8B candidate profile)**: Daily subset strict 4/5 (~140 s/task vs 4B ~34 s); Fresh subset strict **2/7** (F10, F12 pass; F1 near-miss 2 hidden cases, F3 import failure, F4/F7/F8 drop facts) at 68–661 s/task. **Totals on the same 12 tasks: 4B 5/12 in ~16 min; 8B 6/12 in ~46 min.** They pass different tasks (4B: F3; 8B: F10, F12), so escalating from 4B to 8B when a check fails is the obvious next ladder design. **Decision for tonight: 4B on the card is the default brain** (3x faster, ~1 task worse).
- **C1 quiet rerun (processor load 23%)**: as tested in Colab, 0.99x writing (4 threads) / 0.98x (8 threads), reading 0.65x; gate-only preview 1.15x / 1.11x writing (its quality is untested; f2 pending). Simulator: 8B CPU -1.4% (as tested) / +7.4% (gate-only); 4B card +3% / +6.5%. **Verdict: C1 is not worth an engine patch now**; revisit only if f2 passes.
- Crystals v1 (Fable, 63e5810): tonight's tasks saved as crystals 0/12 -> 2/12 full (T5a/T5b replay in 6 ms vs ~32 s), 7/12 with a ladder patch (5 half-crystals, only 2–13% faster). The cause of the 0% was v0 matching request words inside other words ("at" in "date="). The ladder patch is not applied (low value).
- 00:5x Fable v0.7 review finished: 20 commits (last 177128f), 201 tests pass. Confirmed on a real model: 240-token steps plus salvage, code checks (T8 passed on the 8B), private remarks kept out (F10), CSV email filter (F12). Unit-tested only: pick by code (72619a4), number rule, figures, time format 14:00, Japanese token counting, loop repair. Top risks for the 4B: the untested pick, weak 4B code repairs, runaway replies cost full tokens (engine-side stop needed), no per-output language rule, "$4,000" example in the writer prompt. **Code frozen: tag v0.7-frozen (177128f).** Started full Daily-10 + Fresh-12 on the 4B (label v0.7f-4b); Fresh-B comes after.
- 01:25 **Final sweep, frozen v0.7 + 4B on the card (v0.7f-4b):**
  - **Daily-10: strict 10/15** in 15 min total. 2 tasks via crystal (T4b, T5b, 0 s), 1 via reflex; no-AI share **16.7%** (was 0%). Fails:
    - T8: slugify keeps punctuation; the 4B's repairs do not converge.
    - **T10a/T10b: the 4B CLAIMED it opened the tabs without calling open_url.** This is an honesty failure, the #1 fix (reject a "final" that claims an action when no tool ran).
    - Earlier scores: v0.4 15/15, v0.5 11/15, v0.6 12/15, all 8B and much slower.
  - **Fresh-12: strict 5/12** (F3, F5, F8, F9, F10) in 21 min total; v0.5 8B was 4/12. Fails:
    - F1, F2: code.
    - F4: LinkedIn post too short, speed fact missing.
    - F6: not signed by the right name.
    - F7: note too short, price missing.
    - F11: invented numbers, missing build time.
    - F12: company name instead of the person's name.
    - Confirmed fixes: F8 (totals with items), F10 (private remarks), F7 now writes 14:00.
  - Started the **final exam Fresh-B, once**, on the same frozen code (no change after seeing T10).
- 01:55 **FINAL EXAM Fresh-B (held out), frozen v0.7 + 4B: strict 1/12** (B5 channel posts passes). Atlas's own checks said 12/12 OK, so its checks are blind to the real failures.
  - Coding 0/4 (B1–B4, each with 10–33 hidden cases failing).
  - Content/sales 1/8: missing required facts (tax note, discount line, setup fee, call time), a length miss, no question in a follow-up, wrong rows/aggregates in data tasks.
  - 148 s/task, 30 min total. No-AI share 0%.
  - **Lesson: tonight's gains on the dev sets (Fresh-12 1/12 -> 5/12) did not transfer to unseen tasks.** It is the same pattern as Fresh-12's first run (1/12).
  - Next: the same exam with the 8B on frozen code, as a measurement only; then a Fable final strategy review (design/FINAL-REVIEW-2026-12-06.md; it is not shown the Fresh-B tasks).
- 02:0x **Fable final review** (design/FINAL-REVIEW-2026-12-06.md, 01a4a49).
  - Verdict: speed work is real, quality work not yet.
  - Cause #1: Atlas's own checks are blind to missing facts (false OK 11/12 on Fresh-B).
  - Then: rule-by-rule over-fitting; the 4B's code repairs never converge; the pick step is wrong; data tasks are written as free text.
  - Ruler warning: 12 tasks is coarse.
  - Plan:
    1. Session 1: honesty (an action needs a real tool call; three outcomes verified / not verified / failed), plus a new sealed Exam-C of 36 tasks and 10 owner-judged tasks.
    2. Session 2: a requirements ledger (facts found by code before writing, verified after). Kill it if Exam-C gains <4/36.
    3. Session 3: 8B fallback, code to the 8B, owner-approved template crystals, data rows by code.
  - Freeze contracts.py: no new wording rules.
  - The 8B Fresh-B result decides when escalation comes: <=3/12 means the plan stands; >=5/12 moves escalation into session 2.
  - Owner decision pending: spend the next session on honesty + the new exam first.
- 02:57 **Fresh-B with the 8B (frozen v0.7, candidate profile; measurement only): strict 2/12** (B5, B8) in 61 min, against the 4B's 1/12 in 30 min. Own checks again said 12/12. Coding is still 0/4 (fewer hidden cases fail, but still wrong). **Per the review's rule (<=3/12), the brain is not the bottleneck: the plan stands** (honesty + new exam first, then the requirements ledger; the 8B fallback comes in session 3). Night push ends; Fable use stops at 3 AM.

## 2026-12-06 (day): Atlas Lab: research library + simulator, before any new test
- Owner decision: think and simulate before more tests; **use Claude only where thinking is needed** (R&D, building tools, judging results); repetitive work runs as plain programs (0 Claude tokens).
- Plan: lab/LAB-PLAN.md.
- **Research library** (lab/library/): harvest.py collects arXiv papers for 87 topics in 9 areas (accuracy/agents, decoding speed, memory/caching, compression, hardware, systems/communication, learning, evaluation, sustainability) + Semantic Scholar citation counts; first run **1,061 papers**, ranked per area in INDEX.md and areas/*.md. CORE.md = hand-picked landmark papers with status for Atlas. Re-run any time, free.
- **Simulator v1** (lab/sim/atlas_lab.py, stdlib): built on the 24 real unseen-task runs on frozen v0.7 4B (Fresh-12 + Fresh-B) and 19 8B runs. Fitted speeds: 4B reads 41 / writes 7.2 words/s, 8B 15 / 3.5 (step-time error 9-10%). Baseline reproduces the measured 25% exactly. Failure kinds of the 18 failed tasks: missing fact 9, code 6, form 4, invented number 3, data rows 2.
  - 17 techniques x 3 brains = 262,144 combinations in ~1 min; 2,000 uncertainty draws on the shortlist. Technique chances are ranges labelled measured/paper/guess, with an overlap discount.
  - Single best: **fact ledger +12 pts** (code lists required facts, ticks them off), Lego blocks +11, data rows by code +6, lessons +5, auto-tuned prompts +5. Speed techniques: 2.0 -> 1.7-1.8 min/task each; templates cut the real-week average most (2.0 -> 1.3).
  - Best with brains we have, ~9-10 build days: 4B + fact ledger, data rows by code, code selection, write-twice check, skeletons, lessons, auto-tuned prompts, 8B escalation: **~64-66% right (sim range 61-69%)**, 3.8 min/task. Adding the honest certificate cuts wrong-but-"OK" from ~26% to ~16%.
  - CAUTION: these absolute numbers rest on guessed ranges and assume techniques add up; the Fable review expected 3-4/12 after the first fixes. The simulator's first-ranked uncertainty is exactly that overlap, then the fact ledger's catch rate: **the first real test should measure the fact ledger** (cheap, 1 day).
  - The 30B mixture-of-experts brain gives no gain worth its risk in the simulation and its file (~14-18 GB) likely does not fit beside the apps.
- Kaggle: one private notebook atlas-g-f2 prepared (GPU T4 x2, internet on; 29 h quota left); job kaggle/colab/kaggle_job_g_f2_b.txt runs g, f2, b in sequence (~4-5 h), each wrapped so one failure does not stop the others. Pasting from Claude's browser is blocked: owner pastes once (it is on the clipboard), then "Save Version -> Save & Run All" runs it in the background.
- Owner's research list (101 arXiv papers) checked: all exist, one mislabelled (2409.07610 is about training data, not multiplication-free maths). Added to the library as "0-owner-curated" (library 1,155). New sim technique: prompt compression (LLMLingua) +2 pts, faster reading. Useful now: T-MAC/bitnet.cpp (CPU lookup-table maths), T1 tool verification, sleep-time compute, KV compression, SSD offloading (FlexGen).
- **Owner decision: Atlas runs on this one laptop only (no other devices).** Distributed inference (Prima.cpp, home clusters, Wi-Fi protocols) is dropped from the plan.
- Kaggle job finished (75 min): **g KILL** (memory in 256 numbers: 24-46x too much error), **f2 KILL** (cheaper skip previews fail), **b PASS** (water-filling planes: same quality with 1.11 fewer bits per weight than plain rounding; vs llama.cpp formats untested; needs a custom kernel). Details in kaggle/LOG.md.
- **Intelligence Compiler** brief design: lab/INTELLIGENCE-COMPILER.md (request -> plan of CODE / FILL / THINK steps; type checks, context slicing, plan cache, precomputed facts, parallel steps, profile-guided routing). 8 new simulator techniques (26 in all); search switched to beam search (178k set-ups in 14 s).
  - Sim: compiler alone **+12 pts and faster** (2.0 -> 1.4 min/task); typed steps +5; profile routing +3.
  - Compiler core (compiler + fact ledger + type checks + certificate, ~9 days): ~47-53% right, 1.9 min. + 8B escalation + data rows by code (~11 days): ~57-63%. Full (~17 days): ~64-72%, wrong-but-"OK" 16%.
  - Same caution as before: guessed ranges; overlap between techniques is the biggest unknown, then the fact ledger's catch rate.
- **Simulator v2** (lab/sim/atlas_lab.py, 46 s, 0 tokens): 33 techniques incl. the 5 ideas that lost alone (drafting, noise-floor, skip-neurons, lattice, pulse; measured numbers), 18 pair effects (help / cancel, each with a reason and range), laptop limits (8.1 GB free RAM, 3.6 GB card; set-ups that don't fit are dropped), new dimensions (answer-ahead overnight, owner's 10-second fix of honestly flagged items -> "useful results"), bootstrap statistics (random exam re-draws + random parameter values; share of draws each set-up wins), and a synergy table for all ~500 pairs.
  - Rescue check: **skip-neurons is rescued only together with the water-filling planes kernel** (1.61 vs 1.80 min/task, one kernel pays the preview cost once). Drafting and noise-floor help a little alone, no partner helps more. Lattice and pulse stay dropped.
  - Strongest Lego pair: **fact ledger + 8B escalation (+8.7 pts together beyond each alone)**: one catches the mistake, the other fixes it. Cancels: compiler already contains blocks / skeleton / data rows (counted once); lessons and tuned prompts overlap; compiler makes drafting worse (hard words left).
  - Robust core (in every top set-up): fact ledger, type checks, certificate, 8B escalation, code selection, write-twice check, data rows by code, lessons, drafting. With your 10-second fixes: ~74-86% useful results; right first time ~58-74%. Which of the top set-ups is best varies between draws (no single winner above 31%): the core matters, the extras don't.
- Token-free jobs started: research library refresh, hardware simulator run.

## 2026-12-07 (night): step-4 exam (Intelligence Compiler) on sealed Fresh-C
- **Compiler (flag 'compile', on top of all step-2/3 flags): strict 0/36, partial 50% (step 3: 55%), false OK 7 (step 3: 4), honest flags 29, 3.4 min/task (step 3: 3.9).** Faster, but less right and more wrongly "Verified". Decision: **compiler stays OFF**; it is not part of the four-arm "intel" bundle until a practice-set fix shows a gain. Typical failure: the THINK section came out too short and dropped facts (C1-12: 77 words, price/location/CSV missing), and copy checks fired on FILL text.
- 8B escalation was skipped 21 times in this exam ("not enough free memory: 1.7 GB free, 6.2 GB needed"): the 8B has still never helped on Fresh-C. The swap on branch 'fixes' is the fix; untested with the real engine.
- Next (planned): commit pending files, merge 'fixes', preflight + 2-task trial with real engines, GPU format sweep, four-arm run.

## Round 2 fixes (branch fixes; not yet measured on the laptop)
- 8B backup by SWAP (atlas/swap.py): escalations of a task are collected, then 4B slot saved -> 4B + reflex stopped -> 8B on card+CPU (-ngl 20, kv8) -> run -> 8B stopped -> 4B + reflex restarted, slot restored. Timings swap_out_s / load_s / swap_back_s in res.calls (kind "swap") and res.notes. ATLAS_BIG_MODE=resident keeps the old way.
- Context guard: Engine.fit_room (/tokenize or estimate) shrinks n_predict, raises ContextOverflow; Atlas cuts materials and repeats. Completion carries stop_type / truncated / tokens_evaluated; hit_limit covers a full window.
- Always --cache-ram (1024, 512 or 256 by free RAM; reflex 256, 8B 512). ATLAS_SAMPLING=qwen (default) | greedy. Prompt layout: system -> materials (sorted by path) -> request -> question. Warm-up reads the writer prefix. Saved readings keyed by engine fingerprint (PROMPT_FORMAT 2). Unique fork files.
- Feature "cache" (off): atlas/cache.py, data/cache/index.db; `python -m atlas --cache-stats`. bench/preflight.py, bench/trial2.sh (ATLAS_FIRST / ATLAS_ONLY).

## 2026-12-07: 'fixes' merged into main + first real-engine trial
- Branch 'fixes' merged (b06c6ce; only PROGRESS.md conflicted: both sides kept). 418 tests pass.
- Preflight with every feature (incl. escalate): OK.
- **2-task trial (practice set Fresh-12, F1+F2, all features except compile): machinery works.** Warm-up 14.8 s (prefix saved to cache). **8B swap worked for the first time**: 4B out 0.9 s, 8B load 14 s, 8B run 188 s, 4B back 7.7 s; the 8B version was kept (2 failing checks vs 4). Both tasks still wrong by hidden cases (F1 rejects "1h30m"; F2 tax rounding), both honestly "Not verified". F1 took 7.6 min (3 repairs + 8B), F2 1.7 min.
- Bug found and fixed (7a365cb): for code, the ledger demanded the spec file's name ("durations_spec.md") inside the code -> false "missing". Files read as input no longer count. 419 tests pass.
- **GPU format sweep (1e, 4B on the WX3200, llama-bench, 3 repeats): KILL.** Writing tok/s: Q4_K_M 8.51, Q4_K_S 8.75, Q4_0 9.17, IQ4_NL 9.18, Q3_K_M 6.74; reading pp512 42-49. Best = 1.08x < 1.15x kill bar. The smaller Q3_K file is SLOWER: the card is limited by unpacking work (no fp16/int-dot in its driver), not by memory. Format choice is not the lever; any GPU gain needs a different kernel/driver path. Re-packed files (~8.6 GB) are in models/qwen3-4b/sweep/; deletion only with the owner's OK. Details: bench/gpu_formats.md.
- Four-arm smoke (C1-01, C1-02 x plain/speed/intel/both): all ran, no crash. Full four-arm run 1a (36 Fresh-C tasks x 4 arms, compiler excluded, each arm with its own learned state) started 2026-12-07 ~05:45; expected ~10-12 h. Note: plain Qwen has no self-check, so the scorer counts all its wrong answers as "said OK".

## 2026-12-07 evening: built while the four-arm run continues (in a separate copy, branch 'guard', so the running comparison is not changed)
- bench/mine_repairs.py (reads result files, 0 AI calls) on step-3 + run-1a intel/both (65 tasks): **the 8B swap is ~75% of all AI time in the intel arm** (22 calls, mean ~17 min each incl. outliers); the 8B version was kept 7 times, 4B kept 15, skipped 26. Outliers: 10,215 s (laptop asleep), 6,402 s and 1,558 s for 867 / 222 tokens (memory pressure), one 8B start failure. Still-flagged mistakes at the end are mostly "missing fact" (30 of 50).
- **8B time guard** (branch guard, commit on s6 worktree): per call max 300 s writing (t_max_predict_ms + HTTP timeout), max 600 s of 8B per task, and a grinding detector (< 1 token/s) that drops the answer and skips the task's other 8B calls; the 4B version is kept. Replayed on the 17 finished intel tasks it would have cut ~4.7 of 8.0 h (59%; part of it is the sleep). 428 tests pass. Not yet run on the real engine; merge after run 1a ends.
- Time audit of run 1a (speed arm): on coding tasks 2-7 min per task are NOT in the logged AI calls. Cause: the older self-test path (ladder._self_test, used when 'codecheck' is off) calls the AI directly (tester + up to 2 full-code repairs) without logging them; every coding task still ended "self_test: fail", so those minutes bought nothing. To do after run 1a: log these calls, and cap or drop the 2 blind repairs. (Text tasks: logged time matches step time.)
- AMD driver check (owner said "install it"; nothing installed yet): installed driver 31.0.21018.23005 (22 Apr 2024). AMD's PRO 26.Q1 still lists the WX 3200 (separate pre-RDNA Polaris branch). But the card is a Polaris chip, and the two missing features ("fp16" packed maths, "int dot") are absent in the chip itself: other Polaris cards (RX 580) report "int dot: 0" with current drivers. A driver update is therefore very unlikely to speed up writing; it would also stop the running comparison (the card resets during install). Correction of my earlier estimate. Recommendation: do not install; decision is the owner's.
- Owner decision: skip the AMD driver update (closed).

- 2026-12-07 19:15 Guard branch: older self-test path (codecheck off) now logs its tester/repair AI calls and its blind repairs are capped by ATLAS_SELFTEST_REPAIRS (default 0, since run 1a never kept one; each cost 1-3 min). 430 tests pass. Merge with the guard branch after run 1a.
- 2026-12-07 19:16 Found in run 1a (Fresh-C 2 so far): the code checker turned signature lines like "`normalize_phone(raw, default_country)` returns str" into hard checks no code can pass (asserting the result equals the text "str, in code/phone.py"). 5 of 6 coding tasks in the intel/both arms got one; each then spent ~10 min on 2 repairs + an 8B escalation for nothing (25 + 32 min). Fixed on the guard branch (a call that names parameters instead of values is skipped; real examples kept). Note: this makes run 1a intel/both coding numbers pessimistic. 431 tests pass. Merge after run 1a.
- 2026-12-08 14:15 Owner approved download of Qwen3-30B-A3B-Q4_K_M.gguf (18.56 GB, official Qwen/Qwen3-30B-A3B-GGUF on Hugging Face; expected sha256 0d003f66...aa8f5) into models/qwen3-30b-a3b/. Purpose: test an official MoE (3B active of 30B) streamed from SSD via mmap on 16 GB RAM: speed + exam score vs the 8B. Smallest official file is Q4_K_M (no official ~13 GB version). Test after run 1a ends.
- 2026-12-08 14:28 Run 1a (four arms, 3 sealed Fresh-C exams, 36 tasks each) DONE. Checks passed / AI time: plain 52% / 1.5 h; speed 59% / 1.6 h; intel 48% / 9.6 h; both 55% / 20.0 h. No task strictly passed in any arm. Speed wins clearly (+7 pts for +7% time); intel/both cost 6-13x time and score lower than speed. Caveat: intel/both coding hit the signature-check bug (fixed on guard branch) and intel scored 0% on data-to-JSON (to check). Coding 5-11% in all arms; code edit 9-13%. Decision proposal: speed profile = default.
- 2026-12-08 16:18 Qwen3-30B-A3B Q4_K_M downloaded, sha256 verified (0d003f66...aa8f5 = official). Speed (llama-bench, bench/moe30b-cpu.md): CPU only 4 threads: reading 4.8 tok/s, writing 2.8 +/- 1.7 (SSD paging; 8 threads 2.1). **Vulkan card -ngl 8 --no-op-offload, 4 threads: reading 11.1, writing 5.02 +/- 0.20** vs 8B on CPU 12.4 / 4.23 -> MoE writes ~19% faster with 30B knowledge (3B active). -ngl 10 does not fit the 4 GB card. Quality on the exams not yet measured.
- 2026-12-08 19:55 Run 1b (Qwen3-30B-A3B MoE, -ngl 8, speed features, same 36 sealed Fresh-C tasks) DONE: **checks passed 63% vs 4B speed 59%** (C1 61 vs 57, C2 65 vs 56, C3 63 vs 63), 4.6 vs 2.6 min/task (~2.8 h vs 1.6 h). Still 0 strict passes. Big coding gains on C2-01 (0->8/9) and C2-03 (0->5/8); losses on C2-05 data-to-JSON (7/10 -> 1/8) and C3-07 (21 -> 12/32). Simulation lab had predicted 66% / 2.8 h for this set-up before the last set finished: hours exact, score 3 pts high (inside its 60-70% band). Lab re-run with full data: selftest MoE time error -0.8% (calls) / -5.8% (whole task). Lab's next ranked set-ups: 25% expert pruning + drafting (62% / 1.5 h), top-k 6 + pruning + drafting (60% / 1.3 h). Next real test: top-k 6 speed+quality (no download).
- 2026-12-09 Experts-per-word test (bench/moe_topk.py, .md; 30B MoE, -ngl 8, 3 short tasks x 2 runs, warm = 2nd run): writing tok/s 8 experts 3.4 / 5.0 / 5.0; **6 experts 7.0 / 6.5 / 6.8 (~+45%)**; 4 experts 6.6 / ~6 / 7.9. Answers: 6 experts gave the same JSON and the same phone-function logic as 8, a similar post; 4 experts broke (ignored /no_think and rambled its reasoning instead of the post, longer code). First runs are slower (experts paging in from SSD). Tiny sample: next = full Fresh-C exam with 6 experts to measure quality.
- 2026-12-09 Kaggle: fixed factfix (teacher texts with the wrong length get a fitted word window; preflight stops the real run only on real crashes, not 'no training data'), 32 tests pass, oneline rebuilt and typed into the queued session's cell; cell queued with Shift+Enter (runs when the session starts). New keep-alive every 4 min (old 10-min one let the session die).
- 2026-12-09 Owner decision: stop experimenting after run 1c; build for browser actions, form filling, open/read/write apps. Owner OK'd "download everything required" for the model test: Qwen3.5-4B (Apache 2.0, March 2026, natively reads screenshots). Qwen publishes no GGUF itself; using ggml-org/Qwen3.5-4B-GGUF (llama.cpp's official org): Q4_K_M 3.03 GB (sha256 217002fa...), mmproj Q8_0 0.37 GB (vision part, 5a5ba634...), mtp Q8_0 0.81 GB (multi-token-prediction drafter, ef219b85...) -> models/qwen3.5-4b/. Plus llama.cpp b13098 official Windows Vulkan + CPU builds (39 + 26 MB) -> engine/b13098/ (old b12977 untouched while run 1c runs). Playwright/pywinauto wait for the folder move (long-path pip failure).

### 2026-12-09 — Run 1c: 30B MoE with 6 experts per word (speed arm, Fresh-C 36 tasks)
- Result: 61% of checks (544/895) in 3.13 h vs run 1b with 8 experts: 63% (562/893) in 2.78 h. Strict passes 0 both.
- The short write-speed test (+45%) did not carry over: on real tasks most time is prompt reading, which experts-per-word does not speed up; one slow task (C1-02, 23 min vs 8) added variance.
- Decision: keep 8 experts as default. ATLAS_BRAIN_EXPERTS stays available but unset. This ends the experimenting phase; next is building (browser/forms/apps) after moving the project to C:\atlas.

### 2026-12-09 — Build phase starts: project moved to C:\atlas; page map v0
- Project moved to C:\atlas (short path). The app's copy was partial; the rest (51 GB, incl. git history, models, engine) was copied with robocopy, 0 failures, nothing deleted. Tests pass.
- Installed Playwright 1.65.3 + pywinauto 0.6.9 into a project-only venv (C:\atlas\.venv); Playwright drives the installed Microsoft Edge, so no browser download.
- Direction (owner OK): "reads little, writes almost nothing". Measure = AI tokens per task. Parts: page map → model picks ids → pre-read skill packs (KV cache) → recipes replay with no AI → verify each step, stop before Send/Submit/Pay.
- atlas/pagemap.py: page → numbered list of visible controls (hidden fields skipped). bench/pagemap_size.py results (approx tokens):
  local lead form 422 HTML → 138 map (3x); Wikipedia search 13,740 → 196 (70x); GitHub login 11,384 → 107 (106x); Hacker News 8,129 → 1,389 (6x, 199 links).
  Map takes 5–31 ms. Weak spot: link-heavy pages; next fix is a "form mode" that keeps only form controls.

### 2026-12-09 — Form filling v0 (Qwen3.5-4B, local lead form, 10 tuned + 10 held-out notes)
- Engine: llama.cpp b13098 Vulkan, Qwen3.5-4B Q4_K_M fully on GPU (-ngl 99): ~8.4 write tok/s (about 2x the 8B), thinking off, answers locked to a JSON format.
- First try was bad (A 4/10, B2 3/10). Causes were my prompt, not the model: "digits only" stripped phones; locked digits made it skip "8k".
- Fix = plain code for what code does exactly: emails, phones, amounts (12k -> 12000, $4,500 -> 4500). Code got 10/10 on both sets. The model only does judgment fields (names, company, source, consent). Recipe carries one-line rules per field.
- Results (a note counts only if every field is right and nothing is invented; Submit never clicked):
  | path | tuned set | held-out set | avg time | AI words written |
  | A: AI reads form map (first time) | 6/10 | 6/10 | 26-30 s | ~155 |
  | B: recipe, structured data, no AI | 10/10 | 10/10 | 0.1-0.3 s | 0 |
  | B2: recipe + AI pulls only the blanks | 7/10 | 8/10 | ~12 s | ~49 |
- Remaining errors: almost all the consent checkbox (yes / no / not mentioned) plus "we reached out" -> Cold outreach. Held-out set is now used; any next fix needs a fresh held-out set.
- Next idea: "show me the words": for yes/no fields the model must quote the phrase from the note; code accepts the answer only if that quote really is in the note.

### 2026-12-10 — Form filling v1: quote-proof yes/no, saved reading, compact answers, recipes on disk, app map, --form
- Consent fix ("show me the words"): for yes/no fields the model must quote the deciding words; code checks the quote is in the note; a 1-call second look on the quote alone must agree. Also: answer length limits + one entry per field (stopped runaways).
  Results, 30 notes (10 tuned, 10 held-out, 10 fresh written before the fix):
  | path | fresh3 | tuned | held-out | total |
  | A: AI reads form (first time) | 8/10 | 8/10 | 9/10 | 25/30 (was 18/30) |
  | B: recipe, no AI | 10/10 | 10/10 | 10/10 | 30/30, 0.1-0.3 s |
  | B2: recipe + AI pulls blanks | 10/10 | 9/10 | 9/10 | 28/30 (was 21/30) |
  Remaining misses: "we reached out / cold email reply" -> Cold outreach (same pattern twice), one consent in A.
- Saved reading for Qwen3.5 (hybrid model can't rewind mid-prompt): read the fixed instructions once, save the model's memory exactly there (slot save, 107 MB, 0.3 s), restore per call. Reading per call 176-215 -> ~45 words (only the note).
- Compact answer grammar (one line, fixed key order; one optional space after ':' or the model breaks): writing ~68 -> ~45 words. B3 (= B2 + both): 29/30, ~25% faster (12 s vs 16.5 s on battery; 7 s vs 9.7 s on charger).
- Notes box filled by code with the note itself: repeat-form writing 99 -> ~50 words.
- End to end (`python -m atlas --form tests/fixtures/lead_form.html "note"`, visible Edge window, never submits):
  first time AI 28 s -> owner confirms -> recipe saved; next new notes 7.8-8.4 s, all fields right; known values (--data) 0.14 s with no AI.
- Bug found+fixed: read-back check flagged long Notes as wrong (page map keeps 80 chars) -> recipe was not saved.
- Recipes on disk (atlas/formrecipes.py): learned from the form's own controls; repair renamed fields by close spelling first, AI only for the rest; uses counter.
- App map (atlas/appmap.py, pywinauto UIA): Notepad window -> 25 controls, ~172 tokens, 0.27 s; write+read back ~1 s; saved file verified. Refuses to click Send/Submit/Pay/Delete-like buttons. Note: closing the demo window also closed two unchanged Notepad tabs of the owner (restored by Notepad).
- Battery: laptop ran on battery (~40% slower) and slept overnight mid-test (one case shows 16 h). Timings above exclude those outliers.

### 2026-12-10 — Windows apps v0: open by name, read data, AI picks steps, app recipes replay with no AI
- atlas/apps.py: 151 Start-menu apps indexed (1.4 s, cached a day); open by name/alias (calc, explorer, mail...) or with a file / folder / ms-settings: page (code beats clicking). Opens: Calculator 1.4 s, Settings 0.9 s. Closes ONLY windows Atlas opened (Settings keeps a hidden window: count visible windows only; UWP apps matched by title).
- read_text(): visible text of a window as short lines (labels, values, list rows), ~0.25 s, no screenshot, no AI. Settings > About: "Installed RAM 16 GB", processor etc.
- atlas/appagent.py: AI loop = app map + screen text -> model picks ONE step {click|type|key|done} in a locked format, max 8 steps.
  Same lessons as forms: final answers must be found on screen ("show me the words"; a sentence is cut down to the value shown);
  code turns "Ctrl+S" into a real key press; Alt+F4 refused; click text ignored; never repeat a step.
- Writing into Win11 Notepad by typing drops letters ("Meeting mmmmmm"): now write = UI Automation set-value, else paste (select all + Ctrl+V) and the owner's clipboard text is put back.
- App recipes: steps point at controls by kind+name, task values become blanks, answers read from the same screen line ("Display is ") or the same list ("Items View").
- Test (bench/apps_test.py; recipe run uses NEW values, e.g. 987*65, a different line of text):
  | job | AI first time | recipe, new values, no AI |
  | calculator multiply | ok 14 s (2 calls) | ok 2.4 s (64,155) |
  | installed RAM (Settings) | ok 31 s | ok 2.7 s |
  | notepad write line + save | ok 79 s (4 calls) | ok 5.8 s (file checked) |
  | folder file list (Explorer) | ok 48 s | ok 2.5 s |
  First full run was 2/4: fixed answer check (sentence vs value), stale Notepad tab from my own earlier runs ("keep changes?" dialog — I chose Don't save on my own test file only), key names, list source.
- AI reads 800-1700 tokens per app job (app map + screen text): the next lever for apps is the same as forms — shorter maps (only the relevant pane) and saved reading per app.
- Housekeeping: test files workspace/demo/apps_note_*.txt (created by tests, kept); I removed my own test-made recipe files once between runs (workspace/recipes/apps/*.json, regenerated by the test).

### 2026-12-10 — Owner test: long writing with Qwen3.5-4B into Notepad
- Asked for a ~1000-word essay ("the dilemma of life") + a new research hypothesis (AI use and human psychology), written by the local model and put into Notepad (workspace/demo/atlas_essay_and_hypothesis.txt).
- On charger: essay 1,109 words (1,272 tokens) in 156 s; hypothesis 635 words (770 tokens) in 96 s; steady 8.25-8.28 tok/s; both finished on their own (no cut-off). Notepad open 4 s, paste + save 6 s.
- Glitch: Ctrl+S was sent while the long paste was still landing -> not saved and a stray "s" typed at the end. Fixed by hand (removed, saved); script now waits and confirms the save (title loses "*").
- Quality (my read): essay fluent, well organised, real examples, a little repetitive and generic in places. Hypothesis has the full structure (H1/H0, variables, design, measures, ethics) but weak points: observational design cannot show "leads to" (reverse causation: anxious people may use AI more), "data suggests" written before any data, an unvalidated new scale, and the idea is not very novel.

### 2026-12-10 — Atlas app v0: window, cute buddy, voice, open / write / research
- Owner asked for a proper app with a beautiful UI and a cute agent that works by voice: open things, write content, do research.
- Built with no new installs beyond the voice engine: local web server (standard library) + Microsoft Edge "app" window (no browser bars, own profile in workspace/app_profile).
- Buddy: animated SVG character (floats, blinks; glows + rings while listening; thinking dots; mouth moves while speaking; happy eyes when done; sweat drop on errors). Chat cards stream the writing live; buttons Copy / Put in Notepad / Read aloud; research shows clickable sources.
- Voice in: whisper.cpp b5907 (official GitHub release, 9 MB) + ggml-small-q5_1 (official HF, 190 MB, sha256 ae85e4a9... matches). Recorded in the page as 16 kHz WAV, transcribed on the laptop, offline. Test sentence transcribed word-perfect.
  Speed: 20 s per command at first (language guessing + timestamps + full 30 s window) -> 5.2 s with `-l en -nt -ac 768` (window ~15 s, enough for commands; recordings capped at 15 s, auto-send after 1.4 s of silence).
- Voice out: Windows' built-in local voices via the page (nothing sent online).
- Brain: code decides the intent instantly (open / open+write / write / research / calc / chat); the model only writes. Unit tests: tests/test_assistant.py.
- Research: plain web search (DuckDuckGo) answered with an anti-robot check -> not used (never bypass). Uses the official Wikipedia API + OpenAlex API (open scholarly index with abstracts): ~6 s to gather 3-4 sources.
- Measured in the app (on charger): "18% of 4500" 0.1 s (code); LinkedIn post 108 words streamed live; research brief on AI and critical thinking 141 words with [1]-[4] citations in 47.9 s (most of it the model reading ~900 words of sources); "open Notepad and write a short poem about rain" 11.7 s, poem saved to workspace/writing and opened in Notepad.
- Launcher: Atlas.bat + desktop shortcut "Atlas" (pythonw, no console). Verified: window opens, both engines ready.
- Known limits: research reading is slow on this model (~25 words/s reading); voice is English-only by setting; ears hear ~15 s per command; no wake word yet; app/form recipes not yet wired into the app.
- Fix (owner trying it): the app server quit while the window stayed open. Cause: it shut down after 45 s without page pings, and Edge slows timers in background/minimized windows. Now it watches the Edge window process and stops only when the window closes (pings = 10-min fallback); desktop-icon runs log to bench/logs/app_ui.log.

### 2026-12-10 — Owner's first try: 3 bugs fixed
1. **Robotic voice** → natural offline voice: Piper (rhasspy/piper 2023.11.14-2 Windows release, 22.5 MB, official GitHub) + voice en_US-lessac-high (official HF rhasspy/piper-voices, 114 MB, sha256 4cabf7c3... matches). Stays loaded; 0.6–1.5 s per sentence, faster than it is spoken. Owner chose "both": a switch in the app picks Natural·offline (default) or Microsoft·online (Edge's natural voices; the spoken text goes to Microsoft).
2. **Wrote everything, then talked** → speaks sentence by sentence while writing: the page cuts the stream into sentences and plays each as soon as it's ready, preparing the next one while the current plays. Measured: first sentence spoken ~2 s after it was written (4.8 s after asking), while writing continued. Esc / mic / new request stop the talking.
3. **Said "done" but nothing on screen** → causes: (a) follow-ups like "put it in Notepad" went to plain chat, where the model just claimed it had done it; (b) once, a file opened in an already-open Notepad never appeared as a tab; (c) opened windows could stay behind. Fixes: follow-ups now run real actions (put/save it in Notepad, copy it, make it shorter/more formal/translate = rewrite the last text); chat is told it cannot act and must never claim to; every open is checked: the window must really be in front (retry once, else say so honestly). Verified: "put it in notepad" 4.1 s → Notepad in front with the file; "open calculator" 1.5 s → Calculator in front; "email it to my boss" → "I cannot send emails..." (no pretending).

### 2026-12-10 — Owner round 2: slow, robotic, talks late, can't open LinkedIn / play songs
- **Slow** → measured: the voice and the writer do NOT slow each other (8.1 vs 8.3 words/s). The slow part was the ears: whisper small = ~5 s per command. Switched to whisper base.en q5_1 (official ggerganov/whisper.cpp HF, 59.7 MB, sha256 4baf70dd... matches): **1.0–1.6 s, 6/6 test commands right** (small.en: 4.5–5.2 s, same words). Auto-send after 1.0 s of silence (was 1.4 s). Also: window checks no longer wait 10 s when a Windows flyout is on top (max 2 focus tries).
- **Robotic voice** → Kokoro-82M (pip kokoro-onnx 0.6.1 in .venv, MIT, 2.9k stars; model files from its GitHub release model-files-v1.1: kokoro-v1.0.onnx 325 MB sha256 beb0d184..., voices-v1.0.bin 28 MB bca610b8... — both match). int8 file does not run on this onnxruntime (ConvInteger); fp16 slower than fp32 on this CPU. fp32: ~1.1 s short phrase, 2.3 s per sentence, 3.5 s for 8.4 s of speech. Voices in the app: Heart (default), Bella, Emma (British), Michael, or Microsoft online. Piper kept as fallback. Samples: workspace/voice/samples/.
- **Talks only after writing** → measured in a real Edge window it already spoke mid-writing (4.5 s vs writing done 9.5 s), but writing is ~3x faster than speech so it felt late, and nothing was said until a full sentence existed. Now: instant spoken acknowledgement (pre-made, 0.0 s: "Sure, writing that now.") + first phrase spoken at the first comma. Measured: voice starts **0.4 s** after asking, first words on screen 2.4 s, speech continuous.
- **Open fixes**: "open LinkedIn on my browser" (strips "on my browser/for me"), "Linked In" -> LinkedIn, ears given hint words (LinkedIn, YouTube, Notepad...) so "LinkedIn" is no longer heard as "Linton".
- **Play on YouTube**: "play X", "play X on YouTube", "open X on YouTube", "open YouTube and search X" -> reads the YouTube results page once (normal page request, no login, no bypass) and opens the top video; falls back to the results page. "Shape of You Ed Sheeran" -> official video, 1.5 s.
- Owner asked for Miki Matsubara music and Atlas answered from chat ("I cannot open YouTube..."): the phrasing missed the play patterns. Now any "play / listen to / put on / hear ... / YouTube" request plays (filler words stripped: "I want to listen to Miki Matsubara" -> "Miki Matsubara"), while questions ("what is your favourite song?", "how do I play guitar?") and "write a song" stay as they were. Top result for "Miki Matsubara": "Stay With Me". The app log (bench/logs/app_ui.log) now records each request and its route, so misheard/misrouted requests can be found.
- Owner round 3 (voice): Atlas cut the owner off mid-sentence, misheard ("...play music. Thank you, Matsubaras."), searched YouTube for the jumbled sentence and played kids' music without saying what. Fixes: (1) listening learns the room's background level and sends only after ~1.8 s of quiet (was 1.0 s, fixed level); (2) messy searches (sentence-like) go to the model for the search words ("Matsubaras"), and if none, Atlas asks what to play instead of guessing; (3) Atlas says the exact video title and channel (YouTube oEmbed) and the search words; (4) last 30 voice commands kept locally in workspace/voice/heard (wav + text) and logged, to check mishearings. Test with a fake microphone in Edge (sentence with a 1.1 s pause + room hiss): whole sentence captured, "Mickey Matsubara" -> "Miki Matsubara - Stay With Me".

### 2026-12-10 — Atlas becomes an agent (owner: "it stops at many things; I should ask anything and it should do it, ask if unclear")
- Before: code sorted requests into fixed boxes; anything else fell into plain chat, which cannot act -> "I can't do that".
- Now (atlas/agent.py): clear commands still take instant code shortcuts; everything else goes to the planner: Qwen3.5-4B writes a short JSON plan (max 4 steps, held to a grammar) from 12 tools: open, play, search (web results in the owner's browser), write (screen/notepad), edit, notepad, copy, research, calc, app (AI clicks/types inside a Windows app; Send/Pay/Delete refused), reply, ask (one clarifying question). If a step fails, the planner gets the error and must try a DIFFERENT step (once). Unknown apps/sites -> web search instead of an error.
- Speed: planner instructions read once and saved (saved reading); each plan reads ~20-40 new tokens and writes ~16-40: **3-6 s per plan** (first-ever plan 23 s, now done at app start). "Let me think." is spoken instantly while it plans.
- Test conversation: "hi, how are you" -> reply 5 s; "book me a flight" -> asks from/to/date; "From Karachi to Dubai next Friday" -> opens Google Flights (uses the earlier question); "email my boss I'll be late" -> draft (no sending); "make it more formal" -> rewrite; "open zorblax app" -> not installed -> web search; "15 percent tip on 2400" -> 360. Fixed during tests: planner wrote the finished text into its instruction (writer then answered as the landlord) -> instruction must be short and the writer writes "as the owner"; Notepad only when the owner says Notepad/file (enforced in code).
- Screen: answers now scroll (flex layout bug), long chats fold the greeting away, the view no longer jumps to the bottom while you read, every answer has a Copy button, multi-step requests show one card per step.
- Owner round 5: (1) asked why that video -> Atlas invented "highly rated" -> planner now must answer only from what Atlas did ("Atlas opens the top YouTube search result"); verified honest. (2) "open ChatGPT desktop application" opened the website: installed apps now win over websites unless the owner says browser/website. (3) "open the codecs application" opened Node.js: fuzzy match cutoff 0.6 matched "codecs"~"node.js" (0.615); now 0.82, plus matching by package id (the "ChatGPT" app is package OpenAI.Codex, so "codex" finds it), aliases codex/codecs -> ChatGPT, and the ears expect "Codex", "Cyberpsychology". (4) It never typed the prompt: new planner tool "type" = open an app, start a new chat if there is a "New chat" button, paste into its text box, check the text landed; Enter only for AI apps (ChatGPT/Codex, Claude, Copilot...), never mail/messaging. Tested in the owner's ChatGPT app: new chat + text in box 7.7 s (test text cleared, nothing sent). (5) WhatsApp plan copied before writing: now write -> open -> copy -> owner sends.

### 2026-12-10 — Email / WhatsApp / social: read + send with the owner's click (owner: "everything that is required")
- Installed Outlook is the new Outlook (no automation hooks) and was not set up (welcome screen) -> instead an **Atlas browser**: normal Edge, own profile workspace/atlas_browser, local-only control port 127.0.0.1:9333 (atlas/browser.py). The owner signs in to Gmail, WhatsApp, LinkedIn, Facebook, Instagram there themselves (Atlas never types passwords/codes). Opened with 5 tabs; owner will sign in later.
- **Send card** (atlas/messaging.py, assistant.new_draft/send_draft, server /api/send): Atlas drafts (planner tool `message`: channel | recipient | what to say), the card shows To / Subject / Message, all editable; the message goes out ONLY when the owner presses Send; each draft id works once; unknown ids refused. Posts stay drafts (write -> open site -> copy; owner publishes).
- Planner tools added: message, inbox (read latest emails/chats by code, no AI), signin. "check my email" before sign-in -> honest "please sign in first".
- Tested with a dummy "test" channel (writes workspace/outbox_test.txt, sends nothing): draft card in 9.5 s, owner's edited text sent, second click and made-up id refused. Gmail draft card with subject in 15.6 s (not sent).
- NOT yet tested: real Gmail/WhatsApp reading and sending (selectors written from their page structure; must be checked after the owner signs in). LinkedIn messages, Facebook/Instagram reading not built yet.

## 2026-12-10 — Floating buddy, saved chats, deep web search
- **Buddy (owner asked: "avatar hanging on the bottom corner… talk or type… don't open the whole window").** New default when Atlas starts: a cute animated character (atlas/ui/buddy.html) in a frameless, see-through, always-on-top window in the bottom-right corner (atlas/ui/buddy.py, pywebview 6.2.1 + WebView2, installed in .venv). Click = talk, hover = toolbar (chat panel, open full window, close), drag = move. Moods: idle breathing/blinking, listening rings, thinking sparkles, happy hop, mouth moves with the voice, eyes follow the mouse anywhere on screen. Chat panel shows answers, Copy buttons and draft cards (send only on the owner's click). `ATLAS_CLASSIC=1` gives the old full window.
  - See-through fix: pywebview leaves a grey (#F0F0F0) background on Windows; we make that exact colour invisible (layered window colour key). Never use #F0F0F0 in buddy.html.
  - Bugs fixed while building: pywebview looped forever exposing the window object to the page (made it private); window size/position needed the 125% screen scaling.
- **Saved chats.** Every request + Atlas's answers → workspace/chats/YYYY-MM-DD.jsonl (on this laptop only). `/api/history` returns the last 40; the buddy shows them (with dates) when it opens.
- **Deep web search** (atlas/deepsearch.py). "deep search X", "search the internet for X", "research X": Bing in the Atlas browser at human pace → open up to 8 results until 5 readable pages → code keeps the ~220 best-matching words per page → plus 2 Wikipedia/OpenAlex sources → 4B model writes a cited report. If the search page asks for a human check we stop and fall back to open sources (never bypass).
  - Test "solar panel prices in Pakistan 2026": 6 sources, 208-word cited report, **149 s**. Honest flaw: the report quoted two per-watt figures that contradict each other (Rs 5.5–6 vs Rs 65–75) without saying so; small model, check numbers.
- Tests: 183 pass.

## 2026-12-10 (later) — Buddy polish (owner's 4 requests)
1. Buddy ~30% smaller (character 94 px instead of 132 px).
2. The main window now uses the same buddy character (same animations: blink, sprout sway, wave on hover, listening glow, thinking sparkles, happy eyes).
3. Settings (speak replies, voice, send when I stop talking) moved into a Settings pop-up behind a gear button in the main window; only Brain/Ears status stays visible.
4. Clicking the buddy shows a pop-up: "Talk with me" (voice conversation: Atlas keeps listening after each answer until you click it, say "stop"/"bye", or stay silent) or "Type to me" (opens the chat box). While it talks, a click stops the speech.
- Checked in screenshots (main window, settings, pop-up, desktop corner). Mic conversation not tested by me (no mic in my test browser). Tests pass.

## 2026-12-10 (evening) — Buddy clicks fixed, facts answered in chat, minimize
- **Clicks did nothing (owner).** Cause: Windows decides click-through from the window's own background, which was entirely the see-through grey; the buddy is drawn by WebView2 on a separate layer that Windows ignores for clicks. So every click fell through to the window behind. My earlier "clicks work" tests were wrong: they hit a copy of buddy.html shown in the Claude app's preview pane behind it. Fix: the page reports where its visible parts are every 150 ms (buddy body, open panel, toolbar, pop-up) and Python paints exactly those spots in grey (241,240,240) under the page: invisible, but clickable. Verified with real mouse clicks and direct window captures: click → Talk/Type pop-up, "Type to me" → chat box focused, minimize → little face, click face → back.
- **Minimize button** (–) in the toolbar; click the buddy to close an open chat panel.
- Pages are sent with Cache-Control: no-store (the buddy window kept old copies).
- **"Tell me facts about X" only opened the browser** (planner chose "search"). Now when the request asks to know something (facts, tell me, what/why/how, explain, tips…), Atlas opens the web results AND writes the answer in the chat (dark energy: 5 facts, 44 s).
- Tried and dropped: forcing repaints (made the buddy invisible), letting the page paint the grey (breaks see-through), resizing the window after creation (huge buddy).

## 2026-12-10 (night) — Pari: new name, face icon, weather in chat
- **Name: Pari** (Urdu "fairy"; owner asked for a female name without copyright trouble). Common given name, no well-known AI product by that name that we know of; do a proper trademark search before any public launch. Everything the owner sees/hears says Pari (buddy, window, how she introduces herself, wake words "hey Pari"); code and folders stay "atlas".
- **Icon: her face** (owner chose "the face"), drawn by code: atlas/ui/make_icon.py → pari.ico/pari.png. Used as page favicon, buddy window icon, and the desktop shortcut (renamed Atlas.lnk → Pari.lnk, same target).
- Main window colours aligned with the buddy (deep indigo, lilac/pink glows, same text colours).
- **Weather in the chat** (owner: "it opened today's weather but did not give it in the chat"): atlas/weather.py uses Open-Meteo (free, no key). "weather in Karachi" → current temp/feels-like/humidity/wind + today and tomorrow in the chat, spoken first line, browser page still opens. Plain "what's the weather" asks the city once and remembers it (workspace/settings.json).
- Still open (owner noted): speech starts late, after the text is written; to do next.
- **Renamed again: Pari → Yuna** (owner didn't like Pari; picked Yuna from suggestions). Japanese given name ("gentle moon"); also a Final Fantasy character and a Malaysian singer, so trademark-check before any public launch. Icon files yuna.ico/yuna.png, desktop shortcut Yuna.lnk, wake words "hey Yuna" (and "Atlas" still works).

## 2026-12-10 (night) — Speech starts sooner and flows (owner: "speaks only after writing, not like a person")
- Measured the real timeline in the buddy page (written answer, "why the ocean matters"): ack 0.4 s, first words on screen 3.2 s, first phrase queued 6.0 s, **first real words spoken 7.9 s**, then 1–2.5 s silences between pieces; she talks slower than she writes (normal).
- Causes and fixes:
  1. Writer re-read its 107-token instructions every time (3.0 s). Now **saved reading for chat** (services._saved_reading_prompt): instructions read once, memory saved to workspace/kv, restored per answer. First words 3.2 → ~2.0 s.
  2. First phrase waited for a comma after 5+ words. Now: first pause after 3+ words, else after 6 words.
  3. Long second sentence took ~3 s to voice → silence. Now the 2nd and 3rd pieces also break at commas.
  4. Brain kept 4 CPU threads busy-waiting for the GPU: now `-t 2 --poll 0`; writing speed unchanged (8.1–8.5 tok/s).
  5. "write two sentences / a haiku / a wish / a list" went through the planner (+6 s): added to the quick writing words.
- Result: **first real words 7.9 → 5.2 s**; gaps between pieces ≤0.5 s. (Earlier "busy voice is 3x slower" was my measuring mistake: test sentences had a long number appended.)

## 2026-12-10 (late) — Buddy icons ring + second ear (owner)
- Icons vanished when moving toward them: the gap between Yuna and the icons is see-through/click-through, so the page saw "mouse left" and hid them at once. Now they wait 1 s after the mouse leaves (enough to cross the gap), and each icon is clickable itself. (Tried: a big clickable ring — it showed as a faint grey disk on screen, dropped. Tried: cursor-distance from Python — window units are scaled differently, unreliable.)
- Five round icons in an arc around her (with labels on hover): Talk (starts voice conversation), Chat (type box), Minimize, Open full window, Close.
- Second ear: the left ear was drawn but a styling rule meant for the wave animation pushed it inside her body; both ears now sit symmetrically (buddy and main window).
- Verified with real mouse moves/clicks on the real window and real-screen grabs.

## 2026-12-10 (late) — ChatGPT-style chat list (owner: "no logs of what we discussed… see different chats")
- Every exchange is now saved with a conversation id (workspace/chats/YYYY-MM-DD.jsonl, field "chat"). Main window: a new conversation per window/"New chat"; corner buddy: a new one after 30 min of quiet. Older lines (before today's change) are grouped by source + 30-min gap.
- Server: /api/chats (one entry per conversation, newest first, title = first request, searchable text), /api/chat?id=… (its messages).
- Main window: "Chats" and "New chat" buttons; Chats panel slides in from the left, grouped Today / Yesterday / This week / month, search box, "from the corner buddy" label. Clicking a chat shows the whole conversation (with Copy on each answer) and you can continue it — follow-ups go into the same chat.
- My own test runs (source "test") are hidden from the list. Some of my earlier tests were sent as "buddy", so they show up in today's buddy conversation.
- Verified in the browser: two new chats listed, reopened one, continued it (count 1 → 2).

## 2026-12-10 — Everything committed (owner asked)
- All work is in local git (nothing pushed). Final commits: ignore data/ (5.4 GB regenerable test outputs) and bench/logs/ (private app logs with voice requests); benchmark results + lab run logs; hwsim viewer text. Full test suite: 490 tests pass; all code compiles.

## 2026-12-10 — Published on GitHub (owner asked, owner overrode "never push" for these two repos)
- https://github.com/hamxa9696/yuna-desktop-assistant (public): Yuna app code, tests, SETUP.md, requirements.txt. 71 files.
- https://github.com/hamxa9696/atlas-local-ai-research (public): REPORT.md (goals, all phases, what failed), README, PROGRESS log, plans, bench/, lab/, kaggle/, design/. 476 files.
- Built from C:\atlas-publish/ copies, not from C:\atlas history. Personal names, Windows username paths, city and CRM name replaced with neutral ones; data/ and bench/logs/ never included. No license chosen yet (all rights reserved).
- Git on this laptop is now signed in to GitHub (Git Credential Manager, device sign-in approved in the owner's Chrome). C:\atlas itself still has no remote.

## 2026-12-10 — Mac version (owner: "implement all of this ... pushed to the Git ... click on it and it should immediately start installation on my Mac")
- New: atlas/hostos.py (Windows/Mac differences), atlas/macos.py (open -a, AppleScript activate/paste, /Applications index with bundle ids); apps.py switches to it on a Mac; services: Mac brain = llama.cpp b13098 macOS build (Metal, -ngl 99 -t 4), Mac ears = faster-whisper base.en int8 in-process (no whisper.cpp Mac binary in its releases); buddy: native transparent window, AppKit screen/mouse; full window + Yuna browser use Chrome/Edge/Brave on a Mac; TextEdit replaces Notepad; step-by-step app control (appagent) says Windows-only.
- Install-on-Mac/ (also in the public repo): "Install Yuna.command" (double-click) or one curl line -> ~/Yuna, no admin: uv 0.13.13 -> private Python 3.12, pip packages (platform markers), llama.cpp tarball, Qwen3.5-4B Q4_K_M 3.03 GB + Kokoro (sha256 checked, resumable), whisper base.en, Playwright Chromium only if no browser; builds ~/Applications/Yuna.app (mic + Apple-events usage text, icns from yuna.png, ad-hoc codesign) + Desktop link.
- Tests: tests/test_mac.py 15 tests (simulated Mac commands, pretend-darwin import check, installer syntax/sources). Installer rehearsed end to end on Windows with stubbed Mac commands and the real model files (checksums matched; second run skipped everything). NOT yet run on a real Mac. Risk: microphone inside the WebKit buddy window (pywebview) is unverified.
- Pushed to github.com/hamxa9696/yuna-desktop-assistant (commit fd4354c).

## 2026-12-11 — "MLX-style" speed for Windows (owner: MLX was 2x llama.cpp on their 8 GB M1; "can we do similar for Windows?")
- MLX is Apple-only. Principles checked against this laptop's AMD WX3200 (Polaris, Vulkan; no fp16, no int-dot: missing in the chip, not a driver bug).
- Measured (llama.cpp b13098 Vulkan, Qwen3.5-4B, -ngl 99, fa on): Q4_K_M today 8.5 tok/s write / 51 read. Q4_0 (simple MLX-like format; test copy requantized from Q4_K_M) 9.0 / 53 = only +6%.
- The card reads weights at only ~26 of ~96 GB/s. Per-op profile (GGML_VK_PERF_LOGGER): ~900 GPU jobs per word; tiny ops (norms, copies, scales, sigmoid, 24 gated-delta-net layers) cost ~70-170 us each with the logger on and take roughly half the time; big matrix-vector jobs reach only 30-40 GB/s. Bottleneck = per-job overhead + shader efficiency, not memory or format.
- Batch cost (Q4_0): 1 token 8.8/s, 2 = 14.0, 4 = 22.1, 8 = 31.2, 16 = 30.1 tokens/s. Checking several words per pass is nearly free.
- Built-in MTP drafter (mtp-Qwen3.5-4B, downloaded 12-09, never tried before): Q8_0 drafter does not fit beside the model on the 4 GB card. Q4_0 model + Q4_0 drafter (0.6 GB, mostly its own 248k-word vocab table), ctx 4096: acceptance 45-95%, ~3 words per pass, but only 9.5 tok/s (n-max 3), 9.7 (n-max 2), 6.7 (n-max 6). Each guess costs too much on this card, and the hybrid model's rollback adds cost.
- Free n-gram guessing: ngram-mod no effect (8.4), ngram-cache slower (5.7) on fresh writing.
- Result: best simple setting = Q4_0 + MTP n-max 2, about +14% over today. Not switched: needs a proper Q4_0 file (not requantized) and a quality check first.
- Real 2x would need engine work (MLX "compile" idea): fused shaders for the tiny ops and a cheaper drafter that reuses the main model's vocab table. That means building llama.cpp from source (needs VS Build Tools + Vulkan SDK, a few GB: ask owner first). Separately, the Mac installer should use MLX (owner's measurement).

## 2026-12-11 — Mac brain switched to MLX (owner: "Switch Mac to MLX")
- New atlas/mlxserver.py: Qwen3.5-4B on MLX (mlx-lm 0.32.2) behind the same HTTP subset Yuna uses with llama-server (/health, /apply-template, /tokenize, /completion incl. stream/stop/grammar/json_schema/cache_prompt/id_slot, /v1/chat/completions incl. stream/response_format/thinking split, /slots save/restore). Rest of Yuna unchanged.
- MLX ideas kept: prompts read in 1024-token chunks without computing unused word scores; plain writing uses mlx-lm's pipelined loop; grammar/JSON answers via llguidance 1.9.1 token masks with compact JSON, so forced pieces (keys, quotes, commas) are written in one pass (fast-forward). Saved reading = mlx-lm prompt-cache files (workspace/kv/<name>.safetensors, model-checked). Qwen3.5 is hybrid (cannot step back), same as on llama.cpp: a changed prompt is re-read unless a saved reading is restored.
- services.py: on a Mac, uses MLX when models/qwen3.5-4b-mlx/model.safetensors exists, else llama.cpp (Intel Macs, macOS 13, older installs).
- Installer: Apple Silicon + macOS 14+ -> uv installs mlx-lm==0.32.2 + llguidance==1.9.1; model mlx-community/Qwen3.5-4B-MLX-4bit pinned to commit 32f3e8ec, 7 files sha256-checked (model.safetensors 3.03 GB, 5fb9acd0...). macOS 13 or Intel -> llama.cpp + GGUF as before. Rehearsed both paths on Windows with stubbed Mac commands: correct downloads, no llama.cpp on the MLX path.
- Tests: tests/test_mlxserver.py 22 (fake engines through the real HTTP server, Yuna's own stream_chat/ask_fast/ask_model clients, slot save/restore, stop words, unicode streaming, thinking split; grammar tests with the real Qwen3.5 tokenizer + llguidance: JSON always parses, fewer passes than words) + 1 installer test. Full suite 528 OK. MLX itself NOT run (needs Apple Silicon): first real run is the owner's M1.
## 2026-12-11 — Contrastive decoding for more nuanced writing (owner: "go ahead and do this")
- atlas/contrastive.py: score = (1+beta)*logP(Qwen3.5-4B, GPU :8792) - beta*logP(Qwen3.5-0.8B, CPU :8794), only words the brain rates >= 0.1x its favourite (plausibility rule). llama-server shares top-N scores only (brain 40, small 100; missing small words get its lowest listed score). Multi-token characters (emojis) are taken whole from the brain (llama-server hides half-character scores). No training, no change to Yuna.
- New model: ggml-org/Qwen3.5-0.8B-GGUF Q8_0, 0.83 GB, sha256 49738991... (same word list as the 4B; checked identical tokenization) -> models/qwen3.5-0.8b/.
- Side-by-side, 4 LinkedIn-style tasks (bench/contrastive/side_by_side.md): stock-phrase count A Yuna today 7, B brain greedy 9, C beta 0.5 10, D beta 1.0 7; speed 5.5 / 4.3 / 4.2 / 3.8 tokens/s.
- Read: D is more concrete on story posts (failed project: "we tried to optimize the process before validating the problem itself", "solving the wrong puzzle"), no better on short polite messages, invented a name ("Sarah") once, ~30% slower. Measured cliches: no improvement. Verdict: small, uneven gain; not switched on. Owner to judge the page. Next candidate: style steering vectors (tone directly).
- Tests: tests/test_contrastive.py (5, scoring maths).

## 2026-12-11 — Contrastive writing at full speed (owner: "we cannot afford to be 30% slower")
- Where the time went: one word through llama-server's /completion = 150-170 ms engine time (its prompt path) vs 119 ms on its writing path; settings -ctxcp 0 --cache-ram 0 made it worse (213 ms). The 2nd model added ~12% on top.
- Fix: atlas/llamalib.py binds llama.dll (b13098 Windows release) with ctypes: model/context params per llama.h b13098, backends via ggml_backend_load_all_from_path, GGML_VK_VISIBLE_DEVICES=1 (AMD card only), n_outputs_max=1 (else the 248k-word score buffer per batch row runs the 4 GB card out of memory). Each word goes through llama_decode (writing path) and returns all 248k scores.
- contrastive.FastWriter: brain on the card + 0.8B on the CPU, run at the same time (ctypes releases the Python lock); choose_full uses the full scores, no exponentials (constants cancel).
- Measured: brain alone 8.48 vs contrastive (beta 1.0) 8.55 words/s; alternating test over 12 answers: brain alone avg 6.0, contrastive 5.6 (single answers equal within noise). Contrastive now costs no speed.
- Found: after ~1 minute of continuous writing the AMD card drops to a flat ~5.0 words/s (200 ms/word) for every method, server or in-process (earlier server runs show the same drop after the first task). Not Windows background throttling (opting out changed nothing). Likely the card's heat/power limit in this laptop. Burst speed 8.4, sustained ~5.
- Not yet in Yuna (she still uses llama-server); switching her writing to the in-process engine is a separate step for the owner to decide.

## 2026-12-11 — Yuna's brain switched to llama.cpp's library in-process (owner: "Yes, switch Yuna")
- atlas/mlxserver.py got a second engine, LlamaCppEngine (atlas/llamalib.py over llama.dll b13098, Vulkan, AMD card, ctx 8192, 2 threads, flash attention, no op-offload: same settings as the old llama-server command). Same HTTP interface, so the rest of Yuna is unchanged. services.py uses it on Windows when models/qwen3.5-4b/tokenizer.json and llguidance (1.9.1, PyPI, in .venv) exist; otherwise the old llama-server command.
- Grammar answers (JSON forms, GBNF fast forms) via llguidance; tokenizer.json (mlx-community copy, sha256 87a7830d...) verified to split text exactly like the GGUF model. Objects are closed to extra fields like llama-server (first try returned an unasked "status" field; fixed).
- Saved reading: the engine's memory is saved/restored per file (.state), survives a restart.
- Checks: greedy answers to 3 prompts identical character for character to llama-server; Yuna's chat 122 ms/word (unchanged: llama-server already used its fast path for normal chat), first word 0.9 s with saved reading; lead form JSON correct in 7 s; fast form 1.6-1.8 s with restored reading; launched via services.start_brain() under pythonw in 10.6 s; 537 tests OK (incl. 22 brain-server tests with the real tokenizer).
- Gain: word-by-word work (contrastive writing, full word scores) now runs at normal speed inside Yuna's own brain server; normal chat speed is the same as before.

## 2026-12-11 — Windows speed steps after the switch (owner: "start execution all these one by one")
- Drafter (the model's own word-guesser, MTP): NOT added. On the 4 GB AMD card Q4_K_M + drafter does not fit (allocation of 0.8 GB fails). The measured 9.7 words/s needed a Q4_0 copy of the model (alone 9.0) and context 4096 instead of 8192, so the drafter's own share was ~+8%; in-process it would mean re-implementing llama.cpp's experimental NextN driver (common/speculative.cpp, ~500 lines). Not worth the quality/memory trade on this card.
- Several answers at once: llamalib.Model(n_seq=N).write_many(prompts) writes up to N answers with one engine pass per word for all. Measured (writing only): 1 answer 120 ms/pass = 8.4 words/s; 2 answers 145 ms/pass = 13.8 words/s while both write (+65%); 4 answers 269 ms/pass = 12.4 words/s; 8 do not fit in memory. Each answer identical to writing it alone. Library capability; not yet used by a Yuna feature.
- docs/nuance_and_correctness_strategies.md: the writing-quality and correctness strategies (in use, tested, proposed) for sharing with another model.
- Next: the compiler route (merge llama.cpp's many tiny GPU jobs) needs Visual Studio Build Tools + Vulkan SDK; waiting for the owner's yes on those downloads.

## 2026-12-11 — Compiler route: llama.cpp built here, tuned for the AMD WX3200 (owner: "Yes, install both")
- Installed: Visual Studio 2022 Build Tools C++ workload (added to the existing Build Tools; MSVC 14.43) and Vulkan SDK 1.4.363.0 (LunarG, via winget, hash verified). Source: llama.cpp b13098 tarball from GitHub (40 MB) in engine/src (ignored by git). Build: engine-patches/build_atlas.bat -> engine/b13098-atlas (llama.dll + ggml DLLs, Vulkan + native CPU, backends built in).
- Own build = official release: same words, 119.1 vs 119.5 ms/word.
- GPU profile (GGML_VK_PERF_LOGGER, works with the release too): ~55% of card time in weight-reading jobs (mul_mat_vec at only 31-40 GB/s of ~96), ~45% in ~900 tiny jobs per word (70-180 us each), mostly in the 24 linear-attention (gated delta net) layers.
- Built-in switches (FORCE/DISABLE_MMVQ, DISABLE_GRAPH_OPTIMIZE, MAX_NODES_PER_SUBMIT, DISABLE_MULTI_ADD): no gain; DISABLE_FUSION 133 ms (fusion already helps).
- Repacked model (atlas/repack.py, 56 tensor merges: qkv+gate, beta+alpha, q+k+v, names llama.cpp already reads): same words, SAME speed (117.6 vs 116.9). The engine already runs independent small jobs together; the cost is in chains of dependent jobs. Not used. (Copy at models/qwen3.5-4b/Qwen3.5-4B-Q4_K_M-packed.gguf, 3.0 GB.)
- Patch (engine-patches/llama.cpp-b13098-atlas.patch): run-time switches for rows per mul_mat_vec job (GGML_VK_RM_KQ / GGML_VK_RM_STDQ), workgroup size (GGML_VK_DMMV_WG), and one L2_NORM op instead of RMS_NORM+SCALE (ATLAS_GDN_L2_NORM). Sweep: RM_KQ 1:143.8, 2:125.6, 4(default):119.4, 8:117.8, 16 (with STDQ 8):119.3; RM_STDQ 1:129.3, 2(default):119.4, 4:117.0, 8:115.5, 16:115.7; large workgroups 157 (worse); best KQ 8 + STDQ 8 + L2_NORM = 112.5 ms/word (-6%).
- Yuna now uses engine/b13098-atlas with those settings when present (atlas/llamalib.py; official engine otherwise). Checks: 111.5 ms/word in the library, chat 115-116 ms/word through Yuna's server (122 before), forms correct, 537 tests OK. Greedy answers vs old llama-server: 2 of 3 identical, the 3rd identical for 122 characters then "largest" instead of "biggest" (a near-tie tipped by a different summing order).
- Honest outlook: the remaining gap is the weight-reading shader itself on this old card (no fp16, no int-dot); closing it means writing new GCN-specific shaders, days of work with uncertain gain, and the card's heat limit (~5 words/s sustained) stays.

## 2026-12-11 — Writing style options in Yuna (owner: "fix it and then push it")
- atlas/style.py + brain server options (atlas/mlxserver.py): logit_bias (llama-server format) lowers overused words by -10 while writing (thrilled, journey, amazing, incredible, delve, leverage, unlock, elevate, embark, humbled, testament, passionate, grateful, excited, seamless, realm, pivotal...). One-piece words lowered directly; 2-4 piece forms ("Journey" at a sentence start, "journey" after a symbol) lowered at the last piece right after the first ones. Posts/stories also get contrastive writing (Qwen3.5-0.8B on the CPU, beta 0.5, alpha 0.1; loaded on first use; services passes --small). Penalties are applied BEFORE the plausibility filter (first try let "journey" win as the only plausible word).
- Invented-name check: lone capitalised names in a written text that the request never gave are named in Yuna's "done" message ("Check these names...").
- Before/after on 6 tasks with Yuna's real write prompt (bench/style/before_after.md): stock words 8 -> 2 (both "proud to", not on the list); first try at -6: 13 -> 6. Speed incl. prompt reading 5.7 -> 5.3 pieces/s (small model reads the prompt on the CPU). The name check caught an invented "Sarah" in a contrastive comment.
- Mac (MLX): one-piece penalties work; multi-piece penalties and contrastive are Windows-only for now. 543 tests OK (tests/test_style.py new).
