# Atlas: complete execution plan (status 6 Dec 2026, 23:45)

One document for reviewers: what has been executed and measured, what is running, what comes next, and how the
plan lines up with the ideas we keep, park or reject. Raw numbers: PROGRESS.md. Story: STATUS.md.
Answers to the first review: REVIEW-RESPONSE.md. Phase details: EXECUTION-PLAN.md.

**Evidence labels:** [M] measured on this laptop or Kaggle · [D] derived from measurements · [S] simulator estimate ·
[H] hypothesis, untested.

---

## 0. Goal, constraints, definition of done

**Goal:** a private assistant on one ordinary laptop that does the owner's daily coding, content and sales work
fast, correctly and honestly, at $0, built on open Qwen models.

**Hardware:** HP ZBook, i7-8565U (4 cores, 15 W), 16 GB DDR4 (~20 GB/s, ~1–2.5 GB free while the 4B and apps run),
AMD WX3200 4 GB GDDR5 (~96 GB/s; Vulkan driver without fp16 / int-dot), NVMe SSD. Free Kaggle/Colab GPUs for
research only.

**Constraints:** one computer for everything deployed (no distributed inference) · $0 · official sources only ·
originals and baselines preserved · sealed exams are never used for tuning · local git only.

**Done means (checked in Phase 5 on a brand-new sealed exam + the owner's 10 real tasks):**
- most unseen tasks right first time, or fixable by the owner in about 10 seconds;
- almost never a false "OK";
- new tasks well under 2 minutes, repeats instant;
- Atlas clearly beats plain Qwen of the same size on the same laptop, in strict accuracy and verified tasks per hour.

---

## 1. Executed so far (4–6 Dec)

### 1.1 Speed

| What | Result | Verdict |
|---|---|---|
| Thinking off, llama.cpp instead of Ollama, `--no-op-offload`, 8 threads | 5–13 min per answer → 2–4 min per task [M] | kept |
| **Saved reading** (KV cache on SSD) | known file 119 s → 12 s, ~30× [M] | kept, #1 lever |
| **4B fully on the graphics card** | reads ~46, writes ~8.7 tok/s; ~2× the 8B per task [M] | main brain |
| 8B split card + CPU, best settings | 3.9 → 5.2 tok/s [M] | backup brain |
| **Saved skills (crystals)** | repeat task 32 s → 0.006 s, no AI [M] | kept |
| Seen-before answers, copy-drafting for code edits, grammar-forced tool calls | instant repeats, +30% on edits, fewer broken replies [M] | kept |
| Small drafter (0.6B) for speculative decoding | +10–21% only [M] | small gain |
| Lattice compression · pulse drafting · certified short-list · 8× smaller KV · cheap skip-neuron previews | slower or quality failed [M] | dropped (this implementation) |
| Skip-neurons · water-filling bit planes | quality held, speed 0.98–1.15× / needs custom kernel [M] | parked |

**Physical picture [M/D]:** the CPU writes at its RAM limit (8B ≈ 4.3 of ~4.4 tok/s possible). The graphics card is
**not** at its limit: 4B at 8.7 tok/s where its memory would allow ~38, i.e. ~23% of its memory ceiling. The card is
held back by the driver and kernels, not physics. This is the main unexplored speed opportunity.

### 1.2 Quality and honesty

| Version | Practice tasks (Daily-10) | Unseen sealed tasks (strict) | Said "OK" but wrong |
|---|---|---|---|
| v0.4 | 15/15 (tuned) | Fresh-12: 1/12 | – |
| v0.7 + 4B | 10/15 | Fresh-B: 1/12 (8B: 2/12) | 12 of 12 claimed OK |
| v0.8 base | – | Fresh-C: 0/36, 59% of checks | 34 |
| v0.8 + fact ledger and honest label | – | Fresh-C: 0/36, 53–54% | 8 |
| v0.9 step 2 (type checks, 8B backup, data by code) | – | Fresh-C: 0/36, 54% | 8 |
| v0.9 step 3 (lessons, agree check, code select) | – | Fresh-C: 0/36, 55% | **4** |

**What this tells us [M]:**
- Honesty works: false "OK" went 34 → 4, and no right answer was ever wrongly flagged.
- Accuracy on unseen tasks has not moved: answers are often close (55% of checks) but miss a detail.
- More drafts don't help (the mistakes are systematic).
- Hand-written task rules over-fit (15/15 on tuned tasks, 1/12 on sealed ones).
- The 8B backup never actually ran in step 2: not enough free memory beside the 4B. This was an Atlas bug, not a model result.

### 1.3 Bug hunt (6 Dec)
Three independent reviewers read the whole code base. Many failures turned out to be Atlas bugs, not Qwen limits:
- The fact checker raised false alarms on reworded facts.
- A repair was kept on ties and pasted quoted text into answers.
- Atlas re-read its own outputs as if they were sources.
- Files were cut at 3,000 characters.
- Prompts could overflow the AI's reading limit silently.
- Greedy decoding caused loops.
- The prompt order prevented reuse of saved reading.
- Saved-reading files ignored the engine settings.
- The 8B could not load beside the 4B.
- Code was cut off at 900 tokens (Fresh-C C1-04 scored 0/14 because of this).

**Fixed (not yet merged, not yet run with the real AI):**
- Round 1: 18 fixes.
- Round 2:
  - 8B swap (unload the 4B, run all hard pieces at once, reload);
  - context overflow guard;
  - memory cap for the engine;
  - Qwen's recommended sampling;
  - stable prompt order;
  - engine fingerprint on saved files;
  - organised SSD cache (SQLite index, 2 GB cap, invalidated by file changes);
  - pre-flight check.
- Plus "continue code that was cut off".

367 automatic tests pass.

### 1.4 Research tools
- A library of 1,155 papers.
- A simulator (its main accuracy prediction failed: +12 points predicted, 0 measured, so its numbers are not treated as findings).
- Kaggle notebooks for neural experiments.

---

## 2. Running now

| Job | Where | Expected |
|---|---|---|
| Fresh-C exam of Intelligence Compiler v1 (step 4) | laptop | ~02:00–02:30, 7 Dec |
| MoE conversion smoke test (Qwen3-0.6B split into 6/12/24 experts, quality vs share of experts used, GGUF export) | Kaggle, T4 ×2 | waiting in Kaggle's queue; ~2–3 h once started [H] |

---

## 3. Plan

### Phase 0: close out (7 Dec morning)
- Score the compiler exam against step 3.
- Commit all reports, results and scripts.
- Merge the bug fixes.
- Run the pre-flight check and a 2-task trial with the real engines: 8B swap, sampling, cache, cut-off continuation.

**Verdict rule:** any fix that breaks on the real engine is switched off and listed.

### Phase 1: decisive diagnosis (≈ 2 days). Is the model the bottleneck, or Atlas?

| # | Experiment | Kill / verdict rule |
|---|---|---|
| 1a | **Four-arm comparison** on Fresh-C (last use before it counts as "used"): plain Qwen 4B · speed changes only · intelligence changes only · fixed Atlas with both | Plain ≥ Atlas → Atlas is cut back to what measurably helps (honesty, crystals, speed) |
| 1b | **Oracle test** on old practice sets: give the correct files / facts / plan / figures / checker one at a time | Strict < 30% even with all oracles → the model is the limit → Phase 3B becomes top priority |
| 1c | **Minimal causal test** inside Qwen (Kaggle, Qwen3-1.7B-Base with the official Qwen-Scope SAEs): ablate the top units for "keep required facts" vs random units vs amplify | No effect beyond the random control → latent-expert route (hypothesis B) dropped |
| 1d | **Ceiling check:** Qwen 14B on 12 old tasks (Kaggle) | 14B ≫ 4B → capability is the lever (adapters, 8B swap) |
| 1e | **GPU format sweep:** re-pack the 4B into Q4_0 / IQ4_NL locally (no download) and time it on the card | < 1.15× writing speed → the format is not the bottleneck |
| 1f | **Physical ceiling table** for CPU, card, RAM and SSD: bytes per word, measured vs theoretical | – (reference for all speed claims) |

### Phase 2: Intelligence Compiler v2 (≈ 1 week, if Phase 1 says the pipeline matters)

| Item | Kill rule |
|---|---|
| Typed task plan: a graph of steps (code / maths / look-up / AI writing / check), each with input and output types and its own check | No strict gain over v1 on dev sets |
| **Cost-based routing ("computational economy"):** each step goes to the cheapest worker (code, 0.6B, 4B, 8B, check) whose measured success rate is high enough; escalate only when the expected gain is worth the time | No better than the fixed ladder |
| Locked-format answers (engine grammar for dates, prices, choices, JSON) | Form errors already ~0 → drop |
| 8B swap per failing piece | < 1 extra strict pass per 12 tasks |
| DSPy-style prompt tuning on dev sets (replaces hand rules) | No gain on validation |
| **Case library:** approved or checker-passed answers on SSD; the 2–3 most similar shown as examples | < +1 strict pass per 12 dev tasks, or more invented facts |
| Facts extracted when files are saved | – (speed item) |

### Phase 3: two research tracks (≈ 1–2 weeks)

**3A: building blocks, composition, learning outside the weights**

| Item | Kill rule |
|---|---|
| Crystals turned into ~10 typed building blocks with pre/postconditions | – |
| Composition benchmark: 20 tasks of familiar blocks in unfamiliar combinations, plus one cross-domain set | Block graphs solve no more than plain Qwen → composition dropped |
| Library learning (MDL): repeated step patterns found in saved runs and tested on held-out *and* unfamiliar combinations | Learned routines solve 0 held-out tasks |

**3B: make Qwen smarter**

| Item | Kill rule |
|---|---|
| 1,000–3,000 synthetic practice tasks, answers checked by code | – |
| One "keep every fact" adapter (LoRA) for the 4B trained on Kaggle. Five arms: original model / better prompt / facts given / adapter / adapter + compiler | < +3 strict passes over the same model without it |
| Second adapter only if the first works | Adapters interfere |
| MoE conversion (hypothesis A), only if the Kaggle smoke test keeps quality at ≤ 50% of experts **and** a timing estimate projects ≥ 1.2× speed | Either condition fails |

### Phase 4: model screen (≈ 3 days; each download > 1 GB needs the owner's OK)
Candidates: BitNet b1.58 2B, Phi-4-mini, Gemma 3 4B, Llama 3.2 3B, Qwen3.5-2B, Qwen2.5-Coder 3B/7B.
Metric: verified tasks per hour per GB at equal settings. Kill: no better than Qwen3-4B.

### Phase 5: final proof (~20–24 Dec)
Fresh-D: a new sealed exam by an independent author, including a composition section, plus the owner's 10 real tasks.
Measured:
- strict accuracy, generalisation and composition scores;
- verified tasks per hour;
- AI words per verified task (retries counted);
- peak memory and energy estimate;
- precision of "Verified";
- the owner's correction time.

Four arms as in 1a.

### Phase 6 (optional, Jan–Feb): engine speed research
Only with positive Phase 1 signals:
- custom card kernel, if 1e shows the kernels are the bottleneck;
- bit planes + skip-neurons;
- MoE kernel.

Kill: < 1.1–1.2× real writing speed.

---

## 4. Methods that apply to everything
- Separate dev / validation / sealed sets. Sealed sets are never tuned on.
- Paired statistics, with the sample size stated.
- Stop rules name which kind of failure happened:
  - this implementation failed;
  - not enough evidence;
  - the hypothesis failed (replicated);
  - physically infeasible on this laptop.
- Four-arm design (baseline / speed / intelligence / both): gains are never assumed to multiply.
- Prior-work note before calling anything new.
- Claude is used for thinking and building only. Benchmarks and loops run as plain programs with 0 Claude tokens.

---

## 5. Keep / park / reject, and how the plan lines up with each

### Kept (and where it sits in the plan)

| Idea | Source | Where | Why |
|---|---|---|---|
| Plain-Qwen baseline, four arms | Reviews 1 and 3 | 1a, 5 | Without it we cannot claim Atlas adds anything |
| Oracle stage tests | Review 1 | 1b | Shows where errors start; decides the order of work |
| Causal test, not correlation | Review 2 | 1c | Correlated units alone prove nothing about specialisation |
| Ceiling check with a larger Qwen | Ours | 1d | Separates "model too small" from "pipeline wrong" |
| GPU format sweep, ceiling table | Review 3 + our measurements | 1e, 1f | The card runs at ~23% of its memory limit: the biggest unexplained speed gap |
| Typed compiler, cost-based routing (division of labour, computational economy) | Reviews 1 and 3 | 2 | The AI only does what needs language; code does the exact parts. Attacks the measured failure types |
| Case library on SSD | Owner + review 3 | 2 | Cheap, lossless, improves with use; small models gain from worked examples |
| Building blocks, composition, MDL library learning | Reviews 1 and 3 | 3A | Tests whether skills generalise beyond exact repeats ("learning outside the weights") |
| One LoRA adapter, five arms | Expert proposal + review 2 | 3B | Feasible on free Kaggle and loadable per request on the laptop; targets the #1 weakness |
| MoE conversion as a bounded experiment | Owner + review 4 | Kaggle smoke test → 3B | Cheap to test; kept bounded by two conditions |
| Model screen incl. ternary BitNet | Review 1 | 4 | Choose the model by measured capability per byte, not loyalty |
| Organised SSD cache, saved reading, crystals | Ours / owner | built | Measured 30× and instant repeats; lossless by design |

### Parked (with the condition to revive)

| Idea | Condition |
|---|---|
| Rebuild Qwen as experts (architecture A) | Smoke test and causal test both positive |
| Skip-neurons, bit-planes kernel | Positive 1c, and time allows (Phase 6) |
| Own inference engine outside llama.cpp | 1e shows the card's kernels are the bottleneck and a small hand kernel beats them by ≥ 1.5× |
| Lossless re-compression of 4-bit weights for speed | A measured entropy of our file shows > 20% slack (estimated 5–15% [D]); unpacking costs CPU time per word |
| Many adapters with per-word mixing | One adapter proven first; llama.cpp supports per-request adapters, not per-word gating |
| SAE interpretability beyond 1c | Only if it points to a testable speed or accuracy change |
| AMD driver update (might add int-dot) | System-wide install: owner's explicit OK |
| 30B mixture-of-experts brain | Does not fit beside the owner's apps (14–18 GB) |

### Rejected (and why the plan stays consistent)

| Idea | Why | How the plan still covers the underlying aim |
|---|---|---|
| Distributed / multi-device intelligence | Owner decision: one laptop | Speed comes from reuse, fewer words and better use of the card |
| Training new architectures or ternary models from scratch | Far beyond $0 and free GPU hours at useful size | Phase 4 tests existing ternary and small models |
| "Hundreds of experts", meta-intelligence experts | No data, no evidence they compose | One adapter first; composition tested in 3A |
| More hand-written task rules | Measured over-fitting (15/15 vs 1/12) | Rules replaced by typed plans and automatic prompt tuning (Phase 2) |
| Simulator numbers as findings | Its main prediction failed | Simulator only ranks ideas; every claim is measured |
| Surveying eleven maths fields at once | Produces reading, not measurements | Each field enters only through one experiment with a kill rule (MDL in 3A, entropy in the parked compression item, spectral and causal analysis in 1c) |
| "Hardware virtualization" / "anticipatory processing" as goals | No measured bottleneck they address | SSD cache built; prefetch added only if timing shows load waits |
| "More intelligence than conventional architectures" as the objective | Not testable as written | Replaced by strict accuracy on a sealed exam and verified tasks per hour, Atlas vs plain Qwen of the same size, same laptop |
| Expecting frontier-level capability from adapters | No evidence | Claims follow measurements |
| More paper collecting | 1,155 papers gave ~8 experiments | The library is a lookup tool for prior-work notes |

---

## 6. Competing hypotheses this plan can tell apart

| Hypothesis | Predicts | Decided by |
|---|---|---|
| H1: the pipeline is the bottleneck (bugs, missing facts, wrong order) | Fixed Atlas ≫ old Atlas; oracles of single stages give big jumps | Phase 0 + 1a + 1b |
| H2: the 4B's capability is the bottleneck | Oracles barely help; 14B ≫ 4B; the adapter helps | 1b + 1d + 3B |
| H3: a division of labour beats a bigger model | Compiler + code + checks on the 4B ≥ plain 8B/14B in verified tasks per hour | 1a + 1d + Phase 2 |
| H4: speed is still recoverable on the card | Format sweep or kernel change gives ≥ 1.15× | 1e (+ Phase 6) |
| H5: intelligence can accumulate outside the weights | Case library and learned routines solve held-out and unfamiliar tasks | Phase 2 case library + 3A |

## 7. The three cheapest experiments that could change our direction
1. **Plain Qwen vs fixed Atlas (1a).** About 4 hours of laptop time, 0 Claude tokens. Tells us whether Atlas adds intelligence at all.
2. **Oracle test (1b).** About 5 hours of laptop time. Tells us which stage fails, or whether the model itself is the limit.
3. **GPU format sweep (1e).** About 1 hour of laptop time, no download. Tells us whether the card's ~4× unused memory speed can be unlocked.

---

*Built on Qwen (Apache 2.0).*
