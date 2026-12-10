# Atlas execution plan (from 7 Dec 2026)

Combines: our own plan (STATUS.md), the independent research review (REVIEW-RESPONSE.md) and the
"Atlas Expert Intelligence" proposal (adapters / experts inside Qwen). Every phase has a cost, a decision it
informs, and a **kill rule** (the result that stops it). Cheapest, most informative experiments first.

Costs: **L** = laptop hours (one at a time, 0 Claude tokens) · **K** = free Kaggle GPU hours (~27 h left this week) ·
**C** = Claude use (low / medium / high).

Evidence labels used in reports: [M] measured · [D] derived · [S] simulated · [H] hypothesis.

---

## Phase 0: finish what is running (now → ~8 Dec morning)
| Item | Cost | Output |
|---|---|---|
| Step-2, step-3, compiler-v1 exams on Fresh-C (already queued) | ~9 L, C low | One table: strict, partial, false "OK", minutes, AI words per task, per version |
| Save all results, logs, configurations; commit | C low | Nothing lost, reproducible |
| Recalibrate the simulator on all Fresh-C runs; publish predicted vs measured | C low | Honest simulator, or retire its accuracy part |

Rule: Fresh-C is never used for tuning from here on; after Phase 1 it counts as "used" and a new sealed exam (Fresh-D) is built for the final proof.

## Phase 1: the decisive diagnosis (≈ 2 days)
Answers the review's central question: **is the model the bottleneck, or Atlas around it?** Everything after depends on it.

| # | Experiment | Cost | Decision it informs | Kill / verdict rule |
|---|---|---|---|---|
| 1a | **Plain Qwen vs Atlas**: same 36 Fresh-C tasks, bare 4B (and 8B) given the request + all files in one prompt; same checkers; paired statistics | ~4 L, C low | Does Atlas add anything? | If plain ≥ Atlas: Atlas's pipeline is cut back to what helps (honesty, crystals, speed) |
| 1b | **Oracle test** on the 24 old exam tasks (Fresh-12 + Fresh-B, never Fresh-C): give correct files / correct facts list / correct plan / correct figures / perfect checker, one at a time | ~5 L, C medium (preparing oracle inputs) | Which stage limits accuracy | Strict < 30% even with all oracles → **the model is the limit** → Phase 3B becomes top priority |
| 1c | **Overlap check inside Qwen** (Kaggle): record which feed-forward units fire for code / email / data / summary tasks in Qwen3-0.6B and 4B | ~1 K, C low | Can Qwen be split into task experts at all? | Overlap > 80% between task types → splitting Qwen into experts is dropped |
| 1d | **Ceiling check** (Kaggle): the same pipeline with a much larger Qwen (14B) on 12 old tasks | ~2 K, C low | Would a stronger brain solve these tasks? | If 14B ≫ 4B, capability is the lever (adapters, specialists, escalation) |

## Phase 2: Intelligence Compiler v2 with a typed plan (≈ 1 week, if Phase 1 says the pipeline matters)
Design follows the oracle result: the compiler takes over the stages the oracle shows are failing.

| Item | What | Kill rule |
|---|---|---|
| Typed task plan (intermediate representation) | Request → graph of typed steps: code operations, maths, look-up, AI writing, checks; each step with input/output types and a check | No strict gain over compiler v1 on the dev sets |
| Locked-format answers | Engine grammar forces dates, prices, choices, JSON into valid shapes | Form errors already ~0 → drop |
| 8B backup per failed piece | Only the failing piece goes to the 8B | < 1 extra strict pass per 12 tasks |
| Prompt optimisation, DSPy-style | Instructions and examples tuned automatically on the dev set (not hand rules) | No gain on the validation set |
| Facts prepared in advance | Names, prices, dates extracted when files are saved | – (speed item) |

## Phase 3: two research tracks in parallel (≈ 1–2 weeks)

### 3A. Building blocks and composition (review §4–5)
| Item | Cost | Kill rule |
|---|---|---|
| Turn crystals into ~10 typed building blocks (inputs/outputs, pre/postconditions, own check) | C medium | – |
| Composition benchmark: 20 tasks of familiar blocks in unfamiliar combinations, rising depth, one cross-domain set; compared with plain Qwen and current Atlas | ~3 L, C medium | Block graphs solve no more than plain Qwen → composition dropped |
| Small library-learning trial: find repeated step patterns across all saved runs, keep those that shorten descriptions (MDL), test on held-out tasks | C medium | Learned routines solve 0 held-out tasks |

### 3B. Make Qwen smarter: add-on skill modules (expert proposal §6)
| Item | Cost | Kill rule |
|---|---|---|
| Training data: ~1,000–3,000 **synthetic** practice tasks of the owner's kinds (never sealed exams), with answers checked by code | C medium, ~1 L | – |
| Train **one** "keep every fact" adapter (LoRA) for Qwen3-4B on Kaggle | ~4–6 K | – |
| Test on dev sets, then a sealed set, loaded per request in llama.cpp on the laptop | ~3 L | < +3 strict passes over the same model without it → stop |
| If it works: a second adapter ("careful code"), then per-task adapter choice by the planner | ~6 K | Adapters interfere (one lowers the other's score) |

## Phase 4: model independence screen (≈ 3 days, needs owner OK for each download > 1 GB)
| Candidate | Why | Kill rule |
|---|---|---|
| BitNet b1.58 2B (ternary) | ~2.5× fewer bytes per word → potentially much faster on this memory-bound laptop | < 1.5× speed at equal quality vs Qwen3-4B |
| Phi-4-mini 3.8B, Gemma 3 4B, Llama 3.2 3B | Same size class, different training | No better than Qwen3-4B on the same tasks |
| Qwen2.5-Coder 3B/7B (code only) | Specialist for coding tasks | No better on code tasks |
Metric: verified tasks per hour, per GB of memory, at equal settings.

## Phase 5: final proof (~20–24 Dec)
| Item | What |
|---|---|
| Fresh-D | Brand-new sealed exam by an independent author, incl. a composition section |
| Owner's 10 real tasks | You judge each result; we measure your correction time |
| Metrics | Strict accuracy, cross-domain and composition scores, verified tasks per hour, AI words per verified task (retries counted), peak memory, energy estimate, precision of "Verified", coverage vs risk |

## Phase 6 (optional, Jan–Feb): engine speed research
| Item | Condition to start | Kill rule |
|---|---|---|
| Custom kernel: water-filling bit planes + skip-neurons together | Phase 1c shows task-specific units **and** time allows | < 1.1× writing speed on the laptop |
| MoEfication of Qwen (split into experts + router) | Same as above; needs "ReLUfication" training on Kaggle first | No speed gain with a real kernel, or quality loss on dev sets |
| Interpretability side study (sparse autoencoders on Qwen3-0.6B) | Kaggle hours spare | Kept only if it points to a testable speed or accuracy change |

---

## Amendments accepted 7 Dec (second review)
- **1c replaced:** the overlap check is no longer a stop rule. It becomes a *minimal causal test*: for one capability
  (keeping required facts), compare (i) ablating the top-k candidate units/features, (ii) ablating k random units
  (matched control, several seeds), (iii) amplifying the candidates; measure the change on held-out practice tasks.
  Correlation alone never counts as specialisation.
- **Qwen-Scope (arXiv 2605.11887), checked:** official sparse autoencoders exist for Qwen3-1.7B-Base, Qwen3-8B-Base,
  Qwen3-30B-A3B-Base and Qwen3.5 (2B, 9B, 27B, 35B-A3B). **None for Qwen3-4B or 0.6B, and all are for base models.**
  So: causal experiments run on Qwen3-1.7B-Base (smallest exact match, fits Kaggle easily), and transfer to our
  instruct 8B is tested, not assumed. Side finding: Qwen3.5-2B and 9B exist; added to the Phase 4 model screen.
- **Generalized MoEfication (EMNLP 2024, "Breaking ReLU Barrier"; code on GitHub), checked:** a feasibility study on
  Kaggle (approximation error, share of units kept, routing cost), then a laptop timing estimate from our measured
  bandwidth model. No custom kernel unless both quality and a projected ≥1.2× speed hold.
- **Four expert hypotheses kept separate:** A extracted neural experts · B latent-feature experts (SAE) ·
  C learned adapters (LoRA) · D computational experts (code, maths, the compiler). A failure in one does not count
  against the others.
- **LoRA experiment, five arms:** original model · better prompt · structured facts given · adapter · adapter +
  compiler. Measured: facts kept, strict accuracy, invented facts, regression on unrelated tasks, extra latency,
  verified tasks per hour. Training and hold-out tasks generated independently.
- **Stop rules now state which kind of failure:** this implementation failed · not enough evidence (sample too small) ·
  the hypothesis failed (replicated, adequate sample) · physically infeasible on this laptop (from measured limits).
  Earlier "KILL" verdicts are relabelled accordingly in the logs (most were "this implementation").
- **Small neural experiments** (alternative operators, memory, routing) allowed when cheap and justified.

## What we keep, what we reject, and why

### Kept
| Idea | Source | Why |
|---|---|---|
| Plain-Qwen baseline | Review | The single most important missing measurement: without it we cannot claim Atlas adds intelligence |
| Oracle stage tests | Review | The only clean way to find where errors start; decides the order of everything else |
| Evidence labels, kill rules, paired statistics, separate dev / validation / sealed sets | Review | Our simulator's main prediction was already contradicted by measurement; this prevents fooling ourselves |
| New metrics (verified tasks/hour, AI words per verified task, correction time, "Verified" precision) | Review | Speed alone is not intelligence; retries and checks must be counted |
| Typed plan for the compiler (intermediate representation), DSPy-style tuning | Review | Directly attacks the measured failures (missing facts, form, data) and replaces hand rules that over-fit |
| Typed building blocks + composition benchmark (small) | Review | Tests whether saved skills generalise beyond exact repeats; cheap with existing traces |
| Small library-learning trial (DreamCoder / MDL idea) | Review | Only route to abstractions without hand-written rules; kept small because our corpus is tiny |
| **One add-on skill module (LoRA) for the 4B** | Expert proposal | Feasible today: trainable on free Kaggle, loadable per request on the laptop; targets our #1 measured weakness |
| **Overlap check inside Qwen** | Expert proposal | 1 Kaggle hour decides whether "experts inside Qwen" is even possible |
| Ceiling check with a 14B on Kaggle | Ours, prompted by the review | Separates "model too small" from "pipeline wrong" |
| Model screen incl. ternary BitNet | Review §9 | Model choice by measured capability per byte, not loyalty to Qwen |

### Parked (kept for later, with a condition)
| Idea | Why parked |
|---|---|
| MoEfication / splitting Qwen into experts for speed | Our own skip-neurons test kept quality but gave 0.98–1.15× speed: the selection cost eats the saving, llama.cpp has no kernel for it, and Qwen3's unit type is rarely fully "off" (needs extra training to split cleanly). Revisit only with custom kernel work and a positive overlap check |
| Custom bit-planes kernel | Passed quality test, but weeks of engine work for an estimated gain |
| Many adapters + per-word mixing (X-LoRA style) | llama.cpp supports per-request adapters, not per-word gating; start with one adapter and prove it first |
| Interpretability / sparse autoencoders | Real science, but produces understanding, not short-term accuracy or speed; small side study only |

### Rejected
| Idea | Why |
|---|---|
| Distributed / multi-device intelligence | Owner decision: one laptop only |
| Training new architectures or ternary models from scratch | Far beyond $0 and free-GPU limits at useful size; we test existing open models instead |
| "Hundreds of experts", "meta-intelligence experts" | No training data, no evidence that they compose; would be built on hope |
| Expecting frontier-level capability from adapters | No evidence; claims must follow measurements |
| More hand-written task rules | Measured over-fitting: Daily-10 15/15 vs sealed 1/12 |
| Simulator numbers as findings | Its main accuracy prediction failed (+12 predicted, 0 measured) |
| Full 12-part write-up for every claim | Short form kept; Claude time goes to experiments, as the review itself asks |
| More paper collecting | 1,155 papers yielded ~8 experiments; the library is a lookup tool now |

---

## Amendments 7 Dec (third review: "Unified speed and intelligence")

### Taken into the plan
| Idea | How it enters | Kill / verdict rule |
|---|---|---|
| **Four-arm control** (baseline · speed only · intelligence only · both) | Every Phase 1–5 comparison reports all four arms on the same tasks, so we see whether gains add up, overlap or fight | – (method) |
| **"Computational economy"** framing | Compiler v2 (Phase 2) gets a cost table per worker (code, 0.6B, 4B, 8B, check) from the times we already log; each step goes to the cheapest worker whose measured success rate is high enough; escalate only when the expected gain is worth the cost | If the cost-based router is no better than the fixed ladder on dev sets → keep the ladder |
| **Physical ceiling table** (question 3) | One page: for each device, bytes per word, measured vs theoretical words/s. Already known [M]: CPU writing is at its RAM limit (8B ≈ 4.3 of ~4.4 max). **New [D]: the WX3200 writes the 4B at 8.7 words/s, but its memory (96 GB/s, 2.5 GB file) would allow ~38: it runs at ~23% of its memory limit**, and far below its arithmetic limit too. So the card is held back by its driver (no fp16 / int-dot) and the kernels, not by physics | – |
| **GPU format sweep (new, cheapest speed experiment)** | Re-pack the 4B we already have into Q4_0 / IQ4_NL with llama-quantize (no download; speed test only, quality not judged from it) and llama-bench each on the card; also try Vulkan shader options. ~1 L, C low | < 1.15× writing speed → the format is not the bottleneck; record and stop |
| **Case library ("good past answers")** | Owner's idea of 6 Dec, matches review §6: approved or checker-passed answers stored on SSD; the 2–3 most similar shown as examples to the writer. Dev sets only | < +1 strict pass per 12 dev tasks, or any rise in invented facts → off |
| **Crystallization as learning** | Phase 3A library-learning trial gets a second measure: does a learned routine solve an *unfamiliar* combination (composition set)? | As in 3A |
| **Prior-work check before any novelty claim** | Every "new" mechanism gets a 1-paragraph prior-work note from the library before it is called new | – (method) |

### Parked
| Idea | Why |
|---|---|
| Architecture A (rebuild Qwen as experts) | Waits for the Kaggle MoE smoke test and the causal test; no rebuild before both are positive |
| Lossless re-compression of the 4-bit weights for speed (question 5) | [D] 4-bit weights are already close to their entropy (little left to squeeze: estimated 5–15%), and unpacking costs CPU time that the memory-bound CPU would have to pay per word. Revisit only if a measured entropy of our file shows > 20% slack |
| Own inference engine outside llama.cpp (question 12) | Weeks of work; only if the format sweep shows the card's kernels are the bottleneck *and* a small hand kernel test beats them by ≥ 1.5× |
| AMD driver update (could add int-dot to the card) | System-wide install: needs the owner's explicit OK; would be the cheapest possible speed test if allowed |

### Rejected
| Idea | Why |
|---|---|
| Surveying all eleven maths fields at once | Generates reading, not measurements; each field enters only through a concrete experiment with a kill rule |
| "Hardware virtualization", "anticipatory processing" as goals in themselves | No measured bottleneck they address; SSD prefetch is already covered by the cache (load-before-needed is a one-line addition once timing shows load waits) |
| "More verified intelligence than conventional architectures" as the stated objective | Not testable as written. Replaced by: verified tasks per hour and strict accuracy on a sealed exam, Atlas vs plain Qwen of the same size on the same laptop |
