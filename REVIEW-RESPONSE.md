# Atlas: technical response to the independent research review (6 Dec 2026)

Prepared by the Atlas engineering side (Claude). Every statement carries an evidence label:

| Label | Meaning |
|---|---|
| **[M]** | Measured on this laptop or on Kaggle/Colab, raw data in the repository |
| **[D]** | Derived from measurements by arithmetic or a fitted model |
| **[S]** | Simulator output (lab/sim/atlas_lab.py): an estimate built on guessed ranges, **not** a finding |
| **[H]** | Hypothesis, not yet tested |

Hardware for all [M] results: HP ZBook 15u G6, Intel i7-8565U (4C/8T, 15 W), 16 GB DDR4-2400 (~20 GB/s
effective), AMD Radeon Pro WX3200 4 GB (Vulkan), NVMe SSD. Engine llama.cpp b12977. Models: Qwen3-0.6B Q8_0,
Qwen3-4B Q4_K_M, Qwen3-8B Q4_K_M, Qwen2.5-Coder-1.5B (speed tests only).

---

## Summary of our position

We accept the central criticism. Our quality work so far has been engineering against our own benchmarks, and it has
not shown that Atlas adds intelligence beyond the model it wraps. Three claims in our earlier reports were stronger than the
evidence:

1. **"Model capability is not the bottleneck"**: based on one 12-task paired comparison. Insufficient (Q1).
2. **No standalone-model baseline exists** on any unseen exam, so Atlas's added value is unmeasured (Q2).
3. **Error origins** were read from logs, never isolated by controlled intervention (Q3).

What we stand behind: the speed and reuse measurements (saved context, crystals, hardware characterisation), the
strict sealed benchmarks, and the honesty layer's measured effect on false confidence.

---

## Q1. What evidence establishes that model capability is not the primary bottleneck?

**Answer: none that is sufficient. We withdraw the claim; it is downgraded to a hypothesis.**

The evidence we used:

| Evidence | Result | Weakness |
|---|---|---|
| Fresh-B sealed exam, frozen Atlas v0.7, 4B vs 8B **[M]** | 1/12 vs 2/12 strict; 30 vs 61 min | n = 12; one run each; a 1-task difference is noise (95% interval for 2/12 ≈ 2–48%) |
| Fresh-12 subset, 4B vs 8B **[M]** | 1/7 vs 2/7 | n = 7, subset of a development set |
| Best-of-4 vs best-of-1 on 8 failed Daily-10 tasks (8B) **[M]** | 3/8 vs 3/8, same failures recur | Shows failures are systematic at temperature 0; does not separate "model can't" from "pipeline doesn't let it" |
| Failure inspection: 9 of 11 Fresh-12 failures traced to Atlas wiring (files not read, loops, small model taking whole tasks) **[M]** (manual log reading) | Fixing wiring raised Fresh-12 1/12 → 5/12 | That gain did **not** transfer to the sealed Fresh-B (1/12) |

What the evidence actually supports: on these tasks, doubling the model (4B → 8B) inside the *same* pipeline gave
little measurable gain. It does not show that a stronger model (e.g. a 14B–32B class, or a frontier model) would not
solve them. Both hypotheses remain open:

- **H-model:** the 4B/8B lack the capability (reading 5–10 files, keeping every required fact, edge-case code).
- **H-pipeline:** the capability exists but Atlas feeds the model the wrong context, wrong plan or too little room.

**Decisive experiments (planned, see Q9 and Deliverable 5):** (a) standalone-model baseline (Q2); (b) oracle
interventions: if giving the model the correct facts/plan lifts strict accuracy substantially, H-pipeline; if
accuracy stays low even with perfect inputs, H-model; (c) a ceiling check: the same tasks with a much stronger model
on a free Kaggle GPU (e.g. Qwen 14B/32B) under the same pipeline.

## Q2. How does standalone Qwen 4B and 8B perform against Atlas on identical unseen tasks?

**Answer: unknown. This comparison has never been run. It is the most important missing measurement.**

What exists **[M]**:

| Exam (sealed) | Atlas + 4B | Atlas + 8B | Standalone 4B | Standalone 8B |
|---|---|---|---|---|
| Fresh-B (12) | 1/12 | 2/12 | not run | not run |
| Fresh-C (36), Atlas v0.8 | 0/36 strict, 59% of checks | not run | not run | not run |
| Fresh-C, Atlas v0.8 + honesty layer | 0/36 strict, 54% of checks | not run | not run | not run |

Planned experiment (Deliverable 8): the 36 Fresh-C tasks, each given to the bare model as one prompt
containing the request plus all task files (truncated to the same context budget), output parsed into the requested
files, scored by the same sealed checkers. Two variants: "bare" (no instructions beyond the request) and "careful"
(a generic instruction to include every required fact and follow the format). Same quantisation, same temperature,
same hardware. Paired comparison per task, McNemar test on strict pass, Wilcoxon on partial scores. Cost: ~2–4 h
laptop time, 0 Claude tokens. **It is queued to run after the currently running exams.**

A real possibility we must report if it occurs: standalone Qwen may equal or beat Atlas on content tasks, because
Atlas's planner can drop files or facts that a single long prompt would keep.

## Q3. At which stage of the computational pipeline do most errors originate?

**Answer: we know the *symptoms* (measured); we do not yet know the *stage* (never isolated).**

Symptom distribution **[M]**, from the strict checkers' failure messages:

| Failure symptom | Earlier unseen runs (24 runs, 4B, Fresh-12 + Fresh-B; hand-classified) | Fresh-C, 36 tasks, v0.8 (keyword-classified, approximate) |
|---|---|---|
| Required fact/name/figure missing | 9 tasks (most common) | 22 tasks affected; 106 failed checks |
| Code fails hidden cases / does not run | 6 | 11 tasks; 102 failed checks |
| Wrong form (length, count, shape) | 4 | 5 tasks; 11 checks |
| Invented figures | 3 | 15 tasks; 17 checks |
| Wrong rows / totals | 2 | 5 tasks; 47 checks |
| Unclassified by keywords | – | 24 tasks; 89 checks |

Caveats: the Fresh-C classification is by keywords, so ~25% of messages are unclassified; one task usually fails
several ways. Symptoms are not stages: "missing fact" can come from file selection (information extraction), context
truncation (context construction), the writer omitting it (reasoning/generation) or the repair step (repair).

Stage attribution so far is circumstantial **[M, manual]**: Fresh-12 failures were mostly wiring (file selection,
loops), fixed in v0.5–v0.7; residual Fresh-B failures were mostly the writer omitting facts that *were* in its context,
and code logic errors. This points at generation/reasoning plus weak verification, but it is not controlled
evidence. The oracle experiment (Deliverable 5) is designed to answer Q3 properly.

## Q4. Can crystals be dynamically composed to solve genuinely unfamiliar problems?

**Answer: not today. Current crystals are fixed recipes, not composable primitives.**

What crystals are **[M]**: a successful task trace saved with its request values turned into blanks. Full crystals
replay with no AI (T5a/T5b: ~32 s → 6 ms, output identical letter for letter); half-crystals replay the reading steps
and ask the AI to write again. They match only requests of the *same shape* (same verbs, blanks in the same places).
Measured coverage on benchmark runs: v0 saved 0/12; v1 saves 2/12 full, 7/12 with the half-crystal hook.

There are no typed inputs/outputs, pre/postconditions or dependency graph, and no mechanism to chain two crystals.
So composition is **untested [H]**. Our expectation, stated as a falsifiable hypothesis: with typed primitives,
composition will work for *pipeline-shaped* tasks (read → extract → compute → format) and fail where the hard part is
open-ended writing or reasoning. Experiment: Deliverable 6.

## Q5. Can Atlas discover new reusable computational abstractions without human-authored task-specific rules?

**Answer: no evidence yet. Today every abstraction in Atlas was written by us (contracts, recipes, checks).**

The honest record: Daily-10 rose from 7/15 to 15/15 through rules we wrote; on unseen tasks the same version scored
1/12. That is direct evidence that **human-authored rules over-fit [M]**.

The only automatic abstraction is crystal parameterisation (replacing request values with blanks). It generalises
over *values*, not *structure*. Library learning in the DreamCoder sense (finding shared sub-programs across solved
tasks, compressing them by Minimum Description Length, re-using them on new tasks) has not been attempted.
A realistic small test: collect all successful traces (currently ~40–60 across benchmarks), extract recurring step
sub-sequences, keep those that shorten total description length, and measure whether they solve held-out tasks with
fewer AI calls. The constraint: our corpus is tiny, and DreamCoder-style learning normally needs hundreds to
thousands of solved tasks. A null result at this scale would be weak evidence against the direction.

## Q6. How much neural computation can be eliminated without reducing independently verified intelligence?

**Answer: measured only for repeats and known task types; on unseen tasks, 0% so far.**

| Setting | Share of tasks done with no AI | Quality effect | Label |
|---|---|---|---|
| Prototype live run (8 tasks with repeats) | 37.5% | 8/8 correct | [M] |
| Daily-10 v0.7f (known task types, repeats included) | 16.7% | crystal replays byte-identical to the AI's verified output | [M] |
| Fresh-B / Fresh-C (unseen) | 0% | – | [M] |
| Exact repeats (crystal replay) | 100% of that task | identical output, ~5,000× faster | [M] |
| Compiler v1 (code writes fixed parts) | ~4–5× fewer AI-written words per text task | unknown until its exam finishes | [D from design] / exam running |
| Data-by-code ("rows") | AI only chooses; arithmetic by code | exam running | [H] |

At the weight level **[M]**: skipping ~48% of feed-forward neurons via a 2-bit preview cost KL 0.090 vs the 4-bit
file's own 0.099 (quality held), but gave no wall-clock gain on this CPU (0.98–1.15×), because the preview costs as
much as it saves. Water-filling bit planes kept quality with 1.1 fewer bits/weight than plain rounding (vs llama.cpp's
K-quants: untested).

The right metric, adopted from the review: **neural tokens per verified task**, counting failed attempts and repairs.
We will report it for every run from now on.

## Q7. Can alternative models or architectures outperform Qwen under equivalent constraints?

**Answer: not tested. Only Qwen variants were measured.**

Models measured so far are all Qwen (2.5-Coder 1.5B for speed only; Qwen3 0.6B / 4B / 8B). Measured constraint facts
that any alternative must respect **[M]**: writing speed ≈ effective memory bandwidth / bytes read per token
(~20 GB/s RAM, card ~3.6 GB usable); lattice/codebook formats decode too slowly on this CPU; a 4B Q4 model fits fully on
the card and writes ~8.7 tok/s.

Candidates worth a paired test under equal memory/time **[H]**: Microsoft BitNet b1.58 2B (ternary weights:
fewer bytes per token, cheap additions), Phi-4-mini (3.8B), Gemma 3 4B, Llama 3.2 3B, and a code specialist
(Qwen2.5-Coder-3B/7B) for coding tasks only. Each is an official download, most 2–3 GB (owner approval required for
>1 GB). Protocol: same Fresh-C tasks, same Atlas version and the standalone baseline, metric = strict accuracy and
verified tasks per hour per GB. Note: Fresh-C is consumed once per model, so a fresh sealed test set is needed for the
final choice.

## Q8. Which conclusions are measured, derived, simulated or hypothesised?

| Conclusion | Label |
|---|---|
| VS Code + Ollama slowness: hidden thinking + slow writing + re-reading | [M] (server logs) |
| CPU writing capped by RAM bandwidth (~20 GB/s → 8B ≤ ~4.4 tok/s) | [M] + [D] |
| Saved context ~30× faster on known context (119 s → 12 s) | [M] |
| 4B on card ≈ 2× 8B speed | [M] |
| Drafting gives only +10–30% on this CPU | [M] |
| Lattice/codebook formats slower on this CPU | [M] (one model, llama.cpp kernels) |
| Pulse, short-list, memory-compression g, preview f2: fail | [M] (Colab/Kaggle, one configuration each) |
| Skip-neurons quality OK; no laptop speed gain | [M] |
| Water-filling bit planes: −1.1 bits/weight at equal quality vs plain rounding | [M] (Kaggle); vs K-quants untested |
| Crystals replay 32 s → 6 ms, identical output | [M] |
| Human rules over-fit (Daily-10 15/15 vs Fresh-B 1/12) | [M] |
| Honesty layer cuts false "OK" 34 → 8 of 36 with 0 wrongly flagged | [M] |
| Honesty layer does not improve strict accuracy (0 → 0) and lowers partial (59% → 54%) | [M] |
| "Model is not the main bottleneck" | **[H]** (withdrawn as a conclusion) |
| Main error stage is generation/verification | **[H]** |
| Compiler +12 pts, fact ledger +12 pts, best pair ledger + 8B backup, ~58–74% achievable | **[S]**. The fact-ledger prediction (+12) was **contradicted** by measurement (+0 strict) |
| Compiler v1 cuts AI words 4–5× | [D] from design; exam running |
| 15–20 tok/s single-stream impossible for 8B-class on this RAM | [D] (bandwidth arithmetic) |

The simulator's first real check failed: it predicted the fact ledger as the single best accuracy gain, and measurement
showed none. Its accuracy predictions are hereby treated as unreliable until recalibrated on Fresh-C data.

## Q9. What experimental evidence would falsify the current architectural assumptions?

| Assumption | Falsified if |
|---|---|
| A1. Atlas adds capability beyond the bare model | Standalone Qwen (same model, same files) scores ≥ Atlas on Fresh-C strict/partial (paired test, p < 0.05 or partial score difference ≤ 2 points) |
| A2. The pipeline, not the model, limits accuracy | With oracle facts **and** oracle plan, strict accuracy stays < 30% → the model is the limit |
| A3. Verification + repair can convert detection into correct answers | Tasks flagged "not verified" are fixed by repair in < 20% of cases (today: ~0%, so A3 currently looks false for the 4B) |
| A4. Letting code do exact parts (compiler, rows) improves accuracy | Compiler/rows exams show no strict gain and no partial gain ≥ 5 points over v0.8 |
| A5. A bigger brain is not worth it | 8B (or a Kaggle-hosted 14B) inside the same pipeline gains ≥ 4/36 strict over the 4B |
| A6. Crystals/primitives generalise by composition | On the composition benchmark, primitive graphs solve no more unfamiliar combinations than direct inference |
| A7. Saved context is the main speed lever for real work | On your real tasks, < 30% of AI reading time hits saved context |
| A8. The honesty label is trustworthy | Precision of "Verified" < 90% on a new sealed set (today: 0 of 8 "OK" answers were strictly right, so "OK" is not yet a guarantee; only "not verified" is reliable) |

## Q10. Of the 1,155 papers, which produced executable hypotheses and measurable results?

**Answer: about 8 ideas became executable experiments, almost all from papers we already knew before collecting the
library. The library itself (collected 6 Dec) has not yet produced a tested hypothesis.**

| Paper / idea | Our experiment | Result [M] |
|---|---|---|
| Speculative decoding (Leviathan et al.; Chen et al.) | Qwen3-0.6B drafter for 8B | +10–21% |
| Prompt-lookup / copy decoding | Copy unchanged lines in code edits | +30% on edits |
| Medusa / EAGLE (draft heads) → our "pulse" variant | Colab experiment (a) | KILL: 0.69× speed |
| Deja Vu / PowerInfer (contextual sparsity) | Skip-neurons (f), cheaper previews (f2) | Quality PASS / speed none on laptop; f2 KILL |
| QuIP#, AQLM (lattice / codebook quantisation) | IQ3_XXS speed test | KILL on this CPU (44% slower) |
| KV-cache compression (e.g. low-rank KV) | Kaggle g | KILL (24–46× error) |
| Mixed-precision / bit allocation (HAWQ-style) | Weights Lab round 1; water-filling planes (b) | Modest gain; b PASS vs plain rounding |
| Self-consistency / best-of-N; CodeT | Best-of-4 tournament | No gain, +47% time |
| LLMLingua (prompt compression) | Simulator only | [S] |
| DSPy, LLMCompiler, PAL | Compiler v1 design | Exam running |
| Reflexion | "lessons" flag | Exam running |

Each listed result has raw logs in bench/, kaggle/LOG.md or design/. The review is correct that collecting papers is
not research; the library is now a lookup tool, not a deliverable.

---

## Status of the review's immediate deliverables

| # | Deliverable | Status |
|---|---|---|
| 1 | Technical response | This document |
| 2 | Final results of running experiments | Step 1 complete (above). Step 2 exam running; Step 3 and Compiler v1 queued automatically (~9 h, 0 Claude tokens). All outputs, logs and configurations are kept in bench/ and committed after the runs. Fresh-C will not be used for tuning |
| 3 | Failure-stage analysis | Symptom-level done (Q3). Stage-level requires Deliverable 5 |
| 4 | Prioritised competing hypotheses | H-pipeline vs H-model (Q1); generation vs information (Q3); see the order below |
| 5 | Oracle intervention experiment | Design: on the 24 *already-burned* tasks (Fresh-12 + Fresh-B), never Fresh-C. Inject correct intermediates one stage at a time: (i) correct input files, (ii) correct required-facts list, (iii) correct plan/outline, (iv) correct computed figures, (v) perfect verifier (strict checker feedback to repair). Measure strict/partial gain per stage. Oracle results are diagnostic only |
| 6 | Compositional experiment with crystals | Requires typed primitives first (~10 primitives from existing traces), then a 20-task benchmark of familiar primitives in unfamiliar combinations, with rising composition depth; compared with bare model and current Atlas |
| 7 | Next compiler proposal | Deferred until 2 and 5 are in: the oracle result decides which stages the compiler must own |
| 8 | Atlas vs standalone experiment | Designed (Q2); queued after the running exams |
| 9 | Mathematical/architectural directions | Below |

**Order (most information per unit of compute first):**
1. Standalone baseline on Fresh-C (answers A1, Q2): ~3 h laptop, 0 Claude.
2. Oracle interventions on burned tasks (answers A2, Q3): ~4 h laptop, small Claude cost for preparing oracle inputs.
3. Recalibrate the simulator on all Fresh-C runs; publish measured vs predicted.
4. Typed primitives + composition benchmark (Q4–Q5).
5. Model-independence screen (Q7), subject to owner approval of downloads.

## Directions worth further investigation (with kill criteria)

| Direction | Expected advantage | Assumption | Kill criterion |
|---|---|---|---|
| Ternary weights (BitNet b1.58) | ~2.5× fewer bytes/token than Q4 → faster writing on a bandwidth-bound CPU | Kernels on AVX2 are efficient (bitnet.cpp) | < 1.5× tokens/s vs Qwen3-4B Q4 at equal quality on Fresh-C |
| Typed intermediate representation for tasks | Fewer ambiguity errors; exact parts by code | Most failures are pipeline, not model (A2) | Oracle shows model-limited, or compiler shows no gain |
| Constrained decoding (grammars) for typed slots | Zero format errors in dates/prices/JSON | – | Form errors already near zero |
| Water-filling planes + skip-neurons in one custom kernel | ~1.2–1.5× writing speed **[S]** | One preview pays for both | Kernel prototype < 1.1× on the laptop |
| Sleep-time reading / precomputed facts | Lower latency on owner's files | Owner's work re-uses files | < 30% hit rate on real tasks |
| Library learning (MDL over traces) | Reusable abstractions without human rules | Enough traces | Learned procedures solve 0 held-out tasks |
| Specialist small models (code-only, extraction-only) | Better capability per byte | Specialists beat generalists at equal size | No gain over Qwen3-4B on their own task type |

Rejected or deferred, with reasons: distributed/multi-device inference (owner decision: one laptop only);
training new architectures from scratch (beyond $0 and free GPU limits; we can test existing open models, not train
new ones at useful scale); a full 12-part write-up for every claim (kept to a short form, because Claude time is
budgeted for experiments rather than paperwork, as the review also asks).
