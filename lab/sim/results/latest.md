# Atlas Lab: simulation results

Made by `python lab/sim/atlas_lab.py` in 96 s, 319506 combinations tried, 2000 uncertainty draws. No AI and no Claude were used to run it.

## In plain words

- Today (4B, nothing new): **25% right** on the 24 logged unseen tasks, **75% wrong but reported OK**, 2.0 min per task.
- Best combination found within a modest build effort is listed first below. Its likely range of right answers is 58% to 74% (middle 66%).
- These are estimates built on our real failure logs plus ranges for each technique. The ranking is useful; the exact numbers need a real test on a NEW sealed exam.

## Check: does the simulator reproduce what we measured?

| | measured | simulator |
|---|---|---|
| 4B right answers (Fresh-12 + Fresh-B, frozen v0.7) | 25% | 25% |
| 4B minutes per task | 2.1 | 2.0 |
| 8B gain over the 4B, same tasks | +8 pts (Fresh-B 2/12 vs 1/12) | +3 pts |
| 8B minutes per task (Fresh-B) | 5.1 | 4.4 |

Speed fitted from 68 + 57 logged AI steps: 4B reads 41 and writes 7.2 words/s; 8B reads 15 and writes 3.5 words/s (step-time error 9% / 10%).

Why the 18 failed tasks failed (a task can have several kinds):

- missing: 9 tasks (a required fact/name/figure/sign-off is missing)
- invented: 3 tasks (a number not in the sources)
- form: 4 tasks (wrong length / count / shape)
- code: 6 tasks (code fails hidden test cases)
- data: 2 tasks (wrong rows or totals in a data task)

## Best combinations (with uncertainty: 10% / middle / 90%)

| # | brain | techniques | right answers | wrong but 'OK' | min/task | build days |
|---|---|---|---|---|---|---|
| 1 | 4b | agree_check, certificate, code_select, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, pgo_routing, records_by_code, skeleton, typed_steps | 58% / **66%** / 74% | 10% / 15% / 21% | 2.8 / 3.5 / 4.2 | 10 |
| 2 | 4b | agree_check, certificate, code_select, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, prompt_compile, records_by_code, typed_steps | 57% / **65%** / 73% | 10% / 14% / 20% | 3.1 / 3.7 / 4.4 | 10 |
| 3 | 4b | agree_check, certificate, code_select, copy_decode, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, pgo_routing, records_by_code, typed_steps | 56% / **65%** / 73% | 10% / 14% / 20% | 2.8 / 3.3 / 4.0 | 10 |
| 4 | 4b | agree_check, certificate, code_select, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, pgo_routing, records_by_code, typed_steps | 56% / **65%** / 73% | 10% / 14% / 20% | 3.1 / 3.7 / 4.4 | 9 |
| 5 | 4b | agree_check, certificate, code_select, drafting, escalate_8b, fact_ledger, owner_10s_fix, pgo_routing, prompt_compile, records_by_code, typed_steps | 56% / **64%** / 72% | 10% / 14% / 20% | 3.1 / 3.7 / 4.4 | 10 |
| 6 | 4b | agree_check, certificate, code_select, drafting, escalate_8b, fact_ledger, lessons, overnight_study, owner_10s_fix, records_by_code, typed_steps | 55% / **64%** / 72% | 10% / 14% / 20% | 2.9 / 3.6 / 4.2 | 10 |
| 7 | 4b | agree_check, certificate, code_select, copy_decode, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, records_by_code, skeleton, typed_steps | 57% / **65%** / 73% | 10% / 15% / 21% | 2.6 / 3.1 / 3.8 | 10 |
| 8 | 4b | agree_check, certificate, code_select, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, records_by_code, skeleton, typed_steps | 57% / **65%** / 73% | 10% / 15% / 21% | 2.9 / 3.5 / 4.2 | 9 |
| 9 | 4b | agree_check, certificate, code_select, copy_decode, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, plan_cache, records_by_code, typed_steps | 55% / **63%** / 71% | 9% / 14% / 20% | 2.6 / 3.1 / 3.7 | 10 |

## What each technique adds on its own (added to today's 4B)

| technique | right answers | wrong but 'OK' | min/task (new tasks) | min/task (real week) | build days | evidence | what it is |
|---|---|---|---|---|---|---|---|
| compiler | +12 pts | 63% | 1.4 | 1.2 | 6 | paper (LLMCompiler, DSPy, PAL) + guess | Intelligence Compiler: request -> plan of steps labelled CODE / FILL / THINK; AI only fills blanks and thinks. |
| fact_ledger | +12 pts | 49% | 2.6 | 2.2 | 1 | guess (review's #1 fix) + paper (T1 tool-verification, owner list) | Code lists every required fact before writing and ticks them off after. |
| blocks | +11 pts | 64% | 2.0 | 1.7 | 4 | paper (Voyager) | Lego blocks: every task is a new combination of small, tested building blocks. |
| records_by_code | +6 pts | 69% | 2.0 | 1.7 | 1 | guess | Data tasks: the AI picks the rows, code builds the table and the sums. |
| typed_steps | +5 pts | 59% | 2.3 | 1.9 | 1 | guess | Type checking: every step's output (date, price, names, table) is checked by code before use. |
| prompt_compile | +5 pts | 70% | 2.0 | 1.7 | 2 | paper (DSPy) | Auto-tune instructions and examples on many tasks at once (no rule-by-rule over-fit). |
| lessons | +5 pts | 70% | 2.0 | 1.7 | 1 | paper (Reflexion) | Learn from fixes: each correction is saved as a lesson and shown next time. |
| agree_check | +4 pts | 59% | 2.7 | 2.2 | 1 | paper (self-consistency, semantic entropy) | Write twice and compare; disagreement means 'unsure'. |
| skeleton | +3 pts | 72% | 1.9 | 1.6 | 1 | paper | Fill-in skeletons: fixed parts (greeting, sign-off, structure) written by code, AI fills the blanks. |
| code_select | +3 pts | 69% | 2.6 | 2.2 | 1 | measured (best-of-4: no gain alone, +47% time) + paper (CodeT) | Code: several solutions + tests; keep the one the tests agree on. |
| pgo_routing | +3 pts | 72% | 2.0 | 1.7 | 1 | paper (RouteLLM, AgentRouter) + guess | Profile-guided routing: step types that often fail go to the stronger brain automatically. |
| retrieval_pick | +3 pts | 72% | 2.1 | 1.7 | 1 | paper | Find the right file by searching for the facts the task needs (RAG), not by a 60-word guess. |
| prompt_compress | +2 pts | 73% | 1.9 | 1.5 | 1 | paper (LLMLingua; owner list) | Shrink long inputs to their important lines instead of cutting files at 3,000 characters (review cause #3). |
| overnight_study | +2 pts | 73% | 1.9 | 1.6 | 2 | paper (Sleep-time compute, owner list) + guess | While idle: pre-read files, re-practise failed tasks, keep the lessons. |
| context_slice | +1 pts | 74% | 1.8 | 1.5 | 1 | paper (RAG, LLMLingua) + guess | Dead-code elimination for context: each step sees only the lines it needs. |
| precompute_facts | +1 pts | 74% | 1.9 | 1.5 | 1 | paper (sleep-time compute) + guess | Partial evaluation: facts pulled out of files when saved, not when a task asks. |
| template_crystals | +0 pts | 75% | 2.0 | 1.3 | 2 | measured 17% on Daily-10 (crystals v1); more is a guess | Owner-approved templates: repeat jobs done instantly by code. |
| speculative_actions | +0 pts | 75% | 1.9 | 1.6 | 1 | guess | Prepare the next likely step (open the file) while the AI still writes. |
| skip_neurons | +0 pts | 75% | 2.0 | 1.7 | 3 | MEASURED (Colab f quality PASS, laptop 0.99x) | Skip ~48% of knowledge-layer neurons chosen by a cheap preview. |
| pulse | +0 pts | 75% | 2.7 | 2.2 | 4 | MEASURED (Colab a) | Big brain steers the small brain every few words (pulse decoding). |
| planes_kernel | +0 pts | 75% | 1.8 | 1.5 | 15 | MEASURED quality (Kaggle b PASS: -1.11 bit/weight vs plain rounding); speed guess | Water-filling bit planes with a custom kernel: same quality from fewer bits (needs weeks of kernel work). |
| plan_cache | +0 pts | 75% | 1.8 | 1.4 | 1 | guess (crystals v1 measured for exact repeats) | JIT plan cache: a similar task reuses the compiled plan; AI only for the new blanks. |
| parallel_steps | +0 pts | 75% | 1.8 | 1.5 | 1 | paper (LLMCompiler 3.7x on cloud APIs; small on one laptop) | Independent steps and tool calls run at the same time. |
| lattice | +0 pts | 75% | 2.6 | 2.2 | 3 | MEASURED | Lattice-coded 2-3 bit weights: smaller file, slower unpacking on this CPU. |
| file_cache | +0 pts | 75% | 1.8 | 1.5 | 2 | measured 30x on known context; share of reuse guessed | Saved reading per file: never re-read a known file. |
| escalate_8b | +0 pts | 75% | 2.0 | 1.7 | 1 | paper (FrugalGPT) + measured 8B | If a check fails after the 4B's repair, the 8B tries once. |
| eagle | +0 pts | 75% | 1.7 | 1.4 | 5 | paper (2-3x on GPUs); unknown on this laptop | Guess-heads on the brain itself (EAGLE/Medusa) write several words per step. |
| drafting | +0 pts | 75% | 1.8 | 1.5 | 0 | MEASURED | Small brain drafts, big brain checks several words at once (speculative decoding). |
| copy_decode | +0 pts | 75% | 1.8 | 1.5 | 1 | measured small test + paper | Copy words that already exist in the input instead of writing them (edits, repairs). |
| certificate | +0 pts | 75% | 2.0 | 1.7 | 1 | paper (conformal) + guess | Say 'verified' only when the checks really passed; otherwise list what is not verified. |
| answer_ahead | +0 pts | 75% | 2.0 | 1.5 | 2 | paper (sleep-time compute) + guess | Overnight: pre-write replies to waiting messages and likely next tasks; ready before you ask. |

## Best trade-offs by effort, brains we already have (4B / 8B; middle estimates)

| build days up to | brain | techniques | right | wrong but 'OK' | min/task | min/task (week) |
|---|---|---|---|---|---|---|
| 2 | 8b | drafting, fact_ledger, records_by_code | 47% | 42% | 5.0 | 4.1 |
| 4 | 4b | code_select, drafting, escalate_8b, fact_ledger, records_by_code | 55% | 32% | 3.4 | 2.8 |
| 6 | 4b | certificate, code_select, drafting, escalate_8b, fact_ledger, owner_10s_fix, records_by_code, typed_steps | 58% | 17% | 3.5 | 2.9 |
| 9 | 4b | agree_check, certificate, code_select, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, records_by_code, skeleton, typed_steps | 65% | 15% | 3.5 | 2.9 |
| 14 | 4b | agree_check, blocks, certificate, code_select, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, pgo_routing, records_by_code, skeleton, typed_steps | 70% | 16% | 3.4 | 2.8 |
| any | 4b | agree_check, blocks, certificate, code_select, context_slice, copy_decode, drafting, eagle, escalate_8b, fact_ledger, file_cache, lessons, noise_floor, overnight_study, owner_10s_fix, parallel_steps, pgo_routing, plan_cache, planes_kernel, precompute_facts, prompt_compile, prompt_compress, records_by_code, retrieval_pick, skeleton, skip_neurons, speculative_actions, typed_steps | 72% | 16% | 1.6 | 1.2 |

## Same, if the 30B mixture-of-experts brain turns out to fit (UNKNOWN)

| build days up to | brain | techniques | right | wrong but 'OK' | min/task | min/task (week) |
|---|---|---|---|---|---|---|
| 2 | 8b | drafting, fact_ledger, records_by_code | 47% | 42% | 5.0 | 4.1 |
| 4 | 4b | code_select, drafting, escalate_8b, fact_ledger, records_by_code | 55% | 32% | 3.4 | 2.8 |
| 6 | moe30b | code_select, fact_ledger, records_by_code, skeleton, typed_steps | 59% | 30% | 5.3 | 4.4 |
| 9 | 4b | agree_check, certificate, code_select, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, records_by_code, skeleton, typed_steps | 65% | 15% | 3.5 | 2.9 |
| 14 | 4b | agree_check, blocks, certificate, code_select, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, pgo_routing, records_by_code, skeleton, typed_steps | 70% | 16% | 3.4 | 2.8 |
| any | 4b | agree_check, blocks, certificate, code_select, context_slice, copy_decode, drafting, eagle, escalate_8b, fact_ledger, file_cache, lessons, noise_floor, overnight_study, owner_10s_fix, parallel_steps, pgo_routing, plan_cache, planes_kernel, precompute_facts, prompt_compile, prompt_compress, records_by_code, retrieval_pick, skeleton, skip_neurons, speculative_actions, typed_steps | 72% | 16% | 1.6 | 1.2 |

Note on moe30b: the 4-bit file is 17.3 GiB: it does not fit beside your apps in 16 GB RAM, so part of it streams from the SSD; MEASURED to run at 5.0 tok/s with 8 layers on the card (2.8 on the processor alone).

## Fastest set-ups that keep the best accuracy (middle estimates)

- >= 90% of the best accuracy: 4b + agree_check, blocks, certificate, code_select, compiler, context_slice, copy_decode, eagle, escalate_8b, fact_ledger, file_cache, lessons, overnight_study, owner_10s_fix, parallel_steps, pgo_routing, plan_cache, planes_kernel, precompute_facts, prompt_compile, prompt_compress, records_by_code, retrieval_pick, skeleton, skip_neurons, speculative_actions, typed_steps -> 71% right, 1.4 min/task, 57 build days
- >= 75% of the best accuracy: 4b + answer_ahead, blocks, compiler, context_slice, eagle, fact_ledger, file_cache, lattice, lessons, overnight_study, planes_kernel, prompt_compile, pulse, skip_neurons -> 54% right, 1.3 min/task, 51 build days

## Which estimate decides the winner (= what to test for real next)

For combination #1, these uncertain numbers move its right-answer score the most:

- overlap (influence 0.25)
- fact_ledger: chance it catches 'missing' failures (influence 0.22)
- 8b brain: chance a caught 'missing' failure gets repaired (influence 0.14)
- lessons: chance it prevents 'code' failures (influence 0.11)
- code_select: chance it prevents 'code' failures (influence 0.10)
- 8b brain: chance a caught 'code' failure gets repaired (influence 0.10)
- records_by_code: chance it prevents 'data' failures (influence 0.09)
- 4b brain: chance a caught 'missing' failure gets repaired (influence 0.09)

## Pairs: which techniques help each other and which cancel out (4B, middle estimates)

Synergy = what the pair does together minus what each does alone. Time factor < 1.00 = together faster than expected.

**Help each other (Lego keepers)**

| pair | extra useful results | time factor | why |
|---|---|---|---|
| planes_kernel + lattice | +0.0 pts | 0.86 | A custom kernel removes most of the lattice unpacking penalty. |
| fact_ledger + escalate_8b | +8.7 pts | 1.16 | different jobs: one catches the mistake, the other fixes it |
| planes_kernel + skip_neurons | +0.0 pts | 0.90 | Skipping neurons inside the same bit-plane kernel: the preview is the first plane, already loaded. |
| compiler + pulse | +0.0 pts | 0.93 | Shorter blanks leave pulse less to steer; still slow. |
| agree_check + drafting | +0.0 pts | 0.94 | The first answer is a free draft for the second: the check costs much less. |
| compiler + file_cache | +0.0 pts | 0.94 | small: they speed up different parts |
| fact_ledger + pulse | +0.0 pts | 0.95 | small: they speed up different parts |
| skeleton + agree_check | +0.8 pts | 0.97 | small: they speed up different parts |
| compiler + context_slice | -0.3 pts | 0.94 | small: they speed up different parts |
| fact_ledger + lattice | +0.0 pts | 0.95 | small: they speed up different parts |
| retrieval_pick + typed_steps | +1.2 pts | 0.99 | small: they speed up different parts |
| code_select + fact_ledger | +0.0 pts | 0.96 | small: they speed up different parts |
| fact_ledger + copy_decode | +0.0 pts | 0.96 | small: they speed up different parts |
| compiler + lattice | +0.0 pts | 0.97 | small: they speed up different parts |
| compiler + precompute_facts | -0.2 pts | 0.96 | small: they speed up different parts |

**Cancel out or hurt each other**

| pair | lost useful results | time factor | why |
|---|---|---|---|
| blocks + compiler | -10.7 pts | 1.00 | The compiler is built from the blocks: counted once. |
| records_by_code + compiler | -5.8 pts | 1.00 | Data rows by code is a compiler step. |
| skeleton + compiler | -3.1 pts | 1.08 | The compiler writes the fixed parts itself. |
| drafting + eagle | +0.0 pts | 1.10 | Two drafters: keep the better one. |
| context_slice + file_cache | +0.0 pts | 1.08 | Less to read leaves less to save. |
| lessons + prompt_compile | -2.2 pts | 1.00 | they catch the same mistakes (overlap) |
| precompute_facts + file_cache | +0.0 pts | 1.07 | Both save the same reading: gains do not multiply. |
| compiler + drafting | +0.0 pts | 1.07 | Drafts are accepted less when only the hard words are left for the AI. |
| blocks + lessons | -2.1 pts | 1.00 | they catch the same mistakes (overlap) |
| blocks + prompt_compile | -2.1 pts | 1.00 | they catch the same mistakes (overlap) |
| prompt_compress + context_slice | -0.6 pts | 1.04 | they catch the same mistakes (overlap) |
| lessons + compiler | -1.8 pts | 1.00 | they catch the same mistakes (overlap) |
| prompt_compile + compiler | -1.8 pts | 1.00 | they catch the same mistakes (overlap) |
| context_slice + precompute_facts | -0.3 pts | 1.04 | they catch the same mistakes (overlap) |
| records_by_code + blocks | -1.6 pts | 1.00 | they catch the same mistakes (overlap) |

## Can a partner rescue the ideas that lost alone? (4B, minutes per task, middle estimates)

| idea that lost | alone | best partner | together | partner alone | verdict |
|---|---|---|---|---|---|
| drafting | 1.84 | agree_check | 2.28 | 2.67 | helps a little alone; no partner makes it better |
| noise_floor | 1.80 | pulse | 2.37 | 2.42 | helps a little alone; no partner makes it better |
| skip_neurons | 2.02 | planes_kernel | 1.61 | 1.80 | RESCUED: worth keeping as a Lego with planes_kernel |
| lattice | 2.62 | planes_kernel | 2.00 | 1.80 | still not worth it |
| pulse | 2.69 | compiler | 1.77 | 1.43 | still not worth it |

## Statistics: how sure is the ranking?

Each of the 2000 draws used random values inside every range AND a random re-draw of the 24 exam tasks (bootstrap).

| # | brain | techniques | useful results* (10/50/90%%) | share of draws where it is the best | RAM GB |
|---|---|---|---|---|---|
| 1 | 4b | agree_check, certificate, code_select, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, pgo_routing, records_by_code, skeleton, typed_steps | 74% / 80% / 86% | 16% | 6.0 |
| 2 | 4b | agree_check, certificate, code_select, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, prompt_compile, records_by_code, typed_steps | 74% / 80% / 86% | 9% | 6.0 |
| 3 | 4b | agree_check, certificate, code_select, copy_decode, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, pgo_routing, records_by_code, typed_steps | 74% / 80% / 86% | 14% | 6.0 |
| 4 | 4b | agree_check, certificate, code_select, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, pgo_routing, records_by_code, typed_steps | 74% / 80% / 86% | 0% | 6.0 |
| 5 | 4b | agree_check, certificate, code_select, drafting, escalate_8b, fact_ledger, owner_10s_fix, pgo_routing, prompt_compile, records_by_code, typed_steps | 74% / 80% / 86% | 2% | 6.0 |
| 6 | 4b | agree_check, certificate, code_select, drafting, escalate_8b, fact_ledger, lessons, overnight_study, owner_10s_fix, records_by_code, typed_steps | 74% / 80% / 86% | 0% | 6.0 |
| 7 | 4b | agree_check, certificate, code_select, copy_decode, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, records_by_code, skeleton, typed_steps | 74% / 80% / 86% | 28% | 6.0 |
| 8 | 4b | agree_check, certificate, code_select, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, records_by_code, skeleton, typed_steps | 74% / 80% / 86% | 0% | 6.0 |
| 9 | 4b | agree_check, certificate, code_select, copy_decode, drafting, escalate_8b, fact_ledger, lessons, owner_10s_fix, plan_cache, records_by_code, typed_steps | 74% / 80% / 86% | 32% | 6.0 |

*useful = right first time, plus tasks Atlas honestly flagged that you fix in ~10 s (only with certificate + owner_10s_fix).
Free RAM assumed 8.1 GB beside your apps; set-ups that do not fit are left out (except the 30B, shown as UNKNOWN).

## Assumptions to keep in mind

- Techniques aimed at the same failures overlap: only 30-80% of a second technique's extra gain is counted (guess).
- Tasks that passed stay passed (no technique is assumed to break a working task).
- Without the honest certificate, a caught-but-unfixed fault is still reported 'OK' half the time (today's mixed behaviour).
- 'Week' numbers assume 17% of real work repeats (measured on Daily-10) plus what templates add.
- Only 24 logged tasks: a coarse ruler. Every real result goes into lab/sim/evidence.json.


# Part 2: real exam data, the 30B mixture-of-experts, and combinations worth a real test

Made in 4 s from log files only (no engine was started); 2000 uncertainty draws.

## Real Fresh-C exam results used (run 1a: 4B arms; run 1b: 30B MoE with the speed features)

Score = hidden checks passed / hidden checks (the new metric; no task passed every check, so the old 'strictly right' score is 0%).

| arm | tasks | checks passed | AI hours |
|---|---|---|---|
| plain | 36 | 52% (469 of 905) | 1.5 h |
| speed | 36 | 59% (536 of 910) | 1.6 h |
| intel | 36 | 48% (426 of 892) | 9.6 h |
| both | 36 | 55% (489 of 891) | 20.0 h |
| moe | 36 | 63% (562 of 893) | 2.8 h |

By category (4B speed vs 30B MoE on the 36 tasks both have):

| category | tasks | 4B speed arm | 30B MoE |
|---|---|---|---|
| channel posts | 3 | 88% | 92% |
| client email | 3 | 66% | 68% |
| code edit | 3 | 9% | 9% |
| coding | 7 | 5% | 28% |
| content | 4 | 72% | 75% |
| crm follow-up | 2 | 63% | 47% |
| crm summary | 1 | 21% | 38% |
| data to JSON | 1 | 70% | 12% |
| data to table | 2 | 46% | 61% |
| document | 3 | 75% | 78% |
| multi-step | 3 | 63% | 72% |
| sales | 4 | 69% | 71% |

- On the 36 matched tasks the 30B MoE passes **63%** of checks, the 4B **59%**: it cuts the failing checks by 10% (10-90% range 3% to 17% when the tasks are re-drawn).
- Quality of the 30B in the technique search above: MEASURED on 36 matched tasks of run 1b (cut in failing checks 3% to 17%, middle 10%).
- The MoE writes 0.98x as many words as the 4B on the same tasks (measured; the predictor uses it).
- Caution: run 1b used the guard-branch self-test (logged tester call, no blind repairs); run 1a did not. Coding AI time is not like for like.

## Hardware model of the 30B MoE (bytes per word, where each byte lives)

Per word the brain reads the attention/shared weights (~0.8 GB) plus the 8 experts it calls (~1.1 GB). Each part comes from the card, from RAM (~21 GB/s) or is paged in from the SSD. The share that misses RAM = (1 - share of the experts that fit in ~12 GB free RAM)^1.2. SSD speed is solved from the measured processor-only run (1.15 GB/s effective paging).

| calibration anchor | measured | model | error |
|---|---|---|---|
| 30B MoE, processor only, writing tok/s | 2.80 | 2.80 | -0% |
| 30B MoE, 8 layers on card, writing tok/s | 5.02 | 5.03 | +0% |
| 4B on card / 8B on processor / 8B 20 layers on card, writing tok/s | 8.7 / 4.23 / 5.18 | used as measured | - |

Writing speed of each expert-calling option (tok/s; 10% / middle / 90% over random values of every guessed number):

| option | label | writing tok/s | experts paged from SSD | layers on card |
|---|---|---|---|---|
| (a) layers on the card (8 = as measured) | measured at 8 | 4.3 / 5.0 / 5.7 | 15% | 8 |
| (b) attention on card, experts in RAM | guess | 3.1 / 3.3 / 3.4 | 25% | 0 |
| (c) top-k 6 | guess | 5.5 / 6.3 / 7.2 | 15% | 8 |
| (c) top-k 4 | guess | 7.5 / 8.6 / 9.6 | 15% | 8 |
| (d) 0.6B drafting | guess | 4.3 / 5.0 / 5.6 | 18% | 8 |
| (e) 25% experts pruned | guess (size is exact) | 10.5 / 12.0 / 12.3 | 0% | 10 |
| (e) 50% experts pruned | guess (size is exact) | 11.1 / 12.5 / 13.0 | 0% | 16 |
| (e)+(c)+(d) 50% pruned, top-k 4, drafting | guess | 16.8 / 19.5 / 20.9 | 0% | 16 |

(f) The saved-reading cache is already part of the speed arm (the logged reads are what was left after cache hits), so it is on in every config below; the predictor can also switch it off (reads become the full prompt).

## Predictor check (replays the real per-call token counts through predicted speeds)

Fitted on the 4B speed arm, tasks C1+C2 only: real server is **1.45x** slower than llama-bench; unlogged overhead +27% of AI call time; unlogged self-test work of coding tasks in run 1a (tester + blind repairs), in bench-speed words per task: coding 1588, code edit 0.

| check | measured s | predicted s | error |
|---|---|---|---|
| V1a hold-out C3 (calibrated on C1+C2), 4B: logged AI call time | 913 | 934 | +2% |
| V1b hold-out C3, 4B: whole task time incl. unlogged self-test | 1425 | 1183 | -17% |
| V2 run 1a speed arm, all 36 tasks, whole exam (measured 1.6 h) | 5640 | 5398 | -4% |
| V3a 30B MoE, 36 tasks: its own logged calls at modelled MoE speed (AI call time) | 7423 | 7367 | -1% |
| V3b 30B MoE, 36 tasks: predicted from the 4B's token counts, whole task time | 10013 | 9432 | -6% |

V2 is partly circular (the overhead was fitted on C1+C2). V1 (tasks never used for the fit) and V3 (another brain) are real predictions. V3b also relies on 'the MoE writes 0.98x as many words' (measured).

## Combinations worth a real test

Ranked by predicted checks passed (middle of the draws), keeping only configs that no other config beats on BOTH checks and hours. Reference = today's 4B speed arm: predicted **59% checks, 1.2 h** (measured 59%, 1.6 h; the 1.2 h prediction uses the guard-branch self-test, tester only; the measured 1.6 h had the old blind repairs). 'sure' = share of draws in which the config beats the reference on checks AND hours / on checks alone. Intervals = 10% / 90% of the draws. Techniques named 'checks' / 'checks+learn' are bundles from the technique table; **they are untested guesses** (the measured intel arm scored below plain), so table A leaves them out.

### A. Set-ups we can test now (speed features only, no new techniques)

| # | combination | checks passed (10 / mid / 90) | exam hours (10 / mid / 90) | sure: both / checks | single estimate that decides it (measure next) |
|---|---|---|---|---|---|
| 1 | 30B-MoE: layers on card, 8 experts/word, no pruning, no drafting | 57% / **63%** / 68% | 2.3 / **2.6** / 3.1 | 0% / 97% | how much better the 30B is than the 4B on checks [measured on the matched run-1b tasks] (+0.49) |
| 2 | 30B-MoE: layers on card, 8 experts/word, 25% experts pruned, 0.6B drafting | 56% / **62%** / 67% | 1.3 / **1.5** / 1.8 | 0% / 87% | how much better the 30B is than the 4B on checks [measured on the matched run-1b tasks] (+0.47) |
| 3 | 30B-MoE: layers on card, 6 experts/word, 25% experts pruned, 0.6B drafting | 54% / **60%** / 65% | 1.1 / **1.3** / 1.5 | 9% / 60% | how much better the 30B is than the 4B on checks [measured on the matched run-1b tasks] (+0.45) |
| 4 | Qwen3-4B on the card | 53% / **59%** / 64% | 1.0 / **1.2** / 1.3 | 0% / 9% | real-server slow-down vs llama-bench (factor) (+0.51) |
| 5 | 30B-MoE: layers on card, 4 experts/word, 25% experts pruned, 0.6B drafting | 47% / **54%** / 60% | 0.8 / **1.0** / 1.2 | 8% / 9% | checks lost (points) when only 4 experts are called per word [guess] (-0.48) |
| 6 | 30B-MoE: layers on card, 4 experts/word, 50% experts pruned, 0.6B drafting | 41% / **48%** / 56% | 0.7 / **0.9** / 1.0 | 1% / 1% | reading speed factor after 50% pruning [guess] (-0.57) |

### B. With technique bundles on top (optimistic: technique effects are guessed)

| # | combination | checks passed (10 / mid / 90) | exam hours (10 / mid / 90) | sure: both / checks | single estimate that decides it (measure next) |
|---|---|---|---|---|---|
| 1 | 30B-MoE: layers on card, 8 experts/word, no pruning, no drafting + checks+learn | 60% / **69%** / 77% | 2.6 / **3.1** / 3.6 | 0% / 96% | share of a technique's failure fixes that really shows up as extra checks (can be below 0: the measured 'intel' arm scored 48% < plain 52%, partly a since-fixed bug) [guess] (+0.83) |
| 2 | Qwen3-8B (20 layers on card) + checks+learn | 58% / **67%** / 76% | 2.3 / **2.6** / 3.0 | 0% / 92% | share of a technique's failure fixes that really shows up as extra checks (can be below 0: the measured 'intel' arm scored 48% < plain 52%, partly a since-fixed bug) [guess] (+0.86) |
| 3 | 30B-MoE: layers on card, 8 experts/word, 25% experts pruned, 0.6B drafting + checks+learn | 58% / **67%** / 76% | 1.5 / **1.8** / 2.1 | 0% / 91% | share of a technique's failure fixes that really shows up as extra checks (can be below 0: the measured 'intel' arm scored 48% < plain 52%, partly a since-fixed bug) [guess] (+0.83) |
| 4 | 30B-MoE: layers on card, 6 experts/word, 25% experts pruned, 0.6B drafting + checks+learn | 56% / **65%** / 74% | 1.3 / **1.5** / 1.7 | 0% / 83% | share of a technique's failure fixes that really shows up as extra checks (can be below 0: the measured 'intel' arm scored 48% < plain 52%, partly a since-fixed bug) [guess] (+0.82) |
| 5 | Qwen3-4B on the card + checks+learn | 55% / **65%** / 74% | 1.2 / **1.3** / 1.6 | 0% / 80% | share of a technique's failure fixes that really shows up as extra checks (can be below 0: the measured 'intel' arm scored 48% < plain 52%, partly a since-fixed bug) [guess] (+0.87) |
| 6 | 30B-MoE: layers on card, 6 experts/word, 50% experts pruned, 0.6B drafting + checks+learn | 50% / **60%** / 69% | 1.1 / **1.3** / 1.5 | 10% / 54% | share of a technique's failure fixes that really shows up as extra checks (can be below 0: the measured 'intel' arm scored 48% < plain 52%, partly a since-fixed bug) [guess] (+0.75) |
| 7 | 30B-MoE: layers on card, 4 experts/word, 25% experts pruned, 0.6B drafting + checks+learn | 50% / **60%** / 69% | 1.0 / **1.2** / 1.4 | 27% / 54% | share of a technique's failure fixes that really shows up as extra checks (can be below 0: the measured 'intel' arm scored 48% < plain 52%, partly a since-fixed bug) [guess] (+0.78) |
| 8 | Qwen3-4B on the card | 53% / **59%** / 64% | 1.0 / **1.2** / 1.3 | 0% / 9% | real-server slow-down vs llama-bench (factor) (+0.51) |
| 9 | 30B-MoE: layers on card, 4 experts/word, 50% experts pruned, 0.6B drafting + checks+learn | 44% / **54%** / 64% | 0.8 / **1.0** / 1.2 | 24% / 26% | share of a technique's failure fixes that really shows up as extra checks (can be below 0: the measured 'intel' arm scored 48% < plain 52%, partly a since-fixed bug) [guess] (+0.72) |
| 10 | 30B-MoE: layers on card, 4 experts/word, 25% experts pruned, 0.6B drafting | 47% / **54%** / 60% | 0.8 / **1.0** / 1.2 | 8% / 9% | checks lost (points) when only 4 experts are called per word [guess] (-0.48) |

'Decides' = the uncertain number whose random wobble moves that combination's checks or hours the most (rank correlation in brackets; + = a higher value gives higher checks / more hours). Measure that first.

### In plain words (table A)

1. **30B-MoE: layers on card, 8 experts/word, no pruning, no drafting**: about 63% of checks (57% to 68%) in about 2.6 h (2.3 to 3.1); it beats today's 4B speed arm on both counts in 0% of draws. Measure first: how much better the 30B is than the 4B on checks [measured on the matched run-1b tasks].
2. **30B-MoE: layers on card, 8 experts/word, 25% experts pruned, 0.6B drafting**: about 62% of checks (56% to 67%) in about 1.5 h (1.3 to 1.8); it beats today's 4B speed arm on both counts in 0% of draws. Measure first: how much better the 30B is than the 4B on checks [measured on the matched run-1b tasks].
3. **30B-MoE: layers on card, 6 experts/word, 25% experts pruned, 0.6B drafting**: about 60% of checks (54% to 65%) in about 1.3 h (1.1 to 1.5); it beats today's 4B speed arm on both counts in 9% of draws. Measure first: how much better the 30B is than the 4B on checks [measured on the matched run-1b tasks].
4. **Qwen3-4B on the card**: about 59% of checks (53% to 64%) in about 1.2 h (1.0 to 1.3); it beats today's 4B speed arm on both counts in 0% of draws. Measure first: real-server slow-down vs llama-bench (factor).
5. **30B-MoE: layers on card, 4 experts/word, 25% experts pruned, 0.6B drafting**: about 54% of checks (47% to 60%) in about 1.0 h (0.8 to 1.2); it beats today's 4B speed arm on both counts in 8% of draws. Measure first: checks lost (points) when only 4 experts are called per word [guess].

### Estimates that matter most across table A (guesses to replace by measurements)

- reading speed factor after 50% pruning [guess] (influence 0.57)
- checks lost (points) after removing 50% of experts [guess] (influence 0.54)
- real-server slow-down vs llama-bench (factor) (influence 0.51)
- how much better the 30B is than the 4B on checks [measured on the matched run-1b tasks] (influence 0.49)
- SSD speed when experts are paged in (GB/s) (influence 0.49)
- checks lost (points) when only 4 experts are called per word [guess] (influence 0.48)
- free RAM for the model (GB) (influence 0.47)
- reading speed factor after 25% pruning (fits RAM better) [guess] (influence 0.42)

### The 15 highest predicted checks overall, whatever the hours

| combination | checks (mid) | hours (mid) |
|---|---|---|
| 30B-MoE: layers on card, 8 experts/word, no pruning, no drafting + checks+learn | 69% | 3.1 |
| 30B-MoE: layers on card, 8 experts/word, no pruning, 0.6B drafting + checks+learn | 69% | 3.1 |
| 30B-MoE: attention on card + experts in RAM, 8 experts/word, no pruning, no drafting + checks+learn | 69% | 4.6 |
| 30B-MoE: attention on card + experts in RAM, 8 experts/word, no pruning, 0.6B drafting + checks+learn | 69% | 4.6 |
| 30B-MoE: layers on card, 8 experts/word, no pruning, no drafting + checks | 68% | 3.3 |
| 30B-MoE: layers on card, 8 experts/word, no pruning, 0.6B drafting + checks | 68% | 3.3 |
| 30B-MoE: attention on card + experts in RAM, 8 experts/word, no pruning, no drafting + checks | 68% | 5.0 |
| 30B-MoE: attention on card + experts in RAM, 8 experts/word, no pruning, 0.6B drafting + checks | 68% | 4.9 |
| Qwen3-8B (20 layers on card) + checks+learn | 67% | 2.6 |
| 30B-MoE: layers on card, 8 experts/word, 25% experts pruned, no drafting + checks+learn | 67% | 1.8 |
| 30B-MoE: layers on card, 8 experts/word, 25% experts pruned, 0.6B drafting + checks+learn | 67% | 1.8 |
| 30B-MoE: attention on card + experts in RAM, 8 experts/word, 25% experts pruned, no drafting + checks+learn | 67% | 2.8 |
| 30B-MoE: attention on card + experts in RAM, 8 experts/word, 25% experts pruned, 0.6B drafting + checks+learn | 67% | 2.9 |
| 30B-MoE: layers on card, 6 experts/word, no pruning, no drafting + checks+learn | 67% | 2.5 |
| 30B-MoE: layers on card, 6 experts/word, no pruning, 0.6B drafting + checks+learn | 67% | 2.5 |

### Per category for table A (middle values: the 4B's failing checks per category scaled by the config's overall cut; proportional scaling, so coding stays low unless the overall cut is large)

| category | 4B speed arm (measured) | #1 | #2 | #3 | #4 | #5 |
|---|---|---|---|---|---|---|
| channel posts | 88% | 89% | 89% | 88% | 88% | 86% |
| client email | 66% | 69% | 68% | 66% | 66% | 62% |
| code edit | 9% | 18% | 15% | 10% | 9% | 0% |
| coding | 5% | 15% | 11% | 7% | 5% | 0% |
| content | 72% | 75% | 74% | 73% | 72% | 69% |
| crm follow-up | 63% | 67% | 65% | 64% | 63% | 59% |
| crm summary | 21% | 29% | 26% | 22% | 20% | 12% |
| data to JSON | 70% | 73% | 72% | 71% | 70% | 67% |
| data to table | 46% | 52% | 50% | 47% | 46% | 40% |
| document | 75% | 78% | 77% | 76% | 75% | 72% |
| multi-step | 63% | 67% | 66% | 64% | 63% | 59% |
| sales | 69% | 72% | 71% | 70% | 69% | 66% |

### What these numbers rest on

- Measured: 4B and 30B speeds (llama-bench), run 1a/1b checks and AI time, the 30B's extra words, the real-server slow-down, the RAM/SSD paging fit to two anchors.
- Paper: only the 25%-pruning quality range. Experts-per-word quality, 50% pruning, drafting on the MoE and placement (b) speed are **guesses**.
- Checks% of a config = 4B failing checks x (1 - the brain's measured cut) x (1 - damped technique fixes) - point penalties for fewer experts / pruning. Technique fixes use the labelled ranges of the technique table, so those rows are only as good as those ranges.
- Run 1b has only 36 tasks so far, so the MoE gap over the 4B has a wide interval; it feeds every MoE row.
- Hours = real-server factor x (reading + writing time from run 1a's real token counts, MoE words scaled by the measured factor) + overhead + self-test. Techniques only add their time factor from the technique table. The measured 'intel' arm (9.6 h) and 'both' (20 h) are far above because of the 8B swap, so 8B escalation is not simulated here.

