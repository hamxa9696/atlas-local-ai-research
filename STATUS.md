# Atlas: the full story so far (4–6 Dec 2026) and the plan

Everything tried since the project began, what helped, what failed, why, and what comes next.
Raw numbers and every decision: PROGRESS.md. Symbols: ✅ worked and kept · ➖ small gain · ❌ failed/dropped · ⏸ parked · 🔄 built, being measured.

---

## 1. The goal and the limits we work inside

**Goal:** a private AI assistant on your laptop that does your daily coding, content and sales work **fast,
correctly and honestly**, for $0, built on open Qwen models.
Your "native feel" target: first words in < 1 s, 15–20 words per second, repeats instant.

**The laptop (HP ZBook 15u G6) and what it means:**

| Part | What it is | What we learned it means |
|---|---|---|
| Processor | Intel i7-8565U, 4 cores, 15 W | Weak at batch maths; slows down when hot |
| Memory (RAM) | 16 GB, ~20 GB/s speed | **The main speed wall:** each written word must stream the whole model through RAM. An 8B model can never write faster than ~4.4 words/s on the processor. ~8 GB is free beside your apps |
| Graphics card | AMD WX3200, 4 GB, own fast memory | Faster than RAM, but its driver lacks fast maths modes. Only a 4B model fits on it fully |
| Disk | Fast NVMe SSD | Good for saving the model's "reading" and reloading it instantly |
| Budget | $0 | Free tools only; free Kaggle/Colab GPUs for experiments; no paid cloud |
| Other | One laptop only (no second device); very long folder path breaks pip installs, so Atlas uses only built-in Python | |

**The two problems to solve:** (1) **speed**: the laptop writes slowly; (2) **quality on unseen tasks**: a small
local model makes mistakes, and must at least say honestly when it may be wrong.

---

## 2. Timeline at a glance

| Date | What happened |
|---|---|
| 4 Dec | Setup; diagnosed why VS Code + Qwen took 5–13 min; speed tests (card vs processor, saved reading, drafting); first Atlas prototype (v0) with the "ladder" and saved skills; your Daily-10 tasks as first benchmark (7/15 strict) |
| 5 Dec | Compression lab (weights); deep design rounds (Fable); fixes took Daily-10 from 7 → 15/15; first unseen exam Fresh-12: 1/12 → 5/12; night push: 4B brain on the card, crystals v1, Colab experiments; sealed exam Fresh-B: **1/12**, and Atlas claimed 12/12 OK |
| 6 Dec | Rethink: research library (1,155 papers) + simulator; Kaggle experiments; honesty layer (fact checklist + "Verified / Not verified"); new sealed exam Fresh-C (36 tasks); steps 2, 3 and the Intelligence Compiler built; their exams running |

---

## 3. Speed: everything we tried

### Why it was slow at the start (diagnosis, 4 Dec)
VS Code + Ollama + Qwen3-8B took **5–13 minutes per answer** because: Qwen "thought out loud" (900–1,300 hidden
words) · it wrote only 1.4–3 words/s (model split badly between card and processor, laptop throttling) · it
re-read a 2,000–5,700-word prompt every time at 12–27 words/s.

### What worked
| Strategy | Result | |
|---|---|---|
| Thinking switched off | Removes 5–11 min of hidden writing per answer | ✅ |
| Clean llama.cpp engine instead of Ollama | 8B writes 4.2 words/s instead of 1.4–3 | ✅ |
| `--no-op-offload` setting (found a hidden 38% slowdown) | +32–39% writing speed | ✅ |
| **Saved reading** (model's processed context stored on SSD) | Known file: 119 s → **12 s** (~30×) | ✅ **#1 lever** |
| Best card settings for the 8B (20 layers on card, 8 threads, compact memory) | 3.9 → **5.2 words/s** (+34%) | ✅ |
| **4B brain fully on the graphics card** | Reads ~46, writes ~8.7 words/s: ~2× the 8B; per task ~34 s vs ~140 s | ✅ main brain now |
| Using 8 threads instead of 4 | +18% plain speed | ✅ |
| **Saved skills ("crystals")** | Repeat task: ~32 s → **0.006 s**, no AI; v1 saves 2–7 of 12 tasks | ✅ |
| Seen-before answers | Same question again: instant | ✅ |
| Copy-drafting (copy unchanged code lines) | +30% on code edits, 0 on new text | ✅ for edits |
| Grammar-forced tool calls (engine writes the fixed JSON) | Fewer broken replies | ✅ |

### Small gains
| Strategy | Result | |
|---|---|---|
| Small drafter brain (Qwen3-0.6B guesses, 8B checks) | +10–21% (the processor is weak at checking several words at once) | ➖ |
| Smart bit allocation when compressing | 38–71% less damage than standard at equal size, but only ~17% better than llama.cpp's own method, and 6–7% slower | ➖ |
| Using the second hyperthread for multi-word checks ("stall harvesting") | Multi-word check cost 1.38× → 1.13× a normal step | ➖ (helps drafting) |

### Failed or parked
| Strategy | Result | Why | |
|---|---|---|---|
| Putting the 8B on the card for faster writing | Reads faster, does **not** write faster | Card driver lacks fast maths modes | ❌ |
| Qwen2.5 drafter for Qwen3 | Did not run | Different vocabularies | ❌ |
| Lattice compression (smaller file) | **44% slower** | Unpacking costs more than the bytes saved on this processor | ❌ |
| Pulse drafting (big brain steers small one; Colab) | 0.69× (slower) | Drafts accepted only 15% | ❌ |
| Certified short-list for word choosing (Colab) | 97% of work still needed | No saving | ❌ |
| 8× smaller short-term memory (Kaggle g) | 24–46× too much error | | ❌ |
| Cheaper previews for skip-neurons (Kaggle f2) | Quality failed | | ❌ |
| Skip-neurons (skip half the neurons; Colab PASS) | Quality fine, but 0.98–1.15× speed on the laptop | The preview costs as much as it saves | ⏸ |
| Water-filling bit planes (Kaggle b PASS) | Same quality with 1.1 fewer bits per weight | Needs weeks of custom engine code; compared only with plain rounding | ⏸ optional |
| 30B "mixture of experts" brain | Not tried | File 14–18 GB, doesn't fit beside your apps | ⏸ |

**Honest speed ceiling on this laptop:** new text ~7–9 words/s with the 4B, ~4–5 with the 8B. 15–20 words/s for
brand-new text is physically impossible with this RAM; it can only *feel* that fast by writing fewer words
(code writes the fixed parts), reusing saved work, and answering repeats instantly.

**Speed today:** new AI task ~2–4 min (was 5–13 min per answer); repeats instant.

---

## 4. Quality and honesty: everything we tried

### Exams used
| Exam | What it is |
|---|---|
| Daily-10 | 15 runs of your own daily task types (posts, proposals, replies, code, browser) |
| Fresh-12 | 12 unseen tasks by an independent author (later became a practice set) |
| Fresh-B | 12 sealed tasks, never seen while tuning |
| Fresh-C | 36 new sealed tasks in 3 independent sets, very strict checkers (every detail must be right) |

### Results over time
| Version | Daily-10 (strict) | Unseen tasks (strict) |
|---|---|---|
| v0.1 (4 Dec) | 7/15 | – |
| v0.3 | 12/15 | – |
| v0.4 (5 Dec) | **15/15** | Fresh-12: **1/12** |
| v0.5 wiring fixes | 11/15 | Fresh-12: 4/12 |
| v0.7 + 4B | 10/15 (much faster) | Fresh-12: 5/12 · **Fresh-B: 1/12** (8B: 2/12); Atlas said "OK" on 12/12 |
| v0.8 + honesty layer (6 Dec) | – | Fresh-C: 0/36 strict both before and after (see below) |

### What helped
| Strategy | Result | |
|---|---|---|
| Strict hidden checkers separate from Atlas | Showed the real score (soft 10/15 was really 7/15) | ✅ essential |
| Two-step writing (plan as JSON, text written separately) | Fixed broken text bug; 4 of 8 failed tasks fixed | ✅ |
| Code self-tests (Atlas writes tests from the task and runs them safely) | Fixed slugify and other code tasks on Daily-10 | ✅ |
| "Contracts" (code checks length, channel differences, posts ≤ 280 chars ...) | Main driver of 7 → 15/15 on Daily-10 | ✅ (but tuned to those tasks) |
| Wiring fixes (small brain never writes whole files; repeat-call guard; "write now" after 3 reads) | Fresh-12 1/12 → 4/12 | ✅ |
| Fast path planner (code finds the files, model only writes) + figures by code | Fresh-12 → 5/12; F8 totals and F10 private remarks fixed | ✅ |
| **Honest label (fact checklist + "Verified / Not verified")** | Fresh-C: false "OK" **34 → 7** of 36; no right answer wrongly flagged | ✅ honesty win |

### What did not help
| Strategy | Result | Lesson |
|---|---|---|
| Best-of-4 drafts | Same score, +47% time | The same mistakes repeat: they are systematic, not luck |
| Bigger brain (8B instead of 4B) on Fresh-B | 2/12 vs 1/12, 2× slower | The brain is not the main bottleneck |
| Many task-specific rules | Daily-10 15/15 but unseen 1/12 | Over-fitting: rules don't transfer to new tasks |
| Fact checklist as an *accuracy* tool | Fresh-C strict 0 → 0; partial checks 59% → 53% | It detects missing facts but its one repair doesn't fix them (sometimes damages the draft) |

### Fresh-C, first measured step (32 of 36 tasks finished)
| | Old Atlas | + fact checklist + honest label |
|---|---|---|
| Fully right | 0 | 0 |
| Individual checks passed | 59% | 53% |
| Said "OK" but was wrong | **34** | **7** |
| Honestly said "not verified" | 2 | 25 |
| Right answers wrongly flagged | 0 | 0 |
| Minutes per task | 2.5 | 3.5 |

**Main causes of failure on unseen tasks** (from all exams): required facts left out (most common) · code edge
cases wrong · wrong format/length · invented facts · wrong rows or sums in data tasks.

---

## 5. Thinking tools built (6 Dec, run without Claude tokens)
- **Research library:** 1,155 papers from arXiv in 10 areas incl. your 101-paper list (lab/library/INDEX.md).
- **Simulator** (lab/sim/atlas_lab.py, ~1 min per run): built on 24 real unseen-task runs; 33 techniques, 18 pair
  effects (which help or cancel each other), laptop memory limits, statistics. Findings: best pair = fact checklist +
  8B backup; compiler +12 points and faster; skip-neurons only pays together with the bit-planes kernel; pulse and
  lattice stay dropped. Its absolute numbers are estimates; it is being corrected with the real exam results.
- **Rule for Claude use:** Claude only for thinking and building; benchmarks, collection and simulations run as plain
  programs.

---

## 6. Built and being measured right now (all switch on/off)

| Step | Strategy | What it should fix |
|---|---|---|
| 2 | Type checks | Wrong format: tables, dates, prices, sections |
| 2 | 8B backup | When the 4B's repair still fails a check, the 8B tries once |
| 2 | Data by code | AI only chooses; code computes totals/tables (no invented sums) |
| 3 | Lessons | Remember fixed mistakes, show them next time |
| 3 | Agree check | Second read of key figures; "unsure" if they differ |
| 3 | Code select | 2 solutions + the task's examples, keep the best |
| 4 | **Intelligence Compiler v1** | Code writes the fixed parts; AI writes only short pieces with only their facts; local repair; plan memory. ~4–5× fewer AI words |

270 quick tests pass. The laptop runs the exams back to back (~10 h, automatic, 0 Claude tokens).

---

## 7. What we learned (the big lessons)
1. **Speed is a memory-bandwidth problem**, not a programming-language problem. Only fewer bytes per word, fewer words,
   or reused work make it faster.
2. **Saved work beats faster thinking:** saved reading (30×) and saved skills (instant repeats) are the biggest wins.
3. **Tuning to known tasks fools you.** Only sealed exams tell the truth; strict checkers are essential.
4. **A small model's mistakes are systematic**, so more drafts don't help; checks + targeted repair + letting code
   do the exact parts do.
5. **Honesty first:** an assistant that says "not verified" when unsure is usable today; one that says "OK" wrongly is not.
6. **Many clever compression ideas fail on this specific processor**, so every idea gets a quick kill test first.

---

## 8. Plan to the goal

**Superseded on 7 Dec by [EXECUTION-PLAN.md](EXECUTION-PLAN.md)**, which adds the independent review's experiments
(plain-Qwen baseline, oracle tests, composition) and the add-on skill modules. The table below is the earlier version.

| # | What | When |
|---|---|---|
| A | Exams for steps 2, 3 and the compiler finish; one table shows what each adds (right answers, false "OK", speed) | ~tomorrow morning |
| B | Keep only what is proven, switch it on, correct the simulator with the real numbers; drop or fix the rest | +1 day |
| C | **Compiler v2**, aimed at the weaknesses the exam shows: locked-format answers (engine forces dates/prices/choices into a valid shape), 8B backup per piece, AI planner for unfamiliar tasks, facts pulled from files in advance, plans learned from your approvals | ~1 week |
| D | Speed alongside: templates from your approved work (more no-AI tasks), answer-ahead (prepare likely tasks in idle time), saved reading of your project files | ~1 week |
| E | **Final proof:** your 10 real daily tasks (you judge them) + a brand-new sealed exam nobody tuned on | ~20 Dec |
| F | Optional engine speed work: bit-planes + skip-neurons custom kernel | Jan–Feb |

**What "goal achieved" means (checked at E):** most unseen tasks right first time or fixable by you in ~10 seconds;
almost never a false "OK"; new tasks well under 2 min; repeats instant; on this laptop only; $0.

**If steps 2–4 don't raise the strict score:** move even more of the work into code (compiler v2, templates from
your real work), use the 8B only on the hardest pieces, and narrow Atlas to your exact task types, where recipes
can be made reliable.
