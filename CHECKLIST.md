# Atlas checklist (updated after every task)

✅ done · ⏳ due · 🔄 running · ❌ dropped (tested, didn't work) · 🚀 breakthrough candidate

## Phase 1: measure + build the runtime
- ✅ Step 0: setup (rules file, progress log, local git)
- ✅ Step 1: diagnose laptop + Ollama; why VS Code answers took 5–8 min
- ✅ Step 2: baseline speeds (writing ~4.3 words/s on the 8B = memory-speed limit)
- ✅ Step 3: engine (llama.cpp): saved reading = **30× faster** on known context; small drafter = only +10–30%
- ✅ Step 4: Atlas prototype (ladder, crystals, tools with safety rules, saved reading), 14 tests pass
- ✅ Step 5a: your daily tasks collected; focus = coding + content/sales
- ✅ Step 5b: Daily-10 baseline v0.1 = 10/15 by soft checks, **≈5/15 strict** (Fable audit); repeats via crystals in **0.002–0.29 s**
- ✅ Atlas plumbing fixed: code/text written as plain text, never inside JSON; today's date; template tool hidden unless asked
- ✅ Strict hidden checker (68/68 bad caught); honest baseline **7/15**
- ✅ One-draft vs best-of-4 on the 8 failed tasks: **3/8 fixed either way** (4 different tasks fixed overall) → projected **10/15 strict**
- ✅ Found + fixed proposal bug (template tool ignored comma-separated values); 18 tests pass
- ✅ Code self-test (Atlas writes small tests, runs them safely, repairs with a diagnosis), Facebook-longer-than-X check, status-claim guard, date + bullets for the writer
- ✅ Full Daily-10 rerun: strict **7/15 → 8/15 (v0.2) → 12/15 (v0.3)**
- ✅ Last 3 fixed (tabs, thread length, boss reply reads the facts) + code loop stopped → **Daily-10 strict 15/15**
- ✅ Fresh-12 unseen test built independently (checker 209/209 bad caught) → Atlas **1/12**: Daily-10 score did not generalise
- ⏳ Fix wiring flaws found: small brain grabbing writing tasks, read-loops/wandering, 'done' with file missing, copy check on data tasks
- ⏳ Then a second unseen test set (Fresh-12 is now used for development)
- ⏳ Speed: new AI tasks still ~3.6 min each (target: native feel)
- ⏳ the owner's CRM CRM connection (waiting for how the owner's CRM can be reached)

## Weights Lab (maths on the weights)
- ✅ Round 1: sensitivity map + simulator: **38–71% less damage** than standard compression; only ties llama.cpp's own allocator (useful, not new)
- ✅ Fable review #1: new idea "Zoom weights"; my 4-piece design critiqued
- ✅ Speed staircase: smaller = faster (~70% of savings become speed)
- ❌ Lattice / heavy compression: smaller file but **44% slower** on this CPU
- ❌ Self-drafting with a 2-bit core: maths doesn't add up
- ❌ Shared dictionary in cache: cache far too small
- ❌ Memory-table retrofit: weeks of training; use retrieval + saved reading instead
- ✅ Batch test: checking 4 words costs **~1.8× one word** (corrected; first read as ≈1×)
- ✅ Fable round 2 (extra-high reasoning): "sweep economy + Intelligence Cartographer" design + firing-conditional calibration
- ✅ R&D Round 3: three Fable tracks at max reasoning → `RND-ROUND3.md`
- ⏳ Error-fixing add-on (3-bit + small adapter ≈ 4-bit quality), free Kaggle
- ⏳ Zoom weights simulation (free Kaggle GPU)
- ⏳ Apply best bit mix to the 8B (needs a 4–9 GB download: will ask)

## Speed features
- ⏳ Free drafts checked several at a time (real cost ~1.8× for 4, not 1×) (copy unchanged code lines, auto-write fixed tool-call parts, crystal patterns)
- ❌ Two-lane scout: already tested 12-04 (no gain on new code); not rerun
- ✅ Knee test: stall harvesting cuts a 4-word check to **1.13×** one step; 8 threads = **+18%** writing (not applied yet)
- ✅ Best-of-4 tournament: no score gain alone, +47% time → only use extra drafts when the first fails a check
- ✅ Brain now uses 8 threads (-t 8 -tb 8)
- ⏳ Answer-before-ask (pre-read messages, pre-write replies)
- ⏳ Write only what's new (fill-blanks templates, patch edits)
- ⏳ Wide passes: 16 parallel drafts / copy-verify for edits (target ≥18 aggregate, edits ≥10)
- ⏳ Sleep-time reading: pre-read files while idle (target: half of repeat tasks start in <1 s)
- ⏳ Cartographer runtime (Python driving llama.cpp directly, no compiler)
- ⏳ Expert model test: Qwen3-30B-A3B (~11–13 GB download: will ask)

## Night push 2026-12-05/06 (Fable until 3 AM)
- ✅ GPU on this laptop measured: best 8B setup 5.18 words/s (was 3.87); **4B fully on the card 8.7–9.2 words/s**, ~2.8× faster per AI call
- ✅ Hardware simulator calibrated (3% error fitted, ~10% on held-back tests) + viewer (design/hwsim_view.html)
- ❌ Pulse decoding (Colab a): drafts accepted 15% vs 48%, slower → dropped
- ❌ Certified word short-list (Colab e): saves nothing → dropped
- ✅ Skip-neurons (Colab f): quality PASS (skip 48%, less damage than 4-bit file)…
- ❌ …but on this laptop's processor: **no speed gain** (measured 0.99×); cheaper preview might give +11–15% → test f2 waiting for a free GPU
- ⏳ Colab f2 (cheaper preview) + g (memory 8× smaller) built and verified, waiting for Colab/Kaggle GPU quota
- ✅ Atlas v0.7: fast planner, code checked against examples, figures computed by code, checklists, in-place code edits + 20 review fixes (201 tests)
- ✅ Crystals v1: repeat tasks saved again (0 → 2 of 12; replay **6 ms vs ~32 s**); no-AI share on Daily-10 **0% → 17%**
- ✅ Brain choice: **4B on the card** (5/12 in 16 min vs 8B 6/12 in 46 min on the same tasks)
- ✅ Daily-10 10/15 (15 min total) · Fresh-12 5/12 (21 min total)
- ✅ **Final exam Fresh-B: 1/12** (Atlas's own checks said 12/12): improvements did not generalise
- ✅ Same exam on the 8B: **2/12** in 61 min (4B: 1/12 in 30 min) → brain size is not the main problem
- ✅ Fable final strategy review: design/FINAL-REVIEW-2026-12-06.md (requirements list + honesty + new 36-task exam)
- ⏳ Fix #1: 4B claimed "tabs opened" without opening them → reject claimed actions when no tool ran
- ⏳ Generic fact-coverage check (required facts found by code before writing)
- ⏳ 4B first, 8B when a check fails (escalation ladder)
- ⏳ Template crystals (AI writes a template once, then no AI)
- ⏳ New held-out exam set (Fresh-B is now spent)

## Atlas Lab (2026-12-06): think and simulate before testing
- ✅ Plan + Claude-economy rule (lab/LAB-PLAN.md): programs do the repetitive work, Claude only thinks
- ✅ Research library: 1,061 papers in 9 areas, ranked (lab/library/INDEX.md) + hand-picked CORE.md; re-run free
- ✅ Simulator v1: 262k combinations in 1 min, reproduces today's 25% exactly (lab/sim/results/latest.md)
- ✅ Sim ranking: fact ledger (+12) > Lego blocks (+11) > data rows by code (+6) > lessons / tuned prompts (+5); honest certificate halves wrong-but-"OK"
- ✅ Kaggle job ran (75 min): ❌ g memory 8x smaller (KILL) · ❌ f2 cheaper skip preview (KILL) · ✅ **b water-filling planes PASS** (-1.11 bit/weight vs plain rounding; needs kernel + llama.cpp comparison)
- ✅ Intelligence Compiler brief design (lab/INTELLIGENCE-COMPILER.md) + 8 compiler-family techniques in the simulator: compiler +12 pts and faster
- ⏳ Decide: build compiler core (~9 days, sim ~50%) or fact ledger first (1 day, the test the sim asks for)
- ⏳ First real test the simulator asks for: the fact ledger, on a NEW sealed exam
- ⏳ Feed every real result into lab/sim/evidence.json

## Where the groundbreaking part could come from 🚀
_Honest ceiling: new text at full quality ~7 words/s (8B) / ~13 (4B); 30+ visible if pulse decoding works; pre-written replies instant; repeats instant._
1. ❌ ~~Pulse decoding~~ (lost on Colab: slower)
2. 🚀 **Stall harvesting:** use the processor's idle gaps to check extra words (new; cheap laptop test)
3. 🚀 **Answer before you ask:** pre-read messages and pre-write replies while idle
4. 🚀 **Quality today becomes speed tomorrow:** 4 candidates + automatic checks + learning from your picks
5. 🚀 **Water-filling planes (Zoom weights v3)** + **noise-floor acceptance** (new maths; Kaggle simulation)
6. 🚀 **Taste moat:** your own voice and picks, which no big generic model has
7. 🚀 **The whole Atlas system:** faster and cheaper the more you use it, on an ordinary laptop at $0

## Model usage
- Fable weekly allowance: owner cap 20% total · used so far: **6%** after 5 Fable runs (~940k tokens)
