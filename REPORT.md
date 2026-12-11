# Atlas: project report

**A local AI assistant on an ordinary laptop, for $0, built on Qwen.**
Report date: 10 December 2026. Covers the work from 4 to 10 December 2026.

This report is written for two kinds of reader. Plain-English explanations come first, and the real measured numbers follow for technical readers. Every number here comes from the project's own log (`PROGRESS.md`) and the benchmark files in `bench/`. Failures are reported as plainly as successes.

A note on names: the project and the code are called **Atlas**. The assistant you talk to is called **Yuna**. She was called "Atlas" at first, then briefly "Pari", and is now Yuna.

---

## Contents

1. [What we set out to do](#1-what-we-set-out-to-do)
2. [The laptop and the rules we worked under](#2-the-laptop-and-the-rules-we-worked-under)
3. [Words used in this report](#3-words-used-in-this-report)
4. [Phase by phase: what we tried and what we measured](#4-phase-by-phase-what-we-tried-and-what-we-measured)
5. [What did NOT work: failures and dead ends](#5-what-did-not-work-failures-and-dead-ends)
6. [What works today](#6-what-works-today)
7. [How to run it](#7-how-to-run-it)
8. [Known limitations](#8-known-limitations)
9. [Next steps and later phases](#9-next-steps-and-later-phases)
10. [The big lessons](#10-the-big-lessons)
11. [Credits and licences](#11-credits-and-licences)

---

## 1. What we set out to do

**The goal:** an AI assistant that runs entirely on an ordinary 8–16 GB laptop and does everyday computer work, such as writing, coding, files, the browser and Windows apps. It should be fast, private (nothing leaves the laptop unless the owner chooses) and free. It is built on the open **Qwen** models, which are released under the Apache 2.0 licence.

The owner's target for "native feel": first visible response in under 1 second, 15–20 words per second, and instant repeats of known tasks.

**Five core ideas** guided the design:

| Idea | In plain words |
|---|---|
| **1. Skill crystallization** | When a task succeeds, save it as a small tested script with blanks (a "crystal"). Next time, run the script with **no AI at all**, which is instant and uses almost no energy. If the script breaks, the AI repairs it. |
| **2. Two brains and a ladder** | Each request climbs a ladder and stops at the first step that can handle it: (0) "seen this exact question before?" → (1) a saved crystal → (2) a small, fast "reflex" model → (3) a larger "thinking" model → (4) optional cloud (switched off). Escalate early when unsure. |
| **3. Never re-read ("saved reading")** | Before a model can answer, it has to "read" its instructions and documents, and that is slow. Save the model's processed memory of that reading (the "KV cache") to the SSD and reload it instead of reading again. |
| **4. Write fewer words** | Writing is the slowest thing a model does. So let a small model draft words for the big one to check (speculative decoding), copy unchanged lines in code edits, and let the engine fill in fixed parts such as JSON brackets automatically. |
| **5. Energy receipt** | Estimate the energy each task uses and track the share of tasks done with no AI at all. |

---

## 2. The laptop and the rules we worked under

### Hardware (a 2018-era business laptop)

| Part | Value | What it meant in practice |
|---|---|---|
| Processor | Intel Core i7-8565U, 4 cores / 8 threads, 15 W, AVX2 | Weak at doing many calculations at once. Slows down when hot or on battery. |
| Memory (RAM) | 16 GB DDR4-2400, dual channel; measured real speed **~20 GB/s** | **The main speed wall.** Each word the model writes requires streaming the whole model through RAM once. Only about 6–8 GB is free beside normal apps. |
| Graphics card | AMD Radeon Pro WX3200, 4 GB of its own memory (Vulkan) | Its own memory is faster than RAM, but its driver lacks two fast-maths features (fp16 and integer-dot). Only a ~4B model fits fully. |
| Integrated graphics | Intel UHD 620 | Too weak, and shares RAM with the processor. Not used. |
| Disk | 512 GB NVMe SSD | Fast. Good for saving the model's "reading" and reloading it. |

### Rules

- **Budget: $0.** Free tools only, this one laptop, plus free Kaggle and Colab GPU time for experiments.
- **One laptop only.** The owner decided against spreading work across several devices.
- **Official sources only:** llama.cpp GitHub releases, official Qwen / Hugging Face repositories, mainstream Python packages. Every model file was checked against its published SHA-256 fingerprint.
- **Safety in code, not just in prompts.** Shell commands always ask the owner first. File writing stays inside the project folder. Messages are sent only when the owner clicks Send, and posts are only drafted (the owner publishes). Yuna refuses to click Send / Submit / Pay / Delete-type buttons in apps and web forms by herself, and never types passwords.
- **Honest reporting:** every result and decision goes into `PROGRESS.md`, including failures.
- **Local git only** during development.

---

## 3. Words used in this report

| Term | Meaning |
|---|---|
| **Token / word** | Models read and write in "tokens", which are roughly ¾ of a word. "tok/s" means tokens per second. In casual text we say "words". |
| **Reading speed** (prompt processing) | How fast the model takes in instructions and documents before it starts answering. |
| **Writing speed** (generation) | How fast it produces the answer. On this laptop it is limited by RAM speed. |
| **KV cache / saved reading** | The model's processed memory of what it has read. It can be saved to disk and restored. |
| **Speculative decoding / drafting** | A small model guesses the next few words and the big model checks them all at once. |
| **Quantization** | Storing the model's numbers with fewer bits (e.g. 4-bit, "Q4_K_M") to make the file smaller and faster. |
| **MoE (mixture of experts)** | A big model that uses only a small part of itself ("experts") for each word. |
| **Strict / partial score** | Strict = every requirement of a task was right. Partial = the share of individual checks passed. |
| **False "OK"** | The assistant said the task was done and correct, but an independent checker found it wrong. |
| **Held-out / sealed exam** | Test tasks written by someone else and never looked at while tuning. Only these show real-world quality. |

Models used: **Qwen3-8B** (from Ollama), **Qwen3-4B**, **Qwen3-0.6B** (drafter / reflex), **Qwen3-30B-A3B** (MoE test), **Qwen3.5-4B** (today's main model), and **Qwen2.5-Coder-1.5B** (early tests). All are 4-bit or 8-bit GGUF files.

---

## 4. Phase by phase: what we tried and what we measured

### Phase 1: Diagnosis: why was the old setup so slow? (4 Dec)

Before Atlas, the owner used Qwen3-8B through Ollama inside VS Code. Each answer took **5 to 13 minutes**. We read Ollama's own logs to find out why:

| Request | Prompt tokens read | Read time | Tokens written | Write time | Total |
|---|---|---|---|---|---|
| A | 1,988 | 152 s (13 tok/s) | 1,086 | 660 s (1.6 tok/s) | 13.5 min |
| B | 2,041 | 141 s (14 tok/s) | 1,300 | 670 s (1.9 tok/s) | 13.5 min |
| C | 3,752 | 307 s (12 tok/s) | 294 | 204 s (1.4 tok/s) | 8.5 min |
| D | ~100 | ~7 s | 924 | 330 s (2.8 tok/s) | 5.6 min |

**Causes, biggest first:**
1. Qwen3 "thinks out loud" (900–1,300 hidden words) before answering. At ~2 words/s, that alone is 5–11 minutes.
2. Writing was very slow (1.4–3 tok/s) because the model was split badly between the graphics card and the processor.
3. The editor sent a 2,000–5,700-token prompt and the model re-read it every time, which took 2.5–5 minutes before the first word.
4. Model loading was *not* the main problem.

### Phase 2: Engine and speed measurements (4–5 Dec)

We switched to **llama.cpp** (official prebuilt Windows builds, CPU and Vulkan) and measured everything.

**Test A: graphics card vs processor** (512 tokens read, 128 written):

| Model | Setup | Reading (tok/s) | Writing (tok/s) |
|---|---|---|---|
| Qwen2.5-Coder 1.5B | AMD card, all layers | **132.2** | 18.3 |
| Qwen2.5-Coder 1.5B | CPU, 4 threads | 80.8 | **20.2** |
| Qwen3 8B | CPU, 4 threads | 12.4 | 4.23 |
| Qwen3 8B | AMD card, 14 layers (Ollama-like) | **22.6** | 3.68 |
| Qwen3 8B | AMD card, 22 layers | 20.2 | 4.31 |
| *Qwen3 8B via Ollama (old setup)* | *14 layers on card* | *12–27* | *1.4–3.0* |

**What this showed:**
- The processor already writes at its **RAM speed limit**: 4.23 tok/s × 4.86 GB ≈ 20.5 GB/s, which is all the RAM can deliver. No programming language or setting can make it write faster. Only **fewer bytes per word** can: smaller models, reused work, or saved skills.
- A clean llama.cpp setup already beat Ollama: 4.2 vs 1.4–3 tok/s.
- The card reads prompts ~1.6–1.8× faster but does **not** write faster (see failures).

**Test C: saved reading (KV cache on SSD)**, with an ~2,100-token Python file and Qwen3-8B:

| | Without saved reading | With saved reading (after a full engine restart) |
|---|---|---|
| Reading the file | 108 s | **0.15 s** (restore from SSD) |
| Answering a new question about it | 119 s | **12 s** |
| Cost | none | 0.7 s to save, 312 MB file |

**About 30× faster answers on known material. This is the single biggest speed lever found in the project.**

**Hidden slowdown found and fixed:** the Vulkan build of llama.cpp slowed the processor's writing by ~38% even with no work on the card. The setting `--no-op-offload` removed it (8B: 2.47 → 3.64 tok/s in the same conditions).

**Drafting (speculative decoding)**, Qwen3-8B writing 200 tokens:

| Setup | New code (tok/s) | Code edit (tok/s) | Drafts accepted (new / edit) |
|---|---|---|---|
| 8B plain | 3.60 | 3.43 | – |
| + Qwen3-0.6B drafter on the AMD card | 3.44 (−4%) | 4.09 (+19%) | 70% / 99% |
| + Qwen3-0.6B drafter on the CPU | **3.95 (+10%)** | 4.16 (+21%) | 74% / 99% |
| + card drafter + copy-drafting | 3.62 (0%) | **4.41 (+29%)** | 70% / 66% |

Drafting works, but it gains only **10–30%** on this processor. Checking 3–4 drafted words at once costs this weak CPU almost as much as writing them. The same acceptance rates would give about 2× on a stronger machine.

**Thread and batch tests** ("knee test", 8B on CPU):
- 8 threads instead of 4 for writing: **+18%** (4.07 vs 3.45 tok/s).
- Using the second hyperthread for multi-word checks cut a 4-word check from 1.38× to **1.13×** the cost of one word.
- 4 parallel writers give 2.0–2.3× the total throughput of one; 8 writers add nothing more.

**Best graphics card settings** (later, 5 Dec night, with the RAM cleared of leftover engines):

| Model / setting | Reading (tok/s) | Writing (tok/s) |
|---|---|---|
| 8B, CPU only (previous setup) | 13.1 | 3.87 |
| 8B, 20 layers on card, flash attention, 8-bit KV, 8 threads | 16.5 | **5.18** (+34%) |
| **Qwen3-4B fully on the card** | **46.0** | **8.66** |

The 8B could not fit more than 20 layers on the 4 GB card. The **4B fully on the card** was about 2–3× faster per task than the 8B, and became the main brain. A hardware simulator built for the project predicted these numbers within about 10–15%.

### Phase 3: The first Atlas prototype (4 Dec)

A Python program (standard library only) with the ladder, three tools (shell with permission, files inside the project folder, open a website), crystallization v0, saved reading of each brain's fixed instructions, grammar-forced JSON tool calls, a task log and an energy estimate.

**First live run** with real models:

| Request | Handled by | Time |
|---|---|---|
| create a file hello.txt containing Hello Atlas | reflex model → skill saved | 2.05 s |
| create a file notes.txt containing Buy milk | **crystal, no AI** | **0.002 s** |
| open github.com | thinking model → skill saved | 28.3 s |
| open python.org | **crystal, no AI** | **0.002 s** |
| what is the capital of France? | thinking model | 12.4 s |
| What is the capital of France | **seen-before** | **0.000 s** |
| write is_prime(n) and save it | thinking model (correctly *not* saved as a crystal, because the content was AI-written) | 83.1 s |

8 of 8 succeeded. 37.5% of the tasks needed no AI. **Repeats were 1,000–14,000× faster** than the first run. A safety fix followed straight away: the saved skill "open {anything}" was too broad, so blanks are now limited to the shape of the original example.

### Phase 4: Benchmarks on the owner's daily work, and the over-fitting lesson (4–5 Dec)

The owner described their daily work: AI-assisted R&D and content, posting to several social sites and blogs, documents, their own CRM, coding, and replying to messages. We turned this into **Daily-10**, a benchmark of 15 runs covering 9 task types, and later wrote a **strict hidden checker** that was kept separate from Atlas. It rejected 68/68 known-bad outputs and passed 11/11 reference answers.

| Version | Daily-10 strict score | Main changes |
|---|---|---|
| v0 | 5/15 | first run, several Atlas bugs |
| v0.1 | 7/15 strict (10/15 by a softer check) | bug fixes |
| v0.2 | 8/15 | template fix, code self-tests |
| v0.3 | 12/15 | better repairs, bullet lists, date handling |
| **v0.4** | **15/15** | shell refuses web links, thread length rules, "read the notes first" reminder |

Then we tested on **Fresh-12**, 12 *unseen* tasks written by an independent agent that could not read Atlas's code. **Result: 1/12.** The 15/15 had been partly fitted to the 15 known tasks. Nine of the 11 failures were wiring problems in Atlas (the small model grabbing whole writing tasks, the big model looping or wandering through files) rather than writing quality.

After general wiring fixes (v0.5–v0.7) and a switch to the 4B brain on the card:

| Version | Daily-10 | Fresh-12 (unseen, then used for development) | Fresh-B (sealed final exam) |
|---|---|---|---|
| v0.4 (8B) | 15/15 | 1/12 | – |
| v0.5 (8B) | 11/15 | 4/12 | – |
| v0.6 (8B) | 12/15 | – | – |
| v0.7 frozen + 4B on card | 10/15 in 15 min | 5/12 in 21 min | **1/12** (Atlas's own checks claimed 12/12 OK) |
| v0.7 frozen + 8B | – | – | 2/12 in 61 min |

**Fresh-B was the real lesson:** improvements on development tasks did not carry over to sealed ones, and Atlas's own checks were blind to the real mistakes.

### Phase 5: Honesty and the large sealed exam, Fresh-C (6–8 Dec)

Fresh-C is 36 new sealed tasks in 3 independent sets, with very strict checkers (every detail must be right). We added a **fact ledger** (code lists the facts a task requires and ticks them off) and an **honest label** ("Verified" / "Not verified").

| Version (Qwen3-4B) | Strict | Checks passed | Said "OK" but wrong | Honestly flagged | Right answers wrongly flagged | Min/task |
|---|---|---|---|---|---|---|
| v0.8 base | 0/36 | 59% | **34** | 2 | 0 | 2.5 |
| v0.8 + fact ledger + honest label | 0/36 | 54% | 8 | 28 | 0 | 3.4 |
| v0.9 step 2 (type checks, 8B backup, data by code) | 0/36 | 54% | 8 | – | 0 | – |
| v0.9 step 3 (lessons, agree check, code selection) | 0/36 | 55% | **4** | 32 | 0 | 3.9 |
| v0.9 step 4 (Intelligence Compiler) | 0/36 | 50% | 7 | 29 | 0 | 3.4 |

**What this showed:** honesty works. False "OK" fell from 34 to 4, and no right answer was ever wrongly flagged. But **no version got a single Fresh-C task fully right.** Answers were often close (about 55% of individual checks passed) but missed a detail.

**The "plain Qwen vs Atlas" comparison (run 1a)**, an independent reviewer's key question: does Atlas's pipeline add anything over just giving the bare model the request and the files? Four setups ("arms") on the same 36 sealed tasks:

| Arm | Checks passed | AI time for 36 tasks |
|---|---|---|
| Plain Qwen3-4B (request + files in one prompt) | 52% | 1.5 h |
| **Atlas "speed" features** | **59%** | 1.6 h |
| Atlas "intelligence" features | 48% | 9.6 h |
| Both | 55% | 20.0 h |

No task fully passed in any arm. The speed setup beat plain Qwen by 7 points for 7% more time. The "intelligence" features cost 6–13× more time and scored *lower* (partly because of a bug in the code checker that was found and fixed afterwards). **Decision: the speed profile became the default.**

**A bigger brain: Qwen3-30B-A3B (mixture of experts).** It is an 18.56 GB file that uses only ~3B "active" parameters per word, streamed from the SSD on 16 GB of RAM:

| Setup | Reading (tok/s) | Writing (tok/s) |
|---|---|---|
| CPU only | 4.8 | 2.8 (unstable, disk paging) |
| 8 layers on card, `--no-op-offload` | 11.1 | **5.02** |
| *Qwen3-8B on CPU, for comparison* | *12.4* | *4.23* |

| Run on Fresh-C (36 tasks, speed features) | Checks passed | Time |
|---|---|---|
| 4B (run 1a speed) | 59% | 1.6 h |
| **30B MoE, 8 experts per word (run 1b)** | **63%** | 2.8 h |
| 30B MoE, 6 experts per word (run 1c) | 61% | 3.1 h |

The MoE was the most accurate brain tested (+4 points over the 4B), but it was ~1.75× slower and still had 0 strict passes. Using 6 experts instead of 8 wrote ~45% faster in a short test, but this did not carry over to real tasks, where most of the time is spent reading.

### Phase 6: The "Weights Lab": compressing the model (5–6 Dec)

We studied which parts of a model can be squeezed to fewer bits with the least damage (Qwen3-0.6B, 66 measurements), and built a simulator that chooses bits per part.

| File size | Standard format | llama.cpp's automatic allocator | **Our simulator's allocation** |
|---|---|---|---|
| 397 MB (4-bit) | damage 0.061 | 0.046 | **0.038** |
| 347 MB (3-bit) | 0.197 | 0.079 | **0.076** |
| 296 MB (2-bit) | 0.684 | 0.198 | **0.197** |

That is 38–71% less damage than the standard format at the same size, but only ~17% better than llama.cpp's own method at 4-bit and equal at 2–3 bits. It also ran 6–7% *slower*. Smart bit allocation is real, but it is not new.

**"Byte-wall staircase":** does a smaller file write faster? (Qwen3-8B, CPU)

| Format | Size | Writing (tok/s) | Speed vs 4-bit |
|---|---|---|---|
| Q4_K_M | 5.23 GB | 3.82 | 1.00 |
| Q3_K_M | 4.12 GB | 4.19 | 1.10 |
| Q2_K | 3.28 GB | 5.31 | 1.39 |
| IQ3_XXS (lattice-style) | 3.37 GB | **2.12** | **0.56** |

Simple formats turn ~70% of saved bytes into speed. The complex "lattice" format is *slower* even though it is smaller (see failures).

### Phase 7: Free-GPU experiments on Colab and Kaggle (5–9 Dec)

New speed ideas were tested on free cloud GPUs (Tesla T4) before any were built for the laptop. Each had a pass/kill line set **before** it ran.

| Experiment | Idea in plain words | Result | Verdict |
|---|---|---|---|
| (a) Pulse drafting | The big model passes hints to the small drafter | Drafts accepted 15% (vs 48% for a normally tuned drafter); 0.69× speed | **KILL** |
| (c) Noise-floor acceptance | Accept a drafted word when the big model is nearly undecided | +1.9 points acceptance, about +4% speed | Unclear, leans kill |
| (e) Certified short-list | Only compute the likely next words | 96.7% of the work still needed | **KILL** |
| (f) Skip neurons via a cheap preview | Skip ~half the model's "knowledge" neurons each word | Quality held (better than the 4-bit file itself), estimated +29% | **PASS on paper**, but see the laptop result in section 5 |
| (f2) Even cheaper previews | Make the preview in (f) cheaper | Quality failed at every setting | **KILL** |
| (g) 8× smaller short-term memory | Compress the KV cache into 256 numbers per layer | 24–46× too much error | **KILL** |
| (b) Water-filling bit planes | Spend bits where each weight matters most | Same quality with 1.11 fewer bits per weight than plain rounding | **PASS** (needs custom engine code; not compared with llama.cpp's formats) |
| MoE conversion | Split dense Qwen3-0.6B into experts without retraining | Even with a perfect expert choice, running 75% of the model costs +11% perplexity, and 50% costs +55–90% | **KILL** |
| Fact-fix adapter (LoRA) | Train a small add-on that keeps every required fact | Training-data check produced only 2 valid examples of 40; the safety gate correctly stopped the run | Not run (parked) |

Practical problems on the free tiers were common. Colab hit its GPU usage limit, Kaggle queues lasted from 11 to 30 hours, and idle sessions were shut down after ~40 minutes.

### Phase 8: The simulation lab and research library (6 Dec)

To "think before testing", we built two tools that run with no AI cost:
- **A research library** of 1,155 arXiv papers in 10 areas, ranked by citations, including a 101-paper list the owner curated (all 101 were checked to exist; one was mislabelled).
- **A simulator** (`lab/sim/atlas_lab.py`), fitted to real runs, that scores combinations of 33 techniques (262,144 combinations in about a minute), with pair effects and laptop memory limits.

The honest record of the simulator:
- **Its main accuracy prediction failed.** It predicted that the "Intelligence Compiler" would add about 12 points. Measured, the compiler scored *lower* (50% vs 55%). Its absolute accuracy numbers are therefore not treated as findings.
- **Its time predictions were good.** For the 30B MoE run it predicted 2.8 h exactly, and 66% accuracy against 63% measured (inside its 60–70% band).

### Phase 9: Building for real use: forms, web pages and Windows apps (9–10 Dec)

The owner decided to stop experimenting and build. The new principle was **"reads little, writes almost nothing"**: code does the exact parts (emails, phone numbers, amounts, dates) and the model only makes judgment calls. The main model became **Qwen3.5-4B** (Apache 2.0, March 2026) on llama.cpp b13098, fully on the graphics card, writing ~8.4 tok/s.

**Page map:** instead of the model reading a whole web page, code lists only the visible controls.

| Page | Raw page (tokens) | Page map (tokens) | Smaller by |
|---|---|---|---|
| Local lead form | 422 | 138 | 3× |
| Wikipedia search | 13,740 | 196 | 70× |
| GitHub login | 11,384 | 107 | 106× |
| Hacker News | 8,129 | 1,389 | 6× (link-heavy) |

**Form filling with recipes** (30 notes: 10 tuned, 10 held-out, 10 written fresh; a note counts only if every field is right and nothing is invented; Submit is never clicked):

| Path | Score | Time per form | AI words written |
|---|---|---|---|
| A: AI reads the form map (first time) | 25/30 (was 18/30 before fixes) | 26–30 s | ~155 |
| **B: saved recipe + structured data, no AI** | **30/30** | **0.1–0.3 s** | **0** |
| B2: recipe + AI extracts only the blanks | 28/30 (was 21/30) | ~12 s | ~49 |
| B3: B2 + saved reading + compact answers | 29/30 | 7 s plugged in | ~45 |

Key fixes: (1) plain code for emails, phones and amounts ("12k" → 12000) took those fields from frequent errors to 10/10; (2) **"show me the words"**: for yes/no fields (like consent), the model must quote the deciding phrase from the note, and code checks that the quote really exists.

**Windows apps** (via UI Automation, no screenshots): open apps by name (151 Start-menu apps indexed), read on-screen text, and let the AI pick one step at a time. Saved app recipes then replay with new values and no AI:

| Job | AI, first time | Saved recipe, new values, no AI |
|---|---|---|
| Calculator multiply | 14 s | 2.4 s |
| Installed RAM (from Settings) | 31 s | 2.7 s |
| Notepad: write a line and save | 79 s | 5.8 s (file checked) |
| Folder file list (Explorer) | 48 s | 2.5 s |

**Long writing test:** a 1,109-word essay in 156 s and a 635-word research hypothesis in 96 s, a steady 8.25–8.28 tok/s. The writing was fluent, but the hypothesis had real weaknesses: it claimed cause and effect from an observational design and wrote "data suggests" before any data existed. Small models need checking.

### Phase 10: The desktop assistant "Yuna" (10 Dec)

The owner asked for a proper app with a friendly character that works by voice. Everything runs locally. Here is what was built, with the measured numbers:

**Window and character**
- An app window (Microsoft Edge in app mode, local server on port 8765) plus a **floating buddy**: an animated character in a see-through, always-on-top window in the bottom-right corner (pywebview + WebView2). She breathes, blinks, glows while listening, shows sparkles while thinking, moves her mouth while speaking, and her eyes follow the mouse.
- Five round icons around her: Talk, Chat, Minimize, Open full window, Close.
- **Saved chats**, ChatGPT-style: every conversation is saved on the laptop only, grouped by Today / Yesterday / This week, searchable, and can be reopened and continued.

**Ears (speech to text): whisper.cpp, fully offline**

| Setting | Time per spoken command |
|---|---|
| whisper small, default settings | ~20 s |
| whisper small, `-l en -nt -ac 768` | 5.2 s |
| **whisper base.en q5_1** (today) | **1.0–1.6 s**, 6/6 test commands right |

Listening learns the room's background noise and sends after ~1.8 s of quiet. Hint words help with names ("LinkedIn" was being heard as "Linton").

**Voice (text to speech)**
- Started with Windows' built-in voices (robotic), then **Piper** (0.6–1.5 s per sentence; kept as fallback), then **Kokoro-82M** via kokoro-onnx (natural; ~1.1 s for a short phrase, 2.3 s per sentence on this CPU). The owner can choose from several voices, or Microsoft's online voices (in that case the spoken text goes to Microsoft).
- Yuna speaks sentence by sentence *while* writing. An instant spoken acknowledgement starts **0.4 s** after the request.
- **Time to first real spoken words: 7.9 s → 5.2 s.** This came from saved reading for chat (first words on screen 3.2 → ~2.0 s), breaking speech at earlier pauses, and freeing CPU threads the engine was wasting while waiting for the card. Gaps between spoken pieces are now ≤0.5 s.

**Brain and tools**
- Clear commands take instant code shortcuts (open an app or site, calculate, play on YouTube, weather).
- Everything else goes to a **planner**: Qwen3.5-4B writes a short JSON plan (up to 4 steps, held to a grammar) from 12+ tools: open, play, search, write, edit, Notepad, copy, research, calculate, act inside a Windows app, type into an AI app, draft a message, read the inbox, and *ask a clarifying question*. With saved reading, each plan takes **3–6 s**. If a step fails, the planner must try a different step.
- **Research:** official Wikipedia and OpenAlex APIs (~6 s to gather 3–4 sources). A cited 141-word brief took 47.9 s, most of it the model reading sources.
- **Deep web search:** a human-paced Bing search in the Atlas browser, then up to 8 results opened, ~220 best-matching words kept per page, plus Wikipedia/OpenAlex, and finally a cited report. One test produced 6 sources and a 208-word report in **149 s**. If a site shows a "prove you are human" check, Yuna stops and falls back to open sources. She never bypasses it.
- **Weather in chat** via Open-Meteo (free, no key).
- **Messages:** Yuna drafts and shows an editable card with To / Subject / Message. **Nothing is sent until the owner presses Send.** Each draft can be sent only once.

**Measured examples in the app:** "18% of 4500" in 0.1 s (code); "open Notepad and write a short poem about rain" in 11.7 s; "put it in Notepad" follow-up in 4.1 s; "open calculator" in 1.5 s; playing a named song on YouTube in 1.5 s; "book me a flight" → Yuna asks for from / to / date, then opens a flight search; "email my boss I'll be late" → a draft card, not sent.

The full test suite has **490 automated tests**, all passing.

---

## 5. What did NOT work: failures and dead ends

This section matters as much as the successes. Each item has the measured number and the reason.

### Speed ideas that failed

| What we tried | Result | Why |
|---|---|---|
| **"Put the main brain on the graphics card for native speed"** (the early key hypothesis) | The card reads prompts 1.6–1.8× faster but does **not** write faster (8B: 3.68–4.31 vs 4.23 tok/s on CPU) | The WX3200's Vulkan driver lacks fp16 and integer-dot maths, so the card is held back by computation, not memory speed |
| **Drafting with a Qwen2.5 model for a Qwen3 model** | Did not run at all: "target and draft vocabs are not compatible" | Different model families use different vocabularies. Drafting needs the same family. |
| Drafting with a matched Qwen3-0.6B | Works (70–99% accepted) but only **+10–30%** | This processor is weak at checking several words at once |
| Drafter on the graphics card instead of the CPU | −4% on new code (vs +10% on CPU) | Synchronisation overhead between the devices |
| **Lattice / codebook compression** (IQ3_XXS) | A smaller file wrote **44% slower** (2.12 vs 3.82 tok/s) | Unpacking the complex format costs more processor time than the bytes it saves |
| Smart bit allocation (Weights Lab) | Only ~17% better than llama.cpp's own allocator at 4-bit, equal at 2–3 bits, and 6–7% slower | llama.cpp already does a similar thing. Not new. |
| **Pulse drafting** (Colab) | 0.69× speed; drafts accepted only 15.2% | Feeding the big model's internal state to the drafter this way hurt it |
| Certified short-list for word choice (Colab) | 96.7% of the work still needed | No saving |
| **Skip-neurons (C1)** | Passed in Colab (skipping ~48% of neurons costs less quality than 4-bit, estimated +29% speed), but on the laptop: **0.98–0.99× writing speed** in a quiet re-run (0.80–1.07× in a busy one) | The "preview" that decides which neurons to skip touches every weight anyway, so processor work rose ~40% while the bytes fell 32%. Not worth an engine patch. |
| Cheaper skip previews (f2, Kaggle) | Quality failed at every setting (1.58× and 3.70× the 4-bit file's error) | |
| 8× smaller short-term memory (g, Kaggle) | 24–46× too much error | |
| Noise-floor acceptance (c, Kaggle) | +1.9 points acceptance, about +4% speed | Real but too small to build |
| Converting dense Qwen into experts (Kaggle) | +11% perplexity at 75% of the model, +55–90% at 50% | Too much quality loss for too little saving |
| **GPU format sweep** (4B on the card) | Best format only 1.08× faster (kill line 1.15×); the smaller Q3_K file was *slower* (6.74 vs 8.51 tok/s) | The card is limited by unpacking work, not memory, so file format is not the lever |
| AMD driver update | Not installed (owner's decision) | The missing maths features are absent in the chip itself (a Polaris chip), so a driver would very likely not help |
| 6 experts per word on the 30B MoE | +45% writing in a short test, but **lower accuracy (61% vs 63%) and slower overall** on real tasks | Real tasks are dominated by reading time, which this does not speed up |

### Quality ideas that failed or disappointed

| What we tried | Result | Why / lesson |
|---|---|---|
| **Tuning rules to the owner's 15 known tasks** | Daily-10 reached 15/15, then **1/12 on unseen tasks** | Over-fitting. Task-specific rules do not transfer. |
| **Wiring fixes that raised the development score** | Fresh-12 rose 1/12 → 5/12, but the sealed Fresh-B scored **1/12** | Same pattern again. Only sealed exams tell the truth. |
| **Atlas's own checks** | Claimed 12/12 OK on Fresh-B when 11 were wrong; 34 false "OK" of 36 on Fresh-C before the honesty layer | The checks could not see missing facts. The honesty layer fixed most of this (34 → 4). |
| **Best-of-4 drafts** | 3/8 fixed, the same as one draft, with **+47% time** | The model's mistakes are systematic, not random, so more tries repeat them |
| Bigger brain (8B instead of 4B) on Fresh-B | 2/12 vs 1/12, at 2× the time | With n = 12 this is within noise. Not the main bottleneck on those tasks. |
| **Fact ledger as an accuracy tool** | Strict 0 → 0; checks passed 59% → 54% | It *detects* missing facts well (great for honesty), but its single repair attempt did not fix them and sometimes damaged the draft |
| **"Intelligence" features** (run 1a) | 48% vs 59% for the simple speed setup, at 6× the time | Extra machinery added cost and new failure points (including a checker bug, since fixed) |
| **Intelligence Compiler v1** | 50% of checks vs 55% before; false "OK" rose from 4 to 7; slightly faster | AI-written sections came out too short and dropped facts. Kept switched off. |
| 8B backup in step 2 | Never actually ran: "not enough free memory: 1.7 GB free, 6.2 GB needed" (skipped 21 times) | An Atlas bug, later fixed with a "swap" (unload the 4B, run the 8B, reload) |
| 8B swap once working | About 75% of all AI time in the intelligence arm; some calls took 1,500–6,400 s due to memory pressure | Too expensive. A time guard was added (max 300 s per call, 600 s per task). |
| Crystals v0 | Saved **0 of 12** benchmark tasks as skills | It matched request words *inside* other words ("at" inside "date"). Fixed in v1 (2 full crystals: ~32 s → 6 ms, identical output). |
| "Half-crystals" (replay the reading, AI rewrites the text) | Only 2–13% faster | By then the planning was already done by code; writing is nearly all of the time. Not applied. |
| Simulator's accuracy predictions | Predicted the compiler at about +12 points; measured −5 | Techniques overlap far more than assumed. Its time predictions remain useful. |
| Fact-fix LoRA training (Kaggle) | Never trained: 2 of 40 teacher texts passed the data checks | Data recipe too strict; parked |
| Code from the small models | Coding tasks stayed weak in every exam (0/4 on Fresh-B; 5–11% of checks on some Fresh-C coding tasks) | The 4B's code repairs do not converge; edge cases are missed |

### Assistant and app problems found along the way

| Problem | What happened | Status |
|---|---|---|
| **Claiming actions it did not do** | The 4B said it opened browser tabs without calling the tool; early Yuna said "done" when nothing appeared on screen; chat once invented that a video was "highly rated" | Fixed in code: actions need a real tool call, every opened window is checked to be in front, chat is told it cannot act, explanations may only describe what Yuna actually did |
| Plain web search engines | DuckDuckGo answered with an anti-robot check | Not used. Official Wikipedia and OpenAlex APIs instead, and deep search stops at any human check. **Never bypassed.** |
| Typing into Windows 11 Notepad | Dropped letters ("Meeting mmmmmm") | Replaced with UI Automation set-value, or paste with the owner's clipboard restored afterwards |
| Saving too early | Ctrl+S sent while a long paste was still landing, leaving a stray "s" | Script now waits and confirms the save |
| Fuzzy app matching | "codecs" opened Node.js (match score 0.615 against a 0.6 cut-off) | Cut-off raised to 0.82, plus aliases and package-ID matching |
| See-through buddy window: **clicks did nothing** | Windows decided click-through from the transparent background, so every click fell through to the window behind. Earlier tests had wrongly passed because they clicked a preview copy. | Fixed: the page reports where the visible parts are every 150 ms and those spots are painted in an invisible-but-clickable colour. Verified with real mouse clicks. |
| Transparency hacks that were dropped | Forcing repaints made the buddy invisible; letting the page paint the background broke transparency; resizing after creation made the buddy huge; a big clickable ring showed as a faint grey disk; measuring cursor distance from Python was unreliable due to screen scaling | Dropped |
| App server quitting while the window stayed open | Edge slows timers in background windows, so "still alive" pings stopped | Now watches the window process itself |
| Kokoro int8 / fp16 | int8 would not run on this onnxruntime; fp16 was slower than fp32 on this CPU | Uses fp32 |
| Voice problems in a real conversation | Yuna cut the owner off mid-sentence, misheard a jumbled sentence, and played the wrong music without saying what it was | Fixed: adaptive quiet detection, messy requests go to the model for search words (or Yuna asks), and she announces the exact video title |
| Laptop on battery | About 40% slower, and it went to sleep in the middle of long tests (one test case showed 16 h) | Keep it plugged in for long runs |
| Long folder path | pip failed with WinError 206 and pytest could not be installed | Project moved to a short path. Tests use built-in `unittest`. |

### Trying MLX-style speed on the Windows graphics card (2026-12-11)
The owner found MLX (Apple's own engine) about **2x faster** than llama.cpp for the same Qwen jobs on an 8 GB M1.
MLX only runs on Apple chips, so we tested its ideas on this laptop's AMD WX3200 (Qwen3.5-4B, llama.cpp b13098 Vulkan).

| Idea | Result (words/s, today = 8.5) | Why |
|---|---|---|
| Simpler 4-bit format like MLX's (Q4_0) | 9.0 (+6%) | The card reads weights at only ~26 of ~96 GB/s: memory is not the limit |
| Profile per GPU job | — | ~900 jobs per word; tiny jobs (norms, copies, scales) take about half the time. The chip lacks fp16 and int-dot (hardware, not driver) |
| Check several words per pass | 1 → 8.8, 4 → 22, 8 → 31 tokens/s throughput | Extra words per pass are nearly free on this card |
| Built-in MTP drafter (guess ahead) | 9.7 best (n=2), 6.7 at n=6 | Guesses are good (45–95% accepted) but each guess reads its own 248k-word vocabulary table, and it barely fits in 4 GB |
| N-gram (copy) guessing | 5.7–8.4 | Fresh writing has nothing to copy |

**Lesson:** on this card the cost is per-job overhead and shader efficiency, not bytes. A real 2x would need engine work:
fused shaders for the tiny jobs and a drafter that shares the main model's vocabulary (building llama.cpp ourselves).
On the Mac, the owner's measurement decided it: **Yuna's Mac brain now runs on MLX** (`atlas/mlxserver.py` in the Yuna repo).

### Nuance and Windows engine work after MLX (2026-12-11)
**Contrastive writing (more specific wording, no training).** Each word is scored (1+b)*logP(4B) - b*logP(0.8B), among words the 4B finds plausible. On 4 LinkedIn-style tasks the cliche count did not reliably drop (7/9/10/7, then 10/9/9/10 on a rerun); b = 1.0 was more concrete on stories but once invented a name. Mixed result, not switched on. First version was ~30% slower because every word went through llama-server's prompt path (~160 ms instead of 119 ms).

**Fix: llama.cpp's library inside Yuna's own process** (`atlas/llamalib.py`, ctypes over the official `llama.dll`). Every word now takes the engine's fast path and returns all 248k word scores; both models run side by side (big on the card, small on the CPU). Contrastive writing now costs no speed (8.55 vs 8.48 words/s). Yuna's Windows brain switched to it (`atlas/mlxserver.py --engine llamacpp`, same HTTP interface, llama-server as fallback); greedy answers identical to llama-server; grammar answers via llguidance.

| Speed step | Result | Verdict |
|---|---|---|
| Several answers at once (one pass per word for all) | 1 = 8.4, **2 = 13.8**, 4 = 12.4 words/s total; 8 do not fit in 4 GB | Kept as a library feature |
| Built-in MTP drafter, in-process | Needs a lower-precision model + half the memory to fit; its own share ~+8% | Skipped |
| Merge side-by-side weight jobs (repacked GGUF, 56 merges, names llama.cpp already reads) | Same words, same speed (117.6 vs 116.9 ms) | No gain: independent jobs already run together |
| Built-in Vulkan switches (MMVQ, graph optimize, nodes per submit) | All within noise | No gain |
| Own llama.cpp build + tuning: 8 rows per weight job, one L2_NORM instead of RMS_NORM+SCALE | **119.5 -> 112.5 ms/word**; Yuna chat 122 -> 115 ms/word | Kept (patch in the Yuna machine's engine-patches) |

**Lesson:** on this old AMD card (no fp16, no int-dot) the remaining cost is the weight-reading shader itself (31-40 of ~96 GB/s) and chains of dependent tiny jobs; and after ~1 minute of non-stop writing the card drops to ~5 words/s whatever the software (heat/power limit). A bigger gain would need new GCN-specific shaders.
Writing-quality and correctness methods in one place: `design/NUANCE-AND-CORRECTNESS.md`.

### Dropped from the plan entirely
- **Running on several devices** (distributed inference): the owner chose one laptop only.
- **Pulse decoding and lattice codes:** stay dropped even in combination, according to the simulator.
- **Splitting dense Qwen into experts without retraining:** killed by the perplexity results.
- **The 30B MoE as the everyday brain:** most accurate, but too slow and too large beside normal apps.

---

## 6. What works today

| Capability | State | Number |
|---|---|---|
| Saved reading (KV cache) | Working, used for the planner, chat and form filling | ~30× faster answers on known material |
| Saved skills / recipes, no AI | Working for forms and Windows apps | Forms 30/30 in 0.1–0.3 s; apps 2.4–5.8 s |
| Main brain Qwen3.5-4B on the graphics card | Working | ~8.3 tok/s writing, ~46 tok/s reading |
| Voice in (whisper.cpp base.en) | Working, offline, English | 1.0–1.6 s per command |
| Voice out (Kokoro, Piper fallback) | Working, offline | First spoken words 5.2 s (acknowledgement at 0.4 s) |
| Planner with tools and clarifying questions | Working | 3–6 s per plan |
| Floating buddy, main window, saved chats | Working | – |
| Research (Wikipedia / OpenAlex) and deep web search | Working | ~48 s brief; ~149 s deep report |
| Message drafts with Send-on-click only | Working with a test channel; Gmail draft card shown | Real sending not yet tested (see limits) |
| Honest "Verified / Not verified" labels (benchmark pipeline) | Working | False "OK" 34 → 4 of 36 |
| Automated tests | 490 passing | – |

**Speed overall:** the original setup took 5–13 minutes per answer. A new AI task now takes seconds to a few minutes, depending on length. Repeats of saved skills are near-instant, and simple commands are handled by code in well under a second.

---

## 7. How to run it

The app code and full setup guide are in the separate repository [yuna-desktop-assistant](https://github.com/hamxa9696/yuna-desktop-assistant).

The model files and engines are **not** in this repository (see Credits). The project expects them in `models/` and `engine/`, downloaded from official sources. Windows is required for the app and the Windows-app tools.

- **Yuna (the desktop app):** double-click `Atlas.bat`, which runs `.venv\Scripts\pythonw -m atlas.ui`. It opens the buddy / app window with a local server on port 8765, and starts Qwen3.5-4B (port 8792), whisper.cpp ears (port 8793; `base.en q5_1`, `-l en -nt -ac 768`) and the Kokoro voice (in-process). Everything stops about 45 s after the window closes. Set `ATLAS_CLASSIC=1` to use the full window instead of the corner buddy.
- **Old command line:** `python -m atlas` (interactive) or `python -m atlas "request"`.
- **Forms:** `.venv\Scripts\python -m atlas --form <url-or-file> "note"`. This stops before Submit, and on the first run asks to save a recipe. Or use `--form <url> --data slot=value ...` (no AI).
- **Tests:** `python -m unittest -v tests.test_atlas` (full suite: `python -m unittest discover tests`).
- **Engine:** llama.cpp in `engine/` (Vulkan and CPU builds; b12977 for the Qwen3 experiments, b13098 for Qwen3.5).
- **Python:** core code uses only the standard library. The app's extras (Playwright driving the installed Edge, pywinauto, pywebview, kokoro-onnx) live in a project-only virtual environment `.venv`.

Code map: `atlas/ui/` (server, window, buddy), `atlas/assistant.py` and `atlas/agent.py` (routing, planner, tools), `atlas/research.py` and `atlas/deepsearch.py`, `atlas/services.py` (engines), `atlas/formfill.py` and `atlas/formrecipes.py`, `atlas/apps.py`, `atlas/appagent.py` and `atlas/appmap.py`, `atlas/crystals.py`, `atlas/ladder.py`.

---

## 8. Known limitations

- **Gmail and WhatsApp reading and sending are untested.** The code was written from those pages' structure and is waiting for the owner to sign in to them in the Atlas browser (Yuna never types passwords or codes). LinkedIn messages and Facebook / Instagram reading are not built.
- **Small-model factual slips.** One deep-search report quoted two contradictory price figures without noticing. A generated research hypothesis claimed cause and effect it could not support. **Check numbers and claims.**
- **Unseen complex tasks are still rarely fully right.** On the 36-task sealed exam, no setup got every detail of any task right. The best got 55–63% of individual checks. Honest labels help, but they do not fix the mistakes.
- **Code writing by the small models is weak** on unseen tasks.
- **Speed ceiling on this laptop:** about 8–9 words/s for new text with the 4B on the card, and about 4–5 with an 8B. The 15–20 words/s target for brand-new text is not physically reachable with this RAM. It can only *feel* that fast through saved reading, saved skills, code doing the exact parts, and speaking while writing.
- **Voice is English-only** by setting. Commands are heard in windows of ~15 s. There is no wake word yet.
- Research reading is slow on the 4B (~25 words/s of sources).
- The energy receipt is still an estimate (time × typical watts), not a battery-sensor measurement.
- The name "Yuna" is also used elsewhere (a fictional character and a singer), so a trademark check is needed before any public launch.

---

## 9. Next steps and later phases

**Near term (planned):**
1. Test real Gmail / WhatsApp reading and drafting once the owner signs in.
2. Wire form and app recipes into Yuna's chat, so that a repeated job becomes a no-AI recipe automatically.
3. Shorter app maps (only the relevant pane) and saved reading per app, since the AI currently reads 800–1,700 tokens per app job.
4. "Template crystals": the AI writes a template once, and after that the job runs with no AI.
5. The owner's 10 real daily tasks, judged by the owner, plus a brand-new sealed exam nobody tuned on.

**Later phases (not started):**
- Fine-tune the small model as a crystal matcher, and train the larger model to write crystals.
- Add-on skill modules (LoRA), starting with "keep every fact" (the training job is ready but parked).
- Layer pruning, Medusa heads, nightly personal learning.
- An optional custom engine kernel combining water-filling bit planes and skip-neurons. The simulator says skip-neurons only pays off together with the bit-planes kernel. Kill line: <1.1× writing speed on the laptop.
- Screen other open models in the same size class on the same tasks.
- Windows GPU engine work (from the MLX test): fused shaders for the tiny per-word jobs, a drafter sharing the main vocabulary. Needs a self-built llama.cpp.

---

## 10. The big lessons

1. **Speed on a laptop is a memory-bandwidth problem**, not a programming-language problem. Only fewer bytes per word, fewer words written, or reused work make it faster.
2. **Saved work beats faster thinking.** Saved reading (~30×) and saved recipes (no AI, milliseconds to a few seconds) were the biggest wins.
3. **Let code do the exact parts.** Emails, phone numbers, amounts, dates and totals by code went from frequent errors to 10/10. The model should only make judgment calls.
4. **Tuning to known tasks fools you.** 15/15 on known tasks became 1/12 on unseen ones. Only sealed exams and strict independent checkers tell the truth.
5. **A small model's mistakes are systematic**, so more drafts do not help. Checks, code and targeted repairs do.
6. **Honesty first.** An assistant that says "not verified" when unsure is usable. One that says "OK" wrongly is not. Actions must be backed by a real tool call and checked on screen.
7. **Every clever idea gets a cheap kill test first.** Most compression ideas that looked good on paper failed on this specific processor.

---

## 11. Credits and licences

**Built on Qwen.** The language models are from the Qwen family by Alibaba Cloud's Qwen team (Qwen3-0.6B, Qwen3-4B, Qwen3-8B, Qwen3-30B-A3B, Qwen3.5-4B, Qwen2.5-Coder-1.5B), released under the **Apache 2.0** licence. Qwen3.5-4B GGUF files come from ggml-org (llama.cpp's official organisation) on Hugging Face.

Other open-source projects and services used:
- **llama.cpp** (ggml-org): the inference engine (official Windows CPU and Vulkan releases).
- **whisper.cpp** (ggml-org) and the Whisper models: offline speech-to-text.
- **Kokoro-82M** via **kokoro-onnx**: the natural offline voice.
- **Piper** (rhasspy) and its voices: fallback offline voice.
- **Playwright** (driving the installed Microsoft Edge), **pywinauto** (Windows UI Automation), **pywebview** (floating buddy window).
- **Open-Meteo**: weather (free, no key).
- **Wikipedia API** and **OpenAlex API**: open sources for research.
- **arXiv** and **Semantic Scholar**: the research library.
- **Ollama**: the original setup, whose model files were used in early tests.
- Free GPU time from **Kaggle** and **Google Colab** for experiments.
- Development was done with Claude Code (Anthropic's Claude models) as the coding, design-review and testing assistant. The owner made the decisions.

**Model files are NOT included in this repository.** They are large and are downloaded separately from the official Hugging Face repositories and GitHub releases named above. Each download was checked against its published SHA-256 fingerprint. The `models/`, `engine/`, `workspace/`, `data/` and `bench/logs/` folders are excluded from git. `workspace/` holds personal data such as saved chats, browser profiles and voice recordings, and `bench/logs/` holds private app logs.
