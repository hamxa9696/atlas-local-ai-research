# Project Atlas (working name)

R&D project. The owner is **non-technical**: Claude writes, runs and explains everything
in plain language; the owner makes the decisions.

**Budget: $0.** Free tools, this laptop, free Kaggle/Colab GPUs only.

## Vision

A local AI agent that does day-to-day computer work (coding, files, browser, MCP tools)
fast on ordinary 8–16 GB laptops, built on open Qwen models (Apache 2.0: we may modify
and rename them; always credit "built on Qwen").

### Core innovations
1. **Skill crystallization.** When a task succeeds, turn it into a small tested script with
   blanks (a "crystal"). Next time, run the crystal with NO AI: instant, near-zero energy.
   If a crystal breaks, the AI repairs it.
2. **Two brains + ladder.** request → (1) seen-before match → (2) crystal →
   (3) reflex brain Qwen 0.5–1.5B → (4) thinking brain Qwen 7B coder → (5) optional cloud.
   Escalate early when unsure.
3. **Never re-read.** Save the model's processed context (KV cache) to disk and reload it
   instead of recomputing; later, per-file caching of the owner's codebase.
4. **Write fewer words.** Speculative decoding (reflex brain drafts for the 7B), copy
   unchanged lines in code edits, auto-write the fixed JSON parts of tool calls.
5. **Energy receipt.** Estimate energy per task; track % of tasks done without AI.

### Later phases (NOT now)
Fine-tune the reflex brain as a crystal matcher, train the 7B to write crystals, skill
adapters (LoRA), layer pruning, Medusa heads, nightly personal learning.

## Phase 1 (current): measure and build the runtime, no model training
- Step 0: Setup (this file, PROGRESS.md, local git repo).
- Step 1: Diagnose hardware + Ollama; explain why VS Code Qwen takes 5–8 min per answer.
- Step 2: Baseline: generation speed AND prompt-reading speed of the installed Qwen.
- Step 3: Engine: llama.cpp (official prebuilt Windows CPU/AVX2 release) with
  Qwen2.5-Coder-7B-Instruct GGUF Q4_K_M + Qwen2.5-0.5B or 1.5B-Instruct GGUF.
  Measure (a) plain, (b) KV cache save/restore from disk, (c) speculative decoding.
- Step 4: Python agent prototype: ladder skeleton, 3 tools (shell command, ALWAYS ask
  permission first; read/write files inside project folder; open URL in browser),
  crystallization v0 (save successful task as parameterized script, replay without AI).
  Time each path.
- Step 5: Ask the owner for 10 daily tasks; run each; report crystals and repeat speed.

## Rules (always follow)
- Explain each step before doing it, in plain language. **Pause for the owner's OK at the
  end of each step.**
- **Ask before ANY download over 1 GB** (say name, source, size) and before installing
  anything system-wide.
- Only well-known, official sources: GitHub releases of llama.cpp, Hugging Face Qwen /
  official repos, mainstream PyPI packages. No random scripts.
- **Never delete files or run destructive commands** without the owner's explicit yes.
- Report real numbers, including failures. **Log every result and decision in PROGRESS.md.**
- Git: commit locally only. **Never push anywhere.**

## Model gates (decided 2026-12-04)
- **Building Atlas:** Fable 5.2 = most ambitious/novel design · Opus 5.5 = judgment (plans, architecture, reviews) · Sonnet 5.5 = routine coding · Haiku 5.5 = mechanical (benchmark loops, log scans; return summaries only).
- **Inside Atlas:** gate 0 seen-before → gate 1 crystal → gate 2 reflex Qwen3-0.6B → gate 3 brain (now qwen3:8b from Ollama) → gate 4 cloud (off).
- Focus: **coding + content/sales workflows** (decided 2026-12-04). CRM = owner's own "the owner's CRM". Posting = Atlas drafts, owner publishes. Sending messages always needs owner's yes.

## Measured facts to remember (details in PROGRESS.md)
- CPU writing is capped by RAM speed (~20 GB/s): 8B ≈ 4.2–4.4 tok/s max. Faster = fewer bytes per word.
- AMD WX3200 (Vulkan) reads prompts faster, does NOT write faster. Use `--no-op-offload` with the Vulkan build or CPU writing drops ~38%.
- Saved reading (KV cache on SSD) = ~30× faster answers on known context. #1 lever.
- Drafting: Qwen3-0.6B works with Qwen3 targets (not Qwen2.5); only +10–30% on this CPU.
- Project lives in C:\atlas (moved 2026-12-09 from a long path). Browser/app tools live in the project venv `.venv` (Playwright drives installed Edge; pywinauto). Core code stays standard-library; tests use `unittest`.
- Build phase (2026-12-09): "reads little, writes almost nothing". Small model = Qwen3.5-4B on llama.cpp b13098 (fully on GPU). Code does exact things (emails, phones, amounts, notes); the model does only judgment; recipes replay forms with no AI.
- Qwen3.5 is a hybrid model: llama.cpp cannot rewind its memory mid-prompt, so saved reading = save the slot exactly at the end of the fixed instructions and restore it per call (atlas/formfill.ask_fast).
- Laptop on battery = ~40% slower and it sleeps during long tests: keep it plugged in.

## How to run
- **Atlas app (2026-12-10):** double-click the desktop "Yuna" icon (assistant renamed Yuna 2026-12-10; code/folder names stay atlas) or `Atlas.bat` (= `.venv\Scripts\pythonw -m atlas.ui`). Edge app window + local server on port 8765; starts Qwen3.5-4B (port 8792) and whisper.cpp ears (port 8793, base.en q5_1, `-l en -nt -ac 768`, ~1.3 s) and Kokoro voice (in-process, kokoro-onnx in .venv, models/kokoro); stops them ~45 s after the window closes. Code: atlas/ui/ (server.py, index.html), atlas/assistant.py (intent routing + tools), atlas/research.py (Wikipedia + OpenAlex APIs; web search engines block programs, never bypass), atlas/services.py.
- Old CLI: `python -m atlas` (interactive) or `python -m atlas "request"`.
- Forms: `.venv\Scripts\python -m atlas --form <url-or-file> "note"` (stops before Submit; first run asks to save a recipe) or `--form <url> --data slot=value ...` (no AI).
- Tests: `python -m unittest -v tests.test_atlas`
- Engine: llama.cpp b12977 in `engine/` (Vulkan + CPU builds). Drafter/reflex: `models/qwen3-0.6b/`.
