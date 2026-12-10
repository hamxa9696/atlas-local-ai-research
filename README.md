# Atlas

**A private AI assistant that runs entirely on an ordinary laptop, for $0. Built on Qwen.**

Atlas is an R&D project. Its goal is a local assistant that does everyday computer work — writing, research, coding, forms, the browser and Windows apps — on a normal 8–16 GB laptop, with no paid services and nothing leaving the machine unless the owner chooses. The assistant you talk to is called **Yuna** (earlier names: Atlas, then briefly Pari). The main ideas are: save a successful task as a reusable "recipe" that later runs with **no AI at all**; save the model's processed reading to disk so it **never re-reads** the same material; let **code do the exact parts** (emails, numbers, totals) so the model only makes judgment calls; and be **honest** when a result is not verified. Everything was measured on a 2018 business laptop (Intel i7-8565U, 16 GB RAM, AMD Radeon Pro WX3200 4 GB).

Full write-up with every result and every failure: **[REPORT.md](REPORT.md)**.

The assistant app itself (code, setup, tests) is in its own repository: **[yuna-desktop-assistant](https://github.com/hamxa9696/yuna-desktop-assistant)**.
This repository holds the research: the report, the full day-by-day log ([PROGRESS.md](PROGRESS.md)), plans, benchmark
inputs and results (`bench/`), the simulation lab (`lab/`), free-GPU experiments (`kaggle/`) and design studies (`design/`).
Personal names, places and file paths in the logs were replaced with neutral ones before publishing.

## Key results

| What | Result |
|---|---|
| Old setup (Qwen3-8B via Ollama in VS Code) | 5–13 minutes per answer |
| Saved reading (KV cache on SSD) | known material: 119 s → **12 s** (~30× faster) |
| Main model Qwen3.5-4B fully on the graphics card | ~8.3 words/s writing (8B on the CPU: ~4.2, capped by RAM speed) |
| Saved recipes, no AI | forms **30/30** correct in 0.1–0.3 s; Windows app jobs 2.4–5.8 s (vs 14–79 s with AI) |
| Voice | speech-to-text 20 s → **1.0–1.6 s**; first spoken words 7.9 s → **5.2 s** (spoken acknowledgement at 0.4 s) |
| Honesty layer (sealed 36-task exam) | wrong "OK" claims 34 → **4**; no correct answer wrongly flagged |
| Hard limit, measured honestly | no setup fully solved any of the 36 unseen sealed tasks; best ~55–63% of individual checks |

## What Yuna can do

- Talk or type: a floating animated buddy in the screen corner, or a full window. Voice in and out works offline.
- Open apps and websites by name. Play a song on YouTube. Calculate. Give the weather in the chat.
- Write and rewrite text, put it in Notepad, copy it, and read it aloud while she writes.
- Plan multi-step requests with a dozen tools, and ask a clarifying question when a request is unclear.
- Research with cited sources (Wikipedia and OpenAlex APIs), and run a deeper web search that writes a cited report.
- Fill web forms and repeat Windows-app jobs. After the first time these become recipes that need no AI.
- Draft emails and messages on an editable card. **Nothing is sent until the owner clicks Send.** Posts stay drafts for the owner to publish.
- Keep a saved, searchable chat history, ChatGPT-style, on the laptop only.
- Safety built into the code: she never types passwords, never clicks Send / Pay / Delete-type buttons herself, never bypasses "are you human" checks, and checks that an action really happened before saying it did.

## Quick start (Windows)

Model files and engines are **not** in this repository. Download them from the official sources (see Credits in REPORT.md) into `models/` and `engine/`.

1. Create the project virtual environment `.venv` and install the app extras: `playwright`, `pywinauto`, `pywebview`, `kokoro-onnx`. Core code uses only the Python standard library.
2. Put llama.cpp (official Windows Vulkan/CPU release) in `engine/`. Put Qwen3.5-4B GGUF, whisper.cpp with `ggml-base.en-q5_1`, and the Kokoro model files in `models/`.
3. Start Yuna by double-clicking `Atlas.bat` (runs `.venv\Scripts\pythonw -m atlas.ui`). Local ports used: 8765 (app), 8792 (model), 8793 (ears).
4. Other entry points:
   - Command line: `python -m atlas "request"`
   - Forms: `.venv\Scripts\python -m atlas --form <url-or-file> "note"` (stops before Submit)
   - Tests: `python -m unittest discover tests` (490 tests)

## Repository layout

| Folder | What is in it |
|---|---|
| `atlas/` | The assistant: ladder, planner and tools, crystals/recipes, forms, Windows apps, research, engine control |
| `atlas/ui/` | Yuna's app window, floating buddy, local server |
| `bench/` | Benchmarks and their results (Daily-10, Fresh-12/B/C exams, speed tests, form and app tests) |
| `lab/` | Research library (1,155 papers) and the simulator |
| `kaggle/` | Free-GPU experiments (Colab/Kaggle notebooks) and their log |
| `design/` | Design documents, reviews and the hardware simulator |
| `tests/` | Automated tests (`unittest`) |
| `PROGRESS.md` | The full day-by-day log of every result and decision |
| `REPORT.md` | The public project report |

## Credits

**Built on Qwen** (Qwen models, Apache 2.0). Also uses llama.cpp, whisper.cpp, Kokoro-82M (kokoro-onnx), Piper, Playwright, pywinauto, pywebview, Open-Meteo, and the Wikipedia and OpenAlex APIs. Full credits are in [REPORT.md](REPORT.md#11-credits-and-licences).
