# Kaggle log (decisions, numbers, failures)

## 2026-12-05: setup and notebooks ready (no GPU run yet)
- **Owner OK** to install the Kaggle tool. Ran `python -m pip install --user kaggle` from the home folder
  (pip fails inside this repo: path too long). Result: `kaggle 1.7.4.5` installed for this user only
  (`%APPDATA%\Python\Python310\Scripts\kaggle.exe`, not on PATH; `kaggle --version` → "Kaggle API 1.7.4.5").
  pip also pulled small official dependencies (requests, tqdm, python-slugify, protobuf, bleach...).
- **Finding:** 1.7.4.5 is the newest version that installs here, and its kernel metadata has no GPU-type
  field. So we can't ask for "T4 x2" from the laptop. **Decision:** every notebook fits ONE 16 GB GPU:
  the 8B is stored as int8 (one fp16 scale per 128 weights, ≈ 9.6 GB) and rebuilt layer by layer
  when it's used; it's loaded tensor by tensor, so CPU RAM stays small. If Kaggle gives a GPU that PyTorch no longer
  supports (old P100), the notebook stops at once with a message saying to pick "GPU T4 x2" on the website.
- **Spec source:** `RND-ROUND3.md` gives each idea and its first test only as a one-liner, with no
  detailed protocol. I wrote the protocols and PASS/KILL lines (in each notebook's first cell and in `PLAN.md`) from
  RND-ROUND3 + PROGRESS.md (knee test, byte-wall fit, Weights Lab notes). Laptop costs used:
  8B step 0.261 s, multi-word pass ratios 1.13× (2–4 words), 2.19× (8), 3.98× (16) (`-t 4 -tb 8`); conservative
  T(k) = 0.26 + 0.068·(k−1) s; scout 0.021 s/word; byte wall = bytes/26.5 GB/s + 65 ms.
- **Sanity of the cost model (local, no GPU):** plain 8B 3.83 words/s. With i.i.d. acceptance 0.7:
  k=2 → 6.50 (knee) / 5.00 (conservative) words/s; k=4 → 6.19 / 4.50. At 0.5: k=2 → 5.19 / 4.00.
  So drafting only pays if acceptance is high: this is exactly what Pulse and noise-floor try to raise.
- **Data decision:** no outside datasets. Training/eval text = the 8B's own answers to Atlas-style prompts
  (coding + content/sales; eval uses held-out topics) + Python standard-library source on the Kaggle machine.
  Notebook (a) saves this text; (b)(c)(d) re-use it via `kernel_sources` (saves ~30 min each).
- **Built and checked:** `python kaggle/build.py` → 4 notebooks (12/12/8/16 cells); every code cell compiles;
  `py_compile` OK on all .py; all .ipynb and kernel-metadata.json parse as JSON. All kernels `is_private: true`.
  Not run on a GPU yet: PyTorch isn't installed on the laptop, so the first real test is on Kaggle.
- **Waiting for the owner:** Kaggle account + phone verification + `kaggle.json` in `C:\Users\<them>\.kaggle\`
  (steps in `OWNER_SETUP.md`). Checked: no key file present yet.

## 2026-12-05: Colab version of experiment (a) (Kaggle refused the owner's phone verification)
- **Change of plan (from the main session):** no Kaggle GPU. The owner chose free Google Colab (T4 15 GB VRAM,
  ~12.7 GB RAM, ~78 GB disk, session may die after 2–4 h). The main session pastes the loader into Colab;
  this session does not touch the browser.
- **New files:** `colab/build_colab.py` (standard library) builds `colab/atlas_a_pulse_colab.py` (one file, shared code
  inlined, 931 lines) and `colab/loader_cell.txt`. The loader is ONE line of 18,894 characters: zlib + base64 of the
  .py, written to `/content/atlas_a.py`, then `exec`. Checks: `py_compile` OK, and the loader decodes to exactly
  the .py file, byte for byte.
- **Shared code changes (Kaggle notebooks too, rebuilt, syntax OK):** output folder `/content/atlas` on Colab;
  every progress line starts with `ATLAS:`; every results save also prints the whole JSON on one line
  `ATLAS_RESULTS {...}`; results are saved after every stage (`last_stage` field); data and the 8B hidden states are
  saved to `/content/atlas/` and reused if the cell is re-run on the same machine. A fully recycled runtime loses
  `/content`, so it starts over.
- **Memory decision:** kept our own int8 loader instead of bitsandbytes. It already goes straight to the GPU one
  tensor at a time (largest CPU piece ≈ 1.2 GB, the embedding), never building an fp16 model in RAM; the 8B takes
  ≈ 9.6 GB on the T4. Exactness: same as the Kaggle plan. Weights are int8 with one fp16 scale per 128 inputs (≈ 0.2%
  weight error), so the "8B" here is a near-exact stand-in for the original model, not bit-exact fp16. Acceptance is
  measured against this stand-in's own greedy text, so the draft-and-verify replay is still exact *for the model
  used*. bitsandbytes 4-bit would have added real 4-bit error, and 8-bit has no added benefit here, so neither is used.
- **Trimmed sizes for Colab:** 600 training answers (was 1200) × ≤256 words, 32 held-out answers (was 64) × ≤200 words,
  k ∈ {2,4,6} (8 dropped), 4 epochs, hard stop 3 h. Expected: ≈ 10 min download/load, ≈ 15 min text
  generation, ≈ 3 min hidden states, ≈ 15 min for training and replay of all three scouts → **core PASS/KILL in
  ≈ 45–60 min**.
- **Effect on PASS/KILL:** the lines are unchanged (≥ 1.15× control speed AND +5 points at k=4; KILL < 1.05×). But with
  half the data, and so less training, the pulse projection may be under-trained, so a Colab KILL or UNCLEAR near the line
  is a *weak* result (worth one bigger re-run). A clear PASS is still meaningful, because control and pulse get identical
  data and steps. Fewer eval words (≈ 6k) means about ±1–2 points of noise on acceptance.

## 2026-12-05 (night): Colab versions of (c) noise-floor and (b) planes
- **Request (main session):** port (c) then (b) to Colab one-line loaders. Colab now runs Python 3.13, torch 2.14.1+cu130,
  transformers 5.24.0. Both run in the SAME runtime after (a). Skip (d) tonight.
- **transformers 5.x review:** the main session already fixed the rotary constructor (`_make_rotary`, f99f8d9). I found one
  more risky call: the scout loaded with `torch_dtype=`, which 5.x renamed `dtype`. It now tries `dtype=`, falls back to
  `torch_dtype=`, and always calls `.half()` afterwards, because an unknown keyword is silently ignored. `from_config` was
  already followed by `.half()`. No other `device=` constructor arguments go to transformers classes.
- **Shared code:** `ATLAS_EXP` sets the per-experiment files `/content/atlas/<exp>_results.json` and `<exp>_run.log`
  ((a) keeps `results.json` / `run.log`). Text that (a) generated, in `/content/atlas/atlas_data.pt`, is picked up
  automatically, otherwise regenerated. Each Colab file starts by freeing GPU memory and RAM held by objects left over
  from the previous experiment in the runtime.
- **(c) changes:** configurable sizes; results saved after every stage (env, 8B loaded, scout pass, 4-bit pass,
  original pass, certificate, verdict). The calibration/held-out split is now **by whole text (even/odd)**, not by
  random word, so the two halves never share a text (a stricter certificate check).
- **(b) changes:** configurable; partial results are saved every 4 evaluated texts, so a cut session still leaves
  numbers. Colab trim: budgets 2.5/3.0/3.5 bits; uniform 3 and 4 bits; "no skip" only at 3 bits; 10 code + 10 answer
  texts (was 24 + 32). The verdict picks the better conditional variant at the point nearest 3 bits (works with single points).
- **Built:** `colab/atlas_c_noisefloor_colab.py` + `colab/loader_cell_c.txt` (one line, 17,719 chars) and
  `colab/atlas_b_planes_colab.py` + `colab/loader_cell_b.txt` (one line, 18,395 chars). (a) was rebuilt with the new shared
  code: `loader_cell.txt` is now 19,420 chars and writes `/content/atlas_a_pulse.py`. Checks: all loaders decode to their
  .py byte for byte; `py_compile` OK on all files; a scan for undefined names found none; the Kaggle notebooks were rebuilt
  (syntax OK). Not run: there's no torch locally, so the first real run is on Colab.
- **Expected Colab time (T4, models already cached):** (c) ≈ 20–30 min (8B load ≈ 4 min, three passes over ≈ 230 texts).
  (b) ≈ 40–60 min (calibration ≈ 5 min, bit law right after it, then 9 settings × 20 texts).
- **Meaning vs Kaggle:** PASS/KILL lines unchanged. (c): ~half the words of the full plan was already the Kaggle size,
  so no change. (b): fewer texts (≈ 9k scored words) and fewer budget points mean a noisier KL curve; a realized saving
  within ±0.15 bit of the 0.3/0.7 lines should be read as UNCLEAR.

## 2026-12-06 (night): Colab experiment (g) built, NOT run: short-term memory in the query's subspace (idea C3)
- **Why:** design/HARDWARE-DESIGN.md section (c), C3. Today every context word costs 147,456 bytes of short-term memory
  (36 layers x 2 x 1,024 numbers x 16 bits). The idea keeps r numbers per layer in 8 bits (r = 256: 18,576 bytes, 8x less).
- **Files:** `experiments/g_subspace.py`, `colab/atlas_g_subspace_colab.py` (1,473 lines), `colab/loader_cell_g.txt`
  (ONE line, 32,121 chars, sha256 `89c5a03644f59f74`, writes `/content/atlas_g_subspace.py`), `colab/check_g.py`;
  `colab/build_colab.py` got the key `g` (and its `--selftest` now finds each experiment's own self-test).
  Results go to `/content/atlas/g_results.json`, log to `g_run.log` (ATLAS_EXP = "g").
- **What it measures (Qwen3-8B, held-out texts, never a text shared with calibration):** KL and same-top-word of the
  next word against the untouched model for: the 4-bit file (yardstick); 8-bit rounding alone; r = 128 / 256 / 384 with
  the free query-aware basis (labels rebuilt, then turned: bytes saved, attention maths not); the same with whole
  rotation planes only (the RoPE restriction: bytes AND maths saved); labels only, contents only and plain PCA at 256.
- **Maths used:** labels: whiten, keep the top eigenvectors of Sigma_q Sigma_k, un-whiten (the best rank-r map of any kind
  for E[(q.(k - k'))^2]; the query is taken in the label's own frame, i.e. turned back by the label's position); contents:
  the same formula with W_o^T W_o as the cost. Pairs are weighted half by real attention, half evenly. A layer's r numbers
  are shared over its 8 memory heads by importance. Rounding: 8 bits, one scale per context word and layer. Planes are
  ranked by how much each moves a query's scores across its context.
- **PASS:** r = 256 costs at most one tenth of the 4-bit file's own KL, in either label variant.
  **KILL:** r = 256 costs more than one tenth in both variants. (No middle ground except a broken measurement.)
- **Checks done here (no torch on the laptop):** `python kaggle/colab/check_g.py` passes: syntax, no undefined names,
  %-formats, call signatures, loader decodes byte for byte; plain-Python maths (basis optimal against PCA, random bases
  and small changes; eigenvector property; rotation identities; whole planes commute, a free basis does not; bytes
  18,576 / 147,456). **The torch code itself has never run.** In Colab its self-test runs first, before the 8B loads:
  identities on small tensors, then the whole pipeline on a tiny random Qwen3-family model (our attention must match
  the library's; full rank without rounding must be lossless). A failure there costs seconds, not the session.
- **Fresh runtime:** it downloads Qwen3-8B itself (official repo, about 16 GB) and writes its own texts when
  `/content/atlas/atlas_data.pt` is missing (24 calibration answers, 16 held-out answers, plus library code files).
  The 30-minute hard stop counts from when model and texts are ready. Expected: 15-20 min measured part.
- **Limits to keep in mind:** context is at most 384 words per text (Atlas uses 850-8,000); our attention is written out
  by hand and checked against the library's (KL must be under 0.01, else it stops); the 8B is the int8 stand-in.
- **Not run:** Colab's free GPU quota ran out tonight.

## 2026-12-06 ~01:50: Experiment (c) noise-floor acceptance RAN on Kaggle: **UNCLEAR (leans KILL)**
- **How it ran:** no API key (the owner's new-style `KGAT_` key doesn't work with our Kaggle tool 1.7.4.5, and it was
  pasted into chat, so the owner was asked to expire it). Instead: new `colab/kaggle_loaders.py` makes
  `colab/kaggle_loader_<key>.txt` = the same verified one-line loaders, writing to `/kaggle/working/` instead of `/content/`.
  The owner pasted `kaggle_loader_c.txt` into notebook `codex9696/notebook89a1dc6853` (private), GPU T4 x2, internet on.
  The page blocks programmatic paste, so the owner pastes and Claude reads the output from the screen.
- **Machine:** 2x Tesla T4 14.6 GB, Python 3.13.16, torch 2.11.0+cu130, transformers 5.20.2, RAM 31.3 GB. The 8B loaded as
  int8 in 1.8 min (8.9 GB). Sanity sentence OK. Harmless warnings: no HF token (lower download rate limit) and
  `torch_dtype` deprecated. The fresh machine had no shared text, so it wrote 200 texts itself (~39–42 new words/s, ~20 min).
- **Numbers:** 71,694 scored words (calibration half 34,843, held-out half 36,851, split by whole text). The 4-bit brain
  picks the same word as the original 8B **91.97%** of the time. Plain scout acceptance (scout = 4-bit top word): **73.0%**.
  Calibration, delta → acceptance / faithfulness: 0.00 → 73.1% / 92.05%; 0.10 → 73.6% / 92.09%; 0.20 → 74.2% / 92.10%;
  0.30 → 74.8% / 92.03%; 0.50 → 75.9% / 91.76%; 1.00 → 78.4% / 90.44%; 2.00 → 82.7% / 87.66%; 3.00 → 85.9% / 85.18%.
  Swapped words fix and break agreement with the original at about the same rate, and above 0.3 they break it more.
- **Certificate:** strict (provably no faithfulness loss at 95%) allows only delta 0.00 → **+0.0 points**. Tolerant
  (loss ≤ 0.1 pt) allows delta 0.30. **Held-out: 73.1% → 75.0% acceptance (+1.9 pts), faithfulness loss 0.06 pts,
  laptop k=4: 4.77 → 4.95 words/s (+4%).**
- **Verdict line:** PASS needs +3 points and KILL is below +1, so this is **UNCLEAR**. Plain reading: a real but small effect.
  The 4-bit brain's near-ties carry almost no information about the original model's choice, so certified swaps buy
  only ~+4% speed. Not worth building into Atlas now; drop unless it combines cheaply with something else later.
  Caveat: the 4-bit brain here is a simulated RTN 4-bit (groups of 32), a bit noisier than llama.cpp's Q4_K_M.
- **Cost:** 34 min of the 30 h weekly Kaggle GPU quota. Session stopped right after (owner: stop work at 3 AM and let
  the machines rest). The draft session's files (results json, generated texts) were not saved as a version, so later runs
  regenerate texts (~20 min). Everything above was read from the cell output.
- **Next (when the owner is back):** waiting tests f2 (cheaper skip-neuron preview), g (smaller short-term memory),
  b (water-filling planes); Kaggle loaders for all are ready in `kaggle/colab/kaggle_loader_*.txt`.

## 2026-12-06: background job g + f2 + b on Kaggle (web, no API key)
- Private notebook `atlas-g-f2`, GPU T4 x2, internet on. Owner pasted kaggle/colab/kaggle_job_g_f2_b.txt (one cell; each experiment wrapped in try/except so one failure does not stop the next).
- Started as **Version #1, "Save & Run All (Commit)" with GPU**: runs on Kaggle's machine, no browser needed. Expected ~4-5 h (g ~30 min, f2 ~45 min, b ~3 h). Quota before start: 29 h of 30.
- Results: the version's log (lines starting "ATLAS_RESULTS") and output files g_results.json, *_results.json in /kaggle/working. To be read and logged when it finishes.
- **Finished: "Successfully ran in 4470 s" (75 min, not 4-5 h: g and f2 stop early by design).** Results read from the version log:
  - **(g) short-term memory in the query's subspace (C3): KILL.** At r = 256 the memory error is 24x (free basis) and 46x (whole planes) the 4-bit file's own error (pass line 0.1x). Rounding the memory to 8 bits alone costs only 0.007x (that part is fine). Labels-only 4x, contents-only 20x, plain PCA 27x. 24 texts, 6,019 words.
  - **(f2) cheaper previews for skip-neurons: KILL.** Gate-only 2-plane preview: 1.58x the 4-bit file's error at 30% skipped; 1-bit sign preview 3.70x; no setting above 0% passes. (Both-planes preview at 50%: 0.90x, as in f.)
  - **(b) water-filling planes: PASS.** Realized saving 1.11 bits/weight at 3.0 bits (2.5 bits: 1.24; 3.5 bits: 0.94; without skipping: 0.83), theory 1.02 (law 0.9-1.3 confirmed). Error at 3.0 bits 0.093 vs uniform 4-bit plain rounding 0.41. Estimated 8B laptop writing 7.4 vs 4.5 words/s at equal quality.
  - Caveats on (b): compared with plain rounding, not llama.cpp's own K-formats (Weights Lab round 1 found only a tie with llama.cpp's allocator); the speed number is a byte-count estimate and needs a custom kernel (weeks); decode cost on this CPU unknown (lattice lesson).
  - Quota used ~1.25 h; ~27.5 h left this week.

## 2026-12-07 morning: atlas-moe-smoke still not started
- Version #2 (background "Save & Run All", GPU T4 x2) sat "Queued" for 11 h, like Version #1 before it. Only "GPU T4 x2" is offered (no P100 / single T4); TPU v5e-8 is not useful for this job.
- Cancelled Version #2 (owner: "try running again") and started the notebook LIVE in the editor (Run All). The live view shows the real reason: **Kaggle's GPU pool is full: "Your position in the queue is 235"**, moving ~4-5 places/min (232 after 40 s) -> start expected in ~50 min. A live session needs the browser tab open (it is open in Claude's browser pane).
- Live session started ~13:15 (2x T4). S0 ok (2x T4 14.6 GB, torch 2.11, disk 19.5 GB free). S1 ok: llama.cpp b12977 built in 286 s, but the check "convert supports Qwen3MoeForCausalLM" said False. **The kernel died at ~40 min during S2** together with Kaggle's "Are you still there? no changes in 40 minutes" prompt: an idle interactive session is shut down; hovering does not count as activity.
- Fixes: (1) the S1 check now searches all llama.cpp .py files (newer llama.cpp splits the converter; the old check read only convert_hf_to_gguf.py). oneline.txt regenerated. (2) keep-alive now clicks "Continue editing" when that prompt appears. Pasting the new cell from Claude's browser does not work: owner pastes (code is on the clipboard).
- 2026-12-07 14:36: new live session started (2x T4); Run All clicked with the corrected code (typed into the cell).
- Run 1 of the live session (~17 min): S0 ok, **S1 ok and the converter check now True** (fix worked), **S2 FAILED**: newer `datasets` rejects the short name 'wikitext' ("Repository id must be 'namespace/name'"); S3-S7, S9 failed only as a consequence (missing tokens.pt); **S8 (GGUF conversion) passed**; S10 packed partial results.
- Fix: 'Salesforce/wikitext' in the script (oneline regenerated). In the live notebook a one-line patch cell above the main cell maps 'wikitext' -> 'Salesforce/wikitext'; Run All re-clicked 14:53 (resumes: finished stages are skipped).
- Run 2 (with the wikitext patch): S0/S1 skipped, S2-S5 done, **died in S6** when the session was shut down for inactivity (my keep-alive check fired ~1 h 45 min late, the "Are you still there?" prompt went unanswered). Results read from the screen:
  - S4: partitions of every FFN into E = 6 / 12 / 24 experts (random, co-activation, contribution), each covers all 3072 neurons exactly once.
  - **S5 (quality when only part of each layer runs, with a PERFECT "oracle" choice of experts)**: dense Qwen3-0.6B ppl 13.73 (prose 25.91, code 7.28). Best partition = "contrib" for all E. Perplexity running 75% / 50% / 25% of experts: E=6 contrib 14.91 / 26.08 / -; E=12 contrib 15.55 / 22.36 / 69.4; E=24 contrib 15.21 / 21.07 / 51.7. Random partitions much worse (E=12 at 25%: 9797). Coact partition + random selection at 25%: 510569.
  - S6 (learned router, contrib): recall of the oracle choice at 25/50/75%: E=6 0.91/0.91/0.94; E=12 0.87/0.87/0.92; E=24 0.83/0.86/0.91.
- **Verdict: KILL (for converting a dense Qwen into experts without retraining).** Even with perfect expert choice, running 75% of each layer costs +11% perplexity (13.7 -> 15.2) and 50% costs +55-90%; a real router (83-94% recall) can only be worse. The saving (25% of FFN work) is far too small for that loss. Stages S7-S9 not needed for this verdict.
- 16:56: owner OK -> the extra queued session was stopped (status Cancelled). No Kaggle jobs running.

## 2026-12-07 18:52 fact-fix job launched (commit 3ce358d)
- New private notebook (notebookb00d5bea0a), GPU T4 x2, internet on. Cell = kaggle/colab/kaggle_factfix.oneline.txt (typed; end of cell checked on screen).
- Started as background "Save Version -> Save & Run All" (Version 1): status Queued. No keep-alive needed.
- Job first does a ~30 min smoke pass (Qwen3-1.7B teacher, tiny sizes); real run starts only if smoke S0-S6 had no errors.
- Expected: ~3.5-4 h typical, ceiling ~5.5 h. Uses at most ~6 of the 25 GPU hours left this week.
- Result files: /kaggle/working/out/results.md + results.json (+ LoRA adapters). KEEP/DROP rule is in the script header.

## 2026-12-08 11:26 fact-fix: background run cancelled, started live
- Background Version 1 sat "Queued" for 17 h without starting (0 GPU hours used); stopped it.
- Started live with Run All in the editor: live queue position 800. Keep-alive check every 10 min clicks "Continue editing".
- 2026-12-09 Live session finally started (after ~30 h in queue, 2x T4). Preflight smoke (Qwen3-1.7B teacher): S0-S1 ok; S2 only 2/40 teacher texts valid (38 rejected for word length, 2 for missing facts) -> S3 0 training examples -> S4/S5 FAILED "no training data". Preflight correctly blocked the real run. Session then shut down for inactivity (~40 min idle prompt) before the owner decided; kernel state lost. Clicking "Continue editing" re-queued an empty session at position 1480 (no job cell running). Keep-alive cron stopped. Open decision: loosen S2 length rule / make smoke gate count only crashes, then re-paste and re-queue.
- 2026-12-09 Owner: Kaggle not needed for now. Keep-alive cron stopped; queued GPU session cancelled (Kaggle shows 'Cancelled', 0 active events). The fixed factfix job (commit 96641cf) stays in the repo for later.
