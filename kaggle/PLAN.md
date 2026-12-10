# Kaggle run plan (Round 3 breakthrough tests)

Free Kaggle GPU: ~30 GPU-hours/week, one session max 12 h. Every notebook has a hard stop at
8.5 h and trims its own work to fit. Weights: only official `Qwen/Qwen3-8B` and `Qwen/Qwen3-0.6B`
from Hugging Face; tools only from official PyPI and the official llama.cpp GitHub release (b12977).
All kernels are **private**.

## Files
| File | What it is |
|---|---|
| `OWNER_SETUP.md` | the owner's click-by-click Kaggle account + key steps |
| `common/atlas_kaggle.py` | shared code: 8B loader (int8 on one GPU), scout, LoRA, prompts/data, laptop cost model, statistics |
| `experiments/*.py` | the four experiments, cells marked `# %%` |
| `build.py` | builds `notebooks/<slug>/<slug>.ipynb` + private `kernel-metadata.json` (`python kaggle/build.py --user NAME`) |
| `LOG.md` | every decision, number and failure |

## Run order, GPU-hours, and what each result unlocks
| # | Notebook | Tests | Est. GPU-h (cap) | PASS line | KILL line | If PASS, next step |
|---|---|---|---|---|---|---|
| 1 | `atlas-a-pulse` | B1 Pulse decoding (exact mode) | 2.5 (3.5) | pulse >= 1.15x control's laptop words/s AND +5 acceptance points at k=4 | < 1.05x | build the duplex/free-run variant on Kaggle; then a llama.cpp path that feeds the 8B's hidden state to the scout (needs compiler: owner OK) |
| 2 | `atlas-b-planes` | B5 water-filling planes + Δr bit law | 2.5 (3) | realized saving >= 0.7 bit/weight at ~3 bits | < 0.3 | write a bit-plane CPU kernel (needs compiler: owner OK) and measure real speed on the laptop |
| 3 | `atlas-c-noisefloor` | B6 noise-floor acceptance + certificate | 1.5 (2) | certified delta adds >= 3 acceptance points, faithfulness loss <= 0.1 pt (held-out) | < 1 point | add the margin rule to Atlas's verify step (laptop, no download) |
| 4 | `atlas-d-lora` | S2 Q3_K_M + error-fixing LoRA | 4.5 (5) | KL within 10% of Q4_K_M, top word >= Q4 − 0.5 pt, adapter <= 90 MB | closes < 30% of the Q3→Q4 gap | download Q3_K_M (4.1 GB) + adapter (~87 MB) to the laptop (**owner OK: > 1 GB**) and run with `--lora`; then the "three teachers" version |
| | **Total** | | **~11 h (cap 13.5 h)** | | | fits one week's free quota with room for one re-run |

Why this order: (a) is the biggest possible win and also saves its generated text as output;
(b), (c), (d) attach that output (`kernel_sources`) and skip ~30 min of text generation each.
(c) is cheapest after (a); (d) is the longest and only a modest speed win (~+8–10%), so last.

Combined decision after all four: Pulse (a) and noise-floor (c) multiply (both raise acceptance);
planes (b) and adapter (d) both cut bytes per word. If (a) KILLs, drop the scout line and put
effort into (b)+(d) and the "write only what's new" safe wins from Round 3.

## How each notebook is pushed (after the owner's token is in place and the owner says OK)
```
python kaggle/build.py --user <kaggle username>
kaggle kernels push -p kaggle/notebooks/atlas-a-pulse
kaggle kernels status <user>/atlas-a-pulse
kaggle kernels output <user>/atlas-a-pulse -p kaggle/results/atlas-a-pulse   # results.json + run.log only matter
```
Note: notebook (a)'s output includes `atlas_data.pt` (~10 MB) and (d)'s includes a 4.1 GB Q3_K_M file;
download outputs selectively (results.json, run.log) unless the owner OKs the big file.

## Known risks (checked before running, logged if they happen)
- **GPU type:** the installed Kaggle tool (1.7.4.5, the newest that installs here) cannot choose the
  GPU. Notebooks are built to fit ONE 16 GB GPU (8B stored as int8 ≈ 9.6 GB). If Kaggle hands out a
  P100 that the current PyTorch no longer supports, the notebook stops at once with a clear message;
  fix = open the kernel on kaggle.com → Settings → Accelerator → "GPU T4 x2" → Save & Run.
- **int8 "near-exact" reference:** one fp16 scale per 128 weights (~0.2% weight error), far below
  the 3–4-bit effects measured. Stated in each result.
- **Simulations, not laptop kernels:** (b) estimates speed from the laptop's byte-wall fit; real
  bit-plane kernels may lose some of it. (c) uses a simulated 4-bit model (RTN, groups of 32),
  slightly noisier than llama.cpp's Q4_K_M, which may flatter the gain.
- **Pulse needs new runtime plumbing:** even if (a) passes, llama.cpp cannot yet pass the 8B's
  hidden state into the scout; that is a later step (compiler).
- **(d) disk:** HF weights 16 GB + conversion; if free disk < 45 GB the notebook converts via q8_0
  instead of f16 (logged). If the llama.cpp download fails it falls back to simulated Q3/Q4 and
  says so loudly; that adapter would not match the laptop's file.
