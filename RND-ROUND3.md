# R&D Round 3: three Fable tracks at maximum reasoning (2026-12-05)

Tracks: maths of weights, hardware mechanism, quality of work. ~760k Fable tokens total; Fable weekly meter 1% → 6% (owner cap 20%).
Labels: K known · KC known combination · N new as far as Fable could find (searches of 2024–2026 papers). Confidence = Fable's own estimate.

## Corrections the tracks found (checked by Opus against our files)
1. **Coding failure was an Atlas bug, not the model:** `textutils.py` contains a NUL byte (the regex `\x00-\x7f` became a raw control byte when code travelled inside a JSON tool call). Python refuses to import the file; the v0.1 logic itself was correct. Confirmed by byte dump.
2. **Daily-10 checks were too soft:** boss reply invented a project status; proposals had invented 2023 dates and lost "$"; posts copied notes.md; thread = blog cut in three. Strict score ≈ **5/15**, not 10/15.
3. **The GPU-drafter ("two-lane scout") test was already done on 12-04:** 3.44 tok/s new code (−4%), 4.09 edits (+19%). Opus's proposal to rerun it was a mistake.
4. **"Checking 4 tokens costs ≈ 1" was too rosy:** vs a real generation step (0.262 s) a 4-token pass costs ~1.8×; fit T(k) ≈ 0.26 + 0.068·(k−1) s. All 8B activity tops out near 12–13 tok/s (arithmetic wall).
5. About half of all brain time in Daily-10 (1,277 of 2,585 s) went to failed template calls and the "final" turn.

## Breakthrough candidates (large factor, lower confidence)
| # | Idea | Plain words | Label | Conf. | If it works | First test |
|---|---|---|---|---|---|---|
| B1 | **Pulse decoding** (maths) | The 8B sends its "understanding" (hidden state) to the small scout once per few words; the scout writes at its own speed steered by it; text appears at scout speed and settles to the 8B's exact output behind it. "Duplex" variant: the 8B reads one summary per block instead of every word. | exact mode KC; duplex N | 55% / 30% / 10–15% | +15–25% exact; 30+ words/s visible on rewrites/replies; duplex 2–3× | Pulse-1 on Kaggle, 8–10 GPU h |
| B2 | **Stall harvesting** (hardware) | The processor idles ~74% of each pass waiting for memory; use the second hyperthread to check extra drafted words in those gaps. | N | 45% | 4-word check ~25% cheaper; with drafts 7.5–10 tok/s exact | Knee test, 1.5 h, laptop |
| B3 | **Answer before you ask** (hardware) | Read messages on arrival and while the owner types; pre-write likely replies/follow-ups while idle. | KC | 60% | ≥25% of follow-ups instant; first words <0.5 s | Log-only week, then 4 h |
| B4 | **Quality today becomes speed tomorrow** (quality) | Every request becomes a checkable "contract"; 4 different candidates compete, code checks pick/repair; owner picks and rejections become new checks; night-time training (free Kaggle) makes the 8B do in one shot what took 4. | width law N; flywheel KC | 60% / 50% | ~2× faster to an *accepted* result; +15–30 points first-try quality | E1 on laptop, ~7 h |
| B5 | **Conditional water-filling planes** (maths; Zoom weights, generalised) | Read more bits of a weight column only when the input in front of it is strong; theory says ≈0.9–1.3 bits/weight saved vs best static. | KC (pieces published 2024–26; this exact rule not found) | 50% sim / 20% end-to-end | 11–14 tok/s exact on 8B | Kaggle simulation 5 h; kernel needs compiler |
| B6 | **Noise-floor acceptance with exactness certificate** (maths) | Accept the scout's word when the brain is too unsure to beat it, proven not to lose fidelity to the original model. | N | 45% | +3–10 points draft acceptance | Kaggle, shares the B5 data pass |
| B7 | **Taste moat** (quality) | Owner's own writing "voice print", picks among 4 candidates, and a uniqueness ledger; the one thing a big generic model can't have. | KC | 50% | +15–30 points first-try acceptance after ~100 picks | Needs 30–50 owner texts |

## Safe wins (do first; high confidence, mostly no approvals)
- **Fix the harness:** code orchestrates, the model only writes free text, content never travels inside JSON (fixes NUL byte, ran-out-of-steps, wasted turns). 80%.
- **Honest measurement:** hidden strict checks separate from what Atlas sees; must-have and must-not checks; tested with known-bad outputs (target ≥95% caught); Daily-60 (more variants).
- **Contracts + best-of-4 + repair ladder:** length (X weighted count), not-a-copy, channels differ, every question answered, every number from sources; escalate to the bigger brain only when checks fail. 65–70% → ~12–13/15 strict.
- **Copy valve:** copying ON for code edits, anti-copy ON for replies/posts. 65%.
- **Fact slots:** numbers, money, dates only from sources and today's date; missing → "[owner: fill in]". 85% for numbers.
- **Write only what's new:** fill-the-blanks templates and line-numbered patch edits: 3–50× fewer generated words. 80%.
- **KV library as a tree** (system → voice → channel → person → thread; project → file) on the SSD: known pieces read at 14,000 tok/s. 70%.
- **Ink/pencil display + reading while typing:** first words <0.5–1 s. 75%.
- **One adapter, three teachers** (Kaggle): 3-bit + 45–90 MB adapter ≈ 4-bit quality, +10–25 points on in-domain checks. 65%.

## Dropped this round
Under-3-bit as a speed lever (erodes the knee, lowers acceptance) · Medusa/mask heads · early-exit self-speculation · big error-fixing LoRA as compression · MoE with wide passes (k ≤ 2 there) · iGPU (display only) · rerunning the GPU-scout test.

## Honest ceiling (converged across tracks)
- Brand-new text, exact quality: ~7 words/s on the 8B; ~13 on a 4B brain (2.5 GB download).
- Visible speed 30+ words/s only if Pulse free-run works (settles to exact behind).
- Replies/follow-ups: often instant if pre-written (B3). Edits: 5–15 s per edit via patches. Repeats: instant (crystals).
- 15–20 words/s of new prose at full 8B quality: not on this laptop's RAM.

## Recommended order
1. **Laptop, no approvals (~1 day):** fix harness bugs → strict, tested Daily-10 checker → re-score (honest baseline) → knee test (thread settings, quant types, parallel streams; tests B2) → best-of-4 contract tournament on the failed tasks (B4/E1).
2. **Kaggle (needs owner's free Kaggle account):** one shared data pass → Pulse-1 (B1), noise-floor acceptance (B6), water-filling simulation (B5), adapter (S2).
3. **Owner decisions:** 4B brain download (2.5 GB) · MoE-30B (11–15 GB) · compiler install (kernels for B2/B5) · 30–50 sample texts of the owner's own writing (B7) · OK for unattended night runs.
