# Strategies for nuance and correctness in generated text (Atlas / Yuna)

Context: a local assistant on a small open model (Qwen3.5-4B, 4-bit, llama.cpp; Qwen3.5-0.8B as a helper model).
Core principle: **code does the exact things, the model does only judgment.** Anything that can be checked or computed
by code (numbers, dates, emails, phones, amounts, counts, formats) is never left to the model's memory.
Each strategy below says what it does, how it works, and what we measured. Status: [IN USE], [TESTED] or [PROPOSED].

---

## A. Correctness: make the text right

### 1. Exact facts by code, judgment by the model [IN USE]
- Code extracts or computes emails, phone numbers, money amounts, dates, times and notes with regular expressions and
  Python. The model only decides things code cannot (tone, which field a phrase belongs to, what to say).
- Arithmetic ("figures"): the model writes only WHAT to add up, as lines like `total = 3 * 1200 + 450`; Python does the
  arithmetic. Reason: small models got row counts, monthly × 3 and tax totals wrong when doing them "in their head".

### 2. Fact ledger + honest certificate [IN USE]
- Before writing, build a checklist of what the text must contain:
  - by code, from the request: numbers, money, dates, times, emails, URLs, capitalised names, the sign-off,
    "exactly N things";
  - from the sources, via one short model call. Its items are KEPT only if their value literally appears in the request
    or the sources (this blocks invented facts).
- After writing, code searches the text for each item, matching numbers, dates and times in any common format.
- Misses become repair messages ("missing: …", "count: …") fed back to the model for a fix.
- Whatever is still missing goes into a certificate shown to the user. "Verified." appears only when every check passed.

### 3. Contracts: code checks derived from the request [IN USE]
- Automatically derived from the request, the target file and what was read. Examples: word or length limits, required
  sections, CSV column counts.
- Used to pick the best of several drafts (best-of-K) and to drive repairs.
- The benchmark's hidden grading checks live in a separate place, so the system cannot game its own score.

### 4. Form checks (typed output) [IN USE]
- .json must parse; tables keep one column count.
- Dates, times and money must be real values, written one consistent way in a column (or the way the request names).
- Sections the request names must be headings; emails and URLs must be well-formed.

### 5. Grammar-constrained writing [IN USE]
- Structured answers (forms, JSON, tool calls) are generated under a grammar: a JSON schema or a GBNF grammar, enforced
  by llguidance or llama.cpp. The model physically cannot produce invalid structure or extra fields.
- Objects are "closed": no fields beyond those asked (on 2026-12-11 an unclosed schema let the model add an unrequested
  "status" field).
- Fixed parts of the JSON are written by the engine, not the model ("write fewer words"): faster and no typos in keys.

### 6. Self-consistency check on figures ("agree") [IN USE]
- After all other checks pass, one extra short call lists the numbers, dates and times a correct answer must commit to,
  **without seeing the answer**.
- If the answer states a figure this independent list lacks, while the list has a different figure of the same kind,
  the answer is marked "unsure: …".
- It never repairs; it only flags. It is conservative: names are not compared, figures from the request are ignored,
  and figures are only compared within the same kind.

### 7. Code checked against the task, not against itself [IN USE]
- Tests come from the task text: explicit examples like `f(x) -> y`, "e.g. X -> Y", and examples inside docstrings.
  They do not come from tests the model wrote after seeing its own code, which let wrong code pass or "repaired" good
  code into wrong code.

### 8. Cited research from open sources [IN USE]
- Background comes from the Wikipedia API and research papers (with abstracts) from the OpenAlex API, or a deep web
  search through a real browser at human pace.
- Code, not AI, keeps only the paragraphs that match the question. The model then writes a brief citing [1], [2]…
- Only search words leave the machine. Robot checks are never bypassed: fall back to the open APIs.

### 9. Lessons (Reflexion-style memory) [IN USE]
- When a check failed and a repair fixed it, save a short generic lesson keyed to the KIND of failure.
- The 3 most relevant lessons are shown to the writer next time.
- Code chooses the lessons (no model call), so they can never leak a past task's names or numbers.

### 10. Good past answers as examples ("cases") [IN USE]
- A library (SQLite, max 500 entries / 20 MB) of answers that passed every check with a "Verified." certificate, or
  that the user approved.
- For a new writing task, the 2 most similar are shown as worked examples. Small models gain a lot from examples.
- It never learns from bad output.

### 11. Escalate when unsure [IN USE / design rule]
- The ladder: seen-before → crystal (a saved script, no AI) → small reflex model → bigger thinking model → optional
  cloud (off).
- Escalate early when checks fail or confidence is low, rather than ship a doubtful answer.

---

## B. Nuance: make the text specific, human, less generic

### 12. Contrastive decoding (big model vs small "generic" model) [TESTED, now full speed]
- At each word, score = (1+β)·logP_big(word) − β·logP_small(word), but only among words the big model finds plausible:
  logP_big(word) ≥ logP_big(top word) + log(α).
- Intuition: the small model represents the generic, obvious continuation. Subtracting it favours words the big model
  likes for reasons the small model doesn't see: more specific and less cliché.
- Settings tried: α = 0.1; β = 0.5 and 1.0; big = Qwen3.5-4B, small = Qwen3.5-0.8B (same tokenizer, required).
- Results on 4 LinkedIn-style tasks (cliché counts from a fixed list):
  - Server run: A (normal) 7, B (greedy) 9, C (β 0.5) 10, D (β 1.0) 7.
  - In-process run: A 10, B 9, C 9, D 10.
  - β 1.0 was more concrete on story posts but once invented a person's name ("Sarah"). Contrastive alone does NOT
    reliably reduce clichés.
- Speed: now equal to normal writing (8.55 vs 8.48 words/s) by running both models in-process, the big one on the GPU
  and the small one on the CPU at the same time.
- Implementation note: with full scores no softmax is needed; the normalising constants cancel inside the
  plausible set.
- Recommendation: combine with #13–#15, and with the fact ledger (#2) to catch invented names and figures.

### 13. Cliché list as a measure, and as a soft ban [IN USE as measure; PROPOSED as ban]
- A fixed list measures generic writing: thrilled, excited to announce/share, journey, game-changer, delve, leverage,
  fast-paced, humbled, testament, synergy, unlock, elevate, landscape, embark, passionate, incredible, amazing,
  proud to, grateful, dive in, deep dive, cutting-edge, "in today's", "at the end of the day", stay tuned, "here's to",
  "we couldn't have done it without".
- Proposed: subtract a penalty from those words' scores during writing (logit bias), or regenerate a sentence that
  contains one.

### 14. Sampling settings [IN USE]
- Chat writing uses temperature 0.7, top_p 0.8, top_k 20 (Qwen's recommendation): varied but not random.
- Exact or structured answers use temperature 0 together with the grammar.

### 15. Prompt-level style rules [IN USE]
- System prompt: be warm and concise; plain text only, no markdown symbols (#, **, bullet asterisks); simple sentences.
- Posting rule: Atlas drafts, the human publishes. Messages are never sent without the human's yes.

### 16. Style steering vectors [PROPOSED]
- Record the model's internal activations (one middle layer) on pairs of texts: specific vs generic, or the owner's
  voice vs corporate voice. Take the average difference as a "style direction" and add a small multiple of it during
  writing.
- No training, cheap, adjustable strength. Needs in-process access to the hidden states (now possible via the
  llama.cpp library).

### 17. Small trained "skill head" or LoRA adapter on the CPU [PROPOSED]
- Train a small extra layer (or LoRA) on a few hundred examples of the owner's best writing, so it nudges word
  scores toward that style.
- Feasible on a CPU for a head or a tiny adapter (hours, not days). Larger fine-tunes need a free Kaggle/Colab GPU.

### 18. Draft → critique → targeted rewrite [PROPOSED]
- Draft. Code flags clichés, invented names or figures (via the ledger), hedges and filler. The model rewrites ONLY the
  flagged sentences. This keeps what was good and fixes only what code can point at.

---

## C. Practical rules that tie it together
- Never let the model state a number, date, name or contact detail that is not in the request or the sources. Code
  checks this after writing (#2, #6).
- Prefer constraints (grammar, closed schemas, logit bias) over instructions. Instructions are suggestions to a small
  model; constraints are guarantees.
- Measure every change on fixed tasks with code-computed metrics (cliché count, distinct word pairs, facts found,
  speed). Keep only what improves the numbers.
- Report uncertainty honestly ("unsure: …", certificate) rather than hiding it.
