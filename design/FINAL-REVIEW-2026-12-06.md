# Final review of the night push (2026-12-06)

Reviewer: Fable, independent. I did not open the Fresh-B tasks, logs or checker; I used only the aggregate
result I was given, plus PROGRESS.md, the design files, the code outline and the dev-set result files.
The 8B run on Fresh-B was not finished when this was written (see section 6 for how to read it).

## 1. In plain words (for the owner)

1. **The speed work is real. The quality work is not, yet.** On 12 tasks nobody had tuned for, Atlas got 1 right. That is the same score as the first unseen test, before tonight's fixes.
2. **Worse than the score: Atlas said "OK" on all 12.** It was wrong 11 times and did not know it. An assistant that is wrong without knowing is not usable for client work. This is the number to fix first.
3. Real and worth keeping: the small 4B brain on the graphics card (about 3 times faster per step, a task in about 1.5 minutes instead of 4), saved reading (30 times faster on known material), instant repeats of saved skills (6 thousandths of a second), a clean engine start.
4. Honestly killed: pulse decoding, the output short-list, skip-neurons on this processor, "four drafts every time", half-skills. Good decisions; do not reopen them.
5. Why the quality did not carry over: tonight we fixed tasks one by one with rules. The rules fitted the practice tasks, not new ones. And Atlas's own checks look at form (length, name, no invented numbers), not at "is everything the task asked for really in the text".
6. The one change I recommend: **a checklist before writing.** Atlas lists what the answer must contain (each fact, figure, date, name, with the line it comes from), writes, then checks the list by code. Missing item: fix it, then ask the bigger brain, then tell you plainly "not verified: X".
7. Fix number 1 is confirmed and made stronger: Atlas may never say "done" for an action unless its own tool log shows the action. The "done" sentence is written by code from the log, not by the AI.
8. Saved skills must not be saved from unverified answers, or Atlas will repeat a wrong answer instantly, forever.
9. Measuring: Fresh-B is now used up as an exam. We need a bigger sealed exam (36 tasks, three different businesses) and, better still, 10 of your real tasks judged by you.
10. Next three sessions: (1) honesty fixes + new exam, (2) the checklist, (3) bigger-brain fallback and owner-approved templates.
11. Honest expectation: the checklist could lift unseen tasks from about 1 in 12 to 3 or 4 in 12, not to 10. Fresh coding with hidden edge cases will stay weak on a model this size.
12. Where a breakthrough can still come from: not from making the model write faster, but from **not needing the model** (templates you approved once, filled by code) and from **an assistant that knows when it is unsure**. Both are measurable and both fit this laptop.
13. Decision I need from you: OK to spend the next session on honesty + the new exam before any new feature?

## 2. What is real after tonight

| Item | Status | Evidence (PROGRESS.md) |
|---|---|---|
| 4B fully on the AMD card | Real, measured | read 45.95 / write 8.66 tok/s; about 13 s per brain call against 36.8 s (2.8x). Brain tasks average 91 s (Daily-10) and 103 s (Fresh-12) against 218-256 s on the 8B. Full Daily-10 in 15 min against about 1 h. |
| 8B split, 20 layers on the card | Real, measured, modest | 5.18 tok/s writing (+34%); per call 28.4 s against 36.8 s (1.30x). |
| Saved reading (KV on SSD) | Real | 30x on known context (12-04); engines restore in 0.04-0.20 s in tonight's runs. The per-file library (kvlib) exists but is off and unmeasured on tasks. |
| Clean engine launch | Real, and it mattered | Leftover engines took the RAM (free 0.3 -> 6.3 GB after stopping). Much of the "predicted 1.8x" was this. The guard is a keeper. |
| Crystals v1 | Real but narrow | 2 of 12 tasks saved in full; replay 6 ms against about 32 s, same file letter for letter. No-AI share: 16.7% on Daily-10, **0% on Fresh-12**. Works for template jobs (proposals), nothing else yet. |
| Fast path (code plans the steps) | Real for time, mixed for quality | "too many steps" is gone; the model-made pick that replaced the wandering is wrong in 3 of 4 dev cases (section 3). |
| Figures by code | Real on one task | F8 totals pass. One task is not proof. |
| Hardware simulator | Real as a tool | Within about 10% on the four GPU points it predicted. |
| Pulse decoding | Killed correctly | 0.93x of plain 8B speed, acceptance 15.2% against 48.0% control. |
| (e) certified short-list | Killed correctly | 96.7% of rows still needed (pass line 5%). |
| C1 skip-neurons on this CPU | Killed for now, correctly | 0.98-0.99x on a quiet laptop; the Colab "+29%" was bytes, not work. Gate-only variant 1.11-1.15x with quality unknown: one cheap Colab test (f2) left, nothing more. |
| Best-of-4, half-crystals | Killed correctly | +47% time and no score gain; 3-5 s saved per task. |
| Quality on unseen tasks | **Not real** | Fresh-12 before tuning 1/12; Fresh-B after tuning 1/12. |

One more real thing: the measuring method. An independently written exam with a self-tested checker caught the
over-fitting twice. Without it the log would say "15/15".

## 3. Why Atlas generalises so badly: causes, ranked

Small-number warning first: 12 tasks is a coarse ruler. 1/12 means "somewhere between 0% and 38%"; 1/12 against
5/12 is not even a statistically firm difference (about 1 chance in 6 of arising by luck). So the ranking below
leans on the pattern of failures, not on the totals.

**1. The checks are blind to content, so nothing downstream can fire (largest cause).**
- Fresh-B: own checks 12/12, strict 1/12: 11 false "OK". Fresh-12 (v0.7f-4b): own 12/12, strict 5/12: 7 false "OK".
- The contract checks (atlas/contracts.py) test form: length limits, addressee, subject line, private remarks,
  invented numbers, CSV shape. None asks "does the output contain what the task needs". The stated Fresh-B
  failures (tax note, discount line, date/time, product name, "exactly one question") are all of that kind.
- Consequence: repairs and any 4B -> 8B escalation are triggered by failed checks. On Fresh-B they would have
  fired **zero** times. Crystals are saved on the same "OK". Everything else depends on fixing this.

**2. Rule-by-rule tuning on the practice sets (the over-fit).**
- Daily-10 went 7 -> 15/15 by fixes made against those 15 tasks, then fell to 10-12 once general changes landed.
- Fresh-12 went 1 -> 5 tonight after about 20 review commits, each traced to a named failing task (see the
  root-cause table in NIGHT-DESIGN.md). Fresh-B stayed at 1. The transferable part of the +4 is close to nothing.
- The rules are worded honestly as general, but many read the request by regular expression (the code-example
  harvester, the limit binder, the recipient finder). A different task author with different phrasing
  ("wrong format conventions" on all 4 coding tasks) falls outside the patterns. Even on dev, F1 and F2 still
  fail after the harvester was built for them.

**3. The writer gets one shot with cut material, and the brain is small.**
- Material is cut to 3,000 characters per file and 7,500 in total to fit a 4,096-token window; a needed line can
  simply be gone. One draft, then repairs that only the blind checks can trigger.
- Brain size inside the 4B-8B range is not the main lever: same 12 tasks, 4B 5/12 and 8B 6/12, different tasks
  passed. For code the 4B is clearly too weak at repair: T8, F1, F2 each used 2 repairs and none converged.

**4. Finding the right source: the pick step.**
- Dev evidence, 4 picks: F6 picked two of Atlas's own earlier outputs (out/f4_*.md) and missed who signs; F11
  picked availability + price list and missed the FAQ line (build time missing, numbers invented); F7 missed the
  price; T9b picked two files where the design said none were needed. That is 3 bad of 4.
- Fresh-B has 4 tasks whose facts sit in files the request does not name. A 60-token choice among 17-30 file
  names by a 4B is a weak link. Probably worth 2-3 of the 12.

**5. Data tasks are written as free text by the model** (wrong rows, wrong aggregates; F12 on dev). NIGHT-DESIGN
already named the right fix (records chosen by the model, rows and sums produced by code) and left it out.

**6. All-or-nothing scoring hides partial progress.** Not an excuse, a ruler problem: a task with 9 of 10 hidden
checks right scores the same as an empty file. The next exam should report both.

Not a main cause: speed settings, drafting, the reflex gate (fixed, and not involved in these failures).

## 4. Keep, drop, change

**Keep (as they are)**
- Engine guard and profiles; 4B on the card as the default writer for text; saved reading.
- Fast path planning by code (C1), the JSON retry, the runaway cut, "reflex never composes", merge-not-overwrite.
- Figures by code (C3) and trimming to stated limits (the mechanical part of C4).
- Crystals v1 for template jobs. Feature switches. The independent-exam method.

**Drop or freeze**
- Freeze contracts.py: no new request-wording rules. Every rule added from now must be justified without naming
  a benchmark task, and must improve all dev sets together.
- Model-written code tests as a gate: make them report-only (they caused loops and false confidence all week).
- The model-made pick in its current form (replace it, below). The half-crystal ladder patch. Pulse, (e), the C1
  engine patch, best-of-K by default.
- The "OK" flag as it exists: it has no information in it (12/12 on a 1/12 exam).

**Change: the one architecture change, "requirements ledger" (checklist first, verified by code)**

1. *Before writing*, build a ledger for each output file:
   - from the request, by code: stated limits, addressee, language, counts ("exactly one question"), every
     "include / mention / with" item;
   - from the material, by code: candidate facts = lines holding money, dates, times, percentages, quantities,
     names of people, products and companies, each kept with its source line;
   - one short schema-forced model call (about 13 s on the 4B): "which of these candidate facts must the answer
     state?" The model chooses from a list; it does not write the facts.
2. *Source finding* uses the same ledger instead of the free pick: a file is read when one of its lines answers a
   ledger item (plan.evidence already does a version of this); Atlas's own output folder is never a source
   unless the request names it.
3. *Write* with the ledger shown to the writer as "must contain", each item with its literal value.
4. *Verify by code*: each literal (number, date, time, name) appears in the output, written the way the material
   writes it; counts and limits hold.
5. *On a miss*: a targeted repair ("add this line's fact: ..."), not a rewrite; then the same job on the 8B; then
   stop and report.
6. *Three honest outcomes* replace "OK": **verified** (every ledger item found) / **done, not verified: X, Y** /
   **failed**. Crystals are saved only from "verified" plus, for templates, the owner's approval.

Why this one: it is aimed at the commonest Fresh-B failure class as described to me (a required fact or figure
missing), it is what makes escalation possible at all, and it is stated in terms of any task, not of a
benchmark. Risks, plainly: the model may choose the wrong facts; too many "musts" can break a length limit
(the ledger must respect limits and rank items); it adds about 13-25 s per task. Expected gain on unseen tasks,
as an estimate only: content tasks from about 1 in 8 to 3 or 4 in 8; false "OK" from about 90% to under 30%.
Kill rule in section 5.

**The other ideas, weighed**
- *Escalation 4B -> 8B on failed checks*: yes, but only after the ledger; today it would never trigger. Code is
  the exception: send code tasks to the 8B from the start (the 4B's repairs do not converge), and consider the
  optional cloud gate for code honestly: hidden edge cases are where small local models are weakest.
- *Tests from the request's examples*: already built (C2); it did not transfer (coding 0/4). Keep the harvested
  examples as hard checks, show the whole spec to writer and repairer, and report "passes N of M of your
  examples" in the outcome. Do not add more harvest patterns.
- *Template crystals*: yes, in session 3. This is the only path where correctness does not depend on the model
  each time: the owner approves one output, Atlas turns it into a template with blanks, later jobs are filled by
  code from the ledger.
- *Data tasks*: the model names the filter and the columns; code selects rows and computes aggregates (extend
  figures.py). Same principle as C3.

**Fix number 1 (claimed action without a tool): confirmed, refined**
The log shows T10a/T10b ended in one step: `final` with "Morning tabs opened: Gmail, WhatsApp Web, LinkedIn, and
Slack." and no tool call. Matching the model's wording ("opened", "sent") would be one more fragile rule. Make it
structural instead:
- a request that asks for an action (open, run, send, create, save, post) cannot end as success with zero
  successful tool calls: refuse the `final` once and show the tool list; a second time, end as **failed** with
  "I did not do this";
- the sentence the owner sees about what was done is written **by code from the tool log** ("Opened 4 tabs:
  ..."); the model's own "answer" text is never shown as a statement of action;
- never save a crystal from a task with no tool effect;
- this same rule is the safety net for messages ("sent" must mean a logged send that the owner approved).

## 5. Plan for the next three working sessions (ranked by gain per hour)

**Session 1: honesty and a ruler we can trust (about 3-4 h)**
1. Fix number 1 as above + the three-outcome result + crystal gate. About 1 h. Unit tests only; no benchmark tuning.
2. Fresh-B post-mortem by an agent that did not write Atlas's rules: sort the 11 failures into (a) unfair check,
   (b) source not found, (c) fact dropped, (d) wrong calculation or rows, (e) code. About 30 min. From this
   moment Fresh-B is a practice set ("Dev-B"), never again a score to quote.
3. Build **Exam-C**, sealed: 36 tasks, three personas and businesses different from all earlier sets, written by
   an independent author who cannot read atlas/, tests/ or the notes; checker self-tested as before. It reports
   two numbers per run: strict passes and the share of hidden checks passed. Add a second small set: **10 real
   tasks from the owner, judged by the owner** (the truest measure, and it costs nothing).
4. Run the frozen v0.7 on Exam-C once as the baseline (about 1 h on the 4B). Also run Daily-10 twice on the same
   code to learn the run-to-run noise.

Exam rules: only totals are read by anyone who changes Atlas; per-task results stay sealed; one run per
milestone (at most about four in its life); when the details are ever opened, the exam is retired and a new one
is written. Every report quotes three numbers: strict score, share of checks, and **false-OK rate**.

**Session 2: the requirements ledger (about 4 h)**
- Build it behind a switch (`ledger`). Develop on Daily-10 + Fresh-12 + Dev-B together (39 tasks).
- Accept only if all three practice sets improve or hold, and the false-OK rate on them falls below 30%.
- Then one Exam-C run. **Kill or rethink if Exam-C improves by fewer than 4 tasks of 36 and the false-OK rate
  does not at least halve.**

**Session 3: fallback and templates (about 4 h)**
- 8B on a "not verified" result; code tasks start on the 8B. Measure the cost in minutes and the gain on the
  practice sets, then Exam-C once.
- Owner-approved template crystals on two real workflows (proposal, follow-up message), with the the owner's CRM data if
  it can be reached. Measure: share of the owner's real weekly tasks done with no AI.
- Data tasks: rows and aggregates by code.

**Decision point after session 3.** If Exam-C is still under about 40% strict: change the promise instead of
the rules. Atlas becomes (a) instant, exact repeats of approved work, (b) a fast drafter that marks what it
could not verify, (c) an optional cloud step for hard new work. That is still a useful product on an 8-16 GB
laptop; "a local model that does any new task right" is not reachable at this size.

## 6. Where a real breakthrough could still come from, honestly

Not from decoding tricks: pulse, the short-list and skip-neurons were tested fairly and lost; the remaining
hardware ideas are worth single-digit to low double-digit percent. The 4B on the card is a good setting, not a
breakthrough.

Candidates that are still open, in my order of belief:
1. **Work without the model.** Owner-approved templates filled by code, plus exact repeats. Today 16.7% of the
   Daily-10 runs with no AI, 0% of the fresh sets. For a week of real sales and content work with many repeated
   shapes, 40-60% is plausible, each one instant and correct by construction. This is Atlas's own idea
   (crystallization) and nothing tonight contradicts it; it was simply measured on tasks with no repeats.
2. **A small model that knows when it is unsure.** False-OK near zero on unseen tasks is rarer and more valuable
   than a few more passes. It turns a 30%-right assistant into one whose "verified" can be trusted and whose
   "not verified: X" takes the owner ten seconds to fix.
3. **Saved reading taken further.** 30x is the largest measured number in the project. Pre-reading the owner's
   files while idle and the untested 8x smaller memory idea (g) would make "known material answers at once" the
   normal case. Needs measurement on real tasks; (g) is one Colab run.
4. **Learning from the owner's approved outputs** (the later-phase fine-tune). Uncertain, free on Kaggle, and
   only meaningful once there is a trusted exam and some approved data. Not before session 3.

How to read the pending 8B result on Fresh-B: 3/12 or less means the brain is not the bottleneck and the plan
above stands unchanged; 5/12 or more means escalation is worth more than I ranked it and should move into
session 2 beside the ledger. Either way the 8B will also have said "OK" to its failures, and that is cause 1.
