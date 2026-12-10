# Crystals v1: saved skills that really get saved

Written 2026-12-06, 00:30. Code: `atlas/crystals.py`. Tests: `tests/test_crystals.py` (24 tests).
Numbers: `python -m tests.test_crystals report` (uses tonight's logs; no AI engine is started).

## In plain words

A "crystal" is Atlas's memory of a job that went well: the steps it took, with blanks where the
details go (which client, which file, which price). The next time you ask for the same kind of
job, Atlas fills the blanks and runs the steps itself, with no AI at all. Tonight that memory
saved **nothing**: 0 of 12 benchmark tasks. The reason was not the tasks, it was two mistakes in
how the old code looked for the blanks. That is now fixed, and checked against tonight's logs:

- **Proposals from a template (T5a, T5b) are now saved as full skills.** Doing one again takes
  **about 6 thousandths of a second instead of 31 to 33 seconds**, with no AI, and the replay
  writes exactly the same file the AI wrote (checked letter for letter). One proposal teaches the
  other: the skill learned from the Acme proposal produces the Sakura one.
- **Jobs where the AI has to write new text (posts, code, a status update) can only be half
  saved**, and the honest news is that this saves little: **2 to 13% of the time** (3 to 5 seconds
  per task). The writing itself is the slow part, and new text has to be written again every time.
  Atlas must never re-use the old text for a new job: that is the safety rule, and it stays.
  Half-saving needs a small change in a file another agent is editing tonight, so it is **not
  switched on yet**; the change is written out below, already tested on a copy.
- **Four tasks are refused on purpose**: in them the AI chose which extra files to read. A choice
  like that has to be made fresh each time (tomorrow "the latest release notes" is a different
  file), so replaying it would be wrong.

| | saved as a skill | of 12 tasks run |
|---|---|---|
| before (v0), tonight | 0 | **0%** |
| now, as committed | 2 full skills | **17%** |
| with the small ladder change | 2 full + 5 half | **58%** |

What this means for the plan: the big win is the **full** skill (seconds become milliseconds).
The way to get more of them is to turn repeated writing jobs into **templates** (the AI writes the
template once; filling it in needs no AI). That is the proposed next step, not done tonight.

## What went wrong in v0 (from tonight's notes)

1. `two blanks next to each other (ambiguous)` (T5a, T5b, T9a, F4, F7, F8, F12). v0 looked for any
   word of the request anywhere inside any step value, as a run of letters. Re-running the old code
   on tonight's steps shows what it took for blanks: in T5a the word **"at"** (found inside
   "d**at**e=" and "autom**at**ion"), which then stood right next to the real blank "$4,000"; also
   "proposal" (inside the file name `proposal_template.md`). In T9a the word "read" (inside the AI's
   reply), next to `msg_boss.txt`. In F4, F7, F8, F12 ordinary words of the request that also occur
   in the text the AI wrote ("price", "list", "workshop", "are", "email"...).
2. `step value for 'content' contains text not from the request` (T2a, F1, F3, F10). Correct, but
   it threw the whole task away, including the parts that can be replayed.

## The design

**1. Values are read by name.** A step value is split the way the tool itself reads it:
`fill_template.values` is a list of `name=value` pairs (same splitting rule as `Tools.fill_template`).
The names belong to the template and stay fixed; each value is looked up in the request on its own.
Stored form: `{"kv": {"client": "{p0}", "date": "{today}", "price": "{p3}", "service": "{p2}"}}`.

**2. A blank is whole words of the request that are a whole value, or a whole part of one.**
"github.com" inside `https://github.com` counts (it stands between non-letters); "post" inside
`posts/x.md` does not. Punctuation around a word (`notes.md,` `"Hello"` `$4,000,`) is not part of
the value, neither when learning nor when matching.

**3. Where a value came from decides what happens to it.**

| the value is... | becomes | example |
|---|---|---|
| in the request | a blank `{pN}` | `proposals/acme.md`, `Acme Corp`, `$4,000` |
| today's date | `{today}`, worked out again at replay | `date=2026-12-05` |
| short fixed text (60 characters at most) | kept as it is (v0 rule) | `https://`, a template's field names |
| a date that is neither | **refused** (it would go stale) | |
| text of a written file that is not word for word from the request | **never stored**; the step becomes "ask the writer again" | a post, code, a report |
| anything else longer than 60 characters | **refused** | a shell command the AI made up |

For the text of a written file the 60-character allowance does not apply: only punctuation and
spaces may be fixed. Tonight's F4 post for X was exactly 60 characters long; under v0's rule a short
composed text like that could have been frozen and replayed.

**4. Full and half crystals.**
- *full*: every step replays with no AI. `CrystalStore.find(request)` returns only these, so the
  ladder as it is today can never be handed a step it cannot run.
- *half*: the file reads replay with no AI; each composed text is a step
  `{"tool": "write_file", "args": {"path": "{p1}"}, "ai": "write"}` with **no content**. `replay()`
  hands such a step to a writer function together with the files read *in this run*. Made only when
  the caller asks (`make_crystal(..., writer=True)`) and found only with `find(request, half=True)`.
- A half-crystal is refused when the writer would be given a file the request does not name
  (T9a, F4, F7, F8): that file was chosen during the task, by the AI or by a description like
  "the latest release notes", and the choice must be made again each time.

**5. Smaller rules.** A step whose file a later step writes again, with nothing reading it in
between, is dropped (the 4B's first, incomplete `fill_template`). The same value twice in a request
is one blank and must be the same twice when matching. A blank that was one word stays one word if
it is a path, URL, number or amount, or if it is not fenced by fixed words on both sides; a plain
word between two fixed words ("for Acme from") may become several ("for Sakura Trading Co from").
Two free-text blanks side by side are still refused; two one-word blanks side by side are fine.
A value filled into a `name=value` list may not contain `;`, a line break or `, name=`: the replay
stops instead (it could otherwise smuggle in a second pair).

**6. Self-tests: a crystal is saved only if all four pass** (`self_test`, names stored in the
crystal's `tests` field and printed in its `.py` copy):
1. *reproduce*: applied to its own request it gives the original steps exactly;
2. *round-trip*: a made-up request built from the pattern is read back with exactly the made-up
   values, and every value is used by a step (this is the test "ambiguous blanks" would fail);
3. *no-leak*: no word (4 letters or more) of the old request's values is left in a fixed part of a
   step. Example it catches: the request does not name the output file and the AI invents
   `proposals/acme.md` from "Acme Corp"; v0 kept that as fixed text, so a replay for Sakura would
   have asked to write over Acme's proposal;
4. *no-stored-text*: a writer step holds a path and nothing else.

**Safety, unchanged and enforced in code:** a replay goes through `Tools` (workspace only, asks
before overwriting, asks before every shell command); it never writes text that came from neither
the request nor a file read in the same run; a crystal file on disk contains no composed text
(tested by reading the saved files back). If learning itself fails for any reason, the task that
just succeeded is not affected (`make_crystal` returns "could not be analysed").

Old crystals saved by v0 still load and replay (tested). Unreadable files in the crystal folder are
skipped and left alone.

## Measured on tonight's logs

Source: `bench/daily10-v0.7-4b.json`, `bench/fresh-v0.7-4b.json` (12 tasks run, 11 succeeded), the
requests from `bench/daily10.py` / `bench/fresh.py`, the files the run wrote in
`workspace/<bench>/v0.7-4b/`. Each saved crystal was then really replayed in a fresh copy of the
task's input files. For half-crystals the writer was a stand-in (the engine was busy), so their
replay time = the measured no-AI part + the AI writing time *from the log*; it assumes the writer
needs as long as it did the first time.

| task | original | replay | time saved | result |
|---|---|---|---|---|
| T5a proposal | 33.1 s | 6 ms | ~100% | **full**, no AI; same file as the AI's, letter for letter |
| T5b proposal | 30.7 s | 6 ms | ~100% | **full**, no AI; same file |
| T2a two posts | 34.3 s | 29.9 s | 13% | half (needs the ladder change) |
| F12 contacts CSV | 45.1 s | 41.0 s | 9% | half |
| F10 status update | 105.0 s | 99.8 s | 5% | half |
| F3 code | 104.2 s | 99.8 s | 4% | half |
| F1 code | 192.2 s | 188.9 s | 2% | half |
| T9a, F4, F7, F8 | 38 to 167 s | - | - | refused: read a file the request does not name |
| T8 | 47.8 s | - | - | the task itself failed, nothing to save |

The log cuts `values` at 60 characters; the two full lines were rebuilt from the request and
confirmed by comparing the replayed file with the file the benchmark wrote. The 2 full crystals
replay in 4 to 12 ms across runs (the laptop was busy with a benchmark).

**Why half-crystals save so little.** The task brief expected the planning to be most of the time.
In v0.7 it is not: the fast path already plans by code, without the AI. What a half-crystal skips is
the reflex model's look at the request plus overhead, 3 to 5 seconds. Everything else is the writer,
and the writer must run again. So the half-crystal is correct and safe but a small win; it is worth
switching on mainly so that these tasks count, are recognised next time, and can later be upgraded
to templates.

## The ladder change (NOT applied: `atlas/ladder.py` is being edited by the v0.7 reviewer)

Tested on a copy of the repo (ladder.py as it stood at 00:20): all 116 tests of `tests.test_atlas` still pass with it, plus a new
end-to-end test (first request goes to the brain and is saved as a half-crystal; a second request
with other file names is answered at gate `half-crystal` with 0 reflex calls and 2 writer calls, the
writer sees only the new file; a missing input file falls back to the AI). The gate is named
`half-crystal`, so it is not counted in "% of tasks done without AI".

```diff
--- a/atlas/ladder.py
+++ b/atlas/ladder.py
@@ imports
-from .crystals import CrystalStore, make_crystal, normalize
+from .crystals import CrystalStore, make_crystal, normalize, replay
@@ def _ladder(self, request)
         # Gate 1: crystal
-        found = self.store.find(request)
+        found = self.store.find(request, half=True)
+        if found and found[0].kind == "half" and "figures" in self.features and figures_mod.NEEDS.search(request):
+            found = None                                          # figures are counted by the fast path, not by a replay
         if found:
             c, params = found
+            half = c.kind == "half"
+            res = Result("half-crystal" if half else "crystal", True, "", crystal=c.id)
             try:
-                outs = [self.tools.run(s["tool"], s["args"]) for s in c.render(params)]
+                outs = replay(c, params, self.tools, self._crystal_writer(request, res))
                 c.uses += 1
                 self.store.save(c)
-                return Result("crystal", True, "Done (saved skill, no AI).\n" + "\n".join(outs), crystal=c.id)
-            except ToolError as e:
+                if half:                                          # the reads ran with no AI; only the writer was asked
+                    outs = [o for s, o in zip(c.steps, outs) if s.get("ai")]
+                res.answer = ("Done (saved skill: files read with no AI, text written by the AI).\n" if half
+                              else "Done (saved skill, no AI).\n") + "\n".join(outs)
+                return res
+            except Exception as e:
+                if not half and not isinstance(e, ToolError):
+                    raise
+                notes += res.notes
                 c.fails += 1
                 if c.fails >= 2:
@@ just above "# ---------- learning ----------"
+    def _crystal_writer(self, request, res):
+        """What a half-crystal calls for each text it must write again: the same writer, with the same
+        checks, as the fast path. `sources` are the files the crystal has just read in this run."""
+        def writer(path, sources, written, outputs):
+            code = all(o.lower().endswith(plan.CODE_EXT) for o in outputs)
+            others = [o for o in outputs if o != path]
+            note = f"Write only the text that belongs in {path}; {', '.join(others)} is written separately." if others else ""
+            obs, step = self._write(request, {"tool": "write_file", "args": {"path": path, "instructions": note}},
+                                    [request] + (sources if code else plan.fit(sources)), written, res)
+            return obs, step["args"]["content"]
+        return writer
+
@@ def _learn(self, request, r)
-        c, why = make_crystal(request, r.trace)
+        c, why = make_crystal(request, r.trace, writer=True)
         if c:
             self.store.add(c)
             r.crystal = c.id
-            r.notes.append(f"new saved skill {c.id}: '{' '.join(t if isinstance(t, str) else '{p%d}' % t['p'] for t in c.template)}'")
+            r.notes.append(f"new saved skill {c.id}: '{' '.join(t if isinstance(t, str) else '{p%d}' % t['p'] for t in c.template)}'"
+                           + (" (half-crystal: files are read with no AI, the text is written by the AI again)" if c.kind == "half" else ""))
```

Without this change nothing breaks: the ladder keeps calling `find(request)` and
`make_crystal(request, trace)`, which only ever deal in full crystals.

Two things for the owner to decide with the change: (a) a crystal answer is returned without the
"Did that do what you wanted?" question, as full crystals already are; for a half-crystal the text
is new each time, so asking may be wanted; (b) tasks that need computed figures skip the
half-crystal and go the normal way (kept simple on purpose).

## Limits, stated plainly

- Matching is still by wording: "draft a proposal for X from T for S at P and save it as F" is one
  skill; "make X a proposal..." is another task to the crystal gate and goes to the AI (which then
  saves a second crystal). Recognising reworded requests is the later "reflex brain as crystal
  matcher" phase.
- A value the AI derived from the request ("acme" from "Acme Corp") is not understood; such a task
  is refused by the no-leak test rather than guessed at.
- A full crystal may keep a short fixed value the AI chose and the owner confirmed (the four URLs of
  "open my morning tabs"); that is v0's rule, unchanged.
- Half-crystal times above are estimates from the log, not a live run.
- Not measured tonight: how often tomorrow's real requests reuse yesterday's wording.

## Proposed next steps (not done)

1. Apply the ladder change after the v0.7 review lands; re-run Daily-10 twice in a row to measure
   real repeat speed (T5a, T5b, T4a, T4b, T10 should answer in milliseconds).
2. **Template crystals**: when a half-crystal has been used a few times, let the AI write a template
   with `{{blanks}}` once; from then on the job is `fill_template`, a full crystal. This is the
   route by which writing jobs become no-AI jobs.
3. "Choose the files again" as its own replay step, so T9a/F4/F7/F8 can at least be half-saved.
