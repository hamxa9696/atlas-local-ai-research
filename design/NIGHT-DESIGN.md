# Night design (v0.7): fewer steps, code checked against the task, sums done by code

Written 2026-12-05 by the design agent (read-only analysis; this file is the only thing it created). Base: commit `a889c38` (v0.6 + "reflex writes only dictated text"). Studied: `atlas/`, both benchmark
harnesses and checkers, `bench/daily10-v0.5.*`, `bench/fresh-v0.5.*`, `bench/fresh-v0.5b.*`, `data/logs/brain.log`.

**Held-out honesty.** Nothing inside `bench/freshb/` was opened. While listing untracked files I saw the *file names* in `bench/freshb/inputs` once: no contents, no tasks, no checker. Nothing below uses
it. Fresh-12 is now a development set (its failures were studied here); only Fresh-B measures unseen tasks: run it once, last.

**Not designed here (already done):** broken-JSON retry, amount format in templates, similarity repair (v0.6); reflex may only write dictated text (`31df956`).
**Rules kept:** standard library only, no downloads, no installs, `unittest`. **Reference code** that was run to validate the snippets and the prose-only pieces below (`calc`, `table_digest`, `tidy`,
`merge_code`, harvest helpers): `final_proto.py`, `harvest3.py`, `spec_check.py`, `spec_check2.py` in `C:\Users\user\AppData\Local\Temp\claude\s\661761672848\scratchpad\` (temporary; this file is complete without it).

## 0. In plain words
(1) The big model is asked 4–7 small "what next?" questions per task, 31–41 s each. For "read these files, write those files" Atlas can plan the steps itself: about half the waiting goes away, and so does
the "too many steps" family of failures (3 of the last 6 tasks). (2) Code is tested against examples and rules taken from the task, not against tests the model invents after seeing its own code. (3)
Counting rows and doing sums is done by Python; the model only says *what* to add up. (4) Each output file gets its own checklist from the request (length limit, who it is for, platform limits). (5) A
20-minute engine test may make writing clearly faster for free. (6) Fixing a file "in place" swaps in only the functions the model rewrote.

## 1. Root causes
| Task | What went wrong (root cause) | Fixed by |
|---|---|---|
| T2a | The one-time "you have NOT read…" reminder swallowed the first write (x.md). The brain then wrote Facebook first and put X's "under 280 characters" into Facebook's instructions, so "longer than X" never applied; x.md came out too similar twice; all 6 steps used. | C1 (fixed order, no reminder, no model-written instructions), C4 (limit tied to X only) |
| T5a, T5b | "$4,000" became "4000"; a 1,276-token ramble inside JSON was cut off and ended the task. | v0.6 (done) |
| T8 | `slugify` strips hyphens too: `'already-slug'` gives `'alreadyslug'`. The model wrote its tests after seeing its code, so they passed. | C2 (clean-twice probe, tests written from the task) |
| T3 | Strict pass, but "too many steps": the reminder made it read two unrelated messages. | C1 |
| F1 | Four hidden cases fail (`"  1H 2M 3S "` rejected; `"30m1h"`, `"1h1h"`, `"1 h"` accepted). The spec file states exactly these rules, but the tester prompt and the repair prompt contain only request + code, never the spec. | C2 |
| F3 | The spec's own first example fails (`090-1234-5678` gives `None`). Same cause as F1. | C2 |
| F2 | Passed, 818 s: 636 s went into rewriting the whole file twice because of wrong model-written tests. | C2, C6 |
| F4 | Reminder swallowed the write, x.md never written. Brain read the price list instead of the launch plan (wrong launch price, invented end date). LinkedIn text is a hashtag loop that ran to the 700-token cap (3,302 characters). `is_x` is false for `f4_x.md`, so the X post had no length check. 934 s. | C1 (sources, order), C4 (limits, trimming) |
| F7 | Steps: reminder, note written first, "final" refused, out of steps. Content: "seats left" is 12 − 5 = 7 and needs counting CSV rows; the model wrote "3" or no number. | C1, C3 |
| F8 | Maintenance ×1 instead of ×3 months; 10% discount applied to everything; tax and total wrong; client not named. Atlas's own "numbers not found in the sources" check fired on derived numbers and cost a repair; then it wandered until out of steps. | C3 (items, rules, sums by code), C4 (who it is for), C1 |
| F9 | Strict pass, but "too many steps" (read invoice_tools.py by mistake, then the reminder). 483 s. | C1 (policy found by description, invoice file by its ID) |
| F10 | One paragraph, no greeting: not addressed to Dr. Kuroda. | C4 |
| F11 | Reflex copied the request into the file. | `31df956` (done). In C1 the reply gets services_faq.md from the pick and availability.md because the FAQ names it. |
| F12 | Ryo Takeda twice (same e-mail); company written in the name column on the 3 lines whose source order is "Company / Person"; the 51% copy score is a side effect of both. | C4 drops the duplicate and checks header and coverage. The column mix-up only gets a prompt hint: **likely still fails.** |

Three causes explain 10 of these 14 rows: the step loop (T2a, T3, F4, F7, F8, F9), tests that cannot see the spec (T8, F1, F2, F3), arithmetic left to the model (F7, F8).
**Where the time goes** (brain tasks): Daily-10 v0.5 avg 256 s, 48 JSON steps at 30.8 s = 48% of the time; Fresh F1–F6 avg 624 s (steps 32%, writing 66%: runaways and wasted repairs); Fresh F7–F12 avg 387
s (steps 59%). Server log: reading 8.5–10 tok/s; writing 2.0–3.8 tok/s (avg 2.45) against 4.07 tok/s in the short knee test.

## 2. Changes, ranked by expected gain per hour of work
**For all six.** (a) One switch: `config.FEATURES = set(filter(None, os.environ.get("ATLAS_FEATURES", "fast,codecheck,figures,limits,merge").split(",")))`; `Atlas.__init__(..., features=None)` stores
`self.features = set(config.FEATURES if features is None else features)`; the test helper becomes `make(tmp_path, brain=(), reflex=(), yes=True, features=())`, so the 35 existing tests run the old code
unchanged and every new test names what it needs. Benchmark summaries add `"features": sorted(config.FEATURES)`. (b) Do not edit the step loop in `_brain` tonight; it stays as the fallback. (c) New model
calls go through one helper `_call(self, res, kind, prompt, n, schema=None)`: it calls `self.brain.complete(prompt, n, schema)`, adds the tokens to `res` and appends `{"kind", "read", "gen", "s",
"hit_limit": gen >= n}` to a new `Result.calls` list (bench rows add `"calls": r.calls`). Add no keyword arguments to `Engine.complete` (the tests' `FakeEngine` has none). (d) Never read `bench/freshb/`.

### C1. Fast path: Atlas plans "read these, write those" itself
**Gain:** T2a; F4/F7/F8 stop losing files and steps; T3/F9 report success. On unseen tasks it removes skipped writes, wandering, repeated reads, early "final" and the step limit. **Speed:** 3–5 JSON steps
gone per task (90–200 s) and materials are read once; a pick call (25–45 s) is added on about a third of tasks.
**Files:** new `atlas/plan.py`; `atlas/ladder.py`: new `_fast`, `_pick`, `_task_block`, 4 lines at the top of `_brain`.
```python
# atlas/plan.py — pure functions, no model. Move PATH here from ladder.py (ladder does: from .plan import PATH).
STALE = re.compile(r"\bOLD\b|\b(?i:superseded|replaced by|outdated|deprecated|obsolete|archived|do not use)\b")
STOP = set("the a an and or of to in on for with my me it is are this that from by at as i we you your our please file files write make "
           "save read turn into using use about what when how which will can not all any each one two new out more most very just".split())
ASKS = re.compile(r"\b(reply|replies|respond|answers?|questions?|mention|include|including|tell (?:people|them|her|him))\b", re.I)
NOT_FAST = re.compile(r"https?://|\bwww\.|template|\b(?:clipboard|browser|tabs?|open|run|execute|install)\b", re.I)
READS = re.compile(r"\b(?:from|using|use|read|summari[sz]e|turn|following|go through|based on)\s+(?:the\s+)?(?:file\s+)?$", re.I)
CODE_EXT = (".py", ".js", ".ts")
_words   = lambda t: [w[:5] for w in re.findall(r"[a-z]{3,}", t.lower().replace("-", "")) if w not in STOP]
_nwords  = lambda n: [w for w in re.split(r"[_\-. ]+", n.rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()) if len(w) >= 3 and not re.fullmatch(r"v?\d+", w)]
_family  = lambda n: re.sub(r"[_\-.]?v?\d+", "", n.rsplit(".", 1)[0].lower()) + "." + n.rsplit(".", 1)[1]
_natural = lambda n: [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", n.lower())]
_ids     = lambda t: set(re.findall(r"\b[A-Za-z]{2,}[-_]\d[\w-]*\b", t))          # INV-2026-031, PO_77 ...
# scan(root) -> {posix name: text}: files at depth <= 2 with extension .md .txt .csv .tsv .json .py .yaml .yml .html .js .ts,
# <= 200 kB, skipping folders that start with "." or "__", at most 300 files.
def current(n, files):                       # newest member of n's family (price_list_2025 / _2026); None if that one says it is old
    best = max((m for m in files if _family(m) == _family(n)), key=_natural)
    head = "\n".join([l for l in files[best].splitlines() if l.strip()][:2])
    return None if STALE.search(head) else best
def referenced(start, files, have, hops=2):  # files whose exact name is written inside a chosen file ("see clients.csv")
    found = []
    for _ in range(hops):
        for c in list(start) + found:
            for n in sorted(files):
                if n not in have and n not in found and re.search(r"(?<![\w/-])" + re.escape(n.rsplit("/", 1)[-1]) + r"(?!\w)", files.get(c, "")):
                    found.append(n)
    return found
def resolve(request, files, outs=()):        # -> (names in reading order, {name: reason})
    chosen, why = [], {}
    def add(n, reason, named=False):
        n = n if named else current(n, files)                     # a file the owner names is used as is, even an old one
        if n and n in files and n not in chosen and (named or n not in outs):
            chosen.append(n); why[n] = reason
    for m in PATH.finditer(request):                               # 1. named in the request
        if m.group(1) in files: add(m.group(1), "named in the request", named=True)
    stems, rids = set(_words(PATH.sub(" ", request))), _ids(request)
    for n in sorted(files):
        nw = _nwords(n)
        if len(nw) >= 2 and all(w[:5] in stems for w in nw): add(n, "described in the request")   # 2. "my current price list"
        elif rids & _ids(files[n]): add(n, "contains " + sorted(rids & _ids(files[n]))[0])        # 3. same ID as the request
    for n in referenced(chosen, files, chosen): add(n, "named inside another chosen file")        # 4.
    return chosen, why
def candidates(request, files, chosen, outs, limit=30):   # every other current non-code file as (name, first line)
    hot = set(_words(PATH.sub(" ", request))) | {w[:5] for c in chosen for w in _nwords(c)}
    names = [n for n in files if n not in chosen and n not in outs and not n.lower().endswith(CODE_EXT) and current(n, files) == n]
    names.sort(key=lambda n: (not any(w[:5] in hot for w in _nwords(n)), n))    # names sharing a word with the task first
    return [(n, next((l.strip().lstrip("#").strip()[:60] for l in files[n].splitlines() if l.strip()), "")) for n in names[:limit]]
def needs_pick(request, chosen): return not chosen or bool(ASKS.search(request))
def missing_input(request, files): return any(m.group(1) not in files and READS.search(request[:m.start()]) for m in PATH.finditer(request))
# fit(sources, total=7500, each=3000): every material gets the same cap (start: each), lowered by 250 until the sum is <= total, never below 500 (CJK
# characters count double); a cut material ends with "\n[... cut ...]". This keeps the prompt inside the 4,096-token window.
```
`ladder.py`: `_task_block(request, sources)` returns exactly what `_write` builds today, `f"Task: {request}\n\n" + "\n\n".join(f"--- material {i+1} ---\n{s[:3000]}" ...)`. `_write` and every new call
(pick, figures, tests) start their user message with it, under `WRITER_SYSTEM`. The server reuses its reading only for a prompt that begins character-for-character the same, so this text must be built in
one place.
```python
def _fast(self, request):                    # returns a Result, or None when the request does not have this shape
    outs = self._outputs(request)
    if not outs or plan.NOT_FAST.search(request): return None
    files = plan.scan(Path(self.tools.workspace))
    if plan.missing_input(request, files): return None           # let the loop report the missing file
    chosen, why = plan.resolve(request, files, outs)
    if any("{{" in files[n] for n in chosen): return None        # a template: the loop has fill_template
    res, sources, written = Result("brain", False, ""), [request], {}
    def read(n, reason):                                         # through the tool: same safety rules, same trace as the loop
        sources.append(f"[file: {n}]\n" + self.tools.run("read_file", {"path": n}))
        res.trace.append({"tool": "read_file", "args": {"path": n}})
        res.steps.append({"action": "read_file(plan)", "args": {"path": n}, "why": reason})
    for n in chosen: read(n, why[n])
    is_code = all(o.lower().endswith(plan.CODE_EXT) for o in outs)
    if not is_code and plan.needs_pick(request, chosen):
        cands = plan.candidates(request, files, chosen, outs)
        picked = self._pick(request, sources, cands, res) if cands else []
        for n in picked + plan.referenced(picked, files, chosen + picked): read(n, "picked")
    if not is_code: sources[1:] = plan.fit(sources[1:])
    # C3 hooks in here: sheet, figures = self._figures(request, sources, res); if sheet: sources.append(sheet)
    x_first = lambda p: 0 if {"x", "twitter", "tweet"} & set(re.split(r"[_\-./ ]+", p.lower())) else 1
    problems = []
    for path in sorted(outs, key=x_first):                       # the piece with the hard limit first, the rest in request order
        others = [o for o in outs if o != path]
        note = f"Write only the text that belongs in {path}; {', '.join(others)} is written separately." if others else ""
        obs, step = self._write(request, {"tool": "write_file", "args": {"path": path, "instructions": note}}, sources, written, res)
        res.trace.append(step); written[path] = step["args"]["content"]
        if "still failing" in obs or "still disagree" in obs: problems.append(f"{path}: {obs[-200:]}")
    res.ok = True
    res.answer = "Wrote " + ", ".join(outs) + "." + (" Please check: " + " | ".join(problems) if problems else "")
    return res
```
`_brain` starts with: `if "fast" in self.features:` try `r = self._fast(request)`; `if r is not None: return r`; on any exception add the note `fast path failed (...)` and continue into the loop. `_pick`:
user message = `_task_block(...)` + the text below + one line `- name — first line` per candidate; 80 tokens; schema
`{"type":"object","properties":{"files":{"type":"array","maxItems":3,"items":{"type":"string","enum":[names]}}},"required":["files"]}`; keep only names that were offered; log `{"action": "pick", "offered":
N, "picked": [...]}`.
> (Atlas planning step: do not write the text yet.) Other files in the folder: … Which of them hold facts this task needs that are NOT in the material above (prices, dates, numbers, sign-ups, availability,
> rules, answers to the questions asked)? Choose at most 3. Choose none if the material is enough or a file is not clearly about this task.

**Validated without the model** on all 19 file-writing requests of both development sets: 14 fully resolved with no extra file; the other 5 (F4, F6, F7, F11, T9a) all trigger the pick with the needed file
in the list (T9b also asks and should choose none). A word-overlap ranking was tried instead of the pick and rejected: two needed CSV files fell outside the top 10.
**Tests** (`features={"fast"}`; brain replies are plain texts, no JSON steps): (1) two outputs from notes.md: 2 model calls, x.md written first, trace = read, write, write; (2) `resolve`: newest of a
family; a file whose first lines say OLD/superseded is skipped unless named; "my current price list" finds price_list_2026.md and then the clients.csv it names; a request ID finds the CSV holding it; (3)
reply task: scripted pick `{"files": ["faq.md"]}` also reads the file that faq.md names; the schema enum holds no outputs, old files or code files; (4) "turn blog.md into …" makes no pick call; (5) a URL,
the word template, or a named file containing `{{` uses the loop; an exception inside `_fast` still ends in a finished loop run; (6) `fit`: four 5,000-character sources come back within 7,500 in total.
**Risk: medium** (new control flow). Guards: switch, fallback, same `_write`, same trace shape so `_learn` behaves as before. Watch for picks that add unrelated files.

### C2. Code is checked against the task, not against itself
**Gain:** F1, F3, T8 (the prototype fails each of Atlas's wrong outputs and passes every reference solution); F2 should need about a third of the time.
**Speed:** no blind repairs; the tester call reuses the writer's reading. **Files:** new `atlas/codecheck.py`; `ladder.py`: `_write` (hints) and a new `_self_test2` used when `"codecheck"` is on. Checks
are taken from the text one line at a time (`funcs` = names written as `name(` in the request plus the functions of the file being edited; `only` = that function when there is exactly one; ARROW =
`(?:->|→|=>|⇒)`):
```python
# HARD (certainly right):
#  `f(args)` -> out   r"`?\b(F1|F2)\((.*?)\)`?\s*(?:ARROW|==|returns|gives)\s*`?([^`\n]+?)`?\s*[.;,]?\s*$"   => assert f(args) == out
#  `in` -> `out`      r"`([^`\n]+)`\s*ARROW\s*`([^`\n]+)`"                                    (needs only)  => assert only(in) == out
#  e.g. X -> Y        r"(?:e\.g\.|for example|example:)\s*(.+?)\s*ARROW\s*(.+?)[.]?\s*$"  re.I (needs only)  => assert only(X) == Y
#  the same three patterns inside each existing function's docstring belong to that function (ast.get_docstring).
#  input:  ast.literal_eval; if that fails, or it is a bare number and the first parameter is named text/s/string/str/name/line/
#          value/raw/phone/title, use the raw text as a string.   output: None/True/False => "is"; a number n => "in (n, 'n')"; else "== 'text'".
def harvest_errors(text, fn):                # SOFT: quoted examples in the bullet list under a sentence that says to raise an error
    out, exc = [], None
    for line in text.splitlines():
        m = re.search(r"(?i:\braises?)\s+(?:an?\s+)?`?([A-Z]\w*(?:Error|Exception))`?", line)
        if m: exc = m.group(1)
        elif exc and line.strip() and not re.match(r"\s*([-*•]|\d+[.)])\s+", line): exc = None     # the list ended
        if exc: out += [f"assert raises({exc}, {fn}, {q})" for q in re.findall(r'`("[^"`]*")`', line)]
    return list(dict.fromkeys(out))
# SOFT property probes, each switched on only by the wording (text = request + material):
IDEM = re.compile(r"clean|normali[sz]e|slug|tidy|saniti[sz]e|canonical|standardi[sz]e|\bstrip|\btrim|dedupe|collapse", re.I)   # on fn + request
PAD  = re.compile(r"(spaces?|whitespace)[^.\n]{0,60}(before|after|around|leading|trailing)[^.\n]{0,60}(ignored|removed|stripped|do(es)? not matter)"
                  r"|leading (and|or) trailing (spaces|whitespace)", re.I)
CASE = re.compile(r"\b(lower|upper)(?:[- ]?case)?\s+(?:or|and)\s+(?:upper|lower)[- ]?case\b|case[- ]insensitive|ignor\w+ case|\bany case\b|regardless of case", re.I)
PROBES = ["Hello, World!", "  Many   spaces  ", "MiXed Case 123", "already-done", "a_b c.d", ""]       # used only when IDEM matches
# seeds = strings written as `"..."` in the material + string arguments of the harvested checks (+ PROBES when IDEM)
HARNESS = r'''
import ast, json, sys
src, fn, seeds, flags, tests = json.loads(sys.stdin.read())
g = {"__name__": "atlas_selftest"}; last = [""]
def raises(exc, f, *a, **k):
    try: r = f(*a, **k)
    except exc: return True
    except Exception as e: last[0] = "raised %s instead" % type(e).__name__; return False
    last[0] = "returned %r instead of raising" % (r,); return False
g["raises"] = raises
exec(compile(src, "code", "exec"), g)
f = g.get(fn); fails = []
def got(t):
    try:
        n = ast.parse(t).body[0].test
        if isinstance(n, ast.Compare): return "  (got %r)" % (eval(compile(ast.Expression(n.left), "t", "eval"), g),)
    except Exception as e: return "  (raised %s: %s)" % (type(e).__name__, str(e)[:60])
    return "  (%s)" % last[0] if last[0] else ""
for kind, t in tests:
    last[0] = ""
    try: exec(t, g)
    except AssertionError: fails.append([kind, t + got(t)])
    except Exception as e: fails.append([kind, t + "  -> " + type(e).__name__ + ": " + str(e)[:80]])
def call(x):
    try: return ("ok", f(x))
    except Exception as e: return ("err", type(e).__name__)
for x in (seeds if f else []):
    k, y = call(x)
    if flags.get("idem") and k == "ok" and isinstance(x, str) and isinstance(y, str) and call(y) != ("ok", y):
        fails.append(["soft", "%s(%r) gave %r, but %s(%r) gave %r: a cleaned value must stay unchanged" % (fn, x, y, fn, y, call(y)[1])])
    if flags.get("pad") and k == "ok" and isinstance(x, str) and x and x == x.strip() and call("  " + x + "  ") != (k, y):
        fails.append(["soft", "%s(%r) must equal %s(%r) == %r, got %r" % (fn, "  " + x + "  ", fn, x, y, call("  " + x + "  ")[1])])
    if flags.get("case") and k == "ok" and isinstance(x, str):
        for v in (x.upper(), x.lower()):
            if v != x and call(v) != (k, y): fails.append(["soft", "%s(%r) must equal %s(%r) == %r, got %r" % (fn, v, fn, x, y, call(v)[1])])
print(json.dumps(fails, ensure_ascii=False))
'''   # run: [sys.executable, "-I", "-X", "utf8", "-c", HARNESS], input=json.dumps([code, fn, seeds, flags, [[kind, test], ...]]),
      # cwd=temporary folder, encoding="utf-8", timeout 20 s; timeout or unreadable output = one "hard" failure with the last stderr line.
```
Flow (`material` = `"\n\n".join(sources[1:])`; ask the owner once, as today, before anything runs):
1. Before the first draft `_write` adds to the hints: the harvested checks ("Your code will be checked with these examples taken from the task: …", at most 12) and one sentence per active property
   ("Applying the function to its own result must give the same result", "Spaces around the input must not change the result", "Upper or lower case must not change the result").
2. Run hard + soft checks. If no hard check fails: one tester call, `_task_block(...)` + the text below, 320 tokens (it shares the writer's reading and sees the spec, **not the code body**). Keep lines
   that start with `assert`, compile and name a known function (at most 10); they count as soft.
   > (Atlas checking step: do not write the file.) Write 6 to 10 Python assert lines that check {signatures} against the task and material above: one line per rule or example stated there, normal input
   > first, then the edge cases the rules mention. For input that must be rejected write: assert raises(ErrorName, function, value). Do not test anything the task and material do not state. Output only the
   > assert lines.
3. Up to 2 repairs, each a continuation of the writer conversation `[("user", user), ("assistant", code), ("user", ask)]` under `WRITER_SYSTEM`. `ask` lists first "Checks taken from the task/material (the
   code is wrong here):" with the hard failures and the harvested soft ones, then "Extra checks written by the model (if one contradicts the task/material, ignore it):", each with its got-value; it ends
   with today's wording (one line per failed check with the cause, then the complete corrected code in one python block).
4. Accept a repair only if it compiles and the pair `(hard failures, all failures)` gets smaller. Return `(code, [failure messages])` as today and log `"checks": {"hard": n, "soft": n, "model": n,
   "hard_fail": k, "fail": k, "repairs": r}` in the write step.

**Tests:** each harvest pattern with one matching line and one that must not match; `harvest_errors` stops at the first non-bullet line; harness: a slugify that drops hyphens fails the clean-twice probe
with both values in the message, a correct one passes, an endless loop gives the time-limit failure; PAD/CASE match "Leading and trailing spaces are ignored" / "lower or upper case" and not ordinary
sentences; ladder with `{"codecheck"}`: buggy draft, the repair prompt contains the spec text and "(got", the repaired file passes; a "repair" that fixes a soft check but breaks a hard one is rejected.
**Risk: low–medium.** A wrongly harvested check would push good code off course: hard patterns need explicit example notation, everything inferred is soft, and no repair may add a hard failure.

### C3. Figures: tables counted and sums done by code
**Gain:** F7 (likely), F8 (possible: the arithmetic becomes exact; reading "three months" is still the model's job); ends the clash between "numbers not found in the sources" and honest totals. Transfers
to quotes, invoices, seat counts, monthly numbers. **Speed:** one extra call (60–100 s) only on tasks that ask for figures.
**Files:** new `atlas/figures.py`; `ladder.py`: `_figures`, the hook in `_fast`, `_write(..., figures=None)`; `contracts.py`: `Contract.required`, used in `check`.

1. `table_digest(name, text)` for every `.csv`/`.tsv` source, always, no model (`csv` module), at most 6 lines per file: `"{name}: {N} rows (not counting the header)."`; a column where every value is a
   number: `"{name}, column {h}: sum S, smallest A, largest B."`; a column with at most 6 different values and at least one repeat: `"{name}, column {h}: confirmed = 5, cancelled = 1."`
2. A model call only when the request matches `NEEDS`: `_task_block(...)` + the digest lines + the text below, 300 tokens. `NEEDS = re.compile(r"\b(total|subtotal|sum|tax|discount|how many|how much|number
   of|left|remaining|average|percent|difference|balance|overdue|deadline|due date|valid until|days? (?:late|left|until))\b|%", re.I)`
   > (Atlas planning step: do not write the text yet.) The text needs exact figures; nothing may be calculated by heart. Today is {date} ({weekday}). 1. ITEMS: one line per thing the task asks about: what
   > | how many (quote the words that say so) | unit value from the material. 2. RULES: quote each rule in the material that changes the figures, what it applies to and what it does NOT apply to. 3. CALC:
   > one line per figure the text must state, written `name = arithmetic`, using only numbers from the material, the counts above and earlier names. Plain numbers, no currency signs. Dates as 2026-12-31;
   > days may be added or subtracted. Example: seats_left = 12 - 5
3. `calc(text, today)`: for each line matching `^\s*(?:[-*•]\s*|\d+[.)]\s*)?`?([A-Za-z_][A-Za-z0-9_ ]{0,40}?)`?\s*=\s*([^=].*)$`: name → lower case with `_`. Expression: cut at `#`; NFKC; drop `¥ $ € £ yen
   JPY USD EUR 円`; drop thousands commas `(?<=\d),(?=\d{3}\b)`; `N%` → `(N/100)`; `×` → `*`, `÷` → `/`, `x` between digits or brackets → `*`; ISO dates → `D(y,m,d)`; drop a trailing `= number` (the model's
   own result). Evaluate with an `ast` walker that allows only: numbers; names computed earlier and `today`; unary `+ -`; binary `+ - * / // %` (no `**`); calls to `round min max abs int D` without
   keywords; date ± whole days and date − date. Anything else, or any error, drops that line. Whole floats become ints, others are rounded to 2 places.
4. The sheet (digest lines, plus the computed lines when there was a call) goes in as the **last source**: the writer sees it and the existing number check allows it. `[figures computed by Atlas: exact,
   use them as they are, never recalculate]` / `workshop_signups.csv, column status: confirmed = 5, cancelled = 1.` / `seats_left = 12 - 5 = 7` / `valid_until = 2026-12-05 + 30 = 2027-01-04 (Monday, 4
   January 2027)`
5. A computed number is **required** in a text when its name shares a word of 4+ letters with a `must_include(request)` clause (`seats_left` with "how many seats are still left"; `subtotal`, `discount`,
   `tax`, `total` with F8's "with a subtotal, …"). `_write` adds the hint "State these computed figures: …" and sets `contract.required`; `check` fails with "the computed figure seats_left = 7 is missing"
   unless `has_number(text, 7)`: NFKC, remove thousands commas, then `(?<![\d.])7(?![\d]|\.\d)`. Dates are shown, never required.

Prototype on F8's lines: 60,000 / 20,000 / 24,000, discount 8,000, subtotal 96,000, tax 9,600, total 105,600: the checker's figures, when the model supplies the right lines.
**Tests:** digest of a 3-row status CSV; numeric column sums; a column of unique names is skipped; `calc` on the F8 chain with `¥60,000 × 1` and `10% * x`; `__import__('os')`, `9**9**9`, `1/0` and unknown
names are dropped without an error; date + 30 gives the weekday; ladder with `{"fast","figures"}`: a draft without the number fails "computed figure … is missing" and the repair passes; no figures call
when the request has no figure word.
**Risk: medium.** A wrong formula now looks official: the sheet shows every formula and is copied into `res.notes` so the owner can check it.

### C4. Each output gets its own checklist from the request
**Gain:** F10; F4 (X limit enforced, LinkedIn loop trimmed); F8's missing client name; F12's duplicate; T2a's limit on the wrong file. **Speed:** an X post stops at 160 tokens instead of up to 700; loops
are cut for free. **Files:** `contracts.py`: `Contract.__init__(…, outs=None)`, `check`, new `bind`, `recipient`, `tidy`, `tidy_csv`; `ladder.py::_write`: pass `outs`, add hints, use the token budget, call
`tidy` before `check`.
```python
UNIT = r"(characters|chars|words|sentences|posts|tweets|lines|bullets|points|paragraphs)"      # when checking: chars = characters, tweets = posts
RANGE = re.compile(r"\b(\d+)\s*(?:to|-|–)\s*(\d+)\s+" + UNIT, re.I)
LIMIT = re.compile(r"\b(under|below|less than|fewer than|at most|max(?:imum)?(?: of)?|up to|no more than|within|"
                   r"at least|over|more than|min(?:imum)?(?: of)?)\s+(\d[\d,]*)\s+" + UNIT, re.I)
def name_tokens(path): return [t for t in re.split(r"[_\-. ]+", path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0].lower()) if t and not t.isdigit()]
def constraints(request):                    # -> [(position, unit, low, high)] in reading order
    out, taken = [], []
    for m in RANGE.finditer(request):
        out.append((m.start(), m.group(3).lower(), int(m.group(1)), int(m.group(2)))); taken.append((m.start(), m.end()))
    for m in LIMIT.finditer(request):
        if any(a <= m.start() < b or a < m.end() <= b for a, b in taken): continue
        n, w = int(m.group(2).replace(",", "")), m.group(1).lower()
        lower = w in ("at least", "over", "more than") or w.startswith("min")
        out.append((m.start(), m.group(3).lower(), n if lower else None, None if lower else n))
    return sorted(out, key=lambda c: c[0])
def bind(request, outs):                     # each stated limit goes to the output whose channel word comes last before it
    low, marks = request.lower(), []
    for p in outs:
        for tok in name_tokens(p):           # "x" in posts/x.md matches "for X (under 280…", never the path itself
            marks += [(m.start(), p) for m in re.finditer(r"(?<![\w/.-])" + re.escape(tok) + r"(?![\w/-]|\.\w)", low)]
    res = {p: [] for p in outs}
    for pos, unit, lo, hi in constraints(request):
        start = max(low.rfind(". ", 0, pos), low.rfind(";", 0, pos)) + 1
        before = [(mp, p) for mp, p in marks if start <= mp < pos]
        everyone = len(outs) == 1 or not before or re.search(r"\b(each of them|both|all of them)\b", low[max(0, pos - 30):pos])
        for p in (outs if everyone else [max(before)[1]]): res[p].append((unit, lo, hi))
    return res
TITLE, WORD = r"(?:(?:Dr|Mr|Ms|Mrs|Prof)\.?\s+)?", r"[A-Z][a-z][\w'’-]*"
NAME = "(" + TITLE + WORD + r"(?:\s+" + WORD + r"){0,2})"
WHO = [re.compile(r"\b(?:send|sent|sending|forward|email|e-mail|mail|message|reply|respond|write)\s+(?:(?:it|this|that|them|one)\s+)?(?:back\s+)?to\s+" + NAME),
       re.compile(r"\b(?:email|e-mail|message|letter|note|reply|update|quote|proposal|reminder|invoice)\s+(?:to|for)\s+" + NAME),
       re.compile(r"(?:^|[.;]\s+)" + NAME + r"\s+(?:emailed|e-mailed|messaged|wrote|asked|called|contacted|sent)\b")]
NOT_A_PERSON = set("x twitter facebook linkedin instagram youtube tiktok threads note slack line whatsapp gmail english japanese python markdown "
                   "monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september october november december".split())
def recipient(request, first_source=""):     # who the text is for, or None
    clean = lambda w: re.sub(r"['’]s$", "", w.lower().rstrip("."))
    for rx in WHO:
        for m in rx.finditer(request):
            name = m.group(1).strip()
            if clean(name.split()[0]) not in NOT_A_PERSON and clean(name.split()[-1]) not in NOT_A_PERSON: return name
    if re.search(r"\b(reply|respond|answer)", request, re.I):                    # a reply goes to the sender of the message
        m = re.search(r"(?im)^from:\s*([^<\n]+?)\s*(?:<|$)", first_source)
        if m and re.fullmatch(TITLE + WORD + r"(?:\s+" + WORD + r"){1,2}", m.group(1).strip()): return m.group(1).strip()
    return None
```
- **Limits.** `Contract` gets `outs` (`_write` passes `list(dict.fromkeys([*written, path, *self._outputs(request)]))`). `is_x` = a name token is `x`, `twitter` or `tweet` and none is `thread` (same test
  for the sibling in the "more room than X" rule). `limit` = the bound characters limit, else 280 for X. Also check: bound word limits; post counts for threads (posts = blocks separated by a blank line);
  LinkedIn (token `linkedin`) at most 3,000 characters; "short" or "brief" in the request with one prose output: at most 200 words (the hint says 150); "one-page" / "one page": at most 450 words. An output
  without a limit of its own, when another output has one, gets the hint "The limit '{words}' applies to {other file} only, not to this text."
- **Who it is for.** `recipient(request, first source)` on prose outputs that are not channel posts: hint "This text is for {name}: address them by name at the start." Check: one word of the name (titles
  excluded) appears in the first 300 characters, else "address it to {name} by name at the start". When the request says email, e-mail or "subject line", one of the first 3 lines must start with
  `Subject:`.
- **`tidy(text, hit_limit)`**, no model, prose only, in this order: drop a first line matching `(?i)^(here(?:'|’)?s|here is|here are|sure[,!.]|certainly[,!.]|below is)\b.*:\s*$`; drop last lines matching
  `(?i)^\W*(note:|\(note\b|\*\*note|\(?\d+ characters?\)?$|character count)`; if `hit_limit` and the text ends in a word character, drop the last word (it may be cut); a line (normalised, longer than 12
  characters) that occurs 3+ times is kept once; more than 8 hashtags: keep each once, 8 at most; if `hit_limit` and the last line has no end punctuation and is not a hashtag line, cut back to the last `.
  ! ? 。` when that keeps at least half. `hit_limit` = `c.gen_tokens >= n`.
- **`tidy_csv`** for `.csv`/`.tsv` outputs: when the request lists columns (`columns a, b, c`) and the first row equals them ignoring case and spaces, write the header exactly as asked; drop identical
  rows; when the request says "one row per", "no duplicates" or "unique", keep the first row for each value (case-insensitive) of a column whose values are at least 80% e-mail addresses. Checks: every row
  has the header's number of fields; when the request says everyone/all/each and an e-mail column exists, every e-mail address in the sources is present. Hint for data files: "Put each value in the column
  that fits its meaning, whatever order the material uses."
- **Token budget** `n`: X post 160; a word limit W: `min(700, int(1.6 * W) + 60)`; other posts (tokens linkedin, facebook, fb, instagram, note, blog) 600; code 900; otherwise `config.WRITE_TOKENS`. Repairs
  use the same `n`.

**Validated without the model** on all 23 development requests: `bind` gives 280 to the X file only (T2a, F4), 4–8 posts to F5, at least 3 posts to T3's thread; `recipient` gives Tanaka Foods, Yamamoto
Design, Dr. Kuroda, Emi Sato, Acme Corp (T5a, a template task that never reaches the writer) and None for the other 18; also None for "our move to Osaka", "a note for Monday's meeting", "an update for Q4".
**Tests:** exactly those cases; a thread of 3/5/9 posts against "4 to 8 posts"; a 200-hashtag loop comes back with 3 tags; "Here is the post:" and "(278 characters)" removed; a cut-off sentence removed;
LinkedIn over 3,000 fails; "short" over 200 words fails; CSV header case fixed, duplicate e-mail row dropped, missing e-mail reported; the X write call uses `n <= 160`.
**Risk: medium–low.** Every new check can cost a repair on a text that passes today; that is why only stated limits, platform limits and confidently found names are checked, and no minimum lengths were
added.

### C5. Engine: 20-minute writing-speed test, bigger window, no stale servers
**Gain:** speed only. Real runs write at 2.45 tok/s; the same model wrote 4.07 tok/s without a draft model in the knee test. Either the 0.6B drafter costs more than it saves here, or the laptop throttles;
the test tells which. **Files:** `atlas/config.py`, `atlas/engine.py::_launch`, new `bench/ab_engine.py`, `bench/*.py` (try/finally).
1. `bench/ab_engine.py`: per configuration start `Engine("ab", config.brain_model(), 8093, args)`, one 8-token warm-up, then 3 fixed prompts at temperature 0 (a 200-token post from
   `bench/daily10/inputs/notes.md`; a 300-token full rewrite of `bench/fresh/inputs/invoice_tools.py`, mostly copied text; a 200-token CSV from `messy_contacts.txt`); record `timings.prompt_per_second`,
   `predicted_per_second`, `predicted_n` and the first 80 characters of each answer (they should be identical). Configurations (base = today's `BRAIN_ARGS` without `-md … -ngld 0 --spec-type
   draft-simple`): A today's; B base; C base + `--spec-type ngram-mod` (drafts by copying from the prompt: should shine on the rewrite and the CSV); D today's with `--spec-type ngram-mod,draft-simple`;
   then A again. Save `bench/ab-engine.json`. Adopt the fastest by total writing time only if it beats A by 10% or more; if the two A runs differ by more than 10% the laptop is throttling: repeat with 60 s
   pauses.
2. `config.py`: when `TOURNAMENT_K <= 1` use `-c 16384 -np 2` (8,192 tokens per slot instead of 4,096, less memory than today); always add `--cache-ram 2048` (the default 8 GB of cached readings can push a
   16 GB laptop into swapping; a first call after idle ran at 0.77 tok/s).
3. `engine._launch`: if `GET /health` already answers on the port before starting, raise `RuntimeError("… an old llama-server is still using port N; close it and try again")`: today the health check
   succeeds against a leftover server (one is left from the F7 console crash), so a run can silently use old settings. Benchmarks wrap their loop in `try/finally: atlas.shutdown()`. Before any run tonight
   confirm that no `llama-server.exe` is left running.

**Tests:** `_launch` raises when a tiny local HTTP server answers `/health` on the port; the argument list for K=1 and K=4. **Risk: low** (settings only).

### C6. In-place fixes are merges, never overwrites
**Gain:** safety: "Keep format_yen as it is" holds by construction; a function the model forgot to copy is not deleted; a file longer than 3,000 characters is no longer cut and written back shorter
(today's `s[:3000]` and the 700-token cap would do that). **Speed:** the model may write only the functions it changes (F2: about a third of the tokens). **Files:** `atlas/codecheck.py::merge_code,
protected`; `ladder.py::_write` when the output already exists and ends in `.py`.
1. The edited file goes into the prompt up to 6,000 characters (12,000 once C5's window is in): `_task_block` gets `whole=path` and does not cut the source that starts with `[file: {path}]`. Hint: "You may
   output only the functions you change, as complete def blocks; everything you leave out stays exactly as it is."
2. `merge_code(old, new, protect)`: parse both with `ast` (if either fails, return `new`: today's behaviour). Top-level names = functions and classes (first decorator line to `end_lineno`) and single-name
   assignments. Bottom-up through `old`, replace the lines of each name that also exists in `new` and is not protected; append names found only in `new` at the end after two blank lines; insert import
   lines `old` lacks after its last import (or after the module docstring); if the result does not parse, return `new`. `protected(request, old)` = top-level names of `old` found within 60 characters after
   `keep`, `leave`, `do not / don't change|touch|modify`, `without changing|touching`. Merge before `contract.check` and before the C2 checks, so the whole file is what gets tested.

**Tests:** one changed function in, other functions identical out; a rewritten protected function is ignored; a new helper and a new import arrive and the file compiles; unparsable output is returned as
is; a 6,000-character file keeps all its functions after a one-function fix. **Risk: low** (falls back to today's behaviour).

## 3. What to measure in the next sweep
| Change | Confirm when | Kill or cut back when |
|---|---|---|
| C1 | "too many steps" = 0; JSON steps on file tasks = 0; at least 70% of brain tasks take the fast path; picks on F4/F6/F7/F11/T9a contain the needed file and T9b picks none; brain average at most 180 s on Daily-10 (was 256) and 330 s on Fresh (was about 500) | a task that passed in the v0.6 run now fails because of a wrong or extra source: rerun it with `ATLAS_FEATURES` minus `fast`; if it passes again, restrict the pick (maxItems 1) before dropping C1 |
| C2 | F1, F3, T8 pass strict; F2 still passes, in under 400 s; the log shows harvested checks > 0 on F1–F3 | a hard check fails on a task whose strict result is a pass (a wrong harvest): remove that pattern. More than one accepted repair turns a strict pass into a fail: make model-written tests report-only |
| C3 | F7 states 7 in both posts; F8 shows 96,000 / 9,600 / 105,600; "numbers not found in the sources" no longer appears on tasks with a sheet; added time at most 100 s | the sheet holds a wrong figure in 2 of 3 figure tasks: keep the table digest and the number allowance, drop the model call |
| C4 | F10 names Dr. Kuroda; no output over a platform or stated limit; no `hit_limit` text saved untrimmed; at most 1 repair per task on average | a new check triggers a repair on a task that passed before and the result gets worse: remove that one check |
| C5 | a configuration beats today's by 10% or more in both rounds; sweep writing speed at least 3.3 tok/s (`sum(gen)/sum(s)` over write calls) | no configuration wins: keep today's flags, still keep items 2 and 3 |
| C6 | F2 writes under 250 tokens per attempt and passes; untouched functions identical (`ast.dump`) | the model's partial output keeps failing to parse: drop the hint, keep the merge |

Also read from `Result.calls` in every sweep: tokens read by the second write of a task (under 150 means the reading was reused), seconds per call kind, and how many calls hit their token cap.

**CPU plan (about 4.5 h), one job at a time.** While Daily-10 v0.6 runs: write C1 and C2 with unit tests only (different files; the `_write` hints are the one shared spot). Then: (1) the C5 test, 20 min;
(2) mini-sweep 1, about 55 min: Daily `T2a,T3,T6,T8,T9a,T9b` and Fresh `F1,F3,F4,F7,F9,F10` (both harnesses take a task list; keep the order, T9b's check reads T9a's file); (3) meanwhile C3 and C4, then
C6; (4) mini-sweep 2, about 35 min: `F2,F4,F7,F8,F10,F12` and `T2a,T2b`; (5) full Daily-10 as the regression gate, then Fresh-B once as the verdict.
**Honest expectation (estimates, not measurements).** Development sets: Daily-10 14–15/15 (v0.6 fixes + C1 + C2); Fresh-12 7–9/12, up from 4 (F1, F3, F7, F10 likely; F4, F11 about even; F8, F12 less than
even). Brain-task time down 35–50%. Fresh-B will score lower than Fresh-12 because nothing here was tuned on it; that gap is the number to report.

## 4. Considered and left out
- **A model call that grades the finished text:** an 8B judging its own text is noisy and costs about 45 s per file; the deterministic checks cover the failures seen.
- **Best-of-K on every write:** measured earlier, no score gain, +47% time. Worth a retry only for code that still fails hard checks after two repairs.
- **More reminders or a higher step limit in the loop:** the reminder is part of 6 rows in the table above.
- **Minimum lengths per channel, "important" file words, special rules for seats, quotes or slugs:** they would fit the two benchmarks, not the owner's work. Every rule kept is stated in terms of the
  request's wording, file names, platform facts or plain arithmetic.
- **Records instead of free CSV text** (schema-forced rows rendered by code): the right long-term fix for F12's column mix-up; not tonight. **Crystals for these tasks:** with C1 the plan is already free;
  saved reading per source file is the next big speed lever and fits C1's fixed prompt start.
