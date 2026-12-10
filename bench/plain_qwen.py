"""Experiment 1a, the baseline arm: PLAIN Qwen (no Atlas pipeline) on the same tasks, files and strict checkers.

Run:  python -I bench/plain_qwen.py <set> <label> [ID1,ID2,...]
      set = fresh | freshb | freshc1 | freshc2 | freshc3 | daily10      (ATLAS_ONLY / ATLAS_FIRST filters work as in the harnesses)
      e.g. python -I bench/plain_qwen.py freshc1 1a-plain

What it does, per task: ONE prompt in Qwen chat format (thinking off) = every input file of the set in full + the request +
a fixed output-format instruction. No tools, no Atlas features, no checks, no repairs, no retries. Exactly one call, plus at
most one plain continuation when the reply was cut off by the token limit and is not looping (the idea of Atlas._go_on).
The reply is parsed into files (=== FILE: path === ... === END FILE ===) and an answer (=== ANSWER ===), the files are written
into the task workspace (workspace/<set>/<label>, paths confined to it) and the SAME strict checker the Atlas harness uses
scores them. Output: bench/<set>-<label>.json and .log in the Atlas row format, so bench/score_freshc.py compares labels directly.

How the tasks are loaded (no harness is imported: importing one starts engines and runs the whole exam): the harness file is
parsed with `ast`, the module-level `TASKS = [...]` list is found and, for every tuple, its first three elements
(id, category, request) are read with ast.literal_eval. daily10 holds lambdas as 4th element: they are never evaluated.
The checker modules (<set>_checks.py, strict_checks.py for daily10) are imported as they are: they have no side effects.

Design notes (deliberate, so that the comparison is fair to plain Qwen):
 * "every input file" = every file of the set's inputs folder (the pristine copy under bench/<set>/inputs, so the result does not
   depend on task order); Atlas has to find the right files itself, plain Qwen is simply given all of them.
 * files come FIRST in the prompt and the request last: the files are the same for every task of a set, so the server's prompt
   cache re-reads only the request (this changes speed, never content).
 * one slot with a larger window (PLAIN_CTX, default 8192). When the prompt does not fit with PLAIN_TOKENS (default 2048)
   of room for the answer, every file is cut from its end by the same share (steps of 5 %), the row says "truncated": true.
 * same model/profile as the Atlas exams (ATLAS_ENGINE_PROFILE, e.g. 4b-card,kv8,diet) and same sampling (ATLAS_SAMPLING).
 * daily10 tasks T4a/T4b/T10a/T10b (clipboard, browser tabs) have no file checker (the Atlas harness judges them from the run
   itself): plain Qwen has no tools, so they are scored strict=False with a stated reason.
"""
import ast
import importlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH = ROOT / "bench"
for _p in (str(ROOT), str(BENCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas import config                                   # noqa: E402
from atlas.engine import CTX_MARGIN, ContextOverflow, Engine, chat_prompt  # noqa: E402
from atlas.ladder import runaway                           # noqa: E402

SETS = {"fresh": "fresh_checks", "freshb": "freshb_checks", "freshc1": "freshc1_checks", "freshc2": "freshc2_checks",
        "freshc3": "freshc3_checks", "daily10": "strict_checks"}
SCORE_STRICT = {"freshc1", "freshc3"}       # these harnesses take pass/fail from checks.score(); the others from FILE_TASKS
NO_TOOLS_WHY = "no file checker for this task (it is judged from clipboard / opened tabs); plain Qwen has no tools"

SYSTEM = "You are a helpful assistant. Do the task you are given, using only the files provided."
FORMAT = """Reply in exactly this format and write nothing outside it.
For every file you create or change, give the COMPLETE new content of the file (never a diff or a fragment), with a path relative to the working folder:
=== FILE: <relative path> ===
<complete file content>
=== END FILE ===
If the task asks for a text answer (instead of, or as well as, a file), write that after a line
=== ANSWER ===
and then the answer text."""

GRID = [round(1 - 0.05 * i, 2) for i in range(0, 20)] + [0.0]       # kept share of each file: 1.0, 0.95, ... 0.05, 0.0
CUT_MARK = "\n[... the rest of this file was cut to fit the window ...]"


# ------------------------------------------------------------------ tasks and inputs
def load_tasks(set_name: str, bench: Path = BENCH) -> list:
    """[(id, category, request)] from the harness source, without importing or running it."""
    tree = ast.parse((bench / f"{set_name}.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "TASKS" for t in node.targets) \
                and isinstance(node.value, ast.List):
            return [tuple(ast.literal_eval(e) for e in elt.elts[:3]) for elt in node.value.elts]
    raise RuntimeError(f"no module-level TASKS list found in {set_name}.py")


def read_inputs(folder: Path) -> list:
    """[(name, text)] of every file directly inside the inputs folder, sorted by name."""
    out = []
    for f in sorted(Path(folder).iterdir(), key=lambda p: p.name):
        if f.is_file():
            out.append((f.name, f.read_text(encoding="utf-8", errors="replace")))
    return out


def select_tasks(tasks, only=None, first=None):
    if only:
        tasks = [t for t in tasks if t[0] in only]
    if first:
        tasks = tasks[:int(first)]
    return tasks


# ------------------------------------------------------------------ the prompt
def render_files(files, frac: float = 1.0) -> str:
    parts = []
    for name, text in files:
        shown = text if frac >= 1 else text[:int(len(text) * frac)] + CUT_MARK
        parts.append(f"----- file: {name} -----\n{shown}\n----- end of file: {name} -----")
    return "\n\n".join(parts)


def build_prompt(files, request: str, frac: float = 1.0) -> str:
    user = (f"Here are the files in my working folder:\n\n{render_files(files, frac)}\n\n"
            f"My request:\n{request}\n\n{FORMAT}")
    return chat_prompt(SYSTEM, [("user", user)])


def fit_prompt(engine, files, request: str, n_predict: int):
    """-> (prompt, frac, note). Every file is cut by the same share, from its end, until prompt + answer fit the slot's window.
    Raises ContextOverflow when even the request and the format instruction alone do not fit."""
    full = build_prompt(files, request, 1.0)
    ctx = engine.slot_ctx() if hasattr(engine, "slot_ctx") else None
    if not ctx:
        return full, 1.0, ""
    avail = ctx - CTX_MARGIN - n_predict
    p_full = engine.count_tokens(full)
    if p_full <= avail:
        return full, 1.0, ""
    p_none = engine.count_tokens(build_prompt(files, request, 0.0))
    if p_none > avail:
        raise ContextOverflow(p_none, n_predict, ctx)
    est = (avail - p_none) / max(1, p_full - p_none) * 0.97
    for frac in [g for g in GRID if g <= est] + [0.0]:
        prompt = build_prompt(files, request, frac)
        if frac == 0.0 or engine.count_tokens(prompt) <= avail:
            note = (f"input files cut to {int(round(frac * 100))}% of their length (from the end) to fit the {ctx}-token window "
                    f"({p_full} tokens needed, {avail} available)")
            return prompt, frac, note
    return full, 1.0, ""     # unreachable


# ------------------------------------------------------------------ parsing the reply
FILE_RE = re.compile(r"^\s*=+\s*FILE:\s*(.+?)\s*=*\s*$", re.I)
END_RE = re.compile(r"^\s*=+\s*END FILE\s*=*\s*$", re.I)
ANS_RE = re.compile(r"^\s*=+\s*ANSWER\s*=*\s*$", re.I)
FENCE_RE = re.compile(r"^\s*(```|~~~)")
WRAP_LANGS = {"", "markdown", "md", "text", "txt", "plain", "plaintext"}


def strip_wrapper_fence(text: str) -> str:
    """Remove ONE fence pair that wraps the whole block (```python ... ```). Fences inside the content stay. With extra
    fences inside, only a markdown/text wrapper is removed (a file that merely starts and ends with a code block is kept)."""
    lines = text.split("\n")
    nz = [i for i, l in enumerate(lines) if l.strip()]
    if len(nz) < 2:
        return text
    a, b = nz[0], nz[-1]
    if not FENCE_RE.match(lines[a]) or lines[b].strip() not in ("```", "~~~"):
        return text
    n_fences = sum(1 for l in lines if FENCE_RE.match(l))
    lang = lines[a].strip().lstrip("`~").strip().lower()
    if n_fences == 2 or lang in {"markdown", "md", "text", "txt"}:
        return "\n".join(lines[:a] + lines[a + 1:b] + lines[b + 1:])
    return text


def parse_reply(reply: str):
    """-> (files, answer, notes). files = {path: content} in order of first appearance, a repeated path: the LAST block wins.
    A block without END FILE ends at the next FILE/ANSWER line or at the end of the reply. No marker at all: the whole reply
    is the answer. Text before the first marker is ignored."""
    files, notes = {}, []
    mode, path, buf, answer = None, None, [], []

    def close(clean_end):
        nonlocal mode, path, buf
        if mode == "file":
            body = strip_wrapper_fence("\n".join(buf)).strip("\n")
            if path in files:
                notes.append(f"{path}: written twice, the last block was used")
                del files[path]
            files[path] = body + "\n" if body else ""
            if not clean_end:
                notes.append(f"{path}: block had no END FILE line")
        mode, path, buf = None, None, []

    seen_marker = False
    for line in reply.split("\n"):
        m = FILE_RE.match(line)
        if m and not END_RE.match(line):
            close(False)
            seen_marker = True
            mode, path = "file", m.group(1).strip().strip("`'\"").strip()
            continue
        if END_RE.match(line):
            if mode == "file":
                close(True)
            seen_marker = True
            continue
        if ANS_RE.match(line):
            close(False)
            seen_marker = True
            mode = "answer"
            continue
        if mode == "file":
            buf.append(line)
        elif mode == "answer":
            answer.append(line)
    close(False)
    if not seen_marker:
        return {}, reply.strip(), ["no === FILE / ANSWER markers in the reply: whole reply kept as the answer"]
    return files, "\n".join(answer).strip(), notes


def safe_path(ws: Path, rel: str):
    """The file path inside the workspace, or None (absolute, drive letter, '..', empty, NUL, outside after resolving)."""
    if not rel or "\x00" in rel:
        return None
    r = rel.replace("\\", "/").strip()
    while r.startswith("./"):
        r = r[2:]
    if not r or r.startswith("/") or re.match(r"^[A-Za-z]:", r) or r.endswith("/"):
        return None
    if any(part in ("..", "") for part in r.split("/")):
        return None
    target = (Path(ws) / r)
    try:
        target.resolve().relative_to(Path(ws).resolve())
    except ValueError:
        return None
    return target


def write_files(ws: Path, files: dict):
    """Write the parsed files. -> (written paths, notes about rejected paths)."""
    written, notes = [], []
    for rel, text in files.items():
        t = safe_path(ws, rel)
        if t is None:
            notes.append(f"rejected unsafe path {rel!r}")
            continue
        try:
            t.parent.mkdir(parents=True, exist_ok=True)
            t.write_text(text, encoding="utf-8", newline="\n")
            written.append(rel)
        except OSError as e:
            notes.append(f"could not write {rel!r}: {e}")
    return written, notes


# ------------------------------------------------------------------ one model call (+ at most one continuation)
def ask(engine, prompt: str, n_predict: int):
    """-> (text, prompt_tokens, gen_tokens, calls, notes). The continuation only happens when the first reply was stopped by
    the limit (not by the model), is not a loop and the window was not what cut it; then it carries on from where it stopped."""
    c = engine.complete(prompt, n_predict)
    text, read, wrote, calls, notes = c.text, c.prompt_tokens, c.gen_tokens, 1, []
    if c.hit(n_predict):
        if runaway(c.text):
            notes.append("reply hit the token limit inside a loop: not continued")
        elif c.truncated:
            notes.append("reply cut by the window: not continued")
        else:
            try:
                more = engine.complete(prompt + c.text, n_predict)
            except Exception as e:
                notes.append(f"continuation skipped ({type(e).__name__}: {str(e)[:80]})")
            else:
                text += more.text
                read += more.prompt_tokens
                wrote += more.gen_tokens
                calls = 2
                notes.append(f"cut off at the token limit, continued once ({more.gen_tokens} more tokens)")
    return text, read, wrote, calls, notes


# ------------------------------------------------------------------ scoring (the same checker the Atlas harness runs)
def score_task(set_name: str, mod, tid: str, ws: Path) -> dict:
    """-> {"strict", "why", and, where the harness has them, "n_checks"/"n_passed"}."""
    file_tasks = getattr(mod, "FILE_TASKS", {})
    out = {}
    try:
        if set_name in SCORE_STRICT:
            sc = mod.score(tid, ws)
            out.update(strict=bool(sc["pass"]), why=list(sc["why"]), n_checks=sc["n_checks"], n_passed=sc["n_passed"])
            return out
        if tid in file_tasks:
            why = file_tasks[tid](ws)
            out.update(strict=not why, why=list(why))
        else:
            out.update(strict=False, why=[NO_TOOLS_WHY])
    except Exception as e:      # a crashing checker must never hide a result
        return {"strict": False, "why": [f"checker crashed: {e!r}"], **({"n_checks": 1, "n_passed": 0} if set_name in SCORE_STRICT else {})}
    if hasattr(mod, "score") and tid in file_tasks:        # freshc2 also records the partial counts
        try:
            sc = mod.score(tid, ws)
            out["n_checks"], out["n_passed"] = sc["n_checks"], sc["n_passed"]
        except Exception:
            out["n_checks"], out["n_passed"] = 0, 0
    return out


def run_task(engine, set_name, mod, ws, files, tid, cat, request, n_predict):
    """One task, start to finish. -> the result row (same keys as the Atlas harnesses write)."""
    t0 = time.time()
    notes, truncated, frac = [], False, 1.0
    try:
        prompt, frac, note = fit_prompt(engine, files, request, n_predict)
        if note:
            truncated = True
            notes.append(note)
        text, read, wrote, calls, more = ask(engine, prompt, n_predict)
        notes += more
        parsed, answer, pnotes = parse_reply(text)
        written, wnotes = write_files(ws, parsed)
        notes += pnotes + wnotes
        secs = round(time.time() - t0, 2)
        row = {"id": tid, "category": cat, "gate": "plain", "ok": True, "check": None, "verified": None, "not_verified": [],
               "seconds": secs, "calls": calls, "ai_read": read, "ai_wrote": wrote,
               "mWh_est": round(config.WATTS["brain"] * secs / 3600 * 1000, 2), "skill": None, "notes": notes,
               "answer": answer[:200], "steps": [], "files_written": written, "truncated": truncated,
               "kept_share": frac, "reply_chars": len(text)}
    except Exception as e:
        row = {"id": tid, "category": cat, "gate": "error", "ok": False, "check": False, "verified": None, "not_verified": [],
               "seconds": round(time.time() - t0, 2), "calls": 0, "ai_read": 0, "ai_wrote": 0, "notes": notes, "answer": "",
               "steps": [], "truncated": truncated, "error": repr(e)}
    sc = score_task(set_name, mod, tid, ws)
    row["strict"], row["strict_why"] = sc["strict"], sc["why"]
    if "n_checks" in sc:
        row["n_checks"], row["n_passed"] = sc["n_checks"], sc["n_passed"]
    if row.get("check") is None:                           # the loose "file exists" check, where the module has one
        try:
            row["check"] = bool(mod.loose(tid, ws)) if hasattr(mod, "loose") else bool(sc["strict"])
        except Exception:
            row["check"] = bool(sc["strict"])
    return row


def summary(label, rows, n_tasks, warm, extra):
    return {"label": label, "date": time.strftime("%Y-%m-%d %H:%M"), "warm_up": warm, "tasks_run": n_tasks,
            "checks_passed": sum(1 for r in rows if r.get("check")), "strict_passed": sum(1 for r in rows if r.get("strict")),
            "n_checks": sum(r.get("n_checks", 0) for r in rows), "n_passed": sum(r.get("n_passed", 0) for r in rows),
            "tournament_k": 1, "features": [], "stats": {}, "skills": 0, **extra, "rows": rows}


# ------------------------------------------------------------------ engine
def _resize(args, ctx: int, ngl):
    new = config.EngineArgs(list(args))
    for flag, val in (("-c", str(ctx)), ("-np", "1")):
        if flag in new:
            new[new.index(flag) + 1] = val
    if ngl is not None and "-ngl" in new:
        new[new.index("-ngl") + 1] = str(ngl)
    new.fallbacks = [_resize(f, ctx, ngl) for f in getattr(args, "fallbacks", ())]
    return new


def plain_engine_args(ctx: int, env=None):
    """The brain's launch options of the current profile (config.brain_args), with ONE slot of `ctx` tokens. On the card the
    number of layers is re-derived for the larger window unless ATLAS_BRAIN_NGL is set."""
    env = os.environ if env is None else env
    args = config.brain_args(env=env)
    prof = config.engine_profile(env)
    ngl = None
    if config.brain_on_card(env=env) and not env.get("ATLAS_BRAIN_NGL"):
        ngl = config.card_layers("4b" if "4b-card" in prof else "8b", ctx, 8 if "kv8" in prof else 16)
    return _resize(args, ctx, ngl)


def build_engine(ctx: int):
    return Engine("brain", config.brain_model(), config.BRAIN_PORT, plain_engine_args(ctx))


# ------------------------------------------------------------------ main
class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def main(argv=None, engine=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) < 2 or argv[0] not in SETS:
        sys.exit(f"usage: python -I bench/plain_qwen.py <{'|'.join(SETS)}> <label> [ID1,ID2,...]")
    set_name, label = argv[0], argv[1]
    only = (set(argv[2].split(",")) if len(argv) > 2 else set(os.environ["ATLAS_ONLY"].split(",")) if os.environ.get("ATLAS_ONLY") else None)
    n_predict = int(os.environ.get("PLAIN_TOKENS", "2048"))
    ctx = int(os.environ.get("PLAIN_CTX", "8192"))
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    tasks = select_tasks(load_tasks(set_name), only, os.environ.get("ATLAS_FIRST"))
    mod = importlib.import_module(SETS[set_name])
    inputs = BENCH / set_name / "inputs"
    ws = ROOT / "workspace" / set_name / label
    ws.mkdir(parents=True, exist_ok=True)
    for f in inputs.iterdir():
        if f.is_file():
            shutil.copy(f, ws / f.name)
    files = read_inputs(inputs)
    log = open(BENCH / f"{set_name}-{label}.log", "w", encoding="utf-8")
    sys.stdout = _Tee(sys.stdout, log)
    own = engine is None
    engine = engine or build_engine(ctx)
    out = BENCH / f"{set_name}-{label}.json"
    rows = []
    try:
        t0 = time.time()
        engine.start()
        warm = {"seconds": round(time.time() - t0, 1), "engine": " ".join(map(str, engine.args))}
        extra = {"plain": True, "fingerprint": engine.fingerprint() if hasattr(engine, "fingerprint") else "",
                 "sampling": config.SAMPLING, "n_predict": n_predict, "ctx": ctx, "profile": sorted(config.engine_profile())}
        print("WARM-UP", json.dumps(warm), flush=True)
        for tid, cat, req in tasks:
            row = run_task(engine, set_name, mod, ws, files, tid, cat, req, n_predict)
            rows.append(row)
            print("TASK", json.dumps(row, ensure_ascii=False), flush=True)
            out.write_text(json.dumps(summary(label, rows, len(tasks), warm, extra), indent=2, ensure_ascii=False), encoding="utf-8")
        res = summary(label, rows, len(tasks), warm, extra)
        out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print("SUMMARY", json.dumps({k: res[k] for k in ("tasks_run", "checks_passed", "strict_passed", "n_checks", "n_passed")}), flush=True)
    finally:
        if own:
            engine.stop()
    print("DONE")
    return res


if __name__ == "__main__":
    main()
