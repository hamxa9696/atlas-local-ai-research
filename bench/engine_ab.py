"""Engine A/B: the tests from the appendix of design/HARDWARE-DESIGN.md (T0-T5) plus the Qwen3-4B test (T6),
run one after the other on a FREE processor, each with a time limit.

    python -I bench/engine_ab.py <label>                     all tests, about 45 minutes
    python -I bench/engine_ab.py <label> --only T4,T6        some tests
    python -I bench/engine_ab.py <label> --dry-run           only show the commands
    python -I bench/engine_ab.py <label> --from T1=bench/gpu-test1.md    read a result measured earlier instead of running T1
    python -I bench/engine_ab.py <label> --stop-stale        first stop leftover engines (ONLY with the owner's OK)

  T0  10 s    who is alive, who listens (leftover engines stop the run unless --stop-stale)
  T1   8 min  llama-bench: 0 / 14 / 20 layers on the AMD card, card help ("op-offload") on and off
  T1b  5 min  the same with 8-bit short-term memory
  T2   4 min  4 against 8 threads on the processor
  T3  15 s    how fast this RAM really moves bytes (uses 2 GB for a moment)
  T4  10 min  real engine, one task each: today's options, the memory diet, the candidate (and the 4B if present)
  T5  10 min  drafting: 3 words per round, 6 words, 6 words without waiting between threads
  T6   3 min  Qwen3-4B on the card and on the processor (needs models/qwen3-4b/Qwen3-4B-Q4_K_M.gguf)

Writes bench/engine_ab-<label>.json (everything measured) and bench/engine_ab-<label>.md (plain-words summary:
each number next to the simulator's prediction and the pass / kill line). Nothing is downloaded.
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from atlas import config, engine                     # noqa: E402
from atlas.engine import Engine                      # noqa: E402

VK = ROOT / "engine" / "vulkan" / "llama-bench.exe"
CPU = ROOT / "engine" / "cpu" / "llama-bench.exe"
PORT = 8090
Q8 = ["-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0"]

# The simulator's predictions (design/HARDWARE-DESIGN.md, written before any of this was measured): words per second.
PRED = {
    "T1": {(0, 0): (20.3, 2.74), (0, 1): (12.2, 3.86), (14, 0): (23.0, 3.61), (14, 1): (16.1, 4.74),
           (20, 0): (23.9, 4.09), (20, 1): (18.0, 5.11)},                 # (layers, card help off?) -> (reads, writes)
    "T2": {4: 3.86, 8: 4.07},
    "T3": 24.0,                                                            # GB/s on the memory lanes
    "T5": {"d_n3": (4.0, 4.1), "d_n6": (4.1, 4.9), "d_n6_poll0": (4.1, 5.7)},   # (new code, edit)
    "T6": {"card": (51.3, 10.2), "cpu": (None, 7.2)},                      # 4B: (reads, writes); reads from set-up E
}
MEASURED_2026_12_05 = {"today": (13.13, 3.87), "candidate": (16.47, 5.18)}   # llama-bench that night (bench/gpu-test*.md)


# ---------------------------------------------------------------- llama-bench
def parse_bench_md(text: str) -> list:
    """Rows of llama-bench's markdown table(s) as dicts. Other lines (engine chatter, PowerShell error
    wrappers) are skipped. 't/s' becomes 'tps' and 'sd'; 'test' becomes 'kind' (pp = reads, tg = writes) and 'n'."""
    rows, head = [], None
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if "test" in cells and "t/s" in cells:
            head = cells
            continue
        if head is None or len(cells) != len(head) or set(cells[0]) <= set("-: "):
            continue
        row = dict(zip(head, cells))
        m = re.match(r"\s*([0-9.]+)(?:\s*\S+\s*([0-9.]+))?", row.get("t/s", ""))
        t = re.match(r"(pp|tg)(\d+)$", row.get("test", ""))
        if not m or not t:
            continue
        row.update(tps=float(m.group(1)), sd=float(m.group(2) or 0), kind=t.group(1), n=int(t.group(2)))
        for long, short in (("n_gpu_layers", "ngl"), ("no_op_offload", "nopo"), ("n_threads", "threads"), ("devices", "dev")):
            if long in row and short not in row:
                row[short] = row[long]
        rows.append(row)
    return rows


def points(rows: list, keys=("ngl", "nopo"), defaults=None) -> dict:
    """{(key values): {'reads': words/s, 'writes': words/s}}. A column the table left out (because it never
    changed) is taken from defaults."""
    out = {}
    for r in rows:
        k = tuple(int(float(r.get(x, (defaults or {}).get(x, 0)))) for x in keys)
        out.setdefault(k, {})["reads" if r["kind"] == "pp" else "writes"] = r["tps"]
    return out


def judge(measured, predicted, tolerance=0.10) -> str:
    if measured is None or predicted is None:
        return "no prediction" if predicted is None else "not measured"
    err = measured / predicted - 1
    word = "as predicted" if abs(err) <= tolerance else "roughly as predicted" if abs(err) <= 2 * tolerance else "NOT as predicted"
    return f"{word} ({err:+.0%})"


def run_bench(exe, args, limit, dry=False):
    cmd = [str(exe)] + [str(a) for a in args] + ["-o", "md"]
    if dry:
        print("  would run: " + " ".join(cmd), flush=True)
        return {"cmd": cmd, "dry": True, "rows": []}
    t0 = time.time()
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=limit)
        out, err, code = r.stdout, r.stderr, r.returncode
    except subprocess.TimeoutExpired as e:
        out, err, code = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or ""), "", "timeout"
    return {"cmd": cmd, "seconds": round(time.time() - t0), "exit": code, "rows": parse_bench_md(out), "stdout": out,
            "card_full": bool(engine.CARD_FULL.search(err or "")), "stderr_tail": (err or "")[-1500:]}


# ---------------------------------------------------------------- the tests
def t0(a, res):
    servers, stale = engine.list_servers(), engine.stale_engines()
    ports = {p: sorted(engine.port_listeners(p) or []) for p in (config.BRAIN_PORT, config.REFLEX_PORT, PORT)}
    out = {"engines_running": servers, "leftover": stale, "listening": ports, "stopped": []}
    if stale and a["stop_stale"] and not a["dry"]:
        out["stopped"] = engine.stop_stale(stale)
        time.sleep(3)
        servers, stale = engine.list_servers(), engine.stale_engines()
        out["engines_running_after"] = servers
    busy = [s["pid"] for s in servers]
    out["blocked"] = bool(busy) and not a["dry"] and not a["ignore_busy"]
    if stale and not a["stop_stale"]:
        out["say"] = ("Leftover engines: " + engine.describe(stale) + ". They were NOT stopped (that needs --stop-stale, "
                      "with the owner's OK).")
    elif busy:
        out["say"] = f"Engines are running (PID {', '.join(map(str, busy))}): an Atlas run is still at work."
    else:
        out["say"] = "No engine is running; the processor and the card are free." + (
            f" Stopped leftovers: {out['stopped']}." if out["stopped"] else "")
    return out


def t1(a, res):
    r = a["bench"](VK, ["-m", a["m8"], "-dev", "Vulkan1", "-t", 4, "-ngl", "0,14,20", "-nopo", "0,1", "-p", 512, "-n", 64, "-r", 1], 1200, "T1")
    pts, lines = points(r["rows"]), []
    for key, (pr, pw) in sorted(PRED["T1"].items()):
        got = pts.get(key, {})
        lines.append(f"{key[0]:>2} layers, card help {'off' if key[1] else 'on '}: reads {got.get('reads', '-')} (model {pr}: "
                     f"{judge(got.get('reads'), pr)}), writes {got.get('writes', '-')} (model {pw}: {judge(got.get('writes'), pw)})")
    w = pts.get((14, 1), {}).get("writes")
    verdict = ("not measured" if w is None else "PASS: 14 layers with card help off writes >= 4.4" if w >= 4.4
               else "DEAD: 14 layers with card help off writes <= 4.0" if w <= 4.0 else "UNCLEAR (between 4.0 and 4.4)")
    r.update(points={f"{k[0]},{k[1]}": v for k, v in pts.items()}, lines=lines, verdict=f"'card help off' idea: {verdict} (wrote {w})")
    return r


def t1b(a, res):
    r = a["bench"](VK, ["-m", a["m8"], "-dev", "Vulkan1", "-t", 4, "-ngl", "14,20", "-nopo", "0,1"] + Q8 + ["-p", 512, "-n", 64, "-r", 1], 900, "T1b")
    pts, base, lines, ok = points(r["rows"]), (res.get("T1") or {}).get("points", {}), [], []
    for key in sorted(pts):
        ref = base.get(f"{key[0]},{key[1]}", {})
        for what in ("reads", "writes"):
            got, was = pts[key].get(what), ref.get(what)
            if got and was:
                ok.append(abs(got / was - 1) <= 0.10)
                lines.append(f"{key[0]} layers, card help {'off' if key[1] else 'on'}, 8-bit memory: {what} {got} against {was} with normal memory ({got / was - 1:+.0%})")
            elif got:
                lines.append(f"{key[0]} layers, card help {'off' if key[1] else 'on'}, 8-bit memory: {what} {got} (run T1 in the same go to compare)")
    r.update(points={f"{k[0]},{k[1]}": v for k, v in pts.items()}, lines=lines,
             verdict="8-bit memory on the card: " + ("not comparable (no T1 result in this run)" if not ok else
                                                      "PASS (every number within 10%)" if all(ok) else "FAIL (a number moved by more than 10%)"))
    return r


def t2(a, res):
    r = a["bench"](CPU, ["-m", a["m8"], "-t", "4,8", "-p", 0, "-n", 96, "-r", 3], 600, "T2")
    pts = points(r["rows"], keys=("threads",))
    w4, w8 = pts.get((4,), {}).get("writes"), pts.get((8,), {}).get("writes")
    lines = [f"{t} threads: writes {w} (model {PRED['T2'][t]}: {judge(w, PRED['T2'][t])})" for t, w in ((4, w4), (8, w8))]
    gain = f"{w8 / w4 - 1:+.0%}" if w4 and w8 else "?"
    r.update(points={str(k[0]): v for k, v in pts.items()}, lines=lines, verdict=f"8 threads against 4: {gain} (model +5%)")
    return r


def t3(a, res):
    cmd = [sys.executable, "-I", str(ROOT / "design" / "hwsim.py"), "--membench"]
    if a["dry"]:
        print("  would run: " + " ".join(cmd), flush=True)
        return {"cmd": cmd, "dry": True}
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=180).stdout
    except subprocess.TimeoutExpired:
        out = ""
    got = {int(n): float(x) for n, x in re.findall(r"(\d+) worker\(s\): ([0-9.]+) GB/s copied", out)}
    lanes = 2 * got[4] if 4 in got else None
    verdict = ("not measured" if lanes is None else
               f"4 workers move at least {lanes:.0f} GB/s on the memory lanes; the engine uses {PRED['T3']:.0f}. " +
               ("The engine leaves memory speed unused: the overlap kernel (action 5) is worth more." if lanes > 1.25 * PRED["T3"]
                else "The engine already uses what this RAM can deliver."))
    return {"cmd": cmd, "copied_gbs": got, "stdout": out, "lines": [f"{n} worker(s): {x} GB/s copied" for n, x in sorted(got.items())], "verdict": verdict}


NEW = ("Write a Python function that parses a CSV file of orders (id, customer, amount, date) "
       "and returns total revenue per customer, sorted descending. Include type hints and a docstring.")


def edit_prompt():
    code = Path(sys.base_prefix, "Lib", "json", "decoder.py").read_text(encoding="utf-8")[:2400]
    return ("Return the following code unchanged except rename the class JSONDecodeError to JsonParseError "
            f"everywhere. Output only the code.\n\n```python\n{code}\n```")


def memory_now(pid):
    """Private GB of one process, and the machine's paging (PowerShell; about 10 s)."""
    ps = (f"(Get-Process -Id {int(pid)}).PrivateMemorySize64; "
          "(Get-Counter '\\Memory\\Pages/sec','\\Memory\\Available MBytes' -SampleInterval 2 -MaxSamples 4).CounterSamples | "
          "ForEach-Object { $_.Path + '=' + $_.CookedValue }")
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=120).stdout
    except Exception:
        return {}
    first = re.search(r"^\s*(\d{6,})\s*$", out, re.M)
    pages = [float(x) for x in re.findall(r"pages/sec=([0-9.eE+-]+)", out, re.I)]
    avail = [float(x) for x in re.findall(r"available mbytes=([0-9.eE+-]+)", out, re.I)]
    return {"private_gb": round(int(first.group(1)) / 2 ** 30, 2) if first else None,
            "pages_per_s": round(sum(pages) / len(pages), 1) if pages else None,
            "available_mb": round(min(avail)) if avail else None}


def serve(name, model, args, a, n=200):
    """Start one real engine with these options, let it write the two standard texts, read its memory, stop it."""
    row = {"name": name, "model": str(model), "args": [str(x) for x in args]}
    if a["dry"]:
        print(f"  would start {name}: llama-server -m {Path(str(model)).name} --port {PORT} " + " ".join(row["args"]), flush=True)
        return {**row, "dry": True}
    e = Engine(f"ab-{name}", model, PORT, args)
    try:
        e.start(timeout=600)
        row.update(load_s=e.load_seconds, launch_note=e.launch_note, args_used=[str(x) for x in e.args])
        for label, user in (("new", NEW), ("edit", edit_prompt())):
            prompt = f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"   # as bench/testC.py
            r = e._post("/completion", {"prompt": prompt, "n_predict": n, "temperature": 0, "cache_prompt": True,
                                        "id_slot": 0}, timeout=900)
            t = r.get("timings", {})
            row[label] = {"read_n": t.get("prompt_n"), "reads": round(t.get("prompt_per_second") or 0, 2),
                          "written_n": t.get("predicted_n"), "writes": round(t.get("predicted_per_second") or 0, 2),
                          "draft_n": t.get("draft_n"), "draft_accepted": t.get("draft_n_accepted")}
        row["memory"] = memory_now(e.proc.pid) if e.proc else {}
        try:
            log = e._log_path().read_text(encoding="utf-8", errors="replace")
            row["draft_mean_len"] = [float(x) for x in re.findall(r"mean len =\s*([0-9.]+)", log)]
            row["slots"] = re.findall(r"n_slots = (\d+), n_ctx_slot = (\d+)", log)[-1:]
        except OSError:
            pass
    except Exception as ex:
        row["error"] = f"{type(ex).__name__}: {ex}"[:400]
    finally:
        e.stop()
        time.sleep(3)
    return row


def speed(row, label, what):
    return (row.get(label) or {}).get(what)


def t4(a, res):
    k1 = {"ATLAS_K": "1"}
    setups = [("today", a["m8"], config.brain_args(set(), k1)), ("diet", a["m8"], config.brain_args({"diet"}, k1)),
              ("candidate", a["m8"], config.brain_args({"candidate"}, k1))]
    if a["m4"]:
        setups.append(("4b-card", a["m4"], config.brain_args({"4b-card"}, k1)))
    rows = [serve(n, m, args, a) for n, m, args in setups]
    by, lines = {r["name"]: r for r in rows}, []
    for r in rows:
        if r.get("dry"):
            continue
        mem = r.get("memory", {})
        lines.append(f"{r['name']}: " + (f"FAILED ({r['error']})" if r.get("error") else
                     f"edit: reads {speed(r, 'edit', 'reads')}, writes {speed(r, 'edit', 'writes')}; new code: writes "
                     f"{speed(r, 'new', 'writes')}; engine memory {mem.get('private_gb')} GB, paging {mem.get('pages_per_s')} pages/s"
                     + (f"; note: {r['launch_note']}" if r.get("launch_note") else "")))
    verdicts = []
    d, t, c = by.get("diet", {}), by.get("today", {}), by.get("candidate", {})
    gb = (d.get("memory") or {}).get("private_gb")
    if gb is not None:
        pages = (d.get("memory") or {}).get("pages_per_s") or 0
        verdicts.append(f"memory diet: engine holds {gb} GB (pass line: about 3-4 GB; today's options: "
                        f"{(t.get('memory') or {}).get('private_gb')} GB right after start, 13.2 GB after an evening), paging {pages} pages/s: "
                        + ("PASS" if gb <= 4.5 and pages < 100 else "FAIL"))
    wt, wc, rt, rc = speed(t, "edit", "writes"), speed(c, "edit", "writes"), speed(t, "edit", "reads"), speed(c, "edit", "reads")
    if wt and wc and rt and rc:
        verdicts.append(f"candidate against today, real engine: reads {rc / rt - 1:+.0%}, writes {wc / wt - 1:+.0%} "
                        f"(llama-bench that night: reads +25%, writes +34%): " + ("PASS" if wc >= 1.15 * wt and rc >= 1.10 * rt else "CHECK"))
    return {"rows": rows, "lines": lines, "verdict": " | ".join(verdicts) or "not measured"}


def t5(a, res):
    base = ["-ngl", "0", "-t", "4", "-c", "8192", "-np", "1", "--no-op-offload", "-md", str(config.REFLEX_MODEL), "-ngld", "0",
            "--spec-type", "draft-simple", "--spec-draft-n-max"]
    setups = [("d_n3", base + ["3"]), ("d_n6", base + ["6"]), ("d_n6_poll0", base + ["6", "--poll", "0", "--spec-draft-poll", "0"])]
    rows, lines = [serve(n, a["m8"], args, a) for n, args in setups], []
    for r in rows:
        if r.get("dry"):
            continue
        pn, pe = PRED["T5"][r["name"]]
        wn, we = speed(r, "new", "writes"), speed(r, "edit", "writes")
        lines.append(f"{r['name']}: " + (f"FAILED ({r['error']})" if r.get("error") else
                     f"new code writes {wn} (model {pn}: {judge(wn, pn)}), edit writes {we} (model {'up to ' if 'poll' in r['name'] else ''}{pe}: "
                     f"{judge(we, pe)}); words per draft round {r.get('draft_mean_len')}"))
    by = {r["name"]: r for r in rows}
    l3, l6 = (by["d_n3"].get("draft_mean_len") or [0])[-1], (by["d_n6"].get("draft_mean_len") or [0])[-1]
    if not l6:
        verdict = "not measured"
    elif l6 <= l3 + 0.3:
        verdict = "longer drafts: VOID (the round length did not change with --spec-draft-n-max 6: it is fixed inside this build)"
    else:
        e3, e6 = speed(by["d_n3"], "edit", "writes") or 0, speed(by["d_n6"], "edit", "writes") or 0
        verdict = f"longer drafts on edits: {e6} against {e3} words/s: " + ("PASS" if e6 > 1.05 * e3 else "no gain")
    return {"rows": rows, "lines": lines, "verdict": verdict}


def t6(a, res):
    if not a["m4"]:
        return {"skipped": True, "lines": [], "verdict": f"skipped: {config.BRAIN_4B} is not there (or not complete) yet"}
    card = a["bench"](VK, ["-m", a["m4"], "-dev", "Vulkan1", "-t", 4, "-ngl", 99, "-nopo", "0,1", "-p", 512, "-n", 64, "-r", 1], 600, "T6")
    q8 = a["bench"](VK, ["-m", a["m4"], "-dev", "Vulkan1", "-t", 4, "-ngl", 99, "-nopo", 1] + Q8 + ["-p", 512, "-n", 64, "-r", 1], 600, "T6-q8")
    cpu = a["bench"](VK, ["-m", a["m4"], "-dev", "Vulkan1", "-t", 4, "-ngl", 0, "-nopo", 1, "-p", 512, "-n", 64, "-r", 1], 600, "T6-cpu")
    pc, pq, pp = points(card["rows"], defaults={"ngl": 99}), points(q8["rows"], defaults={"ngl": 99, "nopo": 1}), points(cpu["rows"], defaults={"ngl": 0, "nopo": 1})
    best8 = ((res.get("T1b") or {}).get("points") or {}).get("20,1") or dict(zip(("reads", "writes"), MEASURED_2026_12_05["candidate"]))
    lines, best = [], None
    for name, pts, key, pred in (("4B all on the card, card help on", pc, (99, 0), PRED["T6"]["card"]), ("4B all on the card, card help off", pc, (99, 1), PRED["T6"]["card"]),
                                 ("4B all on the card, 8-bit memory", pq, (99, 1), PRED["T6"]["card"]), ("4B on the processor", pp, (0, 1), PRED["T6"]["cpu"])):
        got = pts.get(key, {})
        if got.get("writes") and "card" in name and (best is None or got["writes"] > best["writes"]):
            best = got
        lines.append(f"{name}: reads {got.get('reads', '-')} (model {pred[0]}: {judge(got.get('reads'), pred[0], 0.2)}), "
                     f"writes {got.get('writes', '-')} (model {pred[1]}: {judge(got.get('writes'), pred[1], 0.2)})")
    full = any(x.get("card_full") for x in (card, q8))
    if best and best8.get("writes"):
        verdict = (f"4B on the card against the best 8B set-up ({best8.get('reads')} / {best8.get('writes')}): reads "
                   f"{best['reads'] / best8['reads']:.1f}x, writes {best['writes'] / best8['writes']:.1f}x. Speed only: its answers "
                   "must still pass Daily-10 and Fresh before it may replace the 8B.")
    else:
        verdict = "not measured" + (" (the card ran out of memory)" if full else "")
    return {"card": card, "q8": q8, "cpu": cpu, "lines": lines, "verdict": verdict}


TESTS = [("T0", t0, "who is alive"), ("T1", t1, "layers on the card"), ("T1b", t1b, "8-bit memory on the card"),
         ("T2", t2, "threads"), ("T3", t3, "RAM speed"), ("T4", t4, "real engine: today / diet / candidate"),
         ("T5", t5, "drafting"), ("T6", t6, "Qwen3-4B")]


def summary(label, res) -> str:
    out = [f"# Engine A/B '{label}' ({time.strftime('%Y-%m-%d %H:%M')})", "",
           "Numbers are words (tokens) per second. 'model' = the simulator's prediction in design/HARDWARE-DESIGN.md.", ""]
    for name, _, title in TESTS:
        r = res.get(name)
        if not r:
            continue
        out.append(f"## {name}: {title}")
        if r.get("say"):
            out.append(r["say"])
        out += [f"- {x}" for x in r.get("lines", [])]
        if r.get("verdict"):
            out.append(f"**{r['verdict']}**")
        out.append("")
    return "\n".join(out)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    flags = {x for x in argv if x.startswith("--") and "=" not in x and x not in ("--only", "--from")}
    only, given, label, i = None, {}, None, 0
    while i < len(argv):
        x = argv[i]
        if x == "--only":
            only, i = {t.strip().upper() for t in argv[i + 1].split(",")}, i + 1
        elif x == "--from":
            k, _, v = argv[i + 1].partition("=")
            given[k.strip().upper()], i = Path(v), i + 1
        elif not x.startswith("--") and label is None:
            label = x
        i += 1
    label = label or time.strftime("run-%m%d-%H%M")
    only = {t.replace("T1B", "T1b") for t in only} if only else None
    dry = "--dry-run" in flags
    four = config.BRAIN_4B if config.BRAIN_4B.is_file() and config.BRAIN_4B.stat().st_size > 2_300_000_000 else None
    out_json, out_md = ROOT / "bench" / f"engine_ab-{label}.json", ROOT / "bench" / f"engine_ab-{label}.md"

    def bench(exe, args, limit, tag):
        if tag.upper() in given:                           # a result measured earlier: read it, do not run
            src = given[tag.upper()]
            text = src.read_text(encoding="utf-8-sig", errors="replace")
            return {"from_file": str(src), "rows": parse_bench_md(text), "card_full": bool(engine.CARD_FULL.search(text))}
        return run_bench(exe, args, limit, dry)

    a = {"dry": dry, "stop_stale": "--stop-stale" in flags, "ignore_busy": "--ignore-busy" in flags, "bench": bench,
         "m8": str(config.brain_model(set(), {})) if not dry else "<qwen3-8b.gguf>", "m4": str(four) if four else None}
    if dry and not a["m4"]:
        a["m4"] = str(config.BRAIN_4B)
    res = {"label": label, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "build": "llama.cpp b12977"}
    for name, fn, title in TESTS:
        if only and name not in only and name != "T0":
            continue
        print(f"\n=== {name}: {title} ===", flush=True)
        t = time.time()
        try:
            res[name] = fn(a, res)
        except Exception as ex:                              # one broken test must not lose the others
            res[name] = {"error": f"{type(ex).__name__}: {ex}", "lines": [], "verdict": f"test crashed: {type(ex).__name__}: {ex}"}
        res[name]["took_s"] = round(time.time() - t)
        for line in ([res[name].get("say")] if res[name].get("say") else []) + res[name].get("lines", []) + [res[name].get("verdict") or ""]:
            print("  " + line, flush=True)
        if not dry:
            out_json.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        if name == "T0" and res[name].get("blocked"):
            print("\nStopped here: measurements next to a running engine would be wrong. Free the machine first "
                  "(--stop-stale with the owner's OK), or pass --ignore-busy.", flush=True)
            break
    text = summary(label, res)
    if not dry:
        out_md.write_text(text, encoding="utf-8")
        print(f"\nwrote {out_json}\nwrote {out_md}")
    else:
        print("\n" + text)
    return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
