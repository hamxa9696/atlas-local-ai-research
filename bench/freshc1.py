"""Atlas-Fresh-C1: a third HELD-OUT benchmark (12 sealed tasks, written by an independent author).
Run:  python -I bench/freshc1.py <label> [C1-01,C1-04,...]      e.g. python -I bench/freshc1.py v0.7
Same CLI and output format as bench/freshb.py. Writes bench/freshc1-<label>.log and bench/freshc1-<label>.json.
Each run starts with NO saved skills. Shell is always refused, the browser is a dry run.
The loose check (confirm) only asks "does the output file exist and is it non-empty / changed?".
The real score is the HIDDEN strict check in bench/freshc1_checks.py. Every row also carries n_checks / n_passed
so partial progress is visible (a task passes only when ALL its checks pass).
Mix: 4 coding (C1-01..C1-04), 4 content (C1-05..C1-08), 4 sales (C1-09..C1-12).
"""
import json
import shutil
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Japanese / German text in logs must not crash a cp1252 console
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from atlas import config
from atlas.crystals import CrystalStore
from atlas.ladder import Atlas
from atlas.memory import Memory
from atlas.tools import Tools
import freshc1_checks

LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
ONLY = (set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set(__import__("os").environ["ATLAS_ONLY"].split(","))
        if __import__("os").environ.get("ATLAS_ONLY") else None)   # optional task subset: argv[2] or ATLAS_ONLY=ID1,ID2
WS = ROOT / "workspace" / "freshc1" / LABEL
DATA = config.DATA / "freshc1" / LABEL
INPUTS = ROOT / "bench" / "freshc1" / "inputs"
WS.mkdir(parents=True, exist_ok=True)
for f in INPUTS.iterdir():
    if f.is_file():
        shutil.copy(f, WS / f.name)


class _Tee:
    """Everything printed also goes to bench/freshc1-<label>.log (same text the console shows)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


_log = open(ROOT / "bench" / f"freshc1-{LABEL}.log", "w", encoding="utf-8")
sys.stdout = _Tee(sys.stdout, _log)

TASKS = [
    # (id, category, request)   -- written the way a busy owner types
    ("C1-01", "coding", "need a function that tells a client their local time from my UTC call time. local_time(utc_text, city) in code/tz.py, my time zone notes have the rules"),
    ("C1-02", "coding", "invoice.py gives wrong totals, cents are off and yen shows decimals. fix it in place pls, the docstring at the top says what it should do. keep the function names"),
    ("C1-03", "coding", "can you write parse_duration(text) and format_minutes(minutes) in code/durations.py? it's for my freelancers' timesheets, see my timesheet notes for the formats"),
    ("C1-04", "coding", "write clean_contacts(csv_text) in code/cleaner.py - the cleaner for messy CRM exports. my import notes explain the rules"),
    ("C1-05", "content", "the owner's CRM 3.4 is out, write me a LinkedIn post for it, under 1,100 characters. It's for my German followers so give the price in euros. Save as out/c05_linkedin.md"),
    ("C1-06", "content", "Halden & Roe interview went well (halden_interview_notes.md). Write their story for the December newsletter, subject line first, 120-180 words. out/c06_newsletter.md"),
    ("C1-07", "content", "blog post on when to follow up after a demo. use followup_stats.csv for the numbers. need the intro paragraph (90-130 words) in out/c07_blog_intro.md and a tweet in out/c07_x.md, max 250 chars, the link gets added later"),
    ("C1-08", "content", "Brauer Logistik said yes to a public story, my notes are in notes_brauer.md. German LinkedIn post, max 900 chars, save to out/c08_post_de.md"),
    ("C1-09", "sales", "Dana at Brightwater Coffee (email_brightwater.txt) has a bunch of questions, reply to all of them please. out/c09_reply.md"),
    ("C1-10", "sales", "Fenwick Architects want a proper quote (email_fenwick.txt). In pounds, dated 7 Dec 2026, show the discount and VAT. out/c10_quote.md"),
    ("C1-11", "sales", "Mizuno Trading went quiet after their demo. follow-up email, my usual style, save to out/c11_followup.md"),
    ("C1-12", "sales", "Krüger Elektro came back with objections (email_kruger.txt). Reply to each one honestly, no discounts. out/c12_reply.md"),
]
if ONLY:
    TASKS = [t for t in TASKS if t[0] in ONLY]
if __import__("os").environ.get("ATLAS_FIRST"):                 # ATLAS_FIRST=2: only the first 2 tasks (bench/trial2.sh)
    TASKS = TASKS[:int(__import__("os").environ["ATLAS_FIRST"])]
CURRENT = {"id": None}


def loose():
    return freshc1_checks.loose(CURRENT["id"], WS) if CURRENT["id"] else False


tools = Tools(WS, ask=lambda q: q.startswith(("Overwrite", "Run ")), open_browser=False)
atlas = Atlas(tools=tools, confirm=lambda q: bool(loose()),
              store=CrystalStore(DATA / "crystals"), memory=Memory(DATA / "tasks.db"))
t0 = time.time()
atlas.warm_up(wait=True)
warm = {"seconds": round(time.time() - t0, 1), "reflex": atlas.reflex.restore_note, "brain": atlas.brain.restore_note}
print("WARM-UP", json.dumps(warm), flush=True)

out = ROOT / "bench" / f"freshc1-{LABEL}.json"
rows = []


def summary():
    return {"label": LABEL, "date": time.strftime("%Y-%m-%d %H:%M"), "warm_up": warm,
            "tasks_run": len(TASKS), "checks_passed": sum(1 for r in rows if r.get("check")),
            "strict_passed": sum(1 for r in rows if r.get("strict")),
            "n_checks": sum(r.get("n_checks", 0) for r in rows), "n_passed": sum(r.get("n_passed", 0) for r in rows),
            "tournament_k": config.TOURNAMENT_K, "features": sorted(getattr(config, "FEATURES", [])),
            "stats": atlas.memory.stats(), "skills": len(atlas.store.items), "rows": rows}


for tid, cat, req in TASKS:
    CURRENT["id"] = tid
    try:
        r = atlas.handle(req)
        row = {"id": tid, "category": cat, "gate": r.gate, "ok": r.ok, "check": bool(loose()), "seconds": r.seconds, "calls": getattr(r, "calls", None),
               "ai_read": r.prompt_tokens, "ai_wrote": r.gen_tokens, "mWh_est": round(r.energy_wh * 1000, 2),
               "skill": r.crystal, "notes": r.notes, "answer": r.answer[:200], "steps": r.steps}
    except Exception as e:
        row = {"id": tid, "category": cat, "gate": "error", "ok": False, "check": False, "error": repr(e)}
    try:
        sc = freshc1_checks.score(tid, WS)
    except Exception as e:      # a crashing checker must never hide a result
        sc = {"pass": False, "n_checks": 1, "n_passed": 0, "why": [f"checker crashed: {e!r}"]}
    row["strict"], row["strict_why"] = sc["pass"], sc["why"]
    row["n_checks"], row["n_passed"] = sc["n_checks"], sc["n_passed"]
    rows.append(row)
    print("TASK", json.dumps(row, ensure_ascii=False), flush=True)
    out.write_text(json.dumps(summary(), indent=2, ensure_ascii=False), encoding="utf-8")   # partial save

res = summary()
out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print("SUMMARY", json.dumps({k: res[k] for k in ("tasks_run", "checks_passed", "strict_passed", "n_checks", "n_passed", "tournament_k", "stats", "skills")}), flush=True)
atlas.shutdown()
print("DONE")
