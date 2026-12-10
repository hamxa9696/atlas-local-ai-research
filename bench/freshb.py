"""Atlas-Fresh-B: a second HELD-OUT benchmark (12 tasks Atlas was never tuned on).
Run:  python -I bench/freshb.py <label> [B1,B4,...]      e.g. python -I bench/freshb.py v0.6
Same CLI and output format as bench/fresh.py. Writes bench/freshb-<label>.log and bench/freshb-<label>.json.
Each run starts with NO saved skills. Shell is always refused, the browser is a dry run.
The loose check (confirm) only asks "does the output file exist and is it non-empty / changed?".
The real score is the HIDDEN strict check in bench/freshb_checks.py (see its docstring).
Mix: 4 coding (B1-B4), 5 content/sales writing (B5-B9), 2 file/data (B10-B11), 1 multi-step (B12).
"""
import json
import shutil
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Japanese text in logs must not crash a cp1252 console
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
import freshb_checks

LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
ONLY = (set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set(__import__("os").environ["ATLAS_ONLY"].split(","))
        if __import__("os").environ.get("ATLAS_ONLY") else None)   # optional task subset: argv[2] or ATLAS_ONLY=ID1,ID2
WS = ROOT / "workspace" / "freshb" / LABEL
DATA = config.DATA / "freshb" / LABEL
INPUTS = ROOT / "bench" / "freshb" / "inputs"
WS.mkdir(parents=True, exist_ok=True)
for f in INPUTS.iterdir():
    if f.is_file():
        shutil.copy(f, WS / f.name)


class _Tee:
    """Everything printed also goes to bench/freshb-<label>.log (same text the console shows)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


_log = open(ROOT / "bench" / f"freshb-{LABEL}.log", "w", encoding="utf-8")
sys.stdout = _Tee(sys.stdout, _log)

TASKS = [
    # (id, category, request)   -- written the way a busy, non-technical owner types
    ("B1", "coding", "the owner's CRM's CSV import needs a name cleaner. Please write normalize_name(text) in code/names.py following import_name_rules.md."),
    ("B2", "coding", "followup_dates.py gives me wrong follow-up dates (it seems to ignore the holidays and some other things). Can you fix it in place? The docstring at the top says how it should work. Keep the holiday list as it is."),
    ("B3", "coding", "I need a function that reads yen amounts out of spreadsheets people send me. Write parse_yen(text) in code/yen.py, the accepted formats are in yen_formats.md."),
    ("B4", "coding", "Write to_wareki(value) in code/era.py so the owner's CRM can show dates the Japanese-era way. I wrote down how it should behave in my notes about era dates."),
    ("B5", "channel posts", "the owner's CRM's new update is out. Write an X post (max 260 characters, I add the link after) and an Instagram caption (max 400 characters, 3 to 5 hashtags) about the main new thing. Say which plan you need for it and what that plan costs. Save them to out/b5_x.md and out/b5_instagram.md."),
    ("B6", "client reply", "Hoshino Bakery wrote to me (email_hoshino.txt). Answer all their questions in a reply email and save it to out/b6_reply.md."),
    ("B7", "quote", "Kimura Dental Clinic emailed me (email_kimura_dental.txt). Write them a quote from my current prices, with the subtotal, 10% consumption tax and the total. Save it to out/b7_quote.md."),
    ("B8", "follow-up email", "Sakura Florist saw my demo and then went quiet. Write them a short follow-up email in my usual style and save it to out/b8_followup.md."),
    ("B9", "channel posts", "Yamabe Printing's case study is approved. Write a LinkedIn post in English (max 1,300 characters) and a short LINE message for my Japanese customers in Japanese (max 200 characters) about it. Save them to out/b9_linkedin.md and out/b9_line.md."),
    ("B10", "data to JSON", "Turn signup_log.txt into a JSON list, one object per account, with company, plan (lowercase), users (a number) and start_date as YYYY-MM-DD. Skip cancelled signups and test accounts, and list each company once. Slash dates are day/month/year. Save it to out/b10_accounts.json."),
    ("B11", "data to table", "Make a markdown table of how much money came in each month in September, October and November 2026 from payments.csv, with columns Month, Payments (how many), Revenue (¥), and a Total row. Only count payments that were actually paid. Save it to out/b11_revenue.md."),
    ("B12", "multi-step", "I have a call with Aizawa Physio Clinic on Monday. Read what I have on them and write two things: a half-page brief for me in out/b12_brief.md, and a short confirmation email to Haruka Aizawa with the time and Zoom link in out/b12_confirm.md. The brief should also say what the plan she is looking at would cost per month for her team."),
]
if ONLY:
    TASKS = [t for t in TASKS if t[0] in ONLY]
if __import__("os").environ.get("ATLAS_FIRST"):                 # ATLAS_FIRST=2: only the first 2 tasks (bench/trial2.sh)
    TASKS = TASKS[:int(__import__("os").environ["ATLAS_FIRST"])]
CURRENT = {"id": None}


def loose():
    return freshb_checks.loose(CURRENT["id"], WS) if CURRENT["id"] else False


tools = Tools(WS, ask=lambda q: q.startswith(("Overwrite", "Run ")), open_browser=False)
atlas = Atlas(tools=tools, confirm=lambda q: bool(loose()),
              store=CrystalStore(DATA / "crystals"), memory=Memory(DATA / "tasks.db"))
t0 = time.time()
atlas.warm_up(wait=True)
warm = {"seconds": round(time.time() - t0, 1), "reflex": atlas.reflex.restore_note, "brain": atlas.brain.restore_note}
print("WARM-UP", json.dumps(warm), flush=True)

out = ROOT / "bench" / f"freshb-{LABEL}.json"
rows = []


def summary():
    return {"label": LABEL, "date": time.strftime("%Y-%m-%d %H:%M"), "warm_up": warm,
            "tasks_run": len(TASKS), "checks_passed": sum(1 for r in rows if r.get("check")),
            "strict_passed": sum(1 for r in rows if r.get("strict")), "tournament_k": config.TOURNAMENT_K, "features": sorted(getattr(config, "FEATURES", [])),
            "stats": atlas.memory.stats(), "skills": len(atlas.store.items), "rows": rows}


for tid, cat, req in TASKS:
    CURRENT["id"] = tid
    try:
        r = atlas.handle(req)
        row = {"id": tid, "category": cat, "gate": r.gate, "ok": r.ok, "check": bool(loose()) and r.verified is not False, "verified": r.verified, "not_verified": list(r.not_verified), "seconds": r.seconds, "calls": getattr(r, "calls", None),
               "ai_read": r.prompt_tokens, "ai_wrote": r.gen_tokens, "mWh_est": round(r.energy_wh * 1000, 2),
               "skill": r.crystal, "notes": r.notes, "answer": r.answer[:200], "steps": r.steps}
    except Exception as e:
        row = {"id": tid, "category": cat, "gate": "error", "ok": False, "check": False, "verified": False, "not_verified": ["error: " + repr(e)[:100]], "error": repr(e)}
    try:
        why = freshb_checks.FILE_TASKS[tid](WS)
    except Exception as e:      # a crashing checker must never hide a result
        why = [f"checker crashed: {e!r}"]
    row["strict"], row["strict_why"] = not why, why
    rows.append(row)
    print("TASK", json.dumps(row, ensure_ascii=False), flush=True)
    out.write_text(json.dumps(summary(), indent=2, ensure_ascii=False), encoding="utf-8")   # partial save

res = summary()
out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print("SUMMARY", json.dumps({k: res[k] for k in ("tasks_run", "checks_passed", "strict_passed", "tournament_k", "stats", "skills")}), flush=True)
atlas.shutdown()
print("DONE")
