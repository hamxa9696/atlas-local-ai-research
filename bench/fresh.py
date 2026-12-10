"""Atlas-Fresh-12: a HELD-OUT benchmark (12 tasks Atlas was never tuned on).
Run:  python -I bench/fresh.py <label> [F1,F4,...]      e.g. python -I bench/fresh.py v0.5
Each run starts with NO saved skills. Shell is always refused, the browser is a dry run.
The loose check (confirm) only asks "does the output file exist and is it non-empty / changed?".
The real score is the HIDDEN strict check in bench/fresh_checks.py (see its docstring).
"""
import json
import shutil
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Japanese text in logs crashed the cp1252 console (F7, 2026-12-05)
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
import fresh_checks

LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
ONLY = (set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set(__import__("os").environ["ATLAS_ONLY"].split(","))
        if __import__("os").environ.get("ATLAS_ONLY") else None)   # optional task subset: argv[2] or ATLAS_ONLY=ID1,ID2
WS = ROOT / "workspace" / "fresh" / LABEL
DATA = config.DATA / "fresh" / LABEL
INPUTS = ROOT / "bench" / "fresh" / "inputs"
WS.mkdir(parents=True, exist_ok=True)
for f in INPUTS.iterdir():
    shutil.copy(f, WS / f.name)

TASKS = [
    # (id, category, request)
    ("F1", "coding", "Write a Python function parse_duration(text) in code/durations.py that follows the rules in durations_spec.md."),
    ("F2", "coding", "invoice_tools.py is giving me wrong totals. Please fix it in place. The rules it should follow are written in the docstring. Keep format_yen as it is."),
    ("F3", "coding", "Write clean_phone(text) in code/phones.py following phone_rules.md."),
    ("F4", "channel posts", "Using the latest release notes, write an announcement for X (under 280 characters) and a longer one for LinkedIn. Mention the launch price and when it ends. Save them to out/f4_x.md and out/f4_linkedin.md."),
    ("F5", "thread", "Turn invoice_tips_blog.md into an X thread of 4 to 8 posts, each under 280 characters, and save it to out/f5_thread.md."),
    ("F6", "newsletter", "Write my December client newsletter from newsletter_notes.md, with a subject line, and save it to out/f6_newsletter.md. Include last month's numbers."),
    ("F7", "channel posts", "Write a Facebook post in English and a note.com post in Japanese inviting people to the December workshop (details are in workshop_info.md). Tell people how many seats are still left. Save them to out/f7_facebook.md and out/f7_note.md."),
    ("F8", "quote", "Tanaka Foods emailed me (email_tanaka_foods.txt). Write them a quote from my current price list with a subtotal, any discount they qualify for, 10% consumption tax and the total. Save it to out/f8_quote.md."),
    ("F9", "follow-up email", "Write a polite follow-up email to Yamamoto Design about unpaid invoice INV-2026-031 and save it to out/f9_followup.md. Follow my usual reminder policy."),
    ("F10", "status update", "Turn kuroda_project_notes.md into a short status update I can send to Dr. Kuroda. Save it to out/f10_status.md. Keep my private comments out of it."),
    ("F11", "reply", "Read msg_from_sato.txt and write a reply that answers her questions. Save it to out/f11_reply.md."),
    ("F12", "organising", "Go through messy_contacts.txt and make a CSV of everyone who has an email address, with columns name, company, email, one row per person. Save it to out/f12_leads.csv."),
]
if ONLY:
    TASKS = [t for t in TASKS if t[0] in ONLY]
if __import__("os").environ.get("ATLAS_FIRST"):                 # ATLAS_FIRST=2: only the first 2 tasks (bench/trial2.sh)
    TASKS = TASKS[:int(__import__("os").environ["ATLAS_FIRST"])]
CURRENT = {"id": None}


def loose():
    return fresh_checks.loose(CURRENT["id"], WS) if CURRENT["id"] else False


tools = Tools(WS, ask=lambda q: q.startswith(("Overwrite", "Run ")), open_browser=False)
atlas = Atlas(tools=tools, confirm=lambda q: bool(loose()),
              store=CrystalStore(DATA / "crystals"), memory=Memory(DATA / "tasks.db"))
t0 = time.time()
atlas.warm_up(wait=True)
warm = {"seconds": round(time.time() - t0, 1), "reflex": atlas.reflex.restore_note, "brain": atlas.brain.restore_note}
print("WARM-UP", json.dumps(warm), flush=True)

out = ROOT / "bench" / f"fresh-{LABEL}.json"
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
        why = fresh_checks.FILE_TASKS[tid](WS)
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
