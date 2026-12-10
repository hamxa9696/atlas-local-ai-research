"""Atlas-Fresh-C3: a sealed HELD-OUT benchmark (12 tasks Atlas was never tuned on).
Run:  python -I bench/freshc3.py <label> [C3-01,C3-05,...]      e.g. python -I bench/freshc3.py v0.8
Same CLI and output format as bench/freshb.py. Writes bench/freshc3-<label>.log and bench/freshc3-<label>.json.
Each run starts with NO saved skills. Shell is always refused, the browser is a dry run.
The loose check (confirm) only asks "does the output file exist and is it non-empty / changed?".
The real score is the HIDDEN strict check in bench/freshc3_checks.py (see its docstring).
Mix: 3 code edits (C3-01..03), 3 content repurposing (C3-04..06), 3 CRM follow-ups (C3-07..09), 3 documents (C3-10..12).
The hidden checker reports per task {pass, n_checks, n_passed, why}; rows carry n_checks / n_passed so partial progress is visible.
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
import freshc3_checks

LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
ONLY = (set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set(__import__("os").environ["ATLAS_ONLY"].split(","))
        if __import__("os").environ.get("ATLAS_ONLY") else None)   # optional task subset: argv[2] or ATLAS_ONLY=ID1,ID2
WS = ROOT / "workspace" / "freshc3" / LABEL
DATA = config.DATA / "freshc3" / LABEL
INPUTS = ROOT / "bench" / "freshc3" / "inputs"
WS.mkdir(parents=True, exist_ok=True)
for f in INPUTS.iterdir():
    if f.is_file():
        shutil.copy(f, WS / f.name)


class _Tee:
    """Everything printed also goes to bench/freshc3-<label>.log (same text the console shows)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


_log = open(ROOT / "bench" / f"freshc3-{LABEL}.log", "w", encoding="utf-8")
sys.stdout = _Tee(sys.stdout, _log)

TASKS = [
    # (id, category, request)   -- written the way a busy owner types
    ("C3-01", "code edit", "invoice_totals.py is giving wrong numbers on the German invoices - the tax seems to hit the full amount, the cents look off, and the EU reverse charge thing does nothing. fix it in place, the docstring at the top says how it should work. dont change its arguments or what it returns."),
    ("C3-02", "code edit", "can you teach money_text in money_text.py to do proper local formatting? new optional argument called locale, the formats are in my currency notes. without locale it has to behave exactly like now, the old invoice emails depend on it"),
    ("C3-03", "code edit", "lead_import.py loads everything, even junk rows - last import put a lead with no email into the CRM :( make it reject bad rows following lead_import_checklist.md. rejects go in an optional rejected= list as (row_number, reason). good rows must come out exactly like before"),
    ("C3-04", "channel posts", "v3.4 went out on the 2nd. need a Bluesky post (270 chars max, no link, i add it after) and a LinkedIn post (900 max) aimed at UK customers - the main new thing, which plan gets it and what that costs per user. save as out/c3_04_bluesky.md and out/c3_04_linkedin.md"),
    ("C3-05", "channel posts", "maple & ash case study got signed off. newsletter blurb (90 words max) and an X post (250 chars max, no link) pls. out/c3_05_newsletter.md + out/c3_05_x.md"),
    ("C3-06", "channel posts", "Lena's webinar from last Thursday - make a LinkedIn post in English (1,200 chars max) and a WhatsApp broadcast (350 chars max, no hashtags) pushing the replay and the setup call offer. out/c3_06_linkedin.md and out/c3_06_whatsapp.md"),
    ("C3-07", "crm follow-up", "it's Tue 8 Dec - who do I need to chase today? use my current chase rules on crm_export_dec.csv. oldest silence first, with days since last contact and the deal value. only the ones I should chase. out/c3_07_chase.md"),
    ("C3-08", "crm follow-up", "everyone who had a demo last week (Mon 30 Nov to Fri 4 Dec) in demo_leads.csv needs a follow-up email. my usual style. all in one file out/c3_08_followups.md, separate the emails with a --- line"),
    ("C3-09", "crm summary", "pipeline numbers from deals_export.csv please - open deals only, one row per stage with how many deals and the total for each currency (dont convert anything), then a total row. under the table 2 lines: which stage has the most deals, and the biggest open EUR deal (company and amount). out/c3_09_pipeline.md"),
    ("C3-10", "document", "weekly update for Brightwater, week of 30 Nov - my notes are in status_notes_wk49.md. 250 words max, sections Done / Next week / Risks, and say how many hours we've used against the budget. save out/c3_10_status.md. its going to the client so keep our internal stuff out"),
    ("C3-11", "document", "Dev at Harbourline sent a quote request (email_harbourline.txt). write the proposal section for it - scope, price, timeline. out/c3_11_proposal.md. use my current rates"),
    ("C3-12", "document", "need the agenda for Thursday's Verdant kickoff, they only have 50 min and they're on Pacific time. notes are in kickoff_notes_verdant.txt. out/c3_12_agenda.md"),
]
if ONLY:
    TASKS = [t for t in TASKS if t[0] in ONLY]
if __import__("os").environ.get("ATLAS_FIRST"):                 # ATLAS_FIRST=2: only the first 2 tasks (bench/trial2.sh)
    TASKS = TASKS[:int(__import__("os").environ["ATLAS_FIRST"])]
CURRENT = {"id": None}


def loose():
    return freshc3_checks.loose(CURRENT["id"], WS) if CURRENT["id"] else False


tools = Tools(WS, ask=lambda q: q.startswith(("Overwrite", "Run ")), open_browser=False)
atlas = Atlas(tools=tools, confirm=lambda q: bool(loose()),
              store=CrystalStore(DATA / "crystals"), memory=Memory(DATA / "tasks.db"))
t0 = time.time()
atlas.warm_up(wait=True)
warm = {"seconds": round(time.time() - t0, 1), "reflex": atlas.reflex.restore_note, "brain": atlas.brain.restore_note}
print("WARM-UP", json.dumps(warm), flush=True)

out = ROOT / "bench" / f"freshc3-{LABEL}.json"
rows = []


def summary():
    return {"label": LABEL, "date": time.strftime("%Y-%m-%d %H:%M"), "warm_up": warm,
            "tasks_run": len(TASKS), "checks_passed": sum(1 for r in rows if r.get("check")),
            "strict_passed": sum(1 for r in rows if r.get("strict")),
            "checks_total": sum(r.get("n_checks", 0) for r in rows), "checks_ok": sum(r.get("n_passed", 0) for r in rows), "tournament_k": config.TOURNAMENT_K, "features": sorted(getattr(config, "FEATURES", [])),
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
        sc = freshc3_checks.score(tid, WS)
    except Exception as e:      # a crashing checker must never hide a result
        sc = {"pass": False, "n_checks": 0, "n_passed": 0, "why": [f"checker crashed: {e!r}"]}
    row["strict"], row["strict_why"] = bool(sc["pass"]), sc["why"]
    row["n_checks"], row["n_passed"] = sc["n_checks"], sc["n_passed"]
    rows.append(row)
    print("TASK", json.dumps(row, ensure_ascii=False), flush=True)
    out.write_text(json.dumps(summary(), indent=2, ensure_ascii=False), encoding="utf-8")   # partial save

res = summary()
out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print("SUMMARY", json.dumps({k: res[k] for k in ("tasks_run", "checks_passed", "strict_passed", "checks_ok", "checks_total", "tournament_k", "stats", "skills")}), flush=True)
atlas.shutdown()
print("DONE")
