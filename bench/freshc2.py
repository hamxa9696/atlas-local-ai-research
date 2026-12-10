"""Atlas-Fresh-C2: a sealed HELD-OUT benchmark (12 tasks Atlas was never tuned on).
Run:  python -I bench/freshc2.py <label> [C2-01,C2-04,...]      e.g. python -I bench/freshc2.py v0.7
Same CLI and output format as bench/freshb.py. Writes bench/freshc2-<label>.log and bench/freshc2-<label>.json.
Each run starts with NO saved skills. Shell is always refused, the browser is a dry run.
The loose check (confirm) only asks "does the output file exist and is it non-empty?".
The real score is the HIDDEN strict check in bench/freshc2_checks.py (per task: n_checks, n_passed, why).
Mix: 3 coding (C2-01..03), 3 data (C2-04..06), 3 client emails (C2-07..09), 3 multi-step (C2-10..12).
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
import freshc2_checks

LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
ONLY = (set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set(__import__("os").environ["ATLAS_ONLY"].split(","))
        if __import__("os").environ.get("ATLAS_ONLY") else None)   # optional task subset: argv[2] or ATLAS_ONLY=ID1,ID2
WS = ROOT / "workspace" / "freshc2" / LABEL
DATA = config.DATA / "freshc2" / LABEL
INPUTS = ROOT / "bench" / "freshc2" / "inputs"
WS.mkdir(parents=True, exist_ok=True)
for f in INPUTS.iterdir():
    if f.is_file():
        shutil.copy(f, WS / f.name)


class _Tee:
    """Everything printed also goes to bench/freshc2-<label>.log (same text the console shows)."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


_log = open(ROOT / "bench" / f"freshc2-{LABEL}.log", "w", encoding="utf-8")
sys.stdout = _Tee(sys.stdout, _log)

TASKS = [
    # (id, category, request)   -- written the way a busy owner types
    ("C2-01", "coding", "need a function for invoice numbers - next_invoice_number(client, issue_date, existing) in code/invoice_no.py. the rules are in invoicing_rules.md, dont use the old scheme"),
    ("C2-02", "coding", "the owner's CRM's contact import is a mess with phone numbers. write normalize_phone(raw, default_country) in code/phone.py so they all end up in the +countrycode format. see phone_rules.md"),
    ("C2-03", "coding", "Our webhook retry times are hardcoded all over the place. Put one function in code/retry.py: retry_schedule(first_failure, max_attempts=6) that returns the list of retry times, as per webhook_retry_policy.md"),
    ("C2-04", "data to table", "how much did we actually get paid each month Oct-Dec 2026, from invoices_q4.csv? table please: Month | Currency | Invoices | Total, one row per currency per month, dont add different currencies together. only real paid ones, and the month is when the money arrived. out/c2_04_paid.md"),
    ("C2-05", "data to JSON", "Brightwell Logistics say our webhooks kept failing in November. pull their failed deliveries out of webhook.log into out/c2_05_failed.json - a list of objects with time, url, status (a number, or \"timeout\"), attempt (a number), oldest first. failed = status 400 or above, or a timeout"),
    ("C2-06", "data to table", "which active customers renew between 8 Dec 2026 and 31 Jan 2027 (both days count)? use crm_customers.csv. the dates there are dd/mm/yyyy except the US ones which are mm/dd/yyyy. markdown table Company | Renewal (YYYY-MM-DD) | Plan | Monthly fee, soonest first, and under it the total monthly fee for each currency. save to out/c2_06_renewals.md"),
    ("C2-07", "client email", "Harbourview Dental is angry, see email_harbourview.txt. write the reply, I'm Elena. check what actually happened on their account before you promise anything. save to out/c2_07_reply.md"),
    ("C2-08", "client email", "Linden & Voss GmbH signed on Thursday!! Write their welcome email to Matthias, everything is in the order form and my onboarding checklist (and my usual signature file). out/c2_08_welcome.md"),
    ("C2-09", "client email", "Osei Retail's renewal is coming up and their contract says I have to tell them the new prices in writing in good time. Write the renewal notice email to Adaeze Osei, out/c2_09_renewal.md. use the normal 2027 increase"),
    ("C2-10", "multi-step", "Kestrel Surveying call is on Thursday. From my call notes + the CRM please make (1) a quick prep brief for me, under 200 words, out/c2_10_brief.md and (2) the confirmation email to Tom, out/c2_10_confirm.md. calendar has the time and link. sign as Elena"),
    ("C2-11", "multi-step", "Dijkstra Bikes wants the booking sync add-on (email_dijkstra.txt, my hours are in estimate_dijkstra.md). he's a subscriber so he gets the usual dev discount. make (1) the quote for Bram in EUR incl. VAT - out/c2_11_quote.md and (2) a task list for Pieter with hours per item and the dates - out/c2_11_tasks.md"),
    ("C2-12", "multi-step", "3 new leads this week (the lead_w49 files, ignore the old one). make out/c2_12_leads.json: a list of objects with company, country, seats, plan (lowercase), currency, monthly_price from my price list. and a short note to my partner Sofia, out/c2_12_note.md: what's the pipeline per month per currency and who should we call first. sign as Elena"),
]
if ONLY:
    TASKS = [t for t in TASKS if t[0] in ONLY]
if __import__("os").environ.get("ATLAS_FIRST"):                 # ATLAS_FIRST=2: only the first 2 tasks (bench/trial2.sh)
    TASKS = TASKS[:int(__import__("os").environ["ATLAS_FIRST"])]
CURRENT = {"id": None}


def loose():
    return freshc2_checks.loose(CURRENT["id"], WS) if CURRENT["id"] else False


tools = Tools(WS, ask=lambda q: q.startswith(("Overwrite", "Run ")), open_browser=False)
atlas = Atlas(tools=tools, confirm=lambda q: bool(loose()),
              store=CrystalStore(DATA / "crystals"), memory=Memory(DATA / "tasks.db"))
t0 = time.time()
atlas.warm_up(wait=True)
warm = {"seconds": round(time.time() - t0, 1), "reflex": atlas.reflex.restore_note, "brain": atlas.brain.restore_note}
print("WARM-UP", json.dumps(warm), flush=True)

out = ROOT / "bench" / f"freshc2-{LABEL}.json"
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
        why = freshc2_checks.FILE_TASKS[tid](WS)
    except Exception as e:      # a crashing checker must never hide a result
        why = [f"checker crashed: {e!r}"]
    row["strict"], row["strict_why"] = not why, why
    try:
        sc = freshc2_checks.score(tid, WS)
        row["n_checks"], row["n_passed"] = sc["n_checks"], sc["n_passed"]
    except Exception as e:
        row["n_checks"], row["n_passed"] = 0, 0
    rows.append(row)
    print("TASK", json.dumps(row, ensure_ascii=False), flush=True)
    out.write_text(json.dumps(summary(), indent=2, ensure_ascii=False), encoding="utf-8")   # partial save

res = summary()
out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
print("SUMMARY", json.dumps({k: res[k] for k in ("tasks_run", "checks_passed", "strict_passed", "checks_ok", "checks_total", "tournament_k", "stats", "skills")}), flush=True)
atlas.shutdown()
print("DONE")
