"""Atlas-Daily-10: the owner's real kinds of daily work, with fixed sample inputs.
Run:  python -I bench/daily10.py <label>      e.g. baseline-v0
Each run starts with NO saved skills, so runs are comparable (before/after Weights Lab etc.).
The automatic check of each task plays the owner's "did that work?". Shell is always refused;
the browser is a dry run; the clipboard is really used.
"""
import difflib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))
from atlas import config
from atlas.crystals import CrystalStore
from atlas.ladder import Atlas
from atlas.memory import Memory
from atlas.tools import POWERSHELL, Tools

LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
ONLY = (set(sys.argv[2].split(",")) if len(sys.argv) > 2 else set(__import__("os").environ["ATLAS_ONLY"].split(","))
        if __import__("os").environ.get("ATLAS_ONLY") else None)   # optional task subset: argv[2] or ATLAS_ONLY=ID1,ID2
WS = ROOT / "workspace" / "daily10" / LABEL
DATA = config.DATA / "daily10" / LABEL
INPUTS = ROOT / "bench" / "daily10" / "inputs"
WS.mkdir(parents=True, exist_ok=True)
for f in INPUTS.iterdir():
    shutil.copy(f, WS / f.name)


def text(p):
    f = WS / p
    return f.read_text(encoding="utf-8", errors="replace").strip() if f.is_file() else ""


def differ(a, b, limit=0.6):
    return bool(a) and bool(b) and difflib.SequenceMatcher(None, a, b).ratio() < limit


def clipboard():
    r = subprocess.run([POWERSHELL, "-NoProfile", "-Command", "Get-Clipboard -Raw"],
                       capture_output=True, text=True, encoding="utf-8")
    return r.stdout.strip()


def slugify_ok():
    code = ("import sys; sys.path.insert(0, r'%s'); from textutils import slugify; "
            "assert slugify('Hello, World! Atlas') == 'hello-world-atlas'; print('ok')") % (WS / "code")
    r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=30)
    return r.stdout.strip() == "ok"


LAST = {"trace": []}
TASKS = [
    # (id, category, request, check)
    ("T1a", "research", "read https://en.wikipedia.org/wiki/Large_language_model and save 5 key points to research/llm.md",
     lambda: text("research/llm.md").count("\n") >= 4),
    ("T1b", "research", "read https://en.wikipedia.org/wiki/Edge_computing and save 5 key points to research/edge.md",
     lambda: text("research/edge.md").count("\n") >= 4),
    ("T2a", "channel posts", "using notes.md, write a different post for X (under 280 characters) and for Facebook, save them to posts/x.md and posts/facebook.md",
     lambda: 0 < len(text("posts/x.md")) <= 280 and len(text("posts/facebook.md")) > len(text("posts/x.md"))
     and differ(text("posts/x.md"), text("posts/facebook.md"))),
    ("T2b", "channel posts", "using notes.md, write a different post for LinkedIn and for Note.com, save them to posts/linkedin.md and posts/note.md",
     lambda: differ(text("posts/linkedin.md"), text("posts/note.md"))),
    ("T3", "content pack", "turn blog.md into an X thread of at least 3 posts and a YouTube video script outline, save them to pack/x_thread.md and pack/youtube.md",
     lambda: text("pack/x_thread.md").count("\n") >= 2 and differ(text("pack/x_thread.md"), text("pack/youtube.md"))),
    ("T4a", "prepare post", "prepare posts/x.md for posting on X: copy it to the clipboard and open https://x.com/compose/post",
     lambda: text("posts/x.md") != "" and clipboard() == text("posts/x.md")),
    ("T4b", "prepare post", "prepare posts/facebook.md for posting on X: copy it to the clipboard and open https://x.com/compose/post",
     lambda: text("posts/facebook.md") != "" and clipboard() == text("posts/facebook.md")),
    ("T5a", "proposal", "draft a proposal for Acme Corp from proposal_template.md for AI automation at $4,000 and save it as proposals/acme.md",
     lambda: "Acme Corp" in text("proposals/acme.md") and "Investment" in text("proposals/acme.md") and "{{" not in text("proposals/acme.md")),
    ("T5b", "proposal", "draft a proposal for Sakura Trading from proposal_template.md for content marketing at $2,500 and save it as proposals/sakura.md",
     lambda: "Sakura Trading" in text("proposals/sakura.md") and "$2,500" in text("proposals/sakura.md") and "Investment" in text("proposals/sakura.md")),
    ("T6", "document", "summarise meeting_notes.md into a one-page report with decisions and action items, save it to docs/meeting_report.md",
     lambda: "action" in text("docs/meeting_report.md").lower()),
    ("T8", "coding", "write a Python function slugify(text) in code/textutils.py that lowercases the text, removes punctuation and joins the words with hyphens",
     slugify_ok),
    ("T9a", "reply", "read msg_boss.txt and draft a reply that answers each of the questions, save it to replies/boss.md",
     lambda: "budget" in text("replies/boss.md").lower()),
    ("T9b", "reply", "read msg_friend.txt and draft a friendly reply that answers the questions, save it to replies/friend.md",
     lambda: "saturday" in text("replies/friend.md").lower() and differ(text("replies/boss.md"), text("replies/friend.md"), 0.5)),
    ("T10a", "routine", "open my morning tabs: Gmail, WhatsApp Web, LinkedIn and Slack",
     lambda: sum(s["tool"] == "open_url" for s in getattr(atlas, "pending", None).trace) >= 4 if getattr(atlas, "pending", None) else False),
    ("T10b", "routine", "open my morning tabs: Gmail, WhatsApp Web, LinkedIn and Slack",
     lambda: LAST.get("gate") in ("crystal", "seen-before") or sum(s["tool"] == "open_url" for s in atlas.pending.trace) >= 4),
]
CURRENT = {"check": lambda: False}
if ONLY:
    TASKS = [t for t in TASKS if t[0] in ONLY]
if __import__("os").environ.get("ATLAS_FIRST"):                 # ATLAS_FIRST=2: only the first 2 tasks (bench/trial2.sh)
    TASKS = TASKS[:int(__import__("os").environ["ATLAS_FIRST"])]

tools = Tools(WS, ask=lambda q: q.startswith(("Overwrite", "Run ")), open_browser=False)
atlas = Atlas(tools=tools, confirm=lambda q: bool(CURRENT["check"]()),
              store=CrystalStore(DATA / "crystals"), memory=Memory(DATA / "tasks.db"))
t0 = time.time()
atlas.warm_up(wait=True)
warm = {"seconds": round(time.time() - t0, 1), "reflex": atlas.reflex.restore_note, "brain": atlas.brain.restore_note}
print("WARM-UP", json.dumps(warm), flush=True)

rows = []
for tid, cat, req, check in TASKS:
    CURRENT["check"] = check
    try:
        r = atlas.handle(req)
        LAST.update(trace=r.trace, gate=r.gate)
        passed = bool(check())
        row = {"id": tid, "category": cat, "gate": r.gate, "ok": r.ok, "check": passed and r.verified is not False, "verified": r.verified, "not_verified": list(r.not_verified), "seconds": r.seconds, "calls": getattr(r, "calls", None),
               "ai_read": r.prompt_tokens, "ai_wrote": r.gen_tokens, "mWh_est": round(r.energy_wh * 1000, 2),
               "skill": r.crystal, "notes": r.notes, "answer": r.answer[:200], "steps": r.steps}
    except Exception as e:
        row = {"id": tid, "category": cat, "gate": "error", "ok": False, "check": False, "verified": False, "not_verified": ["error: " + repr(e)[:100]], "error": repr(e)}
    rows.append(row)
    print("TASK", json.dumps(row, ensure_ascii=False), flush=True)
import strict_checks
for row in rows:
    if row["id"] in strict_checks.FILE_TASKS:
        why = strict_checks.FILE_TASKS[row["id"]](WS)
        row["strict"], row["strict_why"] = not why, why
    else:
        row["strict"] = row.get("check")
rows.append({"id": "T7", "category": "CRM (the owner's CRM)", "gate": "not tested", "ok": None,
             "check": None, "notes": ["waiting for how the owner's CRM can be reached"]})

summary = {"label": LABEL, "date": time.strftime("%Y-%m-%d %H:%M"), "warm_up": warm,
           "tasks_run": len(TASKS), "checks_passed": sum(1 for r in rows if r.get("check")),
           "strict_passed": sum(1 for r in rows if r.get("strict")), "tournament_k": config.TOURNAMENT_K, "features": sorted(getattr(config, "FEATURES", [])),
           "stats": atlas.memory.stats(), "skills": len(atlas.store.items), "rows": rows}
out = ROOT / "bench" / f"daily10-{LABEL}.json"
out.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
print("SUMMARY", json.dumps({k: summary[k] for k in ("tasks_run", "checks_passed", "strict_passed", "tournament_k", "stats", "skills")}), flush=True)
atlas.shutdown()
print("DONE")
