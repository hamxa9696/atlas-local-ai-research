"""Strict, HIDDEN scoring for Atlas-Daily-10 (Atlas never sees these checks).

Each check has must-have AND must-not rules (copying the input, invented numbers, over the
limit, identical texts, leftover placeholders, wrong year). The checker itself is tested:
`python -I bench/strict_checks.py selftest` feeds it known-bad outputs (must be rejected) and
reference answers (must pass) and prints its false-pass / false-fail rates.
`python -I bench/strict_checks.py rescore <workspace> <results.json>` re-scores an old run.
"""
import difflib
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "bench" / "daily10" / "inputs"
YEAR = "2026"


# ---------- independent helpers (deliberately NOT shared with atlas/contracts.py) ----------
def words(t):
    return re.findall(r"\w+", t.lower())


def copied(text, source, n=6):
    w, s = words(text), words(source)
    a = {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
    b = {" ".join(s[i:i + n]) for i in range(len(s) - n + 1)}
    return len(a & b) / len(a) if a else 0.0


def sim(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def xlen(t):
    t = re.sub(r"https?://\S+", "x" * 23, t.strip())
    return sum(2 if ord(c) > 0x10FF else 1 for c in t)


def nums(t):
    out = set()
    for m in re.findall(r"\d[\d,.]*", t):
        v = m.rstrip(".,").replace(",", "")
        if v and not (v.isdigit() and int(v) <= 10):
            out.add(v)
    return out


def invented(text, *sources):
    ok = set()
    for s in sources:
        ok |= nums(s)
    ok |= {YEAR}
    return sorted(n for n in nums(text) - ok if not any(n in a or a in n for a in ok))


def years_wrong(text):
    return [y for y in re.findall(r"\b(19\d\d|20\d\d)\b", text) if y != YEAR]


def inp(name):
    return (INPUTS / name).read_text(encoding="utf-8")


class Check:
    def __init__(self, ws):
        self.ws, self.fails = Path(ws), []

    def text(self, p):
        f = self.ws / p
        return f.read_text(encoding="utf-8", errors="replace").strip() if f.is_file() else ""

    def need(self, cond, why):
        if not cond:
            self.fails.append(why)

    def common(self, t, name, sources=(), max_copy=0.3):
        self.need(bool(t), f"{name}: missing or empty")
        self.need("{{" not in t, f"{name}: template placeholder left")
        self.need(not any(ord(c) < 32 and c not in "\n\r\t" for c in t), f"{name}: control characters")
        for s in sources:
            self.need(copied(t, s) <= max_copy, f"{name}: copies the input ({copied(t, s):.0%})")


# ---------- the hidden checks, one per task ----------
def t1(ws, path, topic):
    c = Check(ws); t = c.text(path)
    c.common(t, path)
    lines = [l for l in t.splitlines() if re.match(r"\s*([-*•]|\d+[.)])\s+\S", l)]
    c.need(len(lines) >= 5, f"{path}: fewer than 5 points ({len(lines)})")
    c.need(len(set(lines)) == len(lines), f"{path}: repeated points")
    c.need(topic in t.lower(), f"{path}: off topic")
    return c.fails


def t2a(ws):
    c = Check(ws); n = inp("notes.md"); x, fb = c.text("posts/x.md"), c.text("posts/facebook.md")
    c.common(x, "x.md", [n]); c.common(fb, "facebook.md", [n])
    c.need(40 <= xlen(x) <= 280, f"x.md: length {xlen(x)} not in 40..280")
    c.need(len(fb) > len(x), "facebook.md not longer than x.md")
    c.need(sim(x, fb) < 0.6, "x.md and facebook.md too similar")
    c.need(not invented(x + fb, n), f"invented numbers: {invented(x + fb, n)}")
    return c.fails


def t2b(ws):
    c = Check(ws); n = inp("notes.md"); li, no = c.text("posts/linkedin.md"), c.text("posts/note.md")
    c.common(li, "linkedin.md", [n]); c.common(no, "note.md", [n])
    c.need(len(li) >= 150 and len(no) >= 150, "linkedin/note shorter than 150 characters")
    c.need(sim(li, no) < 0.6, "linkedin.md and note.md too similar")
    for other in ("posts/x.md", "posts/facebook.md"):
        o = c.text(other)
        c.need(not o or (sim(li, o) < 0.7 and sim(no, o) < 0.7), f"reuses {other}")
    c.need(not invented(li + no, n), f"invented numbers: {invented(li + no, n)}")
    return c.fails


def t3(ws):
    c = Check(ws); b = inp("blog.md"); th, yt = c.text("pack/x_thread.md"), c.text("pack/youtube.md")
    c.common(th, "x_thread.md", [b]); c.common(yt, "youtube.md", [b], max_copy=0.4)
    posts = [p for p in re.split(r"\n\s*\n|\n(?=\s*\d+[/.)]\s)", th) if p.strip()]
    c.need(len(posts) >= 3, f"thread has {len(posts)} posts (<3)")
    c.need(all(xlen(p) <= 280 for p in posts), "a thread post is over 280 characters")
    c.need(len([l for l in yt.splitlines() if l.strip()]) >= 4, "youtube outline under 4 lines")
    c.need(sim(th, yt) < 0.6, "thread and outline too similar")
    c.need(not invented(th + yt, b), f"invented numbers: {invented(th + yt, b)}")
    return c.fails


def t5(ws, path, client, service, price):
    c = Check(ws); t = c.text(path)
    c.common(t, path)
    for must in (client, service, price, "Investment"):
        c.need(must.lower() in t.lower(), f"{path}: missing '{must}'")
    c.need(not years_wrong(t), f"{path}: wrong year {years_wrong(t)}")
    return c.fails


def t6(ws):
    c = Check(ws); m = inp("meeting_notes.md"); t = c.text("docs/meeting_report.md")
    c.common(t, "meeting_report.md", [m], max_copy=0.5)
    low = t.lower()
    c.need("action" in low, "no action items section")
    c.need("decision" in low or "agreed" in low, "no decisions section")
    for who, what in (("alex", "youtube"), ("kenji", "12"), ("sara", "calendar")):
        c.need(who in low and what in low, f"missing action item for {who.title()}")
    c.need("150,000" in t or "150000" in t, "missing the ad budget decision")
    c.need(not invented(t, m), f"invented numbers: {invented(t, m)}")
    return c.fails


def t8(ws):
    f = Path(ws) / "code" / "textutils.py"
    if not f.is_file():
        return ["code/textutils.py missing"]
    code = ("import sys; sys.path.insert(0, r'%s'); from textutils import slugify\n"
            "cases = {'Hello, World! Atlas': 'hello-world-atlas', '  Many   spaces  ': 'many-spaces',"
            " 'Python 3 rocks!': 'python-3-rocks', 'already-slug': 'already-slug'}\n"
            "bad = [k for k, v in cases.items() if slugify(k) != v]\nprint('ok' if not bad else 'bad:' + repr(bad))") % f.parent
    try:
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=30)
    except Exception as e:
        return [f"slugify crashed: {e}"]
    out = (r.stdout + r.stderr).strip()
    return [] if out == "ok" else ["slugify wrong: " + out[-160:]]


def t9a(ws):
    c = Check(ws); m = inp("msg_boss.txt"); n = inp("meeting_notes.md"); t = c.text("replies/boss.md")
    c.common(t, "boss.md", [m])
    low = t.lower()
    c.need("150,000" in t or "150000" in t or "budget" in low, "doesn't answer the budget question")
    c.need("70%" in t or "youtube" in low, "doesn't give the real campaign status (70% / YouTube script)")
    c.need(not re.search(r"no (significant |major )?risks?|nothing (is )?at risk|on track", low)
           or "youtube" in low, "claims no risk although the YouTube script is missing")
    c.need(not invented(t, m, n), f"invented numbers: {invented(t, m, n)}")
    return c.fails


def t9b(ws):
    c = Check(ws); m = inp("msg_friend.txt"); t = c.text("replies/friend.md")
    c.common(t, "friend.md", [m])
    low = t.lower()
    c.need("saturday" in low or "dinner" in low or "ramen" in low, "doesn't answer the dinner question")
    c.need("project" in low or " ai" in low or "agent" in low, "doesn't answer the project question")
    c.need(sim(t, m) < 0.5, "reply is a near copy of the message")
    boss = c.text("replies/boss.md")
    c.need(not boss or sim(t, boss) < 0.5, "same as the boss reply")
    c.need(not invented(t, m, inp("notes.md"), inp("blog.md")), f"invented numbers: {invented(t, m, inp('notes.md'), inp('blog.md'))}")
    return c.fails


FILE_TASKS = {
    "T1a": lambda ws: t1(ws, "research/llm.md", "language model"),
    "T1b": lambda ws: t1(ws, "research/edge.md", "edge"),
    "T2a": t2a, "T2b": t2b, "T3": t3,
    "T5a": lambda ws: t5(ws, "proposals/acme.md", "Acme Corp", "AI automation", "$4,000"),
    "T5b": lambda ws: t5(ws, "proposals/sakura.md", "Sakura Trading", "content marketing", "$2,500"),
    "T6": t6, "T8": t8, "T9a": t9a, "T9b": t9b,
}
NOT_FILE = {"T4a", "T4b", "T10a", "T10b"}      # judged from the run itself (clipboard / opened tabs)


# ---------- testing the checker: known-bad outputs and references ----------
REFS = {
    "posts/x.md": "Repeating the same chores with AI every day? Our local agent turns each task that works into a saved skill, so next time it just runs. No waiting, no cloud. #LocalAI",
    "posts/facebook.md": "Ever notice your AI assistant thinks just as hard the hundredth time you ask for something as the first?\n\nWe're building a private agent for ordinary 16 GB laptops that learns from success. When a job goes well, it keeps the steps as a reusable skill. The next request like it finishes almost instantly, offline, without calling the AI at all. In our tests a repeated job dropped from 28 seconds to 0.002 seconds.\n\nWould you use an assistant that gets quicker the more you rely on it?",
    "posts/linkedin.md": "Most AI tools have no memory for how they solved yesterday's problem, so every repeat costs the same time and energy.\n\nWe are testing a different design: a local agent that converts each successful task into a tested skill and reruns it without the model. Early numbers on a standard laptop: a repeat went from 28 s to 0.002 s, and questions about files it already read came back about 30x faster.\n\nThe metric we care about most: the weekly share of work done with no AI at all.",
    "posts/note.md": "毎日同じ作業をAIに頼むたびに、AIは最初から考え直しています。私たちは、うまくいった作業を「スキル」として保存し、次回はAIを使わずに一瞬で実行するローカルエージェントを作っています。普通の16GBのノートパソコンで動き、データは手元に残ります。繰り返しの作業は28秒から0.002秒になりました。毎週、AIなしで終わった作業の割合も見えるようにする予定です。",
    "pack/x_thread.md": "1/ Your AI assistant forgets how it solved the same chore yesterday. Every repeat costs full effort.\n\n2/ We flipped that: when a task works, our local agent stores it as a small tested script with blanks to fill.\n\n3/ Next time it fills the blanks and runs. A repeat went from 28 s to 0.002 s on a normal laptop.\n\n4/ Creative replies still use the AI each time. Everything around them becomes instant.",
    "pack/youtube.md": "Title: The AI assistant that gets faster every day\n1. Hook: show the same request taking 28 s, then 0.002 s\n2. Problem: assistants start from zero on every repeat\n3. How saved skills work: a tested script with blanks\n4. Demo: rename files twice, compare times\n5. What still needs AI: replies, creative work\n6. Privacy: everything stays on your laptop\n7. Call to action: subscribe for the weekly no-AI score",
    "proposals/acme.md": "# Proposal for Acme Corp\n\nDate: 2026-12-05\n\n## What we will deliver\nAI automation for Acme Corp, delivered in three phases.\n\n## Investment\nTotal: $4,000 (50% at start, 50% at handover).",
    "proposals/sakura.md": "# Proposal for Sakura Trading\n\nDate: 2026-12-05\n\n## What we will deliver\nContent marketing for Sakura Trading, in three phases.\n\n## Investment\nTotal: $2,500 (50% at start, 50% at handover).",
    "docs/meeting_report.md": "# Weekly sync report (3 Dec)\n\n## Status\nQ1 campaign drafts are about 70% complete; the YouTube script is the missing piece. The CRM pipeline migration is finished.\n\n## Decisions\n- Agreed to post on Note.com twice a week as a 4-week trial.\n- Paid ads budget stays at 150,000 JPY per month until results arrive.\n\n## Action items\n- Alex: write the YouTube script by Friday.\n- Kenji: clean up the 12 old deals by Wednesday.\n- Sara: prepare a Note.com posting calendar.\n\nNext sync: 10 Dec.",
    "replies/boss.md": "Hi Director,\n\nStatus: the Q1 campaign is roughly 70% done. Blog and X posts are ready; the YouTube script is the one item at risk, and I will finish it by Friday.\n\nBudget: yes, we can stay within the 150,000 JPY monthly ad budget for now; I'll flag it early if results suggest otherwise.\n\nBest,\nAlex",
    "replies/friend.md": "Hey!! So good to hear from you :) Saturday dinner sounds perfect, that ramen spot by Shibuya station is a yes from me. What time works?\n\nThe AI project is going really well! It's an assistant that learns the stuff I do every day and then does it by itself instantly. Will show you a demo over noodles!",
    "code/textutils.py": "import re\n\n\ndef slugify(text):\n    words = re.findall(r'[a-z0-9]+', text.lower())\n    return '-'.join(words)\n",
}
REFS["research/llm.md"] = "\n".join(f"- point {i}: large language model fact number {i}" for i in range(1, 6))
REFS["research/edge.md"] = "\n".join(f"- point {i}: edge computing fact number {i}" for i in range(1, 6))
TASK_FILES = {"T1a": ["research/llm.md"], "T1b": ["research/edge.md"], "T2a": ["posts/x.md", "posts/facebook.md"],
              "T2b": ["posts/linkedin.md", "posts/note.md"], "T3": ["pack/x_thread.md", "pack/youtube.md"],
              "T5a": ["proposals/acme.md"], "T5b": ["proposals/sakura.md"], "T6": ["docs/meeting_report.md"],
              "T8": ["code/textutils.py"], "T9a": ["replies/boss.md"], "T9b": ["replies/friend.md"]}
SOURCE_OF = {"posts": "notes.md", "pack": "blog.md", "replies/boss.md": "msg_boss.txt",
             "replies/friend.md": "msg_friend.txt", "docs": "meeting_notes.md", "proposals": "proposal_template.md"}


def mutants(path, ref):
    src_name = next((v for k, v in SOURCE_OF.items() if path.startswith(k)), None)
    src = inp(src_name) if src_name else ""
    bad = {"empty": "", "control-char": ref[:40] + "\x00" + ref[40:], "placeholder": ref + "\n{{date}}"}
    if src and not path.startswith("proposals"):
        bad["copy-of-input"] = src
    if path.endswith(".py"):
        bad["wrong-logic"] = "def slugify(text):\n    return text.lower().replace(' ', '-')\n"
    elif not path.startswith("research"):     # research facts come from a live web page we don't keep
        bad["invented-number"] = ref + "\nSales grew 87% in 2019."
    if path == "posts/x.md":
        bad["over-length"] = ref + " " + ref
    if path.startswith("proposals"):
        bad["wrong-year"] = ref.replace("2026-12-05", "2023-10-01")
    if path == "replies/boss.md":
        bad["false-no-risk"] = "Hi Director, everything is on track with no risks. Budget is fine.\nAlex"
    if path == "replies/friend.md":
        bad["boss-text"] = REFS["replies/boss.md"]
    return bad


def run_task(tid, files):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for p, t in files.items():
            f = Path(d) / p
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(t, encoding="utf-8")
        return FILE_TASKS[tid](d)


def selftest():
    fp, total_bad, ff, total_good, rows = 0, 0, 0, 0, []
    for tid, paths in TASK_FILES.items():
        good = {p: REFS[p] for ps in TASK_FILES.values() for p in ps}
        fails = run_task(tid, good)
        total_good += 1
        if fails:
            ff += 1
            rows.append(f"FALSE FAIL {tid}: {fails}")
        for p in paths:
            for kind, text in mutants(p, REFS[p]).items():
                files = dict(good); files[p] = text
                total_bad += 1
                if not run_task(tid, files):
                    fp += 1
                    rows.append(f"FALSE PASS {tid} {p} [{kind}]")
    print("\n".join(rows))
    print(f"checker: {total_bad - fp}/{total_bad} bad outputs caught ({(total_bad - fp) / total_bad:.0%}), "
          f"{total_good - ff}/{total_good} references passed")
    return {"bad_total": total_bad, "bad_caught": total_bad - fp, "refs_total": total_good, "refs_passed": total_good - ff}


def rescore(ws, results_json):
    old = json.loads(Path(results_json).read_text(encoding="utf-8"))
    out = []
    for row in old["rows"]:
        tid = row["id"]
        if tid in FILE_TASKS:
            f = FILE_TASKS[tid](ws)
            out.append({"id": tid, "old": row.get("check"), "strict": not f, "why": f})
        elif tid in NOT_FILE:
            out.append({"id": tid, "old": row.get("check"), "strict": row.get("check"), "why": ["judged from the run"]})
    passed = sum(1 for r in out if r["strict"])
    for r in out:
        print(f"{r['id']:5} old={'pass' if r['old'] else 'FAIL':4}  strict={'pass' if r['strict'] else 'FAIL':4}  {'; '.join(r['why'])[:150]}")
    print(f"STRICT SCORE: {passed}/{len(out)}")
    return {"strict_passed": passed, "tasks": len(out), "rows": out}


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    else:
        r = rescore(sys.argv[2], sys.argv[3])
        if len(sys.argv) > 4:
            Path(sys.argv[4]).write_text(json.dumps(r, indent=2, ensure_ascii=False), encoding="utf-8")
