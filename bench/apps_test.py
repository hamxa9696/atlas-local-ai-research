"""Windows-app jobs: AI the first time, then the saved recipe with NEW values (no AI). Safe built-in apps only.
Needs llama-server with Qwen3.5-4B on port 8792. Run: .venv\Scripts\python bench\apps_test.py"""
import json, os, re, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas import apps, appagent as ag  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEMO = os.path.join(ROOT, "workspace", "demo")
NOTE = os.path.join(DEMO, "apps_note_%d.txt" % int(time.time()))  # new file each run: no stale Notepad tab
digits = lambda s: re.sub(r"\D", "", (re.findall(r"\d[\d,]*", s or "") or [""])[-1])  # last number  # noqa: E731


def reset_note():
    open(NOTE, "w", encoding="utf-8").write("draft\n")


def note_has(line):
    return line.lower() in open(NOTE, encoding="utf-8-sig").read().lower()


JOBS = [
    dict(name="calculator multiply", app="calculator", target=None, goal="Calculate 1234 * 56.",
         slots={"a": "1234", "b": "56"}, check=lambda r: digits(r["answer"]) == "69104",
         again={"a": "987", "b": "65"}, check_again=lambda r: digits(r["answer"]) == "64155"),
    dict(name="installed ram", app="settings", target="ms-settings:about",
         goal="How much installed RAM does this computer have?", slots={},
         check=lambda r: "16" in r["answer"], again={}, check_again=lambda r: "16" in r["answer"]),
    dict(name="notepad write line", app="notepad", target=NOTE, before=reset_note,
         goal="Replace the document text with the line 'Meeting with Sara at 3pm', then save with Ctrl+S, then say done.",
         slots={"line": "Meeting with Sara at 3pm"}, check=lambda r: note_has("Meeting with Sara at 3pm"),
         again={"line": "Call Bilal on Friday"}, check_again=lambda r: note_has("Call Bilal on Friday"), close_tab=True),
    dict(name="folder files", app="explorer", target=DEMO,
         goal="Which files are in this folder? Answer with the file names.", slots={},
         check=lambda r: "app_note" in r["answer"], again={}, check_again=lambda r: "app_note" in r["answer"]),
]


def tidy(job, res):
    win = res.get("window")
    if job.get("close_tab") and win is not None:
        try:
            win.set_focus(); win.type_keys("^w"); time.sleep(0.5)
        except Exception:
            pass
    apps.close_ours()


def main():
    rows = []
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    for job in JOBS:
        if only and not any(o in job["name"] for o in only):
            continue
        row = {"job": job["name"]}
        for path in ("ai", "recipe"):
            if job.get("before"):
                job["before"]()
            try:
                if path == "ai":
                    res = ag.run_ai(job["goal"], job["app"], job["target"])
                    ok = res["ok"] and job["check"](res)
                    if ok:
                        ag.save_recipe(ag.make_recipe(job["name"], job["app"], job["target"], res["steps"], job["slots"]))
                else:
                    r = ag.load_recipe(job["name"])
                    if r is None:
                        row[path] = {"ok": False, "why": "no recipe (AI run failed)"}
                        continue
                    res = ag.run_recipe(r, job["again"])
                    ok = res["ok"] and job["check_again"](res)
            except Exception as e:
                res, ok = {"answer": "", "seconds": 0, "error": repr(e)[:200]}, False
            tidy(job, res)
            row[path] = {k: res.get(k) for k in ("answer", "seconds", "open_s", "calls", "read_tok", "write_tok", "error", "problems")}
            row[path]["ok"] = ok
            if path == "ai":
                row[path]["steps"] = [{k: v for k, v in s.items()} for s in res.get("steps", [])]
            time.sleep(1)
        rows.append(row)
        print(json.dumps(row), flush=True)
    lines = ["| job | AI first time | AI s | AI calls | recipe, new values, no AI | recipe s |", "|---|---|---|---|---|---|"]
    for r in rows:
        a, b = r["ai"], r["recipe"]
        lines.append("| %s | %s | %s | %s | %s | %s |" % (r["job"], "ok" if a["ok"] else "FAIL", a.get("seconds"), a.get("calls"),
                                                       "ok" if b["ok"] else "FAIL", b.get("seconds")))
    out = "\n".join(lines)
    print(out)
    open(os.path.join(ROOT, "bench", "apps_test.md"), "w", encoding="utf-8").write(out + "\n")
    json.dump(rows, open(os.path.join(ROOT, "bench", "apps_test.json"), "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
