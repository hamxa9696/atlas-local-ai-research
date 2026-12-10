"""Long writing test: Qwen3.5-4B writes an essay + a research hypothesis, Atlas puts them into Notepad and saves.
Run: .venv\\Scripts\\python bench\\write_in_notepad.py   (needs llama-server with Qwen3.5-4B on port 8792)"""
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from atlas import apps  # noqa: E402
from atlas.appmap import read_window, write_text  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "workspace", "demo", "atlas_essay_and_hypothesis.txt")

JOBS = [
    ("essay", "Write an original essay of about 1000 words on the dilemma of life. Give it a title. Use clear "
              "paragraphs, concrete examples, and a thoughtful conclusion. Plain text only, no markdown symbols.", 1900),
    ("hypothesis", "Propose a NEW, testable research hypothesis on the impact of everyday AI assistant use on human "
                   "psychology. Plain text, no markdown symbols. Include: a title; background (why it matters); the "
                   "hypothesis stated as H1 and the null H0; variables (independent, dependent, moderators); study "
                   "design and sample; how each variable is measured; expected results; limitations and ethics. "
                   "About 450 words.", 1000),
]


def generate(prompt, max_tokens):
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens, "temperature": 0.7,
            "top_p": 0.8, "top_k": 20, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request("http://127.0.0.1:8792/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.perf_counter()
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    t = d["timings"]
    text = d["choices"][0]["message"]["content"].strip()
    return text, {"seconds": round(time.perf_counter() - t0, 1), "tokens": t["predicted_n"],
                  "tok_per_s": round(t["predicted_per_second"], 2), "words": len(text.split()),
                  "finish": d["choices"][0].get("finish_reason")}


def main():
    parts, stats = [], {}
    for name, prompt, mx in JOBS:
        text, st = generate(prompt, mx)
        stats[name] = st
        parts.append(text)
        print(name, json.dumps(st), flush=True)
    doc = ("ESSAY\n\n" + parts[0] + "\n\n\n" + "=" * 60 + "\nRESEARCH HYPOTHESIS\n\n" + parts[1] +
           "\n\n(Written locally by Qwen3.5-4B on this laptop via Atlas, built on Qwen.)\n")
    open(OUT, "w", encoding="utf-8").write("")
    t0 = time.perf_counter()
    win, open_s = apps.open_app("notepad", OUT)
    time.sleep(0.8)
    items, _ = read_window(win)
    ed = next(i for i in items if i["kind"] == "edit")
    write_text(ed["ctrl"], doc)
    time.sleep(1.5)  # a long paste is still landing; Ctrl+S sent too early was typed as a stray "s" (2026-12-10)
    for _ in range(3):  # save, then confirm: Notepad drops the "*" from the title once saved
        win.set_focus()
        win.type_keys("^s")
        time.sleep(1.0)
        if not win.window_text().startswith("*"):
            break
    saved = open(OUT, encoding="utf-8-sig").read()
    stats["notepad"] = {"open_s": open_s, "write_and_save_s": round(time.perf_counter() - t0, 2),
                        "saved_words": len(saved.split()), "saved_ok": len(saved.split()) >= len(doc.split()) - 5}
    print("notepad", json.dumps(stats["notepad"]))
    json.dump(stats, open(os.path.join(ROOT, "bench", "write_in_notepad.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
