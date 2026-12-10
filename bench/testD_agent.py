"""Test D: Atlas prototype live run with the real models. Times every path.
Owner confirmation is simulated as "yes"; shell permission is always "no"; browser is a dry run.
Uses separate demo data so the real skill library stays clean.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from atlas import config
from atlas.crystals import CrystalStore
from atlas.ladder import Atlas
from atlas.memory import Memory
from atlas.tools import Tools

demo = config.DATA / "demo"
tools = Tools(config.ROOT / "workspace" / "demo", ask=lambda q: "Overwrite" in q, open_browser=False)
atlas = Atlas(tools=tools, confirm=lambda q: True,
              store=CrystalStore(demo / "crystals"), memory=Memory(demo / "demo.db"))

t0 = time.time()
atlas.warm_up(wait=True)
warm = {"seconds": round(time.time() - t0, 1), "reflex": atlas.reflex.restore_note,
        "brain": atlas.brain.restore_note, "reflex_load_s": atlas.reflex.load_seconds,
        "brain_load_s": atlas.brain.load_seconds}
print("WARM-UP", json.dumps(warm), flush=True)

tasks = [
    "create a file hello.txt containing Hello Atlas",
    "create a file notes.txt containing Buy milk",
    "open github.com",
    "open python.org",
    "what is the capital of France?",
    "What is the capital of France",
    "list the files in the workspace",
    "write a python function is_prime(n) with a docstring and save it to prime.py",
]
rows = []
for t in tasks:
    r = atlas.handle(t)
    row = {"request": t, "gate": r.gate, "ok": r.ok, "seconds": r.seconds, "ai_read": r.prompt_tokens,
           "ai_wrote": r.gen_tokens, "mWh_est": round(r.energy_wh * 1000, 3), "answer": r.answer[:160],
           "notes": r.notes}
    rows.append(row)
    print("TASK", json.dumps(row, ensure_ascii=False), flush=True)

out = {"warm_up": warm, "tasks": rows, "stats": atlas.memory.stats()}
(config.ROOT / "bench" / "testD-results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
print("STATS", json.dumps(out["stats"]), flush=True)
atlas.shutdown()
print("DONE")
