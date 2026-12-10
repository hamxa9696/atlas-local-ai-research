"""Diagnose why the brain loops: run one reply task (T9a) and print each step."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from atlas import config
from atlas.crystals import CrystalStore
from atlas.ladder import Atlas
from atlas.memory import Memory
from atlas.tools import Tools
ws = ROOT / "workspace" / "diag"; ws.mkdir(parents=True, exist_ok=True)
(ws / "msg_boss.txt").write_text((ROOT / "bench/daily10/inputs/msg_boss.txt").read_text(encoding="utf-8"), encoding="utf-8")
a = Atlas(tools=Tools(ws, ask=lambda q: q.startswith("Overwrite"), open_browser=False), confirm=lambda q: True,
          store=CrystalStore(config.DATA / "diag" / "c"), memory=Memory(config.DATA / "diag" / "db"))
r = a._brain("read msg_boss.txt and draft a reply that answers each of the questions, save it to replies/boss.md")
for st in r.steps:
    print(json.dumps(st, ensure_ascii=False))
print("ANSWER:", r.answer)
a.shutdown()
