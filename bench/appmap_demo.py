"""App map demo on Notepad: open a demo file, read the window as a numbered list, write text by id,
read it back (no screenshot, no AI), save with Ctrl+S, close. Times each step."""
import os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pywinauto import Desktop  # noqa: E402
from atlas.appmap import read_window, act, read_back  # noqa: E402

path = os.path.abspath(os.path.join("workspace", "demo", "app_note.txt"))
t = time.perf_counter()
subprocess.Popen(["notepad.exe", path])
win = None
for _ in range(40):
    try:
        w = Desktop(backend="uia").window(title_re=r".*app_note.*")
        if w.exists(timeout=0.2):
            win = w.wrapper_object(); break
    except Exception:
        pass
    time.sleep(0.25)
print("open: %.2f s" % (time.perf_counter() - t))
t = time.perf_counter(); items, m = read_window(win); print("map: %.2f s, %d controls, ~%d tokens" % (time.perf_counter() - t, len(items), len(m) // 4))
print("\n".join(m.splitlines()[:25]))
ed = next(i for i in items if i["kind"] == "edit" and i.get("value", "").startswith("old line") or i["kind"] == "edit" and "text" in i["name"].lower())
t = time.perf_counter(); act(items, ed["id"], "type", "Atlas wrote this line.\nSecond line."); got = read_back(items, ed["id"])
print("write+read back: %.2f s -> %r" % (time.perf_counter() - t, got))
print("risky guard:", [act(items, i["id"], "click") for i in items if i["kind"] == "button" and "delete" in i["name"].lower()][:1] or "no risky buttons on screen")
win.set_focus(); win.type_keys("^s"); time.sleep(0.8)
print("file now:", repr(open(path, encoding="utf-8-sig").read()))
win.close()
