"""Test C: saved reading (KV cache to disk) + drafting (speculative decoding).
Uses the Qwen models already installed by Ollama. Writes bench/testC-results.json and .md
"""
import json, os, subprocess, sys, time, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BLOBS = Path(os.environ["USERPROFILE"]) / ".ollama" / "models" / "blobs"
BIG = BLOBS / "sha256-a3de86cd1c132c822487ededd47a324c50491393e6565cd14bafa40d0b8e686f"    # qwen3:8b
SMALL = BLOBS / "sha256-29d8c98fa6b098e200069bfb88b9508dc3e85586d20cba59f8dda9a808165104"  # qwen2.5-coder:1.5b
SERVER = ROOT / "engine" / "vulkan" / "llama-server.exe"
KVDIR = ROOT / "bench" / "kv"; KVDIR.mkdir(exist_ok=True)
PORT = 8090
URL = f"http://127.0.0.1:{PORT}"
results = {}

def chat(user):  # Qwen chat format, thinking switched off
    return (f"<|im_start|>user\n{user}<|im_end|>\n"
            f"<|im_start|>assistant\n<think>\n\n</think>\n\n")

def post(path, body, timeout=1800):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())

def start(extra, label):
    log = open(ROOT / "bench" / f"server-{label}.log", "w", encoding="utf-8")
    args = [str(SERVER), "-m", str(BIG), "-ngl", "0", "-t", "4", "-c", "8192", "-np", "1",
            "--port", str(PORT), "--slot-save-path", str(KVDIR)] + extra
    t0 = time.time()
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    while time.time() - t0 < 600:
        if p.poll() is not None:
            return p, None
        try:
            with urllib.request.urlopen(URL + "/health", timeout=2) as r:
                if r.status == 200:
                    return p, round(time.time() - t0, 1)
        except Exception:
            time.sleep(1)
    return p, None

def stop(p):
    p.terminate()
    try: p.wait(30)
    except Exception: p.kill()
    time.sleep(3)

def gen(prompt, n, label):
    t0 = time.time()
    r = post("/completion", {"prompt": prompt, "n_predict": n, "temperature": 0,
                             "cache_prompt": True, "id_slot": 0})
    t = r.get("timings", {})
    out = {k: t.get(k) for k in ("prompt_n", "prompt_ms", "predicted_n", "predicted_ms",
                                 "predicted_per_second", "draft_n", "draft_n_accepted")}
    out["wall_s"] = round(time.time() - t0, 1)
    out["text_head"] = r.get("content", "")[:120]
    results[label] = out
    print(label, json.dumps(out), flush=True)
    return out

def save():
    json.dump(results, open(ROOT / "bench" / "testC-results.json", "w"), indent=2)

# ---------- realistic context: a real Python source file (~2,000 tokens) ----------
code = Path(sys.base_prefix, "Lib", "json", "decoder.py").read_text(encoding="utf-8")[:8000]
CTX = f"Here is a Python file from my project:\n\n```python\n{code}\n```\n\n"
Q1 = CTX + "Question: in one sentence, what does this file do?"
Q2 = CTX + "Question: in one sentence, what is JSONDecodeError used for?"

RERUN = len(sys.argv) > 1 and sys.argv[1] in ("rerun-draft", "draft-q3")
Q3 = len(sys.argv) > 1 and sys.argv[1] == "draft-q3"
DRAFT = ROOT / "models" / "qwen3-0.6b" / "Qwen3-0.6B-Q8_0.gguf"
NOPO = ["--no-op-offload"]
if RERUN:
    results = json.load(open(ROOT / "bench" / "testC-results.json"))

# ================= PART 1: saved reading =================
def part1():
  p, load_s = start([], "part1a")
  results["part1_server_start_s"] = load_s
  gen(chat(Q1), 48, "part1_cold_read")                 # reads the whole file
  t0 = time.time()
  r = post(f"/slots/0?action=save", {"filename": "decoder_ctx.bin"})
  results["part1_save"] = {"ms": round((time.time() - t0) * 1000), "resp": r.get("timings", r),
                           "file_MB": round((KVDIR / "decoder_ctx.bin").stat().st_size / 1e6, 1)}
  print("save", results["part1_save"], flush=True)
  stop(p)                                              # engine fully closed: memory gone

  p, load_s = start([], "part1b")                      # fresh engine
  results["part1_server_restart_s"] = load_s
  t0 = time.time()
  r = post(f"/slots/0?action=restore", {"filename": "decoder_ctx.bin"})
  results["part1_restore"] = {"ms": round((time.time() - t0) * 1000), "resp": r.get("timings", r)}
  print("restore", results["part1_restore"], flush=True)
  gen(chat(Q2), 48, "part1_after_restore")             # new question, same file
  stop(p)
  save()

if not RERUN:
    part1()

# ================= PART 2: drafting =================
NEW = chat("Write a Python function that parses a CSV file of orders (id, customer, amount, date) "
           "and returns total revenue per customer, sorted descending. Include type hints and a docstring.")
small_code = code[:2400]
EDIT = chat("Return the following code unchanged except rename the class JSONDecodeError to "
            f"JsonParseError everywhere. Output only the code.\n\n```python\n{small_code}\n```")
N = 200
setups = [
    ("q3_plain_nopo", NOPO),
    ("q3_draft_gpu", NOPO + ["-md", str(DRAFT), "-devd", "Vulkan1", "-ngld", "99", "--spec-type", "draft-simple"]),
    ("q3_draft_cpu", NOPO + ["-md", str(DRAFT), "-ngld", "0", "--spec-type", "draft-simple"]),
    ("q3_draft_gpu_plus_copy", NOPO + ["-md", str(DRAFT), "-devd", "Vulkan1", "-ngld", "99", "--spec-type", "draft-simple,ngram-mod"]),
] if Q3 else [("draft_gpu_on", ["-md", str(SMALL), "-devd", "Vulkan1", "-ngld", "99", "--spec-type", "draft-simple"])] if RERUN else [
    ("plain", []),
    ("draft_gpu", ["-md", str(SMALL), "-devd", "Vulkan1", "-ngld", "99"]),
    ("copy_ngram", ["--spec-type", "ngram-mod"]),
]
for name, extra in setups:
    p, load_s = start(extra, f"part2-{name}")
    if load_s is None:
        results[f"part2_{name}"] = "FAILED TO START (see server log)"
        print(name, "failed to start", flush=True); stop(p); save(); continue
    try:
        gen(NEW, N, f"part2_{name}_newcode")
        gen(EDIT, N, f"part2_{name}_edit")
    except Exception as e:
        results[f"part2_{name}_error"] = repr(e); print(name, "error", e, flush=True)
    stop(p); save()
print("DONE", flush=True)
