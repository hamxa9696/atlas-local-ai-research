"""Knee test (R&D Round 3): the true cost of checking several words at once, and of several
parallel writers, on the 8B, at different thread settings ("stall harvesting" = use the
second hyperthread of each core, -tb 8).

A) one sequence, k new tokens in one pass (k = 1,2,3,4,6,8,16): pass time vs a real 1-token step.
B) n parallel writers (n = 1,2,4,8), 48 tokens each: total words/s vs one writer.
Uses llama-batched-bench (stock), CPU build, model already on disk. No downloads.
"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from atlas import config

BIN = ROOT / "engine" / "cpu" / "llama-batched-bench.exe"
MODEL = config.brain_model()
OUT = ROOT / "bench" / "wlab" / "knee-results.json"
R = json.loads(OUT.read_text()) if OUT.exists() else {}
SETTINGS = {"t4_tb4": ["-t", "4", "-tb", "4"], "t4_tb8": ["-t", "4", "-tb", "8"], "t8_tb8": ["-t", "8", "-tb", "8"]}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def bench(extra):
    p = subprocess.run([str(BIN), "-m", str(MODEL), "-c", "4096", "-ngl", "0", "--output-format", "jsonl"] + extra,
                       capture_output=True, text=True, errors="replace", timeout=7200)
    rows = []
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            line = re.sub(r":\s*-?(nan|inf)(\(ind\))?", ": null", line)   # 0 generated tokens -> speed is nan/inf
            rows.append(json.loads(line))
    if not rows:
        raise RuntimeError((p.stdout + p.stderr)[-800:])
    return rows


for name, th in SETTINGS.items():
    if name in R:
        continue
    log("setting", name)
    time.sleep(20)                                   # cool down between settings
    # A) pass cost for k tokens of ONE sequence (prompt-processing a k-token chunk after a 256-token context
    #    isn't available here, so we time k-token prompts; plus a real generation step from B with n=1)
    a = bench(th + ["-npp", "1,2,3,4,6,8,16", "-ntg", "0", "-npl", "1"])
    # B) parallel writers
    b = bench(th + ["-npp", "64", "-ntg", "48", "-npl", "1,2,4,8"])
    gen1 = next(r for r in b if r["pl"] == 1)
    step = gen1["t_tg"] / gen1["tg"]
    R[name] = {
        "gen_step_s": round(step, 4),
        "k_pass": {str(r["pp"]): {"s": round(r["t_pp"], 4), "vs_gen_step": round(r["t_pp"] / step, 2)} for r in a},
        "parallel": {str(r["pl"]): {"total_tok_s": round(r["speed_tg"], 2),
                                     "vs_one_writer": round(r["speed_tg"] / gen1["speed_tg"], 2)} for r in b},
    }
    log(name, json.dumps(R[name]))
    OUT.write_text(json.dumps(R, indent=2), encoding="utf-8")
log("DONE")
