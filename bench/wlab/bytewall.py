"""Byte-wall staircase + batch elasticity (Fable's first experiment).

1. STAIRCASE: the 8B brain at several sizes (speed only; requantized from Ollama's Q4_K_M, so
   quality of the smaller files is NOT meaningful here). If writing speed x file size stays ~constant,
   every byte saved becomes speed on this CPU (= bandwidth-bound). If it bends, the CPU's
   decoding work is the limit and heavy codes (lattice/IQ) won't pay off here.
2. BATCH ELASTICITY: cost of processing k tokens at once vs 1 token. If checking 8 tokens costs
   about the same as 1, draft-and-verify methods have room; if it costs ~8x, they are capped.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from atlas import config

BIN = ROOT / "engine" / "cpu"
SRC = config.brain_model()                     # Ollama qwen3:8b, Q4_K_M
W = ROOT / "models" / "wlab" / "8b"
W.mkdir(parents=True, exist_ok=True)
OUT = ROOT / "bench" / "wlab" / "bytewall-results.json"
R = json.loads(OUT.read_text()) if OUT.exists() else {}
T = ["-t", "4"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def save():
    OUT.write_text(json.dumps(R, indent=2), encoding="utf-8")


def bench(model, args):
    p = subprocess.run([str(BIN / "llama-bench.exe"), "-m", str(model), "-o", "json"] + T + args,
                       capture_output=True, text=True, errors="replace", timeout=7200)
    try:
        return json.loads(p.stdout)
    except Exception:
        raise RuntimeError((p.stdout + p.stderr)[-800:])


# ---------- 1. staircase ----------
R.setdefault("staircase", {})
for qt in ["Q4_K_M", "Q3_K_M", "IQ3_XXS", "Q2_K"]:
    if qt in R["staircase"]:
        continue
    f = SRC if qt == "Q4_K_M" else W / f"qwen3-8b-{qt}.gguf"
    if not f.exists():
        p = subprocess.run([str(BIN / "llama-quantize.exe"), "--allow-requantize", str(SRC), str(f), qt],
                           capture_output=True, text=True, errors="replace")
        if p.returncode != 0:
            R["staircase"][qt] = {"error": (p.stdout + p.stderr)[-400:]}
            log(qt, "quantize failed"); save(); continue
    rows = bench(f, ["-p", "0", "-n", "64", "-r", "3"])
    tg = rows[-1]["avg_ts"]
    gb = f.stat().st_size / 1e9
    R["staircase"][qt] = {"file_gb": round(gb, 3), "write_tok_s": round(tg, 3), "gb_per_s": round(tg * gb, 2)}
    log("staircase", qt, R["staircase"][qt]); save()

# ---------- 2. batch elasticity (Q4_K_M 8B) ----------
if "batch" not in R:
    rows = bench(SRC, ["-p", "1,2,4,8,16", "-n", "0", "-r", "3"])
    base = None
    R["batch"] = {}
    for r in rows:
        k, ts = r["n_prompt"], r["avg_ts"]
        sec = k / ts                               # time to process k tokens in one pass
        base = base or sec
        R["batch"][str(k)] = {"tok_s": round(ts, 2), "pass_seconds": round(sec, 3),
                              "cost_vs_1": round(sec / base, 2)}
        log("batch", k, R["batch"][str(k)])
    save()
log("DONE")
