"""Weights Lab, round 1: sensitivity-guided bit allocation ("rate-distortion") vs standard quantization.

1. MEASURE   how much each part of Qwen3-0.6B hurts quality when squeezed (KL vs the 8-bit reference,
             on real Python code the model was NOT calibrated on).
2. SIMULATE  predict quality of any bit mix from those measurements; pick the best mix for a size
             budget with the discrete water-filling rule (always upgrade the part with the best
             quality gain per extra byte).
3. VERIFY    build the winners for real and compare against standard Q4_K_M / Q3_K_M / Q2_K and
             llama.cpp's own automatic allocator (--target-size). Also check the simulator's predictions.
"""
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "engine" / "cpu"
REF = ROOT / "models" / "qwen3-0.6b" / "Qwen3-0.6B-Q8_0.gguf"
D = ROOT / "bench" / "wlab" / "data"
W = ROOT / "models" / "wlab"
W.mkdir(parents=True, exist_ok=True)
CALIB, EVAL = D / "calib_code.txt", D / "eval_code.txt"
KLD, IMAT = D / "ref.kld", D / "code.imatrix"
OUT = ROOT / "bench" / "wlab" / "round1-results.json"
TMP = W / "tmp.gguf"           # reused for every measurement (overwritten, never piles up)
T = ["-t", "4"]
R = json.loads(OUT.read_text()) if OUT.exists() else {}

def save():
    OUT.write_text(json.dumps(R, indent=2), encoding="utf-8")

def run(args, timeout=3600):
    p = subprocess.run([str(a) for a in args], capture_output=True, text=True, errors="replace", timeout=timeout)
    return p.returncode, p.stdout + p.stderr

def quantize(out, base_type="Q8_0", overrides=(), extra=()):
    args = [BIN / "llama-quantize.exe", "--allow-requantize", "--imatrix", IMAT]
    for o in overrides:
        args += ["--tensor-type", o]
    args += list(extra) + [REF, out, base_type]
    code, log = run(args)
    if code != 0:
        raise RuntimeError(log[-800:])
    return out.stat().st_size

def kl(model):
    code, log = run([BIN / "llama-perplexity.exe", "-m", model, "-f", EVAL, "-c", "512",
                     "--kl-divergence-base", KLD, "--kl-divergence"] + T)
    m = re.search(r"Mean\s+KLD:\s+([\d.]+)", log)
    s = re.search(r"Same top p:\s+([\d.]+)", log)
    if not m:
        raise RuntimeError(log[-800:])
    return float(m.group(1)), float(s.group(1)) if s else None

# ---------- model layout (Qwen3-0.6B: 28 layers, hidden 1024, ffn 3072, q 16x128, kv 8x128) ----------
H, F, NL = 1024, 3072, 28
PER_LAYER = {"attn_q": H * 2048, "attn_k": H * 1024, "attn_v": H * 1024, "attn_output": 2048 * H,
             "ffn_gate": H * F, "ffn_up": H * F, "ffn_down": F * H}
BANDS = {"early": range(0, 10), "middle": range(10, 19), "late": range(19, 28)}
GROUPS = {}
for t, n in PER_LAYER.items():
    for b, layers in BANDS.items():
        GROUPS[f"{t}@{b}"] = {"params": n * len(layers),
                              "pattern": r"blk\.(%s)\.%s" % ("|".join(map(str, layers)), t) + r"\.weight"}
GROUPS["token_embd"] = {"params": 151936 * H, "pattern": "token_embd"}
BPW = {"q2_k": 2.625, "q3_k": 3.4375, "q4_k": 4.5, "q5_k": 5.5, "q6_k": 6.5625, "q8_0": 8.5}
LEVELS = ["q2_k", "q3_k", "q4_k"]           # measured; q5/q6 extrapolated, q8 = reference (0)

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

# ---------- 0. reference + importance on code ----------
if not KLD.exists():
    log("reference logits"); code, l = run([BIN / "llama-perplexity.exe", "-m", REF, "-f", EVAL, "-c", "512",
                                             "--kl-divergence-base", KLD] + T)
    assert KLD.exists(), l[-500:]
if not IMAT.exists():
    log("code importance matrix"); code, l = run([BIN / "llama-imatrix.exe", "-m", REF, "-f", CALIB, "-c", "512",
                                                   "-o", IMAT] + T)
    assert IMAT.exists(), l[-500:]

# ---------- 1. MEASURE sensitivity of each group ----------
R.setdefault("sensitivity", {})
for g, info in GROUPS.items():
    for lv in LEVELS:
        key = f"{g}|{lv}"
        if key in R["sensitivity"]:
            continue
        quantize(TMP, "Q8_0", [f"{info['pattern']}={lv}"])
        R["sensitivity"][key] = kl(TMP)[0]
        log("sens", key, R["sensitivity"][key]); save()

def sens(g, t):
    """Simulator: predicted extra KL from putting group g at type t (fit log-linear in bpw)."""
    if t == "q8_0":
        return 0.0
    pts = [(BPW[l], max(R["sensitivity"][f"{g}|{l}"], 1e-7)) for l in LEVELS]
    if t in LEVELS:
        return pts[LEVELS.index(t)][1]
    xs, ys = [p[0] for p in pts], [math.log(p[1]) for p in pts]
    mx, my = sum(xs) / 3, sum(ys) / 3
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)
    slope = min(slope, -0.5)                         # quality must improve with more bits
    return math.exp(my + slope * (BPW[t] - mx))

def nbytes(g, t):
    return GROUPS[g]["params"] * BPW[t] / 8

def allocate(budget_bytes):
    """Discrete water-filling: start everything at q2_k, repeatedly buy the upgrade with the best
    KL reduction per extra byte until the budget is used."""
    order = list(BPW)
    cfg = {g: "q2_k" for g in GROUPS}
    used = sum(nbytes(g, "q2_k") for g in GROUPS)
    while True:
        best = None
        for g, t in cfg.items():
            i = order.index(t)
            if i + 1 >= len(order):
                continue
            nt = order[i + 1]
            extra = nbytes(g, nt) - nbytes(g, t)
            gain = sens(g, t) - sens(g, nt)
            if used + extra <= budget_bytes and gain > 0:
                score = gain / extra
                if best is None or score > best[0]:
                    best = (score, g, nt, extra)
        if not best:
            return cfg, used
        _, g, nt, extra = best
        cfg[g], used = nt, used + extra

# overhead = bytes in the file that are not our groups (norms, metadata)
ref_group_bytes = sum(nbytes(g, "q8_0") for g in GROUPS)
OVER = REF.stat().st_size - ref_group_bytes

# ---------- 2+3. SIMULATE + VERIFY at three budgets ----------
R.setdefault("variants", {})
for std in ["Q4_K_M", "Q3_K_M", "Q2_K"]:
    name = f"std_{std}"
    if name not in R["variants"]:
        f = W / f"{name}.gguf"
        size = quantize(f, std, extra=())
        R["variants"][name] = {"size": size, "kl_same": kl(f)}
        log(name, R["variants"][name]); save()
    budget = R["variants"][name]["size"]
    auto = f"auto_{std}"
    if auto not in R["variants"]:
        f = W / f"{auto}.gguf"
        try:
            size = quantize(f, std, extra=["--target-size", str(budget)])
            R["variants"][auto] = {"size": size, "kl_same": kl(f)}
        except Exception as e:
            R["variants"][auto] = {"error": str(e)[-300:]}
        log(auto, R["variants"][auto]); save()
    ours = f"ours_{std}"
    if ours not in R["variants"]:
        cfg, used = allocate(budget - OVER)
        pred = sum(sens(g, t) for g, t in cfg.items())
        f = W / f"{ours}.gguf"
        size = quantize(f, "Q8_0", [f"{GROUPS[g]['pattern']}={t}" for g, t in cfg.items()])
        R["variants"][ours] = {"size": size, "kl_same": kl(f), "predicted_kl": pred, "mix": cfg}
        log(ours, {k: v for k, v in R["variants"][ours].items() if k != "mix"}); save()

# ---------- speed check (writing) ----------
if "speed" not in R:
    R["speed"] = {}
    for name in ["std_Q4_K_M", "ours_Q4_K_M", "std_Q2_K", "ours_Q2_K"]:
        code, l = run([BIN / "llama-bench.exe", "-m", W / f"{name}.gguf", "-p", "0", "-n", "64", "-r", "2", "-o", "csv"] + T)
        rows = [x for x in l.splitlines() if x.startswith('"')]
        R["speed"][name] = rows[-1].split(",")[-2].strip('"') if rows else "n/a"
        log("speed", name, R["speed"][name]); save()
log("DONE")
