#!/usr/bin/env python3
"""Atlas hardware simulator (standard library only).

What it is: a small cost model of the owner's laptop (HP ZBook 15u G6) that predicts how fast
Atlas reads prompts and writes words for a given set-up, checks itself against every speed we
measured (PROGRESS.md), searches for better set-ups, and writes a one-page viewer.

    python design/hwsim.py              calibrate + search + write design/hwsim_view.html
    python design/hwsim.py --selftest   same, plus sanity checks (exit code 1 on failure)
    python design/hwsim.py --apps-gb 5  pretend other programs use 5 GB of RAM instead of 8.5
    python design/hwsim.py --exp f.json plug in GPU-experiment results (see EXP below)
    python design/hwsim.py --membench   measure how fast this RAM really copies (heavy for ~10 s)
    python design/hwsim.py --c1         skip-neurons (C1): paper estimate vs what bench/c1bench measured here
    python design/hwsim.py --c1 --c1bench bench/c1bench-results-idle.json   same, with a newer measurement

The core law (fitted, see calibration table):
    seconds per pass = bytes streamed from RAM / RAM speed          (memory lane)
                     + tokens in pass x weights x decode cost / cores (processor)
                     + small fixed costs
The two parts ADD on this laptop with stock llama.cpp (they do not overlap), which is why a
4-bit 8B writes ~4 words/s although RAM alone would allow ~6.5.
Nothing here runs a model. It only does arithmetic.
"""
import argparse
import html
import json
import math
import random
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------- hardware profile
# "read" = read from Windows on 2026-12-05; "measured" = PROGRESS.md / bench files; "spec" = maker's data.
HW = {
    "name": "HP ZBook 15u G6",
    "cpu": "Intel Core i7-8565U, 4 cores / 8 threads, AVX2 (no AVX-512)",            # read
    "cores": 4, "threads": 8, "l1d_kb": 32, "l2_kb": 256, "l3_mb": 8,                 # read (L2 1 MB / 4 cores)
    "ghz_sustained": 2.0,   # read while benchmarks ran: 100% of nominal 1.99 GHz, i.e. NO turbo when busy for long
    "ghz_burst": 4.6,       # spec: short bursts only (first ~30 s after a rest)
    "ram_gb": 16.6, "ram_channels": 2, "ram_mts": 2400, "ram_theory_gbs": 38.4,       # read: 2 x 8 GB DDR4, 2 channels
    "dimms": "Hynix HMA81GS6CJR8N-VK + Samsung M471A1K43CB1-CTD (rated 2667, running 2400)",
    "ram_slots_max_gb": 32,                                                              # read
    "gpu": "AMD Radeon Pro WX3200, 4 GB (Vulkan; no fp16, no int-dot)",
    "vram_free_gb": 3.63,   # measured: Vulkan reports 3,464 MiB free
    "ssd": "Toshiba XG5 NVMe 512 GB",
    "ssd_write_gbs": 0.46, "ssd_read_gbs": 2.1,   # measured: 312 MB saved in 0.68 s, restored in 0.15 s
    "apps_ram_gb": 8.5,     # read tonight: RAM held by Chrome, VS Code, Claude, ChatGPT, MySQL...
    "watts": {"idle": 8.0, "cpu": 25.0, "gpu_extra": 12.0},   # ESTIMATES (atlas/config.py); battery receipt pending
}

# ----------------------------------------------------------------------------- model shapes (official configs)
MODELS = {
    "qwen3-8b": dict(L=36, d=4096, ffn=12288, q=4096, kv=1024, vocab=151936, tied=False, params_b=8.19),
    "qwen3-4b": dict(L=36, d=2560, ffn=9728, q=4096, kv=1024, vocab=151936, tied=True, params_b=4.02),
    "qwen3-0.6b": dict(L=28, d=1024, ffn=3072, q=2048, kv=1024, vocab=151936, tied=True, params_b=0.596),
    "qwen2.5-coder-1.5b": dict(L=28, d=1536, ffn=8960, q=1536, kv=256, vocab=151936, tied=True, params_b=1.54),
}
TENSORS = ["attn_q", "attn_k", "attn_v", "attn_o", "ffn_gate", "ffn_up", "ffn_down"]
PLAIN = {"attn_q": "attention: what to look for", "attn_k": "attention: labels", "attn_v": "attention: content",
         "attn_o": "attention: output", "ffn_gate": "knowledge: switch", "ffn_up": "knowledge: expand",
         "ffn_down": "knowledge: result", "head": "word chooser (output)"}


def tensor_weights(m):
    d, f, q, kv = m["d"], m["ffn"], m["q"], m["kv"]
    return {"attn_q": d * q, "attn_k": d * kv, "attn_v": d * kv, "attn_o": q * d,
            "ffn_gate": d * f, "ffn_up": d * f, "ffn_down": f * d}


def n_params(m):
    emb = m["vocab"] * m["d"]
    return m["L"] * sum(tensor_weights(m).values()) + emb * (1 if m["tied"] else 2)


def kv_bytes_per_token(m, kv_bits=16):
    return m["L"] * 2 * m["kv"] * kv_bits / 8.0


# storage formats: bits per weight in the file, "effective bits" for the quality model.
FMT_BPW = {"Q2_K": 2.625, "Q3_K": 3.4375, "Q4_K": 4.5, "Q5_K": 5.5, "Q6_K": 6.5625, "Q8_0": 8.5,
           "IQ3_XXS": 3.0625, "F16": 16.0}
FMT_EB = {"Q2_K": 2, "Q3_K": 3, "Q4_K": 4, "Q5_K": 5, "Q6_K": 6, "Q8_0": 8, "IQ3_XXS": 3, "F16": 16}
KQ = ["Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K"]

# Weights Lab round 1 (PROGRESS.md 12-05): damage (KL) when ONE group is squeezed to 2 bits, early/middle/late
# thirds of the model. Measured on Qwen3-0.6B; used for RANKING only (the 8B is usually sturdier).
DAMAGE_2BIT = {"ffn_down": (0.091, 0.050, 0.043), "ffn_up": (0.074, 0.055, 0.045), "attn_v": (0.072, 0.047, 0.027),
               "ffn_gate": (0.069, 0.032, 0.034), "attn_o": (0.057, 0.055, 0.018), "attn_q": (0.034, 0.030, 0.028),
               "attn_k": (0.033, 0.026, 0.024)}
DAMAGE_HEAD_2BIT = 0.241
DAMAGE_PER_BIT = 3.2      # measured: each extra bit cuts damage 2.5-4x
DAMAGE_SUBADD = 0.75      # measured: damages add up 16-33% less than linearly

# GPU experiments (kaggle/experiments). Defaults = each experiment's own PASS line; replace with --exp results.
EXP = {"planes_saved_bits": 0.7, "planes_compute": 1.2,     # (b) water-filling planes: bits/weight saved; kernel cost (ASSUMED)
       "pulse_pts": 5.0,                                      # (a) pulse decoding: draft acceptance points gained
       "noisefloor_pts": 3.0,                                 # (c) noise-floor acceptance: points gained
       "lora_gap_closed": 1.0, "lora_mb": 87.0,               # (d) Q3 + adapter: share of the Q3->Q4 quality gap closed
       "status": {"a": "pending", "b": "pending", "c": "pending", "d": "pending"}}

# C1 "preview-then-skip neurons". Colab (f) PASSED on quality: 48% of knowledge-layer neurons skipped at KL 0.0898
# (4-bit file: 0.0988). Its speed estimate assumed a skipped neuron saves the same share of processor work as of bytes.
# bench/c1bench measured the real kernels on this laptop: speed of the knowledge-layer part relative to stock
# (1.0 = no change, below 1 = slower). MEASURED 2026-12-05/06 WHILE A BENCHMARK SWEEP KEPT ALL 8 THREADS BUSY
# (design/C1-LAPTOP.md); geometric mean of best-of-100 and median ratios. Replace with --c1bench <results.json>.
#   paper : Colab (f)'s assumption, both lanes x (1 - saved x skip)
#   full  : what Colab (f) tested: 2-bit preview of the gate AND up rows, skipped neurons skip the rest + their column
#   gate1 : preview of the gate row only. TIMING ONLY: whether it can skip 48% at the same quality is NOT tested.
C1 = {"skip": 0.48, "saved": 2.0 / 3.0,
      "full": {"w4": 0.830, "w8": 0.990, "read": 0.723, "bytes": 0.680},
      "gate1": {"w4": 0.969, "w8": 1.121, "read": 0.835, "bytes": 0.600},
      "gpu_layer_extra": 0.25,     # ASSUMED: extra fixed time per card layer (preview + compaction dispatches). Not measured.
      "source": "bench/c1bench-results-night1.json (processor 100% busy with a benchmark sweep)"}
C1_KINDS = ("none", "paper", "full", "gate1")


def c1_speed(kind, t, k):
    """(speed factor of the processor's knowledge-layer part, byte factor on the card) for a pass of k tokens."""
    if kind == "paper":
        f = 1.0 / (1.0 - C1["saved"] * C1["skip"])
        return f, 1.0 / f
    m = C1[kind]
    w = m["w4"] + (m["w8"] - m["w4"]) * (min(8, max(4, t)) - 4) / 4.0
    if k >= 8:
        return m["read"], m["bytes"]
    return w + (m["read"] - w) * (k - 1) / 7.0, m["bytes"]


def load_c1bench(path):
    """Take the knowledge-layer speed factors from a c1bench results file (bench/c1bench/run_c1bench.py)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    got = {}
    for r in d["runs"]:
        if r["incache"] or abs(r["skip"] - C1["skip"]) > 0.011:
            continue
        slot = "read" if r["k"] >= 8 else ("w8" if r["threads"] >= 8 else "w4")
        for row in r["rows"]:
            if row["variant"] in ("full", "gate1"):
                got.setdefault((row["variant"], slot), []).extend([row["speedup_best"], row["speedup_median"]])
    for (kind, slot), v in got.items():
        C1[kind][slot] = math.exp(sum(math.log(x) for x in v) / len(v))
    C1["source"] = "%s (processor load before the run: %s%%)" % (Path(path).name, d.get("cpu_load_before_pct"))
    _AGG.clear()


# fitted parameters (start values; fit() tunes those listed in FIT_KEYS)
P0 = {
    "bw": 30.0,            # GB/s the RAM really delivers while streaming weights
    "kappa": 4.6e-11,      # core-seconds to decode+multiply one 4-bit weight (sustained clock)
    "f_q2": 0.9, "f_q3": 1.25, "f_iq3": 4.0,   # decode cost of other formats relative to Q4_K (fitted from the staircase)
    "f_q5": 1.15, "f_q6": 1.25, "f_q8": 0.8, "f_f16": 0.6,   # ASSUMED (only weak evidence: Weights Lab -6% speed)
    "t_tok": 0.0015,       # fixed seconds per written token (choosing the word)
    "ht": 1.15,            # processor gain from using all 8 threads instead of 4
    "overlap": 0.0,        # 0 = memory and processor time add up (stock engine), 1 = they fully overlap
    "t_srv": 0.02,         # extra seconds per written token inside llama-server vs the bare benchmark (cause not yet known)
    "kv_ctx": 21e-6,       # seconds per written token per token of context already in memory (attention)
    "spec_iter": 0.1,      # extra seconds per draft-and-check round in the server
    "gpu_layer": 0.00145,  # fixed seconds per layer per pass on the AMD card (driver hand-offs)
    "gpu_bw": 65.0,        # GB/s the card streams its own memory when writing
    "gpu_kappa": 5.8e-12,  # card-seconds per weight when reading many tokens at once
    "opoff_layer": 0.0039, # seconds LOST per processor layer per written token when "op offload" is on
    "opoff_batch": 1.6,    # reading speed-up of processor layers when "op offload" is on
    "xfer": 0.0005,        # seconds per pass to hand the running thought between processor and card
    "press_w": 0.45,       # writing slow-down when RAM is over-full (fitted on tonight's log)
    "press_req": 2.5,      # extra seconds per request when RAM is over-full (fitted on tonight's log)
}
FIT_KEYS = ["bw", "kappa", "f_q2", "f_q3", "f_iq3", "t_tok", "ht", "overlap", "t_srv", "kv_ctx", "spec_iter",
            "gpu_layer", "gpu_bw", "gpu_kappa", "opoff_layer", "opoff_batch", "press_w", "press_req"]
ASSUMED = {"f_q5", "f_q6", "f_q8", "f_f16", "xfer"}


def fmt_cost(P, f):
    return {"Q2_K": P["f_q2"], "Q3_K": P["f_q3"], "Q4_K": 1.0, "Q5_K": P["f_q5"], "Q6_K": P["f_q6"],
            "Q8_0": P["f_q8"], "IQ3_XXS": P["f_iq3"], "F16": P["f_f16"]}[f]


# ----------------------------------------------------------------------------- a configuration ("set-up")
def mk(**kw):
    c = dict(model="qwen3-8b", alloc="Q4_K_M", zones=None,
             ngl=0,                 # how many layers live on the AMD card (llama.cpp -ngl: output layer first, then the last layers)
             op_offload=False,      # llama.cpp default in the Vulkan build is True; Atlas uses --no-op-offload (False)
             t=4, tb=4, pin=False,  # threads for writing / for multi-token passes; pin to the 4 real cores
             draft="none", n_draft=3,   # drafter: none | cpu | gpu (Qwen3-0.6B Q8_0), tokens drafted per round
             kv_bits=16, ctx=8192, slots=1, cache_ram_mb=8192,
             reflex="gpu",          # where the small reflex model lives
             reader_split=False,    # protocol: read new prompts in a 2nd engine with op-offload, hand over via saved reading
             overlap=False, tile=16, entropy=False,          # protocols that need a new kernel (compiler)
             planes=False, pulse=False, noisefloor=False, lora_fix=False,   # depend on GPU experiments (b)(a)(c)(d)
             c1="none",             # skip-neurons kernel: none | paper | full | gate1 (see C1 above; not a search knob)
             dup_gb=0.0)            # RAM wasted by duplicate engine processes (tonight: 7 GB)
    c.update(kw)
    return c


def use_more_bits(i, n):
    return i < n // 8 or i >= 7 * n // 8 or (i - n // 8) % 3 == 2


def layer_formats(cfg):
    """Per layer {tensor: format}, plus head format and (lookup-only) embedding format. Presets follow llama.cpp."""
    m = MODELS[cfg["model"]]
    L, a = m["L"], cfg["alloc"]
    out = []
    if a == "zones":
        z = cfg["zones"]
        for i in range(L):
            out.append({t: z[t][i * 3 // L] for t in TENSORS})
        return out, z.get("head", "Q6_K"), "Q4_K"
    if a in ("Q8_0", "IQ3_XXS"):
        return [{t: a for t in TENSORS} for _ in range(L)], a, a
    for i in range(L):
        mb = use_more_bits(i, L)
        if a == "Q4_K_M":
            lf = {t: "Q4_K" for t in TENSORS}
            if mb:
                lf["attn_v"] = lf["ffn_down"] = "Q6_K"
        elif a == "Q3_K_M":
            lf = {t: "Q3_K" for t in TENSORS}
            lf["attn_v"] = "Q5_K" if i < 2 else "Q4_K"
            lf["attn_o"] = "Q4_K"
            lf["ffn_down"] = "Q5_K" if i < L // 16 else ("Q4_K" if mb else "Q3_K")
        elif a == "Q2_K":
            lf = {t: "Q2_K" for t in TENSORS}
            lf["attn_v"] = "Q4_K"
            lf["attn_o"] = lf["ffn_down"] = "Q3_K"
        else:
            raise ValueError("unknown allocation " + str(a))
        out.append(lf)
    return out, "Q6_K", {"Q4_K_M": "Q4_K", "Q3_K_M": "Q3_K", "Q2_K": "Q2_K"}[a]


_AGG = {}


def aggregate(cfg):
    """Where the weights sit and how many bytes each lane must move per pass (cached)."""
    z = cfg["zones"]
    key = (cfg["model"], cfg["alloc"], None if z is None else tuple((t, tuple(z[t])) for t in TENSORS) + (z.get("head"),),
           cfg["ngl"], cfg["planes"], cfg["entropy"], cfg["lora_fix"])
    if key in _AGG:
        return _AGG[key]
    m = MODELS[cfg["model"]]
    L, tw = m["L"], tensor_weights(m)
    fm, head_fmt, embd_fmt = layer_formats(cfg)
    ngl = max(0, min(cfg["ngl"], L + 1))
    first_gpu, head_gpu = L - max(0, ngl - 1), ngl >= 1
    cpu_n, cpu_bytes, gpu_bytes, gpu_n, dmg, body_bits, body_n = {}, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
    mlp_cpu, mlp_gpu = 0.0, 0.0     # bytes of the knowledge layers (for C1)
    for i in range(L):
        on_gpu = i >= first_gpu
        zone = i * 3 // L
        for t in TENSORS:
            f, n = fm[i][t], tw[t]
            b = n * FMT_BPW[f] / 8.0
            body_bits += n * FMT_BPW[f]
            body_n += n
            dmg += DAMAGE_2BIT[t][zone] / (L / 3.0) * DAMAGE_PER_BIT ** (2 - FMT_EB[f])
            if on_gpu:
                gpu_bytes += b
                gpu_n += n
                mlp_gpu += b if t.startswith("ffn") else 0.0
            else:
                cpu_bytes += b
                cpu_n[f] = cpu_n.get(f, 0.0) + n
                mlp_cpu += b if t.startswith("ffn") else 0.0
    head_n = m["vocab"] * m["d"]
    head_b = head_n * FMT_BPW[head_fmt] / 8.0
    dmg += DAMAGE_HEAD_2BIT * DAMAGE_PER_BIT ** (2 - FMT_EB[head_fmt])
    file_bytes = cpu_bytes + gpu_bytes + head_b + (0 if m["tied"] else head_n * FMT_BPW[embd_fmt] / 8.0)
    if head_gpu:
        gpu_bytes += head_b
        gpu_n += head_n
    else:
        cpu_bytes += head_b
        cpu_n[head_fmt] = cpu_n.get(head_fmt, 0.0) + head_n
    avg_bits = body_bits / body_n
    mlp_cpu_share, mlp_gpu_share = mlp_cpu / max(1.0, cpu_bytes), mlp_gpu / max(1.0, gpu_bytes)
    cpu_mult = 1.0          # extra processor work per weight from special protocols
    if cfg["planes"]:       # (b): read fewer bit planes when the input in front of a weight column is weak
        cpu_bytes *= max(0.3, 1 - EXP["planes_saved_bits"] / avg_bits)
        cpu_mult *= EXP["planes_compute"]
    if cfg["entropy"]:      # compressed in RAM, unpacked in registers: ~10% fewer bytes, ~6x decode work (ASSUMED;
        cpu_bytes *= 0.90   # the measured IQ3 codebook format already cost 4x and came out slower)
        cpu_mult *= 6.0
    lora_n = 0.0
    if cfg["lora_fix"]:     # (d): rank-16 repair adapter, read for every word (16-bit numbers)
        lora_n = L * 16 * sum((m["d"] + m["q"], m["d"] + m["kv"], m["d"] + m["kv"], m["q"] + m["d"],
                               3 * (m["d"] + m["ffn"])))
        share = (L - (L - first_gpu)) / float(L)
        cpu_bytes += lora_n * 2 * share
        gpu_bytes += lora_n * 2 * (1 - share)
        cpu_n["F16"] = cpu_n.get("F16", 0.0) + lora_n * share * 2
    r = dict(cpu_n=cpu_n, cpu_bytes=cpu_bytes, gpu_bytes=gpu_bytes, gpu_n=gpu_n, cpu_mult=cpu_mult,
             n_cpu_units=first_gpu + (0 if head_gpu else 1), n_gpu_units=(L - first_gpu) + (1 if head_gpu else 0),
             cpu_layer_frac=first_gpu / float(L), file_bytes=file_bytes, damage=dmg * DAMAGE_SUBADD,
             avg_bits=avg_bits, fm=fm, head_fmt=head_fmt, first_gpu=first_gpu, head_gpu=head_gpu,
             mlp_cpu_share=mlp_cpu_share, mlp_gpu_share=mlp_gpu_share)
    _AGG[key] = r
    return r


# ----------------------------------------------------------------------------- the cost model
def capacity(t, pin, P, k=1):
    """Processor capacity in 'core equivalents' (4 threads = 4.0). Below 4 threads the clock rises a little
    under the same 15 W budget (ASSUMED 1.4 / 2.5 / 3.3). Above 4, hyper-threads add the fitted 'ht' gain for
    small passes only: big reading batches are limited by the 15 W power budget (measured: no gain).
    Pinning threads to the 4 real cores is modelled as neutral (unmeasured; expected to steady, not speed up)."""
    if t <= 4:
        return {1: 1.4, 2: 2.5, 3: 3.3, 4: 4.0}[t]
    return 4.0 * (1 + ((P["ht"] - 1) if k < 32 else 0.0) * (t - 4) / 4.0)


def bw_factor(t):
    return {1: 0.45, 2: 0.75, 3: 0.92}.get(t, 1.0)   # ASSUMED: fewer threads cannot keep both memory channels busy


def pass_parts(cfg, P, k, ctx, mode="server", sample=True):
    """Seconds for ONE pass of the brain over k tokens with ctx tokens already in memory, split by cause."""
    A = aggregate(cfg)
    t = cfg["t"] if k == 1 else cfg["tb"]
    tile = cfg["tile"]
    mem = A["cpu_bytes"] / (P["bw"] * 1e9 * bw_factor(t)) * math.ceil(k / float(tile))
    wc = sum(n * fmt_cost(P, f) for f, n in A["cpu_n"].items()) * A["cpu_mult"]
    comp = k * wc * P["kappa"] / capacity(t, cfg["pin"], P, k)
    c1, gpu_bytes, gpu_layer = cfg.get("c1", "none"), A["gpu_bytes"], P["gpu_layer"]
    if c1 != "none":        # skip-neurons: the knowledge-layer share of the processor's time changes by the measured factor
        f_cpu, f_gpu = c1_speed(c1, t, k)
        mem *= 1 - A["mlp_cpu_share"] + A["mlp_cpu_share"] / f_cpu
        comp *= 1 - A["mlp_cpu_share"] + A["mlp_cpu_share"] / f_cpu
        gpu_bytes *= 1 - A["mlp_gpu_share"] + A["mlp_gpu_share"] * f_gpu     # card: bytes only (NOT measured)
        if c1 != "paper":
            gpu_layer *= 1 + C1["gpu_layer_extra"]
    opoff = cfg["op_offload"]
    if opoff and k >= 32:
        comp /= P["opoff_batch"]            # the card helps the processor layers with big batches
    w = min(1.0, P["overlap"] + (0.6 if cfg["overlap"] else 0.0))   # protocol "prefetch + big pages + tiles": ASSUMED 0.6
    hidden = w * min(mem, comp)             # processor work hidden inside memory waiting time
    t_fix = (P["t_tok"] + (P["t_srv"] if mode != "bench" else 0.0)) * (k if sample else 1)
    if opoff and k < 32:
        t_fix += P["opoff_layer"] * A["n_cpu_units"]
    t_gpu = 0.0
    if A["n_gpu_units"]:
        t_gpu = A["n_gpu_units"] * gpu_layer + max(gpu_bytes / (P["gpu_bw"] * 1e9), k * A["gpu_n"] * P["gpu_kappa"])
        if A["n_cpu_units"]:
            t_gpu += P["xfer"]
    kvf = 1.0     # 8-bit short-term memory halves its bytes (RAM, card, SSD); its speed effect is unmeasured -> neutral here
    m = MODELS[cfg["model"]]
    t_kv = k * ctx * P["kv_ctx"] * kvf * (0.25 + 0.75 * A["cpu_layer_frac"]) * (m["L"] * m["q"]) / (36 * 4096.0)
    return {"ram": mem, "cpu": comp - hidden, "gpu": t_gpu, "kv": t_kv, "fixed": t_fix}


def pass_time(cfg, P, k, ctx, mode="server", sample=True):
    return sum(pass_parts(cfg, P, k, ctx, mode, sample).values())


def write_plain(cfg, P, ctx=0, mode="server"):
    return 1.0 / pass_time(cfg, P, 1, ctx, mode)


def read_speed(cfg, P, n=512, mode="server"):
    return n / pass_time(cfg, P, n, n / 2.0, mode, sample=False)


def drafter_cfg(where, t):
    return mk(model="qwen3-0.6b", alloc="Q8_0", ngl=99 if where == "gpu" else 0, t=t, tb=t)


def per_pos_accept(a, n0=3):
    """Per-position chance q that a drafted token is right, from the logged rate a at n0-token drafts."""
    lo, hi = 0.0, 1.0
    for _ in range(40):
        q = (lo + hi) / 2
        if sum(q ** j for j in range(1, n0 + 1)) / n0 < a:
            lo = q
        else:
            hi = q
    return (lo + hi) / 2


def spec_parts(cfg, P, accept, ctx, mode="server"):
    """Draft-and-check: the 0.6B drafts n tokens, the brain checks them in ONE pass. Returns (tok/s, parts per token)."""
    n = cfg["n_draft"]
    a = min(0.999, accept + (EXP["pulse_pts"] / 100.0 if cfg["pulse"] else 0) + (EXP["noisefloor_pts"] / 100.0 if cfg["noisefloor"] else 0))
    q = per_pos_accept(a)
    tokens = 1 + sum(q ** j for j in range(1, n + 1))
    parts = pass_parts(cfg, P, 1 + n, ctx, mode)
    t_draft = pass_time(drafter_cfg(cfg["draft"], cfg["t"]), P, 1, ctx, mode)
    parts["draft"] = (n + 1) * t_draft + P["spec_iter"]
    tot = sum(parts.values())
    return tokens / tot, {k: v / tokens for k, v in parts.items()}


def write_speed(cfg, P, accept, ctx, mode="server"):
    if cfg["draft"] == "none":
        return write_plain(cfg, P, ctx, mode)
    return spec_parts(cfg, P, accept, ctx, mode)[0]


def word_parts(cfg, P, accept, ctx):
    """Seconds per written word, split by cause (for the viewer)."""
    if cfg["draft"] == "none":
        p = pass_parts(cfg, P, 1, ctx)
        p["draft"] = 0.0
        return p
    return spec_parts(cfg, P, accept, ctx)[1]


# ---- memory budget (RAM and card memory) and what over-filling costs
def memory(cfg, apps_gb=None):
    m, A = MODELS[cfg["model"]], aggregate(cfg)
    kvb = kv_bytes_per_token(m, cfg["kv_bits"])
    gpu_frac = 1 - A["cpu_layer_frac"]
    ram = A["cpu_bytes"] / 1e9 + cfg["ctx"] * kvb * (1 - gpu_frac) / 1e9 + cfg["cache_ram_mb"] / 1024.0 + 0.4 + cfg["dup_gb"]
    vram = A["gpu_bytes"] / 1e9 + cfg["ctx"] * kvb * gpu_frac / 1e9 + (0.25 if A["n_gpu_units"] else 0)
    d = MODELS["qwen3-0.6b"]
    dkv = cfg["ctx"] * kv_bytes_per_token(d) / 1e9          # one draft memory per slot, slot size = ctx / slots
    if cfg["draft"] == "cpu":
        ram += 0.64 + dkv
    elif cfg["draft"] == "gpu":
        vram += 0.64 + dkv + 0.15
    if cfg["reader_split"]:
        ram += 8192 * kvb / 1e9 + 0.3                         # the reading engine's own short-term memory
    rkv = 4096 * kv_bytes_per_token(d) / 1e9
    if cfg["reflex"] == "gpu":
        vram += 0.64 + rkv + 0.15
    else:
        ram += 0.64 + rkv
    avail = HW["ram_gb"] - (HW["apps_ram_gb"] if apps_gb is None else apps_gb) - 1.0
    return {"ram_gb": ram, "ram_avail_gb": avail, "vram_gb": vram, "vram_avail_gb": HW["vram_free_gb"] - 0.1,
            "pressure": max(0.0, min(1.0, (ram - avail) / 4.0)), "vram_ok": vram <= HW["vram_free_gb"] - 0.1}


# ---- Atlas's typical work (measured)
MIX = {"brain_share": 0.80, "reflex_share": 0.067, "noai_share": 0.133,     # Daily-10 v0.4: 12 / 1 / 2 of 15 tasks
       "calls_per_task": 4.1, "read_new": 242, "write": 71,                  # tonight's brain log: per call (31 calls)
       "ctx": 850, "accept": 0.755,                                           # tonight's log: mean context 847 tokens; accept 1515/2007
       "saved_hit": 0.0,                                                      # share of new prompt tokens found in the saved-reading library
       "reflex_read": 60, "reflex_write": 105, "noai_s": 0.1, "req_s": 0.5}


def task(cfg, P, mix=None, apps_gb=None):
    """Mean seconds and energy for one Atlas task of the measured mix."""
    mix = mix or MIX
    mem = memory(cfg, apps_gb)
    pr = mem["pressure"]
    m = MODELS[cfg["model"]]
    rd = read_speed(cfg, P, max(32, mix["read_new"]))
    hand = 0.0
    if cfg["reader_split"]:     # read in a second engine with op-offload, then move the reading over (save + restore)
        rd = max(rd, read_speed(dict(cfg, op_offload=True, ngl=0), P, max(32, mix["read_new"])))
        kb = (mix["ctx"] + mix["read_new"]) * kv_bytes_per_token(m, cfg["kv_bits"]) / 1e9
        hand = kb / HW["ssd_write_gbs"] + kb / HW["ssd_read_gbs"]
    wr = write_speed(cfg, P, mix["accept"], mix["ctx"])
    wr_plain = write_plain(cfg, P, mix["ctx"])
    hit = mix["saved_hit"]
    t_read = mix["read_new"] * (1 - hit) / rd + mix["read_new"] * hit * kv_bytes_per_token(m, cfg["kv_bits"]) / 1e9 / HW["ssd_read_gbs"]
    t_write = mix["write"] / wr * (1 + P["press_w"] * pr)
    if cfg["draft"] != "none":
        t_read += mix["read_new"] * (1 - hit) / read_speed(drafter_cfg(cfg["draft"], cfg["tb"]), P, max(32, mix["read_new"]))
    t_call = mix["req_s"] + P["press_req"] * pr + hand + t_read + t_write
    rc = drafter_cfg(cfg["reflex"], 2 if cfg["reflex"] == "cpu" else 4)
    t_reflex = 0.3 + mix["reflex_read"] / read_speed(rc, P, mix["reflex_read"]) + mix["reflex_write"] / write_plain(rc, P, 300)
    t_brain = mix["calls_per_task"] * t_call
    secs = mix["brain_share"] * t_brain + mix["reflex_share"] * t_reflex + mix["noai_share"] * mix["noai_s"]
    A = aggregate(cfg)
    w_brain = HW["watts"]["cpu"] + (HW["watts"]["gpu_extra"] if (A["n_gpu_units"] or cfg["draft"] == "gpu" or cfg["reader_split"]) else 0)
    w_reflex = HW["watts"]["idle"] + HW["watts"]["gpu_extra"] if cfg["reflex"] == "gpu" else HW["watts"]["cpu"]
    joules = mix["brain_share"] * t_brain * w_brain + mix["reflex_share"] * t_reflex * w_reflex + mix["noai_share"] * mix["noai_s"] * HW["watts"]["idle"]
    return {"task_s": secs, "brain_task_s": t_brain, "call_s": t_call, "read_tok_s": rd, "write_tok_s": wr / (1 + P["press_w"] * pr),
            "write_plain_tok_s": wr_plain, "wh_per_100": joules * 100 / 3600.0, "noai_pct": 100 * mix["noai_share"],
            "pressure": pr, "ram_gb": mem["ram_gb"], "ram_avail_gb": mem["ram_avail_gb"], "vram_gb": mem["vram_gb"],
            "vram_ok": mem["vram_ok"], "damage": A["damage"], "file_gb": A["file_bytes"] / 1e9,
            "gb_per_word": (A["cpu_bytes"] + A["gpu_bytes"]) / 1e9}


# ----------------------------------------------------------------------------- calibration against measurements
def calibration_points():
    """(name, observed, predict(P), weight, used_for_fit, source). Speeds in tok/s unless the name says otherwise."""
    B8 = mk()
    pts = []

    def add(name, obs, fn, w=1.0, fit=True, src=""):
        pts.append((name, obs, fn, w, fit, src))

    # -- writing, processor only, short benchmarks (llama-bench / llama-batched-bench)
    for obs, src in ((4.23, "Test A"), (3.82, "staircase"), (3.45, "knee t4/tb4"), (3.84, "knee t4/tb8"), (4.35, "Test C tg64")):
        add("8B 4-bit writes (4 threads) [%s]" % src, obs, lambda P: write_plain(B8, P, 0, "bench"), 0.45, True, src)
    add("8B 4-bit writes (8 threads)", 4.07, lambda P: write_plain(mk(t=8), P, 0, "bench"), 0.7, True, "knee t8/tb8")
    for a, r in (("Q3_K_M", 1.097), ("Q2_K", 1.392), ("IQ3_XXS", 0.556)):
        add("8B %s speed vs 4-bit (ratio)" % a, r,
            lambda P, a=a: write_plain(mk(alloc=a), P, 0, "bench") / write_plain(B8, P, 0, "bench"), 1.0, True, "staircase")
    c15 = mk(model="qwen2.5-coder-1.5b")
    add("1.5B writes (4 threads)", 20.18, lambda P: write_plain(c15, P, 0, "bench"), 1.0, True, "Test A")
    add("1.5B writes (8 threads)", 19.54, lambda P: write_plain(dict(c15, t=8), P, 0, "bench"), 1.0, False, "Test A")
    c06 = mk(model="qwen3-0.6b")
    add("0.6B 4-bit writes", 50.4, lambda P: write_plain(c06, P, 0, "bench"), 1.0, False, "Weights Lab")
    add("0.6B 2-bit writes", 53.2, lambda P: write_plain(dict(c06, alloc="Q2_K"), P, 0, "bench"), 1.0, False, "Weights Lab")
    # -- reading (many tokens per pass)
    add("8B reads a prompt (processor)", 12.44, lambda P: read_speed(B8, P, 512, "bench"), 1.5, True, "Test A")
    add("1.5B reads a prompt (processor; 6 s test = turbo)", 80.78, lambda P: read_speed(c15, P, 512, "bench"), 1.0, False, "Test A")
    add("1.5B reads a prompt (8 threads)", 81.52, lambda P: read_speed(dict(c15, tb=8), P, 512, "bench"), 1.0, False, "Test A")
    add("8B reads 695 tokens in the server", 12.8, lambda P: read_speed(B8, P, 695, "bench"), 1.0, False, "Test C logs")
    # -- several tokens per pass (same weights read once)
    for n, obs, fit in ((2, 5.32, False), (4, 8.36, True), (8, 8.16, False)):
        add("%d writers at once, total" % n, obs, lambda P, n=n: n / pass_time(B8, P, n, 60, "bench"), 1.0, fit, "knee (mean of 3)")
    for k, sec in ((2, 0.43), (4, 0.35), (8, 0.70), (16, 1.13)):
        add("%d-token pass, tokens per second" % k, k / sec, lambda P, k=k: k / pass_time(B8, P, k, 0, "bench", sample=False),
            1.0, False, "knee + bytewall (median of 4, noisy)")
    # -- the AMD card
    g15 = dict(c15, ngl=99)
    add("1.5B writes on the card", 18.25, lambda P: write_plain(g15, P, 0, "bench"), 1.0, True, "Test A")
    add("1.5B reads on the card", 132.19, lambda P: read_speed(g15, P, 512, "bench"), 1.0, True, "Test A")
    g06 = mk(model="qwen3-0.6b", alloc="Q8_0", ngl=99)
    add("0.6B (reflex) writes on the card", 21.6, lambda P: write_plain(g06, P, 150), 1.0, True, "reflex log tonight")
    add("0.6B reads 58-token prompts on the card (fixed cost per request not modelled)", 165.0,
        lambda P: read_speed(g06, P, 58, "bench"), 1.0, False, "reflex log tonight")
    s14, s22, o0 = mk(ngl=14, op_offload=True), mk(ngl=22, op_offload=True), mk(op_offload=True)
    add("8B split, 14 layers on card: writes", 3.68, lambda P: write_plain(s14, P, 0, "bench"), 1.0, True, "Test A")
    add("8B split, 14 layers on card: reads", 22.57, lambda P: read_speed(s14, P, 512, "bench"), 1.0, True, "Test A")
    add("8B split, 22 layers on card: writes", 4.31, lambda P: write_plain(s22, P, 0, "bench"), 1.0, False, "Test A (+-0.6)")
    add("8B split, 22 layers on card: reads", 20.18, lambda P: read_speed(s22, P, 512, "bench"), 1.0, False, "Test A (+-4.1)")
    add("8B, op-offload on, 0 layers: writes", 2.70, lambda P: write_plain(o0, P, 0, "bench"), 1.0, True, "Test C")
    add("8B, op-offload on, 0 layers: reads", 19.8, lambda P: read_speed(o0, P, 695, "bench"), 1.0, True, "Test C")
    # -- inside the server (long runs), Test C part 2
    add("server: 8B writes new code", 3.60, lambda P: write_plain(B8, P, 150), 1.0, True, "Test C")
    add("server: 8B writes an edit (longer context)", 3.43, lambda P: write_plain(B8, P, 795), 1.0, True, "Test C")
    dc, dg = mk(draft="cpu"), mk(draft="gpu")
    add("server: drafter on processor, new code", 3.95, lambda P: write_speed(dc, P, 0.7366, 150), 1.0, True, "Test C")
    def with_draft_read(c, P, a, ctx, n_prompt):      # the server's timer includes the drafter reading the prompt
        return 200.0 / (200.0 / write_speed(c, P, a, ctx) + n_prompt / read_speed(drafter_cfg(c["draft"], 4), P, max(32, n_prompt)))
    add("server: drafter on processor, edit", 4.16, lambda P: with_draft_read(dc, P, 0.9933, 795, 695), 1.0, True, "Test C")
    add("server: drafter on card, new code", 3.44, lambda P: write_speed(dg, P, 0.7031, 150), 1.0, False, "Test C")
    add("server: drafter on card, edit", 4.09, lambda P: with_draft_read(dg, P, 0.9933, 795, 695), 1.0, False, "Test C")
    # -- tonight, RAM over-full (two duplicate engines + 8 GB prompt cache): fits the two "pressure" numbers only
    tn = tonight_cfg()
    add("TONIGHT (RAM over-full): writes", 2.51, lambda P: task(tn, P)["write_tok_s"], 1.0, True, "brain log 21:00-21:20")
    add("TONIGHT (RAM over-full): reads, incl. waiting", 9.67,
        lambda P: MIX["read_new"] / (MIX["read_new"] / read_speed(tn, P, MIX["read_new"]) + MIX["req_s"] + P["press_req"] * memory(tn)["pressure"]),
        1.0, True, "brain log 21:00-21:20")
    return pts


def tonight_cfg():
    """Exactly how atlas/config.py launches the brain today, plus tonight's 7 GB of duplicate engines."""
    return mk(t=8, tb=8, draft="cpu", n_draft=3, ctx=20480, slots=5, cache_ram_mb=8192, reflex="gpu", dup_gb=7.0)


def today_cfg():
    return dict(tonight_cfg(), dup_gb=0.0)


def loss(P, pts):
    s = 0.0
    for name, obs, fn, w, fit, src in pts:
        if fit:
            s += w * math.log(fn(P) / obs) ** 2
    return s


def fit(P=None, sweeps=60):
    """Coordinate descent on the squared log error of the fit points."""
    P = dict(P or P0)
    pts = calibration_points()
    best = loss(P, pts)
    step = {k: 0.25 for k in FIT_KEYS}
    for _ in range(sweeps):
        moved = False
        for k in FIT_KEYS:
            for sgn in (1, -1):
                Q = dict(P)
                if k == "overlap":
                    Q[k] = max(0.0, min(1.0, P[k] + sgn * step[k] * 0.4))
                else:
                    Q[k] = P[k] * (1 + step[k]) ** sgn
                if k == "ht":
                    Q[k] = max(1.0, min(1.35, Q[k]))
                v = loss(Q, pts)
                if v < best - 1e-12:
                    P, best, moved = Q, v, True
                    break
            else:
                step[k] *= 0.6
        if not moved and max(step.values()) < 1e-3:
            break
    return P


def calibration_report(P):
    rows = []
    for name, obs, fn, w, used, src in calibration_points():
        pred = fn(P)
        rows.append({"name": name, "obs": obs, "pred": pred, "err_pct": 100 * (pred / obs - 1), "fit": used, "src": src})
    f = [abs(r["err_pct"]) for r in rows if r["fit"]]
    h = [abs(r["err_pct"]) for r in rows if not r["fit"]]
    return rows, {"fit_n": len(f), "fit_mean_abs_pct": sum(f) / len(f), "fit_max_pct": max(f),
                  "hold_n": len(h), "hold_mean_abs_pct": sum(h) / len(h), "hold_max_pct": max(h),
                  "hold_median_abs_pct": sorted(h)[len(h) // 2], "n_params": len(FIT_KEYS)}


def size_checks():
    out = []
    for model, alloc, gb in (("qwen3-8b", "Q4_K_M", 5.225), ("qwen3-8b", "Q3_K_M", 4.124), ("qwen3-8b", "Q2_K", 3.282),
                             ("qwen2.5-coder-1.5b", "Q4_K_M", 0.980), ("qwen3-0.6b", "Q4_K_M", 0.397), ("qwen3-0.6b", "Q8_0", 0.639)):
        g = aggregate(mk(model=model, alloc=alloc))["file_bytes"] / 1e9
        out.append((model + " " + alloc, gb, g, 100 * (g / gb - 1)))
    return out


# ----------------------------------------------------------------------------- search
# feasibility class: 0 = tonight, existing llama.cpp flags, no download · 1 = tonight + small Atlas (Python) change
# 2 = needs a download (owner OK) · 3 = needs a new kernel (compiler install) · 4 = depends on a GPU experiment
CLASS_NAME = {0: "tonight: flags only", 1: "tonight: flags + small Atlas change", 2: "needs a download (owner OK)",
              3: "needs a new kernel (compiler)", 4: "depends on a GPU experiment"}
KNOBS = [
    ("model", ["qwen3-8b", "qwen3-4b"], {"qwen3-4b": 2}),
    ("alloc", ["Q4_K_M", "Q3_K_M", "zones"], {"Q3_K_M": 2, "zones": 2}),
    ("ngl", [0, 4, 8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 37], {}),
    ("op_offload", [False, True], {}),
    ("t", [4, 8], {}), ("tb", [4, 8], {}),
    ("draft", ["none", "cpu", "gpu"], {}), ("n_draft", [2, 3, 4, 6, 8], {}),
    ("kv_bits", [16, 8], {}), ("ctx", [8192, 20480], {}),
    # the prompt cache is "saved reading in RAM": Atlas alternates prompts in slot 0 and the cache spares re-reading them.
    # Only its memory cost is modelled, not that benefit, so the search may shrink it to 1 GB but never switch it off.
    ("cache_ram_mb", [1024, 8192], {}),
    ("reflex", ["gpu", "cpu"], {}),
    ("reader_split", [False, True], {True: 1}),
    ("overlap", [False, True], {True: 3}), ("tile", [16, 32], {32: 3}), ("entropy", [False, True], {True: 3}),
    ("planes", [False, True], {True: 4}), ("pulse", [False, True], {True: 4}),
    ("noisefloor", [False, True], {True: 4}), ("lora_fix", [False, True], {True: 4}),
]
KNOB_PLAIN = {
    "model": "which brain", "alloc": "how tightly the brain is packed", "ngl": "layers moved to the graphics card",
    "op_offload": "card helps the processor layers ('op offload')", "t": "threads for writing", "tb": "threads for multi-token passes",
    "pin": "pin threads to the 4 real cores", "draft": "small model drafts ahead", "n_draft": "words drafted per round",
    "kv_bits": "precision of short-term memory", "ctx": "total short-term memory (4,096 words per slot)", "cache_ram_mb": "prompt cache kept in RAM",
    "reflex": "where the reflex model lives", "reader_split": "separate fast-reading engine + hand-over",
    "overlap": "fetch weights ahead while computing (new kernel)", "tile": "more words per weight tile when reading (new kernel)",
    "entropy": "weights compressed in RAM, unpacked on the fly (new kernel)", "planes": "read fewer bits when the signal is weak (exp. b)",
    "pulse": "brain steers the drafter (exp. a)", "noisefloor": "accept near-tie drafts (exp. c)", "lora_fix": "3-bit brain + repair add-on (exp. d)"}


def cfg_class(cfg):
    c = 0
    for name, vals, cls in KNOBS:
        c = max(c, cls.get(cfg[name], 0))
    return c


def quality_ok(cfg):
    """Same predicted quality as today's 4-bit file of the same brain (or Q3-level if the repair add-on (d) is on)."""
    ref = aggregate(mk(model=cfg["model"]))["damage"]
    lim = ref * 1.02
    if cfg["lora_fix"]:
        q3 = aggregate(mk(model=cfg["model"], alloc="Q3_K_M"))["damage"]
        lim = ref + (q3 - ref) * max(0.0, min(1.0, EXP["lora_gap_closed"])) * 1.02
    return aggregate(cfg)["damage"] <= lim


def default_zones():
    return {"attn_q": ["Q4_K"] * 3, "attn_k": ["Q4_K"] * 3, "attn_v": ["Q6_K", "Q4_K", "Q6_K"], "attn_o": ["Q4_K"] * 3,
            "ffn_gate": ["Q4_K"] * 3, "ffn_up": ["Q4_K"] * 3, "ffn_down": ["Q6_K", "Q5_K", "Q6_K"], "head": "Q6_K"}


def objective(cfg, P, apps_gb=None):
    r = task(cfg, P, apps_gb=apps_gb)
    pen = 0.0
    if not r["vram_ok"]:
        pen += 1e4 + 1e3 * (r["vram_gb"] - HW["vram_free_gb"])
    if not quality_ok(cfg):
        pen += 1e4
    if cfg["draft"] == "none" and (cfg["pulse"] or cfg["noisefloor"]):
        pen += 1e3            # these two only act through drafting
    if cfg["lora_fix"] and cfg["alloc"] == "Q4_K_M":
        pen += 1e3            # the repair add-on is pointless on the 4-bit file
    return r["task_s"] + pen, r


def mutate(cfg, rng, max_class):
    c = dict(cfg)
    if c["alloc"] == "zones" and rng.random() < 0.45:
        z = {k: (list(v) if isinstance(v, list) else v) for k, v in c["zones"].items()}
        t = rng.choice(TENSORS + ["head"])
        if t == "head":
            z["head"] = rng.choice(["Q4_K", "Q5_K", "Q6_K"])
        else:
            z[t][rng.randrange(3)] = rng.choice(KQ)
        c["zones"] = z
        return c
    name, vals, cls = rng.choice(KNOBS)
    if name in _FROZEN:
        return c
    ok = [v for v in vals if cls.get(v, 0) <= max_class and v != c[name] and (v != "qwen3-4b" or _ALLOW_4B)]
    if not ok:
        return c
    c[name] = rng.choice(ok)
    if name == "alloc":
        c["zones"] = default_zones() if c["alloc"] == "zones" else None
    return c


def polish_zones(c, P, apps_gb=None, best_v=None):
    """Greedy over a custom bit allocation: change one part in one third of the layers at a time while it helps."""
    best = c
    if best_v is None:
        best_v, _ = objective(best, P, apps_gb)
    improved = True
    while improved:
        improved = False
        for t in TENSORS + ["head"]:
            for i in ([0] if t == "head" else range(3)):
                for f in (["Q4_K", "Q5_K", "Q6_K"] if t == "head" else KQ):
                    z = {k: (list(v) if isinstance(v, list) else v) for k, v in best["zones"].items()}
                    if (z["head"] if t == "head" else z[t][i]) == f:
                        continue
                    if t == "head":
                        z["head"] = f
                    else:
                        z[t][i] = f
                    cand = dict(best, zones=z)
                    v, _ = objective(cand, P, apps_gb)
                    if v < best_v - 1e-9:
                        best, best_v, improved = cand, v, True
    return best, best_v


def anneal(P, start, max_class, iters=1500, seed=0, apps_gb=None, allow_4b=True, frozen=()):
    global _ALLOW_4B, _FROZEN
    _ALLOW_4B, _FROZEN = allow_4b, frozenset(frozen)
    rng = random.Random(seed)
    cur = dict(start)
    cur_v, _ = objective(cur, P, apps_gb)
    best, best_v = cur, cur_v
    seen = {}
    for i in range(iters):
        T = 0.08 * (1 - i / float(iters)) + 0.002
        cand = mutate(cur, rng, max_class)
        v, r = objective(cand, P, apps_gb)
        if v < cur_v or rng.random() < math.exp(-(v - cur_v) / (T * max(cur_v, 1e-9))):
            cur, cur_v = cand, v
            if v < 1e3:
                seen[cfg_id(cand)] = (v, cand)
            if v < best_v:
                best, best_v = cand, v
    improved = True                      # greedy polish: try every single-knob change
    while improved:
        improved = False
        for name, vals, cls in KNOBS:
            for val in vals:
                if cls.get(val, 0) > max_class or val == best[name] or (val == "qwen3-4b" and not allow_4b) or name in _FROZEN:
                    continue
                c = dict(best)
                c[name] = val
                if name == "alloc":
                    c["zones"] = default_zones() if val == "zones" else None
                v, _ = objective(c, P, apps_gb)
                if name == "alloc" and val == "zones":
                    c, v = polish_zones(c, P, apps_gb, v)
                if v < best_v - 1e-9:
                    best, best_v, improved = c, v, True
        if best["alloc"] == "zones":
            c, v = polish_zones(best, P, apps_gb, best_v)
            if v < best_v - 1e-9:
                best, best_v, improved = c, v, True
    seen[cfg_id(best)] = (best_v, best)
    return best, best_v, seen


_ALLOW_4B = True
_FROZEN = frozenset()


def simplify(c, base, P, apps_gb=None):
    """Undo every change that does not help, so the list of changes shows only what matters."""
    v, _ = objective(c, P, apps_gb)
    changed = True
    while changed:
        changed = False
        for name, vals, cls in KNOBS:
            if c[name] != base[name]:
                t = dict(c)
                t[name] = base[name]
                if name == "alloc":
                    t["zones"] = base["zones"]
                tv, _ = objective(t, P, apps_gb)
                if tv <= v + 1e-9:
                    c, v, changed = t, min(v, tv), True
    return c, v


def cfg_id(cfg):
    z = cfg["zones"]
    return json.dumps({k: cfg[k] for k in sorted(cfg) if k != "zones"}, sort_keys=True) + json.dumps(z, sort_keys=True)


def family(cfg):
    """Coarse description used to keep the top list varied."""
    return (cfg["model"], cfg["alloc"], cfg["ngl"] > 0, cfg["op_offload"], cfg["draft"], cfg["reader_split"],
            cfg["overlap"], cfg["planes"], cfg["pulse"], cfg["lora_fix"])


def search(P, apps_gb=None, iters=1500):
    """Top set-ups: the best of each feasibility class plus runners-up, with gains vs today's set-up."""
    base = today_cfg()
    base_v, base_r = objective(base, P, apps_gb)
    found, top = {}, []
    # one best set-up per practical category (max feasibility class, may the brain be swapped for the 4B?)
    cats = [("A. tonight, flags only", 0, False), ("B. tonight, flags + small Atlas change", 1, False),
            ("C. same 8B brain + new kernels", 3, False), ("D. same 8B brain + kernels + GPU experiments pass", 4, False),
            ("E. smaller 4B brain (2.5 GB download), flags only", 2, True)]
    # E is "flags only": the stock 4-bit file of the 4B, no custom re-pack and no Atlas change
    frozen = {"E": ("alloc", "reader_split")}
    prev = {}
    for label, max_class, allow_4b in cats:
        # the categories are nested (A inside B inside C inside D; B inside E): the winner of the smaller category is a
        # valid starting point for the larger one, so a larger category can never come out worse than a smaller one
        warm = prev.get("B" if allow_4b else "last")
        cand = None
        # the wide categories (custom bit allocations) have many local optima: restart them more often
        for seed, start in [(1, base), (2, base)] + [(3 + i, warm) for i in range(6 if max_class >= 2 else 1)]:
            if start is None:
                continue
            best, v, seen = anneal(P, start, max_class, iters, seed * 10 + max_class + (100 if allow_4b else 0), apps_gb, allow_4b,
                                   frozen.get(label[0], ()))
            found.update(seen)
            if cand is None or v < cand[0]:
                cand = (v, best)
        best, v = simplify(cand[1], base, P, apps_gb)
        cand = (v, best)
        if not allow_4b:
            prev["last"] = cand[1]
            prev[label[0]] = cand[1]
        top.append((cand[0], cand[1], label))
    top = sorted(top, key=lambda x: x[0])
    out = []
    for v, c, label in top:
        r = task(c, P, apps_gb=apps_gb)
        out.append({"cfg": c, "res": r, "class": cfg_class(c), "category": label, "gain": base_r["task_s"] / r["task_s"],
                    "changes": describe_changes(base, c), "flags": flags_for(c), "reflex_flags": reflex_flags_for(c),
                    "quality_note": "smaller brain: speed is predicted, quality must be re-tested" if c["model"] != "qwen3-8b" else ""})
    return {"base": {"cfg": base, "res": base_r}, "top": out, "n_evaluated": len(found)}


def describe_changes(base, c):
    ch = []
    for name, vals, cls in KNOBS:
        if c[name] != base[name] and not (name == "n_draft" and c["draft"] == "none"):
            ch.append("%s: %s -> %s" % (KNOB_PLAIN[name], base[name], c[name]))
    if c["alloc"] == "zones":
        ch.append("bits per part: " + ", ".join("%s %s" % (t, "/".join(x.replace("_K", "") for x in c["zones"][t])) for t in TENSORS))
    return ch


def flags_for(c):
    """llama-server flags for the brain (b12977 option names; model path left to atlas/config.py).
    -c is the TOTAL short-term memory; the engine shares it out over -np slots, so -np is chosen to keep
    today's 4,096 tokens per writing slot. -dev Vulkan1 = the AMD card (as in Test A); without it the
    Vulkan build may also place layers on the Intel graphics."""
    f = (["-dev", "Vulkan1"] if c["ngl"] > 0 else []) + [
        "-ngl", str(c["ngl"]), "-t", str(c["t"]), "-tb", str(c["tb"]), "-c", str(c["ctx"]), "-np", str(max(1, c["ctx"] // SLOT_TOKENS)),
        "--cache-ram", str(c["cache_ram_mb"])]
    if not c["op_offload"]:
        f.append("--no-op-offload")
    if c["kv_bits"] == 8:
        f += ["-fa", "on", "--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]
    if c["draft"] != "none":
        f += ["-md", "<Qwen3-0.6B-Q8_0.gguf>", "-ngld", "99" if c["draft"] == "gpu" else "0", "--spec-type", "draft-simple",
              "--spec-draft-n-max", str(c["n_draft"])]
        if c["draft"] == "gpu":
            f += ["-devd", "Vulkan1"]
    return " ".join(f)


SLOT_TOKENS = 4096      # today: -c 20480 -np 5 = 4,096 tokens per slot (slot 0 = the agent, slots 1-4 = best-of-4 candidates)


def reflex_flags_for(c):
    """Flags for the small reflex engine: REFLEX_ARGS / REFLEX_ARGS_FALLBACK in atlas/config.py."""
    return "-dev Vulkan1 -ngl 99 -c 4096 -np 1" if c["reflex"] == "gpu" else "-dev none -ngl 0 -t 2 -c 4096 -np 1"


def sensitivity(P, apps_gb=None):
    """One knob at a time from today's set-up: how much faster (+) or slower (-) the average task gets."""
    base = today_cfg()
    b = task(base, P, apps_gb=apps_gb)["task_s"]
    rows = []
    trials = [("ngl", 14), ("ngl", 20), ("op_offload", True), ("t", 4), ("tb", 4), ("draft", "none"),
              ("draft", "gpu"), ("n_draft", 6), ("kv_bits", 8), ("ctx", 8192), ("cache_ram_mb", 1024), ("reflex", "cpu"),
              ("reader_split", True), ("model", "qwen3-4b"), ("overlap", True), ("tile", 32), ("entropy", True),
              ("planes", True), ("pulse", True), ("noisefloor", True)]
    for name, val in trials:
        c = dict(base)
        c[name] = val
        r = task(c, P, apps_gb=apps_gb)
        cls = dict((n, k) for n, v, k in KNOBS)[name].get(val, 0)
        rows.append({"knob": KNOB_PLAIN[name], "to": val, "gain_pct": 100 * (b / r["task_s"] - 1), "class": cls,
                     "vram_ok": r["vram_ok"], "name": name})
    for label, mix in (("half the prompt found in saved reading", dict(MIX, saved_hit=0.5)),
                       ("twice as many tasks done with no AI", dict(MIX, noai_share=0.266, brain_share=0.667)),
                       ("context kept 3x shorter (280 tokens)", dict(MIX, ctx=280))):
        r = task(base, P, mix=mix, apps_gb=apps_gb)
        rows.append({"knob": label, "to": "", "gain_pct": 100 * (b / r["task_s"] - 1), "class": 1, "vram_ok": True, "name": "mix"})
    lean = dict(base, ctx=8192, cache_ram_mb=1024, kv_bits=8)
    r = task(lean, P, apps_gb=apps_gb)
    rows.append({"knob": "memory diet: smaller short-term memory, 1 GB cache, 8-bit", "to": "", "gain_pct": 100 * (b / r["task_s"] - 1),
                 "class": 0, "vram_ok": True, "name": "lean"})
    c = dict(base)
    r = task(c, P, apps_gb=(HW["apps_ram_gb"] if apps_gb is None else apps_gb) - 4.0)
    rows.append({"knob": "close programs: 4 GB more free RAM", "to": "", "gain_pct": 100 * (b / r["task_s"] - 1), "class": 0,
                 "vram_ok": True, "name": "apps"})
    return sorted(rows, key=lambda x: -x["gain_pct"])


# ----------------------------------------------------------------------------- roofline
def roofline(P):
    """What the hardware allows for one written word of the 8B: RAM only, processor only, both (stock), both overlapped."""
    rows = []
    for a in ("Q2_K", "Q3_K_M", "Q4_K_M"):
        c = mk(alloc=a)
        p = pass_parts(c, P, 1, 0, "bench")
        rows.append({"alloc": a, "gb_per_word": aggregate(c)["cpu_bytes"] / 1e9, "ram_only": 1 / p["ram"],
                     "cpu_only": 1 / p["cpu"], "stock": 1 / sum(p.values()), "overlapped": 1 / (max(p["ram"], p["cpu"]) + p["fixed"]),
                     "ram_share": p["ram"] / sum(p.values())})
    return rows


# ----------------------------------------------------------------------------- viewer (one self-contained HTML file)
CSS = """
:root{color-scheme:light dark}
.viz-root{--surface:#ffffff;--panel:#f6f6f4;--text:#191919;--text2:#666666;--grid:#e3e3e0;--axis:#b9b9b4;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--good:#006c10;--bad:#dc3c3d;--neg:#ec4647;
--b2:#84b9f3;--b3:#519ced;--b4:#257de0;--b5:#1b64be;--b6:#0f4a96;--b8:#0e3d7e;
font:15px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color:var(--text);background:var(--surface);max-width:1080px;margin:0 auto;padding:24px 20px 60px}
@media (prefers-color-scheme: dark){.viz-root{--surface:#191919;--panel:#232323;--text:#efefef;--text2:#9c9c9c;--grid:#333333;--axis:#555555;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--good:#0aac23;--bad:#eb6263;--neg:#eb6263;
--b2:#1757ac;--b3:#2370cd;--b4:#338ced;--b5:#6aabf1;--b6:#9dc8f7;--b8:#cce3fd}}
body{margin:0;background:#fff}@media (prefers-color-scheme: dark){body{background:#191919}}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:38px 0 4px}p{margin:6px 0 10px;max-width:78ch}
.sub{color:var(--text2)}.tiles{display:flex;gap:12px;flex-wrap:wrap;margin:16px 0}
.tile{background:var(--panel);border-radius:10px;padding:12px 16px;min-width:190px;flex:1}
.tile b{display:block;font-size:26px;line-height:1.2}.tile span{color:var(--text2);font-size:13px}
svg{display:block;max-width:100%;height:auto}svg text{fill:var(--text);font:12px system-ui,sans-serif}svg .t2{fill:var(--text2)}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:8px 0}th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--grid);vertical-align:top}
th{color:var(--text2);font-weight:600}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.badge{display:inline-block;border:1px solid var(--axis);border-radius:10px;padding:0 8px;font-size:12px;white-space:nowrap}
.legend{display:flex;gap:14px;flex-wrap:wrap;font-size:13px;color:var(--text2);margin:6px 0}
.legend i{display:inline-block;width:11px;height:11px;border-radius:3px;margin-right:5px;vertical-align:-1px}
details{margin:8px 0}summary{cursor:pointer;color:var(--text2)}code{font-size:12.5px;word-break:break-all}
.note{background:var(--panel);border-radius:10px;padding:10px 14px;margin:12px 0}
.tw{overflow-x:auto}
"""
SEG = [("ram", "fetching weights from RAM", "--s1"), ("cpu", "processor maths", "--s2"), ("gpu", "graphics card", "--s3"),
       ("kv", "re-reading the context", "--s4"), ("draft", "drafting ahead", "--s5"), ("fixed", "fixed overheads", "--s6")]
BITCOL = {"Q2_K": "--b2", "Q3_K": "--b3", "Q4_K": "--b4", "Q5_K": "--b5", "Q6_K": "--b6", "Q8_0": "--b8"}


def esc(s):
    return html.escape(str(s))


def svg_roofline(P, cal_rows, top, base):
    W, H, L, R, T, B = 760, 380, 62, 150, 16, 46
    x0, x1, y0, y1 = math.log(0.25), math.log(6.5), math.log(1.5), math.log(70)

    def X(g):
        return L + (math.log(g) - x0) / (x1 - x0) * (W - L - R)

    def Y(s):
        return H - B - (math.log(s) - y0) / (y1 - y0) * (H - T - B)
    o = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Roofline: words per second against gigabytes read per word">' % (W, H)]
    for s in (2, 4, 8, 16, 32, 64):
        o.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="var(--grid)"/><text class="t2" x="%d" y="%.1f" text-anchor="end">%d</text>' % (L, W - R, Y(s), Y(s), L - 8, Y(s) + 4, s))
    for g in (0.3, 0.5, 1, 2, 3, 5):
        o.append('<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="var(--grid)"/><text class="t2" x="%.1f" y="%d" text-anchor="middle">%s</text>' % (X(g), X(g), T, H - B, X(g), H - B + 16, g))
    o.append('<text class="t2" x="%d" y="%d" text-anchor="middle">gigabytes the processor must fetch from RAM for ONE word</text>' % ((L + W - R) // 2, H - 8))
    o.append('<text class="t2" transform="translate(14 %d) rotate(-90)" text-anchor="middle">words per second</text>' % ((T + H - B) // 2))
    k8 = sum(n * fmt_cost(P, f) for f, n in aggregate(mk())["cpu_n"].items()) * P["kappa"] / 4.0
    gs = [0.25 * (6.5 / 0.25) ** (i / 60.0) for i in range(61)]

    def path(fn, col, dash=""):
        d = " ".join("%s%.1f %.1f" % ("M" if i == 0 else "L", X(g), Y(max(1.5, min(70, fn(g))))) for i, g in enumerate(gs))
        return '<path d="%s" fill="none" stroke="var(%s)" stroke-width="2" %s/>' % (d, col, 'stroke-dasharray="5 4"' if dash else "")
    o.append(path(lambda g: P["bw"] / g, "--s1", "d"))
    o.append(path(lambda g: 1 / (g / P["bw"] + k8 * g / 4.875 + P["t_tok"]), "--s2"))
    o.append('<text x="%.1f" y="%.1f">RAM limit alone (%.0f GB/s)</text>' % (X(1.15), Y(P["bw"] / 1.15) - 8, P["bw"]))
    o.append('<text x="%.1f" y="%.1f">what stock llama.cpp gets:</text><text x="%.1f" y="%.1f">RAM time + processor time</text>' % (X(0.27), Y(15.5), X(0.27), Y(15.5) + 14))
    pts = [("8B 4-bit", mk(), 4.23, (-2, 23, "start")), ("8B 3-bit", mk(alloc="Q3_K_M"), 4.23 * 1.097, (-4, 23, "end")),
           ("8B 2-bit", mk(alloc="Q2_K"), 4.23 * 1.392, (-13, 5, "end")),
           ("1.5B", mk(model="qwen2.5-coder-1.5b"), 20.18, (12, 5, "start")), ("0.6B", mk(model="qwen3-0.6b"), 50.4, (12, 5, "start"))]
    for name, c, obs, (dx, dy, anchor) in pts:
        g = aggregate(c)["cpu_bytes"] / 1e9
        pred = write_plain(c, P, 0, "bench")
        o.append('<circle cx="%.1f" cy="%.1f" r="5" fill="var(--text)" stroke="var(--surface)" stroke-width="2"><title>%s: measured %.1f words/s, model says %.1f</title></circle>' % (X(g), Y(obs), esc(name), obs, pred))
        o.append('<circle cx="%.1f" cy="%.1f" r="8" fill="none" stroke="var(--s2)" stroke-width="2"><title>%s: model %.1f words/s</title></circle>' % (X(g), Y(pred), esc(name), pred))
        o.append('<text x="%.1f" y="%.1f" text-anchor="%s">%s</text>' % (X(g) + dx, Y(min(obs, pred) if dy > 0 else max(obs, pred)) + dy, anchor, esc(name)))
    lx = W - R + 14
    o.append('<circle cx="%d" cy="30" r="5" fill="var(--text)"/><text x="%d" y="34">measured</text>' % (lx, lx + 10))
    o.append('<circle cx="%d" cy="52" r="7" fill="none" stroke="var(--s2)" stroke-width="2"/><text x="%d" y="56">model</text>' % (lx, lx + 12))
    o.append('<line x1="%d" x2="%d" y1="76" y2="76" stroke="var(--s1)" stroke-width="2" stroke-dasharray="5 4"/><text x="%d" y="80">RAM limit</text>' % (lx - 6, lx + 8, lx + 12))
    o.append("</svg>")
    return "".join(o)


def svg_calibration(rows):
    W, rowh, L, R = 760, 20, 330, 70
    H = 34 + rowh * len(rows)
    cx, half = L + (W - L - R) / 2.0, (W - L - R) / 2.0

    def X(e):
        return cx + max(-40, min(40, e)) / 40.0 * half
    o = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Model error for every measured number">' % (W, H)]
    for e in (-40, -20, 0, 20, 40):
        o.append('<line x1="%.1f" x2="%.1f" y1="22" y2="%d" stroke="var(%s)"/><text class="t2" x="%.1f" y="14" text-anchor="middle">%+d%%</text>' % (X(e), X(e), H - 6, "--axis" if e == 0 else "--grid", X(e), e))
    for i, r in enumerate(rows):
        y = 32 + i * rowh
        o.append('<text x="%d" y="%d" text-anchor="end">%s</text>' % (L - 10, y + 4, esc(r["name"][:52])))
        o.append('<line x1="%.1f" x2="%.1f" y1="%d" y2="%d" stroke="var(--s1)" stroke-width="2"/>' % (cx, X(r["err_pct"]), y, y))
        fill = "var(--s1)" if r["fit"] else "var(--surface)"
        o.append('<circle cx="%.1f" cy="%d" r="5" fill="%s" stroke="var(--s1)" stroke-width="2"><title>%s: measured %.3g, model %.3g (%+.0f%%) - %s</title></circle>' % (
            X(r["err_pct"]), y, fill, esc(r["name"]), r["obs"], r["pred"], r["err_pct"], "used to tune the model" if r["fit"] else "held back as a check"))
        o.append('<text class="t2" x="%d" y="%d" text-anchor="end">%+.0f%%</text>' % (W - 8, y + 4, r["err_pct"]))
    o.append("</svg>")
    return "".join(o)


def svg_wordtime(P, entries):
    W, rowh, L, R = 760, 34, 250, 80
    H = 16 + rowh * len(entries)
    mx = max(sum(p.values()) for _, p in entries) * 1.02
    o = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Where the time for one written word goes">' % (W, H)]
    for i, (name, p) in enumerate(entries):
        y, x = 8 + i * rowh, float(L)
        o.append('<text x="%d" y="%d" text-anchor="end">%s</text>' % (L - 10, y + 15, esc(name[:36])))
        for key, label, col in SEG:
            w = p.get(key, 0.0) / mx * (W - L - R)
            if w <= 0.3:
                continue
            o.append('<rect x="%.1f" y="%d" width="%.1f" height="20" rx="3" fill="var(%s)"><title>%s: %.0f ms per word (%.0f%%)</title></rect>' % (
                x, y, max(0.5, w - 2), col, esc(label), 1000 * p[key], 100 * p[key] / sum(p.values())))
            x += w
        o.append('<text x="%.1f" y="%d">%.0f ms</text>' % (x + 6, y + 15, 1000 * sum(p.values())))
    o.append("</svg>")
    return "".join(o)


def svg_weightmap(cfg):
    A = aggregate(cfg)
    m = MODELS[cfg["model"]]
    L, cw, ch, X0, Y0 = m["L"], 17, 15, 170, 20
    rows = TENSORS + ["head"]
    W, H = X0 + (L + 2) * cw + 10, Y0 + len(rows) * ch + 26
    o = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Weight map">' % (W, H),
         '<defs><pattern id="h" width="5" height="5" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="5" stroke="var(--surface)" stroke-width="2.2"/></pattern></defs>']
    o.append('<text class="t2" x="%d" y="12">layer 1</text><text class="t2" x="%d" y="12" text-anchor="end">layer %d</text>' % (X0, X0 + L * cw, L))
    for j, t in enumerate(rows):
        y = Y0 + j * ch
        o.append('<text x="%d" y="%d" text-anchor="end">%s</text>' % (X0 - 8, y + 11, esc(PLAIN[t])))
        if t == "head":
            f, gpu = A["head_fmt"], A["head_gpu"]
            o.append(cell(X0, y, L * cw - 2, ch - 2, f, gpu, "word chooser"))
            continue
        for i in range(L):
            o.append(cell(X0 + i * cw, y, cw - 2, ch - 2, A["fm"][i][t], i >= A["first_gpu"], "layer %d, %s" % (i + 1, PLAIN[t])))
    o.append("</svg>")
    return "".join(o)


def cell(x, y, w, h, f, gpu, label):
    s = '<rect x="%d" y="%d" width="%d" height="%d" rx="2" fill="var(%s)"><title>%s: %s bits per weight, on the %s</title></rect>' % (
        x, y, w, h, BITCOL.get(f, "--b4"), esc(label), FMT_BPW[f], "graphics card" if gpu else "processor (RAM)")
    if gpu:
        s += '<rect x="%d" y="%d" width="%d" height="%d" rx="2" fill="url(#h)" pointer-events="none"/>' % (x, y, w, h)
    return s


def svg_sensitivity(rows):
    W, rowh, L, R = 760, 22, 380, 60
    H = 36 + rowh * len(rows)
    mx = max(10.0, max(abs(r["gain_pct"]) for r in rows))
    zero = L + (W - L - R) * 0.3

    def X(v):
        return zero + v / mx * (W - R - zero) if v >= 0 else zero + v / (0.42 * mx) * (zero - (L - 36))
    o = ['<svg viewBox="0 0 %d %d" role="img" aria-label="Which knob matters most">' % (W, H)]
    o.append('<line x1="%.1f" x2="%.1f" y1="22" y2="%d" stroke="var(--axis)"/>' % (zero, zero, H - 4))
    o.append('<text class="t2" x="%.1f" y="15" text-anchor="start">faster &#8594;</text><text class="t2" x="%.1f" y="15" text-anchor="end">&#8592; slower</text>' % (zero + 6, zero - 6))
    for i, r in enumerate(rows):
        y = 30 + i * rowh
        lab = r["knob"] + ("" if r["to"] == "" else " = " + str(r["to"]))
        o.append('<text x="%d" y="%d" text-anchor="end">%s</text>' % (L - 44, y + 12, esc(lab[:58])))
        v = max(-mx * 0.42, r["gain_pct"])
        x1, x2 = sorted((zero, X(v)))
        col = "--s1" if r["gain_pct"] >= 0 else "--neg"
        o.append('<rect x="%.1f" y="%d" width="%.1f" height="14" rx="3" fill="var(%s)"><title>%s: average task %+.0f%% %s (%s)</title></rect>' % (
            x1, y, max(1.0, x2 - x1), col, esc(lab), abs(r["gain_pct"]), "faster" if r["gain_pct"] >= 0 else "slower", CLASS_NAME[r["class"]]))
        o.append('<text x="%.1f" y="%d" text-anchor="start">%+.0f%%%s</text>' % (x2 + 6 if r["gain_pct"] >= 0 else zero + 6, y + 12, r["gain_pct"],
                                                                           "" if r["vram_ok"] else (" (needs set-up A)" if r["name"] == "ngl" else " (does not fit on the card)")))
    o.append("</svg>")
    return "".join(o)


def write_view(P, rows, summ, res, sens, roof, path):
    base, top = res["base"], res["top"]
    b = base["res"]
    best_tonight = next((t for t in top if t["class"] <= 1), top[0])
    o = ['<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">',
         "<title>Atlas hardware simulator</title><style>%s</style></head><body><div class=\"viz-root\">" % CSS]
    o.append("<h1>Atlas on this laptop: what the hardware allows</h1>")
    o.append('<p class="sub">%s &middot; %s &middot; 16 GB RAM (2 memory lanes) &middot; %s. Made by <code>design/hwsim.py</code> on %s. '
             'Every number is a prediction from a model tuned on our own measurements; nothing was run to make this page.</p>' % (
                 esc(HW["name"]), esc(HW["cpu"]), esc(HW["gpu"]), time.strftime("%Y-%m-%d %H:%M")))
    o.append('<div class="tiles">')
    o.append('<div class="tile"><b>%.1f words/s</b><span>writing today, as launched (RAM over-full, drafting on); %.1f plain on a free laptop</span></div>' % (b["write_tok_s"], b["write_plain_tok_s"]))
    o.append('<div class="tile"><b>%.1f words/s</b><span>reading new text today</span></div>' % b["read_tok_s"])
    o.append('<div class="tile"><b>%.2f&times; faster</b><span>best set-up we can try tonight, average task (%.0f s &#8594; %.0f s)</span></div>' % (best_tonight["gain"], b["task_s"], best_tonight["res"]["task_s"]))
    o.append('<div class="tile"><b>&plusmn;%.0f%%</b><span>typical model error on %d tuned numbers (&plusmn;%.0f%% on %d held-back checks)</span></div>' % (
        summ["fit_mean_abs_pct"], summ["fit_n"], summ["hold_mean_abs_pct"], summ["hold_n"]))
    o.append("</div>")
    r4 = [r for r in roof if r["alloc"] == "Q4_K_M"][0]
    o.append("<h2>1. The roofline: why the brain writes about 4 words a second</h2>")
    o.append("<p>For every word, the processor must fetch the whole brain from RAM (%.1f GB for the 8B) and do the maths on it. "
             "RAM alone would allow %.1f words/s; the maths alone %.1f. With the stock engine the two take turns instead of overlapping, "
             "so we get %.1f. Fetching is %.0f%% of the time, maths %.0f%%. Fewer gigabytes per word moves a point left and up along the orange line; "
             "only a new kernel can lift the line itself towards the dashed one.</p>" % (
                 r4["gb_per_word"], r4["ram_only"], r4["cpu_only"], r4["stock"], 100 * r4["ram_share"], 100 * (1 - r4["ram_share"])))
    o.append(svg_roofline(P, rows, top, base))
    o.append("<h2>2. Is the model honest? Every measured number against the model</h2>")
    o.append('<p>Each dot is one number we measured on this laptop. Its distance from the middle line is the model\'s error. '
             'Filled dots tuned the model (%d numbers, %d knobs); hollow dots were held back as a check. Repeats of the same test differ by about &plusmn;10%% from run to run, so that is the best any model can do.</p>' % (summ["fit_n"], summ["n_params"]))
    o.append('<div class="legend"><span><i style="background:var(--s1)"></i>used to tune</span><span><i style="border:2px solid var(--s1);box-sizing:border-box"></i>held back as a check</span></div>')
    o.append(svg_calibration(rows))
    o.append("<details><summary>Same numbers as a table</summary><table><tr><th>What was measured</th><th class=n>measured</th><th class=n>model</th><th class=n>error</th><th>role</th><th>source</th></tr>")
    for r in rows:
        o.append("<tr><td>%s</td><td class=n>%.3g</td><td class=n>%.3g</td><td class=n>%+.0f%%</td><td>%s</td><td>%s</td></tr>" % (
            esc(r["name"]), r["obs"], r["pred"], r["err_pct"], "tune" if r["fit"] else "check", esc(r["src"])))
    o.append("</table></details>")
    o.append("<h2>3. Where the time for one written word goes</h2>")
    o.append('<p>Today\'s set-up against the best set-ups found. Shorter is faster.</p><div class="legend">%s</div>' % "".join(
        '<span><i style="background:var(%s)"></i>%s</span>' % (c, esc(l)) for k, l, c in SEG))
    entries = [("today", word_parts(base["cfg"], P, MIX["accept"], MIX["ctx"]))]
    for i, t in enumerate(top):
        entries.append(("#%d %s" % (i + 1, t["category"][:32]), word_parts(t["cfg"], P, MIX["accept"], MIX["ctx"])))
    o.append(svg_wordtime(P, entries))
    o.append("<h2>4. The five best set-ups</h2>")
    o.append("<p>Average task = Atlas's measured mix: %.0f%% brain tasks (%.1f brain calls, each reading %d new tokens and writing %d), %.0f%% reflex, %.0f%% no AI at all. "
             "Other programs are assumed to hold %.1f GB of RAM, as they did tonight.</p>" % (
                 100 * MIX["brain_share"], MIX["calls_per_task"], MIX["read_new"], MIX["write"], 100 * MIX["reflex_share"], 100 * MIX["noai_share"], HW["apps_ram_gb"]))
    o.append("<table><tr><th>#</th><th>Set-up</th><th class=n>writes</th><th class=n>reads</th><th class=n>avg task</th><th class=n>vs today</th><th class=n>energy / 100 tasks</th><th>Can we try it?</th></tr>")
    o.append("<tr><td></td><td>today (as launched by atlas/config.py)</td><td class=n>%.1f w/s</td><td class=n>%.1f w/s</td><td class=n>%.0f s</td><td class=n>1.00&times;</td><td class=n>%.0f Wh</td><td></td></tr>" % (
        b["write_tok_s"], b["read_tok_s"], b["task_s"], b["wh_per_100"]))
    for i, t in enumerate(top):
        r = t["res"]
        o.append("<tr><td>%d</td><td><b>%s</b><br>%s%s<br><code>brain engine: %s</code><br><code>reflex engine: %s</code></td><td class=n>%.1f w/s</td><td class=n>%.1f w/s</td><td class=n>%.0f s</td><td class=n>%.2f&times;</td><td class=n>%.0f Wh</td><td><span class=badge>%s</span></td></tr>" % (
            i + 1, esc(t["category"] + ": " + short_name(t)), esc("; ".join(t["changes"])), ("<br><i>" + esc(t["quality_note"]) + "</i>") if t["quality_note"] else "",
            esc(t["flags"]), esc(t["reflex_flags"]), r["write_tok_s"], r["read_tok_s"], r["task_s"], t["gain"], r["wh_per_100"], esc(CLASS_NAME[t["class"]])))
    o.append("</table>")
    o.append("<p class=sub>Reading the flags: -c is the total short-term memory, shared out over -np writing slots of 4,096 words each. "
             "Two slots = one writer plus a spare, which is how Atlas ran tonight (only slot 0 was used). Writing 4 candidates at once "
             "(ATLAS_K=4) needs 5 slots, about 1.1 GB more RAM per extra slot. -dev Vulkan1 is the AMD card.</p>")
    o.append("<h2>5. Weight maps: how many bits each part gets, and where it lives</h2>")
    o.append('<p>Each small square is one part of one layer. Darker (in light mode) = more bits kept per number. Striped = lives on the graphics card; plain = lives in RAM and is fetched by the processor for every word.</p>')
    o.append('<div class="legend">%s<span><i style="background:repeating-linear-gradient(45deg,var(--b4) 0 3px,var(--surface) 3px 5px)"></i>on the graphics card</span></div>' % "".join(
        '<span><i style="background:var(%s)"></i>%s bits</span>' % (BITCOL[f], FMT_BPW[f]) for f in ("Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_0")))
    o.append("<p><b>today</b></p>" + svg_weightmap(base["cfg"]))
    for i, t in enumerate(top):
        o.append("<p><b>#%d %s</b> &mdash; %s</p>" % (i + 1, esc(t["category"]), esc(short_name(t))) + svg_weightmap(t["cfg"]))
    o.append("<h2>6. Which knob matters most</h2>")
    o.append("<p>One change at a time, starting from today's set-up. Bars to the right make the average task faster. Hover a bar to see whether it can be tried tonight. "
             "'Needs set-up A' means the change only fits on the graphics card together with the other changes of set-up A in section 4 "
             "(reflex model moved to the processor, smaller short-term memory). Several memory rows show 0% on their own: RAM is so over-full today "
             "that no single change ends the shortage; together (the 'memory diet' row) they do.</p>")
    o.append(svg_sensitivity(sens))
    o.append("<details><summary>Same numbers as a table</summary><table><tr><th>Change</th><th class=n>average task</th><th>Can we try it?</th></tr>")
    for r in sens:
        o.append("<tr><td>%s%s</td><td class=n>%+.0f%%</td><td>%s%s</td></tr>" % (esc(r["knob"]), "" if r["to"] == "" else " = " + esc(r["to"]), r["gain_pct"],
                                                                         esc(CLASS_NAME[r["class"]]), "" if r["vram_ok"] else " (does not fit on the card as is)"))
    o.append("</table></details>")
    o.append('<div class="note"><b>What is measured and what is assumed.</b> Measured: all speeds in section 2, RAM and card sizes, saved-reading file size (147 KB per token) and speed. '
             'Assumed (no measurement yet): the gain of new kernels (overlap 0.6), the cost of the planes kernel (x1.2), and watts (25 W processor, +12 W card). '
             'Never measured, so given no credit at all: any speed-up from 8-bit short-term memory or from pinning threads. '
             'Thin evidence: the cost of over-full RAM comes from a single evening of logs; splitting layers with "op offload" off is extrapolated; everything about the 4B brain is extrapolated; '
             'the benefit of the prompt cache is not modelled (only its memory). '
             'GPU-experiment knobs use each experiment\'s PASS line until real results are plugged in with <code>--exp</code>. Bit-allocation quality comes from the 0.6B sensitivity map and is a ranking aid, not a promise.</div>')
    o.append("</div></body></html>")
    page = "".join(o).replace("<table>", '<div class="tw"><table>').replace("</table>", "</table></div>")
    Path(path).write_text(page, encoding="utf-8")
    return path


def short_name(t):
    c = t["cfg"]
    bits = []
    bits.append("4B brain" if c["model"] == "qwen3-4b" else "8B brain")
    if c["alloc"] != "Q4_K_M":
        bits.append("re-packed (%s)" % ("custom bits" if c["alloc"] == "zones" else c["alloc"]))
    if c["ngl"]:
        bits.append("%d layers on card" % min(c["ngl"], MODELS[c["model"]]["L"] + 1))
    if c["op_offload"]:
        bits.append("op-offload on")
    if c["reader_split"]:
        bits.append("fast-reading engine")
    bits.append({"none": "no drafter", "cpu": "drafter x%d" % c["n_draft"], "gpu": "card drafter x%d" % c["n_draft"]}[c["draft"]])
    for k, lab in (("overlap", "overlap kernel"), ("tile", None), ("planes", "bit planes"), ("pulse", "pulse"), ("noisefloor", "noise-floor"),
                   ("lora_fix", "repair add-on"), ("entropy", "in-RAM compression")):
        if k == "tile":
            if c["tile"] != 16:
                bits.append("32-word tiles")
        elif c[k]:
            bits.append(lab)
    return ", ".join(bits)


# ----------------------------------------------------------------------------- memory speed probe (NOT run by --selftest)
def _mem_worker(q, mb, reps):
    b = bytearray(mb << 20)
    t = time.perf_counter()
    for _ in range(reps):
        bytes(b)                       # one straight copy: reads mb, writes mb
    q.put(reps * len(b) / (time.perf_counter() - t) / 1e9)


def membench(mb=256, reps=8):
    """How many GB/s can 1, 2 and 4 workers copy? Bytes on the memory lanes are 2-3x the copied figure
    (read + write, sometimes + a read-before-write). Uses up to 2 GB of RAM for a few seconds."""
    import multiprocessing as mp
    for n in (1, 2, 4):
        q = mp.Queue()
        ps = [mp.Process(target=_mem_worker, args=(q, mb, reps)) for _ in range(n)]
        for x in ps:
            x.start()
        tot = sum(q.get() for _ in ps)
        for x in ps:
            x.join()
        print("%d worker(s): %.1f GB/s copied = %.1f-%.1f GB/s on the memory lanes (the simulator's fitted RAM speed is 24 GB/s)" % (
            n, tot, 2 * tot, 3 * tot))


# ----------------------------------------------------------------------------- command line
def load_exp(path):
    """Plug GPU-experiment results into the simulator. Accepts either our own keys (EXP) or the notebooks' results.json:
    (a) summary.pulse_vs_control_accept_points_k4 -> pulse_pts · (b) realized.cond[*].saved_bits near 3 bits -> planes_saved_bits
    (c) held_out.*.gain_pts (best with fid_loss_pts <= 0.1) -> noisefloor_pts · (d) gap_closed -> lora_gap_closed, adapter_mb -> lora_mb."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    for k in ("planes_saved_bits", "planes_compute", "pulse_pts", "noisefloor_pts", "lora_gap_closed", "lora_mb"):
        if k in d:
            EXP[k] = float(d[k])
    v = d.get("verdict", "")
    if "summary" in d and "pulse_vs_control_accept_points_k4" in d["summary"]:
        EXP["pulse_pts"] = max(0.0, float(d["summary"]["pulse_vs_control_accept_points_k4"]))
        EXP["status"]["a"] = v or "loaded"
    if "realized" in d:
        best = None
        for kind in d["realized"].values():
            for r in kind:
                if best is None or abs(r["bits"] - 3.0) < abs(best["bits"] - 3.0) or (abs(r["bits"] - 3.0) == abs(best["bits"] - 3.0) and r["saved_bits"] > best["saved_bits"]):
                    best = r
        if best:
            EXP["planes_saved_bits"] = max(0.0, float(best["saved_bits"]))
            EXP["status"]["b"] = v or "loaded"
    if "held_out" in d:
        ok = [r["gain_pts"] for r in d["held_out"].values() if r.get("fid_loss_pts", 9) <= 0.1]
        EXP["noisefloor_pts"] = max(ok) if ok else 0.0
        EXP["status"]["c"] = v or "loaded"
    if "gap_closed" in d:
        EXP["lora_gap_closed"] = max(0.0, min(1.0, float(d["gap_closed"])))
        EXP["lora_mb"] = float(d.get("adapter_mb", EXP["lora_mb"]))
        EXP["status"]["d"] = v or "loaded"
    _AGG.clear()


def run(apps_gb=None, iters=1500, quiet=False):
    P = fit()
    rows, summ = calibration_report(P)
    res = search(P, apps_gb, iters)
    sens = sensitivity(P, apps_gb)
    roof = roofline(P)
    if not quiet:
        print_report(P, rows, summ, res, sens, roof)
    return P, rows, summ, res, sens, roof


def print_report(P, rows, summ, res, sens, roof):
    print("=== fitted hardware constants ===")
    for k in sorted(P):
        print("  %-12s %-10.4g %s" % (k, P[k], "(ASSUMED, not fitted)" if k in ASSUMED else ""))
    print("=== file-size check (model shape x bits vs real files) ===")
    for name, gb, g, e in size_checks():
        print("  %-28s real %.3f GB  model %.3f GB  %+.1f%%" % (name, gb, g, e))
    print("=== calibration: measured vs model ===")
    for r in rows:
        print("  %-52s meas %8.3g  model %8.3g  %+6.1f%%  %s" % (r["name"][:52], r["obs"], r["pred"], r["err_pct"], "fit" if r["fit"] else "CHECK"))
    print("  CALIBRATION ERROR: mean |error| %.1f%% (max %.0f%%) on %d fitted numbers with %d knobs; "
          "%.1f%% (median %.0f%%, max %.0f%%) on %d held-back checks" % (summ["fit_mean_abs_pct"], summ["fit_max_pct"], summ["fit_n"], summ["n_params"],
                                                          summ["hold_mean_abs_pct"], summ["hold_median_abs_pct"], summ["hold_max_pct"], summ["hold_n"]))
    print("=== roofline, one written word of the 8B (short-benchmark conditions) ===")
    for r in roof:
        print("  %-7s %.2f GB/word: RAM alone %.1f w/s, processor alone %.1f, stock (sum) %.2f, fully overlapped %.2f; RAM share %.0f%%" % (
            r["alloc"], r["gb_per_word"], r["ram_only"], r["cpu_only"], r["stock"], r["overlapped"], 100 * r["ram_share"]))
    b = res["base"]["res"]
    fr = task(today_cfg(), P, apps_gb=-99.0)
    print("=== today's set-up (atlas/config.py), other programs holding %.1f GB ===" % HW["apps_ram_gb"])
    print("  as launched  : writes %.2f w/s (plain %.2f), reads %.1f w/s, average task %.0f s (brain task %.0f s), %.0f Wh per 100 tasks" % (
        b["write_tok_s"], b["write_plain_tok_s"], b["read_tok_s"], b["task_s"], b["brain_task_s"], b["wh_per_100"]))
    print("                 RAM it can claim %.1f GB vs %.1f GB free -> over-full (pressure %.2f)" % (b["ram_gb"], b["ram_avail_gb"], b["pressure"]))
    print("  same, no RAM shortage: writes %.2f w/s, average task %.0f s (what the over-full RAM costs today: %.0f%%)" % (
        fr["write_tok_s"], fr["task_s"], 100 * (b["task_s"] / fr["task_s"] - 1)))
    print("=== top 5 set-ups (%d evaluated) ===" % res["n_evaluated"])
    for i, t in enumerate(res["top"]):
        r = t["res"]
        print("  #%d %s" % (i + 1, t["category"]))
        print("     %.2fx  task %.0f s  writes %.2f  reads %.1f  %.0f Wh/100  RAM %.1f GB  card %.2f GB  [%s]" % (
            t["gain"], r["task_s"], r["write_tok_s"], r["read_tok_s"], r["wh_per_100"], r["ram_gb"], r["vram_gb"], CLASS_NAME[t["class"]]))
        print("       " + short_name(t) + ((" | " + t["quality_note"]) if t["quality_note"] else ""))
        for c in t["changes"]:
            print("       - " + c)
        print("       brain engine flags:  " + t["flags"])
        print("       reflex engine flags: " + t["reflex_flags"])
    print("=== sensitivity: one change at a time from today's set-up (average task) ===")
    for r in sens:
        print("  %+6.1f%%  %-62s [%s]%s" % (r["gain_pct"], (r["knob"] + ("" if r["to"] == "" else " = " + str(r["to"])))[:62], CLASS_NAME[r["class"]],
                                        "" if r["vram_ok"] else (" (needs set-up A)" if r["name"] == "ngl" else " (does not fit on the card)")))


C1_SETUPS = [   # (name, config, measured today: writes, reads, source)
    ("8B on the processor (8 threads)", dict(t=8, tb=8), 4.07, 12.5, "knee t8/tb8; reads = simulator"),
    ("8B split, 20 layers on the card", dict(ngl=20, t=8, tb=8), 3.88, 22.95, "GPU test, PROGRESS 12-05"),
    ("4B fully on the card", dict(model="qwen3-4b", ngl=99, t=8, tb=8), 8.66, 45.95, "GPU test 3"),
]


def c1_table(P):
    """Predicted speeds with skip-neurons. 'anchored' = today's measured speed x the simulator's ratio."""
    rows = []
    for name, kw, mw, mr, src in C1_SETUPS:
        base = mk(**kw)
        w0, r0 = write_plain(base, P, 150), read_speed(base, P, 512)
        for kind in C1_KINDS:
            c = dict(base, c1=kind)
            w, r = write_plain(c, P, 150), read_speed(c, P, 512)
            rows.append(dict(setup=name, kind=kind, write_sim=w, read_sim=r, write_x=w / w0, read_x=r / r0,
                             write_anchored=mw * w / w0, read_anchored=mr * r / r0, measured_src=src,
                             card_share=1 - aggregate(base)["cpu_layer_frac"]))
    return rows


def print_c1(P):
    print("=== skip-neurons (C1) on this laptop: skip %.0f%% of knowledge-layer neurons ===" % (100 * C1["skip"]))
    print("  kernel measurement: %s" % C1["source"])
    for kind in ("full", "gate1"):
        m = C1[kind]
        print("  %-5s knowledge-layer speed vs stock: writing %.2fx (4 threads) %.2fx (8 threads), reading %.2fx; bytes %.0f%%" % (
            kind, m["w4"], m["w8"], m["read"], 100 * m["bytes"]))
    label = {"none": "today (no C1)", "paper": "C1, Colab paper estimate", "full": "C1 as tested in Colab, measured kernel",
             "gate1": "C1 gate-only preview (quality NOT tested)"}
    last = None
    for r in c1_table(P):
        if r["setup"] != last:
            last = r["setup"]
            print("  %s  [measured today: %s]" % (r["setup"], r["measured_src"]))
        print("    %-42s writes %5.2f w/s (%+5.1f%%)   reads %5.1f w/s (%+5.1f%%)%s" % (
            label[r["kind"]], r["write_anchored"], 100 * (r["write_x"] - 1), r["read_anchored"], 100 * (r["read_x"] - 1),
            "   <- card part NOT measured (assumed)" if r["card_share"] > 0 and r["kind"] in ("full", "gate1") else ""))


def selftest():
    fails = []

    def check(name, cond, detail=""):
        print("  %s %s %s" % ("ok  " if cond else "FAIL", name, detail))
        if not cond:
            fails.append(name)
    print("=== selftest ===")
    for k, m in MODELS.items():
        check("parameter count " + k, abs(n_params(m) / 1e9 / m["params_b"] - 1) < 0.01, "%.3f B vs %.3g B published" % (n_params(m) / 1e9, m["params_b"]))
    check("saved-reading size per token (8B)", kv_bytes_per_token(MODELS["qwen3-8b"]) == 147456, "147,456 bytes; measured 312.2 MB / 2,118 tokens = 147.4 KB")
    for name, gb, g, e in size_checks():
        check("file size " + name, abs(e) < 5, "%+.1f%%" % e)
    P, rows, summ, res, sens, roof = run(quiet=True)
    check("calibration error (fitted numbers) < 12%", summ["fit_mean_abs_pct"] < 12, "%.1f%%" % summ["fit_mean_abs_pct"])
    check("calibration error (held-back checks) < 20%", summ["hold_mean_abs_pct"] < 20, "%.1f%%" % summ["hold_mean_abs_pct"])
    check("fewer bits writes faster (2-bit > 4-bit)", write_plain(mk(alloc="Q2_K"), P) > write_plain(mk(), P))
    check("codebook format is slower (IQ3 < 4-bit)", write_plain(mk(alloc="IQ3_XXS"), P) < write_plain(mk(), P))
    check("longer context writes slower", write_plain(mk(), P, 8000) < write_plain(mk(), P, 500))
    check("smaller brain writes faster", write_plain(mk(model="qwen3-4b"), P) > write_plain(mk(), P))
    check("over-full RAM is slower", task(today_cfg(), P)["task_s"] > task(today_cfg(), P, apps_gb=-99.0)["task_s"])
    check("drafting needs high acceptance", write_speed(mk(draft="cpu"), P, 0.4, 500) < write_plain(mk(), P, 500) < write_speed(mk(draft="cpu"), P, 0.99, 500))
    check("search returns 5 set-ups", len(res["top"]) == 5)
    check("every top set-up fits the card and keeps quality", all(t["res"]["vram_ok"] and quality_ok(t["cfg"]) for t in res["top"]))
    check("best set-up beats today", res["top"][0]["gain"] > 1.0, "%.2fx" % res["top"][0]["gain"])
    check("a tonight set-up is in the list", any(t["class"] <= 1 for t in res["top"]))
    check("flags keep 4,096 tokens per slot and name the AMD card when layers move",
          all((" -np %d " % (t["cfg"]["ctx"] // SLOT_TOKENS)) in t["flags"] and (t["cfg"]["ngl"] > 0) == t["flags"].startswith("-dev Vulkan1 ")
              for t in res["top"]))
    res2 = search(P)
    b8 = mk(t=8, tb=8)
    check("C1 off changes nothing", write_plain(dict(b8, c1="none"), P, 150) == write_plain(b8, P, 150))
    check("C1 paper estimate matches Colab (f): about +29% writing", abs(write_plain(dict(b8, c1="paper"), P, 150) / write_plain(b8, P, 150) - 1.29) < 0.04,
          "%+.1f%%" % (100 * (write_plain(dict(b8, c1="paper"), P, 150) / write_plain(b8, P, 150) - 1)))
    check("C1 measured kernel is below the paper estimate", write_plain(dict(b8, c1="full"), P, 150) < write_plain(dict(b8, c1="paper"), P, 150))
    check("search is repeatable", [cfg_id(t["cfg"]) for t in res["top"]] == [cfg_id(t["cfg"]) for t in res2["top"]])
    path = write_view(P, rows, summ, res, sens, roof, HERE / "hwsim_view.html")
    txt = Path(path).read_text(encoding="utf-8")
    check("viewer written, self-contained", "http://" not in txt and "https://" not in txt and "<svg" in txt, "%d KB" % (len(txt) // 1024))
    print_report(P, rows, summ, res, sens, roof)
    print_c1(P)
    print("SELFTEST " + ("PASS" if not fails else "FAIL: " + ", ".join(fails)))
    return 0 if not fails else 1


def main():
    ap = argparse.ArgumentParser(description="Atlas hardware simulator")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--apps-gb", type=float, default=None, help="RAM used by other programs (default: tonight's 8.5)")
    ap.add_argument("--exp", action="append", default=[], help="results.json from a GPU experiment (repeatable)")
    ap.add_argument("--iters", type=int, default=1500)
    ap.add_argument("--json", action="store_true", help="print top set-ups as JSON")
    ap.add_argument("--membench", action="store_true", help="measure real RAM copy speed (heavy for ~10 s; not part of --selftest)")
    ap.add_argument("--c1", action="store_true", help="skip-neurons (C1): paper estimate vs the kernel measured on this laptop")
    ap.add_argument("--c1bench", default=None, help="results file from bench/c1bench/run_c1bench.py (replaces the built-in numbers)")
    a = ap.parse_args()
    for p in a.exp:
        load_exp(p)
    if a.c1bench:
        load_c1bench(a.c1bench)
    if a.c1:
        print_c1(fit())
        return
    if a.membench:
        membench()
        return
    if a.selftest:
        sys.exit(selftest())
    P, rows, summ, res, sens, roof = run(a.apps_gb, a.iters, quiet=a.json)
    if a.json:
        print(json.dumps({"params": P, "calibration": summ, "base": res["base"]["res"],
                          "top": [{"name": short_name(t), "class": CLASS_NAME[t["class"]], "gain": t["gain"], "flags": t["flags"], "reflex_flags": t["reflex_flags"],
                                   "changes": t["changes"], "res": t["res"]} for t in res["top"]]}, indent=1))
    print("viewer:", write_view(P, rows, summ, res, sens, roof, HERE / "hwsim_view.html"))


if __name__ == "__main__":
    main()
