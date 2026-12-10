"""Shared code for the Atlas Kaggle experiments (inlined into every notebook by build.py).

Design choices (see kaggle/PLAN.md):
- Weights: ONLY official Hugging Face repos Qwen/Qwen3-8B and Qwen/Qwen3-0.6B.
- One 16 GB GPU must be enough (the Kaggle CLI cannot choose T4x2), so the 8B is
  stored on the GPU as int8 with one fp16 scale per 128 inputs ("near-exact
  reference", ~0.2% weight error, far below any 2-4 bit error we study) and
  de-quantised on the fly. Loaded tensor by tensor, so CPU RAM stays small.
- Every notebook has a hard deadline (default 8.5 h) and trims work to fit.
"""
import gc
import glob
import json
import math
import os
import random
import subprocess
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

BIG = "Qwen/Qwen3-8B"
SCOUT = "Qwen/Qwen3-0.6B"
if os.path.isdir("/kaggle/working"):
    OUT = "/kaggle/working"
elif os.path.isdir("/content"):          # Google Colab
    OUT = "/content/atlas"
else:
    OUT = os.path.abspath("atlas_out")
os.makedirs(OUT, exist_ok=True)
T0 = time.time()
EXP = globals().get("ATLAS_EXP", "")          # Colab builds set e.g. "noisefloor" -> noisefloor_results.json
RESULTS = {"experiment": EXP} if EXP else {}
RESULTS_FILE = (EXP + "_results.json") if EXP else "results.json"
LOG_FILE = (EXP + "_run.log") if EXP else "run.log"

# ----------------------------------------------------------------------------- logging
# Every progress line starts with "ATLAS:" and every results save also prints the whole JSON on one
# line starting with "ATLAS_RESULTS ", so a reader of the page text loses nothing if the session dies.

def log(*a):
    msg = "ATLAS: [%6.1f min] " % ((time.time() - T0) / 60) + " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(os.path.join(OUT, LOG_FILE), "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def save_results(name=None, stage=None):
    name = name or RESULTS_FILE
    RESULTS["elapsed_min"] = round((time.time() - T0) / 60, 1)
    if stage:
        RESULTS["last_stage"] = stage
    with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
        json.dump(RESULTS, f, indent=1, default=float)
    log("saved", name, "stage:", RESULTS.get("last_stage"))
    print("ATLAS_RESULTS " + json.dumps(RESULTS, default=float, separators=(",", ":")), flush=True)


class Deadline:
    """Hard wall-clock budget so a run always ends inside one free session."""

    def __init__(self, hours=8.5):
        self.end = T0 + hours * 3600

    def left_min(self):
        return (self.end - time.time()) / 60

    def ok(self, need_min=0.0):
        return self.left_min() > need_min


def seed_all(s=0):
    random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


# ----------------------------------------------------------------------------- environment

def check_env():
    """Print the machine; stop early with a plain message if the GPU is unusable."""
    info = {"python": sys.version.split()[0], "torch": torch.__version__}
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except Exception as e:  # noqa
        info["transformers"] = "missing: %s" % e
    if not torch.cuda.is_available():
        raise SystemExit("NO GPU: choose a GPU runtime (Kaggle: Settings > Accelerator; Colab: Runtime > Change runtime type > T4 GPU), then run again.")
    gpus = []
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        gpus.append("%s %.1f GB cc%d.%d" % (p.name, p.total_memory / 2**30, p.major, p.minor))
    info["gpus"] = gpus
    try:  # some PyTorch builds no longer support old GPUs (e.g. P100); fail clearly
        x = torch.randn(256, 256, device="cuda", dtype=torch.float16)
        (x @ x).sum().item()
    except Exception as e:
        raise SystemExit("GPU %s does not work with this PyTorch (%s). Re-run on a T4 GPU." % (gpus, e))
    try:
        info["disk_free_gb"] = {p: round(__import__("shutil").disk_usage(p).free / 2**30, 1)
                                for p in ("/kaggle/working", "/tmp") if os.path.isdir(p)}
        info["ram_gb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:
        pass
    log("ENV", json.dumps(info))
    RESULTS["env"] = info
    return info


def devices():
    """(device for the 8B, device for the scout / training)."""
    n = torch.cuda.device_count()
    return ("cuda:0", "cuda:1" if n > 1 else "cuda:0")


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()


# ----------------------------------------------------------------------------- int8 storage of the 8B

class SimCfg:
    """Global switch for how every Int8Linear computes (used by notebooks b, c, d)."""
    mode = "ref"          # ref | rtn | planes
    rtn_bits = 4          # for mode rtn
    rtn_group = 32
    planes = None         # dict set by notebook b
    collect = False       # collect input statistics
    cap = None            # {linear name: floor tensor} for capped log-power statistics
    stats = {}


class _DQMatmul(torch.autograd.Function):
    """y = x @ W^T with W rebuilt from int8 each time (also in backward: no 2 GB saved per layer)."""

    @staticmethod
    def forward(ctx, x, mod):
        ctx.mod = mod
        return F.linear(x, mod.weight_fp16())

    @staticmethod
    def backward(ctx, g):
        return g @ ctx.mod.weight_fp16(), None


class Int8Linear(nn.Module):
    G = 128

    def __init__(self, in_f, out_f, name=""):
        super().__init__()
        self.in_features, self.out_features, self.name = in_f, out_f, name
        self.register_buffer("q", torch.empty(out_f, in_f, dtype=torch.int8, device="meta"))
        self.register_buffer("s", torch.empty(out_f, in_f // self.G, dtype=torch.float16, device="meta"))
        self.bias = None
        self.lora = None   # optional LoRA (notebook d)
        self._colnorm2 = None

    def set_weight(self, w, device):
        w = w.to(device=device, dtype=torch.float32)
        o, i = w.shape
        wg = w.view(o, i // self.G, self.G)
        s = wg.abs().amax(-1).clamp_min(1e-8) / 127.0
        self.q = torch.round(wg / s.unsqueeze(-1)).clamp(-127, 127).to(torch.int8).view(o, i)
        self.s = s.to(torch.float16)
        self._colnorm2 = None

    def ref_weight(self):
        o, i = self.q.shape
        return (self.q.view(o, i // self.G, self.G).to(torch.float16) * self.s.unsqueeze(-1)).view(o, i)

    def weight_fp16(self):
        w = self.ref_weight()
        if SimCfg.mode == "rtn":
            w = rtn_quant(w, SimCfg.rtn_bits, SimCfg.rtn_group)
        return w

    def colnorm2(self):
        if self._colnorm2 is None:
            self._colnorm2 = self.ref_weight().float().pow(2).sum(0)
        return self._colnorm2

    def forward(self, x):
        if SimCfg.collect:
            st = SimCfg.stats.setdefault(self.name, {"n": 0, "x2": 0.0, "lx2": 0.0})
            xf = x.detach().reshape(-1, x.shape[-1]).float()
            st["n"] += xf.shape[0]
            st["x2"] = st["x2"] + xf.pow(2).sum(0)
            st["lx2"] = st["lx2"] + torch.log2(xf.pow(2) + 1e-20).sum(0)
            if SimCfg.cap and self.name in SimCfg.cap:   # log-power with a floor (for the capped bit law)
                st["lx2c"] = st.get("lx2c", 0.0) + torch.log2(torch.maximum(xf.pow(2), SimCfg.cap[self.name])).sum(0)
        if SimCfg.mode == "planes" and SimCfg.planes is not None:
            y = planes_forward(self, x, SimCfg.planes)
        elif torch.is_grad_enabled() and x.requires_grad:
            y = _DQMatmul.apply(x, self)
        else:
            y = F.linear(x, self.weight_fp16())
        if self.lora is not None:
            y = y + self.lora(x)
        return y


def rtn_quant(w, bits, group):
    """Round-to-nearest, asymmetric min/max per `group` inputs (like llama.cpp Q4_1/Q3 without k-quant tricks)."""
    o, i = w.shape
    wg = w.float().view(o, i // group, group)
    lo, hi = wg.amin(-1, keepdim=True), wg.amax(-1, keepdim=True)
    n = 2 ** bits - 1
    sc = (hi - lo).clamp_min(1e-8) / n
    q = torch.round((wg - lo) / sc).clamp(0, n)
    return (q * sc + lo).view(o, i).to(w.dtype)


PLANE_TOP = 6          # bit planes stored per weight (MSB first); reading b planes = top b bits
PLANE_GROUP = 128      # one (min, step) pair per 128 weights of a column
PLANE_OVERHEAD = 32.0 / PLANE_GROUP   # 0.25 bit/weight, paid only for columns that are read


def plane_recons(w):
    """Nested reconstructions W_b for b = 1..6 from one 6-bit code: W_b uses only the top b bit planes."""
    o, i = w.shape
    wg = w.float().view(o // PLANE_GROUP, PLANE_GROUP, i)
    lo = wg.amin(1, keepdim=True)
    step = (wg.amax(1, keepdim=True) - lo).clamp_min(1e-8) / (2 ** PLANE_TOP - 1)
    q = torch.round((wg - lo) / step).clamp(0, 2 ** PLANE_TOP - 1)
    del wg
    out = {}
    for b in range(1, PLANE_TOP + 1):
        sh = 2 ** (PLANE_TOP - b)
        qb = torch.floor(q / sh)
        out[b] = (lo + step * (qb * sh + (sh - 1) / 2.0)).view(o, i).to(torch.float16)
    return out


def round_levels(bc, allow_zero):
    b = torch.round(bc).clamp(0 if allow_zero else 2, PLANE_TOP)
    if allow_zero:
        b = torch.where(b == 1, torch.where(bc >= 1, torch.full_like(b, 2), torch.zeros_like(b)), b)
    return b


def waterfill(logs, budget, allow_zero, iters=22):
    """Per row: find offset c so that mean(cost(round(c + 0.5*log2 s))) == budget (cost includes overhead)."""
    lo = torch.full(logs.shape[:-1] + (1,), -60.0, device=logs.device)
    hi = torch.full_like(lo, 60.0)
    for _ in range(iters):
        c = (lo + hi) / 2
        b = round_levels(c + 0.5 * logs, allow_zero)
        cost = (b + PLANE_OVERHEAD * (b > 0)).mean(-1, keepdim=True)
        big_ = cost > budget
        hi = torch.where(big_, c, hi)
        lo = torch.where(big_, lo, c)
    return round_levels(lo + 0.5 * logs, allow_zero)


def planes_forward(mod, x, P):
    """Simulated bit-plane linear. P['kind']: uniform (b = B everywhere), static (per-column bits from
    calibration), cond (per token: more planes where x_j^2 * ||w_j||^2 is large). Records bits read."""
    shp = x.shape
    xf = x.reshape(-1, shp[-1])
    if P["kind"] == "uniform":
        b = torch.full((1, shp[-1]), float(P["B"]), device=x.device)
    elif P["kind"] == "static":
        b = P["static_bits"][mod.name].view(1, -1)
    else:
        logs = torch.log2(xf.float().pow(2) * mod.colnorm2().view(1, -1) + 1e-30)
        b = waterfill(logs, P["B"], P.get("allow_zero", True))
    rec = plane_recons(mod.ref_weight())
    xh = xf.to(torch.float16)
    y, prev = None, None
    for L in range(1, PLANE_TOP + 1):
        m = (b >= L)
        if not bool(m.any()):
            break
        w = rec[L] if prev is None else rec[L] - rec[prev]
        part = F.linear(xh * m.to(xh.dtype), w)
        y = part if y is None else y + part
        prev = L
    if y is None:
        y = torch.zeros(xf.shape[0], mod.out_features, device=x.device, dtype=torch.float16)
    cost = (b + PLANE_OVERHEAD * (b > 0)).float().mean(-1)            # per token
    acc = P.setdefault("acc", [0.0, 0.0])
    n_tok = xf.shape[0]
    acc[0] += float(cost.mean()) * mod.in_features * mod.out_features * n_tok
    acc[1] += mod.in_features * mod.out_features * n_tok
    return y.view(*shp[:-1], mod.out_features).to(x.dtype)


LINEAR_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _hf_files(repo):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, allow_patterns=["*.json", "*.safetensors", "*.txt", "tokenizer*", "merges*", "vocab*"])


def safetensor_items(path):
    from safetensors import safe_open
    for f in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        with safe_open(f, "pt", device="cpu") as h:
            for k in h.keys():
                yield k, h.get_tensor(k)


def _make_rotary(cls, cfg, device):
    """Rotary embedding across transformers versions (5.x dropped the device argument)."""
    try:
        return cls(config=cfg, device=device)
    except TypeError:
        return cls(config=cfg).to(device)


def build_int8_model(path, device, tensor_items=None):
    """Qwen3 model skeleton whose decoder linears are Int8Linear; fill from (name, tensor) pairs."""
    from transformers import AutoConfig, AutoModelForCausalLM
    cfg = AutoConfig.from_pretrained(path)
    with torch.device("meta"):
        try:
            model = AutoModelForCausalLM.from_config(cfg, torch_dtype=torch.float16)
        except TypeError:
            model = AutoModelForCausalLM.from_config(cfg, dtype=torch.float16)
    model.half()
    for li, layer in enumerate(model.model.layers):
        for parent in (layer.self_attn, layer.mlp):
            for nm in LINEAR_NAMES:
                if hasattr(parent, nm):
                    old = getattr(parent, nm)
                    if getattr(old, "bias", None) is not None:
                        raise RuntimeError("unexpected bias in %s" % nm)
                    setattr(parent, nm, Int8Linear(old.in_features, old.out_features, "L%d.%s" % (li, nm)))
    model.to_empty(device=device)
    mods = dict(model.named_modules())
    params = dict(model.named_parameters())
    seen = set()
    items = tensor_items if tensor_items is not None else safetensor_items(path)
    for name, t in items:
        mname, _, pname = name.rpartition(".")
        m = mods.get(mname)
        if isinstance(m, Int8Linear) and pname == "weight":
            m.set_weight(t, device)
        elif name in params:
            with torch.no_grad():
                params[name].copy_(t.to(device=device, dtype=torch.float16))
        else:
            continue
        seen.add(name)
    if getattr(cfg, "tie_word_embeddings", False) or "lm_head.weight" not in seen:
        model.lm_head.weight = model.model.embed_tokens.weight
    # rotary tables are non-persistent buffers (left empty by to_empty): rebuild them on the device
    for name, m in list(model.named_modules()):
        if not hasattr(m, "inv_freq"):
            continue
        try:
            inv, scaling = m.rope_init_fn(m.config, device)
            m.register_buffer("inv_freq", inv, persistent=False)
            m.original_inv_freq = inv
            m.attention_scaling = scaling
        except Exception:
            parent_name, _, child = name.rpartition(".")
            setattr(mods[parent_name] if parent_name else model, child, _make_rotary(type(m), cfg, device))
    try:
        from transformers import GenerationConfig
        model.generation_config = GenerationConfig.from_pretrained(path)
    except Exception:
        pass
    missing = [n for n, p in model.named_parameters() if n not in seen and not n.startswith("lm_head")]
    if missing:
        raise RuntimeError("weights not loaded: %s" % missing[:5])
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()
    return model


def load_big(device=None, path=None):
    device = device or devices()[0]
    path = path or _hf_files(BIG)
    t = time.time()
    model = build_int8_model(path, device)
    log("8B loaded as int8 on", device, "in %.1f min, GPU mem %.1f GB" % ((time.time() - t) / 60, torch.cuda.memory_allocated(device) / 2**30))
    return model, path


def load_tokenizer(path_or_repo=BIG):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(path_or_repo)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_scout(device=None, trainable=False):
    from transformers import AutoModelForCausalLM
    device = device or devices()[1]
    try:   # transformers 5.x calls it dtype; 4.x torch_dtype (an unknown kwarg is ignored, so .half() below)
        m = AutoModelForCausalLM.from_pretrained(SCOUT, dtype=torch.float16)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(SCOUT, torch_dtype=torch.float16)
    m = m.half().to(device)
    for p in m.parameters():
        p.requires_grad_(False)
    m.eval()
    log("scout 0.6B loaded on", device)
    return m


def sanity_check(model, tok, device):
    """Greedy-complete one line; stop if fp16 overflowed (NaN/inf)."""
    ids = chat_ids(tok, "Write one sentence about why tests matter in software.")
    x = torch.tensor([ids], device=device)
    with torch.no_grad():
        out = model.generate(x, max_new_tokens=24, do_sample=False)
        logits = model(x).logits
    if not torch.isfinite(logits).all():
        raise SystemExit("fp16 overflow in the model (NaN/inf logits): stop, report in LOG.md")
    text = tok.decode(out[0, len(ids):], skip_special_tokens=True)
    log("sanity:", repr(text))
    return text


# ----------------------------------------------------------------------------- LoRA (manual, no peft needed)

class LoRA(nn.Module):
    def __init__(self, in_f, out_f, r, device, scale=1.0):
        super().__init__()
        self.A = nn.Parameter(torch.zeros(r, in_f, device=device, dtype=torch.float32))
        self.B = nn.Parameter(torch.zeros(out_f, r, device=device, dtype=torch.float32))
        nn.init.normal_(self.A, std=1.0 / math.sqrt(in_f))
        self.scale = scale

    def forward(self, x):
        return (F.linear(F.linear(x.float(), self.A), self.B) * self.scale).to(x.dtype)


def add_lora_to_linears(model, r, names=LINEAR_NAMES):
    """Wrap nn.Linear modules (scout) or set .lora on Int8Linear (8B). Returns list of LoRA modules."""
    out = []
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for nm in names:
                if not hasattr(parent, nm):
                    continue
                lin = getattr(parent, nm)
                dev = lin.q.device if isinstance(lin, Int8Linear) else lin.weight.device
                lo = LoRA(lin.in_features, lin.out_features, r, dev)
                if isinstance(lin, Int8Linear):
                    lin.lora = lo
                else:
                    setattr(parent, nm, _LinearWithLoRA(lin, lo))
                out.append(lo)
    return out


class _LinearWithLoRA(nn.Module):
    def __init__(self, base, lora):
        super().__init__()
        self.base, self.lora = base, lora
        self.in_features, self.out_features = base.in_features, base.out_features

    def forward(self, x):
        return self.base(x) + self.lora(x)


# ----------------------------------------------------------------------------- data: prompts in Atlas's own areas

TASKS_CODE = [
    "Write a Python function that {x}. Include a short docstring and two unittest test cases.",
    "Show a buggy Python function that {x}, then the corrected code, and explain the fix in two sentences.",
    "Explain step by step how to write Python code that {x}, then give the code.",
    "Refactor a messy Python script that {x} into clean functions. Show the result.",
]
TOPICS_CODE = [
    "parses a CSV of customer orders and totals revenue per month", "slugifies blog post titles",
    "validates email addresses without external libraries", "reads a JSON config file with defaults",
    "deduplicates contacts by normalised phone number", "retries an HTTP request with exponential backoff",
    "renames photos by the date in their file name", "counts word frequencies in a folder of text files",
    "converts Markdown headings into a table of contents", "schedules reminders from a list of due dates",
    "merges two sorted lists of invoices", "finds duplicate files by SHA-256 hash",
    "computes a weighted character count for an X post", "splits a long text into tweet-sized chunks",
    "builds a simple CLI todo list stored in a JSON file", "extracts all URLs from an HTML page",
    "watches a folder and logs new files", "formats a phone number list into E.164",
    "summarises sales pipeline stages from a list of deals", "generates a weekly report table from log lines",
]
TASKS_TEXT = [
    "Write a LinkedIn post about {x}. Keep it under 150 words, friendly and concrete.",
    "Draft a short, polite email to a client about {x}.",
    "Write a 3-post X thread about {x}. Each post under 280 characters.",
    "Write a short proposal outline (bullet points) for {x}.",
    "Reply to a customer message that complains about {x}. Be calm and offer a next step.",
    "Write a product description (about 100 words) for {x}.",
]
TOPICS_TEXT = [
    "a small agency automating its invoicing", "a delayed website launch", "a new CRM for freelancers",
    "a price increase of 10 percent next month", "a free workshop on AI tools for small shops",
    "a bug that deleted a customer's draft", "hiring a junior developer", "a monthly newsletter relaunch",
    "a meeting reschedule request", "a case study: 30 percent faster support replies",
    "a webinar on cold outreach that is not spammy", "switching from spreadsheets to a real database",
    "an apology for a late delivery", "a referral programme for existing clients",
    "local AI that runs on a normal laptop", "a holiday opening-hours update",
]


def make_prompts(n, seed=0, held_out=False):
    """Deterministic prompt list. held_out=True uses topics the training split never sees."""
    rng = random.Random(seed + (1000 if held_out else 0))
    tc, tt = TOPICS_CODE, TOPICS_TEXT
    cut_c, cut_t = len(tc) - 4, len(tt) - 3
    tc = tc[cut_c:] if held_out else tc[:cut_c]
    tt = tt[cut_t:] if held_out else tt[:cut_t]
    pool = [t.format(x=x) for t in TASKS_CODE for x in tc] + [t.format(x=x) for t in TASKS_TEXT for x in tt]
    out = []
    while len(out) < n:
        rng.shuffle(pool)
        out.extend(pool)
    return out[:n]


def chat_ids(tok, prompt):
    msgs = [{"role": "user", "content": prompt}]
    try:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False)["input_ids"]


@torch.no_grad()
def generate_set(model, tok, prompts, device, max_new=320, batch=16, sample=True, deadline=None, tag="gen"):
    """Returns list of dicts {ids: prompt+response token list, n_prompt}. Sampling for diverse training data."""
    out, t = [], time.time()
    for b in range(0, len(prompts), batch):
        if deadline is not None and not deadline.ok(60):
            log(tag, "stopped early for time at", len(out))
            break
        chunk = [chat_ids(tok, p) for p in prompts[b:b + batch]]
        L = max(len(c) for c in chunk)
        x = torch.full((len(chunk), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros_like(x)
        for i, c in enumerate(chunk):
            x[i, L - len(c):] = torch.tensor(c)
            att[i, L - len(c):] = 1
        kw = dict(do_sample=True, temperature=0.8, top_p=0.95) if sample else dict(do_sample=False)
        g = model.generate(x.to(device), attention_mask=att.to(device), max_new_tokens=max_new,
                           pad_token_id=tok.pad_token_id, **kw)
        for i, c in enumerate(chunk):
            resp = g[i, L:].tolist()
            eos = [j for j, v in enumerate(resp) if v in (tok.eos_token_id, tok.pad_token_id)]
            resp = resp[:eos[0] + 1] if eos else resp
            if len(resp) >= 16:
                out.append({"ids": c + resp, "n_prompt": len(c)})
        if b == 0 or (b // batch) % 5 == 0:
            done = len(out)
            log(tag, "%d/%d seqs, %.0f new tok/s" % (done, len(prompts), sum(len(o["ids"]) - o["n_prompt"] for o in out) / (time.time() - t)))
    return out


def stdlib_code_chunks(tok, n, max_len=512, seed=0):
    """Real code text from the Python standard library on the Kaggle machine (no dataset download)."""
    import sysconfig
    files = sorted(glob.glob(os.path.join(sysconfig.get_paths()["stdlib"], "*.py")))
    rng = random.Random(seed)
    rng.shuffle(files)
    out = []
    for f in files:
        try:
            ids = tok(open(f, encoding="utf-8").read(), add_special_tokens=False)["input_ids"]
        except Exception:
            continue
        for s in range(0, max(1, len(ids) - max_len), max_len * 3):
            out.append({"ids": ids[s:s + max_len], "n_prompt": 1})
            if len(out) >= n:
                return out
    return out


def find_shared_data(name="atlas_data.pt"):
    """Data generated by an earlier notebook (Kaggle input) or by an earlier run in this machine (resume)."""
    hits = glob.glob("/kaggle/input/**/" + name, recursive=True)
    if not hits and os.path.exists(os.path.join(OUT, name)):
        hits = [os.path.join(OUT, name)]
    return hits[0] if hits else None


def get_data(model, tok, device, deadline, n_train=1200, n_eval=64, max_new=320, eval_new=256):
    """Training (sampled) and held-out eval (greedy) sets, re-used across notebooks when attached."""
    p = find_shared_data()
    if p:
        d = torch.load(p)
        log("re-using shared data from", p, len(d["train"]), "train", len(d["eval"]), "eval")
        return d
    train = generate_set(model, tok, make_prompts(n_train, 0), device, max_new, 24, True, deadline, "train-gen")
    ev = generate_set(model, tok, make_prompts(n_eval, 1, held_out=True), device, eval_new, 16, False, deadline, "eval-gen")
    d = {"train": train, "eval": ev, "note": "8B int8-ref, Qwen3 chat template, thinking off"}
    torch.save(d, os.path.join(OUT, "atlas_data.pt"))
    log("data saved: %d train, %d eval sequences" % (len(train), len(ev)))
    return d


def batches(seqs, bs, max_len=640, shuffle=True, seed=0):
    idx = list(range(len(seqs)))
    if shuffle:
        random.Random(seed).shuffle(idx)
    for b in range(0, len(idx), bs):
        chunk = [seqs[i] for i in idx[b:b + bs]]
        L = min(max_len, max(len(c["ids"]) for c in chunk))
        x = torch.zeros(len(chunk), L, dtype=torch.long)
        m = torch.zeros(len(chunk), L, dtype=torch.bool)   # True = response token (scored)
        for i, c in enumerate(chunk):
            ids = c["ids"][:L]
            x[i, :len(ids)] = torch.tensor(ids)
            m[i, c["n_prompt"]:len(ids)] = True
        yield x, m, chunk


# ----------------------------------------------------------------------------- laptop cost model (measured on the owner's i7-8565U)

KNEE_TB8 = {1: 1.00, 2: 1.13, 4: 1.13, 8: 2.19, 16: 3.98}   # pass time / gen step, -t 4 -tb 8 (PROGRESS.md 12-05)
GEN_STEP_S = 0.261                                            # 8B Q4_K_M one token, same setting
SCOUT_S_PER_TOKEN = 0.021                                     # Qwen3-0.6B on CPU (~47 tok/s, Weights Lab round 1)


def verify_time(n_tokens, model="knee"):
    """Seconds for one 8B pass over n_tokens on the laptop."""
    if model == "linear":   # conservative fit from Round 3: T(k) = 0.26 + 0.068 (k-1)
        return 0.26 + 0.068 * (n_tokens - 1)
    ks = sorted(KNEE_TB8)
    if n_tokens >= ks[-1]:
        r = KNEE_TB8[ks[-1]] * n_tokens / ks[-1]
    else:
        lo = max(k for k in ks if k <= n_tokens)
        hi = min(k for k in ks if k >= n_tokens)
        r = KNEE_TB8[lo] if lo == hi else KNEE_TB8[lo] + (KNEE_TB8[hi] - KNEE_TB8[lo]) * (n_tokens - lo) / (hi - lo)
    return GEN_STEP_S * r


def laptop_tok_s(mean_tokens_per_cycle, k, model="knee"):
    """Draft k with the scout, verify k+1 positions with the 8B; tokens per cycle = accepted + 1."""
    return mean_tokens_per_cycle / (verify_time(k + 1, model) + k * SCOUT_S_PER_TOKEN)


def expected_tokens(alpha, k):
    """Tokens per cycle for i.i.d. per-token acceptance alpha with k drafts (incl. the 8B's bonus token)."""
    if alpha >= 1:
        return k + 1
    return (1 - alpha ** (k + 1)) / (1 - alpha)


def plain_tok_s():
    return 1.0 / GEN_STEP_S


# ----------------------------------------------------------------------------- statistics

def wilson(k, n, z=1.645):
    """One-sided 95% Wilson interval (lower, upper) for k successes of n."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)


def verdict(name, passed, killed, detail):
    v = "PASS" if passed else ("KILL" if killed else "UNCLEAR")
    RESULTS["verdict"] = v
    RESULTS["verdict_detail"] = detail
    log("=" * 70)
    log("VERDICT %s: %s | %s" % (name, v, detail))
    log("=" * 70)
    save_results()
    return v
