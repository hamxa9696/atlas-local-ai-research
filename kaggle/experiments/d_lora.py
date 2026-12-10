# %% [markdown]
# # Atlas experiment (d): Error-compensating LoRA adapter (3-bit + small add-on ~ 4-bit quality)
# **Idea:** the laptop's speed is capped by how many bytes it reads per word. The 3-bit file
# (Q3_K_M, 4.1 GB) is ~10% faster than the 4-bit file (Q4_K_M, 5.2 GB) but loses quality. A small
# low-rank add-on (rank 16, ~87 MB) learns to cancel the 3-bit rounding error. llama.cpp can load
# it today with `--lora`, no new code needed.
#
# **How:** build the real Q3_K_M and Q4_K_M files with the official llama.cpp release (same build
# b12977 as the laptop) from the official Qwen/Qwen3-8B weights. Start the add-on from the best
# low-rank fit of the error (LQER-style, weighted by real activations), then train it to match the
# original model's word probabilities on Atlas-style answers + Python code. Export as a llama.cpp
# LoRA GGUF.
#
# **PASS** if Q3+adapter is within 10% of Q4_K_M's KL divergence from the original model, with top-word
# agreement >= Q4_K_M minus 0.5 points, and the adapter <= 90 MB. **KILL** if it closes < 30% of the
# Q3 -> Q4 quality gap. Otherwise UNCLEAR. Budget: < 5 GPU-hours.

# %%
import re
import shutil
import tarfile
import urllib.request
import zipfile

DEADLINE = Deadline(hours=8.5)
seed_all(0)
check_env()
DEV, _ = devices()
LLAMA_TAG = "b12977"
RANK = 16
WORK = max([p for p in ("/tmp", "/kaggle/tmp") if os.path.isdir(p)], key=lambda p: shutil.disk_usage(p).free)
WORK = os.path.join(WORK, "atlas_d")
os.makedirs(WORK, exist_ok=True)
SIM_ONLY = False


def sh(cmd, env=None, cwd=None):
    log("$", " ".join(cmd)[:300])
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=cwd)
    tail = (r.stdout + r.stderr)[-1500:]
    if r.returncode != 0:
        raise RuntimeError("command failed (%d): %s" % (r.returncode, tail))
    return tail

# %% [markdown]
# ## 1. Official weights and official llama.cpp tools -> real Q3_K_M and Q4_K_M files

# %%
hf_path = _hf_files(BIG)
log("HF weights at", hf_path, "free disk in work dir %.1f GB" % (shutil.disk_usage(WORK).free / 2**30))
Q3 = os.path.join(WORK, "qwen3-8b-Q3_K_M.gguf")
Q4 = os.path.join(WORK, "qwen3-8b-Q4_K_M.gguf")
try:
    src_tgz = os.path.join(WORK, "src.tar.gz")
    urllib.request.urlretrieve("https://github.com/ggml-org/llama.cpp/archive/refs/tags/%s.tar.gz" % LLAMA_TAG, src_tgz)
    with tarfile.open(src_tgz) as tf:
        tf.extractall(WORK)
    SRC = os.path.join(WORK, "llama.cpp-%s" % LLAMA_TAG)
    bin_zip = os.path.join(WORK, "bin.zip")
    urllib.request.urlretrieve("https://github.com/ggml-org/llama.cpp/releases/download/%s/llama-%s-bin-ubuntu-x64.zip"
                               % (LLAMA_TAG, LLAMA_TAG), bin_zip)
    with zipfile.ZipFile(bin_zip) as z:
        z.extractall(os.path.join(WORK, "bin"))
    QUANT = glob.glob(os.path.join(WORK, "bin", "**", "llama-quantize"), recursive=True)[0]
    os.chmod(QUANT, 0o755)
    benv = dict(os.environ, LD_LIBRARY_PATH=os.path.dirname(QUANT))
    sh([sys.executable, "-m", "pip", "install", "-q", os.path.join(SRC, "gguf-py")])
    penv = dict(os.environ, PYTHONPATH=os.path.join(SRC, "gguf-py"))
    free = shutil.disk_usage(WORK).free / 2**30
    outtype = "f16" if free > 45 else "q8_0"
    base_gguf = os.path.join(WORK, "base-%s.gguf" % outtype)
    log("converting to", outtype, "(free %.1f GB)" % free)
    sh([sys.executable, os.path.join(SRC, "convert_hf_to_gguf.py"), hf_path, "--outtype", outtype, "--outfile", base_gguf], env=penv)
    extra = ["--allow-requantize"] if outtype != "f16" else []
    sh([QUANT] + extra + [base_gguf, Q3, "Q3_K_M"], env=benv)
    sh([QUANT] + extra + [base_gguf, Q4, "Q4_K_M"], env=benv)
    os.remove(base_gguf)
    RESULTS["gguf"] = {"base": outtype, "q3_gb": round(os.path.getsize(Q3) / 1e9, 2), "q4_gb": round(os.path.getsize(Q4) / 1e9, 2)}
    log("GGUF files:", RESULTS["gguf"])
except Exception as e:
    SIM_ONLY = True
    RESULTS["gguf_error"] = str(e)[:800]
    log("!! llama.cpp path failed, falling back to SIMULATED Q3/Q4 (adapter will NOT match the laptop file):", e)

# %% [markdown]
# ## 2. Teacher = original model: word probabilities (top 32) on training and test text

# %%
teacher, _ = load_big(DEV, hf_path)
tok = load_tokenizer(hf_path)
RESULTS["sanity"] = sanity_check(teacher, tok, DEV)
data = get_data(teacher, tok, DEV, DEADLINE, n_train=1200, n_eval=64)
train = data["train"] + stdlib_code_chunks(tok, 400, max_len=512, seed=7)
code_eval = stdlib_code_chunks(tok, 424, max_len=512, seed=7)[400:]
evals = data["eval"] + code_eval
random.Random(0).shuffle(train)
TOPK = 32


@torch.no_grad()
def teacher_targets(seqs, collect=False):
    out = []
    SimCfg.collect = collect
    for x, m, chunk in batches(seqs, 2, max_len=512, shuffle=False):
        x = x.to(DEV)
        lg = teacher(input_ids=x).logits
        for i, c in enumerate(chunk):
            n = min(len(c["ids"]), x.shape[1])
            sel = torch.zeros(x.shape[1], dtype=torch.bool)
            sel[c["n_prompt"]:n - 1] = True
            if sel.sum() == 0:
                sel[:n - 1] = True
            lp = F.log_softmax(lg[i][sel.to(DEV)].float(), -1)
            v, ix = lp.topk(TOPK, -1)
            out.append({"ids": torch.tensor(c["ids"][:n]), "sel": sel[:n], "lp": v.half().cpu(), "ix": ix.int().cpu()})
    SimCfg.collect = False
    return out


SimCfg.stats = {}
t = time.time()
T_eval = teacher_targets(evals)
T_cal = teacher_targets(train[:64], collect=True)
act_rms = {n: (st["x2"] / st["n"]).sqrt().cpu() for n, st in SimCfg.stats.items()}
T_train = T_cal + teacher_targets(train[64:])
log("teacher targets: %d train, %d eval seqs (%.1f min)" % (len(T_train), len(T_eval), (time.time() - t) / 60))
del teacher
free_gpu()

# %% [markdown]
# ## 3. Students: Q4_K_M (target bar), Q3_K_M (baseline), Q3_K_M + adapter

# %%
GG = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj", "attn_v": "self_attn.v_proj",
      "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
      "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm",
      "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj"}
FIXED = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight",
         "output.weight": "lm_head.weight"}


def gguf_items(path):
    import numpy as np
    from gguf import GGUFReader
    from gguf.quants import dequantize
    r = GGUFReader(path)
    for t in r.tensors:
        hn = FIXED.get(t.name)
        mt = re.match(r"blk\.(\d+)\.(\w+)\.weight$", t.name)
        if mt and mt.group(2) in GG:
            hn = "model.layers.%s.%s.weight" % (mt.group(1), GG[mt.group(2)])
        if hn is None:
            continue
        shape = [int(v) for v in reversed(list(t.shape))]
        arr = np.asarray(dequantize(t.data, t.tensor_type), dtype=np.float32).reshape(shape)
        yield hn, torch.from_numpy(arr)


def hf_tensor_reader():
    from safetensors import safe_open
    idx = json.load(open(os.path.join(hf_path, "model.safetensors.index.json")))["weight_map"]
    handles = {}

    def get(name):
        f = idx[name]
        if f not in handles:
            handles[f] = safe_open(os.path.join(hf_path, f), "pt", device="cpu")
        return handles[f].get_tensor(name)
    return get


HF = hf_tensor_reader()


def check_layout(model, label):
    """Guard against a tensor-layout mix-up: 3/4-bit error must be small relative to the weights."""
    m = model.model.layers[0].self_attn.q_proj
    w = HF("model.layers.0.self_attn.q_proj.weight").to(DEV).float()
    rel = float((m.ref_weight().float() - w).norm() / w.norm())
    log("%s layer-0 q_proj relative error vs original: %.3f" % (label, rel))
    if rel > 0.5:
        raise SystemExit("layout mismatch (%s rel err %.2f): stop and report" % (label, rel))
    return rel


def load_student(kind):
    if SIM_ONLY:
        model = build_int8_model(hf_path, DEV)
        bits = 3 if kind == "q3" else 4
        for mod in model.modules():
            if isinstance(mod, Int8Linear):
                mod.set_weight(rtn_quant(mod.ref_weight(), bits, 32), DEV)
    else:
        model = build_int8_model(hf_path, DEV, tensor_items=gguf_items(Q3 if kind == "q3" else Q4))
    RESULTS.setdefault("layout_rel_err", {})[kind] = check_layout(model, kind)
    return model


@torch.no_grad()
def eval_student(model, label):
    kl = agree = n = 0.0
    for tg in T_eval:
        x = tg["ids"][None].to(DEV)
        lg = model(input_ids=x).logits[0][tg["sel"].to(DEV)].float()
        lq = F.log_softmax(lg, -1)
        lp = tg["lp"].to(DEV).float()
        ix = tg["ix"].to(DEV).long()
        kl += float(sparse_kl(lp, lq.gather(1, ix)).sum())
        agree += float((lq.argmax(-1) == ix[:, 0]).sum())
        n += lp.shape[0]
    r = {"kl": kl / n, "top1_agree": agree / n, "words": int(n)}
    RESULTS.setdefault("students", {})[label] = r
    log("%-14s KL %.4f  same top word %.2f%%" % (label, r["kl"], 100 * r["top1_agree"]))
    save_results()
    return r


def sparse_kl(lp, lq_top):
    """KL(teacher || student) on the teacher's top 32 words plus one 'everything else' bucket."""
    p = lp.exp()
    pt = (1 - p.sum(-1)).clamp_min(1e-6)
    qt = (1 - lq_top.exp().sum(-1)).clamp_min(1e-6)
    return (p * (lp - lq_top)).sum(-1) + pt * (pt.log() - qt.log())


s4 = load_student("q4")
eval_student(s4, "Q4_K_M")
del s4
free_gpu()
stu = load_student("q3")
eval_student(stu, "Q3_K_M")

# %% [markdown]
# ## 4. Adapter: start from the activation-weighted low-rank fit of the error, then distil

# %%
loras = add_lora_to_linears(stu, RANK)
t = time.time()
with torch.no_grad():
    for mod in stu.modules():
        if not isinstance(mod, Int8Linear):
            continue
        li, nm = mod.name.split(".")
        li = int(li[1:])
        parent = "self_attn" if nm in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
        w = HF("model.layers.%d.%s.%s.weight" % (li, parent, nm)).to(DEV).float()
        e = w - mod.ref_weight().float()
        s = act_rms[mod.name].to(DEV).float()
        s = (s / s.mean()).clamp_min(1e-3)
        U, S, V = torch.svd_lowrank(e * s[None, :], q=RANK + 8, niter=3)
        mod.lora.B.copy_(U[:, :RANK] * S[:RANK])
        mod.lora.A.copy_(V[:, :RANK].T / s[None, :])
        del w, e
log("LQER init done in %.1f min" % ((time.time() - t) / 60))
eval_student(stu, "Q3+LQER-init")

params = [p for l in loras for p in l.parameters()]
opt = torch.optim.AdamW(params, lr=5e-5, weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda")
ACC = 8
stu.config.use_cache = False
stu.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
stu.train()
t, step, run = time.time(), 0, None
for i, tg in enumerate(T_train):
    if not DEADLINE.ok(70):
        log("training stopped early for time at seq", i)
        break
    x = tg["ids"][None].to(DEV)
    h = stu.model(input_ids=x).last_hidden_state[0][tg["sel"].to(DEV)]
    lq = F.log_softmax(stu.lm_head(h).float(), -1)
    loss = sparse_kl(tg["lp"].to(DEV).float(), lq.gather(1, tg["ix"].to(DEV).long())).mean() / ACC
    scaler.scale(loss).backward()
    run = loss.item() * ACC if run is None else 0.98 * run + 0.02 * loss.item() * ACC
    if (i + 1) % ACC == 0:
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        step += 1
        if step % 20 == 0:
            log("  step %d  KL %.4f  (%.1f s/seq)" % (step, run, (time.time() - t) / (i + 1)))
stu.eval()
stu.gradient_checkpointing_disable()
RESULTS["train"] = {"opt_steps": step, "seqs": len(T_train), "minutes": round((time.time() - t) / 60, 1)}
eval_student(stu, "Q3+adapter")

# %% [markdown]
# ## 5. Export the adapter for llama.cpp (`--lora`)

# %%
from safetensors.torch import save_file

peft_dir = os.path.join(OUT, "lora_peft")
os.makedirs(peft_dir, exist_ok=True)
tensors = {}
for mod in stu.modules():
    if isinstance(mod, Int8Linear) and mod.lora is not None:
        li, nm = mod.name.split(".")
        parent = "self_attn" if nm in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
        base = "base_model.model.model.layers.%s.%s.%s" % (li[1:], parent, nm)
        tensors[base + ".lora_A.weight"] = mod.lora.A.detach().half().cpu().contiguous()
        tensors[base + ".lora_B.weight"] = mod.lora.B.detach().half().cpu().contiguous()
save_file(tensors, os.path.join(peft_dir, "adapter_model.safetensors"))
json.dump({"peft_type": "LORA", "task_type": "CAUSAL_LM", "r": RANK, "lora_alpha": RANK, "lora_dropout": 0.0,
           "target_modules": list(LINEAR_NAMES), "bias": "none", "fan_in_fan_out": False, "inference_mode": True,
           "base_model_name_or_path": BIG},
          open(os.path.join(peft_dir, "adapter_config.json"), "w"), indent=1)
adapter_mb = os.path.getsize(os.path.join(peft_dir, "adapter_model.safetensors")) / 1e6
RESULTS["adapter_mb"] = round(adapter_mb, 1)
if not SIM_ONLY:
    try:
        lora_gguf = os.path.join(OUT, "atlas-q3fix-lora-f16.gguf")
        sh([sys.executable, os.path.join(SRC, "convert_lora_to_gguf.py"), "--base", hf_path, "--outtype", "f16",
            "--outfile", lora_gguf, peft_dir], env=penv)
        shutil.copy(Q3, os.path.join(OUT, os.path.basename(Q3)))
        RESULTS["exported"] = [os.path.basename(lora_gguf), os.path.basename(Q3)]
        log("exported", RESULTS["exported"], "(the adapter only fits THIS Q3_K_M file)")
    except Exception as e:
        RESULTS["export_error"] = str(e)[:800]
        log("!! export failed:", e)

# %% [markdown]
# ## 6. Verdict

# %%
St = RESULTS["students"]
q3, q4, ad = St["Q3_K_M"], St["Q4_K_M"], St["Q3+adapter"]
closure = (q3["kl"] - ad["kl"]) / max(1e-9, q3["kl"] - q4["kl"])
RESULTS["gap_closed"] = round(closure, 3)
passed = ad["kl"] <= 1.1 * q4["kl"] and ad["top1_agree"] >= q4["top1_agree"] - 0.005 and adapter_mb <= 90
detail = "Q3 KL %.4f -> adapter %.4f vs Q4 %.4f (gap closed %.0f%%), top word %.2f%% vs Q4 %.2f%%, adapter %.0f MB%s" % (
    q3["kl"], ad["kl"], q4["kl"], 100 * closure, 100 * ad["top1_agree"], 100 * q4["top1_agree"], adapter_mb,
    " [SIMULATED Q3/Q4]" if SIM_ONLY else "")
verdict("Error-compensating adapter", passed, closure < 0.3, detail)
