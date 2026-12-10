# %% [markdown]
# # Atlas experiment (f): preview-then-skip neurons in the knowledge layers (idea C1, design/HARDWARE-DESIGN.md)
# **Idea:** a knowledge layer adds, for each of its 12,288 neurons j, x_j * W_down[:, j] with
# x_j = silu(W_gate[j,:] h) * (W_up[j,:] h). Most neurons add almost nothing for a given word. If a cheap
# preview of x_j (from the top 2 bit planes of the neuron's two rows) says the neuron is weak, skip it:
# no further planes of its two rows, none of its column. A skipped neuron then costs 2 x 2.25 bits instead
# of 3 x 4.5, in the memory lane AND in the processor lane, for writing AND for reading.
#
# **Measured on held-out text** (KL and same-top-word rate against the untouched reference model):
# 1. the 4-bit file's own damage (RTN 4 bits, groups of 32: the yardstick),
# 2. "oracle" skipping: drop the 30 / 50 / 70% of neurons with the smallest real |x_j| * ||W_down[:, j]|| per word,
# 3. "preview" skipping: the decision comes from the 2-plane preview and one fixed threshold per layer
#    (thresholds set on calibration text; kept neurons use the full rows),
# plus how many of the oracle's neurons the preview finds (2 and 3 planes) and the share of neuron outputs the
# engine's own 8-bit rounding already makes exactly zero (the lossless floor).
#
# **PASS** if preview-driven skipping at 30% costs no more KL than the 4-bit file itself.
# **KILL** if even oracle skipping at 30% costs more KL than the 4-bit file. Otherwise UNCLEAR
# (the idea needs a better predictor). About 15-25 minutes on a T4; hard stop at 45 minutes.

# %%
CFG = dict(hours=0.75, rates=[0.3, 0.5, 0.7], preview_planes=2, recall_planes=[2, 3], n_cal=12, text_eval=32,
           code_eval=6, max_len=448, sample_per_layer=100000, reserve_min=3.0, need_gpu_gb=11.0,
           rtn_bits=4, rtn_group=32, w_bits=4.5, plane_overhead=0.25)
CFG.update(globals().get("SKIP_CFG", {}))
PASS_LINE = ("PASS if skipping 30% of knowledge-layer neurons, chosen by the 2-bit-plane preview, costs no more KL "
             "than the 4-bit file itself costs (held-out text, against the untouched reference)")
KILL_LINE = ("KILL if dropping the 30% weakest neurons per word chosen with perfect knowledge (oracle) "
             "already costs more KL than the 4-bit file itself")
DEADLINE = Deadline(hours=CFG["hours"])
seed_all(0)
RESULTS.update({"idea": "C1 preview-then-skip neurons", "pass_line": PASS_LINE, "kill_line": KILL_LINE, "config": CFG})
RATES = list(CFG["rates"])
PLANES = sorted(set(list(CFG["recall_planes"]) + [CFG["preview_planes"]]))
# Laptop cost law (design/HARDWARE-DESIGN.md): the knowledge layers are 70% of the bytes of a written word
# (output layer included) and 78% of the bytes of a reading pass (no output layer).
MLP_SHARE_WRITE, MLP_SHARE_READ = 0.70, 0.783


def free_leftovers(need_gb):
    """Drop models and tensors an earlier experiment left in this notebook (under any name), then check room."""
    import types
    g = globals()

    def holds(o, depth=0):
        if isinstance(o, (torch.Tensor, nn.Module)):
            return True
        if depth < 3 and isinstance(o, dict):
            return any(holds(v, depth + 1) for v in list(o.values())[:64])
        if depth < 3 and isinstance(o, (list, tuple)):
            return any(holds(v, depth + 1) for v in list(o)[:64])
        return False

    dropped = []
    for k in list(g):
        if k.startswith("__") or k in ("In", "Out", "RESULTS", "CFG"):
            continue
        v = g[k]
        if isinstance(v, (type, types.ModuleType, types.FunctionType, types.BuiltinFunctionType)):
            continue
        try:
            if holds(v):
                del g[k]
                dropped.append(k)
        except Exception:
            pass
    for a in ("stats", "cap", "planes"):
        setattr(SimCfg, a, {} if a == "stats" else None)
    for a in ("last_traceback", "last_value", "last_exc"):
        try:
            setattr(sys, a, None)
        except Exception:
            pass
    gc.collect()
    if not torch.cuda.is_available():
        return None
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    log("freed leftovers %s; GPU free %.1f of %.1f GB" % (dropped, free / 2**30, total / 2**30))
    RESULTS["gpu_free_gb_at_start"] = round(free / 2**30, 2)
    if free / 2**30 < need_gb:
        raise SystemExit("ATLAS: only %.1f GB of GPU memory is free (need %.1f). In Colab: Runtime > Restart session, "
                         "then run this cell again (files and the model cache are kept)." % (free / 2**30, need_gb))
    return free / 2**30


# ----------------------------------------------------------------------------- maths kernels (tested below on tiny tensors)

class SKIP:
    """Global switch for every wrapped knowledge layer."""
    mode = "ref"     # ref | oracle | preview | collect
    rate = 0.0       # share of neurons to drop
    thr = {}         # {rate: tensor[layers]} thresholds on the preview score (from calibration)
    cal = {}         # calibration statistics per layer (collect mode)
    acc = None       # [neurons dropped, neurons seen, dropped that the oracle also drops] for the running condition


def row_preview(w, planes=2, group=128, top=6):
    """The top `planes` bit planes of a 6-bit code with one (min, step) per `group` consecutive inputs of a ROW,
    so a neuron's row can be previewed without reading its other planes."""
    o, i = w.shape
    wg = w.float().view(o, i // group, group)
    lo = wg.amin(-1, keepdim=True)
    step = (wg.amax(-1, keepdim=True) - lo).clamp_min(1e-8) / (2 ** top - 1)
    qv = torch.round((wg - lo) / step).clamp(0, 2 ** top - 1)
    sh = 2 ** (top - planes)
    return (lo + step * (torch.floor(qv / sh) * sh + (sh - 1) / 2.0)).view(o, i).to(w.dtype)


def drop_lowest(score, rate):
    """Keep-mask that drops, for every word, the `rate` share of neurons with the smallest score."""
    k = int(round(rate * score.shape[-1]))
    if k <= 0:
        return torch.ones_like(score, dtype=torch.bool)
    return score > score.kthvalue(k, dim=-1, keepdim=True).values


def floor_share(x, block=256, levels=254.0):
    """Share of neuron outputs that the engine's own 8-bit rounding per block of 256 already turns into exact zeros."""
    xa = x.float().abs()
    n = xa.shape[-1] // block * block
    xb = xa[..., :n].reshape(-1, n // block, block)
    return float(((xb * levels < xb.amax(-1, keepdim=True)) | (xb == 0)).float().mean())


def mlp_act(mlp):
    return getattr(mlp, "act_fn", None) or F.silu


def preview_score(mlp, h, dn, planes):
    """|preview of x_j| * ||W_down[:, j]|| from the top bit planes of the neuron's gate row and up row."""
    g = F.linear(h, row_preview(mlp.gate_proj.ref_weight(), planes))
    u = F.linear(h, row_preview(mlp.up_proj.ref_weight(), planes))
    return (mlp_act(mlp)(g) * u).float().abs() * dn


def collect_stats(mlp, li, h, x, score, dn):
    """Calibration: preview-score samples (for the per-layer thresholds), how many of the oracle's neurons the
    preview finds, how much contribution each choice throws away, and the lossless floor."""
    st = SKIP.cal.setdefault(li, {"sample": [], "n": 0, "floor": 0.0, "recall": {}, "mass_oracle": {}, "mass_preview": {}})
    tot = score.sum(-1).clamp_min(1e-12)
    st["n"] += 1
    st["floor"] += floor_share(x)
    drops = {s: ~drop_lowest(score, s) for s in RATES}
    for s, dr in drops.items():
        st["mass_oracle"][s] = st["mass_oracle"].get(s, 0.0) + float(((score * dr).sum(-1) / tot).mean())
    for pl in PLANES:
        ps = preview_score(mlp, h, dn, pl)
        if pl == CFG["preview_planes"]:
            flat = ps.reshape(-1)
            idx = torch.randint(0, flat.numel(), (min(CFG["sample_per_layer"], flat.numel()),), device=flat.device)
            st["sample"].append(flat[idx].cpu())
        for s, dr in drops.items():
            pdrop = ~drop_lowest(ps, s)
            key = (pl, s)
            found = (pdrop & dr).sum(-1).float() / dr.sum(-1).clamp_min(1).float()
            st["recall"][key] = st["recall"].get(key, 0.0) + float(found.mean())
            st["mass_preview"][key] = st["mass_preview"].get(key, 0.0) + float(((score * pdrop).sum(-1) / tot).mean())


def skip_forward(mlp, li, h):
    """A knowledge layer with optional neuron skipping. Kept neurons are computed exactly as in the reference."""
    x = mlp_act(mlp)(mlp.gate_proj(h)) * mlp.up_proj(h)
    md = SKIP.mode
    if md == "ref":
        return mlp.down_proj(x)
    dn = mlp.down_proj.colnorm2().sqrt()
    score = x.float().abs() * dn
    if md == "oracle":
        keep = drop_lowest(score, SKIP.rate)
    elif md == "preview":
        keep = preview_score(mlp, h, dn, CFG["preview_planes"]) > SKIP.thr[SKIP.rate][li]
        SKIP.acc[2] += int(((~keep) & (~drop_lowest(score, SKIP.rate))).sum())
    else:
        collect_stats(mlp, li, h, x, score, dn)
        return mlp.down_proj(x)
    SKIP.acc[0] += int((~keep).sum())
    SKIP.acc[1] += keep.numel()
    return mlp.down_proj(x * keep.to(x.dtype))


class SkipMLP(nn.Module):
    def __init__(self, mlp, idx):
        super().__init__()
        self.mlp, self.idx = mlp, idx

    def forward(self, h):
        return skip_forward(self.mlp, self.idx, h)


def thresholds_from(cal, layers):
    """One threshold per layer and rate: the rate-quantile of the calibration preview scores."""
    return {s: torch.stack([torch.quantile(torch.cat(cal[li]["sample"]).float(), s) for li in range(layers)]) for s in RATES}


def skip_cost(share):
    """Time left when `share` of the neurons are skipped: a skipped neuron costs 2 preview rows instead of 3 full vectors."""
    saved = 1 - 2 * (CFG["preview_planes"] + CFG["plane_overhead"]) / (3 * CFG["w_bits"])
    fw, fr = 1 - MLP_SHARE_WRITE * saved * share, 1 - MLP_SHARE_READ * saved * share
    return {"saved_per_skipped_neuron": round(saved, 3), "time_factor_write": round(fw, 4), "time_factor_read": round(fr, 4),
            "write_gain_pct": round(100 * (1 / fw - 1), 1), "read_gain_pct": round(100 * (1 / fr - 1), 1)}


class _TinyMLP(nn.Module):
    def __init__(self, d, n, dev):
        super().__init__()
        g = torch.Generator().manual_seed(1)
        self.gate_proj, self.up_proj = Int8Linear(d, n, "t.gate_proj"), Int8Linear(d, n, "t.up_proj")
        self.down_proj = Int8Linear(n, d, "t.down_proj")
        for m_, (o, i) in ((self.gate_proj, (n, d)), (self.up_proj, (n, d)), (self.down_proj, (d, n))):
            m_.set_weight(torch.randn(o, i, generator=g) * 0.06, dev)
        self.act_fn = nn.SiLU()


def skip_selftest():
    """Tiny random tensors: exact identities must hold (hard stop); statistical expectations only leave a note."""
    notes = []
    w = torch.randn(64, 256, generator=torch.Generator().manual_seed(0))
    err = [float((row_preview(w, p) - w).abs().mean()) for p in (2, 3, 6)]
    assert row_preview(w, 2).shape == w.shape and err[0] > err[1] > err[2], "preview error must fall with more planes: %s" % err
    step = float((w.view(64, 2, 128).amax(-1) - w.view(64, 2, 128).amin(-1)).max()) / 63
    assert float((row_preview(w, 6) - w).abs().max()) <= step / 2 + 1e-5, "6 planes must equal 6-bit rounding"
    assert int(torch.unique(row_preview(w, 2)[0, :128]).numel()) <= 4, "2 planes = at most 4 levels per group"
    sc = torch.rand(2, 5, 512, generator=torch.Generator().manual_seed(2))
    keep = drop_lowest(sc, 0.3)
    assert int((~keep).sum(-1).min()) == int((~keep).sum(-1).max()) == int(round(0.3 * 512)), "drop count wrong"
    assert bool((sc.masked_fill(keep, -1.0).amax(-1) <= sc.masked_fill(~keep, 9.0).amin(-1)).all()), "must drop the smallest"
    assert bool(drop_lowest(sc, 0.0).all()), "rate 0 must keep everything"
    z = torch.zeros(1, 2, 512)
    z[..., 0] = 1.0
    assert abs(floor_share(z) - 511.0 / 512.0) < 1e-6 and floor_share(torch.ones(1, 2, 512)) == 0.0, "floor share wrong"
    if (CFG["w_bits"], CFG["preview_planes"], CFG["plane_overhead"]) == (4.5, 2, 0.25):   # design: time x (1 - 0.70 x 0.67 x s)
        assert abs(skip_cost(0.3)["time_factor_write"] - 0.86) < 1e-3 and abs(skip_cost(0.5)["write_gain_pct"] - 30.4) < 0.2, "cost law"
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    saved = (SKIP.mode, SKIP.rate, SKIP.thr, SKIP.cal, SKIP.acc)
    try:
        d, n = 256, 512
        mlp = _TinyMLP(d, n, dev)
        h = torch.randn(1, 6, d, generator=torch.Generator().manual_seed(3)).to(dev, torch.float16)
        ref = mlp.down_proj(mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h)).float()
        SKIP.mode, SKIP.rate, SKIP.acc = "ref", 0.0, [0, 0, 0]
        assert torch.equal(skip_forward(mlp, 0, h).float(), ref), "ref mode must be the plain layer"
        SKIP.mode = "oracle"
        assert torch.equal(skip_forward(mlp, 0, h).float(), ref), "oracle at rate 0 must change nothing"
        SKIP.rate, SKIP.acc = 0.5, [0, 0, 0]
        y = skip_forward(mlp, 0, h).float()
        rel = float((y - ref).norm() / ref.norm())
        assert y.shape == ref.shape and SKIP.acc[1] == 6 * n and 0 <= SKIP.acc[0] - 6 * (n // 2) <= 6, "oracle drop count wrong: %s" % SKIP.acc
        assert 0.0 < rel < 1.0, "dropping the weakest half must change the output a little, not destroy it: %.3f" % rel
        if rel > 0.6:
            notes.append("oracle 50%% changed the tiny layer's output by %.2f (expected < 0.6)" % rel)
        SKIP.mode, SKIP.cal = "collect", {}
        assert torch.equal(skip_forward(mlp, 0, h).float(), ref), "collect mode must not change the output"
        st = SKIP.cal[0]
        assert st["n"] == 1 and len(st["sample"]) == 1 and all((p, s) in st["recall"] for p in PLANES for s in RATES), "statistics missing"
        assert all(0.0 <= v <= 1.0 + 1e-6 for v in st["recall"].values()) and 0.0 <= st["floor"] <= 1.0, "statistics out of range"
        SKIP.thr = {s: t.to(dev) for s, t in thresholds_from(SKIP.cal, 1).items()}
        SKIP.mode, SKIP.rate, SKIP.acc = "preview", RATES[0], [0, 0, 0]
        y = skip_forward(mlp, 0, h).float()
        got = SKIP.acc[0] / max(1, SKIP.acc[1])
        assert y.shape == ref.shape and SKIP.acc[2] <= SKIP.acc[0] <= SKIP.acc[1], "preview counters wrong: %s" % SKIP.acc
        if abs(got - RATES[0]) > 0.1:
            notes.append("preview threshold gave a skip share of %.2f for a target of %.2f on the tiny layer" % (got, RATES[0]))
        lo_p, hi_p = min(PLANES), max(PLANES)
        if hi_p > lo_p and st["recall"][(hi_p, RATES[0])] < st["recall"][(lo_p, RATES[0])] - 0.05:
            notes.append("more preview planes found fewer neurons on the tiny layer")
    except RuntimeError as e:
        if dev != "cpu":
            raise
        notes.append("layer-level part skipped on the CPU (half precision): %s" % repr(e)[:120])
    finally:
        SKIP.mode, SKIP.rate, SKIP.thr, SKIP.cal, SKIP.acc = saved
    return "ok" + ("; notes: " + " | ".join(notes) if notes else "")


# %% [markdown]
# ## 1. Model, calibration text and held-out text

# %%
free_leftovers(CFG["need_gpu_gb"])
check_env()
try:
    RESULTS["selftest"] = skip_selftest()
except Exception as e:
    RESULTS["selftest"] = "FAILED: %s" % repr(e)[:300]
    save_results(stage="selftest_failed")
    raise
log("kernel self-test:", RESULTS["selftest"])
save_results(stage="env")
DEV = devices()[0]
big, big_path = load_big(DEV)
tok = load_tokenizer(big_path)
RESULTS["sanity"] = sanity_check(big, tok, DEV)
save_results(stage="8b_loaded")
shared = find_shared_data()
if shared:
    data = torch.load(shared)
    calib, ev_text = data["train"][:CFG["n_cal"]], data["eval"][:CFG["text_eval"]]
    log("using shared Atlas answers from", shared)
else:
    calib = generate_set(big, tok, make_prompts(CFG["n_cal"], 0), DEV, 200, 12, True, None, "calib-gen")
    ev_text = generate_set(big, tok, make_prompts(16, 1, held_out=True), DEV, 200, 16, False, None, "eval-gen")
ev_code = stdlib_code_chunks(tok, CFG["code_eval"], max_len=384, seed=7) if CFG["code_eval"] else []
evals = ev_text + ev_code
random.Random(0).shuffle(evals)
LAYERS = len(big.model.layers)
with torch.no_grad():   # the wrapped layers must reproduce the model exactly when nothing is skipped
    probe = torch.tensor([chat_ids(tok, "Name three uses of a spreadsheet.")], device=DEV)
    before = big(input_ids=probe).logits.float()
    for li, layer in enumerate(big.model.layers):
        if not all(isinstance(getattr(layer.mlp, nm, None), Int8Linear) for nm in ("gate_proj", "up_proj", "down_proj")):
            raise SystemExit("ATLAS: layer %d has no gate/up/down matrices in the expected form; stop." % li)
        layer.mlp = SkipMLP(layer.mlp, li)
    wrap_diff = float((big(input_ids=probe).logits.float() - before).abs().max())
    del before
RESULTS["wrap_check_max_logit_diff"] = wrap_diff
if not wrap_diff <= 1e-2:
    raise SystemExit("ATLAS: wrapped knowledge layers do not reproduce the model (max logit difference %.3g); stop." % wrap_diff)
NEURONS = big.model.layers[0].mlp.mlp.gate_proj.out_features
RESULTS["data"] = {"calibration_seqs": len(calib), "eval_seqs": len(evals), "eval_answers": len(ev_text),
                   "eval_code_chunks": len(ev_code), "layers": LAYERS, "neurons_per_layer": NEURONS}
log("data:", json.dumps(RESULTS["data"]))

# %% [markdown]
# ## 2. Calibration pass: per-layer thresholds, how well the preview finds weak neurons, the lossless floor

# %%
skipacc = {}


def set_cond(kind, rate):
    SimCfg.mode = "rtn" if kind == "q4" else "ref"
    SimCfg.rtn_bits, SimCfg.rtn_group = CFG["rtn_bits"], CFG["rtn_group"]
    SKIP.mode = kind if kind in ("oracle", "preview", "collect") else "ref"
    SKIP.rate = rate
    SKIP.acc = skipacc.setdefault((kind, rate), [0, 0, 0])


t = time.time()
SKIP.cal = {}
set_cond("collect", 0.0)
n_cal_done = 0
with torch.no_grad():
    for x, m, _ in batches(calib, 1, max_len=CFG["max_len"], shuffle=False):
        if not DEADLINE.ok(CFG["hours"] * 60 * 0.6):   # never spend more than 40% of the budget here
            log("calibration stopped early for time after", n_cal_done, "texts")
            break
        big(input_ids=x.to(DEV))
        n_cal_done += 1
set_cond("ref", 0.0)
if n_cal_done == 0:
    raise SystemExit("ATLAS: no calibration text could be processed in time.")
SKIP.thr = {s: v.to(DEV) for s, v in thresholds_from(SKIP.cal, LAYERS).items()}


def cal_mean(field, key):
    return [SKIP.cal[li][field][key] / SKIP.cal[li]["n"] for li in range(LAYERS)]


def avg(v):
    return sum(v) / len(v)


calib_out = {"texts": n_cal_done, "minutes": round((time.time() - t) / 60, 2),
             "lossless_floor_share": round(avg([SKIP.cal[li]["floor"] / SKIP.cal[li]["n"] for li in range(LAYERS)]), 4),
             "lossless_floor_by_layer": [round(SKIP.cal[li]["floor"] / SKIP.cal[li]["n"], 4) for li in range(LAYERS)], "by_rate": {}}
for s in RATES:
    row = {"oracle_dropped_contribution_share": round(avg(cal_mean("mass_oracle", s)), 4)}
    for pl in PLANES:
        row["preview%d_finds_share" % pl] = round(avg(cal_mean("recall", (pl, s))), 4)
        row["preview%d_dropped_contribution_share" % pl] = round(avg(cal_mean("mass_preview", (pl, s))), 4)
    row["preview%d_finds_by_layer" % CFG["preview_planes"]] = [round(v, 3) for v in cal_mean("recall", (CFG["preview_planes"], s))]
    calib_out["by_rate"]["%g" % s] = row
    log("calibration, skip %d%%: the %d-plane preview finds %.1f%% of the oracle's neurons (%s); contribution thrown away: "
        "oracle %.2f%%, preview %.2f%%" % (100 * s, CFG["preview_planes"], 100 * row["preview%d_finds_share" % CFG["preview_planes"]],
                                         ", ".join("%d planes %.1f%%" % (pl, 100 * row["preview%d_finds_share" % pl]) for pl in PLANES),
                                         100 * row["oracle_dropped_contribution_share"],
                                         100 * row["preview%d_dropped_contribution_share" % CFG["preview_planes"]]))
log("lossless floor: %.2f%% of neuron outputs are already exact zeros after the engine's 8-bit rounding" % (100 * calib_out["lossless_floor_share"]))
RESULTS["calibration"] = calib_out
for li in range(LAYERS):
    SKIP.cal[li]["sample"] = []
save_results(stage="calibration")

# %% [markdown]
# ## 3. Held-out quality: 4-bit file, oracle skipping, preview skipping

# %%
CONDS = [("q4", 0.0)] + [("oracle", s) for s in RATES] + [("preview", s) for s in RATES]
acc = {key: {"kl": 0.0, "agree": 0, "n": 0} for key in CONDS}
done = 0


def summarize(stage, quiet=True):
    out = []
    for key in CONDS:
        a = acc[key]
        n = max(1, a["n"])
        row = {"kind": key[0], "rate": key[1], "kl": a["kl"] / n, "top1_agree": a["agree"] / n, "words": a["n"]}
        if key[0] != "q4":
            dr, seen, both = skipacc.get(key, [0, 0, 0])
            row["skipped_share"] = dr / max(1, seen)
            if key[0] == "preview":
                row["skipped_also_by_oracle_share"] = both / max(1, dr)
            row.update(skip_cost(row["skipped_share"]))
        out.append(row)
    kl_q4 = max(out[0]["kl"], 1e-12)
    for row in out:
        row["kl_vs_4bit_file"] = row["kl"] / kl_q4
        if not quiet:
            log("%-8s %3d%%: KL %.5f (%.2fx the 4-bit file), same top word %.2f%%%s" % (
                row["kind"], 100 * row["rate"], row["kl"], row["kl_vs_4bit_file"], 100 * row["top1_agree"],
                "" if row["kind"] == "q4" else ", skipped %.1f%% -> writing %+.1f%%, reading %+.1f%%" % (
                    100 * row["skipped_share"], row["write_gain_pct"], row["read_gain_pct"])))
    RESULTS["conditions"] = out
    RESULTS["eval_seqs_done"] = done
    RESULTS["eval_words"] = acc[CONDS[0]]["n"]
    save_results(stage=stage)
    return out


t = time.time()
for x, m, _ in batches(evals, 1, max_len=CFG["max_len"], shuffle=False):
    if not DEADLINE.ok(CFG["reserve_min"]):
        log("evaluation stopped early for time after", done, "texts")
        break
    x, m = x.to(DEV), m.to(DEV)
    sel = m.clone()
    sel[:, -1] = False   # score positions that have a next word
    if sel.sum() == 0:
        sel[:, :-1] = True
    with torch.no_grad():
        set_cond("ref", 0.0)
        lp_ref = F.log_softmax(big(input_ids=x).logits[sel].float(), -1)
        p_ref, top_ref = lp_ref.exp(), lp_ref.argmax(-1)
        for key in CONDS:
            set_cond(*key)
            lp = F.log_softmax(big(input_ids=x).logits[sel].float(), -1)
            a = acc[key]
            a["kl"] += float((p_ref * (lp_ref - lp)).sum())
            a["agree"] += int((lp.argmax(-1) == top_ref).sum())
            a["n"] += int(sel.sum())
            del lp
    set_cond("ref", 0.0)
    del lp_ref, p_ref
    done += 1
    if done % 4 == 0 or done == len(evals):
        log("eval %d/%d texts (%.2f min per text)" % (done, len(evals), (time.time() - t) / 60 / done))
        summarize("eval_%d_of_%d" % (done, len(evals)))
if done == 0:
    raise SystemExit("ATLAS: no held-out text could be evaluated in time.")
rows = summarize("eval_done", quiet=False)

# %% [markdown]
# ## 4. Verdict and the numbers for the simulator (design/hwsim.py)

# %%
by = {(r["kind"], r["rate"]): r for r in rows}
kl_q4 = by[("q4", 0.0)]["kl"]
ok_prev = [s for s in RATES if by[("preview", s)]["kl"] <= kl_q4]
ok_orac = [s for s in RATES if by[("oracle", s)]["kl"] <= kl_q4]
use = by[("preview", max(ok_prev))] if ok_prev else None
first = RATES[0]
RESULTS.update({
    "c1_kl_4bit_file": kl_q4,
    "c1_skip_rate": use["skipped_share"] if use else 0.0,
    "c1_time_factor_write": use["time_factor_write"] if use else 1.0,
    "c1_time_factor_read": use["time_factor_read"] if use else 1.0,
    "c1_kl": use["kl"] if use else by[("preview", first)]["kl"],
    "c1_kl_vs_4bit_file": (use or by[("preview", first)])["kl_vs_4bit_file"],
    "c1_top1_agree": (use or by[("preview", first)])["top1_agree"],
    "c1_oracle_skip_rate": max(ok_orac) if ok_orac else 0.0,
    "c1_oracle_kl_vs_4bit_file": {"%g" % s: by[("oracle", s)]["kl_vs_4bit_file"] for s in RATES},
    "c1_preview_kl_vs_4bit_file": {"%g" % s: by[("preview", s)]["kl_vs_4bit_file"] for s in RATES},
    "c1_preview_finds_share": {k: v["preview%d_finds_share" % CFG["preview_planes"]] for k, v in calib_out["by_rate"].items()},
    "c1_lossless_floor_share": calib_out["lossless_floor_share"],
    "hwsim_fields": {
        "c1_skip_rate": "share of knowledge-layer neurons skipped at the largest tested setting whose preview-driven KL stays within the 4-bit file's own KL (0 = none qualifies)",
        "c1_time_factor_write": "multiply the time of a WRITTEN word (memory part and processor part alike) by this = 1 - 0.70 x saved_per_skipped_neuron x c1_skip_rate",
        "c1_time_factor_read": "multiply the time of a READING pass by this = 1 - 0.783 x saved_per_skipped_neuron x c1_skip_rate",
        "c1_kl / c1_kl_vs_4bit_file / c1_top1_agree": "quality at that setting on held-out text against the untouched reference (ratio 1.0 = as much damage as the 4-bit file adds)",
        "c1_oracle_skip_rate": "largest tested share that a perfect predictor could skip within the same KL budget (ceiling for any better preview)",
        "c1_lossless_floor_share": "share of neuron outputs already exactly zero after the engine's 8-bit rounding (skipping these costs nothing)"}})
o1, p1 = by[("oracle", first)], by[("preview", first)]
detail = ("at %d%%: oracle KL %.2fx and preview KL %.2fx the 4-bit file's (%.5f); preview finds %.0f%% of the oracle's neurons; "
          "largest passing share: preview %d%%, oracle %d%%; usable gain writing %+.1f%%, reading %+.1f%% (%d texts, %d words)" % (
              100 * first, o1["kl_vs_4bit_file"], p1["kl_vs_4bit_file"], kl_q4,
              100 * calib_out["by_rate"]["%g" % first]["preview%d_finds_share" % CFG["preview_planes"]],
              100 * (max(ok_prev) if ok_prev else 0), 100 * (max(ok_orac) if ok_orac else 0),
              use["write_gain_pct"] if use else 0.0, use["read_gain_pct"] if use else 0.0, done, RESULTS["eval_words"]))
verdict("Preview-then-skip neurons (C1)", p1["kl"] <= kl_q4, o1["kl"] > kl_q4, detail)
