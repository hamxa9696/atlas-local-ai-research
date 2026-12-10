# %% [markdown]
# # Atlas experiment (f2): cheaper previews for skip-neurons (idea C1, follow-up to experiment f)
# **Why:** experiment (f) passed on quality (about 48% of knowledge-layer neurons skipped inside the 4-bit file's own
# KL), but the laptop test (design/C1-LAPTOP.md, bench/c1bench) showed its preview is too expensive for the
# processor: looking at the top 2 bit planes of BOTH rows of every neuron costs a full pass over two matrices.
# Two cheaper previews are compared here, with the same data, the same yardstick and the same pass rule as (f):
# * **gate2**: the top 2 bit planes of the neuron's GATE row only (half the preview work and bytes). The up row is
#   replaced by a fixed number per neuron (the length of its up row) times the size of the input.
# * **gate1s** ("1-bit preview"): the top 1 bit plane of the gate row against only the SIGN of each input (times the
#   input's mean size). On the laptop that is AND + bit counting instead of multiplications.
#
# **Measured on held-out text** (KL and same-top-word rate against the untouched reference model):
# 1. the 4-bit file's own damage (RTN 4 bits, groups of 32: the yardstick),
# 2. each preview at 30 / 45 / 50 / 60 / 70% skip (one fixed threshold per layer from calibration text; kept neurons
#    are computed exactly),
# 3. one anchor: the preview of experiment (f) (both rows, 2 planes) at 50%,
# plus, from calibration text, how many of the oracle's neurons each preview finds (also for a 1-bit preview of both
# rows, "both1s").
#
# **PASS** if at least one of the two cheap previews, skipping 30%, costs no more KL than the 4-bit file itself.
# **KILL** if neither does. The number that decides the laptop work: the largest skip share each preview can reach
# inside that KL budget (laptop line: gate2 at 45% or more). About 20 minutes on a T4; hard stop at 25 minutes.

# %%
CFG = dict(hours=0.42, rates=[0.3, 0.45, 0.5, 0.6, 0.7], kinds=["gate2", "gate1s"],
           recall_kinds=["both2", "gate2", "gate1s", "both1s"], anchors=[["both2", 0.5]], n_cal=8, cal_share=0.3,
           text_eval=24, code_eval=4, max_len=448, sample_per_layer=60000, reserve_min=1.5, need_gpu_gb=11.0,
           rtn_bits=4, rtn_group=32, w_bits=4.5, plane_overhead=0.25, laptop_line=0.45)
CFG.update(globals().get("SKIP2_CFG", {}))
PASS_LINE = ("PASS if skipping 30% of knowledge-layer neurons, chosen by the gate-only 2-plane preview or by the 1-bit "
             "sign preview, costs no more KL than the 4-bit file itself costs (held-out text, against the untouched reference)")
KILL_LINE = "KILL if neither cheap preview stays within the 4-bit file's own KL at 30% skip"
DEADLINE = Deadline(hours=CFG["hours"])
seed_all(0)
RESULTS.update({"idea": "C1 cheaper previews (gate-only, 1-bit)", "pass_line": PASS_LINE, "kill_line": KILL_LINE, "config": CFG})
RATES = list(CFG["rates"])
# preview kinds: (rows looked at, bit planes, what is used of the input)
PREVIEWS = {"both2": ("both", 2, "full"), "gate2": ("gate", 2, "full"), "gate1s": ("gate", 1, "sign"), "both1s": ("both", 1, "sign")}
KINDS = list(CFG["kinds"])                                        # previews tested on held-out text at every rate
ANCHORS = [(k, float(s)) for k, s in CFG["anchors"]]              # extra held-out conditions (preview kind or "oracle")
THR_KINDS = KINDS + [k for k, _ in ANCHORS if k in PREVIEWS and k not in KINDS]   # previews that need thresholds
RECALL_KINDS = THR_KINDS + [k for k in CFG["recall_kinds"] if k not in THR_KINDS]
THR_RATES = sorted(set(RATES + [s for _, s in ANCHORS]))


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
    kind = ""        # which preview decides in "preview" mode
    rate = 0.0       # share of neurons to drop
    thr = {}         # {(kind, rate): tensor[layers]} thresholds on the preview score (from calibration)
    cal = {}         # calibration statistics per layer (collect mode)
    acc = None       # [neurons dropped, neurons seen, dropped that the oracle also drops] for the running condition
    upn = {}         # {layer: length of every neuron's up row} (fixed numbers, used by the gate-only previews)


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


def mlp_act(mlp):
    return getattr(mlp, "act_fn", None) or F.silu


def sign_input(h):
    """The input reduced to one bit per number: its sign, times the mean size of the input (one number per word)."""
    return ((h > 0).to(h.dtype) * 2 - 1) * (h.float().abs().sum(-1, keepdim=True) / h.shape[-1]).to(h.dtype)


def up_length(mlp, li):
    if li not in SKIP.upn:
        SKIP.upn[li] = mlp.up_proj.ref_weight().float().pow(2).sum(-1).sqrt()
    return SKIP.upn[li]


def preview_score(mlp, li, h, dn, kind, cache=None):
    """Preview of |x_j| * ||W_down[:, j]||. 'both' kinds preview the gate row and the up row (experiment f);
    'gate' kinds preview the gate row only and stand in for |u_j| with ||W_up[j, :]|| * rms(h)."""
    rows, planes, inp = PREVIEWS[kind]
    cache = {} if cache is None else cache

    def part(name, lin):
        key = (name, planes, inp)
        if key not in cache:
            cache[key] = F.linear(sign_input(h) if inp == "sign" else h, row_preview(lin.ref_weight(), planes))
        return cache[key]
    g = mlp_act(mlp)(part("gate", mlp.gate_proj))
    if rows == "both":
        return (g * part("up", mlp.up_proj)).float().abs() * dn
    rms = (h.float().pow(2).sum(-1, keepdim=True) / h.shape[-1]).sqrt()
    return g.float().abs() * rms * (up_length(mlp, li) * dn)


def collect_stats(mlp, li, h, x, score, dn):
    """Calibration: preview-score samples (for the per-layer thresholds), how many of the oracle's neurons each
    preview finds and how much contribution each choice throws away."""
    st = SKIP.cal.setdefault(li, {"sample": {k: [] for k in THR_KINDS}, "n": 0, "recall": {}, "mass_oracle": {}, "mass_preview": {}})
    tot = score.sum(-1).clamp_min(1e-12)
    st["n"] += 1
    drops = {s: ~drop_lowest(score, s) for s in RATES}
    for s, dr in drops.items():
        st["mass_oracle"][s] = st["mass_oracle"].get(s, 0.0) + float(((score * dr).sum(-1) / tot).mean())
    cache = {}
    for kind in RECALL_KINDS:
        ps = preview_score(mlp, li, h, dn, kind, cache)
        if kind in THR_KINDS:
            flat = ps.reshape(-1)
            idx = torch.randint(0, flat.numel(), (min(CFG["sample_per_layer"], flat.numel()),), device=flat.device)
            st["sample"][kind].append(flat[idx].cpu())
        for s, dr in drops.items():
            pdrop = ~drop_lowest(ps, s)
            key = (kind, s)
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
        keep = preview_score(mlp, li, h, dn, SKIP.kind) > SKIP.thr[(SKIP.kind, SKIP.rate)][li]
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
    """One threshold per preview kind, rate and layer: the rate-quantile of the calibration preview scores."""
    return {(k, s): torch.stack([torch.quantile(torch.cat(cal[li]["sample"][k]).float(), s) for li in range(layers)])
            for k in THR_KINDS for s in THR_RATES}


def skip_bytes(kind, share):
    """Bytes of the knowledge layers still fetched when `share` of the neurons are skipped: a skipped neuron costs
    only its preview (planes + 0.25 bits of scales, for one or two rows) instead of three 4.5-bit vectors.
    This is the memory side only. Processor time must come from bench/c1bench on the laptop, not from here."""
    rows, planes, _ = PREVIEWS[kind]
    saved = 1 - (2 if rows == "both" else 1) * (planes + CFG["plane_overhead"]) / (3 * CFG["w_bits"])
    return {"bytes_saved_per_skipped_neuron": round(saved, 3), "mlp_bytes_factor": round(1 - saved * share, 4)}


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
    err = [float((row_preview(w, p) - w).abs().mean()) for p in (1, 2, 3, 6)]
    assert row_preview(w, 2).shape == w.shape and err[0] > err[1] > err[2] > err[3], "preview error must fall with more planes: %s" % err
    step = float((w.view(64, 2, 128).amax(-1) - w.view(64, 2, 128).amin(-1)).max()) / 63
    assert float((row_preview(w, 6) - w).abs().max()) <= step / 2 + 1e-5, "6 planes must equal 6-bit rounding"
    assert int(torch.unique(row_preview(w, 2)[0, :128]).numel()) <= 4, "2 planes = at most 4 levels per group"
    assert int(torch.unique(row_preview(w, 1)[0, :128]).numel()) <= 2, "1 plane = at most 2 levels per group"
    hs = torch.randn(1, 3, 64, generator=torch.Generator().manual_seed(5))
    sg = sign_input(hs)
    mean_abs = float(hs[..., 0:64].abs().sum()) / (3 * 64)
    assert sg.shape == hs.shape and bool(((sg > 0) == (hs > 0)).all()), "sign preview must keep every sign"
    assert int(torch.unique(sg.abs()).numel()) <= 3 and abs(float(sg.abs().sum()) / (3 * 64) - mean_abs) < 1e-4, "sign preview size wrong"
    sc = torch.rand(2, 5, 512, generator=torch.Generator().manual_seed(2))
    keep = drop_lowest(sc, 0.3)
    assert int((~keep).sum(-1).min()) == int((~keep).sum(-1).max()) == int(round(0.3 * 512)), "drop count wrong"
    assert bool((sc.masked_fill(keep, -1.0).amax(-1) <= sc.masked_fill(~keep, 9.0).amin(-1)).all()), "must drop the smallest"
    assert bool(drop_lowest(sc, 0.0).all()), "rate 0 must keep everything"
    if (CFG["w_bits"], CFG["plane_overhead"]) == (4.5, 0.25):
        assert abs(skip_bytes("both2", 0.5)["mlp_bytes_factor"] - (1 - 0.5 * (1 - 4.5 / 13.5))) < 1e-3, "byte law (both rows)"
        assert abs(skip_bytes("gate2", 0.5)["mlp_bytes_factor"] - (1 - 0.5 * (1 - 2.25 / 13.5))) < 1e-3, "byte law (gate row)"
        assert skip_bytes("gate1s", 0.5)["mlp_bytes_factor"] < skip_bytes("gate2", 0.5)["mlp_bytes_factor"], "1 plane must cost fewer bytes"
    assert all(k in PREVIEWS for k in RECALL_KINDS) and all(k in PREVIEWS or k == "oracle" for k, _ in ANCHORS), "unknown preview kind"
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    saved = (SKIP.mode, SKIP.kind, SKIP.rate, SKIP.thr, SKIP.cal, SKIP.acc, SKIP.upn)
    try:
        d, n = 256, 512
        mlp = _TinyMLP(d, n, dev)
        h = torch.randn(1, 6, d, generator=torch.Generator().manual_seed(3)).to(dev, torch.float16)
        ref = mlp.down_proj(mlp.act_fn(mlp.gate_proj(h)) * mlp.up_proj(h)).float()
        SKIP.mode, SKIP.rate, SKIP.acc, SKIP.upn = "ref", 0.0, [0, 0, 0], {}
        assert torch.equal(skip_forward(mlp, 0, h).float(), ref), "ref mode must be the plain layer"
        SKIP.mode = "oracle"
        assert torch.equal(skip_forward(mlp, 0, h).float(), ref), "oracle at rate 0 must change nothing"
        SKIP.rate, SKIP.acc = 0.5, [0, 0, 0]
        y = skip_forward(mlp, 0, h).float()
        rel = float((y - ref).norm() / ref.norm())
        assert y.shape == ref.shape and SKIP.acc[1] == 6 * n and 0 <= SKIP.acc[0] - 6 * (n // 2) <= 6, "oracle drop count wrong: %s" % SKIP.acc
        assert 0.0 < rel < 1.0, "dropping the weakest half must change the output a little, not destroy it: %.3f" % rel
        SKIP.mode, SKIP.cal = "collect", {}
        assert torch.equal(skip_forward(mlp, 0, h).float(), ref), "collect mode must not change the output"
        st = SKIP.cal[0]
        assert st["n"] == 1 and all(len(st["sample"][k]) == 1 for k in THR_KINDS), "samples missing"
        assert all((k, s) in st["recall"] for k in RECALL_KINDS for s in RATES), "statistics missing"
        assert all(0.0 <= v <= 1.0 + 1e-6 for v in st["recall"].values()), "statistics out of range"
        assert tuple(up_length(mlp, 0).shape) == (n,), "up-row lengths have the wrong shape"
        SKIP.thr = {key: t.to(dev) for key, t in thresholds_from(SKIP.cal, 1).items()}
        assert all((k, s) in SKIP.thr for k in THR_KINDS for s in THR_RATES), "thresholds missing"
        for kind in THR_KINDS:
            SKIP.mode, SKIP.kind, SKIP.rate, SKIP.acc = "preview", kind, RATES[0], [0, 0, 0]
            y = skip_forward(mlp, 0, h).float()
            got = SKIP.acc[0] / max(1, SKIP.acc[1])
            assert y.shape == ref.shape and SKIP.acc[1] == 6 * n and SKIP.acc[2] <= SKIP.acc[0] <= SKIP.acc[1], "preview counters wrong (%s): %s" % (kind, SKIP.acc)
            if abs(got - RATES[0]) > 0.1:
                notes.append("%s threshold gave a skip share of %.2f for a target of %.2f on the tiny layer" % (kind, got, RATES[0]))
        chance = RATES[0]
        for kind in RECALL_KINDS:
            if st["recall"][(kind, RATES[0])] < chance:
                notes.append("%s found fewer of the oracle's neurons than chance on the tiny random layer (%.2f)" % (kind, st["recall"][(kind, RATES[0])]))
    except RuntimeError as e:
        if dev != "cpu":
            raise
        notes.append("layer-level part skipped on the CPU (half precision): %s" % repr(e)[:120])
    finally:
        SKIP.mode, SKIP.kind, SKIP.rate, SKIP.thr, SKIP.cal, SKIP.acc, SKIP.upn = saved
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
# ## 2. Calibration pass: per-layer thresholds for every preview, and how well each preview finds weak neurons

# %%
skipacc = {}


def set_cond(kind, rate):
    SimCfg.mode = "rtn" if kind == "q4" else "ref"
    SimCfg.rtn_bits, SimCfg.rtn_group = CFG["rtn_bits"], CFG["rtn_group"]
    SKIP.mode = "preview" if kind in PREVIEWS else (kind if kind in ("oracle", "collect") else "ref")
    SKIP.kind = kind
    SKIP.rate = rate
    SKIP.acc = skipacc.setdefault((kind, rate), [0, 0, 0])


t = time.time()
SKIP.cal, SKIP.upn = {}, {}
set_cond("collect", 0.0)
n_cal_done = 0
with torch.no_grad():
    for x, m, _ in batches(calib, 1, max_len=CFG["max_len"], shuffle=False):
        if n_cal_done and not DEADLINE.ok(CFG["hours"] * 60 * (1 - CFG["cal_share"])):   # keep most of the budget for held-out text
            log("calibration stopped early for time after", n_cal_done, "texts")
            break
        big(input_ids=x.to(DEV))
        n_cal_done += 1
set_cond("ref", 0.0)
SKIP.thr = {key: v.to(DEV) for key, v in thresholds_from(SKIP.cal, LAYERS).items()}


def cal_mean(field, key):
    return [SKIP.cal[li][field][key] / SKIP.cal[li]["n"] for li in range(LAYERS)]


def avg(v):
    return sum(v) / len(v)


calib_out = {"texts": n_cal_done, "minutes": round((time.time() - t) / 60, 2), "by_rate": {}}
for s in RATES:
    row = {"oracle_dropped_contribution_share": round(avg(cal_mean("mass_oracle", s)), 4)}
    for kind in RECALL_KINDS:
        row["%s_finds_share" % kind] = round(avg(cal_mean("recall", (kind, s))), 4)
        row["%s_dropped_contribution_share" % kind] = round(avg(cal_mean("mass_preview", (kind, s))), 4)
    for kind in KINDS:
        row["%s_finds_by_layer" % kind] = [round(v, 3) for v in cal_mean("recall", (kind, s))]
    calib_out["by_rate"]["%g" % s] = row
    log("calibration, skip %d%%: share of the oracle's neurons found: %s; contribution thrown away: oracle %.2f%%, %s" % (
        100 * s, ", ".join("%s %.1f%%" % (k, 100 * row["%s_finds_share" % k]) for k in RECALL_KINDS),
        100 * row["oracle_dropped_contribution_share"],
        ", ".join("%s %.2f%%" % (k, 100 * row["%s_dropped_contribution_share" % k]) for k in RECALL_KINDS)))
RESULTS["calibration"] = calib_out
for li in range(LAYERS):
    SKIP.cal[li]["sample"] = {}
save_results(stage="calibration")

# %% [markdown]
# ## 3. Held-out quality: 4-bit file, each cheap preview at every rate, the anchor

# %%
CONDS = [("q4", 0.0)] + [(k, s) for s in RATES for k in KINDS] + ANCHORS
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
            if key[0] in PREVIEWS:
                row["skipped_also_by_oracle_share"] = both / max(1, dr)
                row.update(skip_bytes(key[0], row["skipped_share"]))
        out.append(row)
    kl_q4 = max(out[0]["kl"], 1e-12)
    for row in out:
        row["kl_vs_4bit_file"] = row["kl"] / kl_q4
        row["within_4bit_budget"] = bool(row["kl"] <= kl_q4)
        if not quiet:
            log("%-8s %3d%%: KL %.5f (%.2fx the 4-bit file), same top word %.2f%%%s" % (
                row["kind"], 100 * row["rate"], row["kl"], row["kl_vs_4bit_file"], 100 * row["top1_agree"],
                "" if row["kind"] == "q4" else ", really skipped %.1f%%" % (100 * row["skipped_share"])))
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
# ## 4. Verdict and the numbers to read

# %%
by = {(r["kind"], r["rate"]): r for r in rows}
kl_q4 = by[("q4", 0.0)]["kl"]
first = RATES[0]
best = {}
for k in KINDS:
    ok = [s for s in RATES if by[(k, s)]["kl"] <= kl_q4]
    use = by[(k, max(ok))] if ok else None
    best[k] = {"max_pass_rate": max(ok) if ok else 0.0, "passing_rates": ok,
               "skipped_share": use["skipped_share"] if use else 0.0,
               "kl_vs_4bit_file": (use or by[(k, first)])["kl_vs_4bit_file"],
               "top1_agree": (use or by[(k, first)])["top1_agree"],
               "mlp_bytes_factor": use["mlp_bytes_factor"] if use else 1.0}
winner = max(KINDS, key=lambda k: (best[k]["skipped_share"], -KINDS.index(k)))
RESULTS.update({
    "f2_kl_4bit_file": kl_q4,
    "f2_best": best,
    "f2_winner": winner if best[winner]["max_pass_rate"] > 0 else "none",
    "f2_kl_vs_4bit_file": {k: {"%g" % s: by[(k, s)]["kl_vs_4bit_file"] for s in RATES} for k in KINDS},
    "f2_top1_agree": {k: {"%g" % s: by[(k, s)]["top1_agree"] for s in RATES} for k in KINDS},
    "f2_skipped_share": {k: {"%g" % s: by[(k, s)]["skipped_share"] for s in RATES} for k in KINDS},
    "f2_finds_share": {k: {r_: v["%s_finds_share" % k] for r_, v in calib_out["by_rate"].items()} for k in RECALL_KINDS},
    "f2_anchors": [by[a_] for a_ in ANCHORS],
    "f2_laptop_line_met": {k: bool(best[k]["skipped_share"] >= CFG["laptop_line"] - 0.02) for k in KINDS},
    "f2_fields": {
        "f2_best": "per cheap preview: largest tested skip setting whose KL stays within the 4-bit file's own KL (max_pass_rate; 0 = none), the share of neurons really skipped there, its KL ratio and same-top-word rate, and the share of knowledge-layer bytes still fetched (memory side only)",
        "f2_kl_vs_4bit_file": "per preview and skip setting: KL divided by the 4-bit file's KL (1.0 or less = inside the budget)",
        "f2_skipped_share": "per preview and skip setting: share of neurons really skipped on held-out text (thresholds come from calibration text, so it differs a little from the setting)",
        "f2_finds_share": "calibration: share of the oracle's weakest neurons each preview also picks (both2 = the preview of experiment f; both1s = 1-bit preview of both rows)",
        "f2_anchors": "the preview of experiment (f) (both rows, 2 planes) at 50% on the same held-out text, for comparison",
        "f2_laptop_line_met": "true if the preview really skips about 45% or more inside the KL budget (the line set in design/C1-LAPTOP.md for building the laptop kernel)",
        "speed": "NOT estimated here: processor time per preview must be measured with bench/c1bench on the laptop"}})
detail = ("4-bit file KL %.5f; " % kl_q4 + "; ".join(
    "%s: at %d%% KL %.2fx, largest passing setting %d%% (really skipped %.1f%%, same top word %.1f%%)" % (
        k, 100 * first, by[(k, first)]["kl_vs_4bit_file"], 100 * best[k]["max_pass_rate"], 100 * best[k]["skipped_share"],
        100 * best[k]["top1_agree"]) for k in KINDS) + "; anchors: " + ", ".join(
    "%s %d%% KL %.2fx" % (a_[0], 100 * a_[1], by[a_]["kl_vs_4bit_file"]) for a_ in ANCHORS) +
    " (%d texts, %d words)" % (done, RESULTS["eval_words"]))
passed = any(by[(k, first)]["kl"] <= kl_q4 for k in KINDS)
verdict("Cheaper previews for skip-neurons (C1, f2)", passed, not passed, detail)
