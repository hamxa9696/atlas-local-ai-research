# %% [markdown]
# # Atlas experiment (g): short-term memory in the query's subspace (idea C3, design/HARDWARE-DESIGN.md)
# **Idea:** for every context word the engine keeps, per layer, a "label" k and a "content" v for each of the
# 8 memory heads (8 x 128 = 1,024 numbers each, 16 bits: 147 KB per word over 36 layers). Attention only uses
# k through q.k and v through W_o v. So keep r numbers per layer instead of 1,024, in 8 bits:
# * labels: c = A^T (k - mean), rebuilt as mean + G c, with A, G chosen to minimise E[(q^T (k - k_rebuilt))^2].
#   The solution is the top eigenvectors of Sigma_q Sigma_k: whiten the labels, keep the directions the
#   QUERIES look at, un-whiten. q is taken in the label's own frame (rotated back by the label's position).
# * contents: the same formula with W_o^T W_o in the place of Sigma_q (v only matters through W_o v).
# * the r directions of a layer are shared out over its 8 heads by importance (each head keeps its own basis).
#
# **The RoPE catch:** Qwen turns q and k by their position. A fixed basis commutes with that turn only when it
# is made of whole rotation planes (coordinate m together with m + 64). So labels are tested twice:
# * "free": the best basis; labels are rebuilt, then turned, before use (bytes saved, attention maths not),
# * "planes": only whole planes are kept, chosen by how much each plane moves the attention scores
#   (bytes AND attention maths saved).
#
# **Measured on held-out texts** (calibration and test never share a text; KL and same-top-word rate of the
# next-word distribution against the untouched model): the 4-bit file's own damage (yardstick), 8-bit rounding
# alone, r = 128 / 256 / 384 for "free" and for "planes", labels only and contents only at 256, and plain PCA at 256.
#
# **PASS** if r = 256 costs at most one tenth of the 4-bit file's own KL (in either label variant).
# **KILL** if r = 256 costs more than one tenth of the 4-bit file's own KL in both variants.
# About 15-20 minutes on a T4 with the model cached and experiment (a)'s texts present; a fresh runtime adds the
# download of Qwen3-8B (about 16 GB, official Hugging Face repo) and about 5 minutes of text writing.
# Hard stop 30 minutes after the model and texts are ready.

# %%
CFG = dict(hours=0.5, ranks=[128, 256, 384], main_rank=256, n_cal=24, cal_code=6, text_eval=32, code_eval=8, max_len=384,
           q_stride=2, mix=0.5, ridge=1e-4, bits=8, scale_per="word", reserve_min=3.0, cal_share=0.25, need_gpu_gb=11.5,
           rtn_bits=4, rtn_group=32, pass_ratio=0.1, wrap_kl_max=1e-2)
CFG.update(globals().get("SUBSPACE_CFG", {}))
PASS_LINE = ("PASS if short-term memory kept as r = 256 numbers per layer in 8 bits (labels AND contents) costs at most "
             "one tenth of the 4-bit file's own KL (held-out texts, against the untouched reference), in either label variant")
KILL_LINE = "KILL if r = 256 costs more than one tenth of the 4-bit file's own KL in both label variants (free basis and whole planes)"
DEADLINE = Deadline(hours=CFG["hours"])
seed_all(0)
RESULTS.update({"idea": "C3 short-term memory in the query's subspace", "pass_line": PASS_LINE, "kill_line": KILL_LINE, "config": CFG})
RANKS = sorted(CFG["ranks"])
# what each test condition does to (labels, contents): the name of the basis used, or None = untouched 16-bit
COND_KV = {"q4": (None, None), "kv8": ("k", "v"), "free": ("k", "v"), "planes": ("planes", "v"),
           "keys": ("k", None), "values": (None, "v"), "pca": ("pk", "pv")}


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


# ----------------------------------------------------------------------------- maths kernels (tested below on a tiny model)

class SUB:
    """Global switch for every wrapped attention layer."""
    mode = "orig"    # orig (the library's own attention) | ref (ours, nothing compressed) | collect | sub
    kmode = None     # basis for the labels: None | "k" | "pk" | "planes"
    vmode = None     # basis for the contents: None | "v" | "pv"
    rank = 0         # numbers kept per layer (over all memory heads), for labels and for contents
    bits = 8         # 0 = no rounding
    ret_len = 2      # what the library's attention returns (length of the tuple; 0 = a bare tensor)
    geom = None      # (query heads, memory heads, numbers per head)
    rope = None      # rotation speeds of the planes (inv_freq)
    cal = {}         # calibration sums per layer
    base = {}        # bases per layer
    keep = {}        # {(basis name, rank): [per layer: bool [memory heads, numbers per head]]}


def sub_state():
    return {a: getattr(SUB, a) for a in ("mode", "kmode", "vmode", "rank", "bits", "ret_len", "geom", "rope", "cal", "base", "keep")}


def rope_cos_sin(inv_freq, T, device):
    """cos and sin tables [T, numbers per head] exactly as the library builds them (plane m = coordinates m and m + half)."""
    ang = torch.arange(T, device=device, dtype=torch.float32)[:, None] * inv_freq.to(device=device, dtype=torch.float32)[None, :]
    emb = torch.cat([ang, ang], -1)
    return emb.cos(), emb.sin()


def turn_half(x):
    h = x.shape[-1] // 2
    return torch.cat([-x[..., h:], x[..., :h]], -1)


def rotate(x, cos, sin):
    """Turn a vector by its position."""
    return x * cos + turn_half(x) * sin


def unrotate(x, cos, sin):
    """Turn back (the inverse of rotate)."""
    return x * cos - turn_half(x) * sin


def oblique_basis(S, M, ridge):
    """Best r numbers for data with covariance S when an error e costs e^T M e.
    Returns enc, dec (columns sorted by importance) and the importance of every direction, so that
    x_rebuilt = dec[:, :r] @ (enc[:, :r].T @ x) minimises E[(x - x_rebuilt)^T M (x - x_rebuilt)] over ALL rank-r
    linear maps; the cost left is the sum of the dropped importances. The r numbers are whitened (unit variance).
    For labels M = Sigma_q: the directions are the top eigenvectors of Sigma_q Sigma_k."""
    S, M = S.detach().double().cpu(), M.detach().double().cpu()
    d = S.shape[0]
    S = (S + S.T) / 2 + ridge * S.diagonal().mean().clamp_min(1e-30) * torch.eye(d, dtype=torch.float64)
    lam, U = torch.linalg.eigh(S)
    lam = lam.clamp_min(float(lam.max()) * 1e-10 + 1e-30)
    Sh = (U * lam.sqrt()) @ U.T
    Si = (U / lam.sqrt()) @ U.T
    C = Sh @ ((M + M.T) / 2) @ Sh
    ev, V = torch.linalg.eigh((C + C.T) / 2)
    ev, V = ev.flip(0).clamp_min(0), V.flip(1)
    return Si @ V, Sh @ V, ev


def pick_top(score, r):
    """Keep-mask (same shape as score) for the r largest entries."""
    flat = score.reshape(-1)
    keep = torch.zeros(flat.numel(), dtype=torch.bool)
    if r >= flat.numel():
        keep[:] = True
    elif r > 0:
        keep[flat.topk(r).indices.cpu()] = True
    return keep.view(score.shape)


def round_bits(c, keep, bits):
    """c [heads, words, numbers]: drop what is not kept, then round to `bits` with ONE scale per context word
    (CFG scale_per = "head": one scale per context word and memory head instead)."""
    c = c * keep[:, None, :].to(c.dtype)
    if not bits:
        return c
    n = 2 ** (bits - 1) - 1
    s = c.abs().amax(dim=((2,) if CFG["scale_per"] == "head" else (0, 2)), keepdim=True).clamp_min(1e-12) / n
    return torch.round(c / s).clamp(-n, n) * s


def ctx_bytes(layers, full, r_k, r_v, bits, scales=1):
    """Bytes of short-term memory per context word. None = untouched (16 bits); else r numbers + `scales` 16-bit scales."""
    def one(r):
        return full * 2.0 if r is None else r * (bits or 16) / 8.0 + 2.0 * scales
    return layers * (one(r_k) + one(r_v))


def mem_bytes(layers, full, r_k, r_v):
    return ctx_bytes(layers, full, r_k, r_v, CFG["bits"], SUB.geom[1] if CFG["scale_per"] == "head" else 1)


def lin_weight(m):
    return m.ref_weight() if isinstance(m, Int8Linear) else m.weight


def new_stats(G, hd, dev):
    def z(*s):
        return torch.zeros(*s, device=dev, dtype=torch.float32)
    return {"n": 0, "wk": z(G), "k1": z(G, hd), "k2": z(G, hd, hd), "v1": z(G, hd), "v2": z(G, hd, hd),
            "q2": z(G, hd, hd), "wq": z(G), "pl": z(G, hd // 2)}


def collect_layer(li, k, v, qr, kr, p, cos, sin):
    """Calibration sums for one layer and one text. k, v [G, T, hd] before the turn; qr [G, n, T, hd] and kr [G, T, hd]
    after it; p [G, n, T, T] attention. Pairs (query word, context word) are weighted half by the real attention and
    half evenly, so both the words that matter and the words that must stay ignored are covered."""
    G, n, T, hd = qr.shape
    half = hd // 2
    if li not in SUB.cal:
        SUB.cal[li] = new_stats(G, hd, k.device)
    st = SUB.cal[li]
    i = torch.arange(T, device=k.device)
    uni = (i[None, :] <= i[:, None]).float() / (i[:, None] + 1).float()      # [T, T], every row sums to 1
    w = CFG["mix"] * p + (1.0 - CFG["mix"]) * uni                             # [G, n, T, T]
    wj = w.sum((1, 2))                                                         # [G, T] weight of each context word
    st["n"] += 1
    st["wk"] += wj.sum(-1)
    for nm, x in (("k", k), ("v", v)):
        xw = x * wj[..., None]
        st[nm + "1"] += xw.sum(1)
        st[nm + "2"] += xw.transpose(1, 2) @ x
    ws = w[:, :, ::CFG["q_stride"]]                                            # [G, n, Tq, T]
    qs = qr[:, :, ::CFG["q_stride"]]                                           # [G, n, Tq, hd]
    for g in range(G):
        qg, wg = qs[g], ws[g]
        # the query seen from the context word's own frame: turned back by that word's position
        qp = unrotate(qg[:, :, None, :], cos[None, None], sin[None, None])    # [n, Tq, T, hd]
        X = (qp * wg.sqrt()[..., None]).reshape(-1, hd)
        st["q2"][g] += X.T @ X
        st["wq"][g] += wg.sum()
        del qp, X
        # how much each rotation plane moves the scores of one query across its context words
        s = qg[:, :, None, :half] * kr[g][None, None, :, :half] + qg[:, :, None, half:] * kr[g][None, None, :, half:]
        m1 = (s * wg[..., None]).sum(2)
        m2 = (s * s * wg[..., None]).sum(2)
        st["pl"][g] += (m2 - m1 * m1).clamp_min(0).sum((0, 1))
        del s, m1, m2


def project(li, which, x):
    """x [G, T, hd] -> rebuilt from the kept, rounded numbers of basis `which`."""
    b = SUB.base[li][which]
    mu = b["mu"][:, None, :]
    c = round_bits((x - mu) @ b["enc"], SUB.keep[(which, SUB.rank)][li], SUB.bits)
    return mu + c @ b["dec"].transpose(1, 2)


def plane_keys(li, kr):
    """Turned labels [G, T, hd] with only whole rotation planes kept, rounded."""
    rms = SUB.base[li]["planes"]["rms"][:, None, :]
    return round_bits(kr / rms, SUB.keep[("planes", SUB.rank)][li], SUB.bits) * rms


def sub_attention(att, li, h):
    """One attention layer written out (batch of one text, no padding), with optional compression of labels and contents."""
    H, G, hd = SUB.geom
    n = H // G
    Bn, T, _ = h.shape
    q = att.q_proj(h).view(Bn, T, H, hd)
    k = att.k_proj(h).view(Bn, T, G, hd)
    v = att.v_proj(h).view(Bn, T, G, hd)
    if getattr(att, "q_norm", None) is not None:
        q = att.q_norm(q)
    if getattr(att, "k_norm", None) is not None:
        k = att.k_norm(k)
    q = q.transpose(1, 2).float().reshape(Bn, G, n, T, hd)
    k = k.transpose(1, 2).float()                                              # [B, G, T, hd]
    v = v.transpose(1, 2).float()
    cos, sin = rope_cos_sin(SUB.rope, T, h.device)
    md = SUB.mode
    if md in ("sub", "collect") and Bn != 1:
        raise RuntimeError("one text at a time")
    if md == "sub":
        if SUB.kmode in ("k", "pk"):
            k = project(li, SUB.kmode, k[0])[None]
        if SUB.vmode:
            v = project(li, SUB.vmode, v[0])[None]
    qr, kr = rotate(q, cos, sin), rotate(k, cos, sin)
    if md == "sub" and SUB.kmode == "planes":
        kr = plane_keys(li, kr[0])[None]
    sc = (qr @ kr[:, :, None].transpose(-1, -2)) * hd ** -0.5                  # [B, G, n, T, T]
    sc = sc.masked_fill(torch.ones(T, T, dtype=torch.bool, device=h.device).triu(1), float("-inf"))
    p = sc.softmax(-1)
    if md == "collect":
        collect_layer(li, k[0], v[0], qr[0], kr[0], p[0], cos, sin)
    out = (p @ v[:, :, None]).reshape(Bn, H, T, hd).transpose(1, 2).reshape(Bn, T, H * hd)
    return att.o_proj(out.to(h.dtype))


class SubAttn(nn.Module):
    def __init__(self, attn, idx):
        super().__init__()
        self.attn, self.idx = attn, idx

    def __getattr__(self, name):   # anything else the library asks of an attention layer comes from the wrapped one
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("attn"), name)

    def forward(self, *args, **kw):
        if SUB.mode == "orig":
            out = self.attn(*args, **kw)
            SUB.ret_len = len(out) if isinstance(out, (tuple, list)) else 0
            return out
        h = kw["hidden_states"] if "hidden_states" in kw else args[0]
        y = sub_attention(self.attn, self.idx, h)
        return y if SUB.ret_len == 0 else (y,) + (None,) * (SUB.ret_len - 1)


def wrap_model(model):
    """Put our attention around every layer's own; read the head layout and the rotation speeds from the model."""
    cfg = model.config
    H = int(cfg.num_attention_heads)
    G = int(getattr(cfg, "num_key_value_heads", None) or H)
    a0 = model.model.layers[0].self_attn
    a0 = a0.attn if isinstance(a0, SubAttn) else a0
    hd = int(a0.q_proj.out_features // H)
    if a0.k_proj.out_features != G * hd or a0.o_proj.in_features != H * hd or H % G or hd % 2:
        raise SystemExit("ATLAS: unexpected attention layout (heads %d, memory heads %d, %d numbers per head); stop." % (H, G, hd))
    inv = None
    for _, m in model.named_modules():
        cand = getattr(m, "inv_freq", None)
        if torch.is_tensor(cand) and cand.numel() == hd // 2:
            inv = cand.detach().float().reshape(-1).cpu()
            break
    if inv is None:
        theta = getattr(cfg, "rope_theta", None) or (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta", 10000.0)
        inv = 1.0 / (float(theta) ** (torch.arange(0, hd, 2).float() / hd))
    SUB.geom, SUB.rope = (H, G, hd), inv
    for li, layer in enumerate(model.model.layers):
        if not isinstance(layer.self_attn, SubAttn):
            layer.self_attn = SubAttn(layer.self_attn, li)
    return H, G, hd


def set_cond(kind, rank=0):
    SimCfg.mode = "rtn" if kind == "q4" else "ref"
    SimCfg.rtn_bits, SimCfg.rtn_group = CFG["rtn_bits"], CFG["rtn_group"]
    if kind in ("orig", "ref", "collect", "q4"):
        SUB.mode, SUB.kmode, SUB.vmode = ("ref" if kind == "q4" else kind), None, None
    else:
        SUB.mode, SUB.rank = "sub", rank
        SUB.kmode, SUB.vmode = COND_KV[kind]


def logits_of(model, x):
    return model(input_ids=x, use_cache=False).logits


def wrap_check(model, x):
    """Our written-out attention must give the same next-word distributions as the library's own."""
    with torch.no_grad():
        set_cond("orig")
        a = logits_of(model, x).float()
        set_cond("ref")
        b = logits_of(model, x).float()
    la, lb = F.log_softmax(a, -1), F.log_softmax(b, -1)
    return {"kl": float((la.exp() * (la - lb)).sum(-1).mean()), "max_logit_diff": float((a - b).abs().max()),
            "same_top_word": float((a.argmax(-1) == b.argmax(-1)).float().mean()), "returns": SUB.ret_len}


def collect(model, texts, dev, max_len, deadline=None, max_min=0.0):
    SUB.cal = {}
    done, t = 0, time.time()
    with torch.no_grad():
        for x, _, _ in batches(texts, 1, max_len=max_len, shuffle=False):
            if deadline is not None and done and ((time.time() - t) / 60 > max_min or not deadline.ok(CFG["reserve_min"])):
                log("calibration stopped early for time after", done, "texts")
                break
            set_cond("collect")
            logits_of(model, x.to(dev))
            done += 1
    set_cond("ref")
    return done


def build_bases(model, ranks, dev):
    """From the calibration sums: bases for labels (query-aware), contents (W_o-aware), plain PCA of both, and the
    choice of whole rotation planes; plus the keep-masks for every rank (a layer's r numbers go to its heads by importance)."""
    H, G, hd = SUB.geom
    n, half, full = H // G, hd // 2, G * hd
    SUB.base, SUB.keep = {}, {}
    eye = torch.eye(hd, dtype=torch.float64)
    left = {}
    layers = list(model.model.layers)
    for li, layer in enumerate(layers):
        st = {a: (b.double().cpu() if torch.is_tensor(b) else b) for a, b in SUB.cal[li].items()}
        Wo = lin_weight(layer.self_attn.attn.o_proj).float()                   # [model width, H * hd]
        parts = {nm: ([], [], [], []) for nm in ("k", "v", "pk", "pv")}
        for g in range(G):
            wk = st["wk"][g].clamp_min(1e-12)
            mk, mv = st["k1"][g] / wk, st["v1"][g] / wk
            Sk = st["k2"][g] / wk - torch.outer(mk, mk)
            Sv = st["v2"][g] / wk - torch.outer(mv, mv)
            Sq = st["q2"][g] / st["wq"][g].clamp_min(1e-12)
            Wg = Wo[:, g * n * hd:(g + 1) * n * hd]
            Go4 = (Wg.T @ Wg).double().cpu().view(n, hd, n, hd)
            Go = sum(Go4[a, :, a, :] for a in range(n))                        # what an error in v costs after W_o
            for nm, S, M, mu in (("k", Sk, Sq, mk), ("v", Sv, Go, mv), ("pk", Sk, eye, mk), ("pv", Sv, eye, mv)):
                enc, dec, ev = oblique_basis(S, M, CFG["ridge"])
                for lst, val in zip(parts[nm], (enc, dec, mu, ev)):
                    lst.append(val)
        SUB.base[li] = {}
        for nm, (encs, decs, mus, evs) in parts.items():
            SUB.base[li][nm] = {"enc": torch.stack(encs).float().to(dev), "dec": torch.stack(decs).float().to(dev),
                                "mu": torch.stack(mus).float().to(dev)}
            score = torch.stack(evs)                                           # [G, hd]
            for r in list(ranks) + [full]:
                kp = pick_top(score, r)
                SUB.keep.setdefault((nm, r), []).append(kp.to(dev))
                left.setdefault((nm, r), []).append(float(score[~kp].sum() / score.sum().clamp_min(1e-30)))
        e = torch.diagonal(st["k2"], dim1=1, dim2=2) / st["wk"].clamp_min(1e-12)[:, None]   # [G, hd] label power per coordinate
        rms = ((e[:, :half] + e[:, half:]) / 2).clamp_min(1e-12).sqrt()
        SUB.base[li]["planes"] = {"rms": torch.cat([rms, rms], -1).float().to(dev)}
        for r in list(ranks) + [full]:
            kp = pick_top(st["pl"], r // 2)                                    # [G, half]
            SUB.keep.setdefault(("planes", r), []).append(torch.cat([kp, kp], -1).to(dev))
            left.setdefault(("planes", r), []).append(float(st["pl"][~kp].sum() / st["pl"].sum().clamp_min(1e-30)))
    out = {}
    for (nm, r), v in sorted(left.items()):
        if r != full:
            out.setdefault(nm, {})["%d" % r] = round(sum(v) / len(v), 5)
    return out


def evaluate(model, evals, conds, dev, max_len, deadline=None, save=None, every=4):
    """KL and same-top-word of every condition against the untouched reference; conds[0] must be the 4-bit file."""
    acc = {key: {} for key in conds}
    done, t = 0, time.time()
    for x, m, chunk in batches(evals, 1, max_len=max_len, shuffle=False):
        if deadline is not None and not deadline.ok(CFG["reserve_min"]):
            log("evaluation stopped early for time after", done, "texts")
            break
        x, m = x.to(dev), m.to(dev)
        sel = m.clone()
        sel[:, -1] = False   # score positions that have a next word
        if sel.sum() == 0:
            sel[:, :-1] = True
        kind = chunk[0].get("kind", "answer")
        with torch.no_grad():
            set_cond("ref")
            lp_ref = F.log_softmax(logits_of(model, x)[sel].float(), -1)
            p_ref, top_ref = lp_ref.exp(), lp_ref.argmax(-1)
            for key in conds:
                set_cond(*key)
                lp = F.log_softmax(logits_of(model, x)[sel].float(), -1)
                a = acc[key].setdefault(kind, [0.0, 0, 0])
                a[0] += float((p_ref * (lp_ref - lp)).sum())
                a[1] += int((lp.argmax(-1) == top_ref).sum())
                a[2] += int(sel.sum())
                del lp
        set_cond("ref")
        del lp_ref, p_ref
        done += 1
        if save is not None and (done % every == 0 or done == len(evals)):
            log("eval %d/%d texts (%.2f min per text)" % (done, len(evals), (time.time() - t) / 60 / done))
            save(acc, done)
    return acc, done


def rows_from(acc, conds, layers, full):
    out = []
    for key in conds:
        tot = [sum(v[i] for v in acc[key].values()) for i in range(3)]
        n = max(1, tot[2])
        kb, vb = COND_KV[key[0]]
        out.append({"kind": key[0], "rank": key[1], "kl": tot[0] / n, "top1_agree": tot[1] / n, "words": tot[2],
                    "bytes_per_ctx_word": mem_bytes(layers, full, key[1] if kb else None, key[1] if vb else None),
                    "kl_by_text_kind": {a: v[0] / max(1, v[2]) for a, v in acc[key].items()}})
    kl_q4 = max(out[0]["kl"], 1e-12)
    for row in out:
        row["kl_vs_4bit_file"] = row["kl"] / kl_q4
    return out


def all_conds(ranks, full, main):
    return ([("q4", 0), ("kv8", full)] + [("free", r) for r in ranks] + [("planes", r) for r in ranks]
            + [("keys", main), ("values", main), ("pca", main)])


def tiny_model(dev):
    """A random 2-layer model of the same family as Qwen3-8B (4 query heads, 2 memory heads, 32 numbers per head),
    stored like the 8B (Int8Linear), so the self-test runs the very code the real run uses."""
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(11)
    cfg = Qwen3Config(hidden_size=128, intermediate_size=256, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, head_dim=32, vocab_size=512, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    m = Qwen3ForCausalLM(cfg)
    with torch.no_grad():
        m.lm_head.weight.mul_(20.0)   # random weights give almost flat next-word odds; make them peaked enough to measure
    m = m.half().to(dev)
    for li, layer in enumerate(m.model.layers):
        for parent in (layer.self_attn, layer.mlp):
            for nm in LINEAR_NAMES:
                old = getattr(parent, nm, None)
                if old is None:
                    continue
                new = Int8Linear(old.in_features, old.out_features, "T%d.%s" % (li, nm))
                new.set_weight(old.weight.detach(), dev)
                setattr(parent, nm, new)
    for p in m.parameters():
        p.requires_grad_(False)
    m.eval()
    return m


def subspace_selftest():
    """Exact identities on small tensors must hold (hard stop). Then the WHOLE pipeline (wrap, check against the
    library's attention, calibrate, bases, every condition) runs on a tiny random model; statistical expectations
    only leave a note."""
    notes = []
    g = torch.Generator().manual_seed(0)
    # 1. the position turn
    inv = 1.0 / (10000.0 ** (torch.arange(0, 16, 2).float() / 16))
    cos, sin = rope_cos_sin(inv, 12, "cpu")
    x, y = torch.randn(12, 16, generator=g), torch.randn(12, 16, generator=g)
    assert cos.shape == (12, 16) and float((unrotate(rotate(x, cos, sin), cos, sin) - x).abs().max()) < 1e-5, "turn back must undo the turn"
    a, b = x[0], y[0]
    s1 = float((rotate(a, cos[7], sin[7]) * rotate(b, cos[3], sin[3])).sum())
    s2 = float((rotate(a, cos[9], sin[9]) * rotate(b, cos[5], sin[5])).sum())
    s3 = float((unrotate(rotate(a, cos[7], sin[7]), cos[3], sin[3]) * b).sum())
    assert abs(s1 - s2) < 1e-4, "scores must depend on the distance only"
    assert abs(s1 - s3) < 1e-4, "the query in the label's frame must give the same score"
    pm = torch.zeros(8, dtype=torch.bool)
    pm[[0, 3, 6]] = True
    m2 = torch.cat([pm, pm]).float()
    assert float((rotate(x * m2, cos, sin) - rotate(x, cos, sin) * m2).abs().max()) < 1e-6, "whole planes must commute with the turn"
    m1 = torch.zeros(16)
    m1[:8] = 1.0
    assert float((rotate(x * m1, cos, sin) - rotate(x, cos, sin) * m1).abs().max()) > 1e-3, "half planes must NOT commute with the turn"
    # 2. the basis: optimal, bi-orthogonal, whitened
    d = 12
    eye = torch.eye(d, dtype=torch.float64)
    A = torch.randn(d, d, generator=g, dtype=torch.float64)
    S = A @ A.T / d + 0.05 * eye
    Bm = torch.randn(d, 5, generator=g, dtype=torch.float64)
    M = Bm @ Bm.T + 0.01 * eye
    enc, dec, ev = oblique_basis(S, M, 0.0)
    assert float((enc.T @ dec - eye).abs().max()) < 1e-8 and float((dec @ enc.T - eye).abs().max()) < 1e-8, "full rank must rebuild exactly"
    assert bool((ev[:-1] >= ev[1:] - 1e-12).all()), "importance must be sorted"

    def cost(P):
        R = eye - P
        return float(torch.trace(M @ R @ S @ R.T))

    lamS, US = torch.linalg.eigh(S)
    for r in (3, 6, 9):
        c = cost(dec[:, :r] @ enc[:, :r].T)
        assert abs(c - float(ev[r:].sum())) <= 1e-8 * (1 + float(ev.sum())), "cost left must equal the dropped importance"
        assert c <= cost(US[:, -r:] @ US[:, -r:].T) + 1e-9, "must not lose to plain PCA"
        Qr = torch.linalg.qr(torch.randn(d, r, generator=g, dtype=torch.float64)).Q
        assert c <= cost(Qr @ Qr.T) + 1e-9, "must not lose to a random basis"
        assert float((enc[:, :r].T @ S @ enc[:, :r] - torch.eye(r, dtype=torch.float64)).abs().max()) < 1e-8, "kept numbers must be whitened"
    encp, decp, evp = oblique_basis(S, eye, 0.0)
    assert float((decp[:, :4] @ encp[:, :4].T - US[:, -4:] @ US[:, -4:].T).abs().max()) < 1e-8, "identity cost must give plain PCA"
    # 3. choosing, rounding, bytes
    sc = torch.rand(3, 8, generator=g)
    kp = pick_top(sc, 7)
    assert int(kp.sum()) == 7 and float(sc[kp].min()) >= float(sc[~kp].max()) and bool(pick_top(sc, 24).all()) and int(pick_top(sc, 0).sum()) == 0, "pick_top"
    c = torch.randn(3, 5, 8, generator=g)
    allk = torch.ones(3, 8, dtype=torch.bool)
    step = c.abs().amax(dim=(0, 2)) / 127   # the largest step either scale choice can give for a word
    assert bool(((round_bits(c, allk, 8) - c).abs().amax(dim=(0, 2)) <= step / 2 + 1e-7).all()), "8-bit rounding error too large"
    assert int(torch.unique(torch.round(round_bits(c, allk, 4)[:, 0] / (round_bits(c, allk, 4)[:, 0].abs().max() / 7))).numel()) <= 15 or CFG["scale_per"] == "head", "4 bits = at most 15 levels per word"
    assert torch.equal(round_bits(c, allk, 0), c) and float(round_bits(c, kp, 8)[~kp[:, None, :].expand(3, 5, 8)].abs().max()) == 0.0, "dropped numbers must be zero"
    assert ctx_bytes(36, 1024, None, None, 8) == 147456 and ctx_bytes(36, 1024, 256, 256, 8) == 36 * (2 * 256 + 4), "bytes per context word"
    # 4. the whole pipeline on a tiny random model
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    saved, cfg_saved = sub_state(), (CFG["q_stride"], CFG["reserve_min"])
    try:
        tiny = tiny_model(dev)
        rng = random.Random(5)
        texts = [{"ids": [rng.randrange(3, 512) for _ in range(rng.randrange(24, 37))], "n_prompt": 4,
                  "kind": "code" if j % 2 else "answer"} for j in range(9)]
        H, G, hd = wrap_model(tiny)
        full = G * hd
        assert (H, G, hd) == (4, 2, 32) and SUB.rope.numel() == 16, "tiny layout wrong: %s" % ((H, G, hd),)
        chk = wrap_check(tiny, torch.tensor([texts[0]["ids"]], device=dev))
        assert chk["kl"] < CFG["wrap_kl_max"], "our attention differs from the library's on the tiny model: %s" % chk
        CFG["q_stride"] = 1
        assert collect(tiny, texts[:6], dev, 64) == 6 and SUB.cal[0]["n"] == 6 and len(SUB.cal) == 2, "calibration sums missing"
        tr = [16, 32, 48]
        left = build_bases(tiny, tr, dev)
        for nm in ("k", "v", "pk", "pv", "planes"):
            for r in tr + [full]:
                kps = SUB.keep[(nm, r)]
                assert len(kps) == 2 and all(int(q_.sum()) == r and q_.shape == (G, hd) for q_ in kps), "keep-mask wrong: %s %d" % (nm, r)
            assert left[nm]["16"] >= left[nm]["48"] - 1e-9, "more numbers must leave less: %s" % left[nm]
        pk = SUB.keep[("planes", 16)][0]
        assert torch.equal(pk[:, :hd // 2], pk[:, hd // 2:]), "planes must be kept whole"
        xt = torch.tensor([texts[6]["ids"]], device=dev)
        with torch.no_grad():
            set_cond("ref")
            lr_ = F.log_softmax(logits_of(tiny, xt).float(), -1)
            SUB.bits = 0
            for kind in ("free", "planes", "pca"):   # everything kept, no rounding: must change (almost) nothing
                set_cond(kind, full)
                lc = F.log_softmax(logits_of(tiny, xt).float(), -1)
                kl = float((lr_.exp() * (lr_ - lc)).sum(-1).mean())
                assert kl < 1e-3, "full rank without rounding must be lossless (%s: KL %.3g)" % (kind, kl)
            SUB.bits = CFG["bits"]
        conds = all_conds(tr, full, 32)
        acc, done = evaluate(tiny, texts[6:], conds, dev, 64)
        rows = rows_from(acc, conds, 2, full)
        by = {(r_["kind"], r_["rank"]): r_ for r_ in rows}
        assert done == 3 and len(rows) == len(conds) and all(r_["words"] > 0 and math.isfinite(r_["kl"]) and r_["kl"] > -1e-4 for r_ in rows), "evaluation rows wrong"
        assert set(by[("free", 16)]["kl_by_text_kind"]) == {"answer", "code"}, "text kinds missing"
        ns = G if CFG["scale_per"] == "head" else 1
        assert by[("free", 32)]["bytes_per_ctx_word"] == 2 * (2 * 32 + 4 * ns) and by[("keys", 32)]["bytes_per_ctx_word"] == 2 * (32 + 2 * ns + 2 * full), "bytes wrong"
        assert by[("q4", 0)]["bytes_per_ctx_word"] == 2 * 4 * full, "untouched memory must cost 16 bits a number"
        if by[("kv8", full)]["kl"] > 1e-3:
            notes.append("8-bit rounding alone cost KL %.4f on the tiny model (expected under 0.001)" % by[("kv8", full)]["kl"])
        if not by[("free", 16)]["kl"] >= by[("free", 48)]["kl"]:
            notes.append("fewer numbers did not cost more on the tiny model (%.4f at 16, %.4f at 48)" % (by[("free", 16)]["kl"], by[("free", 48)]["kl"]))
        if not by[("free", 16)]["kl"] > 1e-6:
            notes.append("keeping a quarter of the numbers changed nothing on the tiny model")
        del tiny
    except RuntimeError as e:
        if dev != "cpu":
            raise
        notes.append("model-level part skipped on the CPU (half precision): %s" % repr(e)[:120])
    finally:
        for a, b in saved.items():
            setattr(SUB, a, b)
        CFG["q_stride"], CFG["reserve_min"] = cfg_saved
        SimCfg.mode = "ref"
    return "ok" + ("; notes: " + " | ".join(notes) if notes else "")


def code_texts(tok, n, max_len, seed):
    """One chunk of real code per file of this machine's Python standard library (so texts never share a file)."""
    import sysconfig
    files = sorted(glob.glob(os.path.join(sysconfig.get_paths()["stdlib"], "*.py")))
    random.Random(seed).shuffle(files)
    out = []
    for f in files:
        if len(out) >= n:
            break
        try:
            ids = tok(open(f, encoding="utf-8").read()[:60000], add_special_tokens=False)["input_ids"]
        except Exception:
            continue
        if len(ids) < max_len + 200:
            continue
        out.append({"ids": ids[200:200 + max_len], "n_prompt": 1, "kind": "code"})
    return out


# %% [markdown]
# ## 1. Model, calibration texts and held-out texts (never the same text in both)

# %%
free_leftovers(CFG["need_gpu_gb"])
check_env()
try:
    RESULTS["selftest"] = subspace_selftest()
except Exception as e:
    RESULTS["selftest"] = "FAILED: %s" % repr(e)[:300]
    save_results(stage="selftest_failed")
    raise
log("kernel self-test:", RESULTS["selftest"])
free_gpu()
save_results(stage="env")
DEV = devices()[0]
big, big_path = load_big(DEV)
tok = load_tokenizer(big_path)
RESULTS["sanity"] = sanity_check(big, tok, DEV)
save_results(stage="8b_loaded")
shared = find_shared_data()
if shared:
    data = torch.load(shared)
    cal_text, ev_text = data["train"][:CFG["n_cal"]], data["eval"][:CFG["text_eval"]]
    log("using shared Atlas answers from", shared)
else:
    cal_text = generate_set(big, tok, make_prompts(CFG["n_cal"], 0), DEV, 200, 12, True, None, "calib-gen")
    ev_text = generate_set(big, tok, make_prompts(16, 1, held_out=True), DEV, 200, 16, False, None, "eval-gen")
# the time budget covers the measurement only: a fresh runtime first downloads the 8B and writes the texts (not counted)
DEADLINE.end = time.time() + CFG["hours"] * 3600
RESULTS["setup_minutes_before_budget"] = round((time.time() - T0) / 60, 1)
code = code_texts(tok, CFG["cal_code"] + CFG["code_eval"], CFG["max_len"], 7)
calib = [dict(c, kind="answer") for c in cal_text] + code[:CFG["cal_code"]]
evals = [dict(c, kind="answer") for c in ev_text] + code[CFG["cal_code"]:]
random.Random(0).shuffle(calib)
random.Random(0).shuffle(evals)
LAYERS = len(big.model.layers)
HEADS, KV_HEADS, HEAD_DIM = wrap_model(big)
FULL = KV_HEADS * HEAD_DIM
probe = torch.tensor([chat_ids(tok, "Name three uses of a spreadsheet.")], device=DEV)
RESULTS["wrap_check"] = wrap_check(big, probe)
log("our attention against the library's:", json.dumps(RESULTS["wrap_check"]))
if not RESULTS["wrap_check"]["kl"] <= CFG["wrap_kl_max"]:
    save_results(stage="wrap_check_failed")
    raise SystemExit("ATLAS: the written-out attention does not reproduce the model (KL %.3g); stop." % RESULTS["wrap_check"]["kl"])
RANKS = [r for r in RANKS if 0 < r < FULL and r % 2 == 0]
MAIN = CFG["main_rank"] if CFG["main_rank"] in RANKS else RANKS[len(RANKS) // 2]
RESULTS["data"] = {"calibration_texts": len(calib), "eval_texts": len(evals), "eval_answers": len(ev_text),
                   "eval_code_chunks": len(evals) - len(ev_text), "layers": LAYERS, "query_heads": HEADS, "memory_heads": KV_HEADS,
                   "numbers_per_head": HEAD_DIM, "numbers_per_layer": FULL, "max_words_per_text": CFG["max_len"],
                   "bytes_per_ctx_word_today": mem_bytes(LAYERS, FULL, None, None)}
log("data:", json.dumps(RESULTS["data"]))
save_results(stage="wrapped")

# %% [markdown]
# ## 2. Calibration: collect q, k, v and build the bases

# %%
t = time.time()
n_cal_done = collect(big, calib, DEV, CFG["max_len"], DEADLINE, CFG["hours"] * 60 * CFG["cal_share"])
if n_cal_done == 0 or len(SUB.cal) != LAYERS:
    raise SystemExit("ATLAS: no calibration text could be processed in time.")
t_col = (time.time() - t) / 60
t = time.time()
left_share = build_bases(big, RANKS, DEV)
SUB.cal = {}
free_gpu()
RESULTS["calibration"] = {"texts": n_cal_done, "collect_minutes": round(t_col, 2), "bases_minutes": round((time.time() - t) / 60, 2),
                          "predicted_cost_left_share": left_share,
                          "note": "share of the calibration cost each basis leaves at each r (k = labels query-aware, v = contents W_o-aware, "
                                  "pk / pv = plain PCA under its own measure, planes = whole rotation planes); a guide only, the KL below decides"}
log("calibration: %d texts in %.1f min; bases in %.1f min; predicted cost left: %s" % (
    n_cal_done, t_col, RESULTS["calibration"]["bases_minutes"], json.dumps(left_share)))
save_results(stage="calibration")

# %% [markdown]
# ## 3. Held-out quality: 4-bit file, 8-bit rounding alone, low rank with the free basis and with whole planes

# %%
CONDS = all_conds(RANKS, FULL, MAIN)
LABEL = {"q4": "4-bit file", "kv8": "8-bit only", "free": "free basis", "planes": "whole planes", "keys": "labels only",
         "values": "contents only", "pca": "plain PCA"}


def summarize(acc, done, stage=None, quiet=True):
    rows = rows_from(acc, CONDS, LAYERS, FULL)
    if not quiet:
        for row in rows:
            log("%-13s r=%4d: KL %.5f (%.3fx the 4-bit file), same top word %.2f%%, %.1f KB per context word" % (
                LABEL[row["kind"]], row["rank"], row["kl"], row["kl_vs_4bit_file"], 100 * row["top1_agree"], row["bytes_per_ctx_word"] / 1024))
    RESULTS["conditions"] = rows
    RESULTS["eval_texts_done"] = done
    RESULTS["eval_words"] = rows[0]["words"]
    save_results(stage=stage or ("eval_%d_of_%d" % (done, len(evals))))
    return rows


acc, done = evaluate(big, evals, CONDS, DEV, CFG["max_len"], DEADLINE, summarize)
if done == 0:
    raise SystemExit("ATLAS: no held-out text could be evaluated in time.")
rows = summarize(acc, done, "eval_done", quiet=False)

# %% [markdown]
# ## 4. Verdict and the numbers for the simulator (design/hwsim.py)

# %%
by = {(r["kind"], r["rank"]): r for r in rows}
kl_q4 = by[("q4", 0)]["kl"]
line = CFG["pass_ratio"] * kl_q4
today = mem_bytes(LAYERS, FULL, None, None)
ok_free = [r for r in RANKS if by[("free", r)]["kl"] <= line]
ok_planes = [r for r in RANKS if by[("planes", r)]["kl"] <= line]
fm, pm_ = by[("free", MAIN)], by[("planes", MAIN)]
best = fm if fm["kl"] <= pm_["kl"] else pm_
use_r = min(ok_free + ok_planes) if (ok_free or ok_planes) else 0
use_bytes = mem_bytes(LAYERS, FULL, use_r, use_r) if use_r else today
RESULTS.update({
    "c3_kl_4bit_file": kl_q4,
    "c3_pass_line_kl": line,
    "c3_rank": use_r,
    "c3_bytes_per_ctx_word": use_bytes,
    "c3_kv_bytes_factor": use_bytes / today,
    "c3_planes_rank": min(ok_planes) if ok_planes else 0,
    "c3_attn_maths_factor": (min(ok_planes) / FULL) if ok_planes else 1.0,
    "c3_kl": best["kl"],
    "c3_kl_vs_4bit_file": best["kl_vs_4bit_file"],
    "c3_top1_agree": best["top1_agree"],
    "c3_free_kl_vs_4bit_file": {"%d" % r: by[("free", r)]["kl_vs_4bit_file"] for r in RANKS},
    "c3_planes_kl_vs_4bit_file": {"%d" % r: by[("planes", r)]["kl_vs_4bit_file"] for r in RANKS},
    "c3_kv8_kl_vs_4bit_file": by[("kv8", FULL)]["kl_vs_4bit_file"],
    "c3_keys_only_kl_vs_4bit_file": by[("keys", MAIN)]["kl_vs_4bit_file"],
    "c3_values_only_kl_vs_4bit_file": by[("values", MAIN)]["kl_vs_4bit_file"],
    "c3_pca_kl_vs_4bit_file": by[("pca", MAIN)]["kl_vs_4bit_file"],
    "c3_bytes_per_ctx_word_by_rank": {"%d" % r: mem_bytes(LAYERS, FULL, r, r) for r in RANKS},
    "c3_saved_reading_mb_2118_words": 2118 * use_bytes / 1e6,
    "c3_engine_memory_gb_20480_words": 20480 * use_bytes / 1e9,
    "hwsim_fields": {
        "c3_rank": "smallest tested r (numbers kept per layer, for labels and for contents) whose KL stays within one tenth of the 4-bit file's own KL, in either label variant (0 = none qualifies)",
        "c3_bytes_per_ctx_word / c3_kv_bytes_factor": "bytes of short-term memory per context word at c3_rank, and the same divided by today's 147,456: multiply the saved-reading file size, its SSD loading time and the engine's short-term memory by this factor (1.0 = no gain)",
        "c3_planes_rank / c3_attn_maths_factor": "smallest tested r that also passes with whole rotation planes for the labels (0 = none); only then the attention maths shrinks too: multiply the per-context-word attention time (kv_ctx term) by c3_attn_maths_factor = c3_planes_rank / 1024 (1.0 = bytes only)",
        "c3_kl / c3_kl_vs_4bit_file / c3_top1_agree": "quality at r = %d (the better label variant) on held-out texts against the untouched reference (ratio 0.1 = the pass line)" % MAIN,
        "c3_kv8_kl_vs_4bit_file": "cost of 8-bit rounding alone (all 1,024 numbers kept): the quality side of today's kv_bits = 8 knob",
        "c3_keys_only / c3_values_only / c3_pca": "at r = %d: only labels compressed, only contents compressed, and plain PCA for both (shows where the damage comes from and what the query-aware basis buys)" % MAIN,
        "c3_saved_reading_mb_2118_words / c3_engine_memory_gb_20480_words": "the measured 312 MB saved reading and the engine's 3.0 GB short-term memory at c3_bytes_per_ctx_word"}})
detail = ("at r = %d: free basis KL %.3fx and whole planes KL %.3fx the 4-bit file's (%.5f; line 0.100x); 8-bit rounding alone %.3fx; "
          "labels only %.3fx, contents only %.3fx, plain PCA %.3fx; smallest passing r: free %d, planes %d; memory per context word "
          "%.1f KB (today %.1f KB) (%d texts, %d words, at most %d words of context)" % (
              MAIN, fm["kl_vs_4bit_file"], pm_["kl_vs_4bit_file"], kl_q4, by[("kv8", FULL)]["kl_vs_4bit_file"],
              by[("keys", MAIN)]["kl_vs_4bit_file"], by[("values", MAIN)]["kl_vs_4bit_file"], by[("pca", MAIN)]["kl_vs_4bit_file"],
              min(ok_free) if ok_free else 0, min(ok_planes) if ok_planes else 0, use_bytes / 1024, today / 1024,
              done, RESULTS["eval_words"], CFG["max_len"]))
finite = all(math.isfinite(v) for v in (kl_q4, fm["kl"], pm_["kl"]))
verdict("Short-term memory in the query's subspace (C3)", finite and best["kl"] <= line, finite and best["kl"] > line, detail)
