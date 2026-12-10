# %% [markdown]
# # Atlas experiment (e): certified short-list for the word chooser (idea C2, design/HARDWARE-DESIGN.md)
# **Idea:** to pick the next word the laptop reads the whole output layer (151,936 rows x 4,096 numbers,
# 0.51 GB = 11% of the bytes fetched per written word) although Atlas only needs the single best row.
# Keep a small preview of every row (r numbers in 8 bits) plus one "how much is left out" number per row.
# For each word: preview score + (left-out size of the row) x (left-out size of the hidden state) is an
# upper bound on the real score. Only rows whose bound reaches the best real score must be fetched.
# The chosen word is provably the same.
#
# **Maths:** with h' = T h and w' = T^-T w (any invertible T keeps w'.h' = w.h), an orthonormal basis Q
# (d x r), c_i = Q^T w'_i stored in 8 bits as cq_i, a = Q^T h':
#     w_i.h = cq_i.a + (c_i - cq_i).a + (w'_i - Q c_i).(h' - Q a)
#           <= cq_i.a + eps_i ||a|| + rho_i ||h' - Q a||      eps_i = ||c_i - cq_i||, rho_i = ||w'_i - Q c_i||
# Three choices are measured: "wsvd" (T = I, Q = main directions of the output matrix; the design's
# version), "hpca" (T = I, Q = main directions of the hidden states), "white" (T whitens the hidden
# states, Q = main directions of the transformed matrix: the best possible low-rank preview).
#
# **Measured on held-out words** (answers to Atlas-style prompts on topics the calibration never saw):
# share of rows that must be fetched (mean / median / p90 / p99), bytes and maths left for the output
# layer and per written word, and the estimated laptop speed. Quality: the certified chooser is exact
# (checked: the real winner always survives, no bound is ever violated). For comparison, a NOT certified
# short-list (fetch only the preview's top k rows) is scored by top-1 agreement and KL.
#
# **PASS** if at most 5% of rows are fetched at r = 256. **KILL** if more than 30% survive at r = 256.
# Needs no model run when experiment (a) left its hidden states in /content/atlas/pulse_states.pt
# (then about 3-5 minutes); otherwise it loads the 8B once (about 10 minutes).

# %%
CFG = dict(hours=0.5, ranks=[64, 128, 256, 512, 1024], verdict_rank=256, bases=["wsvd", "hpca", "white"],
           n_cal_seqs=64, max_cal_states=16000, max_eval_states=8000, state_chunk=192, ridge=1e-3,
           topk=[64, 1024, 4096], need_gpu_gb=7.0)
CFG.update(globals().get("SHORTLIST_CFG", {}))
PASS_LINE = ("PASS if at most 5% of the output rows must be fetched at r = 256 "
             "(mean over held-out words, 8-bit preview, best basis; the chosen word is provably identical)")
KILL_LINE = "KILL if more than 30% of the output rows survive the bound at r = 256"
DEADLINE = Deadline(hours=CFG["hours"])
seed_all(0)
RESULTS.update({"idea": "C2 certified short-list for the word chooser", "pass_line": PASS_LINE,
                "kill_line": KILL_LINE, "config": CFG})
SLACK = 2e-3   # numerical slack on every bound, in score units (a real kernel would use integer maths)

# The laptop's measured cost law (design/HARDWARE-DESIGN.md section a): seconds per written word =
# bytes fetched / 24 GB/s + 0.065 s of maths. The output layer is stored at 6.5625 bits per weight (Q6_K).
LAPTOP = dict(bytes_per_word=4.67e9, ram_bytes_s=24.0e9, cpu_s_per_word=0.065, head_bits=6.5625,
              body_weights=6.946e9)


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


# ----------------------------------------------------------------------------- maths kernels (tested below on tiny matrices)

def sl_gram(X, chunk=8192):
    """X^T X accumulated in float64 over row chunks."""
    G = torch.zeros(X.shape[1], X.shape[1], dtype=torch.float64, device=X.device)
    for s in range(0, X.shape[0], chunk):
        xc = X[s:s + chunk].float()
        G += (xc.T @ xc).double()
    return G


def sl_eig(G):
    """Eigenvalues (largest first) and eigenvectors (columns) of a symmetric matrix, float64."""
    G = G.double()
    G = (G + G.T) / 2
    try:
        ev, U = torch.linalg.eigh(G)
    except Exception as e:   # GPU solver trouble: do it on the CPU
        log("eigh on", G.device, "failed (%s); using the CPU" % repr(e)[:80])
        ev, U = torch.linalg.eigh(G.cpu())
        ev, U = ev.to(G.device), U.to(G.device)
    return ev.flip(0).clamp_min(0.0), U.flip(1).contiguous()


def sl_build(W, A, Q, chunk=16384):
    """Preview tables. W [V,d] real rows; A [d,d] float64 or None (w' = w A); Q [d,R] float64, orthonormal columns.
    Returns C [V,R] = W' Q and rho [V] = ||w'_i - c_i Q^T|| (what all R columns together leave out)."""
    n, R = W.shape[0], Q.shape[1]
    C = torch.empty(n, R, dtype=torch.float32, device=W.device)
    rho = torch.empty(n, dtype=torch.float32, device=W.device)
    for s in range(0, n, chunk):
        wc = W[s:s + chunk].double()
        if A is not None:
            wc = wc @ A
        c = wc @ Q
        C[s:s + chunk] = c.float()
        rho[s:s + chunk] = (wc - c @ Q.T).norm(dim=1).float()
    return C, rho


def sl_quant(C, r, bits=8):
    """The first r preview numbers of every row in `bits` bits: c_ik ~ s_i * t_k * q_ik (t_k = size of column k,
    s_i = one scale per row). Returns the table as the kernel would see it and eps_i = ||c_i - cq_i|| (exact).
    bits = 0 means not rounded (diagnostic)."""
    c = C[:, :r]
    if not bits:
        return c, torch.zeros(c.shape[0], dtype=c.dtype, device=c.device)
    t = c.pow(2).mean(0).sqrt().clamp_min(1e-12)
    z = c / t
    n = 2 ** (bits - 1) - 1
    s = z.abs().amax(1, keepdim=True).clamp_min(1e-12) / n
    cq = torch.round(z / s).clamp(-n, n) * s * t
    return cq, (c - cq).norm(dim=1)


def sl_tail(base_sq, X, r):
    """sqrt(base^2 + sum over columns >= r of X^2): the size of everything the first r columns leave out."""
    return (base_sq + X[:, r:].pow(2).sum(1)).sqrt()


def sl_count(S, P, rho, eps, hperp, anorm, slack=SLACK):
    """S [n,V] real scores, P [n,V] preview scores. Upper bound U = P + hperp*rho + anorm*eps + slack.
    Per word: rows that must be fetched (bound reaches the real best score), rows fetched by the simple two-step
    rule (fetch the preview's favourite, then every row whose bound beats its real score), whether the real
    winner survived, bound violations (must be 0), and how many rows the preview ranks above the real winner."""
    U = P + hperp[:, None] * rho[None, :] + anorm[:, None] * eps[None, :] + slack
    smax, top = S.max(1)
    surv = (U >= smax[:, None]).sum(1)
    s0 = S.gather(1, P.argmax(1, keepdim=True))[:, 0]
    surv2 = (U >= s0[:, None]).sum(1)
    kept = U.gather(1, top[:, None])[:, 0] >= smax
    viol = (S > U).sum(1)
    rank = (P > P.gather(1, top[:, None])).sum(1)
    return surv, surv2, kept, viol, rank


def sl_mix_kl(S, P, ks):
    """For each k in ks: KL(real || mixed) per word, where the mixed scores are real for the preview's top-k rows
    and preview everywhere else (what a NOT certified short-list would hand to a sampler)."""
    idx = P.topk(max(ks), dim=1).indices      # sorted, best first
    lr = F.log_softmax(S, 1)
    pr = lr.exp()
    out = []
    for k in ks:
        M = P.scatter(1, idx[:, :k], S.gather(1, idx[:, :k]))
        out.append((pr * (lr - F.log_softmax(M, 1))).sum(1))
    return out


def sl_variants(GW, SH, ridge, R):
    """The three (A, Tt, Q, spectrum) choices from the Gram matrix of the output rows and of the hidden states.
    w' = w A, h' = h Tt (as rows), Q = first R main directions in the transformed space."""
    out = {}
    evw, Uw = sl_eig(GW)
    out["wsvd"] = (None, None, Uw[:, :R].contiguous(), evw)
    lam, U = sl_eig(SH)
    out["hpca"] = (None, None, U[:, :R].contiguous(), lam)
    D = lam + ridge * lam.mean()
    A, Tt = U * D.sqrt(), U / D.sqrt()
    evt, Ut = sl_eig(A.T @ GW.double() @ A)
    out["white"] = (A, Tt, Ut[:, :R].contiguous(), evt)
    return out


def shortlist_selftest():
    """Tiny random matrices on the CPU: the bound must never be violated and must never lose the winner."""
    g = torch.Generator().manual_seed(0)
    n, d, N = 300, 24, 50
    Wt = torch.randn(n, d, generator=g) * torch.linspace(2.0, 0.2, d)
    Ht = torch.randn(N, d, generator=g) * torch.linspace(3.0, 0.3, d) + 1.0
    S = Ht @ Wt.T
    S64 = Ht.double() @ Wt.double().T
    for name, (A, Tt, Q, _) in sl_variants(sl_gram(Wt), sl_gram(Ht) / N, 1e-3, d).items():
        C, rhoR = sl_build(Wt, A, Q)
        assert C.shape == (n, d) and float(rhoR.max()) < 1e-3, "full basis must leave nothing out (%s)" % name
        He = Ht.double() if Tt is None else Ht.double() @ Tt
        a = He @ Q
        hresR = (He - a @ Q.T).norm(dim=1)
        if A is not None:   # the transform must keep every score
            assert float(((He @ (Wt.double() @ A).T) - S64).abs().max()) < 1e-6, "transform changed the scores"
        prev = None
        for r in (4, 8, 16, d):
            for bits in (0, 8):
                cq, eps = sl_quant(C, r, bits)
                rho = sl_tail(rhoR.pow(2), C, r)
                P = a[:, :r].float() @ cq.T
                hperp = sl_tail(hresR.pow(2), a, r).float()
                surv, surv2, kept, viol, rank = sl_count(S, P, rho, eps, hperp, a[:, :r].norm(dim=1).float())
                tag = "%s r=%d bits=%d" % (name, r, bits)
                assert bool(kept.all()), "winner lost: " + tag
                assert int(viol.sum()) == 0, "bound violated: " + tag
                assert bool((surv2 >= surv).all()) and bool((surv >= 1).all()), "counts wrong: " + tag
                kl_few, kl_all = sl_mix_kl(S, P, [2, n])
                assert kl_few.shape == (N,) and float(kl_all.abs().max()) < 1e-4, "KL with every row real must be 0: " + tag
                assert float(kl_few.min()) > -1e-4, "KL must not be negative: " + tag
                if bits == 0:
                    if prev is not None:
                        assert float(surv.float().mean()) <= prev + 0.5, "more columns must not need more rows: " + tag
                    prev = float(surv.float().mean())
                    if r == d:
                        assert float((P - S).abs().max()) < 1e-2 and prev < 1.5, "full preview must be exact: " + tag
                else:
                    assert float(eps.max()) > 0 and float((eps / C[:, :r].norm(dim=1).clamp_min(1e-9)).mean()) < 0.2, \
                        "8-bit rounding error out of range: " + tag
    return "ok"


try:
    RESULTS["selftest"] = shortlist_selftest()
except Exception as e:
    RESULTS["selftest"] = "FAILED: %s" % repr(e)[:300]
    save_results(stage="selftest_failed")
    raise
log("kernel self-test passed (tiny random matrices on the CPU)")

# %% [markdown]
# ## 1. Hidden states of the 8B at the words it chose (calibration and held-out), and the output matrix

# %%
free_leftovers(CFG["need_gpu_gb"])
try:
    check_env()
    DEV = devices()[0]
except SystemExit as e:
    DEV = "cpu"
    log("no usable GPU (%s): running on the CPU, slower but enough for this experiment" % str(e)[:80])
save_results(stage="env")
STATES = os.path.join(OUT, "pulse_states.pt")


def pick_states(items, max_states):
    """Hidden states (after the last norm) at the positions that choose the answer's words, and the 8B's choice."""
    hs, ts, n = [], [], 0
    for e in items:
        p, L = int(e["n_prompt"]), int(e["h"].shape[0])
        if L - p < 1:
            continue
        hs.append(e["h"][p - 1:L - 1])
        ts.append(e["t8"][p - 1:L - 1])
        n += L - p
        if n >= max_states:
            break
    return torch.cat(hs)[:max_states], torch.cat(ts)[:max_states], len(hs)


def load_head_matrix(path):
    """The output matrix straight from the official files (only this one tensor is read)."""
    from safetensors import safe_open
    where = {}
    files = sorted(glob.glob(os.path.join(path, "*.safetensors")))
    for f in files:
        with safe_open(f, "pt", device="cpu") as h:
            for k in h.keys():
                if k in ("lm_head.weight", "model.embed_tokens.weight"):
                    where[k] = f
    key = "lm_head.weight" if "lm_head.weight" in where else "model.embed_tokens.weight"
    if key not in where:
        raise SystemExit("ATLAS: output matrix not found in %d files under %s" % (len(files), path))
    with safe_open(where[key], "pt", device="cpu") as h:
        w = h.get_tensor(key)
    log("output matrix %s %s %s from %s" % (key, tuple(w.shape), w.dtype, os.path.basename(where[key])))
    return w, key


W, source = None, None
if os.path.exists(STATES):
    try:
        st = torch.load(STATES)
        cal_h, cal_t, n_cal = pick_states(st["train"][:CFG["n_cal_seqs"]], CFG["max_cal_states"])
        ev_h, ev_t, n_ev = pick_states(st["evals"], CFG["max_eval_states"])
        source = "pulse_states.pt (hidden states saved by experiment a; no model run)"
        del st
    except Exception as e:
        log("could not use %s: %s" % (STATES, repr(e)[:200]))
        source = None
if source is None:
    if DEV == "cpu":
        raise SystemExit("ATLAS: no saved hidden states and no GPU. Choose a T4 GPU runtime and run again.")
    if RESULTS.get("gpu_free_gb_at_start", 99.0) < 10.5:
        raise SystemExit("ATLAS: the saved hidden states are missing, so the 8B must be loaded, but only %.1f GB of GPU "
                         "memory is free. In Colab: Runtime > Restart session, then run this cell again." % RESULTS["gpu_free_gb_at_start"])
    big, big_path = load_big(DEV)
    tok = load_tokenizer(big_path)
    RESULTS["sanity"] = sanity_check(big, tok, DEV)
    shared = find_shared_data()
    if shared:
        data = torch.load(shared)
        log("using shared Atlas answers from", shared)
    else:
        data = {"train": generate_set(big, tok, make_prompts(48, 0), DEV, 200, 24, True, None, "train-gen"),
                "eval": generate_set(big, tok, make_prompts(24, 1, held_out=True), DEV, 200, 12, False, None, "eval-gen")}

    @torch.no_grad()
    def big_states(seqs, bs=4):
        out = []
        for x, m, chunk in batches(seqs, bs, max_len=704, shuffle=False):
            x = x.to(DEV)
            h = big.model(input_ids=x).last_hidden_state
            t8 = big.lm_head(h).argmax(-1)
            for i, c in enumerate(chunk):
                n = min(len(c["ids"]), x.shape[1])
                out.append({"n_prompt": c["n_prompt"], "h": h[i, :n].to("cpu", torch.float16), "t8": t8[i, :n].cpu()})
        return out

    cal_h, cal_t, n_cal = pick_states(big_states(data["train"][:CFG["n_cal_seqs"]]), CFG["max_cal_states"])
    ev_h, ev_t, n_ev = pick_states(big_states(data["eval"]), CFG["max_eval_states"])
    w_cpu = big.lm_head.weight.detach().to("cpu")     # moved back to the GPU after the model has gone
    source = "8B run in this experiment (int8 reference)"
    del big, data
    free_gpu()
    W = w_cpu.to(DEV).float()
    del w_cpu
gc.collect()
if W is None:
    w_cpu, head_key = load_head_matrix(_hf_files(BIG))
    W = w_cpu.to(DEV).float()
    del w_cpu
H_cal, H_eval, T_eval = cal_h.to(DEV).float(), ev_h.to(DEV).float(), ev_t.to(DEV)
del cal_h, ev_h
V_ROWS, HID = W.shape
N_EVAL = H_eval.shape[0]
if N_EVAL < 500 or H_eval.shape[1] != HID:
    raise SystemExit("ATLAS: too few held-out hidden states (%d) or wrong width; re-run experiment (a) first." % N_EVAL)
RANKS = [r for r in CFG["ranks"] if r <= HID]
R_MAX = max(RANKS)
CHUNK = CFG["state_chunk"]

# does this matrix reproduce the 8B's saved choices? (it must, or the wrong matrix was read)
agree = 0
for s in range(0, N_EVAL, CHUNK):
    agree += int(((H_eval[s:s + CHUNK] @ W.T).argmax(1) == T_eval[s:s + CHUNK]).sum())
RESULTS["data"] = {"source": source, "calibration_states": int(H_cal.shape[0]), "calibration_seqs": n_cal,
                   "eval_states": N_EVAL, "eval_seqs": n_ev, "rows": V_ROWS, "width": HID,
                   "head_check_agree_pct": round(100.0 * agree / N_EVAL, 3)}
log("data:", json.dumps(RESULTS["data"]))
if agree / N_EVAL < 0.98:
    raise SystemExit("ATLAS: the output matrix reproduces only %.1f%% of the 8B's saved choices: wrong matrix, stop." % (100.0 * agree / N_EVAL))
save_results(stage="data")

# %% [markdown]
# ## 2. Count the rows that survive the bound, for every basis and preview size

# %%
HEAD_BYTES = V_ROWS * HID * LAPTOP["head_bits"] / 8.0
ROW_BYTES = HID * LAPTOP["head_bits"] / 8.0
HEAD_SHARE_BYTES = HEAD_BYTES / LAPTOP["bytes_per_word"]
HEAD_SHARE_MATHS = V_ROWS * HID / (V_ROWS * HID + LAPTOP["body_weights"])
T_BASE = LAPTOP["bytes_per_word"] / LAPTOP["ram_bytes_s"] + LAPTOP["cpu_s_per_word"]


def cost_row(r, frac):
    """Bytes and maths of the output layer and of a whole written word when `frac` of the rows are fetched."""
    preview = V_ROWS * (r + 12) + HID * r * 2 + 4 * r      # 8-bit table + 3 numbers per row + basis in 16 bits
    bf = preview / HEAD_BYTES + frac
    cf = r / HID + r / V_ROWS + frac
    word_b = 1 - HEAD_SHARE_BYTES * (1 - min(1.0, bf))
    word_c = 1 - HEAD_SHARE_MATHS * (1 - min(1.0, cf))
    t = LAPTOP["bytes_per_word"] * word_b / LAPTOP["ram_bytes_s"] + LAPTOP["cpu_s_per_word"] * word_c
    return {"preview_mb": round(preview / 1e6, 1), "head_bytes_factor": round(bf, 4), "head_maths_factor": round(cf, 4),
            "bytes_per_word_factor": round(word_b, 4), "bytes_per_word_saved_pct": round(100 * (1 - word_b), 2),
            "laptop_words_s_plain": round(1 / t, 3), "laptop_gain_pct": round(100 * (T_BASE / t - 1), 2)}


def q(x, p):
    return float(torch.quantile(x, p))


def evaluate_basis(name, A, Tt, Q, spectrum):
    t0 = time.time()
    C, rhoR = sl_build(W, A, Q)
    He = H_eval.double() if Tt is None else H_eval.double() @ Tt
    a = He @ Q
    hresR = (He - a @ Q.T).norm(dim=1)
    del He
    tabs = {}
    for r in RANKS:
        rho = sl_tail(rhoR.pow(2), C, r)
        for bits in (8, 0):
            cq, eps = sl_quant(C, r, bits)
            tabs[(r, bits)] = (cq, eps, rho)
    acc = {k: {"surv": [], "surv2": [], "rank": [], "kept": 0, "viol": 0, "kl": {kk: 0.0 for kk in CFG["topk"]}} for k in tabs}
    done = 0
    for s in range(0, N_EVAL, CHUNK):
        if not DEADLINE.ok(1.5):
            log("stopped early for time at", done, "words")
            break
        S = H_eval[s:s + CHUNK] @ W.T
        for (r, bits), (cq, eps, rho) in tabs.items():
            ar = a[s:s + CHUNK, :r].float()
            P = ar @ cq.T
            hperp = sl_tail(hresR[s:s + CHUNK].pow(2), a[s:s + CHUNK], r).float()
            surv, surv2, kept, viol, rank = sl_count(S, P, rho, eps, hperp, ar.norm(dim=1))
            b = acc[(r, bits)]
            b["surv"].append(surv.cpu())
            b["surv2"].append(surv2.cpu())
            b["rank"].append(rank.cpu())
            b["kept"] += int(kept.sum())
            b["viol"] += int(viol.sum())
            if bits == 8:
                for kk, v in zip(CFG["topk"], sl_mix_kl(S, P, CFG["topk"])):
                    b["kl"][kk] += float(v.sum())
            del P
        done += S.shape[0]
        del S
    rows = []
    for (r, bits), b in acc.items():
        if not b["surv"]:
            continue
        sv = torch.cat(b["surv"]).double() / V_ROWS
        sv2 = torch.cat(b["surv2"]).double() / V_ROWS
        rk = torch.cat(b["rank"])
        n = sv.numel()
        row = {"basis": name, "r": r, "coef_bits": bits, "words": n,
               "survive_mean": float(sv.mean()), "survive_median": q(sv, 0.5), "survive_p90": q(sv, 0.9),
               "survive_p99": q(sv, 0.99), "survive_max": float(sv.max()), "survive_2step_mean": float(sv2.mean()),
               "top1_agree_certified_pct": round(100.0 * b["kept"] / n, 4), "bound_violations": b["viol"],
               "preview_energy_share": round(float(spectrum[:r].sum() / spectrum.sum()), 4),
               "preview_rank_of_winner_median": float(rk.double().median()),
               "shortlist_topk_agree_pct": {str(kk): round(100.0 * float((rk < kk).double().mean()), 3) for kk in CFG["topk"]}}
        if bits == 8:
            row["shortlist_topk_kl"] = {str(kk): b["kl"][kk] / n for kk in CFG["topk"]}
            row.update(cost_row(r, row["survive_mean"]))
            row["cost_2step"] = cost_row(r, row["survive_2step_mean"])
            for kk in CFG["topk"]:   # the NOT certified short-list: fetch exactly the preview's top k rows
                row["cost_topk_%d" % kk] = cost_row(r, kk / V_ROWS)
        rows.append(row)
        if bits == 8:
            log("%-5s r=%4d 8-bit: fetch %.1f%% of rows (median %.1f%%, p90 %.1f%%, two-step %.1f%%), winner kept %.2f%%, "
                "violations %d, bytes/word %+.1f%%, laptop %.2f words/s (%+.1f%%) | top-%d short-list agrees %.2f%%" % (
                    name, r, 100 * row["survive_mean"], 100 * row["survive_median"], 100 * row["survive_p90"],
                    100 * row["survive_2step_mean"], row["top1_agree_certified_pct"], row["bound_violations"],
                    -row["bytes_per_word_saved_pct"], row["laptop_words_s_plain"], row["laptop_gain_pct"],
                    CFG["topk"][-1], row["shortlist_topk_agree_pct"][str(CFG["topk"][-1])]))
    log("basis %s done in %.1f min (%d words)" % (name, (time.time() - t0) / 60, done))
    del C, rhoR, a, tabs
    return rows


GW = sl_gram(W)
SH = sl_gram(H_cal) / H_cal.shape[0]
variants = sl_variants(GW, SH, CFG["ridge"], R_MAX)
del GW, SH
RESULTS["rows"] = []
for name in CFG["bases"]:
    if not DEADLINE.ok(3):
        log("no time left for basis", name)
        break
    A, Tt, Q, spectrum = variants[name]
    RESULTS["rows"] += evaluate_basis(name, A, Tt, Q, spectrum)
    if DEV != "cpu":
        torch.cuda.empty_cache()
    save_results(stage="basis_" + name)

# %% [markdown]
# ## 3. Verdict and the numbers for the simulator (design/hwsim.py)

# %%
VR = CFG["verdict_rank"]
cand = [r for r in RESULTS["rows"] if r["r"] == VR and r["coef_bits"] == 8]
if not cand:
    RESULTS["verdict_note"] = "no result at r = %d (time ran out before the first basis finished)" % VR
    verdict("Certified short-list (C2)", False, False, RESULTS["verdict_note"])
else:
    best = min(cand, key=lambda r: r["survive_mean"])
    exact = all(r["bound_violations"] == 0 and r["top1_agree_certified_pct"] >= 100.0 for r in cand)
    overall = min((r for r in RESULTS["rows"] if r["coef_bits"] == 8), key=lambda r: r["bytes_per_word_factor"])
    loose = max((r for r in cand), key=lambda r: r["shortlist_topk_agree_pct"][str(CFG["topk"][-1])])
    # flat numbers for design/hwsim.py (documented in RESULTS["hwsim_fields"]); all are for WRITING only
    RESULTS.update({
        "c2_rank": VR, "c2_basis": best["basis"], "c2_survive_frac": best["survive_mean"],
        "c2_head_bytes_factor": min(1.0, best["head_bytes_factor"]),
        "c2_head_maths_factor": min(1.0, best["head_maths_factor"]),
        "c2_bytes_per_word_factor": best["bytes_per_word_factor"],
        "c2_write_speed_factor": round(1 + best["laptop_gain_pct"] / 100.0, 4),
        "c2_top1_agree": best["top1_agree_certified_pct"] / 100.0, "c2_kl": 0.0,
        "c2_best_any_rank": {k: overall[k] for k in ("basis", "r", "survive_mean", "bytes_per_word_factor", "laptop_gain_pct")},
        "c2_uncertified_topk": {"basis": loose["basis"], "k": CFG["topk"][-1],
                                "top1_agree_pct": loose["shortlist_topk_agree_pct"][str(CFG["topk"][-1])],
                                "kl": loose["shortlist_topk_kl"][str(CFG["topk"][-1])],
                                "bytes_per_word_factor": loose["cost_topk_%d" % CFG["topk"][-1]]["bytes_per_word_factor"],
                                "laptop_gain_pct": loose["cost_topk_%d" % CFG["topk"][-1]]["laptop_gain_pct"]},
        "hwsim_fields": {
            "c2_survive_frac": "share of output rows fetched per written word (mean, held-out), r = c2_rank, 8-bit preview",
            "c2_head_bytes_factor": "multiply the output layer's bytes fetched per WRITTEN word by this (preview + fetched rows; 1.0 = no gain)",
            "c2_head_maths_factor": "multiply the output layer's processor work per WRITTEN word by this",
            "c2_bytes_per_word_factor": "all bytes fetched per written word x this (output layer = %.3f of 4.67 GB)" % HEAD_SHARE_BYTES,
            "c2_write_speed_factor": "plain writing speed x this, from the fitted law bytes/24 GB/s + 0.065 s; reading is unchanged",
            "c2_top1_agree": "share of words where the certified chooser picks the reference's word (1.0 = exact)",
            "c2_kl": "0 by construction for the chosen word at temperature 0 (the short-list gives no full distribution)"}})
    detail = ("%.1f%% of rows fetched at r = %d with the '%s' basis (median %.1f%%, p90 %.1f%%); bytes per written word %+.1f%%, "
              "laptop plain writing %+.1f%%; exact = %s; not certified top-%d short-list agrees %.2f%%" % (
                  100 * best["survive_mean"], VR, best["basis"], 100 * best["survive_median"], 100 * best["survive_p90"],
                  -best["bytes_per_word_saved_pct"], best["laptop_gain_pct"], exact, CFG["topk"][-1],
                  loose["shortlist_topk_agree_pct"][str(CFG["topk"][-1])]))
    verdict("Certified short-list (C2)", exact and best["survive_mean"] <= 0.05, best["survive_mean"] > 0.30, detail)
