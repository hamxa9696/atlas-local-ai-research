# %% [markdown]
# # Atlas experiment (c): Noise-floor acceptance with an exactness certificate
# **Idea:** the laptop runs a 4-bit copy of the 8B, which already differs a little from the original
# model. When the 4-bit brain only barely prefers its own word over the scout's word (margin below a
# threshold delta), the original model is often just as likely to pick the scout's word. Accepting
# the scout's word then costs nothing in faithfulness to the original model, and drafts get
# accepted more often (= more words per pass = faster).
#
# **Certificate:** delta is chosen on a calibration half so that, at 95% confidence, swapping to the
# scout's word never makes the result disagree MORE with the original model ("strict"), or at most
# 0.1 points more ("tolerant"). It is then checked on the other half (held out).
#
# Models: original = Qwen3-8B (near-exact int8 storage), laptop brain = same weights rounded to
# 4 bits (RTN, groups of 32; a bit noisier than llama.cpp Q4_K_M, noted in LOG), scout = Qwen3-0.6B.
#
# **PASS** if the certified delta adds >= 3 acceptance points on the held-out half with
# faithfulness loss <= 0.1 points. **KILL** if it adds < 1 point. Otherwise UNCLEAR.
# Budget: < 2 GPU-hours.

# %%
CFG = dict(hours=8.5, n_train_extra=136, code_chunks=60)
CFG.update(globals().get("NOISE_CFG", {}))
DEADLINE = Deadline(hours=CFG["hours"])
seed_all(0)
RESULTS["config"] = CFG
check_env()
save_results(stage="env")
DEV_BIG, DEV_S = devices()

big, big_path = load_big(DEV_BIG)
tok = load_tokenizer(big_path)
RESULTS["sanity"] = sanity_check(big, tok, DEV_BIG)
save_results(stage="8b_loaded")
shared = find_shared_data()
if shared:
    d = torch.load(shared)
    seqs = d["eval"] + d["train"][:CFG["n_train_extra"]]
    log("using shared Atlas data from", shared)
else:
    seqs = generate_set(big, tok, make_prompts(200, 2), DEV_BIG, 256, 24, True, DEADLINE, "gen")
seqs = seqs + stdlib_code_chunks(tok, CFG["code_chunks"], max_len=512, seed=5)
random.Random(0).shuffle(seqs)
log("sequences:", len(seqs))

# %% [markdown]
# ## 1. Three passes over the same text: scout, 4-bit brain, original model

# %%
@torch.no_grad()
def scout_pass(sc):
    out = []
    for x, m, _ in batches(seqs, 4, max_len=512, shuffle=False):
        lg = sc(input_ids=x.to(DEV_S)).logits
        out.append((lg.argmax(-1).cpu(), m))
    return out


sc = load_scout(DEV_S)
S = scout_pass(sc)
del sc
free_gpu()
log("scout pass done")
save_results(stage="scout_pass")


@torch.no_grad()
def big_pass(mode, drafts, top_q=None):
    """Per scored position: own top word, its logit, logit of the scout's word (and of the 4-bit top word)."""
    SimCfg.mode, SimCfg.rtn_bits, SimCfg.rtn_group = mode, 4, 32
    rows = []
    for bi, ((x, m, _), (d, _)) in enumerate(zip(batches(seqs, 4, max_len=512, shuffle=False), drafts)):
        lg = big(input_ids=x.to(DEV_BIG)).logits.float()
        sel = m.clone()
        sel[:, -1] = False
        sel = sel.to(DEV_BIG)
        lg = lg[sel]
        dd = d.to(DEV_BIG)[sel]
        top = lg.argmax(-1)
        r = {"top": top.cpu(), "z_top": lg.gather(1, top[:, None])[:, 0].cpu(),
             "z_d": lg.gather(1, dd[:, None])[:, 0].cpu(), "d": dd.cpu(),
             "seq": (torch.arange(x.shape[0], device=DEV_BIG)[:, None].expand_as(sel)[sel] + 4 * bi).cpu()}
        rows.append(r)
    SimCfg.mode = "ref"
    return {k: torch.cat([r[k] for r in rows]) for k in rows[0]}


t = time.time()
Q = big_pass("rtn", S)
log("4-bit pass done (%.1f min)" % ((time.time() - t) / 60))
save_results(stage="q4_pass")
R = big_pass("ref", S)
RESULTS["words"] = len(Q["top"])
RESULTS["agreement_4bit_vs_original_pct"] = round(100 * (Q["top"] == R["top"]).float().mean().item(), 2)
log("4-bit brain picks the same word as the original %.2f%% of the time" % RESULTS["agreement_4bit_vs_original_pct"])
log("original pass done (%.1f min)" % ((time.time() - t) / 60))
save_results(stage="original_pass")

# %% [markdown]
# ## 2. Certificate on the calibration half, check on the held-out half

# %%
N = len(Q["top"])
# split by whole sequence (even / odd), so calibration and held-out words never share a text
cal = torch.nonzero(Q["seq"] % 2 == 0)[:, 0]
hold = torch.nonzero(Q["seq"] % 2 == 1)[:, 0]
margin = Q["z_top"] - Q["z_d"]        # >= 0; 0 when the scout already agrees with the 4-bit brain
agree_base = Q["d"] == Q["top"]        # normal greedy acceptance
ref_top = R["top"]


def stats(ix, delta):
    acc_base = agree_base[ix].float().mean().item()
    swap = (~agree_base[ix]) & (margin[ix] <= delta)
    chosen = torch.where(swap, Q["d"][ix], Q["top"][ix])
    fid_base = (Q["top"][ix] == ref_top[ix]).float().mean().item()
    fid_new = (chosen == ref_top[ix]).float().mean().item()
    a = int((swap & (Q["d"][ix] == ref_top[ix])).sum())     # swap fixed a disagreement with the original
    b = int((swap & (Q["top"][ix] == ref_top[ix])).sum())   # swap broke an agreement with the original
    return {"delta": delta, "accept_base": acc_base, "accept_new": acc_base + swap.float().mean().item(),
            "swaps": int(swap.sum()), "fixed": a, "broke": b, "fid_base": fid_base, "fid_new": fid_new, "n": len(ix)}


grid = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0]
cal_rows = [stats(cal, dlt) for dlt in grid]
strict = tolerant = 0.0
for r in cal_rows:
    n_sw = r["fixed"] + r["broke"]
    lo, _ = wilson(r["fixed"], n_sw) if n_sw else (1.0, 1.0)
    # tolerant: 95% upper bound of (broke - fixed)/n <= 0.1 points
    p_b = r["broke"] / r["n"]
    ub = (r["broke"] - r["fixed"]) / r["n"] + 1.645 * math.sqrt(max(p_b, 1e-12) / r["n"])
    r["wilson_lo_fixed_share"], r["net_loss_ub_pts"] = lo, 100 * ub
    if lo >= 0.5:
        strict = max(strict, r["delta"])
    if ub <= 0.001:
        tolerant = max(tolerant, r["delta"])
    log("cal delta %.2f: accept %.1f%% -> %.1f%%  swaps %d (fixed %d / broke %d)  faithfulness %.2f%% -> %.2f%%" % (
        r["delta"], 100 * r["accept_base"], 100 * r["accept_new"], r["swaps"], r["fixed"], r["broke"],
        100 * r["fid_base"], 100 * r["fid_new"]))
RESULTS["calibration"] = cal_rows
RESULTS["certified_delta"] = {"strict": strict, "tolerant": tolerant}
log("certified delta: strict %.2f, tolerant %.2f" % (strict, tolerant))
save_results(stage="certificate")

held = {name: stats(hold, dlt) for name, dlt in (("strict", strict), ("tolerant", tolerant))}
for name, r in held.items():
    r["gain_pts"] = 100 * (r["accept_new"] - r["accept_base"])
    r["fid_loss_pts"] = 100 * (r["fid_base"] - r["fid_new"])
    for k in (2, 4, 6):
        r["laptop_tok_s_k%d" % k] = {
            "base": round(laptop_tok_s(expected_tokens(r["accept_base"], k), k, "linear"), 2),
            "new": round(laptop_tok_s(expected_tokens(r["accept_new"], k), k, "linear"), 2)}
    log("HELD-OUT %s (delta %.2f): accept %.1f%% -> %.1f%% (+%.1f pts), faithfulness loss %.2f pts, laptop k=4 %s" % (
        name, r["delta"], 100 * r["accept_base"], 100 * r["accept_new"], r["gain_pts"], r["fid_loss_pts"], r["laptop_tok_s_k4"]))
RESULTS["held_out"] = held
RESULTS["note"] = ("per-word teacher-forced rates; 4-bit = RTN g32 simulation of the laptop model; "
                   "accepted swaps make the text differ from the 4-bit brain's own greedy text (certified vs the original model)")

best = max(held.values(), key=lambda r: r["gain_pts"] if r["fid_loss_pts"] <= 0.1 else -1)
ok = best["fid_loss_pts"] <= 0.1
verdict("Noise-floor acceptance", ok and best["gain_pts"] >= 3, (not ok) or best["gain_pts"] < 1,
        "+%.1f acceptance points at delta %.2f, faithfulness loss %.2f pts (held-out, %d words)" % (
            best["gain_pts"], best["delta"], best["fid_loss_pts"], best["n"]))
