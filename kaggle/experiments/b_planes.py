# %% [markdown]
# # Atlas experiment (b): Conditional water-filling planes ("Zoom weights v3"), simulation
# **Idea:** store every weight as bit planes (most important bit first). For each word, read more
# planes of a weight column only when the input value in front of that column is strong
# (error of column j is about x_j^2 * ||w_j||^2 * 2^(-2b)). Fewer bytes read per word = faster on
# the laptop, whose speed is capped by memory reads.
#
# **Theory ("bit law"):** versus the best fixed allocation, conditional reading saves
# dr_j = 1/2 * (log2 E[x_j^2] - E[log2 x_j^2]) bits per weight. Round 3 predicted dr ~ 0.9-1.3.
# We measure it on Qwen3-8B (raw and with a floor at 12 bits below the mean, i.e. levels we can store).
#
# **Simulation:** all 252 linear layers of Qwen3-8B, 6 stored planes, groups of 128, overhead
# 0.25 bit/weight for each column read. Compare at equal average bits: uniform, best static
# (water-filling from calibration statistics), conditional (with and without skipping columns).
# Quality = KL divergence from the near-exact model on held-out code + Atlas-style answers.
#
# **PASS** if the conditional scheme reaches the static scheme's quality with >= 0.7 fewer
# bits/weight around 3 bits ("realized dr"). **KILL** if < 0.3. Otherwise UNCLEAR.
# (Speed is estimated from the laptop's byte-wall fit; a real kernel is not tested here.)
# Budget: < 3 GPU-hours.

# %%
CFG = dict(hours=8.5, budgets=[2.5, 3.0, 3.5, 4.0], uniform=[2.0, 3.0, 4.0], no_skip_budgets=[2.5, 3.0, 3.5, 4.0],
           code_eval=24, text_eval=32)
CFG.update(globals().get("PLANES_CFG", {}))
DEADLINE = Deadline(hours=CFG["hours"])
seed_all(0)
RESULTS["config"] = CFG
check_env()
save_results(stage="env")
DEV_BIG, _ = devices()
BUDGETS = CFG["budgets"]

big, big_path = load_big(DEV_BIG)
tok = load_tokenizer(big_path)
RESULTS["sanity"] = sanity_check(big, tok, DEV_BIG)
save_results(stage="8b_loaded")

# %% [markdown]
# ## 1. Data: calibration (statistics) and held-out evaluation, never overlapping

# %%
code = stdlib_code_chunks(tok, 16 + CFG["code_eval"], max_len=512, seed=3)
calib, ev_code = code[:16], code[16:16 + CFG["code_eval"]]
shared = find_shared_data()
if shared:
    d = torch.load(shared)
    calib = calib + d["train"][:16]
    ev_text = d["eval"][:CFG["text_eval"]]
    log("using shared Atlas answers from", shared)
else:
    ev_text = generate_set(big, tok, make_prompts(CFG["text_eval"], 1, held_out=True), DEV_BIG, 256, 16, False, DEADLINE, "eval-gen")
evals = ev_code + ev_text
log("calibration %d seqs, evaluation %d seqs (%d code + %d answers)" % (len(calib), len(evals), len(ev_code), len(ev_text)))

# %% [markdown]
# ## 2. Activation statistics and the bit law

# %%
@torch.no_grad()
def run(seqs, bs=2):
    for x, m, _ in batches(seqs, bs, max_len=512, shuffle=False):
        big(input_ids=x.to(DEV_BIG))


SimCfg.mode, SimCfg.collect, SimCfg.stats = "ref", True, {}
run(calib)
mean_x2 = {n: st["x2"] / st["n"] for n, st in SimCfg.stats.items()}
SimCfg.cap = {n: (v * 2.0 ** -12).clamp_min(1e-30) for n, v in mean_x2.items()}
SimCfg.stats = {}
run(calib)
SimCfg.collect, SimCfg.cap = False, None

law = {}
for n, st in SimCfg.stats.items():
    e = torch.log2(st["x2"] / st["n"] + 1e-30)
    raw = 0.5 * (e - st["lx2"] / st["n"])
    cap = 0.5 * (e - st["lx2c"] / st["n"])
    typ = n.split(".")[1]
    law.setdefault(typ, {"raw": [], "cap": []})
    law[typ]["raw"].append(raw.float().cpu())
    law[typ]["cap"].append(cap.float().cpu())
law_summary = {}
all_raw, all_cap = [], []
for typ, v in law.items():
    r, c = torch.cat(v["raw"]), torch.cat(v["cap"])
    all_raw.append(r)
    all_cap.append(c)
    law_summary[typ] = {"median_raw": round(float(r.median()), 3), "median_capped": round(float(c.median()), 3),
                        "mean_capped": round(float(c.mean()), 3)}
r, c = torch.cat(all_raw), torch.cat(all_cap)
law_summary["ALL"] = {"median_raw": round(float(r.median()), 3), "median_capped": round(float(c.median()), 3),
                      "mean_capped": round(float(c.mean()), 3)}
RESULTS["bit_law"] = law_summary
law_ok = 0.9 <= law_summary["ALL"]["median_capped"] <= 1.3
log("bit law (theory dr per column):", json.dumps(law_summary))
log("law 0.9-1.3 confirmed:", law_ok)
save_results(stage="bit_law")

# static per-column bits from calibration: best fixed water-filling, per layer
lin = {m.name: m for m in big.modules() if isinstance(m, Int8Linear)}


def static_bits(B):
    out = {}
    for n, m in lin.items():
        logs = torch.log2(mean_x2[n] * m.colnorm2() + 1e-30).view(1, -1)
        out[n] = waterfill(logs, B, True).view(-1)
    return out

# %% [markdown]
# ## 3. Quality at equal bits: uniform vs best static vs conditional

# %%
configs = [("uniform", B) for B in CFG["uniform"]]
configs += [("static", B) for B in BUDGETS] + [("cond", B) for B in BUDGETS]
configs += [("cond_no_skip", B) for B in CFG["no_skip_budgets"]]
plans = {}
for kind, B in configs:
    P = {"kind": "cond" if kind.startswith("cond") else kind, "B": B, "allow_zero": kind != "cond_no_skip"}
    if kind == "static":
        P["static_bits"] = static_bits(B)
    plans[(kind, B)] = P
acc = {key: {"kl": 0.0, "agree": 0, "n": 0} for key in plans}

def summarize(quiet=True, stage=None):
    out = []
    for (kind, B), P in plans.items():
        a = acc[(kind, B)]
        bits = P.get("acc", [0.0, 1.0])[0] / max(1.0, P.get("acc", [0.0, 1.0])[1])
        out.append({"kind": kind, "budget": B, "bits": round(bits, 3), "kl": a["kl"] / max(1, a["n"]),
                    "top1_agree": a["agree"] / max(1, a["n"])})
        if not quiet:
            log("%-13s budget %.1f -> %.2f bits/weight  KL %.4f  same top word %.1f%%" % (
                kind, B, bits, out[-1]["kl"], 100 * out[-1]["top1_agree"]))
    RESULTS["configs"] = out
    RESULTS["eval_tokens"] = acc[configs[0]]["n"]
    RESULTS["eval_seqs_done"] = done
    save_results(stage=stage)
    return out


t = time.time()
done = 0
for x, m, _ in batches(evals, 1, max_len=512, shuffle=False):
    if not DEADLINE.ok(30):
        log("evaluation stopped early for time after", done, "sequences")
        break
    x, m = x.to(DEV_BIG), m.to(DEV_BIG)
    sel = m.clone()
    sel[:, -1] = False   # score positions with a next word
    if sel.sum() == 0:
        sel[:, :-1] = True
    with torch.no_grad():
        SimCfg.mode = "ref"
        lp_ref = F.log_softmax(big(input_ids=x).logits[sel].float(), -1)
        top_ref = lp_ref.argmax(-1)
        SimCfg.mode = "planes"
        for key, P in plans.items():
            SimCfg.planes = P
            lp = F.log_softmax(big(input_ids=x).logits[sel].float(), -1)
            a = acc[key]
            a["kl"] += float((lp_ref.exp() * (lp_ref - lp)).sum())
            a["agree"] += int((lp.argmax(-1) == top_ref).sum())
            a["n"] += int(sel.sum())
    SimCfg.mode, SimCfg.planes = "ref", None
    done += 1
    if done % 4 == 0 or done == len(evals):
        log("eval %d/%d seqs (%.1f min/seq)" % (done, len(evals), (time.time() - t) / 60 / done))
        summarize(quiet=done != len(evals), stage="eval_%d_of_%d" % (done, len(evals)))

rows = summarize(quiet=False, stage="eval_done")

# %% [markdown]
# ## 4. Realized bit saving and laptop speed estimate

# %%
def bits_for_kl(curve, kl):
    """Interpolate bits needed (log-KL linear in bits) on a curve [(bits, kl)], extrapolating at the ends."""
    pts = sorted(curve)
    lk = [math.log(max(k, 1e-9)) for _, k in pts]
    target = math.log(max(kl, 1e-9))
    for (b0, _), (b1, _), l0, l1 in zip(pts, pts[1:], lk, lk[1:]):
        if min(l0, l1) <= target <= max(l0, l1):
            return b0 + (b1 - b0) * (target - l0) / ((l1 - l0) or 1e-9)
    (b0, _), (b1, _), l0, l1 = (pts[0], pts[1], lk[0], lk[1]) if target > lk[0] else (pts[-2], pts[-1], lk[-2], lk[-1])
    return b0 + (b1 - b0) * (target - l0) / ((l1 - l0) or 1e-9)


static_curve = [(r["bits"], r["kl"]) for r in rows if r["kind"] == "static"]
realized = {}
for kind in ("cond", "cond_no_skip"):
    realized[kind] = [{"budget": r["budget"], "bits": r["bits"],
                       "static_bits_same_quality": round(bits_for_kl(static_curve, r["kl"]), 3),
                       "saved_bits": round(bits_for_kl(static_curve, r["kl"]) - r["bits"], 3)}
                      for r in rows if r["kind"] == kind]
RESULTS["realized"] = realized
log("realized saving:", json.dumps(realized, indent=1))

# laptop byte-wall fit (PROGRESS.md): pass time = bytes / 26.5 GB/s + 65 ms; head at Q6_K stays fixed
N_LIN = sum(m.in_features * m.out_features for m in lin.values())
HEAD_BYTES = big.config.vocab_size * big.config.hidden_size * 6.56 / 8


def laptop_speed(bits):
    return 1.0 / ((N_LIN * bits / 8 + HEAD_BYTES) / 26.5e9 + 0.065)


def near3(kind):
    return min(realized[kind], key=lambda r: abs(r["bits"] - 3.0))


best_cond = max([k for k in realized if realized[k]], key=lambda k: near3(k)["saved_bits"])
q4_kl = next(r["kl"] for r in rows if r["kind"] == "uniform" and r["budget"] == 4.0)
need = {k: bits_for_kl([(r["bits"], r["kl"]) for r in rows if r["kind"] == k], q4_kl)
        for k in ("static", best_cond) if sum(r["kind"] == k for r in rows) >= 2}
RESULTS["at_uniform4_quality"] = {k: {"bits": round(v, 2), "laptop_tok_s_est": round(laptop_speed(v), 2)} for k, v in need.items()}
RESULTS["at_uniform4_quality"]["uniform4"] = {"bits": 4.25, "laptop_tok_s_est": round(laptop_speed(4.25), 2)}
log("same quality as uniform 4-bit:", json.dumps(RESULTS["at_uniform4_quality"]))

r3 = near3(best_cond)
saved = r3["saved_bits"]
verdict("Water-filling planes", saved >= 0.7, saved < 0.3,
        "realized saving %.2f bits/weight at %.2f bits (%s); theory median %.2f (law 0.9-1.3 %s)" % (
            saved, r3["bits"], best_cond, law_summary["ALL"]["median_capped"], "confirmed" if law_ok else "NOT confirmed"))
