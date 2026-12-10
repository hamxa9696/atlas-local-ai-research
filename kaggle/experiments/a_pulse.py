# %% [markdown]
# # Atlas experiment (a): Pulse decoding, exact mode ("Pulse-1")
# **Question:** if the big brain (Qwen3-8B) hands its "understanding" (final hidden state) to the
# small scout (Qwen3-0.6B) once per block, does the scout guess the 8B's next words more often?
#
# **How:** the 8B writes training text. We train two scouts the same way (same small LoRA adapter,
# same data, same steps): **control** (no pulse) and **pulse** (adds a learned projection of the 8B
# hidden state at the last verified word to the scout's input for the next k words). Then we replay
# real draft-and-verify on held-out prompts (exact: output is always the 8B's own greedy text) and
# turn the accepted words per cycle into the speed the owner's laptop would see, using the laptop's
# measured costs (8B pass times from the knee test; scout 0.021 s/word).
#
# **PASS** if pulse gives >= 1.15x the control's laptop words/s (conservative cost model, best k)
# AND >= +5 points acceptance at k=4. **KILL** if < 1.05x. Otherwise UNCLEAR.
# Weights: official Qwen/Qwen3-8B and Qwen/Qwen3-0.6B from Hugging Face only. Budget: < 3.5 GPU-hours.

# %%
# Sizes: Kaggle defaults; the Colab build sets PULSE_CFG before this cell to a smaller, faster run.
CFG = dict(hours=8.5, n_train=1200, n_eval=64, max_new=320, eval_new=256, k_list=[2, 4, 6, 8], epochs=3)
CFG.update(globals().get("PULSE_CFG", {}))
DEADLINE = Deadline(hours=CFG["hours"])
seed_all(0)
RESULTS["config"] = CFG
check_env()
save_results(stage="env")
DEV_BIG, DEV_S = devices()
K_LIST = CFG["k_list"]
K_MAX = 16
LORA_R = 16
EPOCHS = CFG["epochs"]
STATES = os.path.join(OUT, "pulse_states.pt")

# %% [markdown]
# ## 1. The 8B writes training text and held-out test answers, and we record its hidden states

# %%
@torch.no_grad()
def big_states(seqs, bs=4):
    """For every sequence: 8B final hidden state (post-norm) and its greedy next-word choice at each position."""
    out = []
    for x, m, chunk in batches(seqs, bs, max_len=704, shuffle=False):
        x = x.to(DEV_BIG)
        h = big.model(input_ids=x).last_hidden_state
        t8 = big.lm_head(h).argmax(-1)
        for i, c in enumerate(chunk):
            n = min(len(c["ids"]), x.shape[1])
            out.append({"ids": torch.tensor(c["ids"][:n]), "n_prompt": c["n_prompt"],
                        "h": h[i, :n].to("cpu", torch.float16), "t8": t8[i, :n].cpu()})
    return out


if os.path.exists(STATES):   # resume: an earlier run on this machine already did the 8B part
    st = torch.load(STATES)
    train, evals, HID = st["train"], st["evals"], st["hid"]
    log("resumed 8B hidden states from", STATES)
else:
    big, big_path = load_big(DEV_BIG)
    tok = load_tokenizer(big_path)
    RESULTS["sanity"] = sanity_check(big, tok, DEV_BIG)
    save_results(stage="8b_loaded")
    data = get_data(big, tok, DEV_BIG, DEADLINE, n_train=CFG["n_train"], n_eval=CFG["n_eval"],
                    max_new=CFG["max_new"], eval_new=CFG["eval_new"])
    save_results(stage="data")
    t = time.time()
    train = big_states(data["train"])
    evals = big_states(data["eval"])
    HID = big.config.hidden_size
    log("hidden states done in %.1f min" % ((time.time() - t) / 60))
    del big
    free_gpu()
    torch.save({"train": train, "evals": evals, "hid": HID}, STATES)
mis = sum(int((e["ids"][e["n_prompt"]:] != e["t8"][e["n_prompt"] - 1:-1]).sum()) for e in evals)
tot = sum(len(e["ids"]) - e["n_prompt"] for e in evals)
log("eval greedy re-check mismatch %d/%d tokens" % (mis, tot))
RESULTS["data"] = {"train_seqs": len(train), "eval_seqs": len(evals), "eval_tokens": tot, "greedy_mismatch": mis,
                   "train_tokens": sum(len(s["ids"]) - s["n_prompt"] for s in train)}
save_results(stage="hidden_states")

# %% [markdown]
# ## 2. Scout variants: raw, control (LoRA, no pulse), pulse (LoRA + 8B hidden state)

# %%
from transformers import DynamicCache


class PulseScout(nn.Module):
    def __init__(self, use_pulse, lora=True):
        super().__init__()
        self.m = load_scout(DEV_S)
        d = self.m.config.hidden_size
        self.use_pulse = use_pulse
        self.loras = nn.ModuleList(add_lora_to_linears(self.m, LORA_R)) if lora else nn.ModuleList()
        self.off = nn.Embedding(K_MAX + 1, d, device=DEV_S)
        nn.init.zeros_(self.off.weight)
        self.proj = nn.Linear(HID, d, bias=False, device=DEV_S)
        nn.init.zeros_(self.proj.weight)
        if not lora:
            for p in list(self.off.parameters()) + list(self.proj.parameters()):
                p.requires_grad_(False)

    def embed(self, ids, pulse_h, offs):
        """ids [B,T]; pulse_h [B,T,HID] (8B state at the block's source); offs [B,T] (0 = no pulse)."""
        e = self.m.model.embed_tokens(ids)
        add = self.off(offs.clamp(0, K_MAX)).float()
        if self.use_pulse:
            add = add + self.proj(pulse_h.float())
        return e + (add * (offs > 0).unsqueeze(-1)).to(e.dtype)

    def trainable(self):
        ps = [p for l in self.loras for p in l.parameters()] + list(self.off.parameters())
        if self.use_pulse:
            ps += list(self.proj.parameters())
        return ps


def block_layout(n_prompt, T, k, phase):
    """Training layout: tile the response into k-word blocks; each block sees the 8B state just before it."""
    src = torch.zeros(T, dtype=torch.long)
    off = torch.zeros(T, dtype=torch.long)
    for p in range(n_prompt, T):
        q = p - n_prompt + phase
        c = max(n_prompt, p - (q % k))
        src[p] = c - 1
        off[p] = min(K_MAX, p - (c - 1))
    return src, off


def train_variant(sc, seqs, epochs=EPOCHS, bs=4, lr=3e-4):
    params = sc.trainable()
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = epochs * math.ceil(len(seqs) / bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.05)
    scaler = torch.amp.GradScaler("cuda")
    rng = random.Random(1)
    sc.train()
    step, t, run = 0, time.time(), 0.0
    for ep in range(epochs):
        idx = list(range(len(seqs)))
        rng.shuffle(idx)
        for b in range(0, len(idx), bs):
            if not DEADLINE.ok(75):
                log("training stopped early for time at step", step)
                return step
            chunk = [seqs[i] for i in idx[b:b + bs]]
            T = max(len(c["ids"]) for c in chunk)
            ids = torch.zeros(len(chunk), T, dtype=torch.long)
            ph = torch.zeros(len(chunk), T, HID, dtype=torch.float16)
            offs = torch.zeros(len(chunk), T, dtype=torch.long)
            tgt = torch.full((len(chunk), T), -100, dtype=torch.long)
            for i, c in enumerate(chunk):
                n, npm = len(c["ids"]), c["n_prompt"]
                k = rng.randint(2, 8)
                src, off = block_layout(npm, n, k, rng.randrange(k))
                ids[i, :n] = c["ids"]
                ph[i, :n] = c["h"][src]
                offs[i, :n] = off
                tgt[i, npm:n] = c["t8"][npm:n]
            ids, ph, offs, tgt = ids.to(DEV_S), ph.to(DEV_S), offs.to(DEV_S), tgt.to(DEV_S)
            h = sc.m.model(inputs_embeds=sc.embed(ids, ph, offs)).last_hidden_state
            sel = tgt != -100
            logits = sc.m.lm_head(h[sel]).float()
            loss = F.cross_entropy(logits, tgt[sel])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run = 0.98 * run + 0.02 * loss.item() if step > 1 else loss.item()
            if step % 100 == 0:
                log("  step %d/%d loss %.3f (%.2f s/step)" % (step, steps, run, (time.time() - t) / step))
    sc.eval()
    return step


@torch.no_grad()
def replay(sc, seqs, k):
    """Exact draft-and-verify replay. While drafts match, the scout's own drafts ARE the true words,
    so one forward pass per cycle over the true words gives exactly what autoregressive drafting would."""
    cycles = drafted = accepted = produced = 0
    for s in seqs:
        ids, npm, h, t8 = s["ids"].to(DEV_S), s["n_prompt"], s["h"].to(DEV_S), s["t8"].to(DEV_S)
        n_all = len(ids)
        cache = DynamicCache()
        z = torch.zeros(1, npm, dtype=torch.long, device=DEV_S)
        sc.m.model(inputs_embeds=sc.embed(ids[None, :npm], h[None, :npm], z), past_key_values=cache, use_cache=True)
        c = npm
        while c < n_all:
            have = cache.get_seq_length()          # positions already in the scout's memory
            n = min(k, n_all - c)
            pos = torch.arange(have, c + n, device=DEV_S)
            src = c - 1
            offs = (pos - src).clamp(min=0)
            offs[pos < c] = 0                      # catch-up positions (accepted last cycle): no pulse
            pulse = h[src].expand(len(pos), -1)
            hs = sc.m.model(inputs_embeds=sc.embed(ids[None, have:c + n], pulse[None], offs[None]),
                            past_key_values=cache, use_cache=True).last_hidden_state[0]
            pred = sc.m.lm_head(hs[c - have:]).argmax(-1)
            match = (pred == t8[c:c + n]).int()
            L = int(match.cumprod(0).sum())
            cycles += 1
            drafted += n
            accepted += L
            produced += L + 1
            c = c + L + 1
            if cache.get_seq_length() > c:
                try:
                    cache.crop(c)
                except ValueError:   # transformers 5.x: crop(n>0) refused, a negative n removes n tokens
                    cache.crop(c - cache.get_seq_length())
    return {"k": k, "cycles": cycles, "accept_rate": accepted / max(1, drafted),
            "tokens_per_cycle": produced / max(1, cycles),
            "laptop_tok_s_knee": laptop_tok_s(produced / max(1, cycles), k, "knee"),
            "laptop_tok_s_linear": laptop_tok_s(produced / max(1, cycles), k, "linear")}


def eval_variant(name, sc):
    rows = []
    for k in K_LIST:
        t = time.time()
        r = replay(sc, evals, k)
        rows.append(r)
        log("%-8s k=%d accept %.1f%%  words/cycle %.2f  laptop %.2f (knee) / %.2f (conservative) words/s  [%.1f min]" % (
            name, k, 100 * r["accept_rate"], r["tokens_per_cycle"], r["laptop_tok_s_knee"], r["laptop_tok_s_linear"],
            (time.time() - t) / 60))
    RESULTS.setdefault("variants", {})[name] = rows
    save_results(stage="eval_" + name)
    return rows

# %% [markdown]
# ## 3. Run: raw scout, then control, then pulse

# %%
log("plain 8B on the laptop: %.2f words/s" % plain_tok_s())
RESULTS["laptop_plain_tok_s"] = plain_tok_s()
raw = PulseScout(use_pulse=False, lora=False)
eval_variant("raw", raw)
del raw
free_gpu()

ctl = PulseScout(use_pulse=False)
RESULTS["control_steps"] = train_variant(ctl, train)
save_results(stage="trained_control")
eval_variant("control", ctl)
del ctl
free_gpu()

pul = PulseScout(use_pulse=True)
RESULTS["pulse_steps"] = train_variant(pul, train)
save_results(stage="trained_pulse")
eval_variant("pulse", pul)
torch.save({"proj": pul.proj.state_dict(), "off": pul.off.state_dict(),
            "lora": [l.state_dict() for l in pul.loras], "k_max": K_MAX, "lora_r": LORA_R},
           os.path.join(OUT, "pulse_scout_adapter.pt"))

# %% [markdown]
# ## 4. Verdict

# %%
V = RESULTS["variants"]
best = {n: max(V[n], key=lambda r: r["laptop_tok_s_linear"]) for n in V}
k4 = {n: next(r for r in V[n] if r["k"] == 4) for n in V}
ratio = best["pulse"]["laptop_tok_s_linear"] / best["control"]["laptop_tok_s_linear"]
gain_pts = 100 * (k4["pulse"]["accept_rate"] - k4["control"]["accept_rate"])
RESULTS["summary"] = {
    "best_k": {n: best[n]["k"] for n in best},
    "best_laptop_tok_s_conservative": {n: round(best[n]["laptop_tok_s_linear"], 2) for n in best},
    "best_laptop_tok_s_knee": {n: round(max(r["laptop_tok_s_knee"] for r in V[n]), 2) for n in V},
    "accept_k4_pct": {n: round(100 * k4[n]["accept_rate"], 1) for n in k4},
    "pulse_vs_control_speed": round(ratio, 3),
    "pulse_vs_control_accept_points_k4": round(gain_pts, 1),
    "pulse_vs_plain_8b": round(best["pulse"]["laptop_tok_s_linear"] / plain_tok_s(), 2),
}
log(json.dumps(RESULTS["summary"], indent=1))
verdict("Pulse-1", ratio >= 1.15 and gain_pts >= 5, ratio < 1.05,
        "pulse/control speed %.2fx, +%.1f acceptance points at k=4 (pass needs 1.15x and +5)" % (ratio, gain_pts))
