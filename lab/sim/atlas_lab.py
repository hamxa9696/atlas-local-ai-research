#!/usr/bin/env python3
"""Atlas Lab simulator v1 (standard library only; no model, no Claude, no internet).

    python lab/sim/atlas_lab.py                 full run: fit, search every combination, uncertainty, report
    python lab/sim/atlas_lab.py --draws 500     fewer uncertainty draws (faster)
    python lab/sim/atlas_lab.py --quick         fewer draws (about a third of the time)
    python lab/sim/atlas_lab.py --selftest      checks, then stops (baseline reproduces the measured exam scores; MoE hardware model
                                                reproduces the measured speeds; exam-time predictor reproduces runs 1a / 1b)

What it does, in plain words:
  1. Reads the REAL task runs Atlas already did on unseen exams (bench/fresh*-v0.7f-*.log): for every task, each
     AI step's reading/writing size and time, and the exact reasons the strict checker failed it.
  2. Fits reading and writing speed per brain from those step times (measured).
  3. Sorts every failure into a kind: missing fact, invented number, wrong form, wrong code, wrong data rows.
  4. Each technique (TECH below) has a chance to PREVENT a kind of failure, to DETECT it (so Atlas can repair it
     or honestly say "not verified"), plus speed effects and a build cost in days. Each chance is a RANGE and is
     labelled measured / paper / guess.
  5. Tries every combination of brain x techniques with the middle of each range, keeps the best trade-offs
     (right answers vs minutes vs false "OK"), then re-runs the best ones thousands of times with the ranges
     drawn at random to show how sure we can be, and which estimate decides the winner (= what to test next).
  6. Part 2 (v2.1): reads the REAL Fresh-C exams (bench/freshc*-1a-*.log, freshc*-1b-moe-speed.log; read only), adds the
     'checks passed' score, a bytes-per-word hardware model of the 30B mixture-of-experts and its options (placement, experts
     per word, drafting, pruning), a predictor of exam hours that replays real token counts, and the section
     'Combinations worth a real test'.
Results: lab/sim/results/latest.md (+ latest.json). Real test results go in lab/sim/evidence.json and override
the ranges ({"technique": {"prevent": {"missing": [lo, hi]}, ...}, "_measured": {...}}).
"""
import argparse
import itertools
import json
import math
import random
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BENCH = ROOT / "bench"
OUT = HERE / "results"

RUNS = {  # exam logs on frozen v0.7 (unseen tasks). 4B = the default writer; 8B = measurement of the bigger brain.
    "4b": ["fresh-v0.7f-4b.log", "freshb-v0.7f-4b.log"],
    "8b": ["freshb-v0.7f-8bc.log", "fresh-v0.7-8bc.log"],
}
KINDS = ["missing", "invented", "form", "code", "data"]
KIND_WORDS = {
    "missing": "a required fact/name/figure/sign-off is missing",
    "invented": "a number not in the sources",
    "form": "wrong length / count / shape",
    "code": "code fails hidden test cases",
    "data": "wrong rows or totals in a data task",
}


def classify(why):
    w = why.lower()
    if "hidden case" in w:
        return "code"
    if "invented" in w:
        return "invented"
    if "got (" in w or "wrong set" in w:
        return "data"
    if "length" in w or "shorter than" in w or "question mark" in w or "longer than" in w:
        return "form"
    return "missing"   # "missing", "does not say", "not signed", "no line", "is wrong", "leaks" ...


def load_tasks(files):
    tasks = []
    for f in files:
        p = BENCH / f
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.startswith("TASK "):
                continue
            t = json.loads(line[5:])
            if "strict" not in t:
                continue
            kinds = sorted({classify(w) for w in t.get("strict_why", [])})
            calls = [(c.get("kind", "?"), c.get("read", 0), c.get("gen", 0), c.get("s", 0.0)) for c in t.get("calls", [])]
            tasks.append({"id": t["id"], "exam": f.split("-v")[0], "cat": t.get("category", ""),
                          "strict": bool(t["strict"]), "kinds": kinds, "calls": calls, "seconds": t.get("seconds", 0.0)})
    return tasks


def fit_speed(tasks):
    """seconds per call = a*read_tokens + b*written_tokens + c   (least squares, 3x3 normal equations)."""
    rows = [(r, g, s) for t in tasks for (_, r, g, s) in t["calls"] if s > 0]
    S = [[0.0] * 3 for _ in range(3)]
    v = [0.0] * 3
    for r, g, s in rows:
        x = (r, g, 1.0)
        for i in range(3):
            v[i] += x[i] * s
            for j in range(3):
                S[i][j] += x[i] * x[j]
    a = [S[i][:] + [v[i]] for i in range(3)]          # Gauss-Jordan
    for i in range(3):
        piv = max(range(i, 3), key=lambda k: abs(a[k][i]))
        a[i], a[piv] = a[piv], a[i]
        for k in range(3):
            if k != i:
                f = a[k][i] / a[i][i]
                a[k] = [x - f * y for x, y in zip(a[k], a[i])]
    read_s, gen_s, fixed = (a[i][3] / a[i][i] for i in range(3))
    err = sum(abs(read_s * r + gen_s * g + fixed - s) for r, g, s in rows) / max(1, sum(s for *_, s in rows))
    return {"read_s_per_tok": read_s, "gen_s_per_tok": gen_s, "fixed_s": fixed, "calls": len(rows),
            "read_tok_per_s": 1 / read_s if read_s > 0 else None, "gen_tok_per_s": 1 / gen_s if gen_s > 0 else None,
            "abs_err_share": err}


# ----------------------------------------------------------------------------- brains
# prevent: extra chance (vs the 4B) that a failure kind does not happen at all. repair: chance a DETECTED failure
# is fixed by one repair attempt with this brain. speed: from fitted logs ("fit") or relative to the 8B fit.
BRAINS = {
    "4b": {"name": "Qwen3-4B on the graphics card", "speed": "fit", "evidence": "measured",
           "prevent": {}, "repair": {"missing": (0.4, 0.7), "invented": (0.4, 0.7), "form": (0.5, 0.8),
                                     "code": (0.05, 0.2), "data": (0.2, 0.5)}, "build_days": 0},
    "8b": {"name": "Qwen3-8B (card + processor)", "speed": "fit", "evidence": "measured (2/12 vs 1/12 on Fresh-B)",
           "prevent": {k: (0.02, 0.1) for k in KINDS}, "repair": {"missing": (0.5, 0.8), "invented": (0.5, 0.8),
                                                                   "form": (0.6, 0.85), "code": (0.15, 0.35), "data": (0.3, 0.6)},
           "build_days": 0},
    "moe30b": {"name": "Qwen3-30B-A3B (mixture of experts, 3B active)", "speed": ("rel8b", 1.0, 1.35), "evidence": "speed MEASURED (5.0 vs 4.2 tok/s); quality from run 1b when its logs exist, else guess",
               "prevent": {k: (0.08, 0.25) for k in KINDS}, "repair": {"missing": (0.55, 0.85), "invented": (0.55, 0.85),
                                                                       "form": (0.6, 0.85), "code": (0.25, 0.5), "data": (0.4, 0.7)},
               "build_days": 1, "note": "the 4-bit file is 17.3 GiB: it does not fit beside your apps in 16 GB RAM, so part of it streams from the SSD; MEASURED to run at 5.0 tok/s with 8 layers on the card (2.8 on the processor alone)"},
}

# ----------------------------------------------------------------------------- techniques
# prevent / detect: {kind: (lo, hi)}. speed: multipliers (lo, hi) on time of call groups:
#   read_all, gen_write, gen_repair, gen_all, task (whole task), code_tasks (whole task, coding only).
# extra_s: seconds added per task (lo, hi). noai: share of a week's tasks that become instant (lo, hi).
TECH = {
    # --- accuracy: stop failures before they happen
    "records_by_code": dict(area="accuracy", ev="guess", days=1, prevent={"data": (0.5, 0.9), "invented": (0.05, 0.2)},
                            what="Data tasks: the AI picks the rows, code builds the table and the sums."),
    "retrieval_pick": dict(area="accuracy", ev="paper", days=1, prevent={"missing": (0.1, 0.3)}, extra_s=(1, 4),
                           what="Find the right file by searching for the facts the task needs (RAG), not by a 60-word guess."),
    "skeleton": dict(area="accuracy+speed", ev="paper", days=1, prevent={"form": (0.3, 0.6), "missing": (0.03, 0.1)},
                     speed={"gen_write": (0.6, 0.9)},
                     what="Fill-in skeletons: fixed parts (greeting, sign-off, structure) written by code, AI fills the blanks."),
    "blocks": dict(area="accuracy", ev="paper (Voyager)", days=4,
                   prevent={"missing": (0.1, 0.35), "form": (0.2, 0.5), "code": (0.05, 0.2), "data": (0.15, 0.4)},
                   what="Lego blocks: every task is a new combination of small, tested building blocks."),
    "lessons": dict(area="accuracy", ev="paper (Reflexion)", days=1, prevent={k: (0.03, 0.15) for k in KINDS},
                    what="Learn from fixes: each correction is saved as a lesson and shown next time."),
    "prompt_compile": dict(area="accuracy", ev="paper (DSPy)", days=2, prevent={k: (0.03, 0.15) for k in KINDS},
                           what="Auto-tune instructions and examples on many tasks at once (no rule-by-rule over-fit)."),
    "code_select": dict(area="accuracy", ev="measured (best-of-4: no gain alone, +47% time) + paper (CodeT)", days=1,
                        prevent={"code": (0.0, 0.15)}, detect={"code": (0.2, 0.5)}, speed={"code_tasks": (1.3, 1.6)},
                        what="Code: several solutions + tests; keep the one the tests agree on."),
    # --- accuracy: catch failures (repair them, or honestly say 'not verified')
    "fact_ledger": dict(area="accuracy+honesty", ev="guess (review's #1 fix) + paper (T1 tool-verification, owner list)", days=1,
                        detect={"missing": (0.6, 0.9), "data": (0.3, 0.6), "form": (0.5, 0.8), "invented": (0.3, 0.6)},
                        extra_s=(3, 12), what="Code lists every required fact before writing and ticks them off after."),
    "agree_check": dict(area="honesty", ev="paper (self-consistency, semantic entropy)", days=1,
                        detect={"missing": (0.15, 0.4), "invented": (0.3, 0.5), "code": (0.15, 0.4), "data": (0.3, 0.5)},
                        speed={"gen_write": (1.4, 2.0)}, what="Write twice and compare; disagreement means 'unsure'."),
    "certificate": dict(area="honesty", ev="paper (conformal) + guess", days=1, honest=True,
                        what="Say 'verified' only when the checks really passed; otherwise list what is not verified."),
    "escalate_8b": dict(area="accuracy", ev="paper (FrugalGPT) + measured 8B", days=1, escalate=True,
                        what="If a check fails after the 4B's repair, the 8B tries once."),
    "prompt_compress": dict(area="accuracy+speed", ev="paper (LLMLingua; owner list)", days=1,
                            prevent={"missing": (0.05, 0.2)}, speed={"read_all": (0.5, 0.8)},
                            what="Shrink long inputs to their important lines instead of cutting files at 3,000 characters (review cause #3)."),
    # --- Intelligence Compiler family (lab/INTELLIGENCE-COMPILER.md)
    "compiler": dict(area="compiler", ev="paper (LLMCompiler, DSPy, PAL) + guess", days=6,
                     prevent={"form": (0.3, 0.6), "data": (0.4, 0.8), "missing": (0.1, 0.3), "invented": (0.1, 0.3), "code": (0.0, 0.1)},
                     speed={"gen_all": (0.4, 0.8)},
                     what="Intelligence Compiler: request -> plan of steps labelled CODE / FILL / THINK; AI only fills blanks and thinks."),
    "typed_steps": dict(area="compiler", ev="guess", days=1,
                        detect={"invented": (0.4, 0.7), "form": (0.4, 0.7), "data": (0.3, 0.6), "missing": (0.1, 0.3)},
                        what="Type checking: every step's output (date, price, names, table) is checked by code before use."),
    "context_slice": dict(area="compiler", ev="paper (RAG, LLMLingua) + guess", days=1,
                          prevent={"missing": (0.05, 0.15)}, speed={"read_all": (0.3, 0.6)},
                          what="Dead-code elimination for context: each step sees only the lines it needs."),
    "plan_cache": dict(area="compiler", ev="guess (crystals v1 measured for exact repeats)", days=1,
                       noai=(0.03, 0.1), speed={"task": (0.8, 0.95)},
                       what="JIT plan cache: a similar task reuses the compiled plan; AI only for the new blanks."),
    "precompute_facts": dict(area="compiler", ev="paper (sleep-time compute) + guess", days=1,
                             speed={"read_all": (0.5, 0.8)}, prevent={"missing": (0.02, 0.08)},
                             what="Partial evaluation: facts pulled out of files when saved, not when a task asks."),
    "parallel_steps": dict(area="compiler", ev="paper (LLMCompiler 3.7x on cloud APIs; small on one laptop)", days=1,
                           speed={"task": (0.85, 0.97)}, what="Independent steps and tool calls run at the same time."),
    "pgo_routing": dict(area="compiler", ev="paper (RouteLLM, AgentRouter) + guess", days=1,
                        prevent={k: (0.02, 0.08) for k in KINDS},
                        what="Profile-guided routing: step types that often fail go to the stronger brain automatically."),
    "planes_kernel": dict(area="hardware", ev="MEASURED quality (Kaggle b PASS: -1.11 bit/weight vs plain rounding); speed guess", days=15,
                          speed={"gen_all": (0.65, 1.05)},
                          what="Water-filling bit planes with a custom kernel: same quality from fewer bits (needs weeks of kernel work)."),
    # --- ideas that LOST alone (measured numbers); back in only so partners can rescue them (PAIRS)
    "drafting": dict(area="speed (lost alone: +10-30% on CPU)", ev="MEASURED", days=0, speed={"gen_all": (0.8, 0.95)},
                     what="Small brain drafts, big brain checks several words at once (speculative decoding)."),
    "noise_floor": dict(area="speed (lost alone: +4%)", ev="MEASURED (Kaggle c)", days=2, speed={"gen_all": (0.95, 0.99)}, requires=("drafting",),
                        what="Accept a draft word when it is within the brain's own noise (needs drafting)."),
    "skip_neurons": dict(area="speed (lost alone: 0.99x on this CPU)", ev="MEASURED (Colab f quality PASS, laptop 0.99x)", days=3,
                         speed={"gen_all": (0.98, 1.02)}, what="Skip ~48% of knowledge-layer neurons chosen by a cheap preview."),
    "lattice": dict(area="compression (lost alone: 44% slower)", ev="MEASURED", days=3, speed={"gen_all": (1.3, 1.5)},
                    what="Lattice-coded 2-3 bit weights: smaller file, slower unpacking on this CPU."),
    "pulse": dict(area="speed (lost alone: 0.69x)", ev="MEASURED (Colab a)", days=4, speed={"gen_all": (1.3, 1.6)},
                  what="Big brain steers the small brain every few words (pulse decoding)."),
    # --- new dimensions ("think beyond")
    "answer_ahead": dict(area="no-AI (time shift)", ev="paper (sleep-time compute) + guess", days=2, noai=(0.05, 0.15),
                         what="Overnight: pre-write replies to waiting messages and likely next tasks; ready before you ask."),
    "owner_10s_fix": dict(area="honesty -> usefulness", ev="guess", days=0, owner_fix=(0.6, 0.9), requires=("certificate",),
                          what="When Atlas says 'not verified: X', you fix X in ~10 s; counts towards useful results."),
    # --- speed
    "copy_decode": dict(area="speed", ev="measured small test + paper", days=1,
                        speed={"gen_repair": (0.5, 0.8), "gen_write": (0.9, 1.0)},
                        what="Copy words that already exist in the input instead of writing them (edits, repairs)."),
    "file_cache": dict(area="speed", ev="measured 30x on known context; share of reuse guessed", days=2,
                       speed={"read_all": (0.3, 0.7)}, what="Saved reading per file: never re-read a known file."),
    "eagle": dict(area="speed", ev="paper (2-3x on GPUs); unknown on this laptop", days=5, speed={"gen_all": (0.6, 0.95)},
                  what="Guess-heads on the brain itself (EAGLE/Medusa) write several words per step."),
    "speculative_actions": dict(area="speed", ev="guess", days=1, speed={"task": (0.93, 0.99)},
                                what="Prepare the next likely step (open the file) while the AI still writes."),
    "overnight_study": dict(area="speed+accuracy", ev="paper (Sleep-time compute, owner list) + guess", days=2, speed={"read_all": (0.5, 0.85)},
                            prevent={k: (0.0, 0.06) for k in KINDS},
                            what="While idle: pre-read files, re-practise failed tasks, keep the lessons."),
    "template_crystals": dict(area="no-AI", ev="measured 17% on Daily-10 (crystals v1); more is a guess", days=2,
                              noai=(0.1, 0.3), what="Owner-approved templates: repeat jobs done instantly by code."),
}

# Pair effects: what two techniques do TOGETHER beyond their separate effects. speed: extra multipliers (lo, hi);
# prevent/detect: extra chances; cancel: techniques whose own effect is dropped (same job done twice).
PAIRS = [
    dict(a="skip_neurons", b="planes_kernel", ev="guess (one kernel pays the preview cost once)", speed={"gen_all": (0.75, 0.95)},
         why="Skipping neurons inside the same bit-plane kernel: the preview is the first plane, already loaded."),
    dict(a="lattice", b="planes_kernel", ev="guess", speed={"gen_all": (0.75, 0.9)},
         why="A custom kernel removes most of the lattice unpacking penalty."),
    dict(a="drafting", b="compiler", ev="reasoning (code writes the predictable words, AI keeps the hard ones)", speed={"gen_all": (1.04, 1.15)},
         why="Drafts are accepted less when only the hard words are left for the AI."),
    dict(a="drafting", b="skeleton", ev="reasoning", speed={"gen_all": (1.02, 1.08)}, why="Same: the easy words are gone."),
    dict(a="drafting", b="copy_decode", ev="measured small test (both guess from the same text)", speed={"gen_all": (1.03, 1.1)},
         why="Two ways of guessing ahead compete for the same easy words."),
    dict(a="drafting", b="agree_check", ev="guess", speed={"gen_write": (0.75, 0.9)},
         why="The first answer is a free draft for the second: the check costs much less."),
    dict(a="pulse", b="compiler", ev="guess", speed={"gen_all": (0.9, 1.0)}, why="Shorter blanks leave pulse less to steer; still slow."),
    dict(a="file_cache", b="precompute_facts", ev="reasoning (both save the same reading)", speed={"read_all": (1.2, 1.5)},
         why="Both save the same reading: gains do not multiply."),
    dict(a="file_cache", b="context_slice", ev="reasoning", speed={"read_all": (1.1, 1.4)}, why="Less to read leaves less to save."),
    dict(a="plan_cache", b="template_crystals", ev="guess", noai=(0.03, 0.08), why="Approved templates seed the plan cache."),
    dict(a="lessons", b="pgo_routing", ev="guess", prevent={k: (0.01, 0.04) for k in KINDS}, why="Lessons say which steps fail; routing acts on it."),
    dict(a="compiler", b="blocks", ev="by design", cancel=("blocks",), why="The compiler is built from the blocks: counted once."),
    dict(a="compiler", b="skeleton", ev="by design", cancel=("skeleton",), why="The compiler writes the fixed parts itself."),
    dict(a="compiler", b="records_by_code", ev="by design", cancel=("records_by_code",), why="Data rows by code is a compiler step."),
    dict(a="typed_steps", b="fact_ledger", ev="reasoning", detect={"missing": (0.03, 0.1)}, why="Ledger says what must appear, types say what form."),
    dict(a="escalate_8b", b="file_cache", ev="measured 30x saved reading", speed={"task": (0.95, 0.99)}, why="The 8B re-uses the saved reading of the 4B's files."),
    dict(a="answer_ahead", b="overnight_study", ev="guess", noai=(0.02, 0.05), why="Same idle hours, shared reading."),
    dict(a="eagle", b="drafting", ev="reasoning", cancel=("drafting",), why="Two drafters: keep the better one."),
]

# Laptop resources (measured: 8B file 4.86 GB, 4B 2.33 GB; RAM 16.6 GB with ~8.5 GB used by apps; card 3.6 GB free).
HWRES = {"ram_free_gb": 16.6 - 8.5, "vram_gb": 3.6,
         "brain": {"4b": {"vram": 3.2, "ram": 0.8}, "8b": {"vram": 3.2, "ram": 2.6}, "moe30b": {"vram": 3.2, "ram": 14.0}}}

WEEK = {"repeat_share_base": 0.17}   # measured: crystals v1 made 17% of Daily-10 instant (no AI)


def stack(ps, overlap):
    """Combined chance from several techniques aimed at the same failures. Fully independent would be
    1 - prod(1 - p); real techniques overlap (they catch the same easy cases), so only a share 'overlap'
    of the extra gain beyond the single best technique is counted."""
    ps = [p for p in ps if p > 0]
    if not ps:
        return 0.0
    best = max(ps)
    indep = 1 - math.prod(1 - p for p in ps)
    return best + overlap * (indep - best)


OVERLAP = (0.3, 0.8)   # guess: how much of a second technique's gain on the same failures is really new


def mid(r):
    return (r[0] + r[1]) / 2


def draw(r, rng):
    return r[0] + (r[1] - r[0]) * rng.random()


def apply_evidence():
    p = HERE / "evidence.json"
    if not p.exists():
        return {}
    ev = json.loads(p.read_text(encoding="utf-8"))
    for key, spec in ev.items():
        if key.startswith("_"):
            continue
        target = TECH.get(key) or BRAINS.get(key)
        if target is None:
            continue
        for field, val in spec.items():
            if isinstance(val, dict) and isinstance(target.get(field), dict):
                target[field].update({k: tuple(v) for k, v in val.items()})
            else:
                target[field] = tuple(val) if isinstance(val, list) else val
        target["ev"] = "MEASURED (evidence.json)"
    return ev


# ----------------------------------------------------------------------------- model
class Model:
    def __init__(self):
        self.t4 = load_tasks(RUNS["4b"])
        self.t8 = load_tasks(RUNS["8b"])
        self.fit = {"4b": fit_speed(self.t4), "8b": fit_speed(self.t8)}
        self.tech_names = list(TECH)
        # per-task call sums, measured on the 4B runs (the 8B/MoE re-use the same steps with their own rates)
        self.tasks = []
        for t in self.t4:
            agg = {"read": 0, "gen_write": 0, "gen_repair": 0, "gen_other": 0, "calls": 0}
            for kind, r, g, _ in t["calls"]:
                agg["read"] += r
                agg["calls"] += 1
                agg["gen_repair" if kind == "repair" else ("gen_write" if kind == "write" else "gen_other")] += g
            self.tasks.append({**t, **agg})
        reps = [(r, g) for t in self.t4 for (k, r, g, _) in t["calls"] if k == "repair"]
        self.repair_tok = (sum(r for r, _ in reps) / max(1, len(reps)), sum(g for _, g in reps) / max(1, len(reps)))

    def rates(self, brain, P):
        b = BRAINS[brain]
        if b["speed"] == "fit":
            f = self.fit[brain]
            return f["read_s_per_tok"], f["gen_s_per_tok"], f["fixed_s"]
        f = self.fit["8b"]
        k = P[("brain_speed", brain)]
        return f["read_s_per_tok"] / k, f["gen_s_per_tok"] / k, f["fixed_s"]

    def params(self, rng=None):
        """One set of numbers: middle of every range (rng=None) or a random draw inside every range."""
        pick = (lambda r: draw(r, rng)) if rng else mid
        P = {("overlap",): pick(OVERLAP)}
        for bn, b in BRAINS.items():
            for k in KINDS:
                P[("bprev", bn, k)] = pick(b["prevent"].get(k, (0, 0)))
                P[("brep", bn, k)] = pick(b["repair"][k])
            if b["speed"] != "fit":
                P[("brain_speed", bn)] = pick(b["speed"][1:])
        for tn, t in TECH.items():
            for k in KINDS:
                P[("prev", tn, k)] = pick(t.get("prevent", {}).get(k, (0, 0)))
                P[("det", tn, k)] = pick(t.get("detect", {}).get(k, (0, 0)))
            for g, r in t.get("speed", {}).items():
                P[("spd", tn, g)] = pick(r)
            P[("extra", tn)] = pick(t.get("extra_s", (0, 0)))
            P[("noai", tn)] = pick(t.get("noai", (0, 0)))
        P[("ofix",)] = pick(TECH["owner_10s_fix"]["owner_fix"])
        for i, pr in enumerate(PAIRS):
            for k in KINDS:
                P[("pprev", i, k)] = pick(pr.get("prevent", {}).get(k, (0, 0)))
                P[("pdet", i, k)] = pick(pr.get("detect", {}).get(k, (0, 0)))
            for g, r in pr.get("speed", {}).items():
                P[("pspd", i, g)] = pick(r)
            P[("pnoai", i)] = pick(pr.get("noai", (0, 0)))
        return P

    def evaluate(self, brain, techs, P):
        """Expected results over the logged unseen tasks for one brain + set of techniques."""
        ts = set(techs)
        if "escalate_8b" in ts and brain != "4b":
            return None
        for tn in ts:
            if any(r not in ts for r in TECH[tn].get("requires", ())):
                return None
        active_pairs = [i for i, pr in enumerate(PAIRS) if pr["a"] in ts and pr["b"] in ts]
        cancelled = {c for i in active_pairs for c in PAIRS[i].get("cancel", ())}
        eff = ts - cancelled
        res = {}
        for k in KINDS:   # chance that one failure of kind k ends up fixed, and that it is caught at all
            ov = P[("overlap",)]
            pv = [P[("bprev", brain, k)]] + [P[("prev", tn, k)] for tn in eff] + [P[("pprev", i, k)] for i in active_pairs]
            dv = [P[("det", tn, k)] for tn in eff] + [P[("pdet", i, k)] for i in active_pairs]
            keep = 1 - stack(pv, ov)
            det = stack(dv, ov)
            rep = P[("brep", brain, k)]
            fix_after = rep + ((1 - rep) * P[("brep", "8b", k)] if "escalate_8b" in ts else 0)
            res[k] = (1 - keep + keep * det * fix_after, keep * det, keep * (1 - det), keep * det * (1 - fix_after))
        rs, gs, fx = self.rates(brain, P)
        m = {g: 1.0 for g in ("read_all", "gen_write", "gen_repair", "gen_all", "task", "code_tasks")}
        extra = 0.0
        for tn in eff:
            for g in TECH[tn].get("speed", {}):
                m[g] *= P[("spd", tn, g)]
            extra += P[("extra", tn)]
        for i in active_pairs:
            for g in PAIRS[i].get("speed", {}):
                m[g] *= P[("pspd", i, g)]
        rep_s = rs * self.repair_tok[0] + gs * self.repair_tok[1] + fx
        rep8 = self.fit["8b"]["read_s_per_tok"] * self.repair_tok[0] + self.fit["8b"]["gen_s_per_tok"] * self.repair_tok[1] + self.fit["8b"]["fixed_s"]
        n = len(self.tasks)
        ok = false_ok = flagged = 0.0
        secs = 0.0
        for t in self.tasks:
            base = (rs * t["read"] * m["read_all"]
                    + gs * m["gen_all"] * (t["gen_write"] * m["gen_write"] + t["gen_repair"] * m["gen_repair"] + t["gen_other"])
                    + fx * t["calls"]) * m["task"] + extra
            if t["cat"] == "coding":
                base *= m["code_tasks"]
            if t["strict"]:
                ok += 1
                secs += base
                continue
            p_ok, p_wrong_unseen = 1.0, 1.0
            extra_rep = 0.0
            for k in t["kinds"]:
                fixed, detected, unseen, _ = res[k]
                p_ok *= fixed
                p_wrong_unseen *= 1 - detected   # all remaining faults unseen -> Atlas says OK while wrong
                extra_rep += detected * (rep_s * m["gen_repair"] + ((1 - P[("brep", brain, k)]) * rep8 if "escalate_8b" in ts else 0))
            ok += p_ok
            if "certificate" in ts:
                fo = (1 - p_ok) * p_wrong_unseen
            else:   # without the honest certificate, a detected-but-unfixed fault is still reported as "OK" half the time
                fo = (1 - p_ok) * (p_wrong_unseen + 0.5 * (1 - p_wrong_unseen))
            false_ok += fo
            flagged += (1 - p_ok) - fo
            secs += base + extra_rep
        noai = min(0.8, WEEK["repeat_share_base"] + sum(P[("noai", tn)] for tn in eff) + sum(P[("pnoai", i)] for i in active_pairs))
        mins = secs / n / 60
        useful = (ok + flagged * (P[("ofix",)] if "owner_10s_fix" in ts else 0)) / n
        br = HWRES["brain"][brain]
        ram = br["ram"] + (4.9 if "escalate_8b" in ts else 0) + (0.3 if "drafting" in ts or "pulse" in ts else 0)
        if "planes_kernel" in ts:
            ram *= 0.75
        if ram > HWRES["ram_free_gb"] + 1e-9 and brain != "moe30b":
            return None
        return {"brain": brain, "techs": sorted(ts), "fix_k": {k: res[k][0] for k in KINDS}, "right": ok / n, "false_ok": false_ok / n, "flagged": flagged / n,
                "useful": useful, "ram_gb": ram, "vram_gb": br["vram"], "fits": ram <= HWRES["ram_free_gb"],
                "pairs": [i for i in active_pairs],
                "min_per_task": mins, "week_min_per_task": mins * (1 - noai), "noai": noai,
                "build_days": BRAINS[brain]["build_days"] + sum(TECH[tn]["days"] for tn in ts)}


def pareto(rows, keys=(("useful", 1), ("false_ok", -1), ("min_per_task", -1), ("build_days", -1)), keep=600):
    by_days = {}
    for r in rows:   # pre-filter: per effort level keep only the most accurate few hundred (front lives there)
        by_days.setdefault(r["build_days"], []).append(r)
    rows = [r for v in by_days.values() for r in sorted(v, key=lambda r: (-r["useful"], r["false_ok"], r["min_per_task"]))[:keep]]
    rows = sorted(rows, key=lambda r: (-r["useful"], r["min_per_task"]))
    front = []
    for r in rows:
        dom = False
        for f in front:
            if all(s * f[k] >= s * r[k] for k, s in keys) and any(s * f[k] > s * r[k] for k, s in keys):
                dom = True
                break
        if not dom:
            front.append(r)
    return front


def beam(M, P, width=400):
    """Too many techniques to try every combination: grow sets one technique at a time, keeping the best
    'width' sets per brain and size by a mix of accuracy, honesty, time and effort (keeps varied trade-offs)."""
    rows, names = [], M.tech_names
    for brain in BRAINS:
        layer = [()]
        seen = set()
        for _ in range(len(names)):
            cand = {}
            for ts in layer:
                for tn in names:
                    if tn in ts:
                        continue
                    key = tuple(sorted(ts + (tn,)))
                    if key in seen:
                        continue
                    seen.add(key)
                    r = M.evaluate(brain, key, P)
                    if r:
                        cand[key] = r
            if not cand:
                break
            rows += cand.values()
            groups = {}
            for k, r in cand.items():
                groups.setdefault(r["build_days"], []).append((k, r))
            keep = []
            for g in groups.values():
                g.sort(key=lambda kr: (-kr[1]["useful"], kr[1]["false_ok"], kr[1]["min_per_task"]))
                keep += [k for k, _ in g[:max(10, width // len(groups))]]
            layer = keep
        r0 = M.evaluate(brain, (), P)
        if r0:
            rows.append(r0)
    return rows


def search(M, P, max_techs=None):
    names = M.tech_names
    if len(names) > 17 and not max_techs:
        return beam(M, P)
    rows = []
    for brain in BRAINS:
        for n in range(0, (max_techs or len(names)) + 1):
            for combo in itertools.combinations(names, n):
                r = M.evaluate(brain, combo, P)
                if r:
                    rows.append(r)
    return rows


def uncertainty(M, combos, draws, seed=7):
    rng = random.Random(seed)
    samples = {i: [] for i in range(len(combos))}
    keyvals = []
    all_tasks = M.tasks
    wins = [0] * len(combos)
    for _ in range(draws):
        P = M.params(rng)
        keyvals.append(P)
        M.tasks = [rng.choice(all_tasks) for _ in all_tasks]     # bootstrap: a different random exam each draw
        res = [M.evaluate(b, ts, P) for (b, ts) in combos]
        for i, r in enumerate(res):
            samples[i].append(r)
        best = max(range(len(res)), key=lambda i: (round(res[i]["useful"], 2), -res[i]["min_per_task"]))
        wins[best] += 1
    M.tasks = all_tasks
    out = []
    for i, (b, ts) in enumerate(combos):
        s = samples[i]

        def q(key, p):
            v = sorted(x[key] for x in s)
            return v[min(len(v) - 1, int(p * len(v)))]
        out.append({"brain": b, "techs": list(ts),
                    "right": (q("right", 0.1), q("right", 0.5), q("right", 0.9)),
                    "false_ok": (q("false_ok", 0.1), q("false_ok", 0.5), q("false_ok", 0.9)),
                    "min_per_task": (q("min_per_task", 0.1), q("min_per_task", 0.5), q("min_per_task", 0.9)),
                    "useful": (q("useful", 0.1), q("useful", 0.5), q("useful", 0.9)),
                    "win_share": wins[i] / draws, "ram_gb": s[0]["ram_gb"], "samples": s})
    return out, keyvals


def decisive(keyvals, samples, metric="right", top=8):
    """Which uncertain estimates move the result most (rank correlation) = most worth a real test."""
    ys = [s[metric] for s in samples]

    def ranks(v):
        o = sorted(range(len(v)), key=lambda i: v[i])
        r = [0] * len(v)
        for k, i in enumerate(o):
            r[i] = k
        return r
    ry = ranks(ys)
    n = len(ys)
    out = []
    for key in keyvals[0]:
        xs = [kv[key] for kv in keyvals]
        if max(xs) - min(xs) < 1e-12:
            continue
        rx = ranks(xs)
        mx = my = (n - 1) / 2
        cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
        var = sum((a - mx) ** 2 for a in rx)
        rho = cov / var if var else 0
        if abs(rho) > 0.05:
            out.append((abs(rho), rho, key))
    out.sort(reverse=True)
    return out[:top]


def pair_analysis(M, P, brain="4b"):
    """Synergy of every pair of techniques: what they do together minus what each does alone."""
    names = M.tech_names
    base = M.evaluate(brain, (), P)
    one = {tn: M.evaluate(brain, (tn,), P) for tn in names}
    out = []
    for a, b in itertools.combinations(names, 2):
        ab = M.evaluate(brain, (a, b), P)
        if not ab or not one[a] or not one[b]:
            continue
        d_right = ab["useful"] - one[a]["useful"] - one[b]["useful"] + base["useful"]
        t_syn = (ab["min_per_task"] * base["min_per_task"]) / (one[a]["min_per_task"] * one[b]["min_per_task"])
        out.append((a, b, d_right, t_syn, ab))
    return base, one, out


def label(key):
    kind = key[0]
    if kind == "prev":
        return "%s: chance it prevents '%s' failures" % (key[1], key[2])
    if kind == "det":
        return "%s: chance it catches '%s' failures" % (key[1], key[2])
    if kind == "brep":
        return "%s brain: chance a caught '%s' failure gets repaired" % (key[1], key[2])
    if kind == "bprev":
        return "%s brain: extra '%s' failures it avoids" % (key[1], key[2])
    if kind == "spd":
        return "%s: speed factor on %s" % (key[1], key[2])
    return " ".join(map(str, key))


def fmt_techs(ts):
    return ", ".join(ts) if ts else "(nothing new)"


def pct(x):
    return "%d%%" % round(100 * x)


def report(M, P, rows, front, unc, dec, elapsed, draws):
    base = M.evaluate("4b", [], P)
    base8 = M.evaluate("8b", [], P)
    measured4 = sum(t["strict"] for t in M.tasks) / len(M.tasks)
    kinds_count = {k: sum(k in t["kinds"] for t in M.tasks if not t["strict"]) for k in KINDS}
    L = ["# Atlas Lab: simulation results", "",
         "Made by `python lab/sim/atlas_lab.py` in %.0f s, %d combinations tried, %d uncertainty draws. "
         "No AI and no Claude were used to run it." % (elapsed, len(rows), draws), "",
         "## In plain words", ""]
    best = unc[0]
    L += ["- Today (4B, nothing new): **%s right** on the %d logged unseen tasks, **%s wrong but reported OK**, %.1f min per task."
          % (pct(base["right"]), len(M.tasks), pct(base["false_ok"]), base["min_per_task"]),
          "- Best combination found within a modest build effort is listed first below. "
          "Its likely range of right answers is %s to %s (middle %s)." % (pct(best["right"][0]), pct(best["right"][2]), pct(best["right"][1])),
          "- These are estimates built on our real failure logs plus ranges for each technique. "
          "The ranking is useful; the exact numbers need a real test on a NEW sealed exam.", ""]
    L += ["## Check: does the simulator reproduce what we measured?", "",
          "| | measured | simulator |", "|---|---|---|",
          "| 4B right answers (Fresh-12 + Fresh-B, frozen v0.7) | %s | %s |" % (pct(measured4), pct(base["right"])),
          "| 4B minutes per task | %.1f | %.1f |" % (sum(t["seconds"] for t in M.tasks) / len(M.tasks) / 60, base["min_per_task"]),
          "| 8B gain over the 4B, same tasks | +8 pts (Fresh-B 2/12 vs 1/12) | %+d pts |" % round(100 * (base8["right"] - base["right"])),
          "| 8B minutes per task (Fresh-B) | 5.1 | %.1f |" % base8["min_per_task"], ""]
    f4, f8 = M.fit["4b"], M.fit["8b"]
    L += ["Speed fitted from %d + %d logged AI steps: 4B reads %.0f and writes %.1f words/s; 8B reads %.0f and writes %.1f words/s "
          "(step-time error %d%% / %d%%)." % (f4["calls"], f8["calls"], f4["read_tok_per_s"], f4["gen_tok_per_s"],
                                               f8["read_tok_per_s"], f8["gen_tok_per_s"], round(100 * f4["abs_err_share"]), round(100 * f8["abs_err_share"])), "",
          "Why the %d failed tasks failed (a task can have several kinds):" % sum(not t["strict"] for t in M.tasks), ""]
    for k in KINDS:
        L.append("- %s: %d tasks (%s)" % (k, kinds_count[k], KIND_WORDS[k]))
    L += ["", "## Best combinations (with uncertainty: 10% / middle / 90%)", "",
          "| # | brain | techniques | right answers | wrong but 'OK' | min/task | build days |", "|---|---|---|---|---|---|---|"]
    for i, u in enumerate(unc, 1):
        days = BRAINS[u["brain"]]["build_days"] + sum(TECH[t]["days"] for t in u["techs"])
        L.append("| %d | %s | %s | %s / **%s** / %s | %s / %s / %s | %.1f / %.1f / %.1f | %d |" % (
            i, u["brain"], fmt_techs(u["techs"]), *map(pct, u["right"]), *map(pct, u["false_ok"]), *u["min_per_task"], days))
    L += ["", "## What each technique adds on its own (added to today's 4B)", "",
          "| technique | right answers | wrong but 'OK' | min/task (new tasks) | min/task (real week) | build days | evidence | what it is |", "|---|---|---|---|---|---|---|---|"]
    singles = []
    for tn in M.tech_names:
        r = M.evaluate("4b", [tn], P)
        if r:
            singles.append((r["right"] - base["right"], tn, r))
    for d, tn, r in sorted(singles, reverse=True):
        L.append("| %s | %+d pts | %s | %.1f | %.1f | %d | %s | %s |" % (tn, round(100 * d), pct(r["false_ok"]), r["min_per_task"], r["week_min_per_task"],
                                                             TECH[tn]["days"], TECH[tn]["ev"], TECH[tn]["what"]))
    for title, ok_brains in (("Best trade-offs by effort, brains we already have (4B / 8B; middle estimates)", ("4b", "8b")),
                             ("Same, if the 30B mixture-of-experts brain turns out to fit (UNKNOWN)", ("4b", "8b", "moe30b"))):
        L += ["", "## " + title, "", "| build days up to | brain | techniques | right | wrong but 'OK' | min/task | min/task (week) |", "|---|---|---|---|---|---|---|"]
        for cap in (2, 4, 6, 9, 14, 99):
            cand = [r for r in rows if r["build_days"] <= cap and r["brain"] in ok_brains]
            b = max(cand, key=lambda r: (round(r["right"], 3), -r["false_ok"], -r["min_per_task"]))
            L.append("| %s | %s | %s | %s | %s | %.1f | %.1f |" % (cap if cap < 99 else "any", b["brain"], fmt_techs(b["techs"]), pct(b["right"]),
                                                              pct(b["false_ok"]), b["min_per_task"], b["week_min_per_task"]))
    L += ["", "Note on moe30b: " + BRAINS["moe30b"]["note"] + "."]
    L += ["", "## Fastest set-ups that keep the best accuracy (middle estimates)", ""]
    top_right = max(r["right"] for r in rows)
    for thr in (0.9, 0.75):
        cand = [r for r in rows if r["right"] >= thr * top_right]
        b = min(cand, key=lambda r: (r["min_per_task"], r["build_days"]))
        L.append("- >= %d%% of the best accuracy: %s + %s -> %s right, %.1f min/task, %d build days" % (
            round(100 * thr), b["brain"], fmt_techs(b["techs"]), pct(b["right"]), b["min_per_task"], b["build_days"]))
    L += ["", "## Which estimate decides the winner (= what to test for real next)", "",
          "For combination #1, these uncertain numbers move its right-answer score the most:", ""]
    for a, rho, key in dec:
        L.append("- %s (influence %.2f)" % (label(key), rho))
    base_p, one, pairs = pair_analysis(M, P)
    L += ["", "## Pairs: which techniques help each other and which cancel out (4B, middle estimates)", "",
          "Synergy = what the pair does together minus what each does alone. Time factor < 1.00 = together faster than expected.", "",
          "**Help each other (Lego keepers)**", "", "| pair | extra useful results | time factor | why |", "|---|---|---|---|"]
    why = {(pr["a"], pr["b"]): pr["why"] for pr in PAIRS}
    why.update({(pr["b"], pr["a"]): pr["why"] for pr in PAIRS})
    good = sorted(pairs, key=lambda x: (-(x[2] * 100 - (x[3] - 1) * 30)))
    shown = 0
    for a, b, dr, ts_, ab in good:
        if dr > 0.004 or ts_ < 0.97:
            L.append("| %s + %s | %+.1f pts | %.2f | %s |" % (a, b, 100 * dr, ts_, why.get((a, b), "different jobs: one catches the mistake, the other fixes it" if dr > 0.02 else "small: they speed up different parts")))
            shown += 1
        if shown >= 15:
            break
    L += ["", "**Cancel out or hurt each other**", "", "| pair | lost useful results | time factor | why |", "|---|---|---|---|"]
    bad = sorted(pairs, key=lambda x: (x[2] * 100 - (x[3] - 1) * 30))
    shown = 0
    for a, b, dr, ts_, ab in bad:
        if dr < -0.004 or ts_ > 1.03:
            L.append("| %s + %s | %+.1f pts | %.2f | %s |" % (a, b, 100 * dr, ts_, why.get((a, b), "they catch the same mistakes (overlap)")))
            shown += 1
        if shown >= 15:
            break
    L += ["", "## Can a partner rescue the ideas that lost alone? (4B, minutes per task, middle estimates)", "",
          "| idea that lost | alone | best partner | together | partner alone | verdict |", "|---|---|---|---|---|---|"]
    for f in ("drafting", "noise_floor", "skip_neurons", "lattice", "pulse"):
        best = None
        for tn in M.tech_names:
            if tn == f:
                continue
            req = TECH[f].get("requires", ())
            combo = tuple(sorted({f, tn, *req}))
            r = M.evaluate("4b", combo, P)
            alone_p = M.evaluate("4b", tuple(sorted({tn, *req} - {f})) or (), P) if tn not in req else M.evaluate("4b", tuple(req), P)
            if not r or not alone_p:
                continue
            gain = alone_p["min_per_task"] - r["min_per_task"]
            if best is None or gain > best[0]:
                best = (gain, tn, r, alone_p)
        fa = M.evaluate("4b", tuple(sorted({f, *TECH[f].get("requires", ())})), P)
        if best and fa:
            g, tn, r, ap = best
            L.append("| %s | %.2f | %s | %.2f | %.2f | %s |" % (f, fa["min_per_task"], tn, r["min_per_task"], ap["min_per_task"],
                     "RESCUED: worth keeping as a Lego with %s" % tn if r["min_per_task"] < min(fa["min_per_task"], ap["min_per_task"]) - 0.03
                     else ("helps a little alone; no partner makes it better" if fa["min_per_task"] < base_p["min_per_task"] - 0.03 else "still not worth it")))
    L += ["", "## Statistics: how sure is the ranking?", "",
          "Each of the %d draws used random values inside every range AND a random re-draw of the 24 exam tasks (bootstrap)." % draws, "",
          "| # | brain | techniques | useful results* (10/50/90%%) | share of draws where it is the best | RAM GB |", "|---|---|---|---|---|---|"]
    for i, u in enumerate(unc, 1):
        L.append("| %d | %s | %s | %s / %s / %s | %s | %.1f |" % (i, u["brain"], fmt_techs(u["techs"]), *map(pct, u["useful"]), pct(u["win_share"]), u["ram_gb"]))
    L += ["", "*useful = right first time, plus tasks Atlas honestly flagged that you fix in ~10 s (only with certificate + owner_10s_fix).",
          "Free RAM assumed %.1f GB beside your apps; set-ups that do not fit are left out (except the 30B, shown as UNKNOWN)." % HWRES["ram_free_gb"]]
    L += ["", "## Assumptions to keep in mind", "",
          "- Techniques aimed at the same failures overlap: only %d-%d%% of a second technique's extra gain is counted (guess)." % tuple(round(100 * x) for x in OVERLAP),
          "- Tasks that passed stay passed (no technique is assumed to break a working task).",
          "- Without the honest certificate, a caught-but-unfixed fault is still reported 'OK' half the time (today's mixed behaviour).",
          "- 'Week' numbers assume %d%% of real work repeats (measured on Daily-10) plus what templates add." % round(100 * WEEK["repeat_share_base"]),
          "- Only %d logged tasks: a coarse ruler. Every real result goes into lab/sim/evidence.json." % len(M.tasks), ""]
    return "\n".join(L) + "\n"


# ============================================================================= PART 2 (v2.1)
# Real Fresh-C exam logs (run 1a: 4B arms, run 1b: 30B mixture-of-experts), hardware/bandwidth model of the MoE and
# its "expert-calling" options, an exam-time predictor that replays real token counts, and a ranked list of
# combinations worth a real test.  Everything is estimated on paper from logs that already exist.
FRESHC = {"plain": "1a-plain", "speed": "1a-speed", "intel": "1a-intel", "both": "1a-both", "moe": "1b-moe-speed"}
HID_CATS = ("coding", "code edit")     # run 1a ran an unlogged self-test (tester + blind repairs) on these

# Measured speeds on this laptop (llama-bench, tokens/s): (read, write)
ANCHORS = {"4b_card": (46.0, 8.7), "8b_cpu": (12.4, 4.23), "8b_split20": (16.5, 5.18),
           "moe_cpu": (4.8, 2.8), "moe_ngl8": (11.1, 5.02)}
# Qwen3-30B-A3B Q4_K_M, 17.28 GiB = 18.55 GB. Sizes in GB from the published shape (48 layers, 2048 wide, 128 experts,
# 8 used per token): experts 17.5, attention 0.55, output matrix 0.26 (the token-embedding table is only looked up).
MOE = {"layers": 48, "experts": 128, "k": 8, "exp_gb": 17.5, "att_gb": 0.55, "out_gb": 0.26}
# bwr = RAM bandwidth (8B 4.86 GB x 4.23 tok/s, measured); Bc = effective card speed for MoE parts; a = how much the RAM keeps
# the experts used most; ram = free RAM for the model; serving = real server vs llama-bench (fitted from logs, replaced at run time)
HW0 = {"bwr": 20.6, "Bc": 30.0, "a": 1.2, "ram": 12.0, "vram_cap": 3.1, "serving": 1.44}
HW_RANGES = {"Bc": (20.0, 35.0), "a": (1.0, 1.6), "ram": (10.0, 13.0), "serving": (1.30, 1.58)}
Q_RANGES = {   # (lo, hi, label, what): every one is drawn at random in the uncertainty runs
    "pen_k6": (0.0, 4.0, "guess", "checks lost (points) when 6 instead of 8 experts are called per word"),
    "pen_k4": (3.0, 12.0, "guess", "checks lost (points) when only 4 experts are called per word"),
    "pen_p25": (0.0, 3.0, "paper", "checks lost (points) after removing 25% of experts for our kind of work"),
    "pen_p50": (2.0, 12.0, "guess", "checks lost (points) after removing 50% of experts"),
    "damp": (-0.2, 0.8, "guess", "share of a technique's failure fixes that really shows up as extra checks (can be below 0: the measured 'intel' arm scored 48% < plain 52%, partly a since-fixed bug)"),
    "draft_moe": (1.0, 1.2, "guess", "speed factor of 0.6B drafting on the MoE (dense 8B measured 1.1-1.3)"),
    "read_b": (5.0, 10.0, "guess", "reading speed, attention on the card + experts on the processor"),
    "read_p25": (1.0, 1.4, "guess", "reading speed factor after 25% pruning (fits RAM better)"),
    "read_p50": (1.1, 1.8, "guess", "reading speed factor after 50% pruning"),
    "read_k": (0.5, 0.9, "guess", "exponent: reading speed grows like (8/k)^this when fewer experts are called"),
    "rr8": (0.02, 0.10, "guess", "8B brain: share of failing checks it avoids vs the 4B"),
}
BUNDLES = {   # technique sets from the table above, applied on top of a brain
    "none": (),
    "checks": ("fact_ledger", "typed_steps", "certificate"),
    "checks+learn": ("fact_ledger", "typed_steps", "certificate", "lessons", "prompt_compress"),
}


def load_fresh(suffix):
    """{task id: dict} from bench/freshc{1,2,3}-<suffix>.log (only READS the files; whatever tasks exist)."""
    out = {}
    for n in (1, 2, 3):
        p = BENCH / ("freshc%d-%s.log" % (n, suffix))
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.startswith("TASK "):
                continue
            try:
                t = json.loads(line[5:])
            except ValueError:
                continue
            if "n_checks" not in t:
                continue
            calls = t["calls"] if isinstance(t.get("calls"), list) else []
            kinds = {}
            for w in t.get("strict_why", []):
                kinds[classify(w)] = kinds.get(classify(w), 0) + 1
            out[t["id"]] = {"id": t["id"], "cat": t.get("category", ""), "calls": calls, "seconds": float(t.get("seconds", 0)),
                            "passed": int(t["n_passed"]), "checks": int(t["n_checks"]), "kinds": kinds,
                            "ai_read": int(t.get("ai_read", 0)), "ai_wrote": int(t.get("ai_wrote", 0))}
    return out


def checks_pct(tasks):
    n = sum(t["checks"] for t in tasks)
    return sum(t["passed"] for t in tasks) / n if n else 0.0


# ----------------------------------------------------------------------------- hardware model of the MoE
def moe_write_tps(cfg, H):
    """Writing speed (tokens/s) of the 30B MoE from bytes per word and where each byte lives.
    cfg: place = cpu | layers (as many whole layers on the card as fit; 8 unpruned = the measured set-up) |
    nonexp_card (all attention/shared on the card, experts in RAM; llama.cpp -ot exps=CPU style); k = experts per word;
    prune = share of experts removed."""
    L, kk = MOE["layers"], MOE["k"]
    exp = MOE["exp_gb"] * (1 - cfg["prune"])
    layer_gb = exp / L + MOE["att_gb"] / L
    N = min(L, int(H["vram_cap"] / layer_gb + 1e-9)) if cfg["place"] == "layers" else 0
    nonexp_card = cfg["place"] == "nonexp_card"
    Lc = L - N
    att_cpu = 0.0 if nonexp_card else MOE["att_gb"] * Lc / L
    out_card = N > 0 or nonexp_card
    nonexp_cpu = att_cpu + (0.0 if out_card else MOE["out_gb"])
    expb_cpu = exp * Lc / L                       # expert bytes that live outside the card
    cap = H["ram"] - (0.5 if cfg.get("draft") else 0.0) - nonexp_cpu
    c = min(1.0, max(0.0, cap / expb_cpu)) if expb_cpu > 0 else 1.0
    miss = (1 - c) ** H["a"]                      # share of expert reads that go to the SSD
    per_tok = MOE["exp_gb"] * kk / MOE["experts"]  # GB of experts read per word (8 experts, all layers, unpruned)
    ex_read = per_tok * (Lc / L) * (cfg["k"] / kk)
    card_gb = (MOE["att_gb"] if nonexp_card else MOE["att_gb"] * (L - Lc) / L) + (MOE["out_gb"] if out_card else 0.0) \
        + per_tok * ((L - Lc) / L) * (cfg["k"] / kk)
    t = nonexp_cpu / H["bwr"] + ex_read * (1 - miss) / H["bwr"] + ex_read * miss / H["S"] + card_gb / H["Bc"]
    return 1.0 / t, {"layers_on_card": N, "ssd_miss": miss, "ram_hit": c}


def solve_ssd(H):
    """SSD speed (GB/s, effective paging) that reproduces the measured processor-only writing speed 2.8 tok/s."""
    lo, hi = 0.05, 60.0
    for _ in range(50):
        m_ = math.sqrt(lo * hi)
        if moe_write_tps({"place": "cpu", "k": 8, "prune": 0.0}, dict(H, S=m_))[0] < ANCHORS["moe_cpu"][1]:
            lo = m_
        else:
            hi = m_
    return math.sqrt(lo * hi)


def hw_central():
    H = dict(HW0)
    H["S"] = solve_ssd(H)
    return H


def moe_read_tps(cfg, Q):
    base = {"cpu": ANCHORS["moe_cpu"][0], "layers": ANCHORS["moe_ngl8"][0]}.get(cfg["place"], Q["read_b"])
    pr = 1.0 if cfg["prune"] == 0 else (Q["read_p25"] if cfg["prune"] <= 0.25 else Q["read_p50"])
    return base * pr * (8.0 / cfg["k"]) ** Q["read_k"]


def central_Q():
    return {k: (v[0] + v[1]) / 2 for k, v in Q_RANGES.items()}


def config_speeds(c, H, Q):
    """(read tok/s, write tok/s) for one brain/hardware config."""
    if c["brain"] == "4b":
        return ANCHORS["4b_card"]
    if c["brain"] == "8b":
        return ANCHORS["8b_split20"]
    w, _ = moe_write_tps(c, H)
    if c.get("draft"):
        w *= Q["draft_moe"]
    return moe_read_tps(c, Q), w


# ----------------------------------------------------------------------------- exam-time predictor
class Exam:
    """Real Fresh-C data + a predictor that replays real per-call token counts through predicted speeds."""

    def __init__(self):
        self.arm = {k: load_fresh(v) for k, v in FRESHC.items()}
        self.spd, self.moe = self.arm["speed"], self.arm["moe"]
        self.matched = sorted(i for i in self.moe if i in self.spd)
        self.fit_ids = [i for i in self.spd if not i.startswith("C3")] or list(self.spd)
        self.calibrate(self.fit_ids)
        gen = lambda d, ids: sum(c["gen"] for i in ids for c in d[i]["calls"] if c["kind"] != "tester")
        g4 = gen(self.spd, self.matched)
        self.glf = gen(self.moe, self.matched) / g4 if g4 else 1.0      # the MoE writes more words per task (measured)
        tc = [c for t in self.moe.values() for c in t["calls"] if c["kind"] == "tester"]
        self.tester = (sum(c["read"] for c in tc) / len(tc), sum(c["gen"] for c in tc) / len(tc)) if tc else (450.0, 300.0)

    def calibrate(self, ids):
        """Fit on tasks of the 4B speed arm: serving factor (real server vs llama-bench), unlogged overhead share,
        and the unlogged self-test work of coding tasks (as generated-token equivalents)."""
        rd, wr = ANCHORS["4b_card"]
        T = [self.spd[i] for i in ids]
        bench = sum(c["read"] / rd + c["gen"] / wr for t in T for c in t["calls"])
        self.serving = sum(c["s"] for t in T for c in t["calls"]) / bench if bench else HW0["serving"]
        plain = [t for t in T if t["cat"] not in HID_CATS]
        cs = sum(c["s"] for t in plain for c in t["calls"])
        self.ov = max(0.0, (sum(t["seconds"] for t in plain) - cs) / cs) if cs else 0.0
        self.hid_tok = {}
        for cat in HID_CATS:
            tt = [t for t in T if t["cat"] == cat]
            un = [max(0.0, t["seconds"] - (1 + self.ov) * sum(c["s"] for c in t["calls"])) for t in tt]
            self.hid_tok[cat] = sum(un) / len(un) / self.serving * wr if un else 0.0   # bench-speed token equivalents per task

    def totals(self, tasks):
        R = G = Rn = 0.0
        nh = {c: 0 for c in HID_CATS}
        for t in tasks:
            r = sum(c["read"] for c in t["calls"])
            R += r
            Rn += max(r, t["ai_read"]) if t["calls"] else 0
            G += sum(c["gen"] for c in t["calls"])
            if t["cat"] in nh:
                nh[t["cat"]] += 1
        return {"R": R, "Rn": Rn, "G": G, "nh": nh}

    def seconds(self, tot, rd, wr, serving=None, cache=True, selftest="guard", glf=1.0, extra_factor=1.0):
        """Exam AI seconds. selftest 'blind' = run 1a (unlogged tester + blind repairs on coding); 'guard' = tester only."""
        sv = self.serving if serving is None else serving
        call = sv * ((tot["R"] if cache else tot["Rn"]) / rd + tot["G"] * glf / wr) * (1 + self.ov) * extra_factor
        if selftest == "blind":
            hid = sv * sum(n * self.hid_tok[c] for c, n in tot["nh"].items()) / wr
        else:
            hid = sv * sum(tot["nh"].values()) * (self.tester[0] / rd + self.tester[1] / wr)
        return call + hid

    def moe_effect(self, ids):
        """Relative cut in the failing share of checks, 30B MoE vs 4B speed arm, on the same tasks."""
        sa = sum(self.spd[i]["checks"] - self.spd[i]["passed"] for i in ids) / sum(self.spd[i]["checks"] for i in ids)
        sb = sum(self.moe[i]["checks"] - self.moe[i]["passed"] for i in ids) / sum(self.moe[i]["checks"] for i in ids)
        return 1 - sb / sa if sa > 0 else 0.0

    def moe_effect_ci(self, draws=400, seed=3):
        rng = random.Random(seed)
        v = sorted(self.moe_effect([rng.choice(self.matched) for _ in self.matched]) for _ in range(draws))
        return v[int(0.1 * draws)], self.moe_effect(self.matched), v[int(0.9 * draws)]


def apply_fresh_to_brains(Ex):
    """Put the measured run-1b quality of the 30B MoE into the technique search (the guess stays if too few tasks)."""
    if len(Ex.matched) < 6:
        return "guess (run 1b logs missing or too short)"
    lo, mid_, hi = Ex.moe_effect_ci()
    lo, hi = max(0.0, lo), max(0.02, hi)
    BRAINS["moe30b"]["prevent"] = {k: (lo, hi) for k in KINDS}
    BRAINS["moe30b"]["evidence"] += "; quality MEASURED on %d tasks of run 1b" % len(Ex.matched)
    return "MEASURED on %d matched tasks of run 1b (cut in failing checks %d%% to %d%%, middle %d%%)" % (
        len(Ex.matched), round(100 * lo), round(100 * hi), round(100 * mid_))


# ----------------------------------------------------------------------------- configs + uncertainty
def make_configs():
    cfgs = []
    for b in BUNDLES:
        cfgs.append({"brain": "4b", "bundle": b})
        cfgs.append({"brain": "8b", "bundle": b})
        for place in ("layers", "nonexp_card"):
            for k in (8, 6, 4):
                for prune in (0.0, 0.25, 0.5):
                    for draft in (0, 1):
                        cfgs.append({"brain": "moe", "place": place, "k": k, "prune": prune, "draft": draft, "bundle": b})
    return cfgs


def cfg_name(c):
    if c["brain"] == "4b":
        s = "Qwen3-4B on the card"
    elif c["brain"] == "8b":
        s = "Qwen3-8B (20 layers on card)"
    else:
        place = "layers on card" if c["place"] == "layers" else "attention on card + experts in RAM"
        s = "30B-MoE: %s, %d experts/word, %s, %s" % (place, c["k"], "no pruning" if c["prune"] == 0 else "%d%% experts pruned" % round(100 * c["prune"]),
                                                    "0.6B drafting" if c["draft"] else "no drafting")
    return s + ("" if c["bundle"] == "none" else " + " + c["bundle"])


def draw_params(rng):
    H = {k: draw(v, rng) for k, v in HW_RANGES.items()}
    H.update({"bwr": HW0["bwr"], "vram_cap": HW0["vram_cap"]})
    H["S"] = solve_ssd(H)
    Q = {k: draw(v[:2], rng) for k, v in Q_RANGES.items()}
    return H, Q


def run_configs(M, Ex, cfgs, draws, seed=11):
    """Monte-Carlo: every draw takes random values for every guess, a random re-draw of the exam tasks and of the matched
    tasks (bootstrap), then predicts hours and checks% for every config."""
    rng = random.Random(seed)
    tasks = list(Ex.spd.values())
    out = {i: {"checks": [], "hours": []} for i in range(len(cfgs))}
    ref = {"checks": [], "hours": []}
    keyvals = []
    for _ in range(draws):
        H, Q = draw_params(rng)
        boot = [rng.choice(tasks) for _ in tasks]
        tot = Ex.totals(boot)
        fail4 = 1 - checks_pct(boot)
        kw = {k: sum(t["kinds"].get(k, 0) for t in boot) for k in KINDS}
        ks = sum(kw.values()) or 1
        w = {k: kw[k] / ks for k in KINDS}
        rrm = Ex.moe_effect([rng.choice(Ex.matched) for _ in Ex.matched]) if Ex.matched else 0.2
        glf = Ex.glf * (1 + 0.1 * (rng.random() - 0.5))
        Pold = M.params(rng)
        base_t = M.evaluate("4b", (), Pold)
        tech = {}
        for b, ts in BUNDLES.items():
            if ts:
                r = M.evaluate("4b", ts, Pold)
                tech[b] = (r["fix_k"], r["min_per_task"] / base_t["min_per_task"])
            else:
                tech[b] = ({k: 0.0 for k in KINDS}, 1.0)
        keyvals.append({("hw", "Bc"): H["Bc"], ("hw", "a"): H["a"], ("hw", "ram"): H["ram"], ("hw", "serving"): H["serving"],
                        ("hw", "S"): H["S"], ("q", "rrm"): rrm, ("q", "glf"): glf, **{("q", k): v for k, v in Q.items()}})
        for i, c in enumerate(cfgs):
            rd, wr = config_speeds(c, H, Q)
            fixk, tf = tech[c["bundle"]]
            sec = Ex.seconds(tot, rd, wr, serving=H["serving"], glf=glf if c["brain"] == "moe" else 1.0, extra_factor=tf)
            cut = rrm if c["brain"] == "moe" else (Q["rr8"] if c["brain"] == "8b" else 0.0)
            resid = sum(w[k] * (1 - Q["damp"] * fixk[k]) for k in KINDS)
            ok = 1 - fail4 * (1 - cut) * resid
            if c["brain"] == "moe":
                ok -= ({8: 0.0, 6: Q["pen_k6"], 4: Q["pen_k4"]}[c["k"]] + (0.0 if c["prune"] == 0 else (Q["pen_p25"] if c["prune"] <= 0.25 else Q["pen_p50"]))) / 100.0
            out[i]["checks"].append(max(0.0, min(1.0, ok)))
            out[i]["hours"].append(sec / 3600)
        rd, wr = ANCHORS["4b_card"]
        ref["checks"].append(1 - fail4)
        ref["hours"].append(Ex.seconds(tot, rd, wr, serving=H["serving"]) / 3600)
    return out, ref, keyvals


def qtile(v, p):
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def summarize(cfgs, out, ref):
    rows = []
    for i, c in enumerate(cfgs):
        ch, hr = out[i]["checks"], out[i]["hours"]
        n = len(ch)
        rows.append({"cfg": c, "name": cfg_name(c), "idx": i,
                     "checks": (qtile(ch, .1), qtile(ch, .5), qtile(ch, .9)), "hours": (qtile(hr, .1), qtile(hr, .5), qtile(hr, .9)),
                     "p_both": sum(1 for j in range(n) if ch[j] > ref["checks"][j] and hr[j] < ref["hours"][j]) / n,
                     "p_checks": sum(1 for j in range(n) if ch[j] > ref["checks"][j]) / n})
    return rows


def front2(rows):
    """Configs that no other config beats on BOTH predicted checks (middle) and predicted hours (middle), best checks first."""
    fr = [r for r in rows if not any(o["checks"][1] >= r["checks"][1] and o["hours"][1] <= r["hours"][1] and
                                     (o["checks"][1] > r["checks"][1] or o["hours"][1] < r["hours"][1]) for o in rows)]
    return sorted(fr, key=lambda r: -r["checks"][1])


def label_new(key):
    if key[0] == "hw":
        return {"Bc": "card speed for the parts that sit on the card (GB/s)", "a": "how well RAM keeps the experts you use most (locality)",
                "ram": "free RAM for the model (GB)", "serving": "real-server slow-down vs llama-bench (factor)",
                "S": "SSD speed when experts are paged in (GB/s)"}.get(key[1], key[1])
    if key[0] == "q":
        n = key[1]
        if n in Q_RANGES:
            return "%s [%s]" % (Q_RANGES[n][3], Q_RANGES[n][2])
        return {"rrm": "how much better the 30B is than the 4B on checks [measured on the matched run-1b tasks]",
                "glf": "how many more words the 30B writes than the 4B [measured]"}.get(n, n)
    return None


# ----------------------------------------------------------------------------- validation (also used by --selftest)
def validate(Ex):
    """Checks of the predictor against what was measured. Returns [(name, measured, predicted, error%)]."""
    v = []
    rd, wr = ANCHORS["4b_card"]
    held = [Ex.spd[i] for i in Ex.spd if i.startswith("C3")]
    if held:   # hold-out: calibrated on C1+C2 only
        T = Ex.totals(held)
        v.append(("V1a hold-out C3 (calibrated on C1+C2), 4B: logged AI call time", sum(c["s"] for t in held for c in t["calls"]),
                  Ex.serving * (T["R"] / rd + T["G"] / wr)))
        v.append(("V1b hold-out C3, 4B: whole task time incl. unlogged self-test", sum(t["seconds"] for t in held), Ex.seconds(T, rd, wr, selftest="blind")))
    T = Ex.totals(list(Ex.spd.values()))
    v.append(("V2 run 1a speed arm, all %d tasks, whole exam (measured 1.6 h)" % len(Ex.spd), sum(t["seconds"] for t in Ex.spd.values()),
              Ex.seconds(T, rd, wr, selftest="blind")))
    if Ex.matched:
        H = hw_central()
        cfg = {"brain": "moe", "place": "layers", "k": 8, "prune": 0.0, "draft": 0}
        mr, mw = config_speeds(cfg, H, central_Q())
        tb = [Ex.moe[i] for i in Ex.matched]
        Tb = Ex.totals(tb)
        v.append(("V3a 30B MoE, %d tasks: its own logged calls at modelled MoE speed (AI call time)" % len(tb), sum(c["s"] for t in tb for c in t["calls"]),
                  Ex.serving * (Tb["R"] / mr + Tb["G"] / mw)))
        ta = Ex.totals([Ex.spd[i] for i in Ex.matched])
        v.append(("V3b 30B MoE, %d tasks: predicted from the 4B's token counts, whole task time" % len(tb), sum(t["seconds"] for t in tb),
                  Ex.seconds(ta, mr, mw, glf=Ex.glf, selftest="guard")))
    return [(n, m, p, 100 * (p - m) / m if m else 0.0) for n, m, p in v]


def hw_anchor_table():
    H = hw_central()
    rows = []
    for name, cfg, meas in (("30B MoE, processor only", {"place": "cpu", "k": 8, "prune": 0.0}, ANCHORS["moe_cpu"][1]),
                            ("30B MoE, 8 layers on card", {"place": "layers", "k": 8, "prune": 0.0}, ANCHORS["moe_ngl8"][1])):
        w, info = moe_write_tps(cfg, H)
        rows.append((name, meas, w, 100 * (w / meas - 1), info))
    return H, rows


# ----------------------------------------------------------------------------- report part 2
def report_part2(Ex, rows, front, ref, keyvals, out, brain_note, elapsed, draws, vals):
    L = ["", "# Part 2: real exam data, the 30B mixture-of-experts, and combinations worth a real test", "",
         "Made in %.0f s from log files only (no engine was started); %d uncertainty draws." % (elapsed, draws), "",
         "## Real Fresh-C exam results used (run 1a: 4B arms; run 1b: 30B MoE with the speed features)", "",
         "Score = hidden checks passed / hidden checks (the new metric; no task passed every check, so the old 'strictly right' score is 0%).", "",
         "| arm | tasks | checks passed | AI hours |", "|---|---|---|---|"]
    for k in ("plain", "speed", "intel", "both", "moe"):
        a = Ex.arm[k]
        if a:
            L.append("| %s | %d | %s (%d of %d) | %.1f h |" % (k, len(a), pct(checks_pct(list(a.values()))), sum(t["passed"] for t in a.values()),
                                                              sum(t["checks"] for t in a.values()), sum(t["seconds"] for t in a.values()) / 3600))
    cats = sorted({t["cat"] for t in Ex.spd.values()})
    L += ["", "By category (4B speed vs 30B MoE on the %d tasks both have):" % len(Ex.matched), "",
          "| category | tasks | 4B speed arm | 30B MoE |", "|---|---|---|---|"]
    for c in cats:
        ids = [i for i in Ex.matched if Ex.spd[i]["cat"] == c]
        if ids:
            L.append("| %s | %d | %s | %s |" % (c, len(ids), pct(checks_pct([Ex.spd[i] for i in ids])), pct(checks_pct([Ex.moe[i] for i in ids]))))
    if Ex.matched:
        lo, mid_, hi = Ex.moe_effect_ci()
        L += ["", "- On the %d matched tasks the 30B MoE passes **%s** of checks, the 4B **%s**: it cuts the failing checks by %d%% (10-90%% range %d%% to %d%% when the tasks are re-drawn)." % (
            len(Ex.matched), pct(checks_pct([Ex.moe[i] for i in Ex.matched])), pct(checks_pct([Ex.spd[i] for i in Ex.matched])), round(100 * mid_), round(100 * lo), round(100 * hi)),
              "- Quality of the 30B in the technique search above: %s." % brain_note,
              "- The MoE writes %.2fx as many words as the 4B on the same tasks (measured; the predictor uses it)." % Ex.glf,
              "- Caution: run 1b used the guard-branch self-test (logged tester call, no blind repairs); run 1a did not. Coding AI time is not like for like."]
    H, arows = hw_anchor_table()
    L += ["", "## Hardware model of the 30B MoE (bytes per word, where each byte lives)", "",
          "Per word the brain reads the attention/shared weights (~0.8 GB) plus the 8 experts it calls (~1.1 GB). Each part comes from the card, from RAM (~%.0f GB/s) "
          "or is paged in from the SSD. The share that misses RAM = (1 - share of the experts that fit in ~%.0f GB free RAM)^%.1f. SSD speed is solved from the "
          "measured processor-only run (%.2f GB/s effective paging)." % (H["bwr"], H["ram"], H["a"], H["S"]), "",
          "| calibration anchor | measured | model | error |", "|---|---|---|---|"]
    for name, meas, w, err, info in arows:
        L.append("| %s, writing tok/s | %.2f | %.2f | %+.0f%% |" % (name, meas, w, err))
    L.append("| 4B on card / 8B on processor / 8B 20 layers on card, writing tok/s | 8.7 / 4.23 / 5.18 | used as measured | - |")
    L += ["", "Writing speed of each expert-calling option (tok/s; 10% / middle / 90% over random values of every guessed number):", "",
          "| option | label | writing tok/s | experts paged from SSD | layers on card |", "|---|---|---|---|---|"]
    rng = random.Random(5)
    opts = [("(a) layers on the card (8 = as measured)", "measured at 8", {"place": "layers", "k": 8, "prune": 0.0, "draft": 0}),
            ("(b) attention on card, experts in RAM", "guess", {"place": "nonexp_card", "k": 8, "prune": 0.0, "draft": 0}),
            ("(c) top-k 6", "guess", {"place": "layers", "k": 6, "prune": 0.0, "draft": 0}),
            ("(c) top-k 4", "guess", {"place": "layers", "k": 4, "prune": 0.0, "draft": 0}),
            ("(d) 0.6B drafting", "guess", {"place": "layers", "k": 8, "prune": 0.0, "draft": 1}),
            ("(e) 25% experts pruned", "guess (size is exact)", {"place": "layers", "k": 8, "prune": 0.25, "draft": 0}),
            ("(e) 50% experts pruned", "guess (size is exact)", {"place": "layers", "k": 8, "prune": 0.5, "draft": 0}),
            ("(e)+(c)+(d) 50% pruned, top-k 4, drafting", "guess", {"place": "layers", "k": 4, "prune": 0.5, "draft": 1})]
    samples = {o[0]: [] for o in opts}
    for _ in range(300):
        Hd, Qd = draw_params(rng)
        for o in opts:
            samples[o[0]].append(moe_write_tps(o[2], Hd)[0] * (Qd["draft_moe"] if o[2]["draft"] else 1.0))
    for o in opts:
        w, info = moe_write_tps(o[2], H)
        s = samples[o[0]]
        L.append("| %s | %s | %.1f / %.1f / %.1f | %s | %d |" % (o[0], o[1], qtile(s, .1), w * (central_Q()["draft_moe"] if o[2]["draft"] else 1.0), qtile(s, .9),
                                                                  pct(info["ssd_miss"]), info["layers_on_card"]))
    L += ["", "(f) The saved-reading cache is already part of the speed arm (the logged reads are what was left after cache hits), so it is on in every config below; "
          "the predictor can also switch it off (reads become the full prompt)."]
    L += ["", "## Predictor check (replays the real per-call token counts through predicted speeds)", "",
          "Fitted on the 4B speed arm, tasks C1+C2 only: real server is **%.2fx** slower than llama-bench; unlogged overhead +%.0f%% of AI call time; "
          "unlogged self-test work of coding tasks in run 1a (tester + blind repairs), in bench-speed words per task: %s." % (
              Ex.serving, 100 * Ex.ov, ", ".join("%s %d" % (c, round(x)) for c, x in Ex.hid_tok.items())), "",
          "| check | measured s | predicted s | error |", "|---|---|---|---|"]
    for n, m, p, e in vals:
        L.append("| %s | %.0f | %.0f | %+.0f%% |" % (n, m, p, e))
    L += ["", "V2 is partly circular (the overhead was fitted on C1+C2). V1 (tasks never used for the fit) and V3 (another brain) are real predictions. "
          "V3b also relies on 'the MoE writes %.2fx as many words' (measured)." % Ex.glf]
    ref_c, ref_h = qtile(ref["checks"], .5), qtile(ref["hours"], .5)
    L += ["", "## Combinations worth a real test", "",
          "Ranked by predicted checks passed (middle of the draws), keeping only configs that no other config beats on BOTH checks and hours. "
          "Reference = today's 4B speed arm: predicted **%s checks, %.1f h** (measured 59%%, 1.6 h; the 1.2 h prediction uses the guard-branch self-test, "
          "tester only; the measured 1.6 h had the old blind repairs). 'sure' = share of draws in which the config beats the reference on checks AND hours / on checks alone. "
          "Intervals = 10%% / 90%% of the draws. Techniques named 'checks' / 'checks+learn' are bundles from the technique table; **they are untested guesses** "
          "(the measured intel arm scored below plain), so table A leaves them out." % (pct(ref_c), ref_h), ""]
    dec_all = {}
    tops = {}
    for tag, title, sel in (("A", "A. Set-ups we can test now (speed features only, no new techniques)", [r for r in rows if r["cfg"]["bundle"] == "none"]),
                            ("B", "B. With technique bundles on top (optimistic: technique effects are guessed)", rows)):
        fr = front2(sel)
        top = fr[:10]
        tops[tag] = top
        L += ["### " + title, "",
              "| # | combination | checks passed (10 / mid / 90) | exam hours (10 / mid / 90) | sure: both / checks | single estimate that decides it (measure next) |",
              "|---|---|---|---|---|---|"]
        for n, r in enumerate(top, 1):
            i = r["idx"]
            smp = [{"checks": out[i]["checks"][j], "hours": out[i]["hours"][j]} for j in range(len(out[i]["checks"]))]
            cand = sorted(decisive(keyvals, smp, "hours", top=3) + decisive(keyvals, smp, "checks", top=3), reverse=True)
            if tag == "A":
                for a_, rho, key in cand[:4]:
                    dec_all[key] = max(dec_all.get(key, 0), a_)
            r["decides"] = "%s (%+.2f)" % (label_new(cand[0][2]), cand[0][1]) if cand else "-"
            L.append("| %d | %s | %s / **%s** / %s | %.1f / **%.1f** / %.1f | %s / %s | %s |" % (
                n, r["name"], *map(pct, r["checks"]), *r["hours"], pct(r["p_both"]), pct(r["p_checks"]), r["decides"]))
        L.append("")
    L += ["'Decides' = the uncertain number whose random wobble moves that combination's checks or hours the most (rank correlation in brackets; "
          "+ = a higher value gives higher checks / more hours). Measure that first.", "", "### In plain words (table A)", ""]
    for n, r in enumerate(tops["A"][:5], 1):
        L.append("%d. **%s**: about %s of checks (%s to %s) in about %.1f h (%.1f to %.1f); it beats today's 4B speed arm on both counts in %s of draws. Measure first: %s." % (
            n, r["name"], pct(r["checks"][1]), pct(r["checks"][0]), pct(r["checks"][2]), r["hours"][1], r["hours"][0], r["hours"][2], pct(r["p_both"]), r["decides"].rsplit(" (", 1)[0]))
    L += ["", "### Estimates that matter most across table A (guesses to replace by measurements)", ""]
    for key, a_ in sorted(dec_all.items(), key=lambda kv: -kv[1])[:8]:
        L.append("- %s (influence %.2f)" % (label_new(key), a_))
    top = tops["A"]
    L += ["", "### The 15 highest predicted checks overall, whatever the hours", "", "| combination | checks (mid) | hours (mid) |", "|---|---|---|"]
    for r in sorted(rows, key=lambda r: -r["checks"][1])[:15]:
        L.append("| %s | %s | %.1f |" % (r["name"], pct(r["checks"][1]), r["hours"][1]))
    f4 = 1 - checks_pct(list(Ex.spd.values()))
    L += ["", "### Per category for table A (middle values: the 4B's failing checks per category scaled by the config's overall cut; proportional scaling, so coding stays low unless the overall cut is large)", "",
          "| category | 4B speed arm (measured) | " + " | ".join("#%d" % n for n in range(1, min(5, len(top)) + 1)) + " |", "|---|---|" + "---|" * min(5, len(top))]
    for c in cats:
        fc = 1 - checks_pct([t for t in Ex.spd.values() if t["cat"] == c])
        cells = [pct(max(0.0, 1 - fc * (1 - r["checks"][1]) / f4)) if f4 > 0 else "-" for r in top[:5]]
        L.append("| %s | %s | %s |" % (c, pct(1 - fc), " | ".join(cells)))
    L += ["", "### What these numbers rest on", "",
          "- Measured: 4B and 30B speeds (llama-bench), run 1a/1b checks and AI time, the 30B's extra words, the real-server slow-down, the RAM/SSD paging fit to two anchors.",
          "- Paper: only the 25%-pruning quality range. Experts-per-word quality, 50% pruning, drafting on the MoE and placement (b) speed are **guesses**.",
          "- Checks% of a config = 4B failing checks x (1 - the brain's measured cut) x (1 - damped technique fixes) - point penalties for fewer experts / pruning. "
          "Technique fixes use the labelled ranges of the technique table, so those rows are only as good as those ranges.",
          "- Run 1b has only %d tasks so far, so the MoE gap over the 4B has a wide interval; it feeds every MoE row." % len(Ex.matched),
          "- Hours = real-server factor x (reading + writing time from run 1a's real token counts, MoE words scaled by the measured factor) + overhead + self-test. "
          "Techniques only add their time factor from the technique table. The measured 'intel' arm (9.6 h) and 'both' (20 h) are far above because of the 8B swap, so 8B escalation is not simulated here.", ""]
    return "\n".join(L) + "\n", tops


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=2000)
    ap.add_argument("--draws2", type=int, default=2000, help="uncertainty draws for the Part 2 combinations")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--max-days", type=int, default=10, help="effort cap for the shortlist that gets uncertainty runs")
    ap.add_argument("--quick", action="store_true", help="fewer uncertainty draws (about a third of the time)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.draws, a.draws2 = min(a.draws, 400), min(a.draws2, 150)
    t0 = time.time()
    Ex = Exam()
    brain_note = apply_fresh_to_brains(Ex)       # measured quality of the 30B (run 1b) goes into the technique search
    ev = apply_evidence()                        # evidence.json can still override
    M = Model()
    P = M.params()
    base = M.evaluate("4b", [], P)
    measured = sum(t["strict"] for t in M.tasks) / len(M.tasks)
    if a.selftest:
        assert abs(base["right"] - measured) < 1e-9, (base["right"], measured)
        assert M.fit["4b"]["gen_tok_per_s"] > 0 and M.fit["8b"]["gen_tok_per_s"] > 0
        assert M.evaluate("8b", ["escalate_8b"], P) is None
        assert M.evaluate("4b", ["fact_ledger", "certificate"], P)["false_ok"] < base["false_ok"]
        print("SELFTEST ok (part 1): %d tasks, baseline %.3f = measured; fits %s" % (len(M.tasks), base["right"],
              {k: round(v["gen_tok_per_s"], 2) for k, v in M.fit.items()}))
        # part 2: measured arms reproduce the totals in PROGRESS.md
        tot = {k: checks_pct(list(Ex.arm[k].values())) for k in ("plain", "speed", "intel", "both")}
        for k, want in (("plain", 0.52), ("speed", 0.59), ("intel", 0.48), ("both", 0.55)):
            assert len(Ex.arm[k]) == 36 and abs(tot[k] - want) < 0.01, (k, tot[k], want)
        hrs = sum(t["seconds"] for t in Ex.spd.values()) / 3600
        assert abs(hrs - 1.6) < 0.1, hrs
        # hardware model reproduces the measured MoE speeds within 10%
        Hc, arows = hw_anchor_table()
        for name, meas, w, err, info in arows:
            assert abs(err) < 10, (name, meas, w, err)
        w10 = moe_write_tps({"place": "layers", "k": 8, "prune": 0.0}, Hc)[1]["layers_on_card"]
        assert w10 == 8, w10                      # 8 layers fit the card, 10 do not (measured)
        sp = lambda **kw: moe_write_tps(dict({"place": "layers", "k": 8, "prune": 0.0}, **kw), Hc)[0]
        assert sp(k=4) > sp(k=6) > sp() and sp(prune=0.5) > sp(prune=0.25) >= sp() and sp(place="cpu") < sp()
        # exam-time predictor vs measured
        vals = validate(Ex)
        for n, m_, p_, e in vals:
            print("  %-96s measured %7.0f s  predicted %7.0f s  error %+5.1f%%" % (n, m_, p_, e))
        byname = {n.split()[0]: e for n, m_, p_, e in vals}
        assert abs(byname["V2"]) < 20, byname
        for key in ("V1a", "V1b", "V3a"):
            if key in byname:
                assert abs(byname[key]) < 20, (key, byname[key])
        print("SELFTEST ok (part 2): hardware model within 10%% of measured anchors %s; predictor errors %s" % (
            [round(r[3], 1) for r in arows], {k: round(v, 1) for k, v in byname.items()}))
        if "V3b" in byname and abs(byname["V3b"]) >= 20:
            print("  note: V3b (4B token counts -> MoE time) is off by more than 20%: the MoE writes different words than the 4B.")
        return 0
    print("tasks:", len(M.tasks), "| searching...", flush=True)
    rows = search(M, P)
    print("combinations:", len(rows), "in %.0f s" % (time.time() - t0), flush=True)
    front = pareto(rows)
    short = [r for r in front if r["build_days"] <= a.max_days and r["brain"] != "moe30b"][: a.top - 3]
    short += [r for r in front if r["build_days"] <= a.max_days and r["brain"] == "moe30b"][:3]
    # order: brains we have first (front is sorted by accuracy), then up to 3 moe30b set-ups
    picks, seen = [], set()
    for r in short:
        key = (r["brain"], tuple(r["techs"]))
        if key not in seen:
            seen.add(key)
            picks.append(key)
        if len(picks) >= a.top:
            break
    unc, kv = uncertainty(M, picks, a.draws)
    dec = decisive(kv, unc[0]["samples"]) if unc else []
    OUT.mkdir(exist_ok=True)
    md = report(M, P, rows, None, unc, dec, time.time() - t0, a.draws)
    # ---- part 2
    t1 = time.time()
    print("part 2: %d real tasks (4B) / %d (30B MoE); %d configs x %d draws ..." % (len(Ex.spd), len(Ex.moe), len(make_configs()), a.draws2), flush=True)
    cfgs = make_configs()
    out, ref, keyvals = run_configs(M, Ex, cfgs, a.draws2)
    rows2 = summarize(cfgs, out, ref)
    front2_ = front2(rows2)
    vals = validate(Ex)
    md2, tops = report_part2(Ex, rows2, front2_, ref, keyvals, out, brain_note, time.time() - t1, a.draws2, vals)
    md = md + md2
    (OUT / "latest.md").write_text(md, encoding="utf-8")
    js = {"date": time.strftime("%Y-%m-%d %H:%M"), "fit": M.fit, "baseline": base, "evidence_used": list(ev),
          "shortlist": [{k: v for k, v in u.items() if k != "samples"} for u in unc],
          "decisive": [(label(k), r) for _, r, k in dec],
          "part2": {"moe_quality": brain_note, "serving_factor": Ex.serving,
                    "validation": [{"check": n, "measured_s": m_, "predicted_s": p_, "error_pct": e} for n, m_, p_, e in vals]}}
    for t in tops:
        js["part2"]["combinations_" + t] = [{"name": r["name"], "checks_10_50_90": r["checks"], "hours_10_50_90": r["hours"],
                                              "p_beats_ref_both": r["p_both"], "p_beats_ref_checks": r["p_checks"], "decides": r.get("decides")} for r in tops[t]]
    (OUT / "latest.json").write_text(json.dumps(js, indent=1), encoding="utf-8")
    print(md.split("## Check")[0])
    for t in tops:
        print("PART 2 top combinations, table %s:" % t)
        for n, r in enumerate(tops[t][:5], 1):
            print(" %d. %s | checks %s/%s/%s | hours %.1f/%.1f/%.1f | beats ref both %s" % (n, r["name"], *map(pct, r["checks"]), *r["hours"], pct(r["p_both"])))
    print("DONE in %.0f s -> lab/sim/results/latest.md" % (time.time() - t0))


if __name__ == "__main__":
    sys.exit(main())
