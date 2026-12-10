"""Build the single-file Colab versions of experiments (a), (c), (b), (e), (f), (g) and their one-line loaders.

    python kaggle/colab/build_colab.py          # all
    python kaggle/colab/build_colab.py e f      # only the named ones (leaves the other files untouched)
    python kaggle/colab/build_colab.py --selftest e f g # kernel self-tests of (e), (f), (g) on this CPU (needs torch;
                                                        # (g) also needs transformers: it builds a tiny random model)

For each experiment writes kaggle/colab/<file>.py (self-contained, runs top to bottom in one Colab cell)
and a loader .txt (ONE line: decode -> /content/<name>.py -> exec), then checks that the loader decodes
back to exactly the .py file. Standard library only.
"""
import base64
import os
import re
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from build import split_cells  # noqa: E402

# Free Colab: T4 15 GB, ~12.7 GB RAM, session may die after 2-4 h -> core numbers first, results after every stage.
EXPS = [
    # (key, experiment file, config variable, config, ATLAS_EXP ("" = results.json), output .py, loader .txt, title, pass line)
    ("a", "a_pulse.py", "PULSE_CFG",
     dict(hours=3.0, n_train=600, n_eval=32, max_new=256, eval_new=200, k_list=[2, 4, 6], epochs=4),
     "", "atlas_a_pulse_colab.py", "loader_cell.txt", "(a) Pulse decoding",
     "PASS if pulse >= 1.15x the control's laptop words/s AND +5 acceptance points at k=4; KILL if < 1.05x."),
    ("c", "c_noisefloor.py", "NOISE_CFG",
     dict(hours=2.5, n_train_extra=136, code_chunks=60),
     "noisefloor", "atlas_c_noisefloor_colab.py", "loader_cell_c.txt", "(c) Noise-floor acceptance",
     "PASS if the certified delta adds >= 3 acceptance points (held-out) with faithfulness loss <= 0.1 pt; KILL if < 1 point."),
    ("b", "b_planes.py", "PLANES_CFG",
     dict(hours=3.0, budgets=[2.5, 3.0, 3.5], uniform=[3.0, 4.0], no_skip_budgets=[3.0], code_eval=10, text_eval=10),
     "planes", "atlas_b_planes_colab.py", "loader_cell_b.txt", "(b) Water-filling planes",
     "PASS if realized saving >= 0.7 bit/weight near 3 bits; KILL if < 0.3."),
    # New compression ideas from design/HARDWARE-DESIGN.md section (c). Results also carry flat numbers for
    # design/hwsim.py (keys c2_* / c1_*, each explained in the results under "hwsim_fields").
    ("e", "e_shortlist.py", "SHORTLIST_CFG", dict(hours=0.5),
     "shortlist", "atlas_e_shortlist_colab.py", "loader_cell_e.txt", "(e) Certified short-list for the word chooser (idea C2)",
     """PASS if at most 5% of the 151,936 output rows must be fetched at r = 256 (mean over held-out words, 8-bit preview,
best basis; the chosen word is provably identical). KILL if more than 30% of the rows survive the bound at r = 256.
Expected 3-5 min when experiment (a) left /content/atlas/pulse_states.pt (no model run), else about 10 min; hard stop 30 min.
Numbers for design/hwsim.py (writing only): c2_survive_frac, c2_head_bytes_factor, c2_head_maths_factor,
c2_bytes_per_word_factor, c2_write_speed_factor, c2_top1_agree, c2_kl (each explained in the results under hwsim_fields)."""),
    ("f", "f_skip.py", "SKIP_CFG", dict(hours=0.75),
     "skip", "atlas_f_skip_colab.py", "loader_cell_f.txt", "(f) Preview-then-skip neurons in the knowledge layers (idea C1)",
     """PASS if skipping 30% of knowledge-layer neurons, chosen by the 2-bit-plane preview, costs no more KL than the 4-bit
file itself (held-out text, against the untouched reference). KILL if even oracle skipping at 30% costs more KL than
the 4-bit file. Expected 15-25 min on a T4; hard stop 45 min.
Numbers for design/hwsim.py (writing AND reading): c1_skip_rate, c1_time_factor_write, c1_time_factor_read, c1_kl,
c1_kl_vs_4bit_file, c1_top1_agree, c1_oracle_skip_rate, c1_lossless_floor_share (each explained in the results under hwsim_fields)."""),
    ("g", "g_subspace.py", "SUBSPACE_CFG", dict(hours=0.5),
     "g", "atlas_g_subspace_colab.py", "loader_cell_g.txt", "(g) Short-term memory in the query's subspace (idea C3)",
     """PASS if short-term memory kept as r = 256 numbers per layer in 8 bits (labels AND contents; 18 KB per context word
instead of 147 KB) costs at most one tenth of the 4-bit file's own KL (held-out texts, against the untouched reference), with
the free query-aware basis or with whole rotation planes. KILL if r = 256 costs more than one tenth of the 4-bit file's own KL
in both variants. Expected 15-20 min on a T4 (a fresh runtime adds the 8B download and ~5 min of text writing); hard stop 30 min after setup. Results in /content/atlas/g_results.json, log in g_run.log.
Numbers for design/hwsim.py (short-term memory, saved readings): c3_rank, c3_bytes_per_ctx_word, c3_kv_bytes_factor,
c3_planes_rank, c3_attn_maths_factor, c3_kl, c3_kl_vs_4bit_file, c3_top1_agree, c3_kv8_kl_vs_4bit_file (each explained in the
results under hwsim_fields)."""),
]

HEADER = '''"""Atlas experiment %(title)s, Google Colab single-file version (built by kaggle/colab/build_colab.py).

Run in ONE Colab cell on a T4 GPU runtime. Downloads only official Qwen/Qwen3-8B and Qwen/Qwen3-0.6B
from Hugging Face (re-uses the Colab HF cache); installs (only if missing) official PyPI packages.
Progress lines start with "ATLAS:"; full results after every stage are printed on one line starting
with "ATLAS_RESULTS " and saved to /content/atlas/%(results)s. Re-uses text generated by experiment (a)
from /content/atlas/atlas_data.pt when present.
%(passline)s
"""
import subprocess, sys
print("ATLAS: setup %(title)s", flush=True)
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv"], check=False)
try:
    from transformers import Qwen3ForCausalLM  # noqa: F401
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51", "accelerate"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "safetensors", "huggingface_hub"], check=False)
try:   # free GPU memory left over from an earlier experiment in the same runtime
    import gc, torch
    for _n in ("big", "sc", "pul", "ctl", "raw", "stu", "teacher", "s4", "train", "evals", "data", "st", "S", "Q", "R"):
        globals().pop(_n, None)
    gc.collect()
    torch.cuda.empty_cache()
except Exception:
    pass
'''


def build_one(key, fname, cfg_var, cfg, exp, out_py, loader_txt, title, passline):
    common = open(os.path.join(ROOT, "common", "atlas_kaggle.py"), encoding="utf-8").read()
    src_exp = open(os.path.join(ROOT, "experiments", fname), encoding="utf-8").read()
    code_cells = [t for k, t in split_cells(src_exp) if k == "code"]
    results = (exp + "_results.json") if exp else "results.json"
    head = HEADER % {"title": title, "results": results, "passline": passline}
    pre = "ATLAS_EXP = %r\n%s = %r\n" % (exp, cfg_var, cfg)
    body = [head, pre, "# ===== shared code (kaggle/common/atlas_kaggle.py) =====", common,
            "# ===== experiment (kaggle/experiments/%s) =====" % fname] + code_cells
    src = "\n\n".join(body).rstrip() + "\n"
    compile(src, out_py, "exec")
    py = os.path.join(HERE, out_py)
    with open(py, "w", encoding="utf-8", newline="\n") as f:
        f.write(src)

    target = "/content/%s" % out_py.replace("_colab", "")
    blob = base64.b64encode(zlib.compress(src.encode("utf-8"), 9)).decode("ascii")
    line = ("import zlib,base64;open('%s','w').write(zlib.decompress(base64.b64decode('%s')).decode('utf-8'));"
            "exec(compile(open('%s').read(),'%s','exec'))" % (target, blob, target, target))
    assert "\n" not in line and "\r" not in line
    with open(os.path.join(HERE, loader_txt), "w", encoding="ascii", newline="") as f:
        f.write(line)

    back = open(os.path.join(HERE, loader_txt), encoding="ascii").read()
    assert "\n" not in back
    emb = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", back).group(1)
    assert zlib.decompress(base64.b64decode(emb)) == open(py, "rb").read(), "loader does not decode to the .py file"
    print("(%s) %-30s %4d lines | %-18s ONE line, %5d chars, round-trip identical -> runs as %s" % (
        key, out_py, src.count("\n"), loader_txt, len(back), target))


SELFTEST_TAIL = '''

print("SELFTEST", RESULTS.get("selftest") or [v for k, v in sorted(globals().items()) if k.endswith("_selftest") and callable(v)][0]())
'''


def selftest(key, fname, cfg_var, cfg, exp, *_):
    """Run an experiment's kernel self-test on THIS machine's CPU: tiny random tensors, no model, no GPU.
    Needs torch (not installed on the laptop today; in Colab the same self-test runs first thing in the cell)."""
    import tempfile
    try:
        import torch  # noqa: F401
    except Exception as e:
        print("(%s) self-test NOT run here: torch is not installed (%s)" % (key, e))
        return False
    common = open(os.path.join(ROOT, "common", "atlas_kaggle.py"), encoding="utf-8").read()
    cells = [t for k, t in split_cells(open(os.path.join(ROOT, "experiments", fname), encoding="utf-8").read()) if k == "code"]
    if "selftest" not in cells[0]:
        print("(%s) has no kernel self-test" % key)
        return False
    nl = chr(10)
    src = "ATLAS_EXP = %r%s%s = %r%s" % (exp, nl, cfg_var, cfg, nl) + common + nl + nl + cells[0] + SELFTEST_TAIL
    old = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="atlas_selftest_") as tmp:   # the shared code writes its log to ./atlas_out
        os.chdir(tmp)
        try:
            exec(compile(src, "selftest_" + key, "exec"), {"__name__": "atlas_selftest"})
        finally:
            os.chdir(old)
    return True


if __name__ == "__main__":
    args = sys.argv[1:]
    want = {a for a in args if a != "--selftest"}
    unknown = want - {e[0] for e in EXPS}
    if unknown:
        raise SystemExit("unknown experiment key(s): %s (known: %s)" % (sorted(unknown), [e[0] for e in EXPS]))
    for e in EXPS:
        if not want or e[0] in want:
            if "--selftest" in args:
                selftest(*e)
            else:
                build_one(*e)
