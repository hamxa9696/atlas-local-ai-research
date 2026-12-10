"""Build the four Kaggle notebooks from kaggle/common + kaggle/experiments (standard library only).

    python kaggle/build.py                      # placeholder username, syntax check
    python kaggle/build.py --user KAGGLE_NAME   # ready for: kaggle kernels push -p kaggle/notebooks/<slug>

Each notebook = title (markdown) + setup cell + shared code cell + the experiment's cells.
Kernels are always PRIVATE. Notebooks b, c, d attach notebook a's output to re-use its generated data.
"""
import argparse
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
EXPERIMENTS = [  # (slug, source file, attach notebook a's output?)
    ("atlas-a-pulse", "a_pulse.py", False),
    ("atlas-b-planes", "b_planes.py", True),
    ("atlas-c-noisefloor", "c_noisefloor.py", True),
    ("atlas-d-lora", "d_lora.py", True),
]

SETUP = '''# Setup: show the machine; install packages only if the image lacks Qwen3 support (official PyPI only)
import subprocess, sys
subprocess.run(["nvidia-smi"], check=False)
try:
    from transformers import Qwen3ForCausalLM  # noqa: F401
except Exception:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51", "accelerate"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "safetensors", "huggingface_hub"], check=False)'''


def split_cells(src):
    cells, kind, buf = [], None, []

    def flush():
        text = "\n".join(buf).strip("\n")
        if kind and text.strip():
            if kind == "markdown":
                text = "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.split("\n"))
            cells.append((kind, text))

    for line in src.split("\n"):
        if line.startswith("# %%"):
            flush()
            kind, buf = ("markdown" if "[markdown]" in line else "code"), []
        else:
            buf.append(line)
    flush()
    return cells


def cell(kind, text):
    c = {"cell_type": kind, "metadata": {}, "source": text.splitlines(keepends=True)}
    if kind == "code":
        c.update({"execution_count": None, "outputs": []})
    return c


def build(user):
    common = open(os.path.join(HERE, "common", "atlas_kaggle.py"), encoding="utf-8").read()
    made = []
    for slug, fname, attach in EXPERIMENTS:
        src = open(os.path.join(HERE, "experiments", fname), encoding="utf-8").read()
        parts = split_cells(src)
        cells = [cell(*parts[0]), cell("code", SETUP), cell("code", "# Shared Atlas code (kaggle/common/atlas_kaggle.py)\n" + common)]
        cells += [cell(k, t) for k, t in parts[1:]]
        for k, t in [("code", SETUP), ("code", common)] + parts:  # syntax check of every code cell
            if k == "code":
                compile(t, "%s:cell" % slug, "exec")
        nb = {"cells": cells, "nbformat": 4, "nbformat_minor": 5,
              "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                           "language_info": {"name": "python"}}}
        out = os.path.join(HERE, "notebooks", slug)
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, slug + ".ipynb"), "w", encoding="utf-8") as f:
            json.dump(nb, f, indent=1)
        meta = {"id": "%s/%s" % (user, slug), "title": slug, "code_file": slug + ".ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
                "enable_internet": True, "dataset_sources": [], "competition_sources": [], "model_sources": [],
                "kernel_sources": ["%s/atlas-a-pulse" % user] if attach else []}
        with open(os.path.join(out, "kernel-metadata.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)
        made.append((slug, len(cells)))
    return made


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default="YOUR_KAGGLE_USERNAME")
    a = ap.parse_args()
    for slug, n in build(a.user):
        print("built %-20s %2d cells  (syntax OK)" % (slug, n))
