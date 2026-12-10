"""Build, self-test and check the Colab version of experiment (f2): cheaper previews for skip-neurons.

    python kaggle/colab/build_f2.py              build atlas_f2_preview_colab.py + loader_cell_f2.txt, then check them
    python kaggle/colab/build_f2.py --selftest   kernel self-test with real torch (not installed on the laptop)
    python kaggle/colab/build_f2.py --check      only the local checks (no torch needed)

Kept apart from build_colab.py so that other experiments being added there are not disturbed; it uses
build_colab's builder and check_ef's checkers unchanged. Standard library only.
Local checks: (1) the built file compiles, uses no undefined name, has well-formed %-formats, and the loader is
ONE line that decodes to the .py file byte for byte; (2) the REAL kernel code and self-test of (f2) run on tiny
tensors with check_ef's pure-Python stand-in for torch (logic and shapes; not torch's type rules or the GPU).
"""
import hashlib
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_colab  # noqa: E402

PY, LOADER = "atlas_f2_preview_colab.py", "loader_cell_f2.txt"
F2 = ("f2", "f2_preview.py", "SKIP2_CFG", dict(hours=0.42),
      "f2", PY, LOADER, "(f2) Cheaper previews for skip-neurons (idea C1)",
      """PASS if skipping 30% of knowledge-layer neurons, chosen by the gate-only 2-plane preview or by the 1-bit sign
preview, costs no more KL than the 4-bit file itself (held-out text, against the untouched reference). KILL if neither does.
Compared at 30 / 45 / 50 / 60 / 70% skip, plus the preview of experiment (f) at 50% as an anchor.
Expected about 20 min on a T4; hard stop 25 min. Numbers to read: f2_best, f2_kl_vs_4bit_file, f2_skipped_share,
f2_finds_share, f2_anchors, f2_laptop_line_met (each explained in the results under f2_fields).""")


def check():
    import check_ef
    ok = True
    # (1) check_ef's static checker looks for the (e) and (f) file names in its folder: give it copies of (f2) under those names
    with tempfile.TemporaryDirectory(prefix="atlas_f2_check_") as tmp:
        for py, ld in (("atlas_e_shortlist_colab.py", "loader_cell_e.txt"), ("atlas_f_skip_colab.py", "loader_cell_f.txt")):
            shutil.copyfile(os.path.join(HERE, PY), os.path.join(tmp, py))
            shutil.copyfile(os.path.join(HERE, LOADER), os.path.join(tmp, ld))
        old = check_ef.HERE
        check_ef.HERE = tmp
        try:
            print("static check of (f2) (shown twice, under the two borrowed names):")
            ok = bool(check_ef.static_checks()) and ok
        finally:
            check_ef.HERE = old
    # (2) kernel self-test with the stand-in torch: check_ef runs the experiment registered under key "f"
    saved = build_colab.EXPS
    build_colab.EXPS = [("f",) + F2[1:]]
    try:
        ok = bool(check_ef.standin_f()) and ok
    finally:
        build_colab.EXPS = saved
        for m in [m for m in sys.modules if m == "torch" or m.startswith("torch.")]:
            del sys.modules[m]
    line = open(os.path.join(HERE, LOADER), "rb").read()
    print("loader %s: %d characters, sha256 %s" % (LOADER, len(line), hashlib.sha256(line).hexdigest()))
    print("built file %s: sha256 %s" % (PY, hashlib.sha256(open(os.path.join(HERE, PY), "rb").read()).hexdigest()))
    print("F2 LOCAL CHECKS PASSED" if ok else "F2 LOCAL CHECKS FAILED")
    return ok


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        build_colab.selftest(*F2)
    else:
        if "--check" not in sys.argv:
            build_colab.build_one(*F2)
        sys.exit(0 if check() else 1)
