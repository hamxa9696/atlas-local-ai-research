"""Make Kaggle-web versions of the one-line Colab loaders (standard library only).

    python kaggle/colab/kaggle_loaders.py

The experiment scripts are already portable (they write to /kaggle/working on Kaggle, /content/atlas on
Colab). Only the loader's own file path is Colab-specific (/content/...), so each kaggle_loader_<key>.txt
is the same embedded script written to /kaggle/working/<name>.py instead. Checks: one line, decodes to
exactly the matching .py file. No API key is involved: the line is pasted into a Kaggle notebook cell.
"""
import base64
import glob
import hashlib
import os
import re
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    for src in sorted(glob.glob(os.path.join(HERE, "loader_cell*.txt"))):
        line = open(src, encoding="ascii").read()
        m = re.search(r"open\('/content/([^']+\.py)','w'\)", line)
        if not m:
            print("skip (no /content target):", os.path.basename(src))
            continue
        name = m.group(1)
        out = line.replace("'/content/%s'" % name, "'/kaggle/working/%s'" % name)
        assert "/content/" not in out and "\n" not in out
        blob = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", out).group(1)
        code = zlib.decompress(base64.b64decode(blob))
        py = os.path.join(HERE, name.replace(".py", "_colab.py"))
        same = os.path.exists(py) and open(py, "rb").read() == code
        key = os.path.basename(src)[len("loader_cell"):-4].lstrip("_") or "a"
        dst = os.path.join(HERE, "kaggle_loader_%s.txt" % key)
        with open(dst, "w", encoding="ascii", newline="") as f:
            f.write(out)
        print("%-24s -> /kaggle/working/%-26s %6d chars  matches .py: %s  sha256 %s" % (
            os.path.basename(dst), name, len(out), same, hashlib.sha256(out.encode()).hexdigest()[:16]))


if __name__ == "__main__":
    main()
