"""Make a one-line Kaggle loader from a .py file (stdlib only).
Usage: python kaggle/colab/build_oneline.py kaggle/colab/kaggle_factfix.py [out.txt]
Output format: exec(__import__('zlib').decompress(__import__('base64').b64decode('...')).decode())  (source compressed with LF line endings, zlib level 9)
"""
import base64
import sys
import zlib


def build(source_bytes):
    src = source_bytes.replace(b'\r\n', b'\n').replace(b'\r', b'\n')
    b64 = base64.b64encode(zlib.compress(src, 9)).decode('ascii')
    return "exec(__import__('zlib').decompress(__import__('base64').b64decode('%s')).decode())" % b64


def decode(line):
    prefix, suffix = "exec(__import__('zlib').decompress(__import__('base64').b64decode('", "')).decode())"
    line = line.strip()
    assert line.startswith(prefix) and line.endswith(suffix), 'not a oneline loader'
    return zlib.decompress(base64.b64decode(line[len(prefix):-len(suffix)])).decode()


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 2
    src = argv[1]
    out = argv[2] if len(argv) > 2 else (src[:-3] if src.endswith('.py') else src) + '.oneline.txt'
    line = build(open(src, 'rb').read())
    with open(out, 'w', newline='') as f:
        f.write(line)
    print('wrote %s (%d characters)' % (out, len(line)))
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
