"""Local checks for the Colab experiment (g) "short-term memory in the query's subspace". Standard library only: NO torch.

    python kaggle/colab/check_g.py

1. static: the built file compiles, no name is used without being defined (or before it is bound at module level),
   %-formats have the right number of values, the loader is ONE line and decodes to the .py file byte for byte;
2. maths, re-implemented in plain Python on small random matrices:
   - the basis formula (whiten, top eigenvectors, un-whiten) leaves exactly the dropped importances as cost, never loses
     to plain PCA, to random bases or to small changes of itself, and its directions are eigenvectors of Sigma_q Sigma_k;
   - the position turn (RoPE) exactly as the experiment writes it: scores depend on the distance only, the "query in the
     label's frame" gives the same score, whole planes commute with the turn and a free basis does not;
   - the two label variants give the scores they claim (free: rebuild then turn; planes: kept planes only);
   - bytes per context word against design/HARDWARE-DESIGN.md (147,456 today; about 18 KB at r = 256).
This does NOT run the torch code. In Colab the experiment's own self-test runs first thing in the cell (identities on
small tensors, then the whole pipeline on a tiny random model). With torch and transformers installed:
    python kaggle/colab/build_colab.py --selftest g
"""
import ast
import base64
import builtins
import math
import os
import random
import re
import sys
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))


def static_check(py, loader):
    src = open(py, encoding="utf-8").read()
    tree = ast.parse(src, py)
    compile(src, py, "exec")
    bound, loaded = set(dir(builtins)), []
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            (bound.add(n.id) if isinstance(n.ctx, (ast.Store, ast.Del)) else loaded.append((n.id, n.lineno)))
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)):
            bound.add(n.name)
            if not isinstance(n, ast.ClassDef):
                a = n.args
                for x in a.args + a.kwonlyargs + a.posonlyargs + ([a.vararg] if a.vararg else []) + ([a.kwarg] if a.kwarg else []):
                    bound.add(x.arg)
        elif isinstance(n, ast.Lambda):
            for x in n.args.args:
                bound.add(x.arg)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for al in n.names:
                bound.add((al.asname or al.name).split(".")[0])
        elif isinstance(n, ast.ExceptHandler) and n.name:
            bound.add(n.name)
    undefined = sorted({(i, l) for i, l in loaded if i not in bound})
    first = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            first[n.id] = min(first.get(n.id, 10**9), n.lineno)
        elif isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            first[n.name] = min(first.get(n.name, 10**9), n.lineno)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            for al in n.names:
                k = (al.asname or al.name).split(".")[0]
                first[k] = min(first.get(k, 10**9), n.lineno)

    def top_level_names(node):
        for ch in ast.iter_child_nodes(node):
            if isinstance(ch, (ast.FunctionDef, ast.ClassDef, ast.Lambda, ast.AsyncFunctionDef)):
                continue
            if isinstance(ch, ast.Name) and isinstance(ch.ctx, ast.Load):
                yield ch
            yield from top_level_names(ch)

    early = [(nm.id, nm.lineno, first[nm.id]) for nm in top_level_names(tree)
             if nm.id in first and nm.lineno < first[nm.id] and nm.id not in dir(builtins)]
    bad_fmt = []
    for n in ast.walk(tree):
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Mod) and isinstance(n.left, ast.Constant) and isinstance(n.left.value, str):
            specs = re.findall(r"%(?:\(\w+\))?[-+ #0]*\d*(?:\.\d+)?[sdifgxer%]", n.left.value)
            need = sum(1 for s_ in specs if s_ != "%%")
            if "%(" in n.left.value:
                continue
            have = len(n.right.elts) if isinstance(n.right, ast.Tuple) else 1
            if need != have:
                bad_fmt.append((n.lineno, need, have, n.left.value[:50]))
    # calls of the experiment's own functions: the number of positional arguments must fit the definition
    defs = {n.name: n.args for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    dup = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    counts = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.FunctionDef):
            counts[n.name] = counts.get(n.name, 0) + 1
    bad_call = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in defs and counts[n.func.id] == 1:
            a = defs[n.func.id]
            if a.vararg or any(isinstance(x, ast.Starred) for x in n.args) or any(k.arg is None for k in n.keywords):
                continue
            names = [x.arg for x in a.posonlyargs + a.args]
            given = len(n.args)
            kw = {k.arg for k in n.keywords}
            need_min = len(names) - len(a.defaults)
            missing = [x for x in names[given:need_min] if x not in kw]
            unknown = [k for k in kw if k not in names and k not in {x.arg for x in a.kwonlyargs} and not a.kwarg]
            if given > len(names) or missing or unknown:
                bad_call.append((n.lineno, n.func.id, given, missing, unknown))
    line = open(loader, encoding="ascii").read()
    emb = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", line).group(1)
    same = zlib.decompress(base64.b64decode(emb)) == open(py, "rb").read()
    one = "\n" not in line and "\r" not in line
    tgt = re.search(r"open\('(/content/[^']+)','w'\)", line).group(1)
    import hashlib
    print("%s: %d lines, syntax OK | undefined names: %s | used before bound at module level: %s | bad %%-formats: %s | "
          "calls that do not fit their function: %s | loader one line: %s (%d chars, sha256 %s), decodes to the .py byte for byte: %s, writes %s" % (
              os.path.basename(py), src.count("\n"), undefined or "none", early or "none", bad_fmt or "none", bad_call or "none",
              one, len(line), hashlib.sha256(line.encode("ascii")).hexdigest()[:16], same, tgt))
    return not undefined and not early and not bad_fmt and not bad_call and same and one


# ----------------------------------------------------------------------------- plain-Python linear algebra

def matmul(A, B):
    Bt = list(zip(*B))
    return [[sum(x * y for x, y in zip(r, c)) for c in Bt] for r in A]


def tr(A):
    return [list(r) for r in zip(*A)]


def eye(n):
    return [[float(i == j) for j in range(n)] for i in range(n)]


def sub(A, B):
    return [[x - y for x, y in zip(r, s)] for r, s in zip(A, B)]


def trace(A):
    return sum(A[i][i] for i in range(len(A)))


def maxabs(A):
    return max(abs(x) for r in A for x in r)


def jacobi(S, sweeps=80):
    """Eigen-decomposition of a symmetric matrix: (values, largest first; vectors as columns)."""
    n = len(S)
    A = [r[:] for r in S]
    V = eye(n)
    for _ in range(sweeps):
        if sum(A[i][j] ** 2 for i in range(n) for j in range(n) if i != j) < 1e-24:
            break
        for p in range(n):
            for q in range(p + 1, n):
                if abs(A[p][q]) < 1e-300:
                    continue
                th = 0.5 * math.atan2(2 * A[p][q], A[q][q] - A[p][p])
                c, s = math.cos(th), math.sin(th)
                for k in range(n):
                    A[k][p], A[k][q] = c * A[k][p] - s * A[k][q], s * A[k][p] + c * A[k][q]
                for k in range(n):
                    A[p][k], A[q][k] = c * A[p][k] - s * A[q][k], s * A[p][k] + c * A[q][k]
                for k in range(n):
                    V[k][p], V[k][q] = c * V[k][p] - s * V[k][q], s * V[k][p] + c * V[k][q]
    order = sorted(range(n), key=lambda i: -A[i][i])
    return [A[i][i] for i in order], [[V[k][i] for i in order] for k in range(n)]


def cols(A, r):
    return [row[:r] for row in A]


def oblique_basis(S, M):
    """The experiment's formula: enc = S^-1/2 V, dec = S^1/2 V, V = eigenvectors of S^1/2 M S^1/2 (largest first)."""
    lam, U = jacobi(S)
    Sh = matmul([[U[i][k] * math.sqrt(lam[k]) for k in range(len(S))] for i in range(len(S))], tr(U))
    Si = matmul([[U[i][k] / math.sqrt(lam[k]) for k in range(len(S))] for i in range(len(S))], tr(U))
    ev, V = jacobi(matmul(matmul(Sh, M), Sh))
    return matmul(Si, V), matmul(Sh, V), ev


def gram_schmidt(vs):
    out = []
    for v in vs:
        for u in out:
            d = sum(a * b for a, b in zip(u, v))
            v = [a - d * b for a, b in zip(v, u)]
        nrm = math.sqrt(sum(a * a for a in v))
        out.append([a / nrm for a in v])
    return out


def basis_checks(seed, d=8):
    rng = random.Random(seed)
    A = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(d)]
    S = matmul(A, tr(A))
    S = [[S[i][j] / d + (0.05 if i == j else 0.0) for j in range(d)] for i in range(d)]      # covariance of the labels
    Bq = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(d)]
    M = matmul(Bq, tr(Bq))
    M = [[M[i][j] + (0.01 if i == j else 0.0) for j in range(d)] for i in range(d)]          # second moment of the queries
    enc, dec, ev = oblique_basis(S, M)
    I = eye(d)
    assert maxabs(sub(matmul(tr(enc), dec), I)) < 1e-8 and maxabs(sub(matmul(dec, tr(enc)), I)) < 1e-8, "full rank must rebuild exactly"

    def cost(P):          # E[(q^T (k - P k))^2] for independent q, k  =  trace(M (I - P) S (I - P)^T)
        R = sub(I, P)
        return trace(matmul(matmul(M, R), matmul(S, tr(R))))

    MS = matmul(M, S)
    for i in range(d):    # "top eigenvectors of Sigma_q Sigma_k" (design/HARDWARE-DESIGN.md)
        col = [[enc[k][i]] for k in range(d)]
        lhs = matmul(MS, col)
        assert max(abs(lhs[k][0] - ev[i] * col[k][0]) for k in range(d)) < 1e-7 * (1 + ev[0]), "directions must be eigenvectors of Sigma_q Sigma_k"
    lamS, US = jacobi(S)
    worst = 0.0
    for r in range(1, d):
        P = matmul(cols(dec, r), tr(cols(enc, r)))
        c = cost(P)
        assert abs(c - sum(ev[r:])) < 1e-8 * (1 + sum(ev)), "cost left must equal the dropped importance"
        assert maxabs(sub(matmul(P, P), P)) < 1e-8, "must be a projection"
        Up = cols(US, r)
        c_pca = cost(matmul(Up, tr(Up)))
        assert c <= c_pca + 1e-9, "must not lose to plain PCA"
        worst = max(worst, c_pca / max(c, 1e-300))
        for _ in range(20):
            Q = tr(gram_schmidt([[rng.gauss(0, 1) for _ in range(d)] for _ in range(r)]))
            assert c <= cost(matmul(Q, tr(Q))) + 1e-9, "must not lose to a random basis"
            E = [[rng.gauss(0, 1) * 1e-3 for _ in range(r)] for _ in range(d)]
            D2 = [[cols(dec, r)[i][j] + E[i][j] for j in range(r)] for i in range(d)]
            assert c <= cost(matmul(D2, tr(cols(enc, r)))) + 1e-12, "must not lose to a small change of itself"
        W = matmul(matmul(tr(cols(enc, r)), S), cols(enc, r))
        assert maxabs(sub(W, eye(r))) < 1e-8, "kept numbers must be whitened"
    return worst


def turn_half(x):
    h = len(x) // 2
    return [-v for v in x[h:]] + x[:h]


def rotate(x, pos, inv):
    ang = [pos * f for f in inv] * 2
    t = turn_half(x)
    return [a * math.cos(g) + b * math.sin(g) for a, b, g in zip(x, t, ang)]


def unrotate(x, pos, inv):
    ang = [pos * f for f in inv] * 2
    t = turn_half(x)
    return [a * math.cos(g) - b * math.sin(g) for a, b, g in zip(x, t, ang)]


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def rope_checks(seed, hd=8):
    rng = random.Random(seed)
    half = hd // 2
    inv = [1.0 / (10000.0 ** (2.0 * m / hd)) for m in range(half)]
    q = [rng.gauss(0, 1) for _ in range(hd)]
    k = [rng.gauss(0, 1) for _ in range(hd)]
    s = dot(rotate(q, 9, inv), rotate(k, 4, inv))
    assert abs(s - dot(rotate(q, 30, inv), rotate(k, 25, inv))) < 1e-9, "scores must depend on the distance only"
    assert abs(s - dot(unrotate(rotate(q, 9, inv), 4, inv), k)) < 1e-9, "the query in the label's frame must give the same score"
    assert max(abs(a - b) for a, b in zip(unrotate(rotate(q, 7, inv), 7, inv), q)) < 1e-12, "turn back must undo the turn"
    # the library's convention: plane m = coordinates (m, m + half), angle = position * inv[m]
    for m in range(half):
        e = [0.0] * hd
        e[m] = 1.0
        r_ = rotate(e, 3, inv)
        assert abs(r_[m] - math.cos(3 * inv[m])) < 1e-12 and abs(r_[m + half] - math.sin(3 * inv[m])) < 1e-12 and \
            all(abs(r_[j]) < 1e-12 for j in range(hd) if j not in (m, m + half)), "plane layout"
    keep = [1.0, 0.0, 1.0, 0.0][:half] * 2            # whole planes 0 and 2
    a = rotate([x * w for x, w in zip(k, keep)], 5, inv)
    b = [x * w for x, w in zip(rotate(k, 5, inv), keep)]
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-12, "whole planes must commute with the turn"
    # "planes" variant: the score needs the kept coordinates of the turned query and label only
    s_planes = dot(rotate(q, 9, inv), b)
    s_kept = sum(rotate(q, 9, inv)[j] * rotate(k, 5, inv)[j] for j in range(hd) if keep[j])
    assert abs(s_planes - s_kept) < 1e-12, "planes: kept coordinates must be enough"
    # a free basis (a random 2-dimensional subspace) does not commute: projecting then turning is not turning then projecting
    Bv = gram_schmidt([[rng.gauss(0, 1) for _ in range(hd)] for _ in range(2)])

    def proj(x):
        return [sum(dot(u, x) * u[j] for u in Bv) for j in range(hd)]

    gap = max(abs(x - y) for x, y in zip(rotate(proj(k), 5, inv), proj(rotate(k, 5, inv))))
    assert gap > 1e-3, "a free basis must NOT commute with the turn"
    # "free" variant: rebuild the label first, then turn it; the score is the query-in-frame times the rebuilt label
    s_free = dot(rotate(q, 9, inv), rotate(proj(k), 5, inv))
    assert abs(s_free - dot(unrotate(rotate(q, 9, inv), 5, inv), proj(k))) < 1e-9, "free: score must equal (query in the label's frame) . (rebuilt label)"
    return gap


def layout_checks():
    # head order: query head h uses memory head h // n; our reshape (G, n) must agree with the library's repeat of k and v
    H, G = 32, 8
    n = H // G
    flat = list(range(H))
    grouped = [flat[g * n:(g + 1) * n] for g in range(G)]          # row-major reshape of the head axis
    assert all(h // n == g for g in range(G) for h in grouped[g]), "head grouping"
    # W_o: the input column of (head h, number e) is h * hd + e; the block of memory head g is one contiguous slice
    hd = 128
    assert [h * hd for h in grouped[3]] == list(range(3 * n * hd, 4 * n * hd, hd)), "W_o columns"

    def ctx_bytes(layers, full, r_k, r_v, bits):
        def one(r):
            return full * 2.0 if r is None else r * (bits or 16) / 8.0 + 2.0
        return layers * (one(r_k) + one(r_v))

    assert ctx_bytes(36, 1024, None, None, 8) == 147456, "today's bytes per context word (design/hwsim.py: 147,456)"
    b256 = ctx_bytes(36, 1024, 256, 256, 8)
    assert b256 == 18576 and abs(b256 / (147456 * 256 / 1024 * 8 / 16) - 1) < 0.01, "r = 256: 147 KB x (r/1024) x (8/16) = 18 KB, plus scales"
    assert abs(2118 * b256 / 1e6 - 39) < 1 and abs(20480 * b256 / 1e9 - 0.4) < 0.03, "312 MB -> 39 MB and 3 GB -> 0.4 GB (design)"
    return b256


if __name__ == "__main__":
    ok = True
    try:
        ok = static_check(os.path.join(HERE, "atlas_g_subspace_colab.py"), os.path.join(HERE, "loader_cell_g.txt")) and ok
    except Exception as e:
        print("static check FAILED:", repr(e))
        ok = False
    try:
        worst = max(basis_checks(s) for s in range(6))
        print("basis: 6 random cases x ranks 1..7: cost left = dropped importance; never worse than PCA (PCA up to %.1fx worse), "
              "random bases or small changes; directions are eigenvectors of Sigma_q Sigma_k; numbers whitened: OK" % worst)
        gap = min(rope_checks(s) for s in range(6))
        print("position turn: distance-only scores, query-in-label-frame identity, whole planes commute, free basis does not "
              "(smallest gap %.3f), both label variants give the claimed scores: OK" % gap)
        print("layout and bytes: head grouping, W_o blocks, 147,456 bytes today, %d bytes at r = 256 (39 MB saved reading, 0.4 GB engine memory): OK" % layout_checks())
    except Exception as e:
        import traceback
        traceback.print_exc()
        ok = False
    print("ALL LOCAL CHECKS PASSED" if ok else "SOME LOCAL CHECKS FAILED")
    sys.exit(0 if ok else 1)
