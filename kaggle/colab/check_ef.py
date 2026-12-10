"""Local checks for the Colab experiments (e) short-list and (f) skip. Standard library only: NO torch needed.

    python kaggle/colab/check_ef.py

1. static: both built files compile, no name is used without being defined, %-formats have the right number of
   values, each loader is ONE line and decodes to its .py file byte for byte;
2. maths: the formulas re-implemented in plain Python on tiny random matrices (the short-list bound is never
   violated and never loses the winner, with whitening, 8-bit rounding and nested preview sizes; preview planes,
   drop rule, lossless floor, and the cost laws against the numbers in design/HARDWARE-DESIGN.md);
3. kernels: the REAL kernel code and self-test of (e) and of (f) (including the shared Int8Linear class and a tiny
   knowledge layer) executed with small pure-Python stand-ins for torch. This proves the logic and the shapes, NOT
   torch's own type rules, GPU behaviour or the full-model part. With real torch installed, use instead:
       python kaggle/colab/build_colab.py --selftest e f
In Colab the same self-tests run first thing in the cell, before any model is loaded.
"""
import os
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))


def static_checks():
    import ast, base64, builtins, re, sys, zlib

    def check(py, loader):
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
        # module-level order: a name used at module level (outside def/class bodies) before its first binding line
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
        early = []
        def top_level_names(node):
            for ch in ast.iter_child_nodes(node):
                if isinstance(ch, (ast.FunctionDef, ast.ClassDef, ast.Lambda, ast.AsyncFunctionDef)):
                    continue
                if isinstance(ch, ast.Name) and isinstance(ch.ctx, ast.Load):
                    yield ch
                yield from top_level_names(ch)
        for nm in top_level_names(tree):
            if nm.id in first and nm.lineno < first[nm.id] and nm.id not in dir(builtins):
                early.append((nm.id, nm.lineno, first[nm.id]))
        # %-format: literal string % tuple with the wrong number of values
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
        line = open(loader, encoding="ascii").read()
        emb = re.search(r"b64decode\('([A-Za-z0-9+/=]+)'\)", line).group(1)
        same = zlib.decompress(base64.b64decode(emb)) == open(py, "rb").read()
        one = "\n" not in line and "\r" not in line
        tgt = re.search(r"open\('(/content/[^']+)','w'\)", line).group(1)
        print("%s: %d lines, syntax OK | undefined names: %s | used before bound at module level: %s | bad %%-formats: %s | loader one line: %s (%d chars), decodes to the .py byte for byte: %s, writes %s" % (
            os.path.basename(py), src.count("\n"), undefined or "none", early or "none", bad_fmt or "none", one, len(line), same, tgt))
        return not undefined and not bad_fmt and same and one
    return all([check(os.path.join(HERE, "atlas_e_shortlist_colab.py"), os.path.join(HERE, "loader_cell_e.txt")),
                check(os.path.join(HERE, "atlas_f_skip_colab.py"), os.path.join(HERE, "loader_cell_f.txt"))])


def math_checks():
    import math, random

    def matmul(A, B):
        Bt = list(zip(*B))
        return [[sum(x * y for x, y in zip(r, c)) for c in Bt] for r in A]
    def T(A): return [list(r) for r in zip(*A)]
    def norm(v): return math.sqrt(sum(x * x for x in v))

    def jacobi(S, sweeps=60):
        """eigen-decomposition of a symmetric matrix: returns (values desc, vectors as columns)."""
        n = len(S); A = [r[:] for r in S]; V = [[float(i == j) for j in range(n)] for i in range(n)]
        for _ in range(sweeps):
            off = sum(A[i][j] ** 2 for i in range(n) for j in range(n) if i != j)
            if off < 1e-22: break
            for p in range(n):
                for q in range(p + 1, n):
                    if abs(A[p][q]) < 1e-300: continue
                    th = 0.5 * math.atan2(2 * A[p][q], A[q][q] - A[p][p]); c, s = math.cos(th), math.sin(th)
                    for k in range(n):
                        A[k][p], A[k][q] = c * A[k][p] - s * A[k][q], s * A[k][p] + c * A[k][q]
                    for k in range(n):
                        A[p][k], A[q][k] = c * A[p][k] - s * A[q][k], s * A[p][k] + c * A[q][k]
                    for k in range(n):
                        V[k][p], V[k][q] = c * V[k][p] - s * V[k][q], s * V[k][p] + c * V[k][q]
        order = sorted(range(n), key=lambda i: -A[i][i])
        return [A[i][i] for i in order], [[V[k][i] for i in order] for k in range(n)]

    def run(seed, n=60, d=10, N=25, R=8, ridge=1e-3, slack=2e-3):
        rng = random.Random(seed)
        W = [[rng.gauss(0, 1) * (2.0 - 1.8 * k / (d - 1)) for k in range(d)] for _ in range(n)]
        H = [[rng.gauss(0, 1) * (3.0 - 2.7 * k / (d - 1)) + 1.0 for k in range(d)] for _ in range(N)]
        S = matmul(H, T(W))                                    # real scores [N][n]
        GW = matmul(T(W), W); SH = [[x / N for x in r] for r in matmul(T(H), H)]
        lam, U = jacobi(SH)
        D = [l + ridge * sum(lam) / d for l in lam]
        A = [[U[i][k] * math.sqrt(D[k]) for k in range(d)] for i in range(d)]      # w' = w A
        Tt = [[U[i][k] / math.sqrt(D[k]) for k in range(d)] for i in range(d)]     # h' = h Tt
        variants = {"wsvd": (None, None, jacobi(GW)[1]), "hpca": (None, None, U),
                    "white": (A, Tt, jacobi(matmul(T(A), matmul(GW, A)))[1])}
        worst_gap, stats = 1e9, {}
        for name, (A_, Tt_, Qf) in variants.items():
            Q = [row[:R] for row in Qf]                         # [d][R]
            Wp = W if A_ is None else matmul(W, A_)
            Hp = H if Tt_ is None else matmul(H, Tt_)
            if A_ is not None:
                S2 = matmul(Hp, T(Wp))
                assert max(abs(S2[i][j] - S[i][j]) for i in range(N) for j in range(n)) < 1e-8, "transform changed scores"
            C = matmul(Wp, Q)                                   # [n][R]
            rhoR = [norm([w - x for w, x in zip(Wp[i], matmul([C[i]], T(Q))[0])]) for i in range(n)]
            a = matmul(Hp, Q)                                   # [N][R]
            hresR = [norm([h - x for h, x in zip(Hp[j], matmul([a[j]], T(Q))[0])]) for j in range(N)]
            for r in (2, 4, R):
                for bits in (0, 8):
                    if bits:
                        t = [max(1e-12, math.sqrt(sum(C[i][k] ** 2 for i in range(n)) / n)) for k in range(r)]
                        cq, eps = [], []
                        for i in range(n):
                            z = [C[i][k] / t[k] for k in range(r)]
                            s = max(1e-12, max(abs(x) for x in z)) / 127
                            row = [max(-127, min(127, round(z[k] / s))) * s * t[k] for k in range(r)]
                            cq.append(row); eps.append(norm([C[i][k] - row[k] for k in range(r)]))
                    else:
                        cq, eps = [C[i][:r] for i in range(n)], [0.0] * n
                    rho = [math.sqrt(rhoR[i] ** 2 + sum(x * x for x in C[i][r:])) for i in range(n)]
                    surv_tot = 0
                    for j in range(N):
                        ar = a[j][:r]; an = norm(ar)
                        hperp = math.sqrt(hresR[j] ** 2 + sum(x * x for x in a[j][r:]))
                        P = [sum(x * y for x, y in zip(cq[i], ar)) for i in range(n)]
                        Ub = [P[i] + hperp * rho[i] + an * eps[i] + slack for i in range(n)]
                        smax = max(S[j]); top = S[j].index(smax)
                        assert all(S[j][i] <= Ub[i] for i in range(n)), ("bound violated", name, r, bits)
                        assert Ub[top] >= smax, ("winner lost", name, r, bits)
                        worst_gap = min(worst_gap, min(Ub[i] - slack - S[j][i] for i in range(n)))
                        surv = sum(u >= smax for u in Ub)
                        s0 = S[j][P.index(max(P))]
                        assert sum(u >= s0 for u in Ub) >= surv >= 1
                        surv_tot += surv
                    stats[(name, r, bits)] = surv_tot / (N * n)
            for bits in (0,):                                   # more columns never need more rows (exact arithmetic)
                assert stats[(name, 2, bits)] >= stats[(name, 4, bits)] - 1e-12 >= stats[(name, R, bits)] - 2e-12, (name, stats)
        return worst_gap, stats

    worst = 1e9
    for seed in range(12):
        g, stats = run(seed)
        worst = min(worst, g)
    print("C2 bound: 12 random problems x 3 bases x 3 ranks x {float, 8-bit}: no violation, winner always kept")
    print("   smallest (bound - real score) before slack: %.3e  (>= 0 means the bound holds without the slack)" % worst)
    print("   example share of rows surviving (seed 11):", {"%s r=%d %s" % (k[0], k[1], "8bit" if k[2] else "float"): round(v, 3) for k, v in sorted(stats.items())})

    # ---- (f) kernels
    def row_preview(row, planes, group=4, top=6):
        out = []
        for g0 in range(0, len(row), group):
            grp = row[g0:g0 + group]; lo = min(grp); step = max(1e-8, max(grp) - lo) / (2 ** top - 1)
            sh = 2 ** (top - planes)
            for w in grp:
                q = max(0, min(2 ** top - 1, round((w - lo) / step)))
                out.append(lo + step * (math.floor(q / sh) * sh + (sh - 1) / 2.0))
        return out
    rng = random.Random(5)
    row = [rng.gauss(0, 0.05) for _ in range(64)]
    errs = []
    for p in (1, 2, 3, 4, 5, 6):
        pv = row_preview(row, p)
        for g0 in range(0, 64, 4):
            assert len(set(round(x, 12) for x in pv[g0:g0 + 4])) <= 2 ** p
            step = max(1e-8, max(row[g0:g0 + 4]) - min(row[g0:g0 + 4])) / 63
            # worst error of a p-plane preview: half a coarse bin plus the 6-bit rounding
            assert max(abs(a - b) for a, b in zip(pv[g0:g0 + 4], row[g0:g0 + 4])) <= step * (2 ** (6 - p)) / 2 + step / 2 + 1e-12
        errs.append(sum(abs(a - b) for a, b in zip(pv, row)) / 64)
    assert all(errs[i] > errs[i + 1] for i in range(5)), errs
    print("C1 preview planes: levels <= 2^planes per group, error bound holds, mean error falls with planes:", [round(e, 5) for e in errs])

    def floor_share(x, block=256, levels=254.0):
        n = len(x) // block * block; hit = 0
        for b0 in range(0, n, block):
            blk = [abs(v) for v in x[b0:b0 + block]]; m = max(blk)
            hit += sum((v * levels < m) or v == 0 for v in blk)
        return hit / n
    z = [0.0] * 512; z[0] = 1.0
    assert floor_share(z) == 511 / 512 and floor_share([1.0] * 512) == 0.0
    for v, exp_zero in ((1 / 255.0, True), (1 / 253.0, False)):   # the engine's rounding: round(v / max * 127) == 0 ?
        assert (round(v / 1.0 * 127) == 0) == exp_zero == ((v * 254.0 < 1.0))
    print("C1 floor share: matches 'rounds to 0 in 8 bits per block of 256'")

    def drop_lowest(score, rate):
        k = int(round(rate * len(score)))
        if k <= 0: return [True] * len(score)
        thr = sorted(score)[k - 1]                               # kthvalue(k) = k-th smallest
        return [s > thr for s in score]
    sc = [rng.random() for _ in range(512)]
    keep = drop_lowest(sc, 0.3)
    assert keep.count(False) == 154 and max(s for s, k in zip(sc, keep) if not k) <= min(s for s, k in zip(sc, keep) if k)
    print("C1 drop rule: drops exactly round(rate x N) weakest")
    saved = 1 - 2 * (2 + 0.25) / (3 * 4.5)
    print("C1 cost law: saved per skipped neuron %.3f; writing gain at 30/50/70%% skipped: %s (design doc: +17/+31/+50%%)" % (
        saved, ["%+.1f%%" % (100 * (1 / (1 - 0.70 * saved * s) - 1)) for s in (0.3, 0.5, 0.7)]))
    V, d = 151936, 4096
    hb = V * d * 6.5625 / 8; prev = V * (256 + 12) + d * 256 * 2 + 4 * 256; bf = prev / hb + 0.05; cf = 256 / d + 256 / V + 0.05
    wb = 1 - hb / 4.67e9 * (1 - bf); wc = 1 - V * d / (V * d + 6.946e9) * (1 - cf)
    t0 = 4.67e9 / 24e9 + 0.065; t1 = 4.67e9 * wb / 24e9 + 0.065 * wc
    print("C2 cost law at the PASS line (5%% fetched, r=256): preview %.1f MB, bytes/word -%.1f%%, plain writing %.2f -> %.2f words/s (%+.1f%%); design doc: 39 MB, -9.5%%, +10%%" % (
        prev / 1e6, 100 * (1 - wb), 1 / t0, 1 / t1, 100 * (t0 / t1 - 1)))
    return True


def standin_e():
    result = []
    import math, os, random, sys, types

    class T:
        device, dtype = "cpu", "f"
        def __init__(self, shape, d): self.shape, self.d = tuple(shape), list(d)
        def _s2(self): return (1, 1) if len(self.shape) == 0 else ((1, self.shape[0]) if len(self.shape) == 1 else self.shape)
        def _bin(self, o, f):
            if not isinstance(o, T): return T(self.shape, [f(x, o) for x in self.d])
            (ra, ca), (rb, cb) = self._s2(), o._s2()
            assert ra in (1, rb) or rb == 1, (self.shape, o.shape)
            assert ca in (1, cb) or cb == 1, (self.shape, o.shape)
            r, c = max(ra, rb), max(ca, cb)
            d = [f(self.d[(i if ra > 1 else 0) * ca + (j if ca > 1 else 0)], o.d[(i if rb > 1 else 0) * cb + (j if cb > 1 else 0)])
                 for i in range(r) for j in range(c)]
            nd = max(len(self.shape), len(o.shape))
            return T((r, c) if nd == 2 else ((c,) if nd == 1 else ()), d)
        def _map(self, f): return T(self.shape, [f(x) for x in self.d])
        __add__ = lambda s, o: s._bin(o, lambda a, b: a + b); __radd__ = __add__
        __sub__ = lambda s, o: s._bin(o, lambda a, b: a - b)
        __mul__ = lambda s, o: s._bin(o, lambda a, b: a * b); __rmul__ = __mul__
        __truediv__ = lambda s, o: s._bin(o, lambda a, b: a / b)
        __ge__ = lambda s, o: s._bin(o, lambda a, b: a >= b); __gt__ = lambda s, o: s._bin(o, lambda a, b: a > b)
        __le__ = lambda s, o: s._bin(o, lambda a, b: a <= b); __lt__ = lambda s, o: s._bin(o, lambda a, b: a < b)
        def __float__(self): assert len(self.d) == 1; return float(self.d[0])
        def __int__(self): assert len(self.d) == 1; return int(self.d[0])
        def __bool__(self): assert len(self.d) == 1; return bool(self.d[0])
        def double(self): return self
        float = cpu = contiguous = double
        def to(self, *a, **k): return self
        def numel(self): return len(self.d)
        @property
        def T(self):
            r, c = self.shape; return T((c, r), [self.d[i * c + j] for j in range(c) for i in range(r)])
        def rows(self):
            r, c = self._s2(); return [self.d[i * c:(i + 1) * c] for i in range(r)]
        def __matmul__(self, o):
            (r, k), (k2, c) = self.shape, o.shape; assert k == k2, (self.shape, o.shape)
            A, Bt = self.rows(), o.T.rows()
            return T((r, c), [sum(x * y for x, y in zip(a, b)) for a in A for b in Bt])
        def __getitem__(self, key):
            if len(self.shape) == 1:
                if isinstance(key, slice): d = self.d[key]; return T((len(d),), d)
                a, b = key
                if b is None: d = self.d[a]; return T((len(d), 1), d)
                d = self.d[b]; return T((1, len(d)), d)
            rs, cs = (key, slice(None)) if isinstance(key, slice) else key
            R = self.rows()[rs]
            if isinstance(cs, int): return T((len(R),), [row[cs] for row in R])
            R = [row[cs] for row in R]
            return T((len(R), len(R[0]) if R else len(range(*cs.indices(self.shape[1])))), [x for row in R for x in row])
        def __setitem__(self, key, v):
            assert isinstance(key, slice)
            if len(self.shape) == 1:
                idx = range(*key.indices(self.shape[0])); assert v.shape == (len(idx),), (v.shape, len(idx))
                for i, x in zip(idx, v.d): self.d[i] = x
            else:
                c = self.shape[1]; idx = range(*key.indices(self.shape[0])); assert v.shape == (len(idx), c), (v.shape, len(idx), c)
                for n_, i in enumerate(idx): self.d[i * c:(i + 1) * c] = v.d[n_ * c:(n_ + 1) * c]
        def flip(self, dim):
            if len(self.shape) == 1: return T(self.shape, self.d[::-1])
            R = self.rows(); R = R[::-1] if dim == 0 else [row[::-1] for row in R]
            return T(self.shape, [x for row in R for x in row])
        def clamp_min(self, m): return self._map(lambda x: max(x, m))
        def clamp(self, lo, hi): return self._map(lambda x: min(max(x, lo), hi))
        def pow(self, p): return self._map(lambda x: x ** p)
        def sqrt(self): return self._map(math.sqrt)
        def abs(self): return self._map(abs)
        def exp(self): return self._map(math.exp)
        def all(self): return T((), [all(self.d)])
        def sum(self, dim=None):
            if dim is None: return T((), [sum(self.d)])
            assert len(self.shape) == 2
            if dim == 1: return T((self.shape[0],), [sum(row) for row in self.rows()] if self.shape[1] else [0.0] * self.shape[0])
            return T((self.shape[1],), [sum(col) for col in zip(*self.rows())])
        def mean(self, dim=None):
            if dim is None: return T((), [sum(self.d) / len(self.d)])
            assert dim == 0; return T((self.shape[1],), [sum(col) / self.shape[0] for col in zip(*self.rows())])
        def max(self, dim=None):
            if dim is None: return T((), [max(self.d)])
            assert dim == 1; R = self.rows()
            return T((len(R),), [max(r) for r in R]), T((len(R),), [r.index(max(r)) for r in R])
        def min(self): return T((), [min(self.d)])
        def amax(self, dim, keepdim=False):
            assert dim == 1 and keepdim; R = self.rows(); return T((len(R), 1), [max(r) for r in R])
        def argmax(self, dim, keepdim=False):
            assert dim == 1 and keepdim; R = self.rows(); return T((len(R), 1), [r.index(max(r)) for r in R])
        def norm(self, dim):
            assert dim == 1; return T((self.shape[0],), [math.sqrt(sum(x * x for x in r)) for r in self.rows()])
        def gather(self, dim, idx):
            assert dim == 1 and len(idx.shape) == 2 and idx.shape[0] == self.shape[0]
            R, I = self.rows(), idx.rows(); return T(idx.shape, [R[i][j] for i in range(len(R)) for j in I[i]])
        def topk(self, k, dim):
            assert dim == 1 and k <= self.shape[1]
            I = [sorted(range(len(r)), key=lambda j: -r[j])[:k] for r in self.rows()]
            return types.SimpleNamespace(indices=T((len(I), k), [j for row in I for j in row]))
        def scatter(self, dim, idx, src):
            assert dim == 1 and idx.shape == src.shape
            R = [r[:] for r in self.rows()]
            for i, (ii, ss) in enumerate(zip(idx.rows(), src.rows())):
                for j, v in zip(ii, ss): R[i][j] = v
            return T(self.shape, [x for row in R for x in row])

    def jacobi_eigh(G):
        n = G.shape[0]; A = G.rows(); V = [[float(i == j) for j in range(n)] for i in range(n)]
        for _ in range(100):
            if sum(A[i][j] ** 2 for i in range(n) for j in range(n) if i != j) < 1e-24 * sum(A[i][i] ** 2 for i in range(n)): break
            for p in range(n):
                for q in range(p + 1, n):
                    if A[p][q] == 0.0: continue
                    th = 0.5 * math.atan2(2 * A[p][q], A[q][q] - A[p][p]); c, s = math.cos(th), math.sin(th)
                    for k in range(n): A[k][p], A[k][q] = c * A[k][p] - s * A[k][q], s * A[k][p] + c * A[k][q]
                    for k in range(n): A[p][k], A[q][k] = c * A[p][k] - s * A[q][k], s * A[p][k] + c * A[q][k]
                    for k in range(n): V[k][p], V[k][q] = c * V[k][p] - s * V[k][q], s * V[k][p] + c * V[k][q]
        order = sorted(range(n), key=lambda i: A[i][i])          # ascending, like torch.linalg.eigh
        return T((n,), [A[i][i] for i in order]), T((n, n), [V[k][i] for k in range(n) for i in order])

    class Gen:
        def manual_seed(self, s): self.r = random.Random(s); return self
    t = types.ModuleType("torch"); t.__version__ = "pure-python stand-in"
    t.Tensor = T; t.float32, t.float64, t.float16, t.bool = "f32", "f64", "f16", "bool"
    t.Generator = Gen; t.manual_seed = lambda s: None
    t.randn = lambda *shape, generator=None: T(shape, [generator.r.gauss(0, 1) for _ in range(math.prod(shape))])
    t.linspace = lambda a, b, n: T((n,), [a + (b - a) * i / (n - 1) for i in range(n)])
    t.zeros = lambda *shape, **k: T(shape, [0.0] * math.prod(shape)); t.empty = t.zeros
    t.round = lambda x: x._map(lambda v: float(round(v)))
    t.linalg = types.SimpleNamespace(eigh=jacobi_eigh)
    t.cuda = types.ModuleType("torch.cuda"); t.cuda.manual_seed_all = lambda s: None; t.cuda.is_available = lambda: False
    t.autograd = types.ModuleType("torch.autograd"); t.autograd.Function = type("Function", (), {})
    t.nn = types.ModuleType("torch.nn"); t.nn.Module = type("Module", (), {})
    Fm = types.ModuleType("torch.nn.functional")
    def log_softmax(S, dim):
        assert dim == 1; out = []
        for r in S.rows():
            m = max(r); z = m + math.log(sum(math.exp(x - m) for x in r)); out += [x - z for x in r]
        return T(S.shape, out)
    Fm.log_softmax = log_softmax; t.nn.functional = Fm
    class _NG:
        def __call__(self, f): return f
        def __enter__(self): return self
        def __exit__(self, *a): return False
    t.no_grad = lambda: _NG()
    for name, mod in (("torch", t), ("torch.cuda", t.cuda), ("torch.autograd", t.autograd), ("torch.nn", t.nn), ("torch.nn.functional", Fm)):
        sys.modules[name] = mod
    sys.path.insert(0, os.path.join(REPO, "kaggle", "colab"))
    import build_colab
    for e in build_colab.EXPS:
        if e[0] == "e":
            result.append(build_colab.selftest(*e))
    return bool(result) and all(result)


def standin_f():
    result = []
    import math, operator, os, random, sys, types

    def _expand(d, ps, rs):
        if ps == rs: return d
        out, cur = d, list(ps)
        for ax in range(len(rs) - 1, -1, -1):
            if cur[ax] == rs[ax]: continue
            assert cur[ax] == 1, (ps, rs)
            inner = math.prod(cur[ax + 1:])
            out = [x for b in range(0, len(out), inner) for _ in range(rs[ax]) for x in out[b:b + inner]]
            cur[ax] = rs[ax]
        return out

    class NT:
        device, requires_grad = "cpu", False
        __hash__ = object.__hash__
        def __init__(self, shape, d, dtype="f32"):
            self.shape, self.d, self.dtype = tuple(shape), (d if isinstance(d, list) else list(d)), dtype
            assert len(self.d) == math.prod(self.shape), (self.shape, len(self.d))
        def _bin(self, o, f, dtype=None):
            if not isinstance(o, NT): return NT(self.shape, [f(x, o) for x in self.d], dtype or self.dtype)
            nd = max(len(self.shape), len(o.shape))
            sa, sb = (1,) * (nd - len(self.shape)) + self.shape, (1,) * (nd - len(o.shape)) + o.shape
            for a, b in zip(sa, sb): assert a == b or a == 1 or b == 1, ("cannot broadcast", self.shape, o.shape)
            rs = tuple(max(a, b) for a, b in zip(sa, sb))
            return NT(rs, [f(x, y) for x, y in zip(_expand(self.d, sa, rs), _expand(o.d, sb, rs))], dtype or self.dtype)
        def _map(self, f, dtype=None): return NT(self.shape, [f(x) for x in self.d], dtype or self.dtype)
        __add__ = lambda s, o: s._bin(o, operator.add); __radd__ = __add__
        __sub__ = lambda s, o: s._bin(o, operator.sub)
        __mul__ = lambda s, o: s._bin(o, operator.mul); __rmul__ = __mul__
        __truediv__ = lambda s, o: s._bin(o, operator.truediv)
        __gt__ = lambda s, o: s._bin(o, operator.gt, "bool"); __lt__ = lambda s, o: s._bin(o, operator.lt, "bool")
        __ge__ = lambda s, o: s._bin(o, operator.ge, "bool"); __le__ = lambda s, o: s._bin(o, operator.le, "bool")
        __eq__ = lambda s, o: s._bin(o, operator.eq, "bool")
        __and__ = lambda s, o: s._bin(o, lambda a, b: bool(a) and bool(b), "bool")
        __or__ = lambda s, o: s._bin(o, lambda a, b: bool(a) or bool(b), "bool")
        def __invert__(self): assert self.dtype == "bool"; return self._map(operator.not_)
        def __float__(self): assert len(self.d) == 1; return float(self.d[0])
        def __int__(self): assert len(self.d) == 1; return int(self.d[0])
        def __bool__(self): assert len(self.d) == 1; return bool(self.d[0])
        def float(self): return self if self.dtype != "bool" else self._map(float, "f32")
        def cpu(self): return self
        def to(self, *a, **k):
            dt = k.get("dtype") or next((x for x in a if x in ("f16", "f32", "f64", "i8", "bool")), None)
            if dt is None or dt == self.dtype: return self
            return self._map(float if dt != "bool" else bool, dt)
        def numel(self): return len(self.d)
        def view(self, *s):
            s = list(s[0]) if len(s) == 1 and isinstance(s[0], (tuple, list)) else list(s)
            if -1 in s: s[s.index(-1)] = len(self.d) // max(1, -math.prod(s))
            return NT(s, self.d, self.dtype)
        reshape = view
        def unsqueeze(self, dim): assert dim == -1; return NT(self.shape + (1,), self.d, self.dtype)
        def abs(self): return self._map(abs)
        def pow(self, p): return self._map(lambda x: x ** p)
        def sqrt(self): return self._map(math.sqrt)
        def clamp_min(self, m): return self._map(lambda x: max(x, m))
        def clamp(self, lo, hi): return self._map(lambda x: min(max(x, lo), hi))
        def masked_fill(self, mask, v): assert mask.shape == self.shape; return NT(self.shape, [v if m else x for x, m in zip(self.d, mask.d)], self.dtype)
        def _last(self, f, keepdim=False):
            n = self.shape[-1]
            return NT(self.shape[:-1] + ((1,) if keepdim else ()), [f(self.d[i:i + n]) for i in range(0, len(self.d), n)], "f32")
        def sum(self, dim=None, keepdim=False):
            if dim is None: return NT((), [sum(self.d)])
            if dim in (-1, len(self.shape) - 1): return self._last(sum, keepdim)
            assert dim == 0 and len(self.shape) == 2
            return NT((self.shape[1],), [sum(self.d[j::self.shape[1]]) for j in range(self.shape[1])])
        def amax(self, dim, keepdim=False): assert dim == -1; return self._last(max, keepdim)
        def amin(self, dim, keepdim=False): assert dim == -1; return self._last(min, keepdim)
        def kthvalue(self, k, dim=-1, keepdim=False):
            assert dim == -1 and keepdim and 1 <= k <= self.shape[-1]
            return types.SimpleNamespace(values=self._last(lambda c: sorted(c)[k - 1], True))
        def max(self): return NT((), [max(self.d)])
        def min(self): return NT((), [min(self.d)])
        def mean(self): assert self.dtype != "bool", "torch cannot take the mean of a bool tensor"; return NT((), [sum(self.d) / len(self.d)])
        def all(self): return NT((), [all(self.d)], "bool")
        def norm(self): return NT((), [math.sqrt(sum(x * x for x in self.d))])
        def __getitem__(self, key):
            if isinstance(key, NT): return NT((len(key.d),), [self.d[int(i)] for i in key.d], self.dtype)
            if isinstance(key, int): assert len(self.shape) == 1; return NT((), [self.d[key]], self.dtype)
            n = self.shape[-1]
            if isinstance(key, tuple) and key[0] is Ellipsis and isinstance(key[1], slice):
                m = len(range(*key[1].indices(n)))
                return NT(self.shape[:-1] + (m,), [x for i in range(0, len(self.d), n) for x in self.d[i:i + n][key[1]]], self.dtype)
            if isinstance(key, tuple) and len(self.shape) == 2 and isinstance(key[0], int) and isinstance(key[1], slice):
                row = self.d[key[0] * n:(key[0] + 1) * n][key[1]]; return NT((len(row),), row, self.dtype)
            raise NotImplementedError(repr(key))
        def __setitem__(self, key, v):
            assert isinstance(key, tuple) and key[0] is Ellipsis and isinstance(key[1], int), key
            for i in range(0, len(self.d), self.shape[-1]): self.d[i + key[1]] = v

    class Gen:
        def manual_seed(self, s): self.r = random.Random(s); return self
    _rng = random.Random(123)
    t = types.ModuleType("torch"); t.__version__ = "pure-python stand-in"; t.Tensor = NT
    t.float16, t.float32, t.float64, t.int8, t.bool = "f16", "f32", "f64", "i8", "bool"
    t.Generator = Gen; t.manual_seed = lambda s: None; t.is_grad_enabled = lambda: False
    t.randn = lambda *s, generator=None: NT(s, [generator.r.gauss(0, 1) for _ in range(math.prod(s))])
    t.rand = lambda *s, generator=None: NT(s, [generator.r.random() for _ in range(math.prod(s))])
    t.zeros = lambda *s, **k: NT(s, [0.0] * math.prod(s), k.get("dtype") or "f32"); t.empty = t.zeros
    t.ones = lambda *s, **k: NT(s, [1.0] * math.prod(s))
    t.ones_like = lambda x, dtype=None: NT(x.shape, [True if dtype == "bool" else 1.0] * len(x.d), dtype or x.dtype)
    t.round = lambda x: x._map(lambda v: float(round(v))); t.floor = lambda x: x._map(lambda v: float(math.floor(v)))
    t.unique = lambda x: (lambda u: NT((len(u),), u))(sorted(set(x.d)))
    t.cat = lambda xs: (lambda d: NT((len(d),), d))([v for x in xs for v in x.d])
    t.stack = lambda xs: NT((len(xs),), [x.d[0] for x in xs]) if all(x.shape == () for x in xs) else (_ for _ in ()).throw(NotImplementedError("stack"))
    def quantile(x, q):
        assert x.dtype != "bool" and len(x.shape) == 1
        s = sorted(x.d); pos = q * (len(s) - 1); lo = int(math.floor(pos)); hi = min(lo + 1, len(s) - 1)
        return NT((), [s[lo] + (s[hi] - s[lo]) * (pos - lo)])
    t.quantile = quantile
    t.randint = lambda lo, hi, size, device=None: NT(size, [_rng.randrange(lo, hi) for _ in range(math.prod(size))], "i64")
    t.equal = lambda a, b: a.shape == b.shape and a.d == b.d
    t.cuda = types.ModuleType("torch.cuda"); t.cuda.manual_seed_all = lambda s: None; t.cuda.is_available = lambda: False
    t.autograd = types.ModuleType("torch.autograd"); t.autograd.Function = type("Function", (), {})
    class Module:
        def __init__(self): pass
        def register_buffer(self, name, v, persistent=True): setattr(self, name, v)
        def __call__(self, *a, **k): return self.forward(*a, **k)
    def silu(x): return x._map(lambda v: v / (1.0 + math.exp(-v)))
    class SiLU(Module):
        def forward(self, x): return silu(x)
    t.nn = types.ModuleType("torch.nn"); t.nn.Module = Module; t.nn.SiLU = SiLU
    Fm = types.ModuleType("torch.nn.functional"); Fm.silu = silu
    def linear(x, w):
        assert len(w.shape) == 2 and x.shape[-1] == w.shape[1], ("linear shapes", x.shape, w.shape)
        o, i = w.shape; W = [w.d[r * i:(r + 1) * i] for r in range(o)]; out = []
        for b in range(0, len(x.d), i):
            xr = x.d[b:b + i]; out += [sum(map(operator.mul, xr, wr)) for wr in W]
        return NT(x.shape[:-1] + (o,), out)
    Fm.linear = linear; t.nn.functional = Fm
    class _NG:
        def __call__(self, f): return f
        def __enter__(self): return self
        def __exit__(self, *a): return False
    t.no_grad = lambda: _NG()
    for name, mod in (("torch", t), ("torch.cuda", t.cuda), ("torch.autograd", t.autograd), ("torch.nn", t.nn), ("torch.nn.functional", Fm)):
        sys.modules[name] = mod
    sys.path.insert(0, os.path.join(REPO, "kaggle", "colab"))
    import build_colab
    for e in build_colab.EXPS:
        if e[0] == "f":
            result.append(build_colab.selftest(*e))
    return bool(result) and all(result)


if __name__ == "__main__":
    summary = []
    for label, fn in (("static checks and loader round trip", static_checks), ("maths in plain Python", math_checks),
                      ("kernel self-test (e) with a pure-Python stand-in for torch", standin_e),
                      ("kernel self-test (f) with a pure-Python stand-in for torch", standin_f)):
        try:
            ok = bool(fn())
        except Exception:
            traceback.print_exc()
            ok = False
        summary.append((label, ok))
        for m in [m for m in sys.modules if m == "torch" or m.startswith("torch.") or m == "build_colab"]:
            del sys.modules[m]
    print()
    for label, ok in summary:
        print("%-62s %s" % (label, "PASSED" if ok else "FAILED"))
    print("ALL LOCAL CHECKS PASSED" if all(ok for _, ok in summary) else "SOME LOCAL CHECKS FAILED")
    sys.exit(0 if all(ok for _, ok in summary) else 1)
