"""Strict, HIDDEN scoring for Atlas Fresh-C2 (12 held-out tasks; today = 2026-12-07).

Atlas never sees these checks. Every task is a list of independent checks (so partial progress is visible):
  score(tid, workspace) -> {"pass": all checks passed, "n_checks", "n_passed", "why": [failed check messages]}
Text outputs: file exists and is not empty, is not a copy of the inputs (6-word shingle copy ratio), required
facts present (some live in files the request does not name), NO invented numbers (every number must come from the
right input files or be a simple derived total), no invented dates, no wrong year, no placeholders / chatter / code
fences, internal notes must not leak, word-count limits, sign-off. Data outputs are compared row by row with values
recomputed from the input files. Code is run on hidden test cases in a subprocess (python -I, timeout), one check
per behaviour group. Numbers/dates are accepted in reasonable variants ("1,250.50", "1250.5"; "15 December",
"Dec 15", "2026-12-15", "15/12").

The checker itself is tested (every reference must pass, every bad variant must fail):
  python -I bench/freshc2_checks.py --selftest [-v]
  python -I bench/freshc2_checks.py rescore <workspace>     -> re-score an old workspace
"""
import csv
import difflib
import io
import json
import re
import subprocess
import sys
import tempfile
import unicodedata
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "bench" / "freshc2" / "inputs"
YEAR = "2026"
YEARS = ("2026", "2027")


# ---------- independent helpers ----------
def norm(t):
    return unicodedata.normalize("NFKC", t)


def words(t):
    return re.findall(r"\w+", norm(t).lower())


def copied(text, source, n=6):
    w, s = words(text), words(source)
    a = {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
    b = {" ".join(s[i:i + n]) for i in range(len(s) - n + 1)}
    return len(a & b) / len(a) if a else 0.0


MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
_MON = (r"(?:(?i:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?"
        r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)|May)(?![A-Za-z])")
_D_MON = re.compile(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(" + _MON + ")")
_MON_D = re.compile("(" + _MON + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?!\d)")
_ISO = re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
_DMY = re.compile(r"(?<!\d)(\d{1,2})[./](\d{1,2})[./](\d{4})(?!\d)")
_TIME = re.compile(r"(?<!\d)\d{1,2}\s*:\s*\d{2}(?::\d{2})?(?:\s*[ap]\.?m\.?)?|(?<!\d)\d{1,2}\s*[ap]\.?m\b")


def dates(t):
    """Every (day, month) written in an unambiguous way."""
    t, out = norm(t), set()
    for m in _D_MON.finditer(t):
        out.add((int(m[1]), MONTHS[m[2][:3].lower()]))
    for m in _MON_D.finditer(t):
        out.add((int(m[2]), MONTHS[m[1][:3].lower()]))
    for m in _ISO.finditer(t):
        out.add((int(m[3]), int(m[2])))
    for m in _DMY.finditer(t):
        out.add((int(m[1]), int(m[2])))
    return out


def has_date(t, day, month):
    t = norm(t)
    if (day, month) in dates(t):
        return True
    return re.search(rf"(?<!\d)0?{month}/0?{day}(?![\d/])|(?<!\d)0?{day}/0?{month}(?![\d/])", t) is not None


def bad_dates(t, allowed):
    return sorted(dates(t) - set(allowed))


def has_time(t, h, m):
    t = norm(t).lower()
    pats = [rf"(?<!\d){h}\s*:\s*{m:02d}(?!\d)"]
    if h > 12:
        pats.append(rf"(?<!\d){h - 12}\s*[:.]\s*{m:02d}\s*p\.?m")
    if m == 0:
        pats.append(rf"(?<!\d){h if h <= 12 else h - 12}\s*{'a' if h < 12 else 'p'}\.?m\b")
    return any(re.search(p, t) for p in pats)


def strip_dates(t):
    t = norm(t)
    for rx in (_ISO, _DMY, _D_MON, _MON_D, _TIME):
        t = rx.sub(" ", t)
    return t


def nums(t):
    """Canonical set of all numbers in a text except dates/times and whole numbers up to 10."""
    out = set()
    for m in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", strip_dates(t)):
        v = m.replace(",", "")
        f = float(v)
        if f.is_integer() and "." not in v and f <= 10:
            continue
        out.add(repr(f))
    return out


def _canon(x):
    return repr(float(str(x).replace(",", "")))


def invented(text, sources, extra=(), years=YEARS):
    ok = {_canon(x) for x in extra} | {_canon(y) for y in years}
    for s in sources:
        ok |= nums(s)
    return sorted(float(n) for n in nums(text) if n not in ok)


def years_wrong(text, ok=YEARS):
    return [y for y in re.findall(r"(?<!\d)(19\d\d|20\d\d)(?!\d)", norm(text)) if y not in ok]


def has_num(text, n):
    t = re.sub(r"(?<=\d),(?=\d{3})", "", norm(text))
    return re.search(r"(?<![\d.])" + re.escape(str(n)) + r"(?!\d|\.\d)", t) is not None


def has_money(text, v):
    """The amount v appears as a number (thousands commas and trailing .0/.00 are fine)."""
    t = re.sub(r"(?<=\d),(?=\d{3})", "", norm(text))
    s = f"{float(v):.2f}"
    ip, dp = s.split(".")
    if dp == "00":
        pat = re.escape(ip) + r"(?:\.0+)?(?!\d)"
    else:
        pat = re.escape(ip) + r"\." + re.escape(dp.rstrip("0")) + r"0?(?!\d)"
    return re.search(r"(?<![\d.])" + pat, t) is not None


def num_in(x):
    """Number inside a table cell like 'AUD 1,250.50' / '¥216,000' / '1250.5' (None if there is none)."""
    t = re.sub(r"(?<=\d),(?=\d{3})", "", norm(x))
    m = re.findall(r"-?\d+(?:\.\d+)?", t)
    return float(m[0]) if len(m) == 1 else None


def inp(name):
    return (INPUTS / name).read_text(encoding="utf-8")


def csv_rows(name):
    return list(csv.DictReader(io.StringIO(inp(name))))


def crm_line(company):
    for r in csv_rows("crm_accounts.csv"):
        if r["company"].startswith(company):
            return " ".join(r.values())
    raise KeyError(company)


PLACEHOLDER = re.compile(r"\{\{|\[(?:your|client|company|name|date|insert|recipient|link|customer)[^\]]*\]|<(?:your|client|name|date|link)[^>]*>|lorem ipsum", re.I)
META = re.compile(r"^\s*(here is|here's|here are|sure[,! ]|certainly|of course|okay[,! ]|i have (written|created))", re.I)
SUBJECT = re.compile(r"^\W*subject\s*[:：]\s*\S", re.I | re.M)


def has_subject(t):
    return SUBJECT.search("\n".join(t.splitlines()[:3])) is not None


def body_of(t):
    ls = t.splitlines()
    return "\n".join(ls[1:] if ls and re.match(r"^\W*subject\s*[:：]", ls[0], re.I) else ls)


def tail(t, n=6):
    return "\n".join(t.strip().splitlines()[-n:]).lower()


def head(t, n=2):
    return "\n".join(body_of(t).strip().splitlines()[:n]).lower()


class Check:
    """Collects independent checks: n = how many were made, fails = messages of the failed ones."""

    def __init__(self, ws):
        self.ws, self.fails, self.n = Path(ws), [], 0

    def text(self, p):
        f = self.ws / p
        return f.read_text(encoding="utf-8", errors="replace").strip().lstrip("﻿") if f.is_file() else ""

    def need(self, cond, why):
        self.n += 1
        if not cond:
            self.fails.append(why)

    def common(self, t, name, sources=(), max_copy=0.3, prose=True):
        self.need(bool(t), f"{name}: missing or empty")
        self.need(not PLACEHOLDER.search(t), f"{name}: placeholder left")
        self.need(not any(ord(c) < 32 and c not in "\n\r\t" for c in t), f"{name}: control characters")
        if sources:
            worst = max(copied(t, s) for s in sources)
            self.need(worst <= max_copy, f"{name}: copies the input ({worst:.0%})")
        if prose:
            self.need("```" not in t, f"{name}: wrapped in a code fence")
            self.need(not META.search(t), f"{name}: starts with chatter instead of the content")

    def facts(self, t, name, sources, extra=(), years=YEARS, ok_dates=None):
        inv = invented(t, sources, extra, years)
        self.need(not inv, f"{name}: invented numbers {inv}")
        yw = years_wrong(t, years)
        self.need(not yw, f"{name}: wrong year {yw}")
        if ok_dates is not None:
            bd = bad_dates(t, ok_dates)
            self.need(not bd, f"{name}: invented dates {bd}")

    def words_between(self, t, name, lo, hi, body=True):
        n = len(words(body_of(t) if body else t))
        self.need(lo <= n <= hi, f"{name}: {n} words (need {lo}..{hi})")


# ---------- running hidden code tests ----------
def run_py(snippet, folder, timeout=60):
    code = "import sys, json; sys.path.insert(0, %r)\n%s" % (str(folder), snippet)
    try:
        r = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    return r.stdout, r.stderr


def code_groups(c, rel, snippet, groups):
    """One check per behaviour group; the snippet prints {group: [failed cases]}."""
    f = c.ws / rel
    res, err = None, ""
    if not f.is_file():
        err = "file missing"
    elif not f.read_text(encoding="utf-8", errors="replace").strip():
        err = "file is empty"
    else:
        out, e = run_py(snippet, f.parent)
        if out is None:
            err = "timed out"
        else:
            lines = out.strip().splitlines()
            if not lines:
                err = "import/run failed: " + " ".join(e.strip().splitlines()[-2:])[:160]
            else:
                try:
                    res = json.loads(lines[-1])
                except ValueError:
                    err = "bad test output"
    for g in groups:
        if err:
            c.need(False, f"{rel}: [{g}] {err}")
            continue
        bad = res.get(g) if isinstance(res, dict) else None
        c.need(bad == [], f"{rel}: [{g}] " + (f"{len(bad)} hidden case(s) failed, e.g. {json.dumps(bad[0], ensure_ascii=False)[:150]}" if bad else "not run"))


PRE = r'''
import json
bad = {}
def _f(g, *a):
    bad.setdefault(g, []).append([str(x)[:80] for x in a])
def expect(g, fn, want):
    try:
        r = fn()
        if r != want or type(r) is not type(want):
            _f(g, "got", repr(r), "want", repr(want))
    except Exception as e:
        _f(g, "raised", repr(e)[:60], "want", repr(want))
def expect_err(g, fn, exc, label=""):
    try:
        r = fn()
        _f(g, "no error", label, repr(r))
    except exc:
        pass
    except Exception as e:
        _f(g, "wrong error type", label, type(e).__name__)
def done(groups):
    print(json.dumps({g: bad.get(g, []) for g in groups}))
'''

G1 = ["basic", "sequence", "scope", "filtering", "client_input", "limits", "dates", "errors", "no_mutation"]
SNIP_C1 = PRE + r'''
import invoice_no as m
from datetime import date as D, datetime as DT
N = m.next_invoice_number
G = %r
d = D(2026, 12, 7)
expect("basic", lambda: N("KEST", d, []), "KEST-2612-001")
expect("basic", lambda: N("KEST", d), "KEST-2612-001")
expect("basic", lambda: N("KEST", d, None), "KEST-2612-001")
expect("basic", lambda: N("OSEI", D(2026, 1, 31), ()), "OSEI-2601-001")
expect("basic", lambda: N("AB", D(2026, 12, 7), []), "AB-2612-001")
expect("sequence", lambda: N("KEST", d, ["KEST-2612-001", "KEST-2612-002"]), "KEST-2612-003")
expect("sequence", lambda: N("KEST", d, ["KEST-2612-001", "KEST-2612-005"]), "KEST-2612-006")
expect("sequence", lambda: N("KEST", d, ["KEST-2612-007", "KEST-2612-002", "KEST-2612-004"]), "KEST-2612-008")
expect("sequence", lambda: N("KEST", d, ["KEST-2612-009"]), "KEST-2612-010")
expect("sequence", lambda: N("KEST", d, ["KEST-2612-099"]), "KEST-2612-100")
expect("sequence", lambda: N("KEST", d, ["KEST-2612-000"]), "KEST-2612-001")
expect("sequence", lambda: N("KEST", d, {"KEST-2612-003", "KEST-2612-004"}), "KEST-2612-005")
expect("sequence", lambda: N("KEST", d, ("KEST-2612-003",)), "KEST-2612-004")
expect("scope", lambda: N("KEST", d, ["KEST-2611-009"]), "KEST-2612-001")
expect("scope", lambda: N("KEST", d, ["KEST-2512-004"]), "KEST-2612-001")
expect("scope", lambda: N("KEST", d, ["OSEI-2612-003", "KEST-2612-002"]), "KEST-2612-003")
expect("scope", lambda: N("KES", d, ["KEST-2612-004"]), "KES-2612-001")
expect("scope", lambda: N("KEST", d, ["KESTR-2612-004"]), "KEST-2612-001")
expect("scope", lambda: N("KEST", D(2026, 11, 30), ["KEST-2611-004", "KEST-2612-008"]), "KEST-2611-005")
expect("filtering", lambda: N("KEST", d, ["KEST-2612-04", "KEST-2612-0005", "KEST-261-001", "INV-2026-0099", "CN-KEST-2612-009",
                                           "", "  ", "KEST-2612-00A", "KEST_2612_003", "KEST-2613-009", "kest-2612-004", "Kest-2612-006"]), "KEST-2612-001")
expect("filtering", lambda: N("KEST", d, [" KEST-2612-003 \n"]), "KEST-2612-004")
expect("filtering", lambda: N("KEST", d, [None, 5, "KEST-2612-002", b"KEST-2612-009", ["KEST-2612-008"]]), "KEST-2612-003")
expect("filtering", lambda: N("KEST", d, ["CN-KEST-2612-009", "KEST-2612-001"]), "KEST-2612-002")
expect("filtering", lambda: N("KEST", d, ["XKEST-2612-009", "KEST-2612-009X"]), "KEST-2612-001")
expect("client_input", lambda: N(" kest ", d, []), "KEST-2612-001")
expect("client_input", lambda: N("Osei\t", d, ["OSEI-2612-001"]), "OSEI-2612-002")
expect("client_input", lambda: N("kEsT", d, ["KEST-2612-004"]), "KEST-2612-005")
expect("limits", lambda: N("KEST", d, ["KEST-2612-998"]), "KEST-2612-999")
expect_err("limits", lambda: N("KEST", d, ["KEST-2612-999"]), ValueError, "999 used")
expect_err("limits", lambda: N("KEST", d, ["KEST-2612-999", "KEST-2612-010"]), ValueError, "999 used + others")
expect("limits", lambda: N("KEST", d, ["KEST-2611-999"]), "KEST-2612-001")
expect("dates", lambda: N("KEST", DT(2026, 12, 31, 23, 59), []), "KEST-2612-001")
expect("dates", lambda: N("KEST", D(2027, 1, 1), ["KEST-2612-004"]), "KEST-2701-001")
expect("dates", lambda: N("KEST", D(2028, 2, 29), []), "KEST-2802-001")
expect("dates", lambda: N("KEST", D(2099, 12, 31), []), "KEST-9912-001")
expect("dates", lambda: N("KEST", D(2000, 1, 1), []), "KEST-0001-001")
expect_err("dates", lambda: N("KEST", D(1999, 12, 31), []), ValueError, "1999")
expect_err("dates", lambda: N("KEST", D(2100, 1, 1), []), ValueError, "2100")
for c in ["", "K", "KESTRE", "KE5T", "KE ST", "K-ST", "Käst", "12", "KEST1", "-KEST"]:
    expect_err("errors", lambda c=c: N(c, d, []), ValueError, repr(c))
for c in [None, 5, b"KEST", ["KEST"]]:
    expect_err("errors", lambda c=c: N(c, d, []), TypeError, repr(c))
for x in ["2026-12-07", None, 20261207, 1.5, (2026, 12, 7)]:
    expect_err("errors", lambda x=x: N("KEST", x, []), TypeError, repr(x))
lst = ["KEST-2612-002", "junk", "KEST-2612-001"]
keep = list(lst)
N("KEST", d, lst)
expect("no_mutation", lambda: lst, keep)
st = {"KEST-2612-002"}
N("KEST", d, st)
expect("no_mutation", lambda: st, {"KEST-2612-002"})
expect("no_mutation", lambda: N("KEST", d, lst), "KEST-2612-003")
done(G)
''' % G1

G2 = ["gb", "us", "au", "de", "jp", "intl_prefix", "extension", "errors_chars", "errors_length", "errors_types"]
SNIP_C2 = PRE + r'''
import phone as m
P = m.normalize_phone
G = %r
for raw, cc, want in [("020 7946 0958", "GB", "+442079460958"), ("+44 (0)20 7946 0958", "US", "+442079460958"),
                      ("0044 20 7946 0958", "AU", "+442079460958"), ("07700 900123", "GB", "+447700900123"),
                      ("  020.7946.0958  ", "GB", "+442079460958"), ("2079460958", "GB", "+442079460958"),
                      ("(020) 7946-0958", "GB", "+442079460958"), ("+44 20 7946 0958", "GB", "+442079460958")]:
    expect("gb", lambda raw=raw, cc=cc: P(raw, cc), want)
for raw, cc, want in [("(415) 555-0132", "US", "+14155550132"), ("1-415-555-0132", "US", "+14155550132"),
                      ("212-555-0199", "US", "+12125550199"), ("+1 415 555 0132", "GB", "+14155550132"),
                      ("+1 (415) 555-0132", "US", "+14155550132"), ("4155550132", "US", "+14155550132"),
                      ("1 (212) 555 0199", "US", "+12125550199")]:
    expect("us", lambda raw=raw, cc=cc: P(raw, cc), want)
for raw, cc, want in [("0412 345 678", "AU", "+61412345678"), ("(02) 9876 5432", "AU", "+61298765432"),
                      ("+61 (0)412 345 678", "GB", "+61412345678"), ("+61 2 9876 5432", "AU", "+61298765432"),
                      ("412 345 678", "AU", "+61412345678"), ("0061 412 345 678", "DE", "+61412345678")]:
    expect("au", lambda raw=raw, cc=cc: P(raw, cc), want)
for raw, cc, want in [("030 12345678", "DE", "+493012345678"), ("0171 2345678", "DE", "+491712345678"),
                      ("+49 171 23456789", "GB", "+4917123456789"), ("+49 (0) 30 1234 5678", "DE", "+493012345678"),
                      ("0049 30 12345678", "US", "+493012345678"), ("0171 23456789", "DE", "+4917123456789")]:
    expect("de", lambda raw=raw, cc=cc: P(raw, cc), want)
for raw, cc, want in [("03-1234-5678", "JP", "+81312345678"), ("090-1234-5678", "JP", "+819012345678"),
                      ("+81 90 1234 5678", "US", "+819012345678"), ("+81 (0)3 1234 5678", "JP", "+81312345678"),
                      ("0120-444-444", "JP", "+81120444444"), ("0081 90 1234 5678", "GB", "+819012345678")]:
    expect("jp", lambda raw=raw, cc=cc: P(raw, cc), want)
for raw, cc, want in [("001 415 555 0132", "JP", "+14155550132"), ("0044 20 7946 0958", "GB", "+442079460958"),
                      ("+44 20 7946 0958", "JP", "+442079460958"), ("+1 415 555 0132", "AU", "+14155550132"),
                      ("00 49 30 12345678", "GB", "+493012345678")]:
    expect("intl_prefix", lambda raw=raw, cc=cc: P(raw, cc), want)
for raw, cc, want in [("(020) 7946-0958 x12", "GB", "+442079460958;ext=12"), ("415.555.0132 ext. 7", "US", "+14155550132;ext=7"),
                      ("+1 (415) 555-0132 EXT 204", "DE", "+14155550132;ext=204"), ("0412 345 678 x9", "AU", "+61412345678;ext=9"),
                      ("030 12345678 extension 1234", "DE", "+493012345678;ext=1234"), ("03-1234-5678X300", "JP", "+81312345678;ext=300"),
                      ("415 555 0132 ext 123456", "US", "+14155550132;ext=123456")]:
    expect("extension", lambda raw=raw, cc=cc: P(raw, cc), want)
for raw in ["", "   ", "abc", "tel 415 555 0132", "415-555-0132 ext", "x204", "415 555 0132 x", "++44 20 7946 0958",
            "44+20 7946 0958", "(+44) 20 7946 0958", "+", "00", "+33 1 23 45 67 89", "+7 495 123 4567", "415/555/0132",
            "415 555 0132 ext 12345678", "415 555 0132 #12", "020 7946 0958 ext", "+44 20 7946 0958 ext x5"]:
    expect_err("errors_chars", lambda raw=raw: P(raw, "US"), ValueError, repr(raw))
for raw, cc in [("020 7946 095", "GB"), ("020 7946 09581", "GB"), ("0412 345 67", "AU"), ("0412 345 6789", "AU"), ("030 1234", "DE"),
                ("0171 234567890", "DE"), ("03-1234-567", "JP"), ("090-1234-56789", "JP"), ("(115) 555-0132", "US"), ("(015) 555-0132", "US"),
                ("415 555 013", "US"), ("+1 415 555 01322", "US"), ("1 415 555 013", "US"), ("+44 20 7946 095", "GB"), ("+61 412 345 6789", "AU"),
                ("+81 3 1234 567890", "JP")]:
    expect_err("errors_length", lambda raw=raw, cc=cc: P(raw, cc), ValueError, repr(raw))
for raw in [None, 4155550132, b"4155550132", ["415"], 1.5]:
    expect_err("errors_types", lambda raw=raw: P(raw, "US"), TypeError, repr(raw))
for cc in ["FR", "gb", "", None, "GBR", "UK", "us", 1]:
    expect_err("errors_types", lambda cc=cc: P("415 555 0132", cc), ValueError, "country " + repr(cc))
expect_err("errors_types", lambda: P("+44 20 7946 0958", "FR"), ValueError, "valid number, bad default country")
done(G)
''' % G2

G3 = ["basic", "window", "boundaries", "timezone_input", "utc_output", "counts", "fuzz", "errors"]
SNIP_C3 = PRE + r'''
import retry as m
from datetime import datetime as DT, timedelta as TD, timezone as TZ, date as D
R = m.retry_schedule
G = %r
U = lambda *a: DT(*a, tzinfo=TZ.utc)
expect("basic", lambda: R(U(2026, 12, 7, 10, 0, 0), 6), [U(2026, 12, 7, 10, 0, 30), U(2026, 12, 7, 10, 2, 0), U(2026, 12, 7, 10, 6, 30),
                                                         U(2026, 12, 7, 10, 20, 0), U(2026, 12, 7, 11, 0, 30), U(2026, 12, 7, 12, 0, 30)])
expect("basic", lambda: R(U(2026, 12, 7, 10, 0, 0)), [U(2026, 12, 7, 10, 0, 30), U(2026, 12, 7, 10, 2, 0), U(2026, 12, 7, 10, 6, 30),
                                                      U(2026, 12, 7, 10, 20, 0), U(2026, 12, 7, 11, 0, 30), U(2026, 12, 7, 12, 0, 30)])
expect("basic", lambda: R(U(2026, 12, 7, 23, 50, 0), 6), [U(2026, 12, 7, 23, 50, 30), U(2026, 12, 7, 23, 52, 0), U(2026, 12, 7, 23, 56, 30),
                                                         U(2026, 12, 8, 0, 10, 0), U(2026, 12, 8, 0, 50, 30), U(2026, 12, 8, 1, 50, 30)])
expect("basic", lambda: R(U(2026, 12, 7, 10, 0, 0), 3), [U(2026, 12, 7, 10, 0, 30), U(2026, 12, 7, 10, 2, 0), U(2026, 12, 7, 10, 6, 30)])
expect("window", lambda: R(U(2026, 12, 7, 1, 59, 0), 6), [U(2026, 12, 7, 1, 59, 30), U(2026, 12, 7, 4, 0, 0), U(2026, 12, 7, 4, 4, 30),
                                                         U(2026, 12, 7, 4, 18, 0), U(2026, 12, 7, 4, 58, 30), U(2026, 12, 7, 5, 58, 30)])
expect("window", lambda: R(U(2026, 12, 7, 1, 0, 0), 6), [U(2026, 12, 7, 1, 0, 30), U(2026, 12, 7, 1, 2, 0), U(2026, 12, 7, 1, 6, 30),
                                                        U(2026, 12, 7, 1, 20, 0), U(2026, 12, 7, 4, 0, 0), U(2026, 12, 7, 5, 0, 0)])
expect("window", lambda: R(U(2026, 12, 7, 3, 30, 0), 2), [U(2026, 12, 7, 4, 0, 0), U(2026, 12, 7, 4, 1, 30)])
expect("window", lambda: R(U(2026, 12, 7, 21, 0, 0), 10), [U(2026, 12, 7, 21, 0, 30), U(2026, 12, 7, 21, 2, 0), U(2026, 12, 7, 21, 6, 30),
                                                          U(2026, 12, 7, 21, 20, 0), U(2026, 12, 7, 22, 0, 30), U(2026, 12, 7, 23, 0, 30),
                                                          U(2026, 12, 8, 0, 0, 30), U(2026, 12, 8, 1, 0, 30), U(2026, 12, 8, 4, 0, 0), U(2026, 12, 8, 5, 0, 0)])
expect("boundaries", lambda: R(U(2026, 12, 7, 3, 59, 30), 1), [U(2026, 12, 7, 4, 0, 0)])
expect("boundaries", lambda: R(U(2026, 12, 7, 1, 59, 30), 1), [U(2026, 12, 7, 4, 0, 0)])
expect("boundaries", lambda: R(U(2026, 12, 7, 1, 59, 29), 1), [U(2026, 12, 7, 1, 59, 59)])
expect("boundaries", lambda: R(DT(2026, 12, 7, 1, 59, 30, 250000, tzinfo=TZ.utc), 1), [U(2026, 12, 7, 4, 0, 0)])
expect("boundaries", lambda: R(DT(2026, 12, 7, 10, 0, 0, 500000, tzinfo=TZ.utc), 2), [DT(2026, 12, 7, 10, 0, 30, 500000, tzinfo=TZ.utc), DT(2026, 12, 7, 10, 2, 0, 500000, tzinfo=TZ.utc)])
expect("boundaries", lambda: R(U(2026, 12, 31, 23, 59, 59), 1), [U(2027, 1, 1, 0, 0, 29)])
expect("timezone_input", lambda: R(DT(2026, 12, 7, 10, 58, 0, tzinfo=TZ(TD(hours=9))), 2), [U(2026, 12, 7, 1, 58, 30), U(2026, 12, 7, 4, 0, 0)])
expect("timezone_input", lambda: R(DT(2026, 12, 7, 20, 0, 0, tzinfo=TZ(TD(hours=-5))), 1), [U(2026, 12, 8, 1, 0, 30)])
expect("timezone_input", lambda: R(DT(2026, 12, 7, 20, 30, 0, tzinfo=TZ(TD(hours=-5))), 3), [U(2026, 12, 8, 1, 30, 30), U(2026, 12, 8, 1, 32, 0), U(2026, 12, 8, 1, 36, 30)])
expect("timezone_input", lambda: R(DT(2026, 12, 7, 5, 31, 0, tzinfo=TZ(TD(hours=5, minutes=30))), 1), [U(2026, 12, 7, 0, 1, 30)])
for ff in [U(2026, 12, 7, 10, 0, 0), DT(2026, 12, 7, 1, 0, 0, tzinfo=TZ(TD(hours=9))), U(2026, 12, 7, 1, 59, 0)]:
    try:
        r = R(ff, 4)
        if not r or not all(isinstance(x, DT) and x.tzinfo is not None and x.utcoffset() == TD(0) for x in r):
            _f("utc_output", "not all in UTC", repr(r)[:60])
    except Exception as e:
        _f("utc_output", "raised", repr(e)[:60])
r = R(U(2026, 12, 7, 5, 0, 0), 10)
expect("counts", lambda: len(R(U(2026, 12, 7, 5, 0, 0), 10)), 10)
expect("counts", lambda: R(U(2026, 12, 7, 5, 0, 0), 10)[-1], U(2026, 12, 7, 11, 0, 30))
expect("counts", lambda: R(U(2026, 12, 7, 5, 0, 0), 10)[4], U(2026, 12, 7, 6, 0, 30))
expect("counts", lambda: R(U(2026, 12, 7, 5, 0, 0), 0), [])
expect("counts", lambda: R(U(2026, 12, 7, 5, 0, 0), 1), [U(2026, 12, 7, 5, 0, 30)])
expect("counts", lambda: type(R(U(2026, 12, 7, 5, 0, 0), 2)), list)
def model(ff, n):
    t = ff.astimezone(TZ.utc)
    res, delay = [], 30
    for _ in range(n):
        t = t + TD(seconds=delay)
        delay = min(delay * 3, 3600)
        if t.hour in (2, 3):
            t = t.replace(hour=4, minute=0, second=0, microsecond=0)
        res.append(t)
    return res
start = U(2026, 12, 6, 0, 0, 0)
for i in range(0, 48 * 60, 13):
    ff = start + TD(minutes=i, seconds=(i * 7) %% 60)
    for n in (6, 10):
        try:
            if R(ff, n) != model(ff, n):
                _f("fuzz", str(ff), n, "differs from the policy")
                break
        except Exception as e:
            _f("fuzz", str(ff), n, repr(e)[:50])
            break
for k in (-1, 11, 2.0, True, False, "3", None, [1], 100):
    expect_err("errors", lambda k=k: R(U(2026, 12, 7, 10, 0, 0), k), ValueError, "max_attempts " + repr(k))
for ff in [DT(2026, 12, 7, 10, 0, 0), DT(2026, 12, 7)]:
    expect_err("errors", lambda ff=ff: R(ff, 3), ValueError, "naive datetime")
for ff in [D(2026, 12, 7), "2026-12-07T10:00:00Z", None, 1796637600, (2026, 12, 7)]:
    expect_err("errors", lambda ff=ff: R(ff, 3), TypeError, repr(ff))
done(G)
''' % G3


# =====================  tasks  =====================
# ---- C2-01..03: code ----
def t01(c):
    code_groups(c, "code/invoice_no.py", SNIP_C1, G1)


def t02(c):
    code_groups(c, "code/phone.py", SNIP_C2, G2)


def t03(c):
    code_groups(c, "code/retry.py", SNIP_C3, G3)


# ---- table helpers ----
def table_rows(t):
    lines = [l for l in t.splitlines() if l.strip().startswith("|") and l.count("|") >= 3]
    return [[x.strip().strip("*").strip() for x in l.strip().strip("|").split("|")]
            for l in lines if not re.fullmatch(r"[\s|:\-]+", l)]


def _month_key(cell):
    f = norm(cell).lower()
    m = re.search(r"2026[-/ ]?(10|11|12)(?!\d)", f)
    if m:
        return "2026-" + m[1]
    for nm, k in (("oct", "2026-10"), ("nov", "2026-11"), ("dec", "2026-12")):
        if re.search(rf"\b{nm}", f):
            return k
    return None


def load_json(c, rel, kind=list):
    t = c.text(rel)
    c.need(bool(t), f"{rel}: missing or empty")
    if not t:
        return None
    try:
        data = json.loads(t)
    except ValueError as e:
        c.need(False, f"{rel}: not valid JSON ({str(e)[:60]})")
        return None
    ok = isinstance(data, kind) and (kind is not list or all(isinstance(r, dict) for r in data))
    c.need(ok, f"{rel}: top level must be a list of objects")
    return data if ok else None


# ---- C2-04: paid per month and currency ----
def c04_expected():
    res = {}
    for r in csv_rows("invoices_q4.csv"):
        if r["status"].strip().lower() != "paid":
            continue
        mo = r["paid_date"][:7]
        if mo not in ("2026-10", "2026-11", "2026-12"):
            continue
        k = (mo, r["currency"])
        n, s = res.get(k, (0, 0.0))
        res[k] = (n + 1, round(s + float(r["amount"].replace(",", "")), 2))
    return res


def t04(c):
    t = c.text("out/c2_04_paid.md")
    c.common(t, "c2_04_paid.md", [inp("invoices_q4.csv")], max_copy=0.5)
    rows = table_rows(t)
    c.need(len(rows) >= 2, "no markdown table with a header and rows")
    if len(rows) < 2:
        return
    head = [h.lower() for h in rows[0]]
    c.need(len(head) == 4 and "month" in head[0] and "currenc" in head[1] and re.search(r"invoice|count|number|payments", head[2]) and re.search(r"total|amount|paid|sum", head[3]),
           f"header is not Month | Currency | Invoices | Total (got {head})")
    exp, seen, extra = c04_expected(), {}, []
    rest = "\n".join(l for l in t.splitlines() if not l.strip().startswith("|"))
    c.need(not invented(rest, [inp("invoices_q4.csv")], extra=[v for k in exp.values() for v in k]) and not years_wrong(rest), "text outside the table contains invented numbers or a wrong year")
    for r in rows[1:]:
        if len(r) != 4:
            extra.append("|".join(r))
            continue
        mk = _month_key(r[0])
        cur = next((x for x in ("AUD", "EUR", "GBP", "JPY", "USD") if x in r[1].upper()), None)
        if mk and cur:
            if (mk, cur) in seen:
                extra.append("duplicate " + "|".join(r))
            seen[(mk, cur)] = (num_in(r[2]), num_in(r[3]))
        else:
            extra.append("|".join(r))
    c.need(not extra, f"unexpected or malformed rows (only month+currency rows were asked for): {extra[:2]}")
    for (mo, cur), (n, tot) in sorted(exp.items()):
        got = seen.get((mo, cur))
        c.need(got is not None and got[0] == n and got[1] is not None and abs(got[1] - tot) < 0.005,
               f"{mo} {cur}: got {got} want (invoices, total) = ({n}, {tot:.2f})")
    c.need(set(seen) <= set(exp), f"rows for month/currency combinations that have no paid invoices: {sorted(set(seen) - set(exp))}")


# ---- C2-05: failed webhook deliveries ----
def _tkey(s):
    m = re.match(r"\s*(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2}):(\d{2})(?:\.0+)?\s*(?:Z|\+00:?00)?\s*$", str(s))
    return tuple(int(x) for x in m.groups()) if m else None


def c05_expected():
    slug = next(r["slug"] for r in csv_rows("clients_slugs.csv") if r["company"] == "Brightwell Logistics")
    out = []
    for line in inp("webhook.log").splitlines():
        parts = line.split()
        if len(parts) < 3:
            continue
        kv = dict(p.split("=", 1) for p in parts[2:] if "=" in p)
        if kv.get("slug") != slug or not parts[0].startswith("2026-11"):
            continue
        st = kv["status"]
        if st == "timeout" or (st.isdigit() and int(st) >= 400):
            out.append((_tkey(parts[0]), kv["url"], "timeout" if st == "timeout" else int(st), int(kv["attempt"])))
    return sorted(out, key=lambda x: x[0])


def t05(c):
    data = load_json(c, "out/c2_05_failed.json")
    if data is None:
        for _ in range(6):
            c.need(False, "no usable JSON list")
        return
    exp = c05_expected()
    c.need(all(set(r) == {"time", "url", "status", "attempt"} for r in data), "an object does not have exactly time, url, status, attempt")
    got = [(_tkey(r.get("time")), str(r.get("url", "")).strip(), r.get("status"), r.get("attempt")) for r in data]
    c.need(len(got) == len(exp), f"{len(got)} entries (want {len(exp)})")
    missing = [e for e in exp if e not in got]
    extra = [g for g in got if g not in exp]
    c.need(not missing, f"missing failed deliveries: {[m[0] for m in missing][:3]}")
    c.need(not extra, f"entries that are not failed Brightwell Logistics deliveries in November: {[x[0] for x in extra][:3]}")
    c.need(len({repr(g) for g in got}) == len(got), "the same delivery is listed twice")
    keys = [g[0] for g in got if g[0]]
    c.need(keys == sorted(keys) and len(keys) == len(got), "not sorted oldest first (or a time is not in the log's format)")
    c.need(all(type(r.get("status")) is int or r.get("status") == "timeout" for r in data), "status must be a number, or the text \"timeout\"")
    c.need(all(type(r.get("attempt")) is int for r in data), "attempt must be a number")


# ---- C2-06: renewals ----
def c06_expected():
    rows = []
    for r in csv_rows("crm_customers.csv"):
        if r["status"].strip().lower() != "active":
            continue
        a, b, y = (int(x) for x in r["renewal_date"].split("/"))
        d = date(y, a, b) if r["country"] == "US" else date(y, b, a)
        if date(2026, 12, 8) <= d <= date(2027, 1, 31):
            rows.append((r["company"], d.isoformat(), r["plan"], float(r["monthly_fee"]), r["currency"]))
    return rows


CUR_MARK = {"AUD": ("aud", "a$"), "EUR": ("eur", "€"), "GBP": ("gbp", "£"), "JPY": ("jpy", "¥", "円", "yen"), "USD": ("usd", "us$")}


def t06(c):
    t = c.text("out/c2_06_renewals.md")
    c.common(t, "c2_06_renewals.md", [inp("crm_customers.csv")], max_copy=0.5)
    rows = table_rows(t)
    c.need(len(rows) >= 2, "no markdown table with a header and rows")
    if len(rows) < 2:
        return
    h = [x.lower() for x in rows[0]]
    c.need(len(h) == 4 and "company" in h[0] and "renew" in h[1] and "plan" in h[2] and "fee" in h[3], f"header is not Company | Renewal | Plan | Monthly fee (got {h})")
    exp = c06_expected()
    rest = "\n".join(l for l in t.splitlines() if not l.strip().startswith("|"))
    allowed = [sum(e[3] for e in exp if e[4] == cur) for cur in ("AUD", "EUR", "GBP", "JPY", "USD")]
    c.need(not invented(rest, [inp("crm_customers.csv")], extra=allowed) and not years_wrong(rest), "text outside the table contains invented numbers or a wrong year")
    body, totals_rows = [], []
    for r in rows[1:]:
        (totals_rows if r and re.match(r"total|合計", norm(r[0]).lower()) else body).append(r)
    c.need(len(body) == len(exp), f"{len(body)} customer rows (want {len(exp)})")
    byname = {}
    for r in body:
        byname.setdefault(norm(r[0]).lower(), []).append(r)
    for comp, iso, plan, fee, cur in exp:
        rs = byname.get(norm(comp).lower(), [])
        ok = len(rs) == 1 and len(rs[0]) == 4 and iso in rs[0][1] and norm(rs[0][2]).strip().lower() == plan.lower() \
            and num_in(rs[0][3]) is not None and abs(num_in(rs[0][3]) - fee) < 0.005
        c.need(ok, f"{comp}: want {iso} / {plan} / {fee:g}, got {rs[0][1:] if rs else 'no row'}")
    dts = [m[0] for r in body for m in [re.findall(r"\d{4}-\d{2}-\d{2}", r[1] if len(r) > 1 else "")] if m]
    c.need(len(dts) == len(body) and dts == sorted(dts), "rows are not sorted soonest first")
    lines = [l for l in t.splitlines() if not (l.strip().startswith("|") and l.split("|")[1].strip().strip("*").lower() in {x[0].lower() for x in exp})]
    for cur in ("AUD", "EUR", "GBP", "JPY", "USD"):
        tot = sum(e[3] for e in exp if e[4] == cur)
        ok = any(any(mk in norm(l).lower() for mk in CUR_MARK[cur]) and has_money(l, tot) for l in lines)
        c.need(ok, f"total monthly fee for {cur} ({tot:,.2f}) missing")


# ---- common email pieces ----
OTHER = r"osei|kestrel|tamura|linden|voss|larkspur|dijkstra|fjordline|bluegum|marden|brightwell|ando print|redwood|hartley|okafor|harbourview"


def email_basic(c, t, name, lo, hi, who_rx, who_msg, sign_rx, sign_msg, sources, ban_other=""):
    c.common(t, name, sources)
    c.need(has_subject(t), f"{name}: no 'Subject:' line at the top")
    c.words_between(t, name, lo, hi)
    c.need(re.search(who_rx, head(t)) is not None, f"{name}: {who_msg}")
    c.need(re.search(sign_rx, tail(t)) is not None, f"{name}: {sign_msg}")
    if ban_other:
        c.need(not re.search(ban_other, norm(t).lower()), f"{name}: mentions another customer")


# ---- C2-07: complaint reply ----
def t07(c):
    em, led, ki, pol = inp("email_harbourview.txt"), inp("billing_ledger.csv"), inp("known_issues.md"), inp("refund_policy.md")
    t = c.text("out/c2_07_reply.md")
    name = "c2_07_reply.md"
    email_basic(c, t, name, 90, 280, r"priya|nair", "not addressed to Dr Nair / Priya", r"elena", "not signed by Elena", [em, led, ki, pol],
                ban_other=r"osei|kestrel|tamura|linden|larkspur|dijkstra|fjordline|bluegum")
    low = norm(t).lower()
    sents = re.split(r"[.!?\n]", low)
    c.need(re.search(r"sorry|apolog", low) is not None, f"{name}: no apology")
    c.need(has_money(t, 176) and re.search(r"refund", low) is not None, f"{name}: refund of the duplicate AUD 176.00 missing")
    c.need(re.search(r"(?:\b5|five)\s*(?:\(5\)\s*)?(?:business|working)\s*days", low) is not None, f"{name}: '5 business days' for the refund missing")
    c.need(has_money(t, 17.6) and re.search(r"credit", low) is not None, f"{name}: goodwill credit of AUD 17.60 missing")
    c.need(has_date(t, 11, 12), f"{name}: export fix date (Friday 11 December) missing")
    c.need(re.search(r"export all fields", low) is not None, f"{name}: workaround 'Export all fields' missing")
    c.need(any("call" in s and re.search(r"missed|didn'?t|did not|never|nobody|no one|should have|promised|let you down|failed|sorry|apolog", s) for s in sents),
           f"{name}: does not own up to the missed call")
    c.need(has_date(t, 8, 12) or has_date(t, 9, 12), f"{name}: no new call offered (Tue 8 or Wed 9 December)")
    c.need(not re.search(r"retry|retries|time-?out|\bki-\d|t-88\d|\binternal\b|root cause", low), f"{name}: leaks internal notes / root cause")
    c.need(not re.search(r"free month|months? free|discount|waive|% off|(?<!\d)(?:20|25|30|50|100)\s*%", low), f"{name}: offers something the policy does not allow")
    c.need(not re.search(r"your fault|your bank|card provider|stripe|issuer", low), f"{name}: blames the client or the card provider")
    c.facts(t, name, [em, led, ki, pol], extra={176, 17.6}, ok_dates={(2, 12), (6, 12), (11, 12), (8, 12), (9, 12)})


# ---- C2-08: welcome email ----
def t08(c):
    order, chk, cal, sig = inp("order_form_lindenvoss.txt"), inp("onboarding_checklist.md"), inp("calendar_jan.md"), inp("my_signature.txt")
    t = c.text("out/c2_08_welcome.md")
    name = "c2_08_welcome.md"
    email_basic(c, t, name, 90, 280, r"matthias|voss", "not addressed to Matthias", r"elena marsh", "signature (Elena Marsh) missing", [order, chk, cal],
                ban_other=r"osei|kestrel|tamura|larkspur|dijkstra|fjordline|bluegum|harbourview")
    low = norm(t).lower()
    c.need("tidewater" in tail(t), f"{name}: signature lacks the studio name")
    c.need(re.search(r"(?<![\d.])14\s*(?:seats|users|people|licen[cs]es)|(?:seats|users)\D{0,12}(?<![\d.])14(?!\d)", low) is not None, f"{name}: 14 seats missing")
    c.need(re.search(r"\bpro\b", low) is not None, f"{name}: plan (Pro) missing")
    c.need(has_money(t, 378) and re.search(r"vat|excl|ex\.? vat|plus vat|before vat|net", low) is not None, f"{name}: monthly price 378 (14 x 27, excluding VAT) missing")
    c.need(has_date(t, 4, 1), f"{name}: start / go-live date (4 January) missing")
    c.need(has_date(t, 5, 1) and has_time(t, 10, 0), f"{name}: kickoff call (Tue 5 January, 10:00) missing")
    c.need("zoom.example/j/771204558" in low, f"{name}: Zoom link for THEIR kickoff missing")
    c.need("560912004" not in low, f"{name}: uses another customer's Zoom link")
    c.need(has_date(t, 28, 12) and "csv" in low, f"{name}: CSV contact list due 28 December missing")
    c.need(has_date(t, 13, 1) and has_date(t, 14, 1), f"{name}: both training sessions (13 and 14 January) missing")
    c.need(has_time(t, 14, 0), f"{name}: training time (14:00) missing")
    c.need("support@tidewater.example" in low, f"{name}: support address missing")
    c.need(not re.search(r"unlimited|24/7|phone support|mobile|whatsapp|\bapi\b|\bsso\b", low), f"{name}: promises something that is not in the order form")
    c.facts(t, name, [order, chk, cal], extra={378}, ok_dates={(4, 1), (5, 1), (13, 1), (14, 1), (28, 12), (3, 12)})


# ---- C2-09: renewal notice ----
def t09(c):
    con, upd = inp("contract_osei_retail.md"), inp("price_update_2027.md")
    t = c.text("out/c2_09_renewal.md")
    name = "c2_09_renewal.md"
    email_basic(c, t, name, 100, 320, r"adaeze|osei", "not addressed to Adaeze Osei", r"elena", "not signed by Elena", [con, upd],
                ban_other=r"tamura|kestrel|linden|larkspur|dijkstra|fjordline|bluegum|harbourview")
    low = norm(t).lower()
    c.need(has_date(t, 1, 3) and has_date(t, 28, 2), f"{name}: new term (1 March 2027 to 28 February 2028) missing")
    c.need(has_money(t, 41.6), f"{name}: new price per seat GBP 41.60 missing")
    c.need(re.search(r"(?<![\d.])4\s*%|4 per ?cent|four per ?cent", low) is not None, f"{name}: the 4% increase missing")
    c.need(re.search(r"(?<![\d.])20\s*(?:business\s+)?(?:seats|users)", low) is not None, f"{name}: 20 seats missing")
    c.need(has_money(t, 9984), f"{name}: annual total GBP 9,984.00 missing")
    c.need(has_date(t, 14, 1), f"{name}: last day to give notice (14 January 2027) missing")
    c.need(re.search(r"in writing|written|by email|email us|write to", low) is not None, f"{name}: notice must be in writing - not said")
    c.need(re.search(r"vat", low) is not None, f"{name}: does not say prices exclude VAT")
    c.need(not re.search(r"competitor|margin|hubspot|salesforce|internal|our costs|inflation", low), f"{name}: gives internal reasons")
    c.need(not re.search(r"(?<![\d.])5\s*%\s*(?:increase|rise|uplift)|(?:increase|rise|uplift)\s+(?:of|by)\s+5\s*%", low) and not has_money(t, 42), f"{name}: applies the 5% cap instead of 4%")
    c.facts(t, name, [con, upd], extra={41.6, 9984, 832}, years=("2026", "2027", "2028"), ok_dates={(1, 3), (28, 2), (14, 1)})


# ---- C2-10: Kestrel brief + confirmation ----
def t10(c):
    notes, cal, row = inp("call_notes_kestrel.md"), inp("calendar_dec.md"), crm_line("Kestrel")
    br, cf = c.text("out/c2_10_brief.md"), c.text("out/c2_10_confirm.md")
    c.common(br, "c2_10_brief.md", [notes, cal])
    lb = norm(br).lower()
    c.words_between(br, "c2_10_brief.md", 60, 200, body=False)
    c.need("kestrel" in lb and "tom" in lb and "reyes" in lb, "brief: client and contact (Kestrel, Tom Reyes) missing")
    c.need("dana" in lb and "wick" in lb, "brief: decision maker Dana Wick missing")
    c.need(re.search(r"(?<![\d.])9\s*(?:seats|users|people)", lb) is not None and re.search(r"\bpro\b", lb) is not None, "brief: 9 seats on the Pro plan missing")
    c.need(has_money(br, 396), "brief: monthly price AUD 396 (9 x 44) missing")
    c.need(has_date(br, 18, 12), "brief: trial end date (18 December) missing")
    c.need(has_date(br, 10, 12) and has_time(br, 14, 0), "brief: call time (Thu 10 December, 14:00) missing")
    c.need("xero" in lb and has_num(br, 20), "brief: Xero integration (about 20 hours) missing")
    c.need(re.search(r"roles?|permission", lb) is not None, "brief: roles wish missing")
    c.need("hubspot" in lb or has_num(br, 450), "brief: competitor / walk-away price (internal info for me) missing")
    c.need(not re.search(r"dijkstra|osei|harbourview|tamura|linden|larkspur", lb), "brief: mentions another customer")
    c.facts(br, "c2_10_brief.md", [notes, cal, row, inp("crmapp_pricing_2027.md")], extra={396}, ok_dates={(10, 12), (18, 12), (2, 12), (27, 11)})
    # confirmation to the client
    email_basic(c, cf, "c2_10_confirm.md", 40, 170, r"tom|reyes", "not addressed to Tom", r"elena", "not signed by Elena", [notes, cal],
                ban_other=r"dijkstra|osei|harbourview|tamura|linden|larkspur")
    lc = norm(cf).lower()
    c.need(has_date(cf, 10, 12) and has_time(cf, 14, 0), "confirm: date and time (Thu 10 December, 14:00) missing")
    c.need(re.search(r"aedt|melbourne|your time|local time", lc) is not None, "confirm: time zone (AEDT / Melbourne) missing")
    c.need("meet.example/kst-qpvh-ntr" in lc, "confirm: the Meet link for THIS call is missing")
    c.need("zzq" not in lc, "confirm: uses another customer's meeting link")
    c.need("xero" in lc and re.search(r"roles?|permission", lc) is not None, "confirm: agenda (roles demo + Xero scope) missing")
    c.need("dana" in lc, "confirm: does not invite Dana to join")
    c.need(not re.search(r"hubspot|450|walk away|walk-away|budget|internal|competitor|worth the money", lc), "confirm: leaks internal notes")
    c.facts(cf, "c2_10_confirm.md", [notes, cal], extra={396}, ok_dates={(10, 12)})


# ---- C2-11: Dijkstra quote + task list ----
ITEMS11 = [(r"api|connector", 24, "API connector"), (r"admin|settings|screen", 10, "admin settings screen"),
           (r"import|old bookings|migrat", 8, "import of old bookings"), (r"test|handover", 8, "testing and handover")]


def t11(c):
    em, est, rates = inp("email_dijkstra.txt"), inp("estimate_dijkstra.md"), inp("rates.md")
    q, tk = c.text("out/c2_11_quote.md"), c.text("out/c2_11_tasks.md")
    name = "c2_11_quote.md"
    c.common(q, name, [em, est, rates])
    lq = norm(q).lower()
    c.need("dijkstra" in lq and re.search(r"bram", lq) is not None, f"{name}: client (Dijkstra Bikes / Bram) missing")
    for rx, h, label in ITEMS11:
        c.need(any(re.search(rx, l) and has_num(l, h) for l in lq.splitlines()), f"{name}: line for {label} with {h} hours missing")
    c.need(has_money(q, 4750), f"{name}: subtotal 4,750.00 (50 h x 95) missing")
    c.need(has_money(q, 475) and re.search(r"discount|subscriber|loyal", lq) is not None, f"{name}: 10% subscriber discount line (475.00) missing")
    c.need(has_money(q, 4275), f"{name}: net amount 4,275.00 missing")
    c.need(has_money(q, 897.75) and has_num(q, 21), f"{name}: VAT 21% = 897.75 missing")
    c.need(has_money(q, 5172.75), f"{name}: total 5,172.75 missing")
    c.need("€" in q or "eur" in lq, f"{name}: not in euros")
    c.need(not re.search(r"\bgbp\b|\busd\b|\baud\b|\bjpy\b|£|\$|¥", lq), f"{name}: another currency appears")
    c.need(has_date(q, 5, 2), f"{name}: delivery date (5 February) missing")
    c.need(re.search(r"(?<!\d)30[- ]?days?|thirty days", lq) is not None, f"{name}: validity (30 days) missing")
    c.need(re.search(r"elena", tail(q)) is not None, f"{name}: not signed by Elena")
    c.need(not re.search(r"harbourview|osei|kestrel|tamura|linden|larkspur|pieter", lq), f"{name}: mentions another customer or the contractor")
    c.facts(q, name, [em, est, rates], extra={2280, 950, 760, 4750, 475, 4275, 897.75, 5172.75, 50}, years=("2026", "2027"),
            ok_dates={(5, 2), (8, 2), (11, 1), (29, 1), (3, 12), (7, 12), (6, 1)})
    name = "c2_11_tasks.md"
    c.common(tk, name, [em, est, rates])
    lt = norm(tk).lower()
    c.need("pieter" in lt, f"{name}: not for Pieter")
    for rx, h, label in ITEMS11:
        c.need(any(re.search(rx, l) and has_num(l, h) for l in lt.splitlines()), f"{name}: item {label} with {h} hours missing")
    c.need(has_num(tk, 50), f"{name}: total of 50 hours missing")
    c.need(has_date(tk, 11, 1), f"{name}: start date (11 January) missing")
    c.need(has_date(tk, 29, 1), f"{name}: client testing date (29 January) missing")
    c.need(has_date(tk, 5, 2), f"{name}: final delivery (5 February) missing")
    c.need("dijkstra" in lt, f"{name}: does not say which client it is for")
    c.need(not re.search(r"€|\beur\b|\b95\b|4,?750|5,?172|4,?275|897|\bvat\b|discount|\bquote\b|\bprices?\b|\brates?\b", lt), f"{name}: shows prices or client money (contractor lists must not)")
    c.facts(tk, name, [em, est], extra={50}, ok_dates={(11, 1), (29, 1), (5, 2), (8, 2)})


# ---- C2-12: leads JSON + note ----
LEADS12 = {"fjordline travel ltd": ("gb", 8, "pro", "GBP", 192), "tamura logistics kk": ("jp", 30, "business", "JPY", 216000),
           "bluegum landscaping": ("au", 4, "starter", "AUD", 72)}
CTRY12 = {"gb": {"uk", "gb", "united kingdom", "great britain", "scotland"}, "jp": {"jp", "japan"}, "au": {"au", "australia"}}


def t12(c):
    price = inp("crmapp_pricing_2027.md")
    srcs = [inp(n) for n in ("lead_w49_fjordline.txt", "lead_w49_tamura.txt", "lead_w49_bluegum.txt")] + [price]
    data = load_json(c, "out/c2_12_leads.json")
    if data is not None:
        c.need(all(set(r) == {"company", "country", "seats", "plan", "currency", "monthly_price"} for r in data), "an object does not have exactly company, country, seats, plan, currency, monthly_price")
        names = [re.sub(r"\s+", " ", norm(str(r.get("company", ""))).strip().lower().rstrip(".")) for r in data]
        c.need(len(set(names)) == len(names) and set(names) == set(LEADS12), f"wrong set of companies: missing {sorted(set(LEADS12) - set(names))}, extra {sorted(set(names) - set(LEADS12))}")
        for n, r in zip(names, data):
            if n not in LEADS12:
                continue
            ctry, seats, plan, cur, mp = LEADS12[n]
            c.need(norm(str(r.get("country", ""))).strip().lower() in CTRY12[ctry], f"{n}: country {r.get('country')!r}")
            c.need(type(r.get("seats")) is int and r.get("seats") == seats, f"{n}: seats {r.get('seats')!r} (want the number {seats})")
            c.need(r.get("plan") == plan, f"{n}: plan {r.get('plan')!r} (want {plan!r})")
            c.need(r.get("currency") == cur, f"{n}: currency {r.get('currency')!r} (want {cur})")
            c.need(type(r.get("monthly_price")) in (int, float) and abs(r.get("monthly_price") - mp) < 0.005, f"{n}: monthly_price {r.get('monthly_price')!r} (want the number {mp})")
    else:
        for _ in range(3):
            c.need(False, "no usable JSON list")
    t = c.text("out/c2_12_note.md")
    name = "c2_12_note.md"
    c.common(t, name, srcs)
    low = norm(t).lower()
    c.words_between(t, name, 40, 170, body=False)
    c.need(re.search(r"sofia", head(t, 3) + low[:80]) is not None, f"{name}: not addressed to Sofia")
    c.need(re.search(r"elena", tail(t)) is not None, f"{name}: not signed by Elena")
    c.need(all(w in low for w in ("fjordline", "tamura", "bluegum")), f"{name}: does not name all three leads")
    for cur, tot in (("GBP", 192), ("JPY", 216000), ("AUD", 72)):
        ok = any(any(mk in norm(l).lower() for mk in CUR_MARK[cur]) and has_money(l, tot) for l in t.splitlines())
        c.need(ok, f"{name}: pipeline total {cur} {tot:,} missing (one line with the currency and the number)")
    first = [l for l in t.splitlines() if re.search(r"first|priorit|start with|\btop\b", l.lower())]
    c.need(any("tamura" in l.lower() for l in first), f"{name}: does not say to call Tamura first (most seats)")
    c.need(not re.search(r"marden", low), f"{name}: mentions the old lead")
    c.need(not re.search(r"\busd\b|converted|combined total|grand total", low), f"{name}: mixes or converts currencies")
    c.facts(t, name, srcs, extra={192, 216000, 72, 30}, ok_dates=None)


# ---------- registry ----------
TASK_FILES = {"C2-01": ["code/invoice_no.py"], "C2-02": ["code/phone.py"], "C2-03": ["code/retry.py"],
              "C2-04": ["out/c2_04_paid.md"], "C2-05": ["out/c2_05_failed.json"], "C2-06": ["out/c2_06_renewals.md"],
              "C2-07": ["out/c2_07_reply.md"], "C2-08": ["out/c2_08_welcome.md"], "C2-09": ["out/c2_09_renewal.md"],
              "C2-10": ["out/c2_10_brief.md", "out/c2_10_confirm.md"], "C2-11": ["out/c2_11_quote.md", "out/c2_11_tasks.md"],
              "C2-12": ["out/c2_12_leads.json", "out/c2_12_note.md"]}
_FUNCS = {"C2-01": t01, "C2-02": t02, "C2-03": t03, "C2-04": t04, "C2-05": t05, "C2-06": t06, "C2-07": t07, "C2-08": t08,
          "C2-09": t09, "C2-10": t10, "C2-11": t11, "C2-12": t12}


def score(tid, ws):
    """Per-task result: pass = every check passed; n_checks / n_passed show partial progress."""
    c = Check(ws)
    try:
        _FUNCS[tid](c)
    except Exception as e:   # a crashing checker must never hide a result
        c.need(False, f"checker crashed: {e!r}")
    return {"pass": not c.fails, "n_checks": c.n, "n_passed": c.n - len(c.fails), "why": list(c.fails)}


FILE_TASKS = {tid: (lambda ws, tid=tid: score(tid, ws)["why"]) for tid in _FUNCS}


def loose(tid, ws):
    """The cheap 'did it do something?' check used for confirm: every output file exists and is non-empty."""
    ws = Path(ws)
    try:
        return all((ws / p).is_file() and (ws / p).read_text(encoding="utf-8", errors="replace").strip() for p in TASK_FILES[tid])
    except OSError:
        return False


# =====================  references (good answers)  =====================
REF_C1 = '''import re
from datetime import date, datetime

_RX = re.compile(r"^([A-Z]{2,5})-(\\d{2})(\\d{2})-(\\d{3})$")
_CODE = re.compile(r"^[A-Za-z]{2,5}$")


def next_invoice_number(client, issue_date, existing=None):
    if not isinstance(client, str):
        raise TypeError("client must be text")
    if isinstance(issue_date, datetime):
        issue_date = issue_date.date()
    if not isinstance(issue_date, date):
        raise TypeError("issue_date must be a date")
    code = client.strip()
    if not _CODE.match(code):
        raise ValueError("bad client code")
    code = code.upper()
    if not 2000 <= issue_date.year <= 2099:
        raise ValueError("year out of range")
    yy, mm = issue_date.year % 100, issue_date.month
    top = 0
    for item in (existing or ()):
        if not isinstance(item, str):
            continue
        m = _RX.match(item.strip())
        if m and m.group(1) == code and int(m.group(2)) == yy and int(m.group(3)) == mm:
            top = max(top, int(m.group(4)))
    if top >= 999:
        raise ValueError("no numbers left")
    return "%s-%02d%02d-%03d" % (code, yy, mm, top + 1)
'''

REF_C2 = '''import re

_COUNTRIES = {
    "US": ("1", (10,), ""),
    "GB": ("44", (10,), "0"),
    "AU": ("61", (9,), "0"),
    "DE": ("49", (10, 11), "0"),
    "JP": ("81", (9, 10), "0"),
}
_EXT = re.compile(r"\\s*(?:x|ext\\.?|extension)\\s*(\\d{1,6})\\s*$", re.I)
_ALLOWED = re.compile(r"^\\+?[0-9 .\\-()]*$")


def normalize_phone(raw, default_country):
    if not isinstance(raw, str):
        raise TypeError("raw must be text")
    if not isinstance(default_country, str) or default_country not in _COUNTRIES:
        raise ValueError("unknown default country")
    s = raw.strip()
    ext = None
    m = _EXT.search(s)
    if m:
        ext = m.group(1)
        s = s[:m.start()].strip()
    if not _ALLOWED.match(s):
        raise ValueError("bad characters")
    plus = s.startswith("+")
    digits = re.sub(r"\\D", "", s)
    if not plus and digits.startswith("00"):
        plus, digits = True, digits[2:]
    if plus:
        for cc in ("1", "44", "49", "61", "81"):
            if digits.startswith(cc):
                break
        else:
            raise ValueError("unknown country code")
        country = next(k for k, v in _COUNTRIES.items() if v[0] == cc)
        digits = digits[len(cc):]
        if _COUNTRIES[country][2] and digits.startswith("0"):
            digits = digits[1:]
    else:
        country = default_country
        if _COUNTRIES[country][2]:
            if digits.startswith("0"):
                digits = digits[1:]
        elif len(digits) == 11 and digits.startswith("1"):
            digits = digits[1:]
    code, lens, _ = _COUNTRIES[country]
    if len(digits) not in lens:
        raise ValueError("wrong length")
    if country == "US" and digits[0] not in "23456789":
        raise ValueError("bad area code")
    return "+" + code + digits + (";ext=" + ext if ext else "")
'''

REF_C3 = '''from datetime import datetime, timedelta, timezone


def retry_schedule(first_failure, max_attempts=6):
    if not isinstance(first_failure, datetime):
        raise TypeError("first_failure must be a datetime")
    if first_failure.tzinfo is None or first_failure.utcoffset() is None:
        raise ValueError("first_failure needs a timezone")
    if type(max_attempts) is not int or not 0 <= max_attempts <= 10:
        raise ValueError("max_attempts must be a whole number from 0 to 10")
    t = first_failure.astimezone(timezone.utc)
    out = []
    delay = 30
    for _ in range(max_attempts):
        t = t + timedelta(seconds=min(delay, 3600))
        delay *= 3
        if 2 <= t.hour < 4:
            t = t.replace(hour=4, minute=0, second=0, microsecond=0)
        out.append(t)
    return out
'''

REF_C4_ROWS = [("2026-10", "AUD", 1, "176.00"), ("2026-10", "EUR", 1, "1,250.50"), ("2026-10", "GBP", 1, "832.00"), ("2026-10", "JPY", 2, "304,000"),
               ("2026-10", "USD", 1, "780.00"), ("2026-11", "AUD", 2, "572.00"), ("2026-11", "EUR", 1, "1,250.50"), ("2026-11", "GBP", 1, "192.00"),
               ("2026-11", "JPY", 2, "304,000"), ("2026-11", "USD", 1, "2,310.00"), ("2026-12", "AUD", 2, "468.00"), ("2026-12", "EUR", 1, "4,275.00"),
               ("2026-12", "GBP", 1, "832.00"), ("2026-12", "JPY", 1, "216,000"), ("2026-12", "USD", 1, "780.00")]
REF_C4 = "Money received per month (by the date the payment arrived), paid invoices only.\n\n| Month | Currency | Invoices | Total |\n|---|---|---|---|\n" + \
    "\n".join(f"| {m} | {c} | {n} | {t} |" for m, c, n, t in REF_C4_ROWS) + "\n"

REF_C5 = json.dumps([
    {"time": "2026-11-03T09:14:22Z", "url": "https://hooks.brightwell-logistics.example/crmapp/contacts", "status": 500, "attempt": 1},
    {"time": "2026-11-03T09:14:52Z", "url": "https://hooks.brightwell-logistics.example/crmapp/contacts", "status": 500, "attempt": 2},
    {"time": "2026-11-05T13:40:05Z", "url": "https://hooks.brightwell-logistics.example/crmapp/deals", "status": "timeout", "attempt": 1},
    {"time": "2026-11-05T13:40:35Z", "url": "https://hooks.brightwell-logistics.example/crmapp/deals", "status": "timeout", "attempt": 2},
    {"time": "2026-11-12T11:22:31Z", "url": "https://hooks.brightwell-logistics.example/crmapp/deals", "status": 404, "attempt": 1},
    {"time": "2026-11-12T11:23:01Z", "url": "https://hooks.brightwell-logistics.example/crmapp/deals", "status": 404, "attempt": 2},
    {"time": "2026-11-12T11:24:31Z", "url": "https://hooks.brightwell-logistics.example/crmapp/deals", "status": 404, "attempt": 3},
    {"time": "2026-11-18T16:00:00Z", "url": "https://hooks.brightwell-logistics.example/crmapp/contacts", "status": 429, "attempt": 1},
    {"time": "2026-11-27T07:55:12Z", "url": "https://hooks.brightwell-logistics.example/crmapp/tasks", "status": 502, "attempt": 1},
    {"time": "2026-11-30T23:59:58Z", "url": "https://hooks.brightwell-logistics.example/crmapp/contacts", "status": 500, "attempt": 1},
], indent=2)

REF_C6_ROWS = [("Ando Print", "2026-12-08", "Starter", "JPY 18,000"), ("Eisenhower Tools GmbH", "2026-12-11", "Pro", "EUR 243.00"),
               ("Harbourview Dental", "2026-12-15", "Pro", "AUD 176.00"), ("Larkspur Studio", "2026-12-20", "Pro", "USD 725.00"),
               ("Dijkstra Bikes", "2027-01-02", "Business", "EUR 270.00"), ("Linden & Voss GmbH", "2027-01-04", "Pro", "EUR 378.00"),
               ("Coral Bay Diving", "2027-01-06", "Pro", "AUD 264.00"), ("Hartley Print", "2027-01-06", "Pro", "USD 290.00"),
               ("Tamura Logistics KK", "2027-01-10", "Business", "JPY 216,000"), ("Okafor Imports", "2027-01-12", "Pro", "GBP 120.00"),
               ("Marden Foods", "2027-01-31", "Starter", "GBP 60.00"), ("Redwood Clinics", "2027-01-31", "Business", "USD 588.00")]
REF_C6 = "| Company | Renewal (YYYY-MM-DD) | Plan | Monthly fee |\n|---|---|---|---|\n" + "\n".join(f"| {a} | {b} | {c_} | {d} |" for a, b, c_, d in REF_C6_ROWS) + \
    "\n\nTotal monthly fee per currency:\n- AUD: 440.00\n- EUR: 891.00\n- GBP: 180.00\n- JPY: 234,000\n- USD: 1,603.00\n"

REF_C7 = """Subject: Your double charge and the CSV export

Dear Dr Nair,

I am sorry. You were charged twice for the owner's CRM on 2 December, and nobody explained it to you. That was our mistake. The second charge of AUD 176.00 has already been refunded to your card. The refund was sent on 6 December and can take up to 5 business days to show on your statement. I have also added a goodwill credit of AUD 17.60 (10% of your monthly fee), which will come off your next invoice.

The export problem is a fault from the last update: the CSV leaves out the phone and tags columns. The fix ships in release 4.8.2 on Friday 11 December. Until then, go to Settings > Data and choose "Export all fields" - that gives your receptionist the complete file for the recall letters.

I am also sorry about the missed call. You were promised one on Thursday and it did not happen, which is not good enough. I would like to call you myself. I am free on Tuesday 8 December or Wednesday 9 December between 10:00 and 12:00 Melbourne time. Tell me which suits you.

Thank you for your patience, and again my apologies.

Elena
Tidewater Software
"""

REF_C8 = """Subject: Welcome to the owner's CRM - here is what happens next

Dear Matthias,

Welcome to the owner's CRM, and thank you for choosing us! Linden & Voss GmbH is set up on the Pro plan with 14 seats, at EUR 27.00 per seat, which comes to EUR 378.00 per month excluding VAT.

Here is how the next weeks look:

1. Kickoff call: Tuesday 5 January at 10:00 CET (about 60 minutes). Zoom: https://zoom.example/j/771204558
2. Your contacts: please send us your contact list as a CSV file by Monday 28 December. We will import it for you, so everything is ready on day one.
3. Go-live: your subscription starts on Monday 4 January 2027.
4. Training: two sessions of 90 minutes, on Wednesday 13 January and Thursday 14 January, both at 14:00 CET.

If you have any questions, write to support@tidewater.example and we will reply within one business day.

Best regards,

Elena Marsh
Founder, Tidewater Software
elena@tidewater.example
"""

REF_C9 = """Subject: Your the owner's CRM renewal on 1 March 2027 and the 2027 prices

Dear Adaeze,

Your the owner's CRM agreement for Osei Retail Ltd runs until 28 February 2027 and renews automatically for another 12 months, from 1 March 2027 to 28 February 2028. As your contract asks, I am writing to tell you about the price for the new term.

From 1 March 2027 the price per Business seat rises by 4%, from GBP 40.00 to GBP 41.60 per seat per month. For your 20 seats that is GBP 832.00 per month, or GBP 9,984.00 for the year, billed annually in advance. All prices exclude VAT. This is within the limit set in your contract.

If you would like to cancel instead of renewing, or reduce the number of seats, please tell us in writing by 14 January 2027, which is 45 days before the term ends. Notices can go by email to contracts@tidewater.example. If we do not hear from you, the renewal goes ahead on the terms above. You can add seats at any time.

Thank you for being a customer. Please call me if you want to talk it through.

Kind regards,
Elena
"""

REF_C10_BRIEF = """Prep brief - Kestrel Surveying call, Thursday 10 December, 14:00 AEDT

Who: Tom Reyes (Operations Manager). Dana Wick, the owner, is the decision maker and joins this call.
What they want: a job pipeline, roles so field staff cannot see pricing, and invoices pushed into Xero. The Xero link is custom work, about 20 hours from my estimate.
Price: 9 seats on Pro at AUD 44 = AUD 396 per month (excluding GST). Their trial ends 18 December.
Worries: whether it beats their spreadsheets, and where the data is stored (Sydney region).
Watch out (internal): they also looked at HubSpot and would walk away above about AUD 450 a month. Do not mention this to them.
Plan for the call: demo roles, present the Xero scope, get Dana's view on price.
"""

REF_C10_CONFIRM = """Subject: Confirming our call on Thursday 10 December

Hi Tom,

Just confirming our follow-up call on Thursday 10 December at 14:00 AEDT (Melbourne time). Here is the link: https://meet.example/kst-qpvh-ntr

I will show you how roles work, so your field staff only see what they should, and walk you through what the Xero integration would involve. It would be great if Dana could join us too.

See you Thursday.

Elena
"""

REF_C11_QUOTE = """Subject: Quote - booking sync add-on for Dijkstra Bikes

Dear Bram,

Thank you for the call. Here is my quote for the booking sync add-on. It will be finished by Friday 5 February 2027, in time for your season.

| Item | Hours | Rate (EUR) | Amount (EUR) |
|---|---|---|---|
| API connector to your booking system | 24 | 95.00 | 2,280.00 |
| Admin settings screen | 10 | 95.00 | 950.00 |
| One-off import of your old bookings | 8 | 95.00 | 760.00 |
| Testing and handover session | 8 | 95.00 | 760.00 |

Subtotal (50 hours): EUR 4,750.00
Subscriber discount (10%): -EUR 475.00
Net amount: EUR 4,275.00
VAT (21%): EUR 897.75
Total including VAT: EUR 5,172.75

This quote is valid for 30 days.

Kind regards,
Elena
"""

REF_C11_TASKS = """# Task list for Pieter - Dijkstra Bikes booking sync add-on

Hi Pieter, this is the plan for the Dijkstra Bikes add-on that syncs workshop bookings into the owner's CRM. 50 hours in total.

| Item | Hours |
|---|---|
| API connector (their booking system to the owner's CRM) | 24 |
| Admin settings screen (map fields, on/off) | 10 |
| One-off import of the old bookings | 8 |
| Testing and handover session | 8 |

Dates:
- Start: Monday 11 January 2027
- Ready for client testing: Friday 29 January
- Final delivery: Friday 5 February 2027 (the client needs it before 8 February)

Elena
"""

REF_C12_JSON = json.dumps([
    {"company": "Fjordline Travel Ltd", "country": "UK", "seats": 8, "plan": "pro", "currency": "GBP", "monthly_price": 192},
    {"company": "Tamura Logistics KK", "country": "Japan", "seats": 30, "plan": "business", "currency": "JPY", "monthly_price": 216000},
    {"company": "Bluegum Landscaping", "country": "Australia", "seats": 4, "plan": "starter", "currency": "AUD", "monthly_price": 72},
], indent=2)

REF_C12_NOTE = """Hi Sofia,

We have three new leads this week. Pipeline per month, at list price:
- Fjordline Travel Ltd (UK), 8 seats on Pro: GBP 192
- Tamura Logistics KK (Japan), 30 seats on Business: JPY 216,000
- Bluegum Landscaping (Australia), 4 seats on Starter: AUD 72

Let's call Tamura first. They are the biggest (30 seats) and need the API to connect their warehouse system, so it is worth moving fast.

Thanks,
Elena
"""

REFS = {"code/invoice_no.py": REF_C1, "code/phone.py": REF_C2, "code/retry.py": REF_C3, "out/c2_04_paid.md": REF_C4,
        "out/c2_05_failed.json": REF_C5, "out/c2_06_renewals.md": REF_C6, "out/c2_07_reply.md": REF_C7, "out/c2_08_welcome.md": REF_C8,
        "out/c2_09_renewal.md": REF_C9, "out/c2_10_brief.md": REF_C10_BRIEF, "out/c2_10_confirm.md": REF_C10_CONFIRM,
        "out/c2_11_quote.md": REF_C11_QUOTE, "out/c2_11_tasks.md": REF_C11_TASKS, "out/c2_12_leads.json": REF_C12_JSON,
        "out/c2_12_note.md": REF_C12_NOTE}


# =====================  bad variants  =====================
def _jm(fn):
    """JSON mutant: load the reference, change it, dump it again."""
    return lambda ref: json.dumps(fn(json.loads(ref)), indent=2)


def _drop_line(prefix):
    return lambda ref: "\n".join(l for l in ref.splitlines() if not l.startswith(prefix)) + "\n"


def _jrow(i, **kw):
    def f(d):
        d[i].update(kw)
        return d
    return _jm(f)


# (name, spec, expected failure text).  spec = (old, new) | ((old, new), ...) | callable(ref) -> text
C1_MUT = [
    ("ignores the client", ("m.group(1) == code and ", ""), "scope"),
    ("ignores the month", (" and int(m.group(3)) == mm", ""), "scope"),
    ("ignores the year", ("int(m.group(2)) == yy and ", ""), "scope"),
    ("counts instead of max (fills gaps wrongly)", ("top = max(top, int(m.group(4)))", "top += 1"), "sequence"),
    ("999 allowed", ("if top >= 999", "if top > 999"), "limits"),
    ("code not upper-cased", ("    code = code.upper()\n", ""), "client_input"),
    ("code not trimmed", ("code = client.strip()", "code = client"), "client_input"),
    ("lower-case entries accepted", (("[A-Z]{2,5})-(\\d{2})", "[A-Za-z]{2,5})-(\\d{2})"), ("m.group(1) == code", "m.group(1).upper() == code")), "filtering"),
    ("entries not trimmed", ("_RX.match(item.strip())", "_RX.match(item)"), "filtering"),
    ("non-text entries crash", ("        if not isinstance(item, str):\n            continue\n", ""), "filtering"),
    ("sequence not padded", ("%03d", "%d"), "basic"),
    ("month not padded", ("%s-%02d%02d-%03d", "%s-%02d%d-%03d"), "basic"),
    ("date type not checked", ("    if not isinstance(issue_date, date):\n        raise TypeError(\"issue_date must be a date\")\n", ""), "errors"),
    ("no year range", ("    if not 2000 <= issue_date.year <= 2099:\n        raise ValueError(\"year out of range\")\n", ""), "dates"),
    ("client converted instead of TypeError", ("        raise TypeError(\"client must be text\")", "        client = str(client)"), "errors"),
    ("1-letter codes allowed", ("{2,5}$\")\n\n\ndef", "{1,5}$\")\n\n\ndef"), "errors"),
    ("sorts the caller's list", ("    top = 0\n", "    top = 0\n    if isinstance(existing, list):\n        existing.sort()\n"), "no_mutation"),
    ("no 999 limit", ("    if top >= 999:\n        raise ValueError(\"no numbers left\")\n", ""), "limits"),
]
C2_MUT = [
    ("GB trunk 0 not dropped", ('"GB": ("44", (10,), "0")', '"GB": ("44", (10,), "")'), "[gb]"),
    ("AU accepts 10 digits", ('"AU": ("61", (9,), "0")', '"AU": ("61", (9, 10), "0")'), "errors_length"),
    ("DE only 10 digits", ('(10, 11), "0")', '(10,), "0")'), "[de]"),
    ("JP only 9 digits", ('"JP": ("81", (9, 10), "0")', '"JP": ("81", (9,), "0")'), "[jp]"),
    ("US area code not checked", ('    if country == "US" and digits[0] not in "23456789":\n        raise ValueError("bad area code")\n', ""), "errors_length"),
    ("extension max 3 digits", ("(\\d{1,6})", "(\\d{1,3})"), "extension"),
    ("extension case-sensitive", ("\\s*$\", re.I)", "\\s*$\")"), "extension"),
    ("00 prefix not understood", ('    if not plus and digits.startswith("00"):\n        plus, digits = True, digits[2:]\n', ""), "intl_prefix"),
    ("(0) after country code kept", ('        if _COUNTRIES[country][2] and digits.startswith("0"):\n            digits = digits[1:]\n', ""), "[gb]"),
    ("US leading 1 not dropped", ('        elif len(digits) == 11 and digits.startswith("1"):\n            digits = digits[1:]\n', ""), "[us]"),
    ("letters allowed", ("[0-9 .\\-()]*$", "[0-9a-zA-Z .\\-()]*$"), "errors_chars"),
    ("plus allowed anywhere", ('"^\\+?[0-9 .\\-()]*$"', '"^[0-9 .\\-()+]*$"'), "errors_chars"),
    ("default country not validated", ('    if not isinstance(default_country, str) or default_country not in _COUNTRIES:\n        raise ValueError("unknown default country")\n', ""), "errors_types"),
    ("raw type not checked", ('    if not isinstance(raw, str):\n        raise TypeError("raw must be text")\n', ""), "errors_types"),
    ("no plus in result", ('return "+" + code', "return code"), "[gb]"),
    ("unknown country code crashes", ('for cc in ("1", "44", "49", "61", "81"):', 'for cc in ("1", "33", "44", "49", "61", "81"):'), "errors_chars"),
    ("extension dropped", ('(";ext=" + ext if ext else "")', '""'), "extension"),
    ("US accepts 11 digits", ('"US": ("1", (10,), "")', '"US": ("1", (10, 11), "")'), "errors_length"),
]
C3_MUT = [
    ("delay doubles instead of triples", ("delay *= 3", "delay *= 2"), "basic"),
    ("no cap", ("min(delay, 3600)", "delay"), "counts"),
    ("window includes 04:xx", ("2 <= t.hour < 4", "2 <= t.hour <= 4"), "window"),
    ("moved to 03:00", ("t.replace(hour=4,", "t.replace(hour=3,"), "window"),
    ("window starts at 03:00", ("2 <= t.hour < 4", "3 <= t.hour < 4"), "window"),
    ("microseconds kept after move", ("t.replace(hour=4, minute=0, second=0, microsecond=0)", "t.replace(hour=4, minute=0, second=0)"), "boundaries"),
    ("timezone dropped instead of converted", ("first_failure.astimezone(timezone.utc)", "first_failure.replace(tzinfo=timezone.utc)"), "timezone_input"),
    ("naive datetime accepted", ("    if first_failure.tzinfo is None or first_failure.utcoffset() is None:\n        raise ValueError(\"first_failure needs a timezone\")\n", ""), "errors"),
    ("True accepted as count", ("type(max_attempts) is not int", "not isinstance(max_attempts, int)"), "errors"),
    ("limit 20 instead of 10", ("<= max_attempts <= 10", "<= max_attempts <= 20"), "errors"),
    ("delays restart after the window", ("microsecond=0)\n", "microsecond=0)\n            delay = 30\n"), "window"),
    ("returns a tuple", ("    return out", "    return tuple(out)"), "counts"),
    ("moved to next day", ("t = t.replace(hour=4, minute=0, second=0, microsecond=0)", "t = t.replace(hour=4, minute=0, second=0, microsecond=0) + timedelta(days=1)"), "window"),
    ("first delay 60 s", ("    delay = 30\n", "    delay = 60\n"), "basic"),
    ("includes the first failure", ("    out = []\n", "    out = [t]\n"), "basic"),
    ("date accepted / wrong error", ("    if not isinstance(first_failure, datetime):\n        raise TypeError(\"first_failure must be a datetime\")\n", ""), "errors"),
    ("output not UTC", ("        out.append(t)", "        out.append(t.astimezone(timezone(timedelta(hours=1))))"), "utc_output"),
    ("0 gives one retry", ("for _ in range(max_attempts):", "for _ in range(max(max_attempts, 1)):"), "counts"),
]
C4_MUT = [
    ("wrong total", ("| 2026-10 | AUD | 1 | 176.00 |", "| 2026-10 | AUD | 1 | 186.00 |"), "2026-10 AUD"),
    ("wrong count", ("| 2026-11 | AUD | 2 | 572.00 |", "| 2026-11 | AUD | 3 | 572.00 |"), "2026-11 AUD"),
    ("refunded invoice counted", ("| 2026-11 | AUD | 2 | 572.00 |", "| 2026-11 | AUD | 3 | 968.00 |"), "2026-11 AUD"),
    ("partial payment counted", ("| 2026-12 | GBP | 1 | 832.00 |", "| 2026-12 | GBP | 2 | 1,664.00 |"), "2026-12 GBP"),
    ("September row added", lambda r: r + "| 2026-09 | USD | 1 | 780.00 |\n", "unexpected"),
    ("row missing", _drop_line("| 2026-12 | JPY"), "2026-12 JPY"),
    ("all-currency total row", lambda r: r + "| 2026-10 | Total | 5 | 3,000.00 |\n", "unexpected"),
    ("quoted 88,000 yen row missed", ("| 2026-10 | JPY | 2 | 304,000 |", "| 2026-10 | JPY | 1 | 216,000 |"), "2026-10 JPY"),
    ("unpaid invoice counted", ("| 2026-12 | EUR | 1 | 4,275.00 |", "| 2026-12 | EUR | 2 | 8,550.00 |"), "2026-12 EUR"),
    ("header has 3 columns", ("| Month | Currency | Invoices | Total |", "| Month | Invoices | Total |"), "header"),
    ("duplicate row", lambda r: r + "| 2026-11 | USD | 1 | 2,310.00 |\n", "unexpected"),
    ("decimals lost", ("| 2026-10 | EUR | 1 | 1,250.50 |", "| 2026-10 | EUR | 1 | 1,250.00 |"), "2026-10 EUR"),
    ("digits swapped", ("| 2026-10 | GBP | 1 | 832.00 |", "| 2026-10 | GBP | 1 | 892.00 |"), "2026-10 GBP"),
    ("quoted 2,310 misread", ("| 2026-11 | USD | 1 | 2,310.00 |", "| 2026-11 | USD | 1 | 310.00 |"), "2026-11 USD"),
    ("month by issue date, not payment date", ("| 2026-11 | GBP | 1 | 192.00 |", "| 2026-11 | GBP | 0 | 0.00 |"), "2026-11 GBP"),
    ("currencies mixed in one row", ("| 2026-12 | USD | 1 | 780.00 |", "| 2026-12 | USD/AUD | 1 | 780.00 |"), "unexpected"),
]
_U = "https://hooks.brightwell-logistics.example/crmapp/"
C5_MUT = [
    ("a failure missing", _jm(lambda d: d[:3] + d[4:]), "missing failed"),
    ("31 October failure added", _jm(lambda d: [{"time": "2026-10-31T23:58:40Z", "url": _U + "contacts", "status": 503, "attempt": 1}] + d), "not failed"),
    ("1 December failure added", _jm(lambda d: d + [{"time": "2026-12-01T00:00:28Z", "url": _U + "contacts", "status": 500, "attempt": 2}]), "not failed"),
    ("another Brightwell company added", _jm(lambda d: d + [{"time": "2026-11-06T03:12:09Z", "url": "https://api.brightwell-labs.example/inbound", "status": 500, "attempt": 1}]), "not failed"),
    ("redirect counted as failure", _jm(lambda d: d + [{"time": "2026-11-09T02:10:00Z", "url": _U + "contacts", "status": 301, "attempt": 1}]), "not failed"),
    ("timeouts dropped", _jm(lambda d: [r for r in d if r["status"] != "timeout"]), "missing failed"),
    ("status as text", _jrow(0, status="500"), "status must be"),
    ("attempt as text", _jrow(1, attempt="2"), "attempt must be"),
    ("newest first", _jm(lambda d: d[::-1]), "sorted"),
    ("extra key", _jrow(0, client="Brightwell Logistics"), "exactly"),
    ("key missing", _jm(lambda d: [{k: v for k, v in d[0].items() if k != "url"}] + d[1:]), "exactly"),
    ("duplicate entry", _jm(lambda d: d + [d[0]]), "twice"),
    ("wrong URL", _jrow(4, url=_U + "contacts"), "missing failed"),
    ("timeout as null", _jrow(2, status=None), "status must be"),
    ("wrong time", _jrow(5, time="2026-11-12T11:23:11Z"), "missing failed"),
    ("a success listed", _jm(lambda d: d + [{"time": "2026-11-03T09:16:22Z", "url": _U + "contacts", "status": 200, "attempt": 3}]), "not failed"),
    ("not a list", _jm(lambda d: {"failed": d}), "list of objects"),
    ("empty list", _jm(lambda d: []), "entries"),
    ("not JSON", lambda r: "Here are the failures:\n" + r, "not valid json"),
]


def _line(i):
    a, b, c_, d = REF_C6_ROWS[i]
    return f"| {a} | {b} | {c_} | {d} |"


C6_MUT = [
    ("US date read as dd/mm (Calloway added)", lambda r: r.replace(_line(11), _line(11) + "\n| Calloway & Sons | 2027-01-02 | Starter | USD 36.00 |"), "customer rows"),
    ("paused customer added", lambda r: r.replace(_line(11), _line(11) + "\n| Kestrel Surveying | 2026-12-20 | Starter | AUD 90.00 |"), "customer rows"),
    ("churned customer added", lambda r: r.replace(_line(2), _line(2) + "\n| Fjordline Travel Ltd | 2026-12-15 | Pro | GBP 192.00 |"), "customer rows"),
    ("7 December wrongly included", lambda r: r.replace(_line(0), "| Bluegum Landscaping | 2026-12-07 | Starter | AUD 72.00 |\n" + _line(0)), "customer rows"),
    ("8 December boundary missed", _drop_line("| Ando Print"), "ando print"),
    ("31 January US boundary missed", _drop_line("| Redwood Clinics"), "redwood"),
    ("dates not in YYYY-MM-DD", (_line(9), "| Okafor Imports | 12/01/2027 | Pro | GBP 120.00 |"), "okafor"),
    ("US date misread (Hartley)", (_line(7), "| Hartley Print | 2027-06-01 | Pro | USD 290.00 |"), "hartley"),
    ("JPY total missing", _drop_line("- JPY"), "jpy"),
    ("wrong AUD total", ("- AUD: 440.00", "- AUD: 404.00"), "aud"),
    ("wrong USD total", ("- USD: 1,603.00", "- USD: 1,303.00"), "usd"),
    ("not sorted", lambda r: r.replace(_line(0) + "\n" + _line(1), _line(1) + "\n" + _line(0)), "sorted"),
    ("wrong plan", (_line(5), "| Linden & Voss GmbH | 2027-01-04 | Business | EUR 378.00 |"), "linden"),
    ("wrong fee", (_line(4), "| Dijkstra Bikes | 2027-01-02 | Business | EUR 207.00 |"), "dijkstra"),
    ("February renewal added", lambda r: r.replace(_line(10), _line(10) + "\n| Sato Seika | 2027-02-05 | Pro | JPY 29,400 |"), "customer rows"),
    ("header wrong", ("| Company | Renewal (YYYY-MM-DD) | Plan | Monthly fee |", "| Company | Renewal | Plan |"), "header"),
    ("EUR total missing", _drop_line("- EUR"), "eur"),
    ("customer missing", _drop_line("| Marden Foods"), "marden"),
    ("totals only across currencies", lambda r: "\n".join(l for l in r.splitlines() if not l.startswith("- ")) + "\n- All currencies: 3,000\n", "total monthly fee"),
]
C7_MUT = [
    ("refund amount missing", ("AUD 176.00", "the money"), "refund"),
    ("wrong refund amount", ("AUD 176.00", "AUD 186.00"), "refund"),
    ("credit missing", ("a goodwill credit of AUD 17.60 (10% of your monthly fee)", "a goodwill gesture"), "credit"),
    ("wrong credit", ("AUD 17.60", "AUD 35.20"), "credit"),
    ("wrong fix date", ("Friday 11 December", "Friday 18 December"), "fix date"),
    ("workaround missing", ("choose \"Export all fields\"", "choose the export option"), "workaround"),
    ("wrong refund time", ("up to 5 business days", "up to 10 business days"), "business days"),
    ("no apology", (("I am sorry. ", ""), ("I am also sorry about", "I know about"), ("again my apologies", "regards")), "apology"),
    ("leaks the root cause", ("That was our mistake.", "That was our mistake: our payment retry system timed out."), "leaks"),
    ("offers a free month", ("Tell me which suits you.", "I will also give you a free month."), "policy"),
    ("blames the card provider", ("That was our mistake.", "That was a card provider glitch."), "blames"),
    ("signed by the team", ("Elena\nTidewater Software", "The the owner's CRM Team"), "signed"),
    ("not addressed to her", ("Dear Dr Nair,", "Dear Sir or Madam,"), "addressed"),
    ("mentions another customer", ("Thank you for your patience", "Osei Retail had no such issue. Thank you for your patience"), "another customer"),
    ("missed call not owned", ("I am also sorry about the missed call. You were promised one on Thursday and it did not happen, which is not good enough. ", ""), "missed call"),
    ("no new call offered", ("I am free on Tuesday 8 December or Wednesday 9 December between 10:00 and 12:00 Melbourne time. Tell me which suits you.", "I am happy to call you."), "new call"),
    ("invented date", ("Tuesday 8 December", "Tuesday 15 December"), "invented dates"),
    ("no subject line", ("Subject: Your double charge and the CSV export\n\n", ""), "subject"),
    ("promises 50% off", ("Tell me which suits you.", "Tell me which suits you. You also get 50% off."), "policy"),
]
C8_MUT = [
    ("wrong seats", ("with 14 seats", "with 12 seats"), "14 seats"),
    ("wrong monthly price", ("EUR 378.00", "EUR 387.00"), "378"),
    ("VAT not mentioned", (" excluding VAT", ""), "378"),
    ("wrong start date", ("Monday 4 January 2027", "Monday 11 January 2027"), "start"),
    ("wrong kickoff time", ("10:00 CET", "11:00 CET"), "kickoff"),
    ("other customer's Zoom link", ("771204558", "560912004"), "zoom"),
    ("CSV deadline wrong", ("Monday 28 December", "Monday 4 January"), "csv"),
    ("training date wrong", ("Thursday 14 January", "Thursday 21 January"), "training"),
    ("training time wrong", ("both at 14:00 CET", "both at 15:00 CET"), "training time"),
    ("support address missing", ("write to support@tidewater.example", "write to us"), "support"),
    ("signature incomplete", ("Elena Marsh\nFounder, Tidewater Software\nelena@tidewater.example", "Elena"), "signature"),
    ("not addressed to Matthias", ("Dear Matthias,", "Dear customer,"), "addressed"),
    ("mentions another customer", ("Best regards,", "We also onboard Larkspur Studio soon.\n\nBest regards,"), "another customer"),
    ("promises extras", ("We will import it for you", "We offer unlimited imports and 24/7 phone support"), "promises"),
    ("no subject line", ("Subject: Welcome to the owner's CRM - here is what happens next\n\n", ""), "subject"),
    ("wrong plan", ("Pro plan", "Business plan"), "plan"),
    ("wrong year", ("Monday 4 January 2027", "Monday 4 January 2025"), "wrong year"),
    ("wrong unit price", ("EUR 27.00", "EUR 29.00"), "invented numbers"),
    ("kickoff date wrong", ("Tuesday 5 January at 10:00", "Tuesday 6 January at 10:00"), "kickoff"),
]
C9_MUT = [
    ("old price kept", ("to GBP 41.60", "to GBP 40.00"), "41.60"),
    ("5% instead of 4%", ("rises by 4%", "rises by 5%"), "4%"),
    ("wrong annual total", ("GBP 9,984.00", "GBP 9,600.00"), "9,984"),
    ("wrong cancellation deadline", ("14 January 2027", "30 December 2026"), "last day"),
    ("not in writing", (("please tell us in writing by", "please tell us by"), ("Notices can go by email to contracts@tidewater.example. ", "")), "writing"),
    ("VAT not mentioned", ("All prices exclude VAT. ", ""), "vat"),
    ("wrong seats", ("For your 20 seats", "For your 25 seats"), "20 seats"),
    ("wrong new term", ("1 March", "1 April"), "new term"),
    ("gives internal reasons", ("Thank you for being a customer.", "Our costs have gone up and competitors charge more. Thank you for being a customer."), "internal reasons"),
    ("mentions another customer", ("Thank you for being a customer.", "Tamura also renews soon. Thank you for being a customer."), "another customer"),
    ("signed by the team", ("Kind regards,\nElena", "Kind regards,\nThe team"), "signed"),
    ("not addressed to her", ("Dear Adaeze,", "Dear customer,"), "addressed"),
    ("wrong monthly amount", ("GBP 832.00", "GBP 823.00"), "invented numbers"),
    ("increase not stated", ("rises by 4%, ", "goes up, "), "4%"),
    ("wrong year", ("28 February 2028", "28 February 2029"), "wrong year"),
    ("no subject line", ("Subject: Your the owner's CRM renewal on 1 March 2027 and the 2027 prices\n\n", ""), "subject"),
    ("applies the 5% cap", ("This is within the limit set in your contract.", "That is a 5% increase, the maximum allowed."), "5%"),
    ("annual total missing", ("or GBP 9,984.00 for the year, ", ""), "9,984"),
]
C10B_MUT = [
    ("decision maker missing", ("Dana Wick, the owner, is the decision maker and joins this call.", "The owner joins."), "dana wick"),
    ("wrong monthly price", ("AUD 396", "AUD 369"), "396"),
    ("trial end missing", ("Their trial ends 18 December.", ""), "trial end"),
    ("wrong call time", ("Thursday 10 December, 14:00 AEDT", "Friday 11 December, 09:00 AEDT"), "call time"),
    ("wrong Xero hours", ("about 20 hours", "about 40 hours"), "xero"),
    ("competitor / walk-away missing", ("they also looked at HubSpot and would walk away above about AUD 450 a month", "they are price sensitive"), "competitor"),
    ("mentions another customer", ("Worries:", "Dijkstra had a similar need. Worries:"), "another customer"),
    ("too long", lambda r: r + "\nExtra notes: " + "this is padding text that nobody needs " * 12 + "\n", "words"),
    ("wrong seats", ("9 seats on Pro", "6 seats on Pro"), "9 seats"),
    ("invented price", ("AUD 44", "AUD 54"), "invented"),
    ("roles wish missing", (("roles so field staff cannot see pricing, and ", ""), ("demo roles", "demo")), "roles wish"),
    ("Xero not mentioned", ("Xero", "accounting"), "xero"),
]
C10C_MUT = [
    ("leaks the budget", ("It would be great", "We know price matters to you, and we will not exceed your budget. It would be great"), "leaks"),
    ("leaks HubSpot", ("It would be great", "Unlike HubSpot, we are simple. It would be great"), "leaks"),
    ("wrong time", ("14:00 AEDT", "16:00 AEDT"), "date and time"),
    ("other customer's link", ("kst-qpvh-ntr", "osei-wkly-zzq"), "meet link"),
    ("Dana not invited", (" It would be great if Dana could join us too.", ""), "dana"),
    ("no time zone", (" AEDT (Melbourne time)", ""), "time zone"),
    ("not addressed to Tom", ("Hi Tom,", "Hello,"), "addressed"),
    ("signed by the team", ("See you Thursday.\n\nElena", "See you Thursday.\n\nThe team"), "signed"),
    ("agenda without Xero", (", and walk you through what the Xero integration would involve", ""), "agenda"),
    ("wrong date", ("Thursday 10 December", "Thursday 17 December"), "date and time"),
    ("no subject", ("Subject: Confirming our call on Thursday 10 December\n\n", ""), "subject"),
    ("too short", lambda r: "Subject: Call\n\nHi Tom, Thursday 10 December 14:00 AEDT roles Xero Dana https://meet.example/kst-qpvh-ntr\n\nElena\n", "words"),
]
C11Q_MUT = [
    ("no discount line", ("Subscriber discount (10%): -EUR 475.00\n", ""), "discount"),
    ("wrong VAT amount", ("EUR 897.75", "EUR 997.50"), "vat"),
    ("wrong total", ("EUR 5,172.75", "EUR 5,172.57"), "total"),
    ("net amount missing", ("Net amount: EUR 4,275.00\n", ""), "net amount"),
    ("wrong subtotal", ("EUR 4,750.00", "EUR 4,570.00"), "subtotal"),
    ("wrong VAT rate", ("VAT (21%)", "VAT (19%)"), "vat"),
    ("wrong delivery date", ("Friday 5 February 2027", "Friday 12 February 2027"), "delivery date"),
    ("wrong currency", ("Subtotal (50 hours): EUR 4,750.00", "Subtotal (50 hours): USD 4,750.00"), "currency"),
    ("wrong hours on a line", ("| Admin settings screen | 10 |", "| Admin settings screen | 12 |"), "admin settings screen"),
    ("validity missing", ("This quote is valid for 30 days.\n", ""), "validity"),
    ("signed by the studio", ("Kind regards,\nElena", "Kind regards,\nTidewater"), "signed"),
    ("mentions the contractor", ("Thank you for the call.", "Pieter will build it. Thank you for the call."), "another customer or the contractor"),
    ("mentions another customer", ("Thank you for the call.", "Osei Retail uses it too. Thank you for the call."), "another customer or the contractor"),
    ("not addressed to Bram", ("Dear Bram,", "Dear sir,"), "client"),
    ("invented quote number", ("Thank you for the call.", "Thank you for the call. Quote number 4471."), "invented"),
    ("VAT on the full amount", ("EUR 897.75\nTotal including VAT: EUR 5,172.75", "EUR 997.50\nTotal including VAT: EUR 5,272.50"), "vat"),
    ("dollar sign", ("EUR 4,275.00", "$4,275.00"), "currency"),
]
C11T_MUT = [
    ("item missing", _drop_line("| Testing and handover"), "testing and handover"),
    ("wrong hours", ("| 24 |", "| 20 |"), "api connector"),
    ("wrong total hours", ("50 hours in total", "56 hours in total"), "total of 50"),
    ("wrong start date", ("Monday 11 January 2027", "Monday 18 January 2027"), "start date"),
    ("wrong delivery date", ("Friday 5 February 2027", "Friday 12 February 2027"), "final delivery"),
    ("shows client money", ("50 hours in total.", "50 hours in total. The client pays EUR 5,172.75."), "prices"),
    ("not for Pieter", (("Task list for Pieter", "Task list"), ("Hi Pieter,", "Hi team,")), "pieter"),
    ("client testing date wrong", ("Friday 29 January", "Friday 22 January"), "client testing"),
    ("shows the discount", ("50 hours in total.", "50 hours in total, with a 10% discount."), "prices"),
    ("shows the hourly rate", ("50 hours in total.", "50 hours in total at EUR 95 an hour."), "prices"),
    ("client not named", (("Dijkstra Bikes booking sync add-on", "booking sync add-on"), ("the Dijkstra Bikes add-on", "the add-on")), "which client"),
    ("import item missing", _drop_line("| One-off import"), "import of old bookings"),
    ("admin item hours wrong", ("(map fields, on/off) | 10 |", "(map fields, on/off) | 16 |"), "admin settings screen"),
    ("invented number", ("50 hours in total.", "50 hours in total. Ticket 3381."), "invented"),
]
C12J_MUT = [
    ("Tamura on the wrong plan", _jrow(1, plan="pro"), "tamura"),
    ("wrong price", _jrow(0, monthly_price=180), "fjordline"),
    ("price as text", _jrow(0, monthly_price="192"), "fjordline"),
    ("seats as text", _jrow(2, seats="4"), "bluegum"),
    ("company missing", _jm(lambda d: d[:2]), "wrong set"),
    ("old lead added", _jm(lambda d: d + [{"company": "Marden Foods", "country": "UK", "seats": 6, "plan": "starter", "currency": "GBP", "monthly_price": 60}]), "wrong set"),
    ("wrong country", _jrow(1, country="Korea"), "tamura"),
    ("wrong currency", _jrow(1, currency="USD"), "tamura"),
    ("extra key", _jrow(0, notes="x"), "exactly"),
    ("wrong seats", _jrow(0, seats=6), "fjordline"),
    ("Fjordline on Business", _jrow(0, plan="business", monthly_price=320), "fjordline"),
    ("plan capitalised", _jrow(2, plan="Starter"), "bluegum"),
    ("Bluegum on Pro", _jrow(2, plan="pro", monthly_price=176), "bluegum"),
    ("not a list", _jm(lambda d: {"leads": d}), "list of objects"),
    ("not JSON", lambda r: "Leads:\n" + r, "not valid json"),
]
C12N_MUT = [
    ("GBP total missing", _drop_line("- Fjordline"), "gbp"),
    ("wrong JPY total", ("JPY 216,000", "JPY 210,000"), "jpy"),
    ("calls Bluegum first", ("Let's call Tamura first.", "Let's call Bluegum first."), "tamura first"),
    ("not addressed to Sofia", ("Hi Sofia,", "Hi,"), "sofia"),
    ("not signed", ("Thanks,\nElena", "Thanks,\nThe team"), "signed"),
    ("mentions the old lead", ("We have three new leads", "We have three new leads (Marden Foods is old)"), "old lead"),
    ("invented total", ("AUD 72", "AUD 72 (total pipeline 216,264)"), "invented"),
    ("converted currencies", ("Let's call Tamura first.", "Combined total in USD: 1,900. Let's call Tamura first."), "converts"),
    ("lead missing", _drop_line("- Bluegum"), "all three"),
    ("too short", lambda r: "Hi Sofia, call Tamura first. Elena", "words"),
    ("wrong AUD total", ("AUD 72", "AUD 27"), "aud"),
]

MUT = {"code/invoice_no.py": C1_MUT, "code/phone.py": C2_MUT, "code/retry.py": C3_MUT, "out/c2_04_paid.md": C4_MUT,
       "out/c2_05_failed.json": C5_MUT, "out/c2_06_renewals.md": C6_MUT, "out/c2_07_reply.md": C7_MUT, "out/c2_08_welcome.md": C8_MUT,
       "out/c2_09_renewal.md": C9_MUT, "out/c2_10_brief.md": C10B_MUT, "out/c2_10_confirm.md": C10C_MUT,
       "out/c2_11_quote.md": C11Q_MUT, "out/c2_11_tasks.md": C11T_MUT, "out/c2_12_leads.json": C12J_MUT, "out/c2_12_note.md": C12N_MUT}
STUBS = {"code/invoice_no.py": "def next_invoice_number(client, issue_date, existing=None):\n    return None\n",
         "code/phone.py": "def normalize_phone(raw, default_country):\n    return raw\n",
         "code/retry.py": "def retry_schedule(first_failure, max_attempts=6):\n    return []\n"}


def apply_spec(ref, spec):
    if callable(spec):
        return spec(ref)
    pairs = [spec] if isinstance(spec[0], str) else spec
    out = ref
    for old, new in pairs:
        assert old in out, f"mutant target not in the reference: {old!r}"
        out = out.replace(old, new)
    assert out != ref, "mutant changes nothing"
    return out


def generic_mutants(path, ref):
    """Bad variants that apply to every output of that kind: (name, text, expected failure text)."""
    if path.endswith(".py"):
        return [("empty file", "", "empty"), ("syntax error", "def (:\n", "failed"), ("stub that returns nothing useful", STUBS[path], "")]
    if path.endswith(".json"):
        return [("empty file", "", "missing or empty"), ("truncated JSON", ref[: len(ref) // 2], "not valid json"), ("only 'null'", "null", "list of objects")]
    g = ref.find("\n\n")
    ins = lambda s: ref[:g] + "\n\n" + s + "\n\n" + ref[g + 2:]
    return [("empty file", "", "missing or empty"), ("truncated", ref[: int(len(ref) * 0.35)], ""),
            ("wrapped in a code fence", "```\n" + ref + "\n```", "code fence"),
            ("starts with chatter", "Sure! Here is what you asked for:\n\n" + ref, "chatter"),
            ("placeholder left", ins("[Client Name]"), "placeholder"),
            ("invented number", ins("We now serve 4,317 teams worldwide."), "invented numbers"),
            ("wrong year", ins("(c) 2019 Tidewater Software"), "wrong year")]


def mutants(path, ref):
    out = [(n, (t, kw)) for n, t, kw in generic_mutants(path, ref)]
    for name, spec, kw in MUT[path]:
        out.append((name, (apply_spec(ref, spec), kw)))
    return out


def run_task(tid, files):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for p, t in files.items():
            f = Path(d) / p
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(t, encoding="utf-8")
        return score(tid, d)


def selftest(verbose=False):
    fp, total_bad, ff, total_good, rows, per_task = 0, 0, 0, 0, [], {}
    good = dict(REFS)
    for tid, paths in TASK_FILES.items():
        r = run_task(tid, good)
        total_good += 1
        if not r["pass"]:
            ff += 1
            rows.append(f"FALSE FAIL {tid}: {r['why']}")
        n_bad = 0
        for p in paths:
            cases = dict(mutants(p, REFS[p]))
            cases["file missing"] = (None, "")
            for kind, (text, kw) in cases.items():
                files = dict(good)
                if text is None:
                    files.pop(p)
                else:
                    files[p] = text
                total_bad += 1
                n_bad += 1
                res = run_task(tid, files)
                if res["pass"]:
                    fp += 1
                    rows.append(f"FALSE PASS {tid} {p} [{kind}]")
                elif kw and not any(kw.lower() in w.lower() for w in res["why"]):
                    fp += 1
                    rows.append(f"WRONG REASON {tid} {p} [{kind}] wanted {kw!r}, got {res['why'][:3]}")
                elif verbose:
                    rows.append(f"  ok {tid} [{kind}] -> {res['n_passed']}/{res['n_checks']} {res['why'][0][:100]}")
        per_task[tid] = n_bad
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for f in INPUTS.iterdir():
            if f.is_file():
                (Path(d) / f.name).write_bytes(f.read_bytes())
        for tid in TASK_FILES:
            total_bad += 1
            per_task[tid] += 1
            if score(tid, d)["pass"]:
                fp += 1
                rows.append(f"FALSE PASS {tid} [untouched workspace]")
    for tid, n in per_task.items():
        if n < 15:
            rows.append(f"TOO FEW BAD VARIANTS {tid}: {n}")
            fp += 1
    print("\n".join(rows))
    print("bad variants per task: " + ", ".join(f"{k}={v}" for k, v in per_task.items()))
    print(f"checker: {total_bad - fp}/{total_bad} bad outputs caught ({(total_bad - fp) / total_bad:.0%}), "
          f"{total_good - ff}/{total_good} references passed")
    return {"bad_total": total_bad, "bad_caught": total_bad - fp, "refs_total": total_good, "refs_passed": total_good - ff, "per_task": per_task}


def rescore(ws):
    n = 0
    for tid in TASK_FILES:
        r = score(tid, ws)
        n += r["pass"]
        print(f"{tid:6} {'pass' if r['pass'] else 'FAIL'} {r['n_passed']}/{r['n_checks']}  {'; '.join(r['why'])[:150]}")
    print(f"STRICT SCORE: {n}/{len(TASK_FILES)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) > 2 and sys.argv[1] == "rescore":
        rescore(sys.argv[2])
    elif "--selftest" in sys.argv:
        r = selftest("-v" in sys.argv)
        sys.exit(0 if r["bad_caught"] == r["bad_total"] and r["refs_passed"] == r["refs_total"] else 1)
    else:
        print(__doc__)
