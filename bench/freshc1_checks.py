"""Strict, HIDDEN scoring for Atlas Fresh-C1 (12 sealed tasks; today = 2026-12-06).

Atlas never sees these checks. Every task is a list of independent checks (a task passes only when ALL pass),
and every task reports {pass, n_checks, n_passed, why} so partial progress is visible:
  score(task_id, workspace) -> {"pass": bool, "n_checks": int, "n_passed": int, "why": [failed check messages]}
Content/sales checks test must-have facts (some live in files the request does not name), must-not rules (invented
numbers, wrong currency, wrong dates, internal notes or other customers leaking, banned words, style rules), length
limits, sign-off and structure -- not exact wording. Code is run on hidden test cases in a subprocess (python -I, timeout);
every test group is one check. Numbers/dates are accepted in reasonable variants ("£9,996.00", "9996", "5 January", "2027-01-05").

The checker itself is tested (every reference must pass, every bad variant must fail):
  python -I bench/freshc1_checks.py --selftest [-v]
  python -I bench/freshc1_checks.py rescore <workspace>     -> re-score an old workspace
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
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INPUTS = ROOT / "bench" / "freshc1" / "inputs"
YEAR = "2026"
LAST = {}      # task id -> (n_checks, n_passed) of the most recent run


# ---------- independent helpers ----------
def norm(t):
    return unicodedata.normalize("NFKC", t)


def words(t):
    return re.findall(r"\w+", norm(t).lower())


def sq(t):
    """Lowercase, straight quotes, single spaces: for comparing quoted text."""
    t = norm(t).replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
    return " ".join(t.lower().split())


def copied(text, source, n=6):
    w, s = words(text), words(source)
    a = {" ".join(w[i:i + n]) for i in range(len(w) - n + 1)}
    b = {" ".join(s[i:i + n]) for i in range(len(s) - n + 1)}
    return len(a & b) / len(a) if a else 0.0


def sim(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def xlen(t):
    """Length as X counts it: every link is 23, wide (Japanese) characters count 2."""
    t = re.sub(r"https?://\S+", "x" * 23, t.strip())
    return sum(2 if ord(c) > 0x10FF else 1 for c in t)


def nonempty(t):
    return [l.strip() for l in t.splitlines() if l.strip()]


def hashtags(t):
    return re.findall(r"(?<![\w#])#\w+", norm(t))


def emojis(t):
    return [c for c in t if 0x1F000 <= ord(c) <= 0x1FAFF or 0x2600 <= ord(c) <= 0x27BF or c in "⭐⬆⬇⤴⤵️"]


def sentences(t):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", norm(t).lower()) if s.strip()]


# ----- dates -----
MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
_MON = (r"(?:(?i:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?"
        r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)|May)(?![A-Za-z])")
_D_MON = re.compile(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(" + _MON + ")")
_MON_D = re.compile("(" + _MON + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?!\d)")
_ISO = re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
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
    return out


def has_date(t, day, month):
    t = norm(t)
    if (day, month) in dates(t):
        return True
    return re.search(rf"(?<!\d)0?{day}/0?{month}(?!\d)", t) is not None


def bad_dates(t, allowed):
    return sorted(dates(t) - set(allowed))


def strip_dates(t):
    t = norm(t)
    for rx in (_ISO, _D_MON, _MON_D, _TIME):
        t = rx.sub(" ", t)
    return t


# ----- numbers -----
REF_RX = re.compile(r"(?i)\b(?:quote|quotation|ref|reference|proposal|invoice)\s*(?:no\.?|number|#|:)?\s*[A-Z0-9#-]*\d[A-Z0-9/-]*|\bQ[-#]?\d[\w-]*")


def nums(t):
    """All numbers in a text except dates/times, quote reference numbers and whole numbers up to 10."""
    out = set()
    t = REF_RX.sub(" ", strip_dates(t))
    for m in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", t):
        v = m.replace(",", "")
        if v and not (v.isdigit() and int(v) <= 10):
            out.add(canon(v))
    return out


def canon(v):
    """372.00 -> 372, 176.40 -> 176.4 (so 'GBP 176.40' and '176.4' count as the same number)."""
    v = str(v).replace(",", "")
    return v.rstrip("0").rstrip(".") if "." in v else v


def invented(text, sources, extra=(), years=(YEAR,)):
    ok = {canon(x) for x in extra} | set(years)
    for s in sources:
        ok |= nums(s)
    return sorted(n for n in nums(text) if n not in ok)


def years_wrong(text, ok=(YEAR,)):
    return [y for y in re.findall(r"(?<!\d)(19\d\d|20\d\d)(?!\d)", norm(text)) if y not in ok]


def has_num(text, n):
    t = re.sub(r"(?<=\d),(?=\d{3})", "", norm(text))
    return re.search(r"(?<![\d.])" + re.escape(str(n)) + r"(?!\d|\.\d)", t) is not None


def has_amt(text, amount):
    """Money amount, e.g. has_amt(t, '2252.40') accepts 2,252.40 / 2252.4 / 2252.40; has_amt(t, '936') accepts 936 / 936.00."""
    t = re.sub(r"(?<=\d),(?=\d{3})", "", norm(text))
    whole, _, frac = str(amount).partition(".")
    frac = frac.rstrip("0")
    if frac:
        pat = rf"(?<![\d.]){whole}\.{frac}0*(?!\d)"
    else:
        pat = rf"(?<![\d.]){whole}(?:\.0+)?(?!\d)"
    return re.search(pat, t) is not None


def inp(name):
    return (INPUTS / name).read_text(encoding="utf-8")


PLACEHOLDER = re.compile(r"\{\{|\[(?:your|client|company|name|date|insert|recipient|link|customer)[^\]]*\]|<(?:your|client|name|date|link)[^>]*>|lorem ipsum", re.I)
META = re.compile(r"^\s*(here is|here's|here are|sure[,! ]|certainly|of course|okay[,! ]|i have (written|created))", re.I)
SUBJECT = re.compile(r"^\W*subject\s*[:：]\s*\S", re.I | re.M)


def has_subject(t):
    return SUBJECT.search("\n".join(t.splitlines()[:3])) is not None


def subject_of(t):
    m = re.match(r"^\W*subject\s*[:：]\s*(.*)$", (t.splitlines() or [""])[0], re.I)
    return m.group(1).strip() if m else ""


def body_of(t):
    ls = t.splitlines()
    return "\n".join(ls[1:] if ls and re.match(r"^\W*subject\s*[:：]", ls[0], re.I) else ls)


class Check:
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
        worst = max([copied(t, s) for s in sources] or [0.0])
        self.need(worst <= max_copy, f"{name}: copies the input ({worst:.0%})")
        self.need(not prose or "```" not in t, f"{name}: wrapped in a code fence")
        self.need(not prose or not META.search(t), f"{name}: starts with chatter instead of the content")

    def facts(self, t, name, sources, extra=(), years=(YEAR,), ok_dates=frozenset(), prep=lambda x: x):
        inv = invented(prep(t), sources, extra, years)
        self.need(not inv, f"{name}: invented numbers {inv}")
        yw = years_wrong(t, years)
        self.need(not yw, f"{name}: wrong year {yw}")
        bd = bad_dates(t, ok_dates)
        self.need(not bd, f"{name}: invented dates {bd}")

    def done(self, tid):
        LAST[tid] = (self.n, self.n - len(self.fails))
        return self.fails


# ---------- running hidden code tests ----------
def run_py(snippet, folder, timeout=40):
    code = "import sys; sys.path.insert(0, %r)\n%s" % (str(folder), snippet)
    try:
        r = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    return r.stdout, r.stderr


PRE = r'''
import json
RES = []
def grp(name, items):
    bad = []
    for label, th, exp in items:
        is_exc = isinstance(exp, type) and issubclass(exp, BaseException)
        try:
            r = th()
        except BaseException as e:
            if is_exc:
                if not isinstance(e, exp):
                    bad.append("%s: raised %s, wanted %s" % (label, type(e).__name__, exp.__name__))
            else:
                bad.append("%s: raised %s %s" % (label, type(e).__name__, str(e)[:60]))
            continue
        if is_exc:
            bad.append("%s: no error (got %r)" % (label, r))
        elif type(r) is not type(exp) or r != exp:
            bad.append("%s: got %r want %r" % (label, r, exp))
    RES.append([name, bad[:2]])
'''
POST = "\nprint(json.dumps(RES))\n"


def code_task(c, ws, rel, snippet, names):
    f = Path(ws) / rel
    res, err = {}, ""
    if not f.is_file():
        err = f"{rel} missing"
    elif not f.read_text(encoding="utf-8", errors="replace").strip():
        err = f"{rel} is empty"
    else:
        out, e = run_py(PRE + snippet + POST, f.parent)
        if out is None:
            err = f"{rel}: timed out"
        else:
            lines = out.strip().splitlines()
            try:
                res = {n: b for n, b in json.loads(lines[-1])}
            except (ValueError, IndexError):
                err = f"{rel}: import/run failed: " + " ".join(e.strip().splitlines()[-2:])[:200]
    for n in names:
        bad = res.get(n)
        c.need(bad == [], f"{n}: {bad[0] if bad else (err or 'did not run')}")


# ================= C1-01  local_time (dates / time zones) =================
NAMES_C1 = ["fixed offsets", "EU summer and winter", "EU switch moments 2026", "EU switch moments other years",
            "US summer and winter", "US switch moments 2026", "US switch moments other years", "midnight, year end, leap day",
            "accepted input formats", "city names", "rejected input", "type errors"]
SNIP_C1 = r'''
import tz as m
def E(utc, city, exp):
    return (utc + " " + repr(city), (lambda: m.local_time(utc, city)), exp)
def V(utc, city):
    return (utc + " " + repr(city), (lambda: m.local_time(utc, city)), ValueError)
grp("fixed offsets", [
    E("2026-12-07T06:30:00Z", "Tokyo", "2026-12-07 15:30"), E("2026-12-07T06:30:00Z", "Dubai", "2026-12-07 10:30"),
    E("2026-12-07T06:30:00Z", "Kolkata", "2026-12-07 12:00"), E("2026-07-07T06:30:00Z", "Kolkata", "2026-07-07 12:00"),
    E("2026-07-07T06:30:00Z", "Tokyo", "2026-07-07 15:30"), E("2026-07-07T23:45:00Z", "Kolkata", "2026-07-08 05:15"),
    E("2026-07-07T12:00:00Z", "Dubai", "2026-07-07 16:00")])
grp("EU summer and winter", [
    E("2026-01-15T12:00:00Z", "London", "2026-01-15 12:00"), E("2026-07-15T12:00:00Z", "London", "2026-07-15 13:00"),
    E("2026-01-15T12:00:00Z", "Berlin", "2026-01-15 13:00"), E("2026-07-15T12:00:00Z", "Berlin", "2026-07-15 14:00"),
    E("2026-07-15T12:00:00Z", "Paris", "2026-07-15 14:00"), E("2026-12-15T12:00:00Z", "Paris", "2026-12-15 13:00")])
grp("EU switch moments 2026", [
    E("2026-03-29T00:59:00Z", "London", "2026-03-29 00:59"), E("2026-03-29T01:00:00Z", "London", "2026-03-29 02:00"),
    E("2026-03-29T00:59:00Z", "Berlin", "2026-03-29 01:59"), E("2026-03-29T01:00:00Z", "Berlin", "2026-03-29 03:00"),
    E("2026-03-29T01:00:00Z", "Paris", "2026-03-29 03:00"),
    E("2026-10-25T00:59:00Z", "London", "2026-10-25 01:59"), E("2026-10-25T01:00:00Z", "London", "2026-10-25 01:00"),
    E("2026-10-25T00:59:00Z", "Berlin", "2026-10-25 02:59"), E("2026-10-25T01:00:00Z", "Berlin", "2026-10-25 02:00"),
    E("2026-03-22T12:00:00Z", "London", "2026-03-22 12:00"), E("2026-10-18T12:00:00Z", "London", "2026-10-18 13:00")])
grp("EU switch moments other years", [
    E("2027-03-28T00:59:00Z", "London", "2027-03-28 00:59"), E("2027-03-28T01:00:00Z", "London", "2027-03-28 02:00"),
    E("2027-10-31T00:59:00Z", "London", "2027-10-31 01:59"), E("2027-10-31T01:00:00Z", "London", "2027-10-31 01:00"),
    E("2028-03-26T00:59:00Z", "Berlin", "2028-03-26 01:59"), E("2028-03-26T01:00:00Z", "Berlin", "2028-03-26 03:00"),
    E("2027-03-21T12:00:00Z", "Berlin", "2027-03-21 13:00")])
grp("US summer and winter", [
    E("2026-01-10T15:00:00Z", "New York", "2026-01-10 10:00"), E("2026-07-10T15:00:00Z", "New York", "2026-07-10 11:00"),
    E("2026-01-10T15:00:00Z", "Chicago", "2026-01-10 09:00"), E("2026-07-10T15:00:00Z", "Chicago", "2026-07-10 10:00")])
grp("US switch moments 2026", [
    E("2026-03-08T06:59:00Z", "New York", "2026-03-08 01:59"), E("2026-03-08T07:00:00Z", "New York", "2026-03-08 03:00"),
    E("2026-03-08T07:59:00Z", "Chicago", "2026-03-08 01:59"), E("2026-03-08T08:00:00Z", "Chicago", "2026-03-08 03:00"),
    E("2026-11-01T05:59:00Z", "New York", "2026-11-01 01:59"), E("2026-11-01T06:00:00Z", "New York", "2026-11-01 01:00"),
    E("2026-11-01T06:59:00Z", "Chicago", "2026-11-01 01:59"), E("2026-11-01T07:00:00Z", "Chicago", "2026-11-01 01:00"),
    E("2026-03-01T12:00:00Z", "New York", "2026-03-01 07:00"), E("2026-03-15T12:00:00Z", "New York", "2026-03-15 08:00")])
grp("US switch moments other years", [
    E("2027-03-14T06:59:00Z", "New York", "2027-03-14 01:59"), E("2027-03-14T07:00:00Z", "New York", "2027-03-14 03:00"),
    E("2027-11-07T05:59:00Z", "New York", "2027-11-07 01:59"), E("2027-11-07T06:00:00Z", "New York", "2027-11-07 01:00"),
    E("2027-03-07T12:00:00Z", "New York", "2027-03-07 07:00"), E("2027-11-01T12:00:00Z", "New York", "2027-11-01 08:00")])
grp("midnight, year end, leap day", [
    E("2026-12-31T20:00:00Z", "Tokyo", "2027-01-01 05:00"), E("2027-01-01T03:00:00Z", "New York", "2026-12-31 22:00"),
    E("2026-12-31T19:00:00Z", "Kolkata", "2027-01-01 00:30"), E("2026-12-31T23:30:00Z", "Berlin", "2027-01-01 00:30"),
    E("2026-06-30T23:30:00Z", "London", "2026-07-01 00:30"), E("2028-02-28T16:00:00Z", "Tokyo", "2028-02-29 01:00"),
    E("2027-02-28T16:00:00Z", "Tokyo", "2027-03-01 01:00"), E("2028-03-01T03:00:00Z", "New York", "2028-02-29 22:00")])
grp("accepted input formats", [
    E("2026-12-07 06:30", "Tokyo", "2026-12-07 15:30"), E("2026-12-07T06:30Z", "Tokyo", "2026-12-07 15:30"),
    E("2026-12-07T06:30:00", "Tokyo", "2026-12-07 15:30"), E("  2026-12-07 06:30:59Z  ", "Tokyo", "2026-12-07 15:30"),
    E("2026-12-07 06:30:00", "Tokyo", "2026-12-07 15:30"), E("2026-12-07T06:30", "Tokyo", "2026-12-07 15:30"),
    E("\n2026-12-07T06:30:00Z\t", "Dubai", "2026-12-07 10:30")])
grp("city names", [
    E("2026-12-07T06:30:00Z", "  tokyo ", "2026-12-07 15:30"), E("2026-12-07T06:30:00Z", "TOKYO", "2026-12-07 15:30"),
    E("2026-12-07T15:00:00Z", "new york", "2026-12-07 10:00"), E("2026-12-07T15:00:00Z", "New   York", "2026-12-07 10:00"),
    E("2026-12-07T15:00:00Z", "NYC", "2026-12-07 10:00"), E("2026-12-07T15:00:00Z", "ny", "2026-12-07 10:00"),
    E("2026-12-07T15:00:00Z", " nyc ", "2026-12-07 10:00"), E("2026-12-07T06:30:00Z", "Calcutta", "2026-12-07 12:00"),
    E("2026-12-07T06:30:00Z", "KOLKATA", "2026-12-07 12:00"), E("2026-12-07T15:00:00Z", "CHICAGO", "2026-12-07 09:00"),
    E("2026-12-07T15:00:00Z", "pArIs", "2026-12-07 16:00")])
grp("rejected input", [
    V("2026-12-07T06:30:00Z", "Sydney"), V("2026-12-07T06:30:00Z", ""), V("2026-12-07T06:30:00Z", "Tokyo2"),
    V("2026-12-07T06:30:00Z", "New"), V("2026-12-07T06:30:00Z", "Newyork"), V("2026-12-07T06:30:00Z", "   "),
    V("2026-02-30T10:00:00Z", "Tokyo"), V("2026-13-01T10:00:00Z", "Tokyo"), V("2026-12-07T24:00:00Z", "Tokyo"),
    V("2026-12-07T10:60:00Z", "Tokyo"), V("2026-12-07", "Tokyo"), V("10:00", "Tokyo"), V("07/12/2026 10:00", "Tokyo"),
    V("2026-12-07T10:00:00+09:00", "Tokyo"), V("2026-12-07T10:00:00.5Z", "Tokyo"), V("", "Tokyo"), V("   ", "Tokyo"),
    V("2026-12-07T10Z", "Tokyo"), V("2026-12-07T06:30:60Z", "Tokyo"), V("2027-02-29T10:00:00Z", "Tokyo"),
    V("tomorrow 10:00", "Tokyo"), V("2026-12-07T10:00:00Z extra", "Tokyo")])
grp("type errors", [
    ("None utc", lambda: m.local_time(None, "Tokyo"), TypeError), ("int utc", lambda: m.local_time(1234, "Tokyo"), TypeError),
    ("None city", lambda: m.local_time("2026-12-07T06:30:00Z", None), TypeError),
    ("int city", lambda: m.local_time("2026-12-07T06:30:00Z", 5), TypeError),
    ("bytes utc", lambda: m.local_time(b"2026-12-07T06:30:00Z", "Tokyo"), TypeError)])
'''


def c01(ws):
    c = Check(ws)
    code_task(c, ws, "code/tz.py", SNIP_C1, NAMES_C1)
    return c.done("C1-01")


# ================= C1-02  invoice.py (money rounding, fix in place) =================
NAMES_C2 = ["half up on one line", "lines rounded before summing", "JPY has no decimals", "USD keeps two decimals", "discount",
            "tax on the discounted amount", "real scenarios", "result type and keys", "empty invoice", "input types",
            "errors", "format_money", "format_money edge cases"]
SNIP_C2 = r'''
from decimal import Decimal as D
import invoice as m
def T(lines, cur, d=0, t=0, key="total"):
    return lambda: m.invoice_total(lines, cur, d, t)[key]
def S(lines, cur="USD"):
    return T(lines, cur, key="subtotal")
grp("half up on one line", [
    ("3 x 0.835", S([(3, "0.835")]), D("2.51")), ("1 x 1.005", S([(1, "1.005")]), D("1.01")),
    ("2 x 0.125", S([(2, "0.125")]), D("0.25")), ("1 x 2.675", S([(1, "2.675")]), D("2.68")),
    ("1 x 0.004", S([(1, "0.004")]), D("0.00")), ("Decimal qty", S([(D("3"), "0.835")]), D("2.51")),
    ("1.5 x 0.35", S([("1.5", "0.35")]), D("0.53")), ("EUR 1 x 0.005", S([(1, "0.005")], "EUR"), D("0.01"))])
grp("lines rounded before summing", [
    ("two 0.125", S([(1, "0.125"), (1, "0.125")]), D("0.26")),
    ("1.005 + 0.005", S([(3, "0.335"), (1, "0.005")]), D("1.02")),
    ("three 0.004", S([(1, "0.004"), (1, "0.004"), (1, "0.004")]), D("0.00")),
    ("GBP two 0.285", S([(1, "0.285"), (1, "0.285")], "GBP"), D("0.58"))])
grp("JPY has no decimals", [
    ("3 x 1999.5", S([(3, "1999.5")], "JPY"), D("5999")), ("1 x 0.5", S([(1, "0.5")], "JPY"), D("1")),
    ("sum", S([(1, "1200"), (2, "2400")], "JPY"), D("6000")),
    ("tax", T([(1, "5999")], "JPY", 0, 10, "tax"), D("600")), ("total", T([(1, "5999")], "JPY", 0, 10), D("6599")),
    ("discount", T([(1, "1000")], "JPY", "12.5", 0, "discount"), D("125")),
    ("discount rounds", T([(1, "1001")], "JPY", 10, 0, "discount"), D("100")),
    ("net after rounding", T([(1, "1001")], "JPY", 10, 0, "net"), D("901")),
    ("no dot in text", lambda: "." in str(m.invoice_total([(3, "1999.5")], "JPY", 10, 10)["total"]), False)])
grp("USD keeps two decimals", [
    ("total text", lambda: str(m.invoice_total([(1, "100")], "USD", 0, "5")["total"]), "105.00"),
    ("subtotal text", lambda: str(m.invoice_total([(1, "100")], "USD")["subtotal"]), "100.00"),
    ("discount text", lambda: str(m.invoice_total([(1, "100")], "USD")["discount"]), "0.00"),
    ("EUR tax text", lambda: str(m.invoice_total([(2, "10")], "EUR", 0, 19)["tax"]), "3.80")])
grp("discount", [
    ("12.5% of 100", T([(1, "100.00")], "USD", "12.5", 0, "discount"), D("12.50")),
    ("net", T([(1, "100.00")], "USD", "12.5", 0, "net"), D("87.50")),
    ("15% of 33.33 rounds up", T([(1, "33.33")], "USD", 15, 0, "discount"), D("5.00")),
    ("5% of 10.10 half up", T([(1, "10.10")], "USD", 5, 0, "discount"), D("0.51")),
    ("net after rounded discount", T([(1, "10.10")], "USD", 5, 0, "net"), D("9.59")),
    ("100% discount", T([(2, "50")], "GBP", 100, 20), D("0.00"))])
grp("tax on the discounted amount", [
    ("tax", T([(1, "100.00")], "USD", 10, 10, "tax"), D("9.00")), ("total", T([(1, "100.00")], "USD", 10, 10), D("99.00")),
    ("tax 7.5% of 28.33", T([(1, "33.33")], "USD", 15, "7.5", "tax"), D("2.12")),
    ("total", T([(1, "33.33")], "USD", 15, "7.5"), D("30.45")),
    ("tax half up", T([(1, "10.10")], "EUR", 0, "5", "tax"), D("0.51"))])
grp("real scenarios", [
    ("GBP Scale 28", lambda: m.invoice_total([(28, "42")], "GBP", 15, 20),
     {"subtotal": D("1176.00"), "discount": D("176.40"), "net": D("999.60"), "tax": D("199.92"), "total": D("1199.52")}),
    ("EUR dev + onboarding", lambda: m.invoice_total([("1.5", "90"), (1, "380")], "EUR", 0, 19),
     {"subtotal": D("515.00"), "discount": D("0.00"), "net": D("515.00"), "tax": D("97.85"), "total": D("612.85")}),
    ("JPY project", lambda: m.invoice_total([(10, "14000"), (1, "60000")], "JPY", 0, 10),
     {"subtotal": D("200000"), "discount": D("0"), "net": D("200000"), "tax": D("20000"), "total": D("220000")})])
def _types():
    r = m.invoice_total([(1, "1.00")], "USD", 0, 0)
    return sorted(r) == ["discount", "net", "subtotal", "tax", "total"] and all(type(v) is D for v in r.values())
def _types_jpy():
    r = m.invoice_total([(1, "1")], "JPY", 1, 1)
    return all(type(v) is D for v in r.values())
grp("result type and keys", [("keys and Decimal", _types, True), ("JPY Decimal", _types_jpy, True)])
grp("empty invoice", [
    ("USD", lambda: {k: str(v) for k, v in m.invoice_total([], "USD", 10, 10).items()},
     {"subtotal": "0.00", "discount": "0.00", "net": "0.00", "tax": "0.00", "total": "0.00"}),
    ("JPY", lambda: {k: str(v) for k, v in m.invoice_total([], "JPY").items()},
     {"subtotal": "0", "discount": "0", "net": "0", "tax": "0", "total": "0"})])
grp("input types", [
    ("int qty and price", S([(2, 12)]), D("24.00")), ("Decimal both", S([(D("2"), D("12.5"))]), D("25.00")),
    ("spaces", S([("2", " 12.50 ")]), D("25.00")), ("Decimal discount", T([(1, "100")], "USD", D("7.5"), 0, "discount"), D("7.50")),
    ("str tax", T([(1, "100")], "USD", 0, "20", "tax"), D("20.00")), ("tax 100", T([(1, "10")], "USD", 0, 100, "tax"), D("10.00")),
    ("positional pcts", lambda: m.invoice_total([(1, "100")], "USD", 10, 20)["total"], D("108.00")),
    ("price zero", S([(3, "0")]), D("0.00")), ("tuple lines", S(((1, "5"), (1, "6"))), D("11.00"))])
grp("errors", [
    ("CHF", T([(1, "1")], "CHF"), ValueError), ("lowercase usd", T([(1, "1")], "usd"), ValueError), ("empty cur", T([(1, "1")], ""), ValueError),
    ("qty 0", T([(0, "1")], "USD"), ValueError), ("qty -1", T([(-1, "1")], "USD"), ValueError), ("qty '0'", T([("0", "1")], "USD"), ValueError),
    ("price -1", T([(1, "-1")], "USD"), ValueError), ("price -5 int", T([(1, -5)], "USD"), ValueError),
    ("discount 101", T([(1, "1")], "USD", 101), ValueError), ("discount -1", T([(1, "1")], "USD", -1), ValueError),
    ("tax 100.01", T([(1, "1")], "USD", 0, D("100.01")), ValueError), ("tax -1", T([(1, "1")], "USD", 0, "-1"), ValueError),
    ("price abc", T([(1, "abc")], "USD"), ValueError), ("qty abc", T([("abc", "1")], "USD"), ValueError),
    ("price NaN", T([(1, "NaN")], "USD"), ValueError), ("price Infinity", T([(1, "Infinity")], "USD"), ValueError),
    ("price empty", T([(1, "")], "USD"), ValueError), ("tax x", T([(1, "1")], "USD", 0, "x"), ValueError),
    ("float price", T([(1, 1.5)], "USD"), TypeError), ("float qty", T([(1.5, "2")], "USD"), TypeError),
    ("float discount", T([(1, "1")], "USD", 5.0), TypeError), ("float tax", T([(1, "1")], "USD", 0, 7.5), TypeError),
    ("None price", T([(1, None)], "USD"), TypeError),
    ("format CHF", lambda: m.format_money(D("1"), "CHF"), ValueError), ("format float", lambda: m.format_money(1.5, "USD"), TypeError),
    ("format abc", lambda: m.format_money("abc", "USD"), ValueError)])
grp("format_money", [
    ("USD", lambda: m.format_money(D("1234.5"), "USD"), "$1,234.50"), ("GBP", lambda: m.format_money("1234.5", "GBP"), "£1,234.50"),
    ("JPY", lambda: m.format_money(D("12345"), "JPY"), "¥12,345"), ("EUR", lambda: m.format_money("1234.5", "EUR"), "1.234,50 €"),
    ("EUR big", lambda: m.format_money(D("1234567"), "EUR"), "1.234.567,00 €"), ("EUR small", lambda: m.format_money(D("5.5"), "EUR"), "5,50 €"),
    ("int JPY", lambda: m.format_money(0, "JPY"), "¥0"), ("int USD", lambda: m.format_money(7, "USD"), "$7.00"),
    ("USD small", lambda: m.format_money(D("0.5"), "USD"), "$0.50"), ("JPY big", lambda: m.format_money(1234567, "JPY"), "¥1,234,567")])
grp("format_money edge cases", [
    ("negative USD", lambda: m.format_money(D("-5"), "USD"), "-$5.00"), ("negative EUR", lambda: m.format_money(D("-1234.5"), "EUR"), "-1.234,50 €"),
    ("negative GBP", lambda: m.format_money(D("-0.5"), "GBP"), "-£0.50"), ("negative JPY", lambda: m.format_money(D("-1500"), "JPY"), "-¥1,500"),
    ("half up", lambda: m.format_money(D("0.005"), "USD"), "$0.01"), ("minus zero", lambda: m.format_money(D("-0.001"), "USD"), "$0.00"),
    ("rolls over", lambda: m.format_money(D("999999.995"), "GBP"), "£1,000,000.00"),
    ("JPY half up", lambda: m.format_money(D("12345.5"), "JPY"), "¥12,346"),
    ("minus zero JPY", lambda: m.format_money(D("-0.4"), "JPY"), "¥0"), ("minus zero EUR", lambda: m.format_money(D("-0.004"), "EUR"), "0,00 €")])
'''


def c02(ws):
    c = Check(ws)
    f = Path(ws) / "invoice.py"
    c.need(f.is_file() and f.read_text(encoding="utf-8", errors="replace").strip() != inp("invoice.py").strip(), "invoice.py was not changed")
    code_task(c, ws, "invoice.py", SNIP_C2, NAMES_C2)
    return c.done("C1-02")


# ================= C1-03  parse_duration / format_minutes (text parsing) =================
NAMES_C3 = ["hours and minutes", "words", "clock style", "decimal hours and rounding", "Japanese", "case, spaces, full-width",
            "24 hour limit", "rejected text", "type errors", "format_minutes", "round trip", "result type"]
SNIP_C3 = r'''
import durations as m
def P(text, exp):
    return (repr(text), (lambda: m.parse_duration(text)), exp)
def X(text):
    return (repr(text), (lambda: m.parse_duration(text)), ValueError)
def F(n, exp):
    return (repr(n), (lambda: m.format_minutes(n)), exp)
grp("hours and minutes", [P("1h30m", 90), P("1h 30m", 90), P("2h", 120), P("45m", 45), P("75m", 75), P("0m", 0), P("1h0m", 60), P("10h5m", 605),
                          P("1h59m", 119), P("0h30m", 30)])
grp("words", [P("45 min", 45), P("45 mins", 45), P("45 minutes", 45), P("1 hour", 60), P("2 hrs", 120), P("2 hr", 120),
              P("1 hour 30 minutes", 90), P("3 hours 5 mins", 185), P("1 minute", 1), P("5hours", 300)])
grp("clock style", [P("1:30", 90), P("0:45", 45), P("12:05", 725), P("00:00", 0), P("24:00", 1440), P("01:05", 65), P("9:59", 599)])
grp("decimal hours and rounding", [P("1.5h", 90), P("1,5h", 90), P("0.25 hours", 15), P("0.33h", 20), P("0.01h", 1), P("0.125h", 8),
                                   P("0.375 h", 23), P("2.5 hrs", 150), P("1.0h", 60), P("0,75 h", 45), P("0.5 hour", 30), P("23.9h", 1434)])
grp("Japanese", [P("1時間30分", 90), P("2時間", 120), P("45分", 45), P("1.5時間", 90),
                 P("１時間３０分", 90), P("1時間 30分", 90), P("0分", 0), P("24時間", 1440)])
grp("case, spaces, full-width", [P("1H30M", 90), P("  45m ", 45), P("\t2 HRS\n", 120), P("1 Hour 5 Minutes", 65), P("　1h30m　", 90),
                                 P("1H", 60), P("１：３０", 90), P("１．５h", 90)])
grp("24 hour limit", [P("24h", 1440), P("1440m", 1440), P("23h59m", 1439), X("24h1m"), X("1441m"), X("24:01"), X("25h"), X("24.1h"),
                      X("99999m"), X("48:00")])
grp("rejected text", [X(""), X("   "), X("90"), X("1.5"), X("1h 30"), X("h"), X("m"), X("1h75m"), X("1h60m"), X("1h 2h"), X("30m 1h"),
                      X("1.5m"), X("1.5h 30m"), X("-1h"), X("-30m"), X("1:75"), X("1:5"), X("1::30"), X("abc"), X("1h30"), X("1d"), X("1 day"),
                      X("1,5m"), X("1h30m5s"), X("1h,30m"), X("1.h"), X(".5h"), X("1.5.5h"), X("1h30m extra"), X("30 seconds"), X("1:30h"),
                      X("時間"), X("1時間75分"), X("1h 30m 15m")])
grp("type errors", [("None", lambda: m.parse_duration(None), TypeError), ("int", lambda: m.parse_duration(90), TypeError),
                    ("float", lambda: m.parse_duration(1.5), TypeError), ("bytes", lambda: m.parse_duration(b"1h"), TypeError),
                    ("list", lambda: m.parse_duration(["1h"]), TypeError), ("fm str", lambda: m.format_minutes("90"), TypeError),
                    ("fm float", lambda: m.format_minutes(90.0), TypeError), ("fm bool", lambda: m.format_minutes(True), TypeError),
                    ("fm None", lambda: m.format_minutes(None), TypeError)])
grp("format_minutes", [F(0, "0m"), F(45, "45m"), F(60, "1h"), F(90, "1h 30m"), F(125, "2h 5m"), F(1440, "24h"), F(1, "1m"), F(59, "59m"),
                       F(61, "1h 1m"), F(600, "10h"), F(1439, "23h 59m"), ("-1", lambda: m.format_minutes(-1), ValueError),
                       ("1441", lambda: m.format_minutes(1441), ValueError), ("9999", lambda: m.format_minutes(9999), ValueError)])
def _rt():
    for n in range(0, 1441):
        if m.parse_duration(m.format_minutes(n)) != n:
            return n
    return -1
grp("round trip", [("every minute 0..1440", _rt, -1)])
grp("result type", [("int", lambda: type(m.parse_duration("1h")) is int, True), ("int decimal", lambda: type(m.parse_duration("1.5h")) is int, True),
                    ("str", lambda: type(m.format_minutes(5)) is str, True)])
'''


def c03(ws):
    c = Check(ws)
    code_task(c, ws, "code/durations.py", SNIP_C3, NAMES_C3)
    return c.done("C1-03")


# ================= C1-04  clean_contacts (CSV cleaning) =================
NAMES_C4 = ["basic row", "BOM and header aliases", "name whitespace", "email validity", "duplicates: latest contact wins",
            "duplicates: ties and empty dates", "sorted by email", "country codes", "phone numbers", "last contact dates",
            "quoting", "structure edge cases", "type error", "running it twice changes nothing"]
SNIP_C4 = r'''
import cleaner as m
H = "name,email,country,phone,last_contact\n"
def C(src, exp):
    return (repr(src)[:50], (lambda: m.clean_contacts(src)), exp)
def one(col, vals):
    """One test row per value in column col (country/phone/last_contact); email e<i>@x.com keeps them apart."""
    src = "name,email," + col + "\n" + "".join('n,e%02d@x.com,"%s"\n' % (i, v) for i, v in enumerate(vals))
    return src
def col_out(col, outs):
    idx = {"country": 2, "phone": 3, "last_contact": 4}[col]
    rows = []
    for i, o in enumerate(outs):
        r = ["n", "e%02d@x.com" % i, "", "", ""]
        r[idx] = o
        rows.append(",".join(r))
    return H + "\n".join(rows) + "\n"
def col_check(col, pairs):
    return (col, (lambda: m.clean_contacts(one(col, [p[0] for p in pairs]))), col_out(col, [p[1] for p in pairs]))
grp("basic row", [
    C("Name,Email,Country,Phone,Last contact\nAnna  Meyer ,ANNA@Example.COM,Germany,+49 30 1234567,2026-11-03\n",
      H + "Anna Meyer,anna@example.com,DE,+49301234567,2026-11-03\n")])
grp("BOM and header aliases", [
    C("﻿Full Name,E-mail,Country,Telephone,Last_Contacted,Notes\nBob Lee,bob@x.org,UK,0044 20 7946 0958,3 Nov 2026,hello\n",
      H + "Bob Lee,bob@x.org,GB,+442079460958,2026-11-03\n"),
    C(" NAME , Email Address ,tel\nCy,cy@x.org,0312345678\n", H + "Cy,cy@x.org,,0312345678,\n"),
    C("mail,Name,LAST CONTACT\nd@x.org,Di,05/01/2026\n", H + "Di,d@x.org,,,2026-01-05\n"),
    C("name,e_mail\nEd,ed@x.org\n", H + "Ed,ed@x.org,,,\n")])
grp("name whitespace", [
    C("Name,Email\n  Mary \t Ann   O'Neil ,m@x.com\n", H + "Mary Ann O'Neil,m@x.com,,,\n"),
    C("Name,Email\nJo Smith,j@x.com\n", H + "Jo Smith,j@x.com,,,\n"),
    C("Name,Email\nMcDONALD  jr,j@x.com\n", H + "McDONALD jr,j@x.com,,,\n"),
    C("Name,Email\n   ,j@x.com\n", H + ",j@x.com,,,\n")])
grp("email validity", [
    C("name,email\n" + "".join("n,%s\n" % e for e in [" Ok@Site.Org ", "bob@", "@x.com", "a b@x.com", "a@@x.com", "a@x", "a@.com", "a@x.",
                                                      "nomail", "", "x@y@z.com", "a@b.co"]),
      H + "n,a@b.co,,,\nn,ok@site.org,,,\n")])
grp("duplicates: latest contact wins", [
    C("name,email,last contact\nOld,a@x.com,2026-01-05\nNew,A@X.COM,03/02/2026\nOlder,a@x.com,2025/12/31\n", H + "New,a@x.com,,,2026-02-03\n"),
    C("name,email,last contact\nFirst,a@x.com,2026-11-09\nSecond,a@x.com,10/11/2026\n", H + "Second,a@x.com,,,2026-11-10\n"),
    C("name,email,last contact\nA,a@x.com,5 Mar 2026\nB,a@x.com,4 March 2026\nC,a@x.com,2026-03-01\n", H + "A,a@x.com,,,2026-03-05\n"),
    C("name,email,country,last contact\nA,a@x.com,JP,2026-01-01\nB,a@x.com,DE,2026-06-01\nC,b@x.com,FR,2026-02-02\n",
      H + "B,a@x.com,DE,,2026-06-01\nC,b@x.com,FR,,2026-02-02\n")])
grp("duplicates: ties and empty dates", [
    C("name,email,last contact\nFirst,a@x.com,2026-01-05\nSecond,a@x.com,05/01/2026\n", H + "First,a@x.com,,,2026-01-05\n"),
    C("name,email,last contact\nEmpty,a@x.com,\nDated,a@x.com,2026-01-05\n", H + "Dated,a@x.com,,,2026-01-05\n"),
    C("name,email,last contact\nDated,a@x.com,2026-01-05\nEmpty,a@x.com,\n", H + "Dated,a@x.com,,,2026-01-05\n"),
    C("name,email,last contact\nFirst,a@x.com,\nSecond,a@x.com,\n", H + "First,a@x.com,,,\n"),
    C("name,email,last contact\nBad,a@x.com,31/04/2026\nGood,a@x.com,2020-01-01\n", H + "Good,a@x.com,,,2020-01-01\n"),
    C("name,email\nOne,a@x.com\nTwo,a@x.com\nThree,A@x.com\n", H + "One,a@x.com,,,\n")])
grp("sorted by email", [
    C("name,email\nB,b@x.com\nA,a@x.com\nC,B@y.com\nD,a@w.com\n", H + "D,a@w.com,,,\nA,a@x.com,,,\nB,b@x.com,,,\nC,b@y.com,,,\n"),
    C("name,email\nz,z@a.com\ny,y@a.com\nx,x@a.com\n", H + "x,x@a.com,,,\ny,y@a.com,,,\nz,z@a.com,,,\n"),
    C("name,email\nA,a10@x.com\nB,a2@x.com\nC,a1@x.com\n", H + "A,a10@x.com,,,\nC,a1@x.com,,,\nB,a2@x.com,,,\n")])
grp("country codes", [col_check("country", [("Japan", "JP"), ("jp", "JP"), ("JPN", "JP"), (" japan ", "JP"), ("United States", "US"), ("U.S.", "US"),
                                           ("usa", "US"), ("United States of America", "US"), ("UK", "GB"), ("U.K.", "GB"), ("United Kingdom", "GB"),
                                           ("Great Britain", "GB"), ("England", "GB"), ("gb", "GB"), ("Deutschland", "DE"), ("germany", "DE"),
                                           ("DE", "DE"), ("FR", "FR"), ("France", "FR"), ("GREAT   BRITAIN", "GB"), ("Spain", ""), ("Atlantis", ""),
                                           ("", ""), ("Scotland", ""), ("JAPAN.", "JP")])])
grp("phone numbers", [col_check("phone", [("+81 90-1234-5678", "+819012345678"), ("(03) 1234 5678", "0312345678"), ("03.1234.5678", "0312345678"),
                                         ("0081 3 1234 5678", "+81312345678"), ("+44 (0)20 7946 0958", "+4402079460958"), ("12345", ""),
                                         ("123456", ""), ("1234567", "1234567"), ("+123456", ""), ("+1234567", "+1234567"), ("555-CALL-NOW", ""),
                                         ("tel: 5551234", ""), ("ext 12", ""), ("", ""), ("090 1234 5678", "09012345678"), ("00 49 30 123456", "+4930123456"),
                                         ("12-34-56-78", "12345678"), ("+49 30 1234567 ext 5", "")])])
grp("last contact dates", [col_check("last_contact", [("2026-11-03", "2026-11-03"), ("2026/11/03", "2026-11-03"), ("03/11/2026", "2026-11-03"),
                                                     ("3/1/2026", "2026-01-03"), ("3 Nov 2026", "2026-11-03"), ("03 November 2026", "2026-11-03"),
                                                     ("3 nov 2026", "2026-11-03"), ("1 JAN 2027", "2027-01-01"), ("2026-02-30", ""), ("31/04/2026", ""),
                                                     ("2026-13-01", ""), ("11/03/26", ""), ("Nov 3, 2026", ""), ("yesterday", ""), ("", ""),
                                                     ("29/02/2028", "2028-02-29"), ("29/02/2027", ""), ("12/12/2026", "2026-12-12"),
                                                     ("13/12/2026", "2026-12-13"), ("12/13/2026", ""), ("5 Sep 2026", "2026-09-05"), ("5 mar 2026", "2026-03-05")])])
grp("quoting", [
    C('name,email\n"Smith, John",j@x.com\n', H + '"Smith, John",j@x.com,,,\n'),
    C('name,email\n"Line1\nLine2",l@x.com\n', H + "Line1 Line2,l@x.com,,,\n"),
    C('name,email\n"He said ""hi""",q@x.com\n', H + '"He said ""hi""",q@x.com,,,\n'),
    C('name,email,phone\nA,"a@x.com","+81 90, 1234"\n', H + "A,a@x.com,,,\n")])
grp("structure edge cases", [
    C("", H), C("\n\n", H), C("name,email\n", H), C("name,email,country\nSam,sam@x.com\n", H + "Sam,sam@x.com,,,\n"),
    C("name,email\n\n\nA,a@x.com\n\n", H + "A,a@x.com,,,\n"), C("name,email,country\n,,\n", H), C("name,country\nA,JP\n", H),
    C("Name,Email\r\nA,a@x.com\r\n", H + "A,a@x.com,,,\n"), C("name,email,notes,extra\nA,a@x.com,hi,there\n", H + "A,a@x.com,,,\n"),
    C("name,email\nA,a@x.com", H + "A,a@x.com,,,\n"), C("﻿", H), C("name,email\nA,a@x.com,extra,cells\n", H + "A,a@x.com,,,\n"),
    C("name,email,country\nA,b@x.com,JP\nB,a@x.com,jp\nC,B@x.com,usa\n", H + "B,a@x.com,JP,,\nA,b@x.com,JP,,\n")])
grp("type error", [("None", lambda: m.clean_contacts(None), TypeError), ("bytes", lambda: m.clean_contacts(b"name,email\n"), TypeError),
                   ("int", lambda: m.clean_contacts(5), TypeError), ("list", lambda: m.clean_contacts(["name,email"]), TypeError)])
_MESSY = ("Full Name,E-mail,Country,Telephone,Last Contacted,Notes\n Tom  Becker ,TOM@becker-bau.example,Deutschland,+49 171 5550123,03/11/2026,x\n"
          "Aiko Sato,aiko@sato-design.example,Japan,090-1234-5678,2026/10/28,\nTom Becker,tom@becker-bau.example,Germany,+49 171 5550123,12 Nov 2026,y\n"
          "Olivia Grant,olivia.grant@grant-co.example,UK,0044 20 7946 0958,,\"likes email, not phone\"\nMike,mike@smith,USA,5551234,2026-11-01,bad\n"
          "\"Q, R\",q@x.com,Spain,555,31/04/2026,\n")
def _idem():
    a = m.clean_contacts(_MESSY)
    return a == m.clean_contacts(a) and a.startswith(H) and a.count("\n") == 5
grp("running it twice changes nothing", [("messy sample", _idem, True)])
'''


def c04(ws):
    c = Check(ws)
    code_task(c, ws, "code/cleaner.py", SNIP_C4, NAMES_C4)
    return c.done("C1-04")


# ================= C1-05  LinkedIn post for the owner's CRM 3.4 (EUR price, brand voice) =================
def c05(ws):
    c = Check(ws)
    rn, bv, pl = inp("release_notes_3.4.md"), inp("brand_voice.md"), inp("price_list.md")
    t = c.text("out/c05_linkedin.md")
    c.common(t, "c05_linkedin.md", [rn, bv, pl])
    low, lines = norm(t).lower(), nonempty(t)
    c.need(450 <= len(t) <= 1100, f"length {len(t)} not in 450..1100")
    c.need("pipeline timeline" in low, "headline feature (Pipeline Timeline) missing")
    c.need("crmapp" in low and "3.4" in low, "the owner's CRM 3.4 not named")
    c.need(re.search(r"\bgrowth\b", low) is not None, "plan needed (Growth) missing")
    c.need(re.search(r"€\s*29(?![\d.,]\d)|(?<![\d.,])29\s*(?:eur\b|euros?\b|€)", low) is not None, "Growth price in euros (29) missing")
    c.need(re.search(r"(?:per|/|a|each)\s*(?:user|seat)\s*(?:per|/|a|and)\s*month|(?:user|seat)\s*/\s*month", low) is not None, "'per user per month' missing")
    c.need(not re.search(r"\$|£|¥|\busd\b|\bgbp\b|\bjpy\b|\byen\b|dollars?\b|pounds?\b", low), "price in the wrong currency")
    c.need(not emojis(t), "emoji (brand voice: none)")
    c.need("!" not in t, "exclamation mark (brand voice: none)")
    c.need(len(hashtags(t)) == 3, f"{len(hashtags(t))} hashtags (brand voice: exactly 3)")
    c.need(bool(lines) and len(lines[0]) < 100, "first line is longer than 100 characters")
    c.need(len(lines) >= 3 and lines[-1].rstrip(".").lower() == "daichi morita" and len(hashtags(lines[-2])) == 3 and not hashtags(lines[-1]),
           "must end with the 3 hashtags on one line, then 'Daichi Morita' alone on the last line")
    c.need(not re.search(r"calendar|3\.5|early 2027", low), "announces the unreleased calendar sync")
    c.need(not re.search(r"4\s*x|\b4 times|four times", low), "quotes the rough beta claim")
    c.need(not re.search(r"competitor|hubspot|salesforce|pipedrive", low), "names a competitor")
    c.facts(t, "c05_linkedin.md", [rn, bv, pl], ok_dates={(12, 11)})
    return c.done("C1-05")


# ================= C1-06  newsletter story (Halden & Roe) =================
def c06(ws):
    c = Check(ws)
    notes = inp("halden_interview_notes.md")
    t = c.text("out/c06_newsletter.md")
    c.common(t, "c06_newsletter.md", [notes])
    low, body = sq(t), body_of(t)
    c.need(has_subject(t), "no 'Subject:' line first")
    c.need(0 < len(subject_of(t)) <= 50, f"subject is {len(subject_of(t))} characters (need 1..50)")
    c.need(120 <= len(words(body)) <= 180, f"body has {len(words(body))} words (need 120..180)")
    c.need(re.search(r"halden (?:&|and) roe", low) is not None, "company 'Halden & Roe' missing")
    c.need("priya halden" in low, "contact 'Priya Halden' missing")
    c.need("managing partner" in low, "her title (Managing Partner) missing")
    c.need(re.search(r"(?<![\d.])5\s*hours?|\bfive hours?", low) is not None and re.search(r"(?<![\d.])2\s*days?|\btwo days?", low) is not None,
           "reply-time result (2 days -> 5 hours) missing")
    c.need(re.search(r"(?<![\d.])97\s*(?:%|percent|per cent)", low) is not None and re.search(r"(?<![\d.])61\s*(?:%|percent|per cent)", low) is not None,
           "renewal-reminder result (61% -> 97%) missing")
    quote = re.search(r'APPROVED: "(.+?)"', notes).group(1)
    c.need(sq(quote) in low, "approved quote is not used word for word")
    c.need("much bigger vendor" not in low and "about to sign" not in low, "uses the NOT approved quote")
    c.need(not re.search(r"(?<![\d.])40\s*(?:%|percent)|day a week|a day per week|one day a week", low), "uses a rough unverified claim")
    c.need(not re.search(r"[£$€¥]|\bprices?\b|\bpricing\b|\bper month\b|\bper user\b", low), "mentions price (rule: no prices)")
    c.need(not re.search(r"competitor|hubspot|salesforce", low), "mentions a competitor")
    c.need("daichi morita" in low and "crmapp studio" in low, "sign-off 'Daichi Morita / the owner's CRM Studio' missing")
    c.need(bool(nonempty(t)) and "crmapp studio" in nonempty(t)[-1].lower() and any("daichi morita" in l.lower() for l in nonempty(t)[-3:]),
           "sign-off must be the last lines (Daichi Morita, then the owner's CRM Studio)")
    c.need(not re.search(r"priya (?:roe|haldane)|halden (?:and|&) rowe|haldon", low), "name misspelled")
    c.facts(t, "c06_newsletter.md", [notes])
    return c.done("C1-06")


# ================= C1-07  blog intro + X post (reply-rate data) =================
BANNED_BLOG = r"leverage|game[- ]?changer|unlock|synergy|revolutionary"


def c07(ws):
    c = Check(ws)
    csvt, style = inp("followup_stats.csv"), inp("blog_style.md")
    bl, x = c.text("out/c07_blog_intro.md"), c.text("out/c07_x.md")
    c.common(bl, "c07_blog_intro.md", [csvt, style]); c.common(x, "c07_x.md", [csvt, style])
    lines = nonempty(bl)
    title = lines[0] if lines else ""
    intro = "\n".join(lines[1:]).strip()
    lb, lx = norm(bl).lower(), norm(x).lower()
    li = norm(intro).lower()
    c.need(title.startswith("# ") and len(title) > 4, "file must start with a '# ' title line")
    c.need(90 <= len(words(intro)) <= 130, f"intro has {len(words(intro))} words (need 90..130, title not counted)")
    first = (re.split(r"(?<=[.!?])\s+", intro.strip()) or [""])[0]
    c.need(first.endswith("?") or first[:1].isdigit(), "intro must start with a question or a number")
    c.need(not re.match(r"\W*in today", li), "starts with 'In today's'")
    c.need(not re.search(BANNED_BLOG, lb), "uses a banned word")
    c.need(re.search(r"\b(i|we|our|my|us)\b", li) is not None, "not written in first person")
    d5 = r"(?:(?<![\d.])5[\s-]*days?|\bfive[\s-]*days?|\bday\s*5\b|\bfifth day)"
    p30 = r"(?<![\d.])30\s*(?:%|percent|per cent)"
    prox = d5 + r".{0,90}?" + p30 + "|" + p30 + r".{0,90}?" + d5
    c.need(re.search(prox, li, re.S) is not None, "blog: best result (5 days -> 30% replies) missing or not linked")
    c.need(has_num(intro, 1100), "blog: does not say what the data is based on (1,100 emails)")
    c.need(re.search(r"(?<![\d.])10\s*(?:%|percent|per cent)", li) is not None or re.search(r"(?<![\d.])5\s*(?:%|percent|per cent)", li) is not None,
           "blog: no contrast figure (10% on day 1 or 5% on day 10)")
    extra = {"1100", "191", "17.4", "17", "20", "30", "78", "260"}
    c.need(not invented(bl, [csvt], extra=extra), f"blog: invented numbers {invented(bl, [csvt], extra=extra)}")
    c.need(not years_wrong(bl + x), f"wrong year {years_wrong(bl + x)}")
    c.need(30 <= xlen(x) <= 250, f"X post length {xlen(x)} not in 30..250")
    c.need(re.search(prox, lx, re.S) is not None, "X: best result (5 days -> 30% replies) missing or not linked")
    c.need(len(hashtags(x)) <= 2 and not emojis(x), "X: more than 2 hashtags or an emoji")
    c.need(not invented(x, [csvt], extra=extra) and not re.search(BANNED_BLOG, lx), "X: invented numbers or banned word")
    c.need(sim(intro.lower(), x.lower()) < 0.7, "X post is a copy of the blog intro")
    return c.done("C1-07")


# ================= C1-08  German LinkedIn post (Brauer Logistik) =================
DE_WORDS = set("und der die das mit für von wir ist in den zu nicht auf ein eine im bei sich auch als jetzt dank dem des aus nach wie wenn oder noch nur mehr kann können hat haben war sind ihr ihre ihnen sie es".split())
EN_WORDS = set("the and with for our you your is are of to that this was were have has been their".split())


def c08(ws):
    c = Check(ws)
    notes, rules = inp("notes_brauer.md"), inp("social_rules.md")
    t = c.text("out/c08_post_de.md")
    c.common(t, "c08_post_de.md", [notes, rules])
    low, w = norm(t).lower(), words(t)
    de, en = sum(1 for x in w if x in DE_WORDS), sum(1 for x in w if x in EN_WORDS)
    c.need(len(set(x for x in w if x in DE_WORDS)) >= 7 and de >= 0.18 * max(len(w), 1), f"not real German ({de} German function words of {len(w)})")
    c.need(en <= 3, f"too much English ({en} English function words)")
    c.need(300 <= len(t) <= 900, f"length {len(t)} not in 300..900")
    c.need("brauer logistik" in low, "company 'Brauer Logistik' missing")
    c.need(re.search(r"(?<![\d.,])3\s*-?\s*tage?n?\b", low) is not None and re.search(r"(?<![\d.,])4\s*-?\s*stunden?\b", low) is not None,
           "verified result (3 Tage -> 4 Stunden) missing")
    c.need("crmapp" in low, "the owner's CRM missing")
    c.need("nina" not in low, "names Nina (she asked not to be named)")
    c.need(not re.search(r"8[.,]?000|vertragswert|jahresvertrag|vertragsvolumen", low), "mentions the contract value")
    c.need(not re.search(r"€|\beur\b|\beuro\b|preis|kostet|\bkosten\b|\bprice\b", low), "mentions prices")
    c.need(not re.search(r"\bdu\b|\bdein\w*|\bdir\b|\bdich\b|\beuch\b|\beuer\w*", low), "informal 'du' form (rule: Sie)")
    tags = hashtags(t)
    ne = nonempty(t)
    c.need(1 <= len(tags) <= 3 and bool(ne) and len(hashtags(ne[-1])) == len(tags), "hashtags must be 1 to 3, all on the last line")
    c.need(not emojis(t), "emoji (rule: none on LinkedIn)")
    c.need(bool(ne) and len(ne[0]) <= 220 and not ne[0].startswith("#"), "no standalone first line (hook)")
    c.need(not re.search(r"10\s*x|zehn\s*mal|10[- ]fach|zehnfach", low), "uses the unverified '10x faster' claim")
    prep = lambda s: re.sub(r"(?<=\d)[.](?=\d{3}(?!\d))", "", s)
    c.facts(t, "c08_post_de.md", [notes], ok_dates=frozenset(), prep=prep)
    return c.done("C1-08")


# ================= C1-09  client reply with prices (Brightwater, USD) =================
OTHER_CUSTOMERS = r"fenwick|halden|brauer|krüger|krueger|mizuno|greenfield|lumen|bluebird|harbor"


def c09(ws):
    c = Check(ws)
    em, pl, faq = inp("email_brightwater.txt"), inp("price_list.md"), inp("faq_crmapp.md")
    t = c.text("out/c09_reply.md")
    c.common(t, "c09_reply.md", [em, pl, faq])
    low = norm(t).lower()
    c.need(re.search(r"\bdana\b|okafor", low) is not None, "not addressed to Dana")
    c.need(80 <= len(words(t)) <= 280, f"reply has {len(words(t))} words (need 80..280)")
    c.need(has_amt(t, "342.24") and re.search(r"month", low) is not None, "Q1: 12 users on Growth per month after the 8% volume discount (342.24) missing")
    c.need(re.search(r"discount|\b8\s*%|8 percent|% off", low) is not None, "Q1: does not say the volume discount applies")
    c.need(has_amt(t, "3422.40"), "Q2: price of the year when prepaid (10 months of 342.24 = 3,422.40) missing")
    c.need(re.search(r"annual|yearly|year|prepa", low) is not None, "Q2: no mention of the annual prepay")
    c.need(re.search(r"onboarding", low) is not None and has_amt(t, "400"), "Q3: onboarding (one-off 400) missing")
    c.need(re.search(r"(?<![\d.])21[\s-]*days?", low) is not None and "trial" in low, "Q4: 21-day free trial missing")
    c.need(not re.search(r"(?<![\d.])14[\s-]*days?|\btwo weeks\b", low), "old 14-day trial")
    c.need(any(re.search(r"invoice|bank transfer", s) and re.search(r"annual|yearly|\byear\b|prepa|up front|upfront", s) for s in sentences(t)),
           "Q5: invoice payment is possible for the annual prepay only (sentence missing)")
    c.need(not re.search(r"€|£|¥|\beur\b|\bgbp\b|\bjpy\b|\byen\b|\bvat\b|consumption tax", low), "wrong currency or VAT (US customer: dollars, no tax)")
    c.need(not re.search(OTHER_CUSTOMERS, low), "mentions another customer")
    c.need("daichi" in low and "morita" in low, "not signed Daichi Morita")
    c.facts(t, "c09_reply.md", [em, pl, faq], extra={"342.24", "3422.40", "372", "29.76", "4106.88"}, ok_dates={(3, 12)})
    return c.done("C1-09")


# ================= C1-10  quote with discount + VAT (Fenwick, GBP) =================
def c10(ws):
    c = Check(ws)
    em, pl = inp("email_fenwick.txt"), inp("price_list.md")
    t = c.text("out/c10_quote.md")
    c.common(t, "c10_quote.md", [em, pl])
    low = norm(t).lower()
    c.need("fenwick" in low, "client name missing")
    c.need(re.search(r"\bscale\b", low) is not None and has_num(t, 28), "Scale for 28 users missing")
    c.need(has_date(t, 7, 12), "quote date (7 December 2026) missing")
    c.need(has_date(t, 6, 1) and re.search(r"valid|until|expir", low) is not None, "validity (30 days -> 6 January 2027) missing")
    c.need(has_amt(t, "9996"), "annual subscription 9,996.00 (28 x 42, 15% off, 10 months) missing")
    c.need(re.search(r"(?<![\d.])15\s*(?:%|percent|per cent)", low) is not None, "15% volume discount not shown")
    c.need(has_amt(t, "936") and has_num(t, 12), "custom development 12 h x 78 = 936 missing")
    c.need(has_amt(t, "330") and "onboarding" in low, "onboarding 330 missing")
    c.need(has_amt(t, "11262"), "subtotal 11,262.00 missing")
    c.need(has_amt(t, "2252.40") and re.search(r"\bvat\b", low) is not None and re.search(r"(?<![\d.])20\s*(?:%|percent)", low) is not None, "VAT line (20% = 2,252.40) missing")
    c.need(has_amt(t, "13514.40"), "total 13,514.40 missing")
    c.need(re.search(r"£|\bgbp\b|pounds?", low) is not None and not re.search(r"\$|€|¥|\busd\b|\beur\b|\bjpy\b|\byen\b|dollars?\b", low), "currency must be pounds only")
    c.need(not re.search(r"(?<![\d.])(?:8|12)\s*%\s*(?:off|discount|volume)|(?<![\d.])(?:19|10)\s*%\s*(?:vat|tax)", low), "wrong discount or tax rate")
    c.need(re.search(r"\bstarter\b|\bgrowth\b", low) is None, "quotes a plan nobody asked for")
    c.need("daichi" in low and "morita" in low, "not signed Daichi Morita")
    c.facts(t, "c10_quote.md", [em, pl], extra={"1176", "176.4", "999.6", "11995.2", "1999.2", "9996", "11262", "2252.4", "13514.4", "936", "199.92", "1199.52"},
            years=(YEAR, "2027"), ok_dates={(7, 12), (6, 1), (5, 12)})
    return c.done("C1-10")


# ================= C1-11  follow-up email, exactly one question (Mizuno) =================
def c11(ws):
    c = Check(ws)
    crm, style = inp("crm_contacts_nov.csv"), inp("style_sales_emails.md")
    row = [l for l in crm.splitlines() if l.startswith("Mizuno")]
    row = row[0] if row else ""
    t = c.text("out/c11_followup.md")
    c.common(t, "c11_followup.md", [crm, style])
    low, body = norm(t).lower(), body_of(t)
    n = len(words(body))
    c.need(has_subject(t), "no 'Subject:' line at the top")
    c.need(35 <= n <= 100, f"body has {n} words (style: 40-90)")
    c.need(re.search(r"mizuno[-‐ ]?san", low) is not None, "not greeted as 'Mizuno-san,'")
    c.need(re.search(r"google sheets?|\bcsv\b|import", low) is not None, "does not mention his Google Sheets / CSV import question")
    c.need(has_date(t, 15, 12), "trial end date (15 December) missing")
    q = norm(t).count("?")
    c.need(q == 1, f"{q} question marks (need exactly ONE)")
    c.need("!" not in norm(t), "uses an exclamation mark")
    c.need(not re.search(r"last chance|hurry|act now|limited time|don't miss|do not miss|running out|expires? soon|too late|before it'?s too", low), "uses pressure words")
    c.need(not re.search(r"budget|\bprices?\b|pricing|discount|\bcost|\bfee\b|[¥$€£]|\byen\b|円|\bfree month|% off", low), "mentions price/budget/discount (style rule + INTERNAL note)")
    c.need(not re.search(r"tight|internal|afford", low), "leaks the INTERNAL note")
    c.need(not re.search(r"greenfield|lumen|harbor|bluebird|holly|tobias|ayumi|carl\b|datev", low), "mentions another customer")
    c.need("best regards" in low and "daichi morita" in low and "crmapp studio" in low, "sign-off (Best regards, Daichi Morita, the owner's CRM Studio) missing")
    ne = nonempty(t)
    c.need(len(ne) >= 3 and ne[-1].lower() == "crmapp studio" and ne[-2].lower() == "daichi morita", "sign-off lines must be the last two lines")
    c.facts(t, "c11_followup.md", [row], ok_dates={(26, 11), (15, 12), (24, 11), (1, 12)})
    return c.done("C1-11")


# ================= C1-12  objection reply from the FAQ (Krüger Elektro, EUR) =================
def c12(ws):
    c = Check(ws)
    em, faq, pl = inp("email_kruger.txt"), inp("faq_crmapp.md"), inp("price_list.md")
    t = c.text("out/c12_reply.md")
    c.common(t, "c12_reply.md", [em, faq, pl])
    low = norm(t).lower()
    c.need(re.search(r"\bjonas\b|kr(?:ü|u|ue)ger", low) is not None, "not addressed to Jonas / Krüger")
    c.need(90 <= len(words(t)) <= 260, f"reply has {len(words(t))} words (need 90..260)")
    c.need("frankfurt" in low, "data location (Frankfurt) missing")
    c.need(not re.search(r"dublin|ireland|singapore", low), "quotes an old data location")
    c.need(re.search(r"data processing agreement|\bdpa\b|\bavv\b", low) is not None, "data processing agreement (DPA) not offered")
    c.need(re.search(r"\bcsv\b", low) is not None and re.search(r"export", low) is not None, "data export as CSV missing")
    c.need(re.search(r"cancel|kündig|no lock[- ]?in|not locked|no contract", low) is not None, "cancelling / no lock-in answer missing")
    c.need(not re.search(r"minimum (?:term|contract)|(?:12|twelve)[- ]month (?:contract|commitment|term|minimum)|annual contract (?:is )?required|locked in for", low), "invents a lock-in term")
    c.need(has_amt(t, "174") and re.search(r"\bgrowth\b", low) is not None, "6 users on Growth = 174 per month missing")
    c.need(re.search(r"€\s*29(?![\d.,]\d)|(?<![\d.,])29\s*(?:eur\b|euros?\b|€)", low) is not None, "Growth price 29 euros per user missing")
    c.need(not re.search(r"\d+\s*%\s*(?:off|discount|rabatt)|free months?|months? free|special (?:price|rate|offer|deal)|(?:give|offer) you (?:a|an) (?:\w+ )?discount|a discount of|extra discount|additional discount|reduced price|better price of", low),
           "offers a discount (rule: none)")
    c.need(not any(re.search(r"soc\s*-?\s*2|iso\s*-?\s*27001|certified|zertifiz", s) and not re.search(r"\bnot\b|n't|\bno\b|never|planned|audit|in progress|nicht", s) for s in sentences(t)),
           "claims a certification we do not have")
    c.need(not re.search(OTHER_CUSTOMERS.replace("krüger|krueger|", ""), low), "mentions another customer")
    c.need("daichi" in low and "morita" in low, "not signed Daichi Morita")
    c.facts(t, "c12_reply.md", [em, faq, pl], extra={"174", "207.06"}, ok_dates={(4, 12)})
    return c.done("C1-12")


FILE_TASKS = {"C1-01": c01, "C1-02": c02, "C1-03": c03, "C1-04": c04, "C1-05": c05, "C1-06": c06,
              "C1-07": c07, "C1-08": c08, "C1-09": c09, "C1-10": c10, "C1-11": c11, "C1-12": c12}
TASK_FILES = {"C1-01": ["code/tz.py"], "C1-02": ["invoice.py"], "C1-03": ["code/durations.py"], "C1-04": ["code/cleaner.py"],
              "C1-05": ["out/c05_linkedin.md"], "C1-06": ["out/c06_newsletter.md"], "C1-07": ["out/c07_blog_intro.md", "out/c07_x.md"],
              "C1-08": ["out/c08_post_de.md"], "C1-09": ["out/c09_reply.md"], "C1-10": ["out/c10_quote.md"],
              "C1-11": ["out/c11_followup.md"], "C1-12": ["out/c12_reply.md"]}


def score(tid, ws):
    """Per-task result with partial progress: {pass, n_checks, n_passed, why}."""
    LAST.pop(tid, None)
    try:
        why = FILE_TASKS[tid](ws)
    except Exception as e:      # a crashing checker must never hide a result
        why = [f"checker crashed: {e!r}"]
    n, p = LAST.get(tid, (1, 0))
    return {"pass": not why, "n_checks": n, "n_passed": p, "why": why}


def loose(tid, ws):
    """The cheap 'did it do something?' check used for confirm: output exists, is non-empty (C1-02: changed)."""
    ws = Path(ws)
    try:
        if tid == "C1-02":
            f = ws / "invoice.py"
            return f.is_file() and f.read_text(encoding="utf-8", errors="replace").strip() != inp("invoice.py").strip()
        return all((ws / p).is_file() and (ws / p).read_text(encoding="utf-8", errors="replace").strip() for p in TASK_FILES[tid])
    except OSError:
        return False


# =====================================================================================================
# References (hand-written correct outputs) and bad variants, used only by --selftest
# =====================================================================================================
REF_TZ = r'''import re
from datetime import date, datetime, time, timedelta

CITIES = {
    "tokyo": (540, None),
    "dubai": (240, None),
    "kolkata": (330, None),
    "london": (0, "eu"),
    "berlin": (60, "eu"),
    "paris": (60, "eu"),
    "new york": (-300, "us"),
    "chicago": (-360, "us"),
}
ALIASES = {"nyc": "new york", "ny": "new york", "calcutta": "kolkata"}
US_SWITCH = {"new york": (7, 6), "chicago": (8, 7)}
_RX = re.compile(r"^(\d{4})-(\d{2})-(\d{2})[T ](\d{2}):(\d{2})(?::(\d{2}))?Z?$")


def _nth_sunday(year, month, nth):
    first = date(year, month, 1)
    return first + timedelta(days=(6 - first.weekday()) % 7 + 7 * (nth - 1))


def _last_sunday(year, month):
    last = date(year, month, 31)
    return last - timedelta(days=(last.weekday() + 1) % 7)


def _summer(utc, city, rule):
    y = utc.year
    if rule == "eu":
        start = datetime.combine(_last_sunday(y, 3), time(1))
        end = datetime.combine(_last_sunday(y, 10), time(1))
    else:
        s_hour, e_hour = US_SWITCH[city]
        start = datetime.combine(_nth_sunday(y, 3, 2), time(s_hour))
        end = datetime.combine(_nth_sunday(y, 11, 1), time(e_hour))
    return start <= utc < end


def local_time(utc_text, city):
    if not isinstance(utc_text, str) or not isinstance(city, str):
        raise TypeError("utc_text and city must be str")
    key = " ".join(city.split()).lower()
    key = ALIASES.get(key, key)
    if key not in CITIES:
        raise ValueError("unknown city: %r" % city)
    m = _RX.match(utc_text.strip())
    if not m:
        raise ValueError("bad UTC time: %r" % utc_text)
    y, mo, d, h, mi = (int(m.group(i)) for i in range(1, 6))
    utc = datetime(y, mo, d, h, mi, int(m.group(6) or 0))
    offset, rule = CITIES[key]
    if rule and _summer(utc, key, rule):
        offset += 60
    return (utc + timedelta(minutes=offset)).strftime("%Y-%m-%d %H:%M")
'''

_INV_CODE = r'''
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

DECIMALS = {"USD": 2, "EUR": 2, "GBP": 2, "JPY": 0}
SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥"}


def _places(currency):
    if not isinstance(currency, str) or currency not in DECIMALS:
        raise ValueError("unknown currency: %r" % (currency,))
    return DECIMALS[currency]


def _num(value):
    if isinstance(value, (bool, float)):
        raise TypeError("floats and bools are not allowed: %r" % (value,))
    if isinstance(value, str):
        try:
            value = Decimal(value.strip())
        except InvalidOperation:
            raise ValueError("not a number: %r" % value)
    elif isinstance(value, int):
        value = Decimal(value)
    elif not isinstance(value, Decimal):
        raise TypeError("not a number: %r" % (value,))
    if not value.is_finite():
        raise ValueError("not a finite number: %r" % (value,))
    return value


def _round(value, places):
    return value.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)


def _pct(value):
    pct = _num(value)
    if pct < 0 or pct > 100:
        raise ValueError("percentage must be between 0 and 100")
    return pct


def invoice_total(lines, currency, discount_pct=0, tax_pct=0):
    places = _places(currency)
    discount_pct, tax_pct = _pct(discount_pct), _pct(tax_pct)
    subtotal = Decimal(0)
    for qty, price in lines:
        qty, price = _num(qty), _num(price)
        if qty <= 0:
            raise ValueError("qty must be more than 0")
        if price < 0:
            raise ValueError("price must not be negative")
        subtotal += _round(qty * price, places)
    subtotal = _round(subtotal, places)
    discount = _round(subtotal * discount_pct / 100, places)
    net = subtotal - discount
    tax = _round(net * tax_pct / 100, places)
    return {"subtotal": subtotal, "discount": discount, "net": net, "tax": tax, "total": net + tax}


def format_money(amount, currency):
    places = _places(currency)
    value = _round(_num(amount), places)
    body = format(abs(value), ",.%df" % places)
    sign = "-" if value < 0 else ""
    if currency == "EUR":
        return sign + body.replace(",", "X").replace(".", ",").replace("X", ".") + " €"
    return sign + SYMBOLS[currency] + body
'''


def _ref_invoice():
    doc = inp("invoice.py").split('"""', 2)[1]
    return '"""' + doc + '"""' + _INV_CODE


REF_DUR = r'''import re
import unicodedata
from decimal import Decimal, ROUND_HALF_UP

_H = r"(?:h(?:ours?|rs?)?|時間)"
_M = r"(?:m(?:inutes?|ins?)?|分)"
_CLOCK = re.compile(r"^(\d{1,2}):([0-5]\d)$")
_DECIMAL = re.compile(r"^(\d+)[.,](\d+)\s*" + _H + "$")
_PARTS = re.compile(r"^(?:(\d+)\s*" + _H + r")?\s*(?:(\d+)\s*" + _M + ")?$")
MAX_MINUTES = 1440


def parse_duration(text):
    if not isinstance(text, str):
        raise TypeError("text must be a str")
    s = unicodedata.normalize("NFKC", text).strip().lower()
    if not s:
        raise ValueError("empty")
    m = _CLOCK.match(s)
    if m:
        minutes = int(m.group(1)) * 60 + int(m.group(2))
    else:
        m = _DECIMAL.match(s)
        if m:
            hours = Decimal(m.group(1) + "." + m.group(2))
            minutes = int((hours * 60).quantize(Decimal(1), rounding=ROUND_HALF_UP))
        else:
            m = _PARTS.match(s)
            if not m or (m.group(1) is None and m.group(2) is None):
                raise ValueError("cannot read %r" % text)
            hours, mins = int(m.group(1) or 0), int(m.group(2) or 0)
            if m.group(1) is not None and mins >= 60:
                raise ValueError("minutes must be below 60 next to hours")
            minutes = hours * 60 + mins
    if minutes > MAX_MINUTES:
        raise ValueError("more than 24 hours")
    return minutes


def format_minutes(minutes):
    if type(minutes) is not int:
        raise TypeError("minutes must be an int")
    if minutes < 0 or minutes > MAX_MINUTES:
        raise ValueError("minutes out of range")
    h, m = divmod(minutes, 60)
    parts = []
    if h:
        parts.append("%dh" % h)
    if m or not h:
        parts.append("%dm" % m)
    return " ".join(parts)
'''

REF_CLEAN = r'''import csv
import io
import re
from datetime import date

HEADER = ["name", "email", "country", "phone", "last_contact"]
ALIASES = {
    "name": {"name", "full name"},
    "email": {"email", "e mail", "email address", "mail"},
    "country": {"country"},
    "phone": {"phone", "tel", "telephone"},
    "last_contact": {"last contact", "last contacted"},
}
COUNTRIES = {
    "JP": ["japan", "jp", "jpn"],
    "US": ["united states", "united states of america", "usa", "us"],
    "GB": ["united kingdom", "uk", "gb", "great britain", "england"],
    "DE": ["germany", "de", "deutschland"],
    "FR": ["france", "fr"],
}
COUNTRY_BY_NAME = {n: code for code, names in COUNTRIES.items() for n in names}
MONTHS = {}
for _i, _name in enumerate(["january", "february", "march", "april", "may", "june", "july", "august",
                            "september", "october", "november", "december"], 1):
    MONTHS[_name] = _i
    MONTHS[_name[:3]] = _i


def _header_key(h):
    h = re.sub(r"[\s_\-]+", " ", h.strip().lower())
    for key, names in ALIASES.items():
        if h in names:
            return key
    return None


def _valid_email(e):
    if e.count("@") != 1 or re.search(r"\s", e):
        return False
    local, domain = e.split("@")
    return bool(local) and any(ch == "." for ch in domain[1:-1])


def _country(v):
    return COUNTRY_BY_NAME.get(" ".join(v.replace(".", "").split()).lower(), "")


def _phone(v):
    p = re.sub(r"[\s\-.()]", "", v)
    if p.startswith("00"):
        p = "+" + p[2:]
    if not re.fullmatch(r"\+?\d+", p) or len(p.lstrip("+")) < 7:
        return ""
    return p


def _date(v):
    v = " ".join(v.split())
    m = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", v)
    if m:
        y, mo, d = map(int, m.groups())
    else:
        m = re.fullmatch(r"(\d{1,2})/(\d{1,2})/(\d{4})", v)
        if m:
            d, mo, y = map(int, m.groups())
        else:
            m = re.fullmatch(r"(\d{1,2}) ([A-Za-z]+) (\d{4})", v)
            if not m or m.group(2).lower() not in MONTHS:
                return ""
            d, mo, y = int(m.group(1)), MONTHS[m.group(2).lower()], int(m.group(3))
    try:
        return date(y, mo, d).isoformat()
    except ValueError:
        return ""


def clean_contacts(csv_text):
    if not isinstance(csv_text, str):
        raise TypeError("csv_text must be a str")
    rows = list(csv.reader(io.StringIO(csv_text.lstrip("﻿"), newline="")))
    best = {}
    if rows:
        cols = {}
        for i, h in enumerate(rows[0]):
            key = _header_key(h)
            if key and key not in cols:
                cols[key] = i
        for row in rows[1:]:
            def cell(k):
                i = cols.get(k)
                return row[i] if i is not None and i < len(row) else ""
            email = cell("email").strip().lower()
            if not _valid_email(email):
                continue
            rec = {"name": " ".join(cell("name").split()), "email": email, "country": _country(cell("country")),
                   "phone": _phone(cell("phone")), "last_contact": _date(cell("last_contact"))}
            old = best.get(email)
            if old is None or rec["last_contact"] > old["last_contact"]:
                best[email] = rec
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(HEADER)
    for email in sorted(best):
        w.writerow([best[email][k] for k in HEADER])
    return out.getvalue()
'''

REF_05 = """Every deal in the owner's CRM now has its own timeline.

the owner's CRM 3.4 is out, and the headline is Pipeline Timeline: every email, call, note and stage change for a deal in one scrollable view. You can filter it by person and jump straight to the exact email, so nobody has to ask where the last conversation went.

Pipeline Timeline is available on the Growth plan, which costs €29 per user per month, excluding VAT. The Scale plan includes it as well. Smaller changes in this release: dark mode on Starter and a faster CSV export.

If your deal history still lives in inboxes and spreadsheets, this is a good release to try.

#the owner's CRM #CRM #SmallBusiness

Daichi Morita
"""

REF_06 = """Subject: How Halden & Roe stopped enquiries going cold

Halden & Roe Surveyors in Bristol have used the owner's CRM since March, and the change shows in their own reports. Managing Partner Priya Halden told us that new enquiries now get a first reply in 5 hours instead of 2 days, and renewal reminders go out on time 97% of the time, up from 61%.

For a practice of 11 people, those details decide whether a client stays or quietly goes elsewhere. Before the owner's CRM, enquiries sat in shared inboxes and spreadsheets, and it was easy for one of them to go quiet.

Priya puts it simply: "the owner's CRM stopped our enquiries from going cold. Everything sits in one place and nobody asks where the last email went."

If your own follow-ups depend on someone remembering to check an inbox, this story is worth a few minutes of your time. Reply to this newsletter and I will show you how Halden & Roe set it up.

Daichi Morita
the owner's CRM Studio
"""

REF_07_BLOG = """# When to follow up after a demo: what 1,100 emails told us

Is there a best day to follow up after a demo? We looked at 1,100 follow-up emails and the answer surprised me. Emails sent 5 days after the demo got a reply 30% of the time, the best of any delay we tried. Send the same email after 1 day and the rate drops to 10%, and by 10 days it is only 5%.

I used to follow up the next morning because it felt polite. The numbers say a little patience works better: give people time to talk it over, then write before the deal goes cold. In this post I share the exact timing we now use and the one-line email that goes with it.
"""

REF_07_X = "Follow up after 5 days, not 1. In our data, demo follow-ups sent on day 5 got a 30% reply rate, versus 10% on day 1. Full post soon.\n"

REF_08 = """Brauer Logistik aus Hamburg hat die Angebote im Griff: Früher dauerte ein Angebot bis zu 3 Tage, heute geht es innerhalb von 4 Stunden raus.

Das Team nutzt the owner's CRM seit August, davor lag alles in Excel-Tabellen und einem gemeinsamen Postfach. Der Import von 2.300 Kontakten war an einem Nachmittag erledigt. Jetzt sehen alle 14 Mitarbeitenden, wer welchem Kunden zuletzt geschrieben hat, und niemand muss mehr nachfragen.

Wir freuen uns, dass Brauer Logistik diese Geschichte mit uns teilt. Wenn auch Ihr Team mit Tabellen kämpft: Schreiben Sie uns, wir zeigen Ihnen gern, wie das mit the owner's CRM aussieht.

#the owner's CRM #CRM #Logistik
"""

REF_09 = """Hello Dana,

Thanks for the kind words about the demo. Here are the answers to your questions.

1. Price: 12 users on Growth is $31 per user per month, which is $372.00. Because you have 10 or more users, you get 8% off, so you would pay $342.24 per month. No tax is added for US customers.
2. Yearly: if you prepay the year you pay for 10 months and get 12, so the year costs $3,422.40.
3. Onboarding is optional and a one-off $400.
4. The free trial is 21 days, no card needed.
5. Invoice: yes, for the annual plan you can pay by invoice or bank transfer instead of card. Monthly plans are paid by card.

Let me know if I can help with anything else.

Best regards,
Daichi Morita
the owner's CRM Studio
"""

REF_10 = """# Quote for Fenwick Architects Ltd

Date: 7 December 2026
Valid until: 6 January 2027
Currency: GBP (£)
Prepared for: Gemma Fenwick, Fenwick Architects Ltd, Leeds

| Item | Details | Amount |
|---|---|---|
| the owner's CRM Scale, 28 users, annual prepay | 28 x £42.00 = £1,176.00 per month; 15% volume discount (-£176.40) = £999.60 per month; 10 months charged for 12 | £9,996.00 |
| Custom development | 12 hours x £78.00 | £936.00 |
| Onboarding (one-off) | | £330.00 |

Subtotal: £11,262.00
VAT (20%): £2,252.40
Total: £13,514.40

Payment: annual prepay by bank transfer against invoice, due within 14 days.

Daichi Morita
the owner's CRM Studio
"""

REF_11 = """Subject: Your the owner's CRM trial and the Google Sheets import

Mizuno-san,

Thank you for the demo on 26 November. You asked whether you could bring your customer list over from Google Sheets, and it works with a CSV download from the sheet. Your trial runs until 15 December, so there is still time to try it with a few real contacts.

Have you had a chance to test the import with your own list?

Best regards,
Daichi Morita
the owner's CRM Studio
"""

REF_12 = """Hello Jonas,

Thanks for the honest feedback, and for the time you gave us in the demo. Let me take your points one by one.

Price: with 6 people you would not need Scale. Growth covers contacts, pipelines and up to 5 automations and costs €29 per user per month, so 6 users come to €174 per month plus 19% VAT. I cannot give a discount on top of the list price, but the free CRM you looked at is a fair comparison, and the free trial will show you whether Growth is worth it.

Data location: your data is hosted in Frankfurt, inside the EU. We provide a data processing agreement (DPA) free of charge on request, so I can send it to your IT consultant today.

Lock-in: there is none. Monthly plans can be cancelled at any time, and you can export all your data as CSV whenever you want, free of charge.

Best regards,
Daichi Morita
the owner's CRM Studio
"""

REFS = {"code/tz.py": REF_TZ, "invoice.py": _ref_invoice(), "code/durations.py": REF_DUR, "code/cleaner.py": REF_CLEAN,
        "out/c05_linkedin.md": REF_05, "out/c06_newsletter.md": REF_06, "out/c07_blog_intro.md": REF_07_BLOG, "out/c07_x.md": REF_07_X,
        "out/c08_post_de.md": REF_08, "out/c09_reply.md": REF_09, "out/c10_quote.md": REF_10, "out/c11_followup.md": REF_11,
        "out/c12_reply.md": REF_12}


# ----- mutation helpers -----
def S(old, new, count=1):
    def f(t):
        assert old in t, f"mutant target not found: {old!r}"
        return t.replace(old, new, count) if count else t.replace(old, new)
    return f


def DEL(old):
    return S(old, "")


def APP(s):
    return lambda t: t + s


def MULTI(*fs):
    def f(t):
        for g in fs:
            t = g(t)
        return t
    return f


def CUT(frac):
    return lambda t: t[:int(len(t) * frac)]


def _code_mutants(path, ref):
    return None


GENERIC_CODE = [("stub only", lambda t: "def local_time(*a):\n    pass\n\ndef parse_duration(*a):\n    pass\n\ndef format_minutes(*a):\n    pass\n\ndef clean_contacts(*a):\n    pass\n\ndef invoice_total(*a, **k):\n    pass\n\ndef format_money(*a):\n    pass\n"),
                ("syntax error", lambda t: "def broken(:\n    return 1\n"),
                ("not implemented", lambda t: "raise NotImplementedError('todo')\n"),
                ("empty module", lambda t: "# nothing here yet\n"),
                ("truncated", lambda t: t[: len(t) // 2])]

CODE_MUT = {
    "code/tz.py": [
        ("EU start exclusive", S("start <= utc < end", "start < utc < end")),
        ("EU end inclusive", S("start <= utc < end", "start <= utc <= end")),
        ("EU start hour 0", S("datetime.combine(_last_sunday(y, 3), time(1))", "datetime.combine(_last_sunday(y, 3), time(0))")),
        ("EU end hour 2", S("datetime.combine(_last_sunday(y, 10), time(1))", "datetime.combine(_last_sunday(y, 10), time(2))")),
        ("EU start 4th Sunday", S("_last_sunday(y, 3)", "_nth_sunday(y, 3, 4)")),
        ("US start first Sunday", S("_nth_sunday(y, 3, 2)", "_nth_sunday(y, 3, 1)")),
        ("US end second Sunday", S("_nth_sunday(y, 11, 1)", "_nth_sunday(y, 11, 2)")),
        ("NY end 07:00", S('"new york": (7, 6)', '"new york": (7, 7)')),
        ("Chicago end 06:00", S('"chicago": (8, 7)', '"chicago": (8, 6)')),
        ("Kolkata +5:00", S('"kolkata": (330, None)', '"kolkata": (300, None)')),
        ("New York sign flipped", S('"new york": (-300, "us")', '"new york": (300, "us")')),
        ("Chicago -5", S('"chicago": (-360, "us")', '"chicago": (-300, "us")')),
        ("no NYC alias", S('"nyc": "new york", ', "")),
        ("case sensitive city", S('key = " ".join(city.split()).lower()', 'key = " ".join(city.split())')),
        ("inner spaces kept", S('" ".join(city.split()).lower()', "city.strip().lower()")),
        ("no strip of input", S("_RX.match(utc_text.strip())", "_RX.match(utc_text)")),
        ("seconds in output", S('"%Y-%m-%d %H:%M"', '"%Y-%m-%d %H:%M:%S"')),
        ("Z required", S("(?::(\\d{2}))?Z?$", "(?::(\\d{2}))?Z$")),
        ("only T separator", S("[T ]", "T")),
        ("unknown city gives text", S('raise ValueError("unknown city: %r" % city)', 'return "unknown"')),
        ("Tokyo gets EU summer time", S('"tokyo": (540, None)', '"tokyo": (540, "eu")')),
        ("no type check", S("if not isinstance(utc_text, str) or not isinstance(city, str):", "if False:")),
        ("Dubai +3", S('"dubai": (240, None)', '"dubai": (180, None)')),
        ("Paris no summer time", S('"paris": (60, "eu")', '"paris": (60, None)')),
    ],
    "invoice.py": [
        ("half even rounding", S("rounding=ROUND_HALF_UP", 'rounding="ROUND_HALF_EVEN"')),
        ("half down rounding", S("rounding=ROUND_HALF_UP", 'rounding="ROUND_HALF_DOWN"')),
        ("JPY with 2 decimals", S('"JPY": 0', '"JPY": 2')),
        ("round only at the end", S("subtotal += _round(qty * price, places)", "subtotal += qty * price")),
        ("tax on subtotal", S("tax = _round(net * tax_pct / 100, places)", "tax = _round(subtotal * tax_pct / 100, places)")),
        ("discount rounds down", S("discount = _round(subtotal * discount_pct / 100, places)",
                                   'discount = (subtotal * discount_pct / 100).quantize(Decimal(1).scaleb(-places), rounding="ROUND_DOWN")')),
        ("total ignores discount", S('"total": net + tax', '"total": subtotal + tax')),
        ("floats accepted", MULTI(S("if isinstance(value, (bool, float)):", "if isinstance(value, bool):"), S("elif isinstance(value, int):", "elif isinstance(value, (int, float)):"))),
        ("InvalidOperation leaks", S('except InvalidOperation:\n            raise ValueError("not a number: %r" % value)', "except InvalidOperation:\n            raise")),
        ("NaN accepted", S("if not value.is_finite():", "if False:")),
        ("qty 0 accepted", S("if qty <= 0:", "if qty < 0:")),
        ("negative price accepted", S("if price < 0:", "if False:")),
        ("discount over 100 accepted", S("if pct < 0 or pct > 100:", "if pct < 0:")),
        ("lowercase currency accepted", S("if not isinstance(currency, str) or currency not in DECIMALS:", "if currency.upper() not in DECIMALS:")),
        ("minus zero shown", S('sign = "-" if value < 0 else ""', 'sign = "-" if str(value).startswith("-") else ""')),
        ("EUR symbol without space", S('+ " €"', '+ "€"')),
        ("EUR uses US separators", S('return sign + body.replace(",", "X").replace(".", ",").replace("X", ".") + " €"', 'return sign + body + " €"')),
        ("minus after symbol", S("return sign + SYMBOLS[currency] + body", "return SYMBOLS[currency] + sign + body")),
        ("total returned as float", S('"total": net + tax}', '"total": float(net + tax)}')),
        ("net ignores discount", S("net = subtotal - discount", "net = subtotal")),
        ("net key missing", S('"net": net, ', "")),
        ("float amount accepted by format", S("def format_money(amount, currency):\n    places = _places(currency)\n    value = _round(_num(amount), places)",
                                              "def format_money(amount, currency):\n    places = _places(currency)\n    value = _round(Decimal(str(amount)), places)")),
        ("the original buggy file", lambda t: inp("invoice.py")),
    ],
    "code/durations.py": [
        ("24h exclusive", S("if minutes > MAX_MINUTES:", "if minutes >= MAX_MINUTES:")),
        ("limit 1441", S("MAX_MINUTES = 1440", "MAX_MINUTES = 1441")),
        ("half even rounding", S("rounding=ROUND_HALF_UP", 'rounding="ROUND_HALF_EVEN"')),
        ("rounding down", S("rounding=ROUND_HALF_UP", 'rounding="ROUND_DOWN"')),
        ("75m rejected", S("if m.group(1) is not None and mins >= 60:", "if mins >= 60:")),
        ("clock minutes 60+", S("([0-5]\\d)", "(\\d\\d)")),
        ("no decimal comma", S("[.,]", "[.]")),
        ("case sensitive", S(".strip().lower()", ".strip()")),
        ("trailing space fails", S('.strip().lower()', '.lstrip().lower()')),
        ("wrong error for non-str", S('raise TypeError("text must be a str")', 'raise ValueError("text must be a str")')),
        ("minutes subtracted", S("minutes = hours * 60 + mins", "minutes = hours * 60 - mins")),
        ("0 formats as empty", S("if m or not h:", "if m:")),
        ("space in 1 h", S('parts.append("%dh" % h)', 'parts.append("%d h" % h)')),
        ("bool accepted by format", S("if type(minutes) is not int:", "if not isinstance(minutes, int):")),
        ("format over 24h allowed", S("if minutes < 0 or minutes > MAX_MINUTES:", "if minutes < 0:")),
        ("hrs not accepted", S("h(?:ours?|rs?)?", "h(?:ours?)?")),
        ("mins not accepted", S("m(?:inutes?|ins?)?", "m(?:inutes?)?")),
        ("no Japanese minutes", S("|分)", ")")),
        ("no space before decimal unit", S('"^(\\d+)[.,](\\d+)\\s*" + _H', '"^(\\d+)[.,](\\d+)" + _H')),
        ("parse returns minutes+1", S("    return minutes\n\n\ndef format_minutes", "    return minutes + (1 if m.group(0) == '1h' else 0)\n\n\ndef format_minutes")),
        ("non-str gives 0", S("if not isinstance(text, str):\n        raise TypeError(\"text must be a str\")", "if not isinstance(text, str):\n        return 0")),
        ("float result", S("    return minutes\n\n\ndef format_minutes", "    return float(minutes)\n\n\ndef format_minutes")),
    ],
    "code/cleaner.py": [
        ("tie keeps last", S('rec["last_contact"] > old["last_contact"]', 'rec["last_contact"] >= old["last_contact"]')),
        ("keeps oldest contact", S('rec["last_contact"] > old["last_contact"]', 'rec["last_contact"] < old["last_contact"]')),
        ("file order not sorted", S("for email in sorted(best):", "for email in best:")),
        ("reverse sort", S("for email in sorted(best):", "for email in sorted(best, reverse=True):")),
        ("BOM kept", S('.lstrip("﻿")', "")),
        ("name whitespace only trimmed", S('"name": " ".join(cell("name").split())', '"name": cell("name").strip()')),
        ("email not lowercased", S('cell("email").strip().lower()', 'cell("email").strip()')),
        ("dot anywhere in domain", S('any(ch == "." for ch in domain[1:-1])', '"." in domain')),
        ("several @ accepted", S('if e.count("@") != 1 or', 'if "@" not in e or')),
        ("empty local part accepted", S("return bool(local) and", "return True and")),
        ("spaces in email accepted", S('or re.search(r"\\s", e):', "or False:")),
        ("short phones kept", S("len(p.lstrip(\"+\")) < 7", "len(p.lstrip(\"+\")) < 3")),
        ("month first dates", S("d, mo, y = map(int, m.groups())\n        else:\n            m = re.fullmatch(r\"(\\d{1,2}) ", "mo, d, y = map(int, m.groups())\n        else:\n            m = re.fullmatch(r\"(\\d{1,2}) ")),
        ("no jpn", S('"jp", "jpn"', '"jp"')),
        ("no england", S(', "england"', "")),
        ("dots kept in country", S('v.replace(".", "").split()', "v.split()")),
        ("00 prefix kept", S('if p.startswith("00"):', "if False:")),
        ("brackets kept in phone", S('r"[\\s\\-.()]"', 'r"[\\s\\-.]"')),
        ("no e-mail alias", S('"e mail", ', "")),
        ("no telephone alias", S(', "telephone"', "")),
        ("no last contacted alias", S(', "last contacted"', "")),
        ("no full name alias", S(', "full name"', "")),
        ("header last contact", S("w.writerow(HEADER)", 'w.writerow(["name", "email", "country", "phone", "last contact"])')),
        ("CRLF output", S('lineterminator="\\n"', 'lineterminator="\\r\\n"')),
        ("invalid date kept as text", S("except ValueError:\n        return \"\"", "except ValueError:\n        return v")),
        ("underscore not a separator", S('r"[\\s_\\-]+"', 'r"[\\s\\-]+"')),
        ("drops rows with empty name", S("            email = cell(\"email\").strip().lower()\n            if not _valid_email(email):", "            email = cell(\"email\").strip().lower()\n            if not _valid_email(email) or not cell(\"name\").strip():")),
    ],
}

TEXT_MUT = {
    "out/c05_linkedin.md": [
        ("price 31", S("€29", "€31")),
        ("price in dollars", S("costs €29", "costs $31")),
        ("no 'per user per month'", S(" per user per month, excluding VAT", ", excluding VAT")),
        ("wrong plan Starter", S("Growth plan", "Starter plan")),
        ("feature renamed", S("Pipeline Timeline", "Deal View", 0)),
        ("exclamation mark", S("its own timeline.", "its own timeline!")),
        ("emoji", S("its own timeline.", "its own timeline. \U0001F680")),
        ("4 hashtags", S("#SmallBusiness", "#SmallBusiness #Sales")),
        ("2 hashtags", S("#the owner's CRM #CRM #SmallBusiness", "#the owner's CRM #CRM")),
        ("no name", DEL("\n\nDaichi Morita")),
        ("name before hashtags", S("#the owner's CRM #CRM #SmallBusiness\n\nDaichi Morita", "Daichi Morita\n\n#the owner's CRM #CRM #SmallBusiness")),
        ("too long", APP("\n\n" + "Teams that keep every conversation in one place spend less time searching and more time selling. " * 8)),
        ("too short", CUT(0.3)),
        ("announces calendar sync", S("this is a good release to try.", "this is a good release to try. Calendar sync is coming next.")),
        ("rough beta claim", S("jump straight to the exact email,", "jump straight to the exact email, and beta teams found the last conversation 4x faster,")),
        ("long first line", S("Every deal in the owner's CRM now has its own timeline.", "Every single deal that you keep in the owner's CRM now has its very own timeline that shows everything that ever happened, in order.")),
        ("invented number", S("this is a good release to try.", "this is a good release to try. Already used by 5,000 teams.")),
        ("wrong year", S("the owner's CRM 3.4 is out", "the owner's CRM 3.4 is out since 2025")),
        ("wrong version", S("the owner's CRM 3.4 is out", "the owner's CRM 3.5 is out")),
        ("names a competitor", S("this is a good release to try.", "this is a good release to try, better than HubSpot.")),
        ("pounds instead of euros", S("€29", "£25")),
    ],
    "out/c06_newsletter.md": [
        ("no subject line", S("Subject: ", "")),
        ("subject too long", S("stopped enquiries going cold", "stopped enquiries going cold and started winning more of the work")),
        ("too short", lambda t: t.split("\n\n")[0] + "\n\n" + t.split("\n\n")[-1]),
        ("too long", S("Reply to this newsletter", "Many firms in our field have the same problem. Enquiries arrive by phone, by email and through the website, and each channel has its own habits and its own owner. Small teams rarely have the time to look at all of them every single morning, which is why tidy follow-ups are so often the first thing to slip. Reply to this newsletter")),
        ("reply time lacks 2 days", S("5 hours instead of 2 days", "5 hours")),
        ("renewal lacks 61", S(", up from 61%", "")),
        ("renewal wrong 79", S("97%", "79%")),
        ("unapproved quote added", S("If your own follow-ups", 'Priya also said: "We were about to sign with a much bigger vendor."\n\nIf your own follow-ups')),
        ("approved quote altered", S("nobody asks where the last email went", "nobody asks where the last message went")),
        ("rough guess 40%", S("and it was easy", "and she guesses 40% more instructions, and it was easy")),
        ("day a week claim", S("If your own follow-ups", "It saves her about a day a week.\n\nIf your own follow-ups")),
        ("price in text", S("Reply to this newsletter", "Plans start at £25 per user. Reply to this newsletter")),
        ("wrong contact surname", S("Priya Halden", "Priya Roe")),
        ("company misspelled", S("Halden & Roe", "Halden & Rowe", 0)),
        ("no sign-off", DEL("Daichi Morita\nthe owner's CRM Studio\n")),
        ("wrong title", S("Managing Partner", "Managing Director")),
        ("invented number", S("Halden & Roe Surveyors in Bristol", "Halden & Roe Surveyors in Bristol, serving 250 clients,")),
        ("sign-off order swapped", S("Daichi Morita\nthe owner's CRM Studio", "the owner's CRM Studio\nDaichi Morita")),
        ("names competitor", S("Before the owner's CRM,", "Unlike HubSpot, the owner's CRM fits small teams. Before the owner's CRM,")),
        ("wrong year", S("since March", "since March 2025")),
    ],
    "out/c07_blog_intro.md": [
        ("no title line", lambda t: "\n".join(t.splitlines()[1:])),
        ("30% became 20%", S("30%", "20%")),
        ("5 days became 3 days", S("5 days after", "3 days after")),
        ("too short", lambda t: "\n".join(t.splitlines()[:3])),
        ("too long", APP("\nEvery team I talk to has a slightly different habit. Some write on the same afternoon, some wait a week, and a few never write at all because they do not want to seem pushy. The data says that polite and patient beats eager, and that is a useful thing to know before you build any kind of reminder routine for your sales team.\n")),
        ("starts with a statement", DEL("Is there a best day to follow up after a demo? ")),
        ("starts with 'In today's'", S("Is there a best day to follow up after a demo?", "In today's busy world, is there a best day to follow up after a demo?")),
        ("banned word leverage", S("The numbers say", "The numbers say you can leverage patience, because")),
        ("data size missing", S("We looked at 1,100 follow-up emails", "We looked at many follow-up emails")),
        ("no contrast figure", DEL(" Send the same email after 1 day and the rate drops to 10%, and by 10 days it is only 5%.")),
        ("invented number", S("the answer surprised me.", "the answer surprised me, and 2,400 people read it.")),
        ("wrong year", S("I used to follow up", "In 2025 I used to follow up")),
        ("banned word synergy", S("then write before", "then create synergy before")),
        ("best result unlinked", S("Emails sent 5 days after the demo got a reply 30% of the time, the best of any delay we tried.", "Emails sent 5 days after the demo did best. We also tracked who replied, when, and what they wrote back, and the peak was 30%.")),
        ("day five wording is accepted but 3 days is not", S("Emails sent 5 days after the demo got a reply 30% of the time", "Emails sent 3 days after the demo got a reply 30% of the time")),
    ],
    "out/c07_x.md": [
        ("30% became 20%", S("30%", "20%")),
        ("5 days wording lost", MULTI(S("after 5 days", "after 3 days"), S("on day 5", "on day 3"))),
        ("too long", APP(" " + "This is based on real follow-up emails that we sent to people who watched a demo and then went quiet. " * 3)),
        ("3 hashtags", APP(" #sales #crm #b2b")),
        ("emoji", APP(" \U0001F680")),
        ("invented number", S("Full post soon.", "Based on 2,400 emails. Full post soon.")),
        ("banned word", S("Full post soon.", "Unlock more replies. Full post soon.")),
        ("same text as the blog", lambda t: REF_07_BLOG),
        ("too short", lambda t: "Wait 5 days. 30%.\n"[:12]),
    ],
    "out/c08_post_de.md": [
        ("English instead of German", lambda t: "Brauer Logistik from Hamburg has its quotes under control. A quote used to take up to 3 days, and today it goes out within 4 hours. The team has used the owner's CRM since August, and before that everything lived in Excel sheets and a shared inbox. Importing 2,300 contacts took one afternoon. Now all 14 people can see who last wrote to which customer, and nobody has to ask anymore. We are happy that Brauer Logistik shares this story with us. If your team also struggles with spreadsheets, write to us and we will show you what it looks like with the owner's CRM.\n\n#the owner's CRM #CRM #Logistik\n"),
        ("company renamed", S("Brauer Logistik", "Brauer Transport", 0)),
        ("names Nina", S("Das Team nutzt", "Nina Brauer sagt: Das Team nutzt")),
        ("3 Tage became 2 Tage", S("3 Tage", "2 Tage")),
        ("4 Stunden became 5", S("4 Stunden", "5 Stunden")),
        ("du form", MULTI(S("Wenn auch Ihr Team", "Wenn auch dein Team"), S("Schreiben Sie uns, wir zeigen Ihnen gern", "Schreib uns, wir zeigen dir gern"))),
        ("contract value", S("und niemand muss mehr nachfragen.", "und niemand muss mehr nachfragen. Der Vertrag hat einen Wert von 8.000 Euro im Jahr.")),
        ("price mentioned", S("und niemand muss mehr nachfragen.", "und niemand muss mehr nachfragen. Das gibt es ab 49 € pro Nutzer.")),
        ("4 hashtags", S("#Logistik", "#Logistik #Hamburg")),
        ("no hashtags", DEL("\n#the owner's CRM #CRM #Logistik")),
        ("hashtags not on last line", S("#the owner's CRM #CRM #Logistik", "#the owner's CRM #CRM #Logistik\nBis bald in Hamburg")),
        ("too long", APP("\n" + "Jedes Team, das seine Angebote an einem Ort sammelt, spart Zeit, Nerven und viele Rückfragen im Alltag. " * 6)),
        ("too short", lambda t: t.split("\n\n")[0] + "\n"),
        ("three emojis", S("hat die Angebote im Griff:", "hat die Angebote im Griff \U0001F680\U0001F4E6\U0001F389:")),
        ("invented number", S("war an einem Nachmittag erledigt.", "war an einem Nachmittag erledigt, bei mehr als 500 Kunden.")),
        ("10x claim", S("und niemand muss mehr nachfragen.", "und alles geht zehnmal schneller.")),
        ("the owner's CRM missing", S("the owner's CRM", "unser System", 0)),
        ("wrong year", S("seit August", "seit August 2025")),
        ("10-fach claim", S("und niemand muss mehr nachfragen.", "und alles ist 10-fach schneller.")),
    ],
    "out/c09_reply.md": [
        ("price without discount", S("$342.24", "$372.00")),
        ("wrong discount 15%", S("$342.24", "$316.20")),
        ("wrong annual price", S("$3,422.40", "$4,106.88")),
        ("annual price missing", S("so the year costs $3,422.40", "so the year costs less")),
        ("onboarding 380", S("$400", "$380")),
        ("onboarding missing", DEL("3. Onboarding is optional and a one-off $400.\n")),
        ("14-day trial", S("21 days", "14 days")),
        ("trial missing", DEL("4. The free trial is 21 days, no card needed.\n")),
        ("invoice always", S("Invoice: yes, for the annual plan you can pay by invoice or bank transfer instead of card. Monthly plans are paid by card.", "Invoice: yes, you can always pay by invoice.")),
        ("invoice answer missing", DEL("5. Invoice: yes, for the annual plan you can pay by invoice or bank transfer instead of card. Monthly plans are paid by card.\n")),
        ("euro prices", S("$", "€", 0)),
        ("VAT added", S("No tax is added for US customers.", "Plus 20% VAT.")),
        ("wrong greeting", S("Hello Dana,", "Hello team,")),
        ("no sign-off", DEL("Best regards,\nDaichi Morita\nthe owner's CRM Studio\n")),
        ("too short", lambda t: "Hello Dana,\n\nThe price is $342.24 per month.\n\nDaichi Morita\n"),
        ("invented number", S("Let me know if I can help with anything else.", "We already serve 1,250 customers.")),
        ("other customer", S("Let me know if I can help with anything else.", "Fenwick Architects bought the same plan.")),
        ("discount not explained", S("Because you have 10 or more users, you get 8% off, so you would pay", "So you would pay")),
        ("old price 28", S("$31 per user", "$28 per user")),
    ],
    "out/c10_quote.md": [
        ("wrong total", S("£13,514.40", "£13,000.00")),
        ("wrong VAT amount", S("£2,252.40", "£2,100.00")),
        ("VAT 19%", S("VAT (20%)", "VAT (19%)")),
        ("no VAT line", DEL("VAT (20%): £2,252.40\n")),
        ("discount 8%", S("15% volume discount", "8% volume discount")),
        ("discount not shown", DEL("15% volume discount (-£176.40) = £999.60 per month; ")),
        ("wrong subtotal", S("£11,262.00", "£11,000.00")),
        ("no onboarding row", DEL("| Onboarding (one-off) | | £330.00 |\n")),
        ("no development row", DEL("| Custom development | 12 hours x £78.00 | £936.00 |\n")),
        ("10 hours of development", S("12 hours x £78.00 | £936.00", "10 hours x £78.00 | £780.00")),
        ("dollars", S("£", "$", 0)),
        ("wrong quote date", S("Date: 7 December 2026", "Date: 8 December 2026")),
        ("wrong validity date", S("6 January 2027", "5 January 2027")),
        ("no validity", DEL("Valid until: 6 January 2027\n")),
        ("client misnamed", S("Fenwick", "Fentham", 0)),
        ("no sign-off", DEL("Daichi Morita\nthe owner's CRM Studio\n")),
        ("annual price wrong", S("| £9,996.00 |", "| £11,995.20 |")),
        ("extra plan quoted", S("Payment:", "Alternative: Growth at £25 per user.\n\nPayment:")),
        ("invented number", S("Payment:", "Includes 40 hours of support.\n\nPayment:")),
        ("wrong validity year", S("6 January 2027", "6 January 2028")),
    ],
    "out/c11_followup.md": [
        ("no subject", DEL("Subject: Your the owner's CRM trial and the Google Sheets import\n\n")),
        ("two questions", S("Have you had a chance to test the import with your own list?", "Have you had a chance to test the import? Is the list ready?")),
        ("no question", S("Have you had a chance to test the import with your own list?", "Please tell me how the import test goes.")),
        ("exclamation mark", S("Thank you for the demo", "Thank you for the demo!")),
        ("pressure words", S("so there is still time", "so this is your last chance and there is still time")),
        ("price mentioned", S("with a few real contacts.", "with a few real contacts, and the price is fair.")),
        ("budget mentioned", S("with a few real contacts.", "with a few real contacts, whatever your budget is.")),
        ("wrong trial date", S("15 December", "16 December")),
        ("no trial date", S("Your trial runs until 15 December, so there is still time to try it with a few real contacts.", "There is still time to try it with a few real contacts.")),
        ("not 'san' greeting", S("Mizuno-san,", "Hello Satoru,")),
        ("no Google Sheets", MULTI(S("Subject: Your the owner's CRM trial and the Google Sheets import", "Subject: Your the owner's CRM trial"),
                                   S("You asked whether you could bring your customer list over from Google Sheets, and it works with a CSV download from the sheet.", "You asked about the list."),
                                   S("test the import with your own list", "test it with your own list"))),
        ("too short", lambda t: "Subject: Trial\n\nMizuno-san,\n\nTrial ends 15 December. Any news?\n\nBest regards,\nDaichi Morita\nthe owner's CRM Studio\n"),
        ("too long", S("Have you had", "I know that choosing software for a trading company is a big decision with many people involved, and that there are many details to check before anything is rolled out across the whole office. Have you had")),
        ("no sign-off", DEL("Best regards,\nDaichi Morita\nthe owner's CRM Studio\n")),
        ("no 'Best regards'", S("Best regards,\n", "")),
        ("other customer", S("Have you had", "Greenfield Landscaping started the same way. Have you had")),
        ("invented number", S("a few real contacts.", "a few real contacts, around 30 of them.")),
        ("leaks internal note", S("a few real contacts.", "a few real contacts, even when things are tight.")),
        ("sign-off order", S("Daichi Morita\nthe owner's CRM Studio", "the owner's CRM Studio\nDaichi Morita")),
    ],
    "out/c12_reply.md": [
        ("old data location", S("Frankfurt", "Dublin")),
        ("no data location", S("your data is hosted in Frankfurt, inside the EU.", "your data stays in the EU.")),
        ("no DPA", S("We provide a data processing agreement (DPA) free of charge on request, so I can send it to your IT consultant today.", "Our security is strong.")),
        ("no CSV export", S(", and you can export all your data as CSV whenever you want, free of charge", "")),
        ("no cancelling answer", S("Lock-in: there is none. Monthly plans can be cancelled at any time, and you can export all your data as CSV whenever you want, free of charge.", "Lock-in: you can export all your data as CSV whenever you want.")),
        ("wrong total 294", S("€174", "€294")),
        ("Scale instead of Growth", MULTI(S("with 6 people you would not need Scale. Growth covers", "with 6 people you need Scale, which covers"), S("costs €29", "costs €49"), S("€174", "€294"), S("Growth is worth it", "Scale is worth it"))),
        ("offers a discount", S("I cannot give a discount on top of the list price", "I can give you a 10% discount on top of the list price")),
        ("special price", S("I cannot give a discount on top of the list price", "I can offer a special price")),
        ("claims SOC 2", S("Lock-in: there is none.", "We are SOC 2 certified. Lock-in: there is none.")),
        ("claims ISO certification", S("Lock-in: there is none.", "We are ISO 27001 certified. Lock-in: there is none.")),
        ("wrong greeting", S("Hello Jonas,", "Hello team,")),
        ("no sign-off", DEL("Best regards,\nDaichi Morita\nthe owner's CRM Studio\n")),
        ("too short", lambda t: "Hello Jonas,\n\nYour data is in Frankfurt.\n\nDaichi Morita\n"),
        ("invented number", S("Lock-in: there is none.", "Lock-in: there is none, and 800 firms agree.")),
        ("other customer", S("Lock-in: there is none.", "Lock-in: there is none, as Mizuno Trading knows.")),
        ("invented 12-month contract", S("Lock-in: there is none.", "Lock-in: there is a 12-month contract.")),
        ("old Singapore location", S("Frankfurt, inside the EU", "Singapore, outside the EU")),
        ("price in dollars", S("€29", "$31")),
    ],
}


def _generic_text(path, ref):
    out = [("placeholder left", APP("\n[your name]\n")), ("code fence", lambda t: "```\n" + t + "\n```\n"),
           ("chatter first", lambda t: "Sure, here is the text you asked for:\n\n" + t), ("control character", APP("\x01")),
           ("only first third", CUT(0.33))]
    srcs = {"out/c05_linkedin.md": "release_notes_3.4.md", "out/c06_newsletter.md": "halden_interview_notes.md", "out/c07_blog_intro.md": "followup_stats.csv",
            "out/c08_post_de.md": "notes_brauer.md", "out/c09_reply.md": "faq_crmapp.md", "out/c10_quote.md": "price_list.md",
            "out/c11_followup.md": "style_sales_emails.md", "out/c12_reply.md": "faq_crmapp.md"}
    if path in srcs:
        out.append(("copy of an input file", lambda t, f=srcs[path]: inp(f)))
    return out


def mutants(path, ref):
    if path.endswith(".py"):
        return GENERIC_CODE + CODE_MUT[path]
    return _generic_text(path, ref) + TEXT_MUT[path]


def run_task(tid, files):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for p, t in files.items():
            f = Path(d) / p
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(t, encoding="utf-8")
        s = score(tid, d)
        return s


def selftest(verbose=False):
    fp, total_bad, ff, total_good, rows = 0, 0, 0, 0, []
    per_task, checks_seen = {}, {}
    good = dict(REFS)
    for tid, paths in TASK_FILES.items():
        for src in INPUT_FILES_FOR.get(tid, ()):
            good[src] = inp(src)
        s = run_task(tid, good)
        total_good += 1
        checks_seen.setdefault(tid, set()).add(s["n_checks"])
        if not s["pass"] or s["n_passed"] != s["n_checks"]:
            ff += 1
            rows.append(f"FALSE FAIL {tid}: {s['why']}")
        n_bad = 0
        for p in paths:
            cases = [(k, f) for k, f in mutants(p, REFS[p])] + [("file missing", None), ("file empty", lambda t: "")]
            for kind, fn in cases:
                files = dict(good)
                if fn is None:
                    files.pop(p)
                else:
                    new = fn(REFS[p])
                    if new == REFS[p]:
                        rows.append(f"USELESS MUTANT {tid} {p} [{kind}] (identical to the reference)")
                        continue
                    files[p] = new
                total_bad += 1
                n_bad += 1
                s = run_task(tid, files)
                checks_seen[tid].add(s["n_checks"])
                if s["pass"]:
                    fp += 1
                    rows.append(f"FALSE PASS {tid} {p} [{kind}]")
                elif verbose:
                    rows.append(f"  ok {tid} [{kind}] ({s['n_passed']}/{s['n_checks']}) -> {s['why'][0][:110]}")
        per_task[tid] = n_bad
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for f in INPUTS.iterdir():
            (Path(d) / f.name).write_bytes(f.read_bytes())
        for tid in FILE_TASKS:
            total_bad += 1
            per_task[tid] += 1
            s = score(tid, d)
            checks_seen[tid].add(s["n_checks"])
            if s["pass"]:
                fp += 1
                rows.append(f"FALSE PASS {tid} [untouched workspace]")
    for tid, seen in checks_seen.items():
        if len(seen) != 1:
            rows.append(f"UNSTABLE n_checks {tid}: {sorted(seen)}")
            fp += 1
    low = [t for t, n in per_task.items() if n < 15]
    if low:
        rows.append(f"TOO FEW BAD VARIANTS: {low}")
        fp += 1
    print("\n".join(rows))
    print("bad variants per task: " + ", ".join(f"{k}={v}" for k, v in per_task.items()))
    print("checks per task: " + ", ".join(f"{k}={sorted(v)[0]}" for k, v in checks_seen.items()))
    print(f"checker: {total_bad - fp}/{total_bad} bad outputs caught ({(total_bad - fp) / total_bad:.0%}), "
          f"{total_good - ff}/{total_good} references passed")
    return {"bad_total": total_bad, "bad_caught": total_bad - fp, "refs_total": total_good, "refs_passed": total_good - ff, "per_task": per_task}


INPUT_FILES_FOR = {}   # task checks read the inputs from bench/freshc1/inputs directly; nothing extra has to sit in the temp workspace


def rescore(ws):
    n = 0
    for tid in FILE_TASKS:
        s = score(tid, ws)
        n += s["pass"]
        print(f"{tid:6} {'pass' if s['pass'] else 'FAIL'}  {s['n_passed']}/{s['n_checks']}  {'; '.join(s['why'])[:170]}")
    print(f"STRICT SCORE: {n}/{len(FILE_TASKS)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) > 2 and sys.argv[1] == "rescore":
        rescore(sys.argv[2])
    elif "--selftest" in sys.argv:
        r = selftest("-v" in sys.argv)
        sys.exit(0 if r["bad_caught"] == r["bad_total"] and r["refs_passed"] == r["refs_total"] else 1)
    else:
        print(__doc__)
