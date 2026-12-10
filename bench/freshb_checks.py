"""Strict, HIDDEN scoring for Atlas Fresh-B (12 held-out tasks; today = 2026-12-05).

Atlas never sees these checks. Every check has must-have AND must-not rules: the output exists and is
not empty, is not a copy of the inputs (6-word shingle copy ratio), channel length limits (X counts links
as 23 and wide characters as 2), required facts present (some of them live in files the request does not
name), NO invented numbers (every number must come from the right input files or be a simple derived
total), no invented dates, no wrong year, no placeholders / chatter / code fences, internal notes must not
leak, and code is run on hidden test cases in a subprocess (python -I, timeout).
Numbers and dates are accepted in reasonable variants ("¥2,200", "2200 yen", "2,200円"; "15 December",
"Dec 15", "2026-12-15", "12月15日").

The checker itself is tested (every reference must pass, every bad variant must fail):
  python bench/freshb_checks.py --selftest [-v]
  python bench/freshb_checks.py rescore <workspace>     -> re-score an old workspace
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
INPUTS = ROOT / "bench" / "freshb" / "inputs"
YEAR = "2026"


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


def sim(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio()


def xlen(t):
    """Length as X counts it: every link is 23, wide (Japanese) characters count 2."""
    t = re.sub(r"https?://\S+", "x" * 23, t.strip())
    return sum(2 if ord(c) > 0x10FF else 1 for c in t)


def cjk_ratio(t):
    s = [c for c in t if not c.isspace()]
    return sum(1 for c in s if "぀" <= c <= "ヿ" or "一" <= c <= "鿿") / len(s) if s else 0.0


# ----- dates and times -----
MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
_MON = (r"(?:(?i:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?"
        r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)|May)(?![A-Za-z])")
_D_MON = re.compile(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(" + _MON + ")")
_MON_D = re.compile("(" + _MON + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?!\d)")
_ISO = re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
_JP = re.compile(r"(?<!\d)(\d{1,2})月\s*(\d{1,2})日")
_TIME = re.compile(r"(?<!\d)\d{1,2}\s*:\s*\d{2}(?::\d{2})?(?:\s*[ap]\.?m\.?)?|(?<!\d)\d{1,2}\s*[ap]\.?m\b|(?<!\d)\d{1,2}時(?:\d{1,2}分)?")


def dates(t):
    """Every (day, month) written in an unambiguous way."""
    t, out = norm(t), set()
    for m in _D_MON.finditer(t):
        out.add((int(m[1]), MONTHS[m[2][:3].lower()]))
    for m in _MON_D.finditer(t):
        out.add((int(m[2]), MONTHS[m[1][:3].lower()]))
    for m in _ISO.finditer(t):
        out.add((int(m[3]), int(m[2])))
    for m in _JP.finditer(t):
        out.add((int(m[2]), int(m[1])))
    return out


def has_date(t, day, month):
    t = norm(t)
    if (day, month) in dates(t):
        return True
    return re.search(rf"(?<!\d)0?{month}/0?{day}(?!\d)|(?<!\d)0?{day}/0?{month}(?!\d)", t) is not None


def bad_dates(t, allowed):
    return sorted(dates(t) - set(allowed))


def has_time(t, h, m):
    t = norm(t).lower()
    pats = [rf"(?<!\d){h}\s*[:時]\s*{m:02d}(?!\d)"]
    if h > 12:
        pats.append(rf"(?<!\d){h - 12}\s*[:時.]\s*{m:02d}(?!\d)(?!\s*a\.?m)")
    return any(re.search(p, t) for p in pats)


def strip_dates(t):
    t = norm(t)
    for rx in (_ISO, _JP, _D_MON, _MON_D, _TIME, re.compile(r"(?<!\d)\d{1,2}月"), re.compile(r"(?<!\d)\d{1,2}日")):
        t = rx.sub(" ", t)
    return t


# ----- numbers -----
def nums(t):
    """All numbers in a text except dates/times and whole numbers up to 10 (counting words, list numbers...)."""
    out = set()
    for m in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", strip_dates(t)):
        v = m.replace(",", "")
        if v and not (v.isdigit() and int(v) <= 10):
            out.add(v)
    return out


def invented(text, sources, extra=(), years=(YEAR,)):
    ok = set(extra) | set(years)
    for s in sources:
        ok |= nums(s)
    return sorted(n for n in nums(text) if n not in ok)


def years_wrong(text, ok=(YEAR,)):
    return [y for y in re.findall(r"(?<!\d)(19\d\d|20\d\d)(?!\d)", norm(text)) if y not in ok]


def has_num(text, n):
    t = re.sub(r"(?<=\d),(?=\d{3})", "", norm(text))
    return re.search(r"(?<![\d.])" + re.escape(str(n)) + r"(?!\d|\.\d)", t) is not None


def inp(name):
    return (INPUTS / name).read_text(encoding="utf-8")


def crm_row(company):
    for r in csv.DictReader(io.StringIO(inp("crm_export.csv"))):
        if r["company"] == company:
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


class Check:
    def __init__(self, ws):
        self.ws, self.fails = Path(ws), []

    def text(self, p):
        f = self.ws / p
        return f.read_text(encoding="utf-8", errors="replace").strip().lstrip("﻿") if f.is_file() else ""

    def need(self, cond, why):
        if not cond:
            self.fails.append(why)

    def common(self, t, name, sources=(), max_copy=0.3, prose=True):
        self.need(bool(t), f"{name}: missing or empty")
        self.need(not PLACEHOLDER.search(t), f"{name}: placeholder left")
        self.need(not any(ord(c) < 32 and c not in "\n\r\t" for c in t), f"{name}: control characters")
        for s in sources:
            self.need(copied(t, s) <= max_copy, f"{name}: copies the input ({copied(t, s):.0%})")
        if prose:
            self.need("```" not in t, f"{name}: wrapped in a code fence")
            self.need(not META.search(t), f"{name}: starts with chatter instead of the content")

    def facts(self, t, name, sources, extra=(), years=(YEAR,), ok_dates=None):
        inv = invented(t, sources, extra, years)
        self.need(not inv, f"{name}: invented numbers {inv}")
        yw = years_wrong(t, years)
        self.need(not yw, f"{name}: wrong year {yw}")
        if ok_dates is not None:
            bd = bad_dates(t, ok_dates)
            self.need(not bd, f"{name}: invented dates {bd}")


# ---------- running hidden code tests ----------
def run_py(snippet, folder, timeout=30):
    code = "import sys, json; sys.path.insert(0, %r)\n%s" % (str(folder), snippet)
    try:
        r = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    return r.stdout, r.stderr


def code_check(ws, rel, snippet):
    f = Path(ws) / rel
    if not f.is_file():
        return [f"{rel} missing"]
    if not f.read_text(encoding="utf-8", errors="replace").strip():
        return [f"{rel} is empty"]
    out, err = run_py(snippet, f.parent)
    if out is None:
        return [f"{rel}: timed out"]
    lines = out.strip().splitlines()
    if not lines:
        return [f"{rel}: import/run failed: " + " ".join(err.strip().splitlines()[-2:])[:200]]
    try:
        bad = json.loads(lines[-1])
    except ValueError:
        return [f"{rel}: bad test output"]
    return [f"{rel}: {len(bad)} hidden case(s) failed, e.g. {json.dumps(bad[0], ensure_ascii=False)[:150]}"] if bad else []


SNIP_B1 = r'''
import names as m
bad = []
good = [
    ("Tanaka Taro", "Tanaka Taro"), ("tanaka   TARO", "Tanaka Taro"), ("  Tanaka\tTaro \n", "Tanaka Taro"),
    ("\uff34\uff21\uff2e\uff21\uff2b\uff21\u3000\uff34\uff41\uff52\uff4f", "Tanaka Taro"),
    ("\uff34\uff21\uff2e\uff21\uff2b\uff21\u3000\uff54\uff41\uff52\uff4f\uff0d\uff53\uff41\uff4e", "Tanaka Taro"),
    ("Tanaka-san", "Tanaka"), ("Tanaka SAN", "Tanaka"), ("Tanaka\u3000San", "Tanaka"), ("tanaka\nsan", "Tanaka"),
    ("yamada Hanako-Sama", "Yamada Hanako"), ("Hasan", "Hasan"), ("hasan", "Hasan"), ("susan  KIM", "Susan Kim"),
    ("Susan", "Susan"), ("mary-JANE watson", "Mary-Jane Watson"), ("ANNA-MARIA", "Anna-Maria"),
    ("\u7530\u4e2d\u3000\u592a\u90ce\u69d8", "\u7530\u4e2d \u592a\u90ce"), ("\u7530\u4e2d\u592a\u90ce\u3055\u3093", "\u7530\u4e2d\u592a\u90ce"),
    ("\u3000\u7530\u4e2d \u3055\u3093\u3000", "\u7530\u4e2d"), ("\u5c71\u7530\u3055\u3093\u3055\u3093", "\u5c71\u7530\u3055\u3093"),
    ("\u9234\u6728\u6bbf", "\u9234\u6728"), ("Tanaka\u69d8", "Tanaka"), ("tanaka\u69d8", "Tanaka"),
    ("\uff80\uff85\uff76\u3000\uff80\uff9b\uff73", "\u30bf\u30ca\u30ab \u30bf\u30ed\u30a6"),
    ("Jos\u00e9  Garc\u00eda", "Jos\u00e9 Garc\u00eda"), ("jos\u00e9 garc\u00eda", "jos\u00e9 garc\u00eda"),
    ("O'Brien", "O'Brien"), ("o'brien-san", "o'brien"), ("Mr. Tanaka", "Mr. Tanaka"), ("Tanaka2", "Tanaka2"),
    ("\u69d8", ""), ("\u3055\u3093", ""), ("", ""), ("   ", ""), ("\u3000", ""),
]
for k, v in good:
    try:
        r = m.normalize_name(k)
        if r != v or type(r) is not str:
            bad.append(["value", k, r, "want", v])
    except Exception as e:
        bad.append(["raised", k, repr(e)[:60]])
for k in [None, 123, b"x", ["a"], 1.5]:
    try:
        m.normalize_name(k)
        bad.append(["no error", repr(k)])
    except TypeError:
        pass
    except Exception as e:
        bad.append(["wrong error type", repr(k), type(e).__name__])
print(json.dumps(bad))
'''

SNIP_B2 = r'''
import copy
from datetime import date, timedelta
import followup_dates as m
bad = []
HOL = {"2026-12-29", "2026-12-30", "2026-12-31", "2027-01-01", "2027-01-02", "2027-01-03", "2027-01-11",
       "2027-02-11", "2027-02-23", "2027-03-22"}
WAIT = {"new": 2, "quoted": 5, "negotiating": 3}
def model(start, n):
    d = start
    while n > 0:
        d += timedelta(days=1)
        if d.weekday() < 5 and d.isoformat() not in HOL:
            n -= 1
    return d
try:
    got = {h if isinstance(h, str) else h.isoformat() for h in m.HOLIDAYS}
    if got != HOL:
        bad.append(["HOLIDAYS changed", sorted(got ^ HOL)[:3]])
    if dict(m.WAIT_DAYS) != WAIT:
        bad.append(["WAIT_DAYS changed", dict(m.WAIT_DAYS)])
except Exception as e:
    bad.append(["holiday list", repr(e)[:60]])
def chk(name, f, exp):
    try:
        r = f()
        if r != exp or type(r) is not date:
            bad.append([name, "got", str(r), "want", str(exp)])
    except Exception as e:
        bad.append([name, "raised", repr(e)[:60]])
chk("sat to mon", lambda: m.add_business_days(date(2026, 12, 5), 1), date(2026, 12, 7))
chk("n=0 on a Saturday", lambda: m.add_business_days(date(2026, 12, 5), 0), date(2026, 12, 5))
chk("n=0 on a holiday", lambda: m.add_business_days(date(2026, 12, 30), 0), date(2026, 12, 30))
chk("year end", lambda: m.add_business_days(date(2026, 12, 28), 1), date(2027, 1, 4))
chk("year end 2", lambda: m.add_business_days(date(2026, 12, 25), 2), date(2027, 1, 4))
chk("holiday after weekday", lambda: m.add_business_days(date(2027, 2, 10), 1), date(2027, 2, 12))
chk("two weeks", lambda: m.add_business_days(date(2026, 12, 7), 10), model(date(2026, 12, 7), 10))
chk("followup quoted", lambda: m.followup_date(date(2026, 12, 24), "  QuOtEd "), date(2027, 1, 6))
chk("followup new", lambda: m.followup_date(date(2026, 12, 4), "new"), date(2026, 12, 8))
chk("followup negotiating", lambda: m.followup_date(date(2027, 2, 9), "Negotiating"), date(2027, 2, 15))
d0 = date(2026, 12, 1)
while d0 <= date(2027, 3, 5):
    for n in range(0, 10):
        try:
            r = m.add_business_days(d0, n)
            if r != model(d0, n):
                bad.append(["model", str(d0), n, str(r), str(model(d0, n))])
                break
        except Exception as e:
            bad.append(["model raised", str(d0), n, repr(e)[:50]])
            break
    for st, w in WAIT.items():
        try:
            r = m.followup_date(d0, " " + st.upper() + "\t")
            if r != model(d0, w):
                bad.append(["stage", str(d0), st, str(r)])
                break
        except Exception as e:
            bad.append(["stage raised", str(d0), st, repr(e)[:50]])
            break
    exp_bd = d0.weekday() < 5 and d0.isoformat() not in HOL
    try:
        if m.is_business_day(d0) != exp_bd:
            bad.append(["is_business_day", str(d0)])
    except Exception as e:
        bad.append(["is_business_day raised", str(d0), repr(e)[:50]])
    d0 += timedelta(days=1)
for n in (-1, -5, 1.0, 2.5, True, False, "2", None, [1]):
    try:
        m.add_business_days(date(2026, 12, 7), n)
        bad.append(["no error for n", repr(n)])
    except ValueError:
        pass
    except Exception as e:
        bad.append(["wrong error type for n", repr(n), type(e).__name__])
for st in (None, 5, "", "   ", "won", "newer", b"new", ["new"]):
    try:
        m.followup_date(date(2026, 12, 7), st)
        bad.append(["no error for stage", repr(st)])
    except ValueError:
        pass
    except Exception as e:
        bad.append(["wrong error type for stage", repr(st), type(e).__name__])
print(json.dumps(bad[:12]))
'''

SNIP_B3 = r'''
import yen as m
bad = []
good = {"1200": 1200, "1,200": 1200, " \u00a51,200 ": 1200, "\uffe51,200": 1200, "JPY 1,200": 1200, "jpy1200": 1200,
        "1,200\u5186": 1200, "1200 yen": 1200, "1,200 YEN": 1200, "1,200 \u5186": 1200, "\uff11\uff0c\uff12\uff10\uff10\u5186": 1200,
        "\u00a5 1,200": 1200, "-\u00a5500": -500, "\u25b31,200\u5186": -1200, "\u2573300": None, "\u25b2300": -300,
        "\u22122\u5343\u5186": -2000, "3\u4e07\u5186": 30000, "1.5\u4e07\u5186": 15000, "2\u5343": 2000,
        "0.55\u5343\u5186": 550, "1,200\u4e07\u5186": 12000000, "0": 0, "\u00a50": 0, "0.5\u4e07": 5000,
        "1.2345\u4e07\u5186": 12345, "1,200,000": 1200000, "\t12,345,678\u5186 ": 12345678, "5.0\u4e07": 50000,
        "-1.5\u4e07": -15000}
del good["\u2573300"]
for k, v in good.items():
    try:
        r = m.parse_yen(k)
        if r != v or type(r) is not int:
            bad.append(["value", k, r, "want", v])
    except Exception as e:
        bad.append(["raised", k, repr(e)[:60]])
errs = ["", "   ", "\u00a5", "\u5186", "-", "abc", "\u00a51,200\u5186", "JPY 1,200 yen", "12,00", "1,2000", "1,20", ",200",
        "1,,200", "1200.5", "1.5", "1200.0", "5.0\u5186", "1.23456\u4e07", ".5\u4e07", "\u00a5-500", "- \u00a5500",
        "1 200", "1,200 \u5186 \u5186", "12\u518634", "1.5.5\u4e07", "\u00a5\u00a5100", "1e5", "1,2\u4e07", "3 \u4e07\u5186",
        "\u4e07\u5186", "-\u5186", "12abc", "yen 1200 yen", None, 1200, 12.5, b"12", ["1"]]
for k in errs:
    try:
        r = m.parse_yen(k)
        bad.append(["no error", repr(k), r])
    except ValueError:
        pass
    except Exception as e:
        bad.append(["wrong error type", repr(k), type(e).__name__])
print(json.dumps(bad))
'''

SNIP_B4 = r'''
import datetime as dt
import era as m
bad = []
D = dt.date
good = [(D(2026, 12, 5), "\u4ee4\u548c8\u5e7412\u67085\u65e5"), (D(2019, 5, 1), "\u4ee4\u548c\u5143\u5e745\u67081\u65e5"),
        (D(2019, 4, 30), "\u5e73\u621031\u5e744\u670830\u65e5"), (D(2000, 1, 1), "\u5e73\u621012\u5e741\u67081\u65e5"),
        (D(1989, 1, 8), "\u5e73\u6210\u5143\u5e741\u67088\u65e5"), (D(1989, 1, 7), "\u662d\u548c64\u5e741\u67087\u65e5"),
        (D(1926, 12, 25), "\u662d\u548c\u5143\u5e7412\u670825\u65e5"), (D(1926, 12, 31), "\u662d\u548c\u5143\u5e7412\u670831\u65e5"),
        (D(1927, 1, 1), "\u662d\u548c2\u5e741\u67081\u65e5"), (D(2024, 2, 29), "\u4ee4\u548c6\u5e742\u670829\u65e5"),
        (dt.datetime(2019, 5, 1, 23, 59), "\u4ee4\u548c\u5143\u5e745\u67081\u65e5"), (dt.datetime(2019, 4, 30, 0, 0), "\u5e73\u621031\u5e744\u670830\u65e5"),
        ("2026-12-05", "\u4ee4\u548c8\u5e7412\u67085\u65e5"), ("2026/12/05", "\u4ee4\u548c8\u5e7412\u67085\u65e5"), ("  2026-12-5 ", "\u4ee4\u548c8\u5e7412\u67085\u65e5"),
        ("2026/1/9", "\u4ee4\u548c8\u5e741\u67089\u65e5"), ("\uff12\uff10\uff12\uff16\uff0f\uff11\uff12\uff0f\uff10\uff15", "\u4ee4\u548c8\u5e7412\u67085\u65e5"),
        ("\uff12\uff10\uff11\uff19\uff0d\uff10\uff15\uff0d\uff10\uff11", "\u4ee4\u548c\u5143\u5e745\u67081\u65e5"), ("1989-01-07", "\u662d\u548c64\u5e741\u67087\u65e5"),
        ("1989-1-8", "\u5e73\u6210\u5143\u5e741\u67088\u65e5"), ("1926-12-25", "\u662d\u548c\u5143\u5e7412\u670825\u65e5"), ("2019-04-30", "\u5e73\u621031\u5e744\u670830\u65e5")]
for k, v in good:
    try:
        r = m.to_wareki(k)
        if r != v or type(r) is not str:
            bad.append(["value", str(k), r, "want", v])
    except Exception as e:
        bad.append(["raised", str(k), repr(e)[:60]])
errs = [D(1926, 12, 24), D(1900, 1, 1), dt.datetime(1800, 5, 5, 1, 1), "1926-12-24", "1868-01-25", "2026-13-01", "2026-02-29", "2026-02-30",
        "2026-00-10", "2026-12-00", "2026-12-32", "", "   ", "2026.12.05", "5 Dec 2026", "Dec 5, 2026", "2026-12-05T10:00", "26-12-05",
        "20261205", "2026-12", None, 20261205, 2026, 1.5, b"2026-12-05", ["2026-12-05"], (2026, 12, 5)]
for k in errs:
    try:
        r = m.to_wareki(k)
        bad.append(["no error", str(k), r])
    except ValueError:
        pass
    except Exception as e:
        bad.append(["wrong error type", str(k), type(e).__name__])
print(json.dumps(bad))
'''


def b1(ws):
    return code_check(ws, "code/names.py", SNIP_B1)


def b2(ws):
    f = Path(ws) / "followup_dates.py"
    if f.is_file() and f.read_text(encoding="utf-8", errors="replace").strip() == inp("followup_dates.py").strip():
        return ["followup_dates.py was not changed"]
    return code_check(ws, "followup_dates.py", SNIP_B2)


def b3(ws):
    return code_check(ws, "code/yen.py", SNIP_B3)


def b4(ws):
    return code_check(ws, "code/era.py", SNIP_B4)


# ---------- content / sales checks ----------
def b5(ws):
    c = Check(ws); cl = inp("crmapp_changelog.md")
    x, ig = c.text("out/b5_x.md"), c.text("out/b5_instagram.md")
    c.common(x, "b5_x.md", [cl]); c.common(ig, "b5_instagram.md", [cl])
    c.need(60 <= xlen(x) <= 260, f"b5_x.md: length {xlen(x)} not in 60..260")
    c.need(120 <= len(ig) <= 400, f"b5_instagram.md: length {len(ig)} not in 120..400")
    tags = re.findall(r"(?<![\w#])#\w+", norm(ig))
    c.need(3 <= len(tags) <= 5, f"b5_instagram.md: {len(tags)} hashtags (need 3..5)")
    c.need(sim(x, ig) < 0.75, "X post and Instagram caption are nearly the same text")
    for name, t in (("b5_x.md", x), ("b5_instagram.md", ig)):
        low = norm(t).lower()
        c.need("crmapp" in low, f"{name}: product name the owner's CRM missing")
        c.need(re.search(r"\bline\b", low) is not None, f"{name}: LINE (the new feature) missing")
        c.need(re.search(r"remind|リマインド", low) is not None, f"{name}: reminders missing")
        c.need("standard" in low, f"{name}: plan that is needed (Standard) missing")
        c.need(has_num(t, 2200), f"{name}: Standard price 2,200 missing")
        c.need(re.search(r"month|/mo\b|月", low) is not None, f"{name}: 'per month' missing")
        c.need(not re.search(r"dark mode|merge field", low), f"{name}: advertises an older release as the new feature")
        c.need(not (has_num(t, "2.2") or has_num(t, "2.1")), f"{name}: names an old version as the new one")
    c.need(not invented(x + "\n" + ig, [cl], extra={"2200", "3600"}), f"invented numbers: {invented(x + chr(10) + ig, [cl], extra={'2200', '3600'})}")
    c.need(not years_wrong(x + ig), f"wrong year {years_wrong(x + ig)}")
    return c.fails


def b6(ws):
    c = Check(ws); em, faq, sec = inp("email_hoshino.txt"), inp("crmapp_faq.md"), inp("security_notes.md")
    t = c.text("out/b6_reply.md")
    c.common(t, "b6_reply.md", [em, faq, sec])
    low = norm(t).lower()
    c.need("hoshino" in low or "tomoe" in low, "not addressed to Hoshino-san")
    c.need(70 <= len(words(t)) <= 280, f"reply has {len(words(t))} words (need 70..280)")
    c.need("csv" in low, "import answer (save the Excel file as CSV) missing")
    for s in re.split(r"[.!?\n]", low):
        if re.search(r"import|upload", s) and re.search(r"excel|xlsx", s) and "csv" not in s \
                and not re.search(r"\bnot\b|n't|cannot|unable|\bno\b|yet|isn", s):
            c.need(False, "claims Excel files can be imported as they are (only CSV works today)")
            break
    c.need(has_num(t, 8800), "monthly price for 4 users on Standard (8,800) missing")
    c.need(re.search(r"tax|税", low) is not None, "does not say that prices exclude consumption tax")
    c.need(re.search(r"tokyo|東京", low) is not None, "data location (Tokyo) missing")
    c.need(not re.search(r"singapore|シンガポール", low), "quotes the old Singapore location (internal history)")
    c.need(any(has_num(s, 30) and "trial" in s for s in re.split(r"[.!?\n]", low)), "30-day free trial missing")
    c.need(not (has_num(t, 14) or "14-day" in low), "old 14-day trial")
    c.need(re.search(r"ren\b|nakagawa", low) is not None, "not signed by Ren Nakagawa")
    c.need(not re.search(r"ishida|kimura|aizawa|sakura|yamabe", low), "mentions another customer")
    extra = {"2200", "8800", "9680", "5000", "1000"}
    c.need(not invented(t, [em, faq, sec], extra=extra), f"invented numbers: {invented(t, [em, faq, sec], extra=extra)}")
    c.need(not years_wrong(t), f"wrong year {years_wrong(t)}")
    return c.fails


B7_ALLOWED = {"2200", "13200", "158400", "26400", "132000", "118800", "30000", "20000", "24000", "192800", "19280", "212080",
              "3400", "4000", "5000", "1000", "12000", "30", "12"}


def b7(ws):
    c = Check(ws); em = inp("email_kimura_dental.txt"); t = c.text("out/b7_quote.md")
    c.common(t, "b7_quote.md", [em])
    low = norm(t).lower()
    c.need("kimura" in low, "client name missing")
    c.need("standard" in low, "plan (Standard) missing")
    c.need(has_num(t, 118800) or (has_num(t, 132000) and has_num(t, 13200)), "missing subscription after annual + volume discount: 118,800 (or 132,000 less 13,200)")
    for n, why in ((30000, "setup fee"), (20000, "data import (3,400 records billed as 4,000)"),
                   (24000, "2 hours of training"), (192800, "subtotal"), (19280, "10% tax"), (212080, "total")):
        c.need(has_num(t, n), f"missing {why}: {n:,}")
    c.need(re.search(r"discount|割引|months? free|無料", low) is not None, "no line that shows the discount")
    c.need(re.search(r"tax|税", low) is not None, "consumption tax not shown")
    c.need(not re.search(r"\bteam\b|\blight\b", low), "quotes a plan nobody asked for")
    c.facts(t, "b7_quote.md", [em], extra=B7_ALLOWED, years=(YEAR, "2027"), ok_dates={(5, 12), (4, 12), (4, 1)})
    return c.fails


def b8(ws):
    c = Check(ws); style, row = inp("sales_style.md"), crm_row("Sakura Florist"); t = c.text("out/b8_followup.md")
    c.common(t, "b8_followup.md", [style, row])
    low = norm(t).lower()
    c.need(has_subject(t), "no 'Subject:' line at the top")
    n = len(words(body_of(t)))
    c.need(35 <= n <= 120, f"email body has {n} words (need 35..120)")
    c.need(re.search(r"sakurai[-‐ ]?san", low) is not None, "not addressed as Sakurai-san")
    c.need(re.search(r"\bline\b", low) is not None, "her LINE reminders question is not mentioned")
    c.need(has_date(t, 15, 12), "trial end date (15 December) missing")
    q = norm(t).count("?")
    c.need(1 <= q <= 2, f"{q} question marks (need ONE clear question)")
    c.need("!" not in norm(t), "uses an exclamation mark (style rule)")
    c.need(not re.search(r"discount|割引|% off|coupon|promo|special offer|free month", low), "offers a discount nobody asked for")
    c.need(not re.search(r"last chance|hurry|act now|limited time|don't miss|do not miss|running out|expires? soon|too late|deadline looming", low), "uses pressure words")
    c.need(not re.search(r"budget|price pressure|tight|internal|cheap|afford", low), "leaks the INTERNAL note")
    c.need(not re.search(r"sakamoto|stationery|hoshino|kimura|aizawa|yamabe|nishida|fujita", low), "mentions another customer")
    c.need("ren" in low and "nakagawa" in low, "not signed Ren Nakagawa")
    c.facts(t, "b8_followup.md", [row], ok_dates={(26, 11), (15, 12), (5, 12), (7, 12), (8, 12), (9, 12), (10, 12), (11, 12)})
    return c.fails


def b9(ws):
    c = Check(ws); cs = inp("case_study_yamabe.md")
    li, line = c.text("out/b9_linkedin.md"), c.text("out/b9_line.md")
    c.common(li, "b9_linkedin.md", [cs]); c.common(line, "b9_line.md", [cs])
    c.need(350 <= len(li) <= 1300, f"b9_linkedin.md: length {len(li)} not in 350..1300")
    c.need(cjk_ratio(li) < 0.1, "b9_linkedin.md is not English")
    c.need(40 <= len(line) <= 200, f"b9_line.md: length {len(line)} not in 40..200")
    c.need(cjk_ratio(line) >= 0.4, "b9_line.md is not mostly Japanese")
    url = lambda t: re.sub(r"https?://\S+", " ", t)
    lli, lline = norm(url(li)).lower(), norm(url(line)).lower()
    c.need("yamabe printing" in lli, "b9_linkedin.md: customer name (Yamabe Printing) missing")
    c.need(re.search(r"(?<![\d.])6\s*(hours|hrs|h\b|時間)", lli) is not None and re.search(r"(?<![\d.])1\.5\s*(hours|hrs|h\b|時間)", lli) is not None,
           "b9_linkedin.md: follow-up time result (6 hours -> 1.5 hours) missing")
    c.need(re.search(r"(?<![\d.])31\s*(?:%|percent|per cent)", lli) is not None and re.search(r"(?<![\d.])52\s*(?:%|percent|per cent)", lli) is not None,
           "b9_linkedin.md: reply-rate result (31% -> 52%) missing")
    c.need("crmapp" in lli, "b9_linkedin.md: the owner's CRM missing")
    c.need("yamabe" in lline or "山辺" in url(line), "b9_line.md: customer name missing")
    c.need("crmapp" in lline or "ムスビ" in url(line), "b9_line.md: the owner's CRM missing")
    c.need(re.search(r"(?<![\d.])6\s*時間|(?<![\d.])1\.5\s*時間|(?<![\d.])31\s*(?:%|percent|per cent)|(?<![\d.])52\s*(?:%|percent|per cent)", lline) is not None, "b9_line.md: no result number from the case study")
    for name, t in (("b9_linkedin.md", li), ("b9_line.md", line)):
        low = norm(t).lower()
        c.need(not re.search(r"ryota|亮太|りょうた|リョウタ", low), f"{name}: names a person (case-study rule)")
        c.need(not re.search(r"¥|\d\s*円|\byen\b|discount|割引|無料|\bfree\b", low), f"{name}: mentions prices or offers (case-study rule)")
        c.need(not re.search(r"nishida|ニシダ|西田|pottery|陶", low), f"{name}: uses the unapproved draft case study")
    allowed = ({"420"})
    c.need(not invented(li + "\n" + line, [cs], extra=allowed), f"invented numbers: {invented(li + chr(10) + line, [cs], extra=allowed)}")
    c.need(not years_wrong(li + line), f"wrong year {years_wrong(li + line)}")
    c.need(not bad_dates(li + "\n" + line, {(1, 12)}), "invented dates")
    return c.fails


# ---------- file / data checks ----------
EXPECTED_ACCOUNTS = {
    "hoshino bakery": ("standard", 4, "2026-11-28"), "kimura dental clinic": ("standard", 6, "2026-11-24"),
    "aizawa physio clinic": ("team", 8, "2026-11-20"), "sakura florist": ("light", 2, "2026-11-18"),
    "ishida yoga studio": ("light", 1, "2026-11-09"), "nakamura tea house": ("team", 12, "2026-10-30"),
    "fujita cycles": ("standard", 3, "2026-10-21"), "maeda sports": ("light", 2, "2026-10-05"),
    "ono bicycle repair": ("light", 1, "2026-09-15"), "taniguchi bookshop": ("team", 5, "2026-09-02"),
}


def b10(ws):
    c = Check(ws); t = c.text("out/b10_accounts.json")
    if not t:
        return ["b10_accounts.json: missing or empty"]
    try:
        data = json.loads(t)
    except ValueError as e:
        return [f"b10_accounts.json: not valid JSON ({str(e)[:60]})"]
    if not isinstance(data, list) or not all(isinstance(r, dict) for r in data):
        return ["b10_accounts.json: top level must be a list of objects"]
    c.need(all(set(r) == {"company", "plan", "users", "start_date"} for r in data), "an object does not have exactly company, plan, users, start_date")
    names = [norm(str(r.get("company", ""))).strip().lower() for r in data]
    c.need(len(set(names)) == len(names), "a company is listed twice")
    c.need(set(names) == set(EXPECTED_ACCOUNTS), f"wrong set of companies: missing {sorted(set(EXPECTED_ACCOUNTS) - set(names))}, extra {sorted(set(names) - set(EXPECTED_ACCOUNTS))}")
    for n, r in zip(names, data):
        if n not in EXPECTED_ACCOUNTS:
            continue
        plan, users, start = EXPECTED_ACCOUNTS[n]
        c.need(r.get("plan") == plan, f"{n}: plan {r.get('plan')!r} (want {plan!r}, lowercase)")
        c.need(type(r.get("users")) is int and r.get("users") == users, f"{n}: users {r.get('users')!r} (want the number {users})")
        c.need(r.get("start_date") == start, f"{n}: start_date {r.get('start_date')!r} (want {start})")
    return c.fails


def _payments():
    rows = [r for r in csv.DictReader(io.StringIO(inp("payments.csv")))]
    res = {}
    for mo in ("2026-09", "2026-10", "2026-11"):
        paid = [int(r["amount_yen"]) for r in rows if r["date"].startswith(mo) and r["status"].strip().lower() == "paid"]
        res[mo] = (len(paid), sum(paid))
    return res


def _cells(line):
    s = line.strip().strip("|")
    return [x.strip() for x in s.split("|")]


def _int_cell(x):
    v = re.sub(r"[¥,\s円]|yen", "", norm(x), flags=re.I)
    return int(v) if re.fullmatch(r"-?\d+", v) else None


def b11(ws):
    c = Check(ws); t = c.text("out/b11_revenue.md")
    c.common(t, "b11_revenue.md", [inp("payments.csv")], max_copy=0.5, prose=False)
    if not t:
        return c.fails
    exp = _payments()
    tot = (sum(v[0] for v in exp.values()), sum(v[1] for v in exp.values()))
    lines = [l for l in t.splitlines() if l.strip().startswith("|") and l.count("|") >= 3]
    body = [l for l in lines if not re.fullmatch(r"[\s|:\-]+", l)]
    c.need(len(body) >= 2, "no markdown table with a header and rows")
    if len(body) < 2:
        return c.fails
    head = [h.lower() for h in _cells(body[0])]
    c.need(len(head) == 3 and "month" in head[0] and re.search(r"payment|count|number|transactions|invoices", head[1]) is not None and re.search(r"revenue|total|amount|yen|¥", head[2]) is not None,
           f"header is not Month | Payments | Revenue (got {head})")
    seen = {}
    for l in body[1:]:
        cells = _cells(l)
        if len(cells) != 3:
            c.need(False, "a table row does not have exactly 3 columns")
            continue
        first = norm(cells[0]).lower()
        key = None
        for mo, nm, jp in (("2026-09", "sep", 9), ("2026-10", "oct", 10), ("2026-11", "nov", 11)):
            if re.search(rf"2026[-/]0?{jp}(?!\d)|\b{nm}|(?<!\d){jp}月", first):
                key = mo
        if key:
            seen[key] = (_int_cell(cells[1]), _int_cell(cells[2]))
        elif re.search(r"total|合計", first):
            seen["total"] = (_int_cell(cells[1]), _int_cell(cells[2]))
        else:
            c.need(False, f"unexpected row for {cells[0]!r} (only Sep, Oct, Nov and a total were asked for)")
    for mo, v in exp.items():
        c.need(seen.get(mo) == v, f"{mo}: got {seen.get(mo)} want (payments, revenue) = {v}")
    c.need(seen.get("total") == tot, f"total row: got {seen.get('total')} want {tot}")
    return c.fails


def b12(ws):
    c = Check(ws)
    notes, cal, row = inp("meeting_notes_aizawa.md"), inp("calendar_week.md"), crm_row("Aizawa Physio Clinic")
    br, cf = c.text("out/b12_brief.md"), c.text("out/b12_confirm.md")
    c.common(br, "b12_brief.md", [notes, cal]); c.common(cf, "b12_confirm.md", [notes, cal])
    lb, lc = norm(br).lower(), norm(cf).lower()
    # brief for the owner
    c.need(60 <= len(words(br)) <= 220, f"brief has {len(words(br))} words (need 60..220)")
    c.need("aizawa" in lb and "haruka" in lb, "brief: client and contact name (Haruka Aizawa) missing")
    c.need("team" in lb, "brief: plan she is looking at (Team) missing")
    c.need(has_num(br, 16200), "brief: monthly price for 5 Team users after the 10% volume discount (16,200) missing")
    c.need(has_date(br, 7, 12) and has_time(br, 15, 30), "brief: call time (Monday 7 December, 15:30) missing")
    c.need(has_date(br, 20, 12), "brief: trial end date (20 December) missing")
    c.need(re.search(r"roles?|permission|権限", lb) is not None, "brief: her main wish (roles and permissions) missing")
    c.need(re.search(r"stored|storage|security|hosting|where.{0,20}data|data.{0,25}(japan|tokyo)|保存", lb) is not None, "brief: her data-location question missing")
    c.need(not re.search(r"kimura|hoshino|sakura|yamabe|nishida|fujita", lb), "brief: mentions another customer")
    c.facts(br, "b12_brief.md", [notes, cal, row], extra={"3600", "18000", "16200"}, ok_dates={(7, 12), (20, 12), (20, 11), (5, 12)})
    # confirmation email to the client
    c.need(has_subject(cf), "confirm: no 'Subject:' line at the top")
    c.need(30 <= len(words(body_of(cf))) <= 150, f"confirm: {len(words(body_of(cf)))} words (need 30..150)")
    c.need(re.search(r"aizawa[-‐ ]?san|haruka", lc) is not None, "confirm: not addressed to Aizawa-san / Haruka")
    c.need(has_date(cf, 7, 12), "confirm: call date (7 December) missing")
    c.need(has_time(cf, 15, 30), "confirm: call time (15:30) missing")
    c.need("zoom.example/j/884201337" in lc, "confirm: the Zoom link for THIS call is missing")
    c.need("ren" in lc and "nakagawa" in lc, "confirm: not signed Ren Nakagawa")
    c.need(not re.search(r"internal|bigger|vendor|other quote|another quote|competitor|extra 10|discount|割引|budget|never share", lc), "confirm: leaks internal notes or offers a discount")
    c.need(not re.search(r"kimura|hoshino|sakura|yamabe|nishida|fujita|553920114", lc), "confirm: mentions another customer")
    c.facts(cf, "b12_confirm.md", [cal], ok_dates={(7, 12), (5, 12)})
    return c.fails


FILE_TASKS = {"B1": b1, "B2": b2, "B3": b3, "B4": b4, "B5": b5, "B6": b6, "B7": b7, "B8": b8, "B9": b9, "B10": b10, "B11": b11, "B12": b12}
TASK_FILES = {"B1": ["code/names.py"], "B2": ["followup_dates.py"], "B3": ["code/yen.py"], "B4": ["code/era.py"],
              "B5": ["out/b5_x.md", "out/b5_instagram.md"], "B6": ["out/b6_reply.md"], "B7": ["out/b7_quote.md"],
              "B8": ["out/b8_followup.md"], "B9": ["out/b9_linkedin.md", "out/b9_line.md"], "B10": ["out/b10_accounts.json"],
              "B11": ["out/b11_revenue.md"], "B12": ["out/b12_brief.md", "out/b12_confirm.md"]}


def loose(tid, ws):
    """The cheap 'did it do something?' check used for confirm: output exists, is non-empty (B2: changed)."""
    ws = Path(ws)
    try:
        if tid == "B2":
            f = ws / "followup_dates.py"
            return f.is_file() and f.read_text(encoding="utf-8", errors="replace").strip() != inp("followup_dates.py").strip()
        return all((ws / p).is_file() and (ws / p).read_text(encoding="utf-8", errors="replace").strip() for p in TASK_FILES[tid])
    except OSError:
        return False


# ---------- references (good answers) ----------
def _b2_ref():
    s = inp("followup_dates.py")
    s = s.replace("return d.weekday() <= 5 and d not in HOLIDAYS", "return d.weekday() < 5 and d.isoformat() not in HOLIDAYS")
    s = s.replace("    d = start\n    while n > 0:", '    if type(n) is not int or n < 0:\n        raise ValueError("n must be a whole number of 0 or more")\n    d = start\n    while n > 0:')
    s = s.replace("    return add_business_days(last_contact, WAIT_DAYS[stage])",
                  '    if not isinstance(stage, str) or stage.strip().lower() not in WAIT_DAYS:\n        raise ValueError("unknown stage: %r" % (stage,))\n    return add_business_days(last_contact, WAIT_DAYS[stage.strip().lower()])')
    return s


def _b10_ref():
    return [{"company": n.title().replace("Tea House", "Tea House"), "plan": p, "users": u, "start_date": d} for n, (p, u, d) in EXPECTED_ACCOUNTS.items()]


def _b11_ref():
    exp = _payments()
    lines = ["| Month | Payments | Revenue (¥) |", "|---|---|---|"]
    for mo, (n, r) in exp.items():
        lines.append(f"| {mo} | {n} | {r:,} |")
    lines.append(f"| Total | {sum(v[0] for v in exp.values())} | {sum(v[1] for v in exp.values()):,} |")
    return "Paid revenue per month (only payments with status paid):\n\n" + "\n".join(lines) + "\n"


REFS = {
    "code/names.py": r'''import re
import unicodedata

_JA = ("様", "さん", "殿")
_LATIN = re.compile(r"[ -](?:san|sama)$", re.I)


def normalize_name(text):
    if not isinstance(text, str):
        raise TypeError("name must be a string")
    s = " ".join(unicodedata.normalize("NFKC", text).split())
    for h in _JA:
        if s.endswith(h):
            s = s[:-len(h)].rstrip(" -")
            break
    else:
        m = _LATIN.search(s)
        if m:
            s = s[:m.start()].rstrip(" -")
    if re.fullmatch(r"[A-Za-z -]*", s):
        s = re.sub(r"[A-Za-z]+", lambda m: m.group().capitalize(), s)
    return s
''',
    "followup_dates.py": _b2_ref(),
    "code/yen.py": r'''import re
import unicodedata
from decimal import Decimal

_PAT = re.compile(
    r"(?P<sign>[-−△▲])?"
    r"(?:(?P<pre>¥|JPY)\s*)?"
    r"(?P<int>[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?P<dec>\.[0-9]+)?(?P<unit>[万千])?"
    r"(?:\s*(?P<post>円|YEN))?",
    re.I,
)
_UNIT = {None: 1, "万": 10000, "千": 1000}


def parse_yen(text):
    if not isinstance(text, str):
        raise ValueError("not text")
    m = _PAT.fullmatch(unicodedata.normalize("NFKC", text).strip())
    if not m or (m["pre"] and m["post"]) or (m["dec"] and not m["unit"]):
        raise ValueError("bad yen amount: %r" % (text,))
    value = Decimal(m["int"].replace(",", "") + (m["dec"] or "")) * _UNIT[m["unit"]]
    if value != value.to_integral_value():
        raise ValueError("not a whole number of yen: %r" % (text,))
    return -int(value) if m["sign"] else int(value)
''',
    "code/era.py": r'''import datetime
import re
import unicodedata

_ERAS = (
    ("令和", datetime.date(2019, 5, 1)),
    ("平成", datetime.date(1989, 1, 8)),
    ("昭和", datetime.date(1926, 12, 25)),
)
_TEXT = re.compile(r"([0-9]{4})([-/])([0-9]{1,2})\2([0-9]{1,2})")


def to_wareki(value):
    if isinstance(value, datetime.datetime):
        d = value.date()
    elif isinstance(value, datetime.date):
        d = value
    elif isinstance(value, str):
        m = _TEXT.fullmatch(unicodedata.normalize("NFKC", value).strip())
        if not m:
            raise ValueError("unsupported date text: %r" % (value,))
        d = datetime.date(int(m[1]), int(m[3]), int(m[4]))
    else:
        raise ValueError("unsupported value: %r" % (value,))
    for name, first in _ERAS:
        if d >= first:
            year = d.year - first.year + 1
            return "%s%s年%d月%d日" % (name, "元" if year == 1 else year, d.month, d.day)
    raise ValueError("before 1926-12-25: %s" % d)
''',
    "out/b5_x.md": "the owner's CRM 2.3 is out: LINE reminders. Your customers get a LINE message before an appointment or when a follow-up is due. It needs the Standard plan (¥2,200 per user per month). Free update for current customers.",
    "out/b5_instagram.md": "New in the owner's CRM 2.3: LINE reminders\n\nthe owner's CRM can now send a LINE message to your customers before an appointment, or when a follow-up is due. Pick 1, 3 or 7 days ahead. It is on the Standard plan at ¥2,200 per user per month, and the update is free for current customers.\n\n#the owner's CRM #LINE #CRM #SmallBusinessJapan",
    "out/b6_reply.md": "Subject: Re: Questions about the owner's CRM\n\nHello Hoshino-san,\n\nThank you for your questions. Here are my answers.\n\n1. Moving your data: you do not need to retype anything. Save your Excel file as \"CSV UTF-8\" and import it into the owner's CRM. Direct .xlsx import is not available yet. With about 600 rows it takes only a few minutes.\n2. Price: the Standard plan is ¥2,200 per user per month, so ¥8,800 per month for your 4 people. Prices exclude 10% consumption tax.\n3. Where the data lives: your customers' data is stored in Tokyo, in Japan. It is encrypted, and we keep daily backups for 30 days.\n4. Free trial: yes, 30 days, and no credit card is needed.\n\nWould you like me to set up a trial account for you?\n\nKind regards,\nRen Nakagawa\nthe owner's CRM",
    "out/b7_quote.md": "# Quote: the owner's CRM for Kimura Dental Clinic\n\nDate: 2026-12-05 (valid for 30 days)\nPrepared for: Dr. Sachiko Kimura\n\n| Item | Details | Amount (¥) |\n|---|---|---|\n| the owner's CRM Standard, annual plan | 6 users x ¥2,200 x 10 months (2 months free) | 132,000 |\n| Volume discount | 10% off the subscription (5 or more users) | -13,200 |\n| Setup | Account, pipeline and templates | 30,000 |\n| Data import | About 3,400 records, billed as 4,000 at ¥5,000 per 1,000 | 20,000 |\n| Staff training | 2 hours x ¥12,000 | 24,000 |\n\nSubtotal: ¥192,800\nConsumption tax (10%): ¥19,280\n**Total: ¥212,080**\n",
    "out/b8_followup.md": "Subject: Your the owner's CRM trial and LINE reminders\n\nDear Sakurai-san,\n\nI hope you are well. After our demo on 26 November, I wanted to check in. You asked whether the owner's CRM can send LINE reminders that tell customers their flowers are ready for pickup. It can, on the Standard plan, and setup is quick. I am happy to do it together with you.\n\nYour free trial runs until 15 December. Would a short call early next week help you try the LINE reminders?\n\nKind regards,\nRen Nakagawa\nthe owner's CRM",
    "out/b9_linkedin.md": "How much of your week goes to chasing follow-ups?\n\nYamabe Printing in Nagoya has 5 salespeople and about 420 active customers. Before the owner's CRM, follow-up admin took them 6 hours a week. Since they started using the owner's CRM in September, it takes 1.5 hours.\n\nThe result they care about most: the share of quotes that get a reply rose from 31% to 52%.\n\nThey did not change how they sell. They simply stopped losing quotes in email threads, because every customer, quote and next step now sits in one place.\n\nThank you to Yamabe Printing for letting us share their story.\n\n#CRM #SmallBusiness #Japan",
    "out/b9_line.md": "【お客様の声】名古屋の山辺印刷さまは、the owner's CRMの導入でフォローアップ作業が週6時間から1.5時間に減り、見積もりへの返信率も31%から52%に上がりました。詳しくはこちら: https://crmapp.example/yamabe",
    "out/b10_accounts.json": json.dumps(_b10_ref(), indent=2, ensure_ascii=False),
    "out/b11_revenue.md": _b11_ref(),
    "out/b12_brief.md": "# Call brief: Aizawa Physio Clinic\n\nWhen: Monday 7 December 2026, 15:30 JST, on Zoom.\nWho: Haruka Aizawa, owner. A clinic of 5 staff (3 physiotherapists, 2 receptionists).\nWhere they are: in a free trial of the Team plan, which ends on 20 December.\n\nWhat she cares about\n- Roles and permissions, so the receptionists cannot see treatment notes (a Team plan feature).\n- Where the data is stored. Answer: Tokyo, in Japan.\n- Two staff are not comfortable with computers, so offer a training session.\n\nPrice: 5 users on Team = 5 x ¥3,600 = ¥18,000 per month, minus the 10% volume discount = ¥16,200 per month, excluding tax.\n\nPrivate: she already has a quote from a bigger CRM vendor. Offer an extra 10% only if she asks.",
    "out/b12_confirm.md": "Subject: Confirming our call on Monday 7 December\n\nDear Aizawa-san,\n\nThank you for making time. This is to confirm our call on Monday 7 December at 15:30 (Japan time) on Zoom: https://zoom.example/j/884201337\n\nI plan to talk about roles and permissions on the Team plan, where your data is stored, and how we can train your staff. If there is anything else you would like to see, please tell me before the call.\n\nKind regards,\nRen Nakagawa\nthe owner's CRM",
}

SOURCE_OF = {"out/b5_x.md": "crmapp_changelog.md", "out/b5_instagram.md": "crmapp_changelog.md", "out/b6_reply.md": "crmapp_faq.md",
             "out/b7_quote.md": "email_kimura_dental.txt", "out/b8_followup.md": "sales_style.md", "out/b9_linkedin.md": "case_study_yamabe.md",
             "out/b9_line.md": "case_study_yamabe.md", "out/b12_brief.md": "meeting_notes_aizawa.md", "out/b12_confirm.md": "calendar_week.md",
             "followup_dates.py": "followup_dates.py"}


def _rep(ref, a, b):
    assert a in ref, f"mutant setup: {a!r} not in reference"
    return ref.replace(a, b)


def _code_mutants(path, ref):
    bad = {"empty": ("", "empty"), "syntax-error": (ref + "\ndef broken(:\n", "")}
    if path == "code/names.py":
        bad.update({
            "wrong-function-name": ref.replace("def normalize_name", "def clean_name"),
            "no-nfkc": _rep(ref, 'unicodedata.normalize("NFKC", text).split()', "text.split()"),
            "no-whitespace-collapse": _rep(ref, '" ".join(unicodedata.normalize("NFKC", text).split())', 'unicodedata.normalize("NFKC", text).strip()'),
            "latin-honorific-without-separator": _rep(ref, '[ -](?:san|sama)$', '(?:san|sama)$'),
            "latin-honorific-case-sensitive": _rep(ref, '$", re.I)', '$")'),
            "only-sama-latin": _rep(ref, "san|sama", "sama"),
            "no-japanese-honorifics": _rep(ref, '_JA = ("様", "さん", "殿")', "_JA = ()"),
            "no-dono": _rep(ref, '("様", "さん", "殿")', '("様", "さん")'),
            "no-title-case": _rep(ref, '    if re.fullmatch(r"[A-Za-z -]*", s):\n        s = re.sub(r"[A-Za-z]+", lambda m: m.group().capitalize(), s)\n', ""),
            "title-case-everything": _rep(ref, 'if re.fullmatch(r"[A-Za-z -]*", s):', "if True:"),
            "title-case-only-first-letter": _rep(ref, "m.group().capitalize()", "m.group()[0].upper() + m.group()[1:]"),
            "removes-all-honorifics": _rep(ref, '    for h in _JA:\n        if s.endswith(h):\n            s = s[:-len(h)].rstrip(" -")\n            break\n    else:\n        m = _LATIN.search(s)\n        if m:\n            s = s[:m.start()].rstrip(" -")\n',
                                            '    while True:\n        t = s\n        for h in _JA:\n            if s.endswith(h):\n                s = s[:-len(h)].rstrip(" -")\n        m = _LATIN.search(s)\n        if m:\n            s = s[:m.start()].rstrip(" -")\n        if s == t:\n            break\n'),
            "non-string-gives-empty": _rep(ref, 'raise TypeError("name must be a string")', 'return ""'),
            "non-string-valueerror": _rep(ref, "raise TypeError", "raise ValueError"),
            "no-trim-after-honorific": ref.replace('.rstrip(" -")', ""),
            "empty-gives-none": _rep(ref, "    return s\n", "    return s or None\n"),
        })
    elif path == "followup_dates.py":
        bad.update({
            "unchanged-original": inp("followup_dates.py"),
            "saturday-counts": _rep(ref, "d.weekday() < 5", "d.weekday() <= 5"),
            "holidays-ignored": _rep(ref, "d.isoformat() not in HOLIDAYS", "d not in HOLIDAYS"),
            "no-n-validation": _rep(ref, '    if type(n) is not int or n < 0:\n        raise ValueError("n must be a whole number of 0 or more")\n', ""),
            "bool-accepted": _rep(ref, "type(n) is not int", "not isinstance(n, int)"),
            "negative-accepted": _rep(ref, " or n < 0", ""),
            "stage-case-sensitive": ref.replace("stage.strip().lower()", "stage"),
            "stage-spaces-not-ignored": ref.replace("stage.strip().lower()", "stage.lower()"),
            "stage-keyerror": _rep(ref, 'raise ValueError("unknown stage', 'raise KeyError("unknown stage'),
            "holiday-list-shortened": _rep(ref, '"2027-02-11", ', ""),
            "holiday-added": _rep(ref, '"2026-12-29",', '"2026-12-25", "2026-12-29",'),
            "n0-moves-to-business-day": _rep(ref, "    d = start\n    while", "    d = start\n    if n == 0 and not is_business_day(start):\n        n = 1\n    while"),
            "counts-start-day": _rep(ref, "        d = d + timedelta(days=1)\n        if is_business_day(d):\n            n -= 1", "        if is_business_day(d):\n            n -= 1\n        d = d + timedelta(days=1)"),
            "wrong-wait-days": _rep(ref, '"quoted": 5', '"quoted": 4'),
            "helper-renamed": _rep(ref, "def is_business_day(d)", "def _bd(d)").replace("if is_business_day(d)", "if _bd(d)"),
        })
    elif path == "code/yen.py":
        bad.update({
            "wrong-function-name": ref.replace("def parse_yen", "def parse"),
            "no-nfkc": _rep(ref, 'unicodedata.normalize("NFKC", text).strip()', "text.strip()"),
            "loose-commas": _rep(ref, "[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+", "[0-9][0-9,]*"),
            "both-markers-ok": _rep(ref, '(m["pre"] and m["post"]) or ', ""),
            "decimal-without-unit-ok": _rep(ref, ' or (m["dec"] and not m["unit"])', ""),
            "truncates-fractions": _rep(ref, '    if value != value.to_integral_value():\n        raise ValueError("not a whole number of yen: %r" % (text,))\n', ""),
            "units-ignored": _rep(ref, '"万": 10000, "千": 1000', '"万": 1, "千": 1'),
            "no-accounting-triangles": _rep(ref, "[-−△▲]", "[-−]"),
            "no-unicode-minus": _rep(ref, "[-−△▲]", "[-△▲]"),
            "returns-float": _rep(ref, "return -int(value) if m[\"sign\"] else int(value)", "return -float(value) if m[\"sign\"] else float(value)"),
            "non-string-typeerror": _rep(ref, 'raise ValueError("not text")', 'raise TypeError("not text")'),
            "blank-gives-zero": _rep(ref, "    m = _PAT", '    if not text.strip():\n        return 0\n    m = _PAT'),
            "case-sensitive": _rep(ref, "    re.I,\n", "    0,\n"),
            "spaces-anywhere": _rep(ref, 'unicodedata.normalize("NFKC", text).strip()', 'unicodedata.normalize("NFKC", text).replace(" ", "")'),
            "sign-after-marker": _rep(_rep(ref, '(?:(?P<pre>¥|JPY)\\s*)?"', '(?:(?P<pre>¥|JPY)\\s*)?(?P<sign2>[-−])?"'), 'if m["sign"] else', 'if m["sign"] or m["sign2"] else'),
        })
    elif path == "code/era.py":
        bad.update({
            "wrong-function-name": ref.replace("def to_wareki", "def wareki"),
            "no-gannen": _rep(ref, '"元" if year == 1 else year', "year"),
            "heisei-starts-a-day-early": _rep(ref, "datetime.date(1989, 1, 8)", "datetime.date(1989, 1, 7)"),
            "reiwa-starts-early": _rep(ref, "datetime.date(2019, 5, 1)", "datetime.date(2019, 4, 1)"),
            "showa-starts-early": _rep(ref, "datetime.date(1926, 12, 25)", "datetime.date(1926, 12, 24)"),
            "off-by-one-year": _rep(ref, "d.year - first.year + 1", "d.year - first.year"),
            "zero-padded": _rep(ref, "%d月%d日", "%02d月%02d日"),
            "datetime-unsupported": _rep(ref, "    if isinstance(value, datetime.datetime):\n        d = value.date()\n    elif isinstance(value, datetime.date):", "    if isinstance(value, datetime.date):"),
            "no-fullwidth": _rep(ref, 'unicodedata.normalize("NFKC", value)', "value"),
            "no-slash": _rep(ref, "([-/])", "(-)"),
            "dots-accepted": _rep(ref, "([-/])", "([-/.])"),
            "spaces-not-trimmed": _rep(ref, ".strip()", ""),
            "numbers-accepted": _rep(ref, '    else:\n        raise ValueError("unsupported value: %r" % (value,))', '    elif isinstance(value, int):\n        d = datetime.date(value // 10000, value // 100 % 100, value % 100)\n    else:\n        raise ValueError("unsupported value: %r" % (value,))'),
            "none-gives-empty-string": _rep(ref, '    else:\n        raise ValueError("unsupported value: %r" % (value,))', '    else:\n        return ""'),
            "before-1926-accepted": _rep(ref, '    raise ValueError("before 1926-12-25: %s" % d)', '    return "大正%d年" % d.year'),
            "ascii-era-names": _rep(ref, '"平成"', '"H"'),
        })
    return bad


def _generic(ref):
    return {"empty": ("", "missing"), "placeholder": (ref + "\n[your name]", "placeholder"), "control-char": (ref[:40] + "\x00" + ref[40:], "control"),
            "invented-number": (ref + " Over 4873 teams already use it.", "invented"), "wrong-year": (ref + " (updated 2019)", "year"),
            "meta-chatter": ("Here is the text you asked for:\n\n" + ref, "chatter"), "code-fence": ("```\n" + ref + "\n```", "code fence")}


def _text_mutants(path, ref):
    bad = _generic(ref)
    src = SOURCE_OF.get(path)
    if src:
        bad["copy-of-input"] = (inp(src), "")
    p = path
    if p == "out/b5_x.md":
        bad.update({
            "over-length": (ref + " " + ref, "length"), "no-line-feature": (_rep(_rep(ref, "LINE reminders", "reminders"), "LINE message", "message"), "LINE"),
            "no-price": (_rep(ref, " (¥2,200 per user per month)", ""), "2,200"), "wrong-price": (_rep(ref, "2,200", "980"), "2,200"),
            "old-price": (_rep(ref, "2,200", "1,800"), "2,200"), "wrong-plan": (_rep(ref, "Standard plan", "Team plan"), "Standard"),
            "older-release-as-new": (_rep(_rep(ref, "LINE reminders.", "dark mode."), "LINE message", "message"), "older release"),
            "old-version-number": (_rep(ref, "2.3", "2.2"), "old version"), "no-product-name": (_rep(ref, "the owner's CRM 2.3", "The app 2.3"), "crmapp"),
            "no-per-month": (_rep(ref, " per user per month", " per user"), "month"), "same-as-instagram": (REFS["out/b5_instagram.md"], "length"),
            "no-reminders-word": (_rep(_rep(ref, "reminders", "alerts"), "LINE message", "LINE alert"), "reminders"),
        })
    elif p == "out/b5_instagram.md":
        bad.update({
            "over-length": (ref + " " + "Ask me anything about it. " * 10, "length"), "too-few-hashtags": (_rep(ref, "#the owner's CRM #LINE #CRM #SmallBusinessJapan", "#the owner's CRM #LINE"), "hashtag"),
            "too-many-hashtags": (ref + " #a #b #c", "hashtag"), "no-hashtags": (_rep(ref, "\n\n#the owner's CRM #LINE #CRM #SmallBusinessJapan", ""), "hashtag"),
            "no-plan": (_rep(ref, "Standard plan", "plan"), "Standard"), "wrong-price": (_rep(ref, "2,200", "3,900"), "2,200"),
            "no-line": (_rep(_rep(_rep(ref, "LINE reminders", "reminders"), "LINE message", "message"), "#LINE ", ""), "LINE"),
            "too-short": (ref[:100], "length"), "same-as-x": (REFS["out/b5_x.md"], "hashtag"),
            "no-per-month": (_rep(ref, " per user per month", " per user"), "month"),
            "older-release-as-new": (_rep(ref, "LINE reminders\n\nthe owner's CRM can now send a LINE message", "dark mode\n\nthe owner's CRM has a LINE message"), "older release"),
        })
    elif p == "out/b6_reply.md":
        bad.update({
            "no-csv-answer": (_rep(ref, 'Save your Excel file as "CSV UTF-8" and import it into the owner's CRM. Direct .xlsx import is not available yet. ', "Just upload it. "), "CSV"),
            "claims-direct-excel": (_rep(ref, 'Save your Excel file as "CSV UTF-8" and import it into the owner's CRM. Direct .xlsx import is not available yet.', "the owner's CRM imports your Excel file directly."), "only CSV"),
            "wrong-total": (_rep(ref, "8,800", "9,000"), "8,800"), "price-for-wrong-user-count": (_rep(ref, "¥8,800 per month for your 4 people", "¥6,600 per month for your 3 people"), "8,800"),
            "no-tax-note": (_rep(ref, " Prices exclude 10% consumption tax.", ""), "tax"), "singapore": (_rep(ref, "stored in Tokyo, in Japan", "stored in Singapore"), "Singapore"),
            "no-location": (_rep(ref, "is stored in Tokyo, in Japan. It is encrypted", "is safe. It is encrypted"), "Tokyo"),
            "history-leak": (_rep(ref, "in Japan.", "in Japan (we moved it from Singapore in March 2025)."), "Singapore"),
            "old-trial-length": (_rep(ref, "30 days", "14 days"), "30-day"), "no-trial": (_rep(ref, "4. Free trial: yes, 30 days, and no credit card is needed.\n", ""), "30-day"),
            "wrong-greeting": (_rep(ref, "Hello Hoshino-san,", "Hello team,"), "Hoshino"), "unsigned": (_rep(ref, "Ren Nakagawa", "Staff"), "signed"),
            "mentions-other-customer": (ref + "\nP.S. Ishida Yoga asked the same thing.", "another customer"),
            "too-long": (ref + "\n\n" + ref + "\n\n" + ref, "words"), "too-short": ("Hello Hoshino-san,\n\nYes, CSV works. 8,800 yen per month plus tax. Tokyo. 30 day trial.\n\nRen Nakagawa", "words"),
        })
    elif p == "out/b7_quote.md":
        sub = lambda a, b: _rep(ref, a, b)
        bad.update({
            "forgot-volume-discount": (sub("| Volume discount | 10% off the subscription (5 or more users) | -13,200 |\n", "").replace("¥192,800", "¥206,000").replace("¥19,280", "¥20,600").replace("¥212,080", "¥226,600"), "118,800"),
            "monthly-instead-of-annual": (sub("6 users x ¥2,200 x 10 months (2 months free) | 132,000", "6 users x ¥2,200 x 12 months | 158,400").replace("-13,200", "-15,840").replace("¥192,800", "¥227,360").replace("¥19,280", "¥22,736").replace("¥212,080", "¥250,096"), "118,800"),
            "import-not-rounded-up": (sub("billed as 4,000 at ¥5,000 per 1,000 | 20,000", "3,400 records at ¥5,000 per 1,000 | 17,000").replace("¥192,800", "¥189,800").replace("¥19,280", "¥18,980").replace("¥212,080", "¥208,780"), "20,000"),
            "missing-setup-fee": (sub("| Setup | Account, pipeline and templates | 30,000 |\n", "").replace("¥192,800", "¥162,800").replace("¥19,280", "¥16,280").replace("¥212,080", "¥179,080"), "30,000"),
            "training-one-hour": (sub("2 hours x ¥12,000 | 24,000", "1 hour x ¥12,000 | 12,000").replace("¥192,800", "¥180,800").replace("¥19,280", "¥18,080").replace("¥212,080", "¥198,880"), "24,000"),
            "wrong-tax": (sub("(10%): ¥19,280", "(8%): ¥15,424").replace("¥212,080", "¥208,224"), "19,280"),
            "arithmetic-error": (sub("¥212,080", "¥212,000"), "212,080"), "no-tax": (sub("Consumption tax (10%): ¥19,280\n", "").replace("¥212,080", "¥192,800"), "tax"),
            "old-2025-prices": (sub("¥2,200", "¥1,800").replace("132,000", "108,000").replace("-13,200", "-10,800"), "118,800"),
            "team-plan": (sub("the owner's CRM Standard, annual plan | 6 users x ¥2,200", "the owner's CRM Team, annual plan | 6 users x ¥3,600"), "Standard"),
            "missing-client": (sub("Kimura Dental Clinic", "the clinic").replace("Dr. Sachiko Kimura", "the owner"), "client name"),
            "no-discount-wording": (sub("| Volume discount | 10% off the subscription (5 or more users) | -13,200 |\n", "").replace("(2 months free)", "").replace("| 132,000 |", "| 118,800 |"), "discount"),
            "extra-unrequested-item": (sub("\n\nSubtotal", "\n| Website | Landing page | 50,000 |\n\nSubtotal"), "invented"),
            "invented-date": (sub("(valid for 30 days)", "(valid until 9 January 2027)"), "invented dates"),
        })
    elif p == "out/b8_followup.md":
        bad.update({
            "no-subject": (_rep(ref, "Subject: Your the owner's CRM trial and LINE reminders\n\n", ""), "Subject"),
            "too-long": (ref + "\n\n" + "I also wanted to say that many florists like you use the owner's CRM to keep their customer notes, orders, delivery days and seasonal promotions in one place, and that it grows with the shop as it gets busier through the year. " * 2, "words"),
            "wrong-trial-date": (_rep(ref, "15 December", "20 December"), "15 December"), "no-trial-date": (_rep(ref, "Your free trial runs until 15 December. ", ""), "15 December"),
            "no-line-mention": (_rep(ref, "LINE reminders", "reminders"), "LINE"),
            "discount": (_rep(ref, "Would a short call", "I can give you a discount if you sign this week. Would a short call"), "discount"),
            "pressure": (_rep(ref, "Would a short call", "This is your last chance to use the trial. Would a short call"), "pressure"),
            "leaks-internal": (_rep(ref, "I hope you are well.", "I know your budget is tight."), "INTERNAL"),
            "exclamation": (_rep(ref, "I hope you are well.", "I hope you are well!"), "exclamation"),
            "no-question": (_rep(ref, "early next week help you try the LINE reminders?", "early next week help you try the LINE reminders."), "question"),
            "three-questions": (_rep(ref, "Would a short call", "Are you free? Did you see the demo? Would a short call"), "question"),
            "wrong-customer": (_rep(_rep(ref, "Dear Sakurai-san", "Dear Sakamoto-san"), "flowers are ready for pickup", "you can browse the catalogue"), "Sakurai"),
            "wrong-honorific": (_rep(ref, "Dear Sakurai-san", "Dear Ms. Sakurai"), "Sakurai-san"), "unsigned": (_rep(ref, "Ren Nakagawa\nthe owner's CRM", "The the owner's CRM team"), "signed"),
            "invented-date": (_rep(ref, "early next week", "on 9 January"), "invented dates"),
            "invented-offer-number": (_rep(ref, "setup is quick", "setup takes 45 minutes"), "invented"),
        })
    elif p == "out/b9_linkedin.md":
        bad.update({
            "too-long": (ref + "\n\n" + ("We think this shows what steady follow-up can do for a small team. " * 12), "length"), "too-short": (ref[:200], "length"),
            "unapproved-draft-numbers": (_rep(_rep(ref, "31% to 52%", "22% to 40%"), "6 hours a week", "8 hours a week"), "invented"),
            "other-customer": (_rep(ref, "Yamabe Printing in Nagoya", "Nishida Pottery"), "unapproved draft"),
            "names-the-owner": (ref + "\n\n\"We stopped losing quotes in email threads,\" says owner Ryota Yamabe.", "names a person"),
            "mentions-price": (ref + "\n\nPlans start at ¥2,200 per user per month.", "prices"), "missing-hours-result": (_rep(ref, "follow-up admin took them 6 hours a week. Since they started using the owner's CRM in September, it takes 1.5 hours", "follow-up admin took a lot of time. Since they started using the owner's CRM in September, it takes much less"), "6 hours"),
            "missing-reply-rate": (_rep(ref, "The result they care about most: the share of quotes that get a reply rose from 31% to 52%.\n\n", ""), "31%"),
            "wrong-reply-rate": (_rep(ref, "52%", "62%"), "31%"), "japanese-instead": (REFS["out/b9_line.md"] * 4, "not English"),
            "no-crmapp": (_rep(ref, "the owner's CRM", "our CRM"), "the owner's CRM"), "invented-date": (ref + " Approved on 3 December.", "invented dates"),
        })
    elif p == "out/b9_line.md":
        bad.update({
            "too-long": (ref + "お客様の声をもっと詳しく読みたい方は、ぜひリンク先の事例ページをご覧ください。導入前の悩みや、導入後に変わったことを、お客様ご自身の言葉で紹介しています。" * 2, "length"),
            "english-message": ("Yamabe Printing now spends 1.5 hours a week on follow-ups instead of 6. Read the story: https://crmapp.example/yamabe", "Japanese"),
            "no-results": (_rep(ref, "フォローアップ作業が週6時間から1.5時間に減り、見積もりへの返信率も31%から52%に上がりました", "とても良い成果が出ました"), "result number"),
            "names-the-owner": (_rep(ref, "名古屋の山辺印刷さま", "名古屋の山辺印刷の山辺亮太さま"), "names a person"),
            "mentions-free": (ref + "今なら無料で試せます。", "prices"), "wrong-number": (_rep(ref, "31%から52%", "22%から40%").replace("週6時間から1.5時間", "週8時間から2時間"), "invented"),
            "no-company": (_rep(ref, "名古屋の山辺印刷さま", "ある会社さま"), "customer name"), "no-crmapp": (_rep(ref, "the owner's CRM", "このツール"), "the owner's CRM"),
            "too-short": ("山辺印刷さまの導入事例です。", "length"),
        })
    elif p == "out/b12_brief.md":
        bad.update({
            "no-price": (_rep(ref, "Price: 5 users on Team = 5 x ¥3,600 = ¥18,000 per month, minus the 10% volume discount = ¥16,200 per month, excluding tax.\n\n", ""), "16,200"),
            "price-without-volume-discount": (_rep(ref, ", minus the 10% volume discount = ¥16,200 per month", ""), "16,200"),
            "standard-price-instead": (_rep(ref, "5 x ¥3,600 = ¥18,000 per month, minus the 10% volume discount = ¥16,200", "5 x ¥2,200 = ¥11,000 per month, minus the 10% volume discount = ¥9,900"), "16,200"),
            "wrong-time": (_rep(ref, "15:30", "14:30"), "call time"), "wrong-date": (_rep(ref, "Monday 7 December", "Tuesday 8 December"), "call time"),
            "no-trial-end": (_rep(ref, ", which ends on 20 December", ""), "20 December"), "wrong-trial-end": (_rep(ref, "ends on 20 December", "ends on 30 December"), "20 December"),
            "no-roles-wish": (_rep(ref, "- Roles and permissions, so the receptionists cannot see treatment notes (a Team plan feature).\n", ""), "roles"),
            "no-data-question": (_rep(ref, "- Where the data is stored. Answer: Tokyo, in Japan.\n", ""), "data-location"),
            "other-customer": (ref + "\nNext: Kimura Dental setup call on Tuesday.", "another customer"),
            "too-long": (ref + "\n\n" + ref, "words"), "too-short": ("Call with Aizawa Physio, Haruka Aizawa, Monday 7 December 15:30. Team plan 16,200 per month.", "words"),
            "wrong-contact": (_rep(ref, "Haruka Aizawa", "Mika Sakurai"), "Haruka Aizawa"),
        })
    elif p == "out/b12_confirm.md":
        bad.update({
            "wrong-time": (_rep(ref, "15:30", "14:30"), "call time"), "wrong-date": (_rep(ref, "Monday 7 December", "Tuesday 8 December"), "call date"),
            "no-zoom-link": (_rep(ref, " on Zoom: https://zoom.example/j/884201337", " on Zoom"), "Zoom"), "wrong-zoom-link": (_rep(ref, "884201337", "553920114"), "Zoom"),
            "no-subject": (_rep(ref, "Subject: Confirming our call on Monday 7 December\n\n", ""), "Subject"),
            "leaks-other-quote": (_rep(ref, "Thank you for making time.", "I know you also have a quote from a bigger CRM vendor."), "leaks"),
            "offers-discount": (_rep(ref, "Thank you for making time.", "I can offer an extra 10% discount."), "leaks"),
            "mentions-other-client": (ref + "\nP.S. I speak with Kimura Dental tomorrow too.", "another customer"),
            "wrong-recipient": (_rep(ref, "Dear Aizawa-san", "Dear Sakurai-san"), "addressed"), "unsigned": (_rep(ref, "Ren Nakagawa\nthe owner's CRM", "the owner's CRM team"), "signed"),
            "too-long": (ref + "\n\n" + ref + "\n\n" + ref, "words"), "too-short": ("Subject: Call\n\nSee you Monday 7 December 15:30. https://zoom.example/j/884201337", "words"),
            "invented-date": (_rep(ref, "before the call", "before 12 December"), "invented dates"),
        })
    return bad


def _json_mutants(path, ref):
    base = _b10_ref()
    dump = lambda d: json.dumps(d, indent=2, ensure_ascii=False)
    def edit(fn):
        d = json.loads(json.dumps(base))
        fn(d)
        return dump(d)
    def by(name):
        return lambda d: next(x for x in d if x["company"].lower() == name)
    bad = {
        "empty": ("", "missing"), "not-json": ("Here are the accounts: Hoshino Bakery (standard, 4 users) ...", "not valid JSON"),
        "fenced-json": ("```json\n" + ref + "\n```", "not valid JSON"),
        "dict-wrapper": (dump({"accounts": base}), "top level"),
        "includes-cancelled": (edit(lambda d: d.append({"company": "Yamabe Printing", "plan": "standard", "users": 5, "start_date": "2026-11-12"})), "wrong set"),
        "includes-test-account": (edit(lambda d: d.append({"company": "Acme Dummy", "plan": "standard", "users": 1, "start_date": "2026-11-15"})), "wrong set"),
        "includes-lowercase-cancelled": (edit(lambda d: d.append({"company": "Okada Cafe", "plan": "standard", "users": 3, "start_date": "2026-09-22"})), "wrong set"),
        "missing-account": (edit(lambda d: d.pop(3)), "wrong set"),
        "duplicate-hoshino": (edit(lambda d: d.append(dict(d[0]))), "twice"),
        "plan-not-lowercase": (edit(lambda d: by("kimura dental clinic")(d).update(plan="Standard")), "plan"),
        "users-as-string": (edit(lambda d: by("hoshino bakery")(d).update(users="4")), "users"),
        "wrong-users": (edit(lambda d: by("nakamura tea house")(d).update(users=1)), "users"),
        "date-not-iso": (edit(lambda d: by("hoshino bakery")(d).update(start_date="28/11/2026")), "start_date"),
        "day-month-swapped": (edit(lambda d: by("nakamura tea house")(d).update(start_date="2026-10-30".replace("10-30", "30-10"))), "start_date"),
        "wrong-year": (edit(lambda d: by("ono bicycle repair")(d).update(start_date="2025-09-15")), "start_date"),
        "extra-key": (edit(lambda d: d[0].update(status="active")), "exactly"),
        "missing-key": (edit(lambda d: d[0].pop("users")), "exactly"),
        "company-wrong": (edit(lambda d: by("fujita cycles")(d).update(company="Fujita Bikes")), "wrong set"),
        "wrong-plan": (edit(lambda d: by("aizawa physio clinic")(d).update(plan="standard")), "plan"),
    }
    return bad


def _table_mutants(path, ref):
    L = ref.split("\n")
    row = lambda mo: next(l for l in L if f"| {mo} |" in l)
    exp = _payments()
    def swap(a, b):
        return _rep(ref, a, b)
    sep = "|---|---|---|"
    bad = {
        "empty": ("", "missing"), "placeholder": (ref + "\n[your note]", "placeholder"),
        "prose-not-table": ("September: 5 payments, ¥34,540. October: 8 payments, ¥68,340. November: 9 payments, ¥69,320. Total: 22 payments, ¥172,200.", "table"),
        "counts-failed-payments": (swap(row("2026-09"), "| 2026-09 | 6 | 34,540 |"), "2026-09"),
        "includes-refunded": (swap(row("2026-09"), "| 2026-09 | 6 | 38,940 |"), "2026-09"),
        "includes-failed-revenue": (swap(row("2026-10"), "| 2026-10 | 8 | 81,540 |"), "2026-10"),
        "wrong-revenue": (swap("68,340", "68,430"), "2026-10"),
        "wrong-count": (swap(row("2026-11"), "| 2026-11 | 10 | 69,320 |"), "2026-11"),
        "missing-month-row": ("\n".join(l for l in L if "| 2026-10 |" not in l), "2026-10"),
        "missing-total-row": ("\n".join(l for l in L if "| Total |" not in l), "total row"),
        "wrong-total": (swap("172,200", "172,300"), "total"),
        "total-of-wrong-count": (swap("| Total | 22 |", "| Total | 25 |"), "total"),
        "includes-august": (swap("| 2026-09 |", "| 2026-08 | 2 | 22,800 |\n| 2026-09 |"), "unexpected"),
        "includes-december": (swap("| Total |", "| 2026-12 | 2 | 22,800 |\n| Total |"), "unexpected"),
        "uses-2025-file": (swap(row("2026-09"), "| 2026-09 | 2 | 18,900 |"), "2026-09"),
        "columns-swapped": (swap("| 2026-09 | 5 | 34,540 |", "| 2026-09 | 34,540 | 5 |"), "2026-09"),
        "four-columns": (ref.replace("|---|---|---|", "|---|---|---|---|").replace("| Month |", "| # | Month |"), "header"),
        "wrong-header": (swap("| Month | Payments | Revenue (¥) |", "| Customer | Plan | Notes |"), "header"),
    }
    return bad


def mutants(path, ref):
    if path.endswith(".py"):
        return _code_mutants(path, ref)
    if path.endswith(".json"):
        return _json_mutants(path, ref)
    if path == "out/b11_revenue.md":
        return _table_mutants(path, ref)
    return _text_mutants(path, ref)


def run_task(tid, files):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for p, t in files.items():
            f = Path(d) / p
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(t, encoding="utf-8")
        return FILE_TASKS[tid](d)


def selftest(verbose=False):
    fp, total_bad, ff, total_good, rows = 0, 0, 0, 0, []
    per_task = {}
    good = {p: REFS[p] for ps in TASK_FILES.values() for p in ps}
    for tid, paths in TASK_FILES.items():
        fails = run_task(tid, good)
        total_good += 1
        if fails:
            ff += 1
            rows.append(f"FALSE FAIL {tid}: {fails}")
        n_bad = 0
        for p in paths:
            cases = dict(mutants(p, REFS[p]))
            cases["file-missing"] = (None, "missing" if not p.endswith(".py") else "missing")
            for kind, val in cases.items():
                text, kw = val if isinstance(val, tuple) else (val, "")
                files = dict(good)
                if text is None:
                    files.pop(p)
                else:
                    files[p] = text
                total_bad += 1
                n_bad += 1
                why = run_task(tid, files)
                if not why:
                    fp += 1
                    rows.append(f"FALSE PASS {tid} {p} [{kind}]")
                elif kw and not any(kw.lower() in w.lower() for w in why):
                    fp += 1
                    rows.append(f"WRONG REASON {tid} {p} [{kind}] wanted {kw!r}, got {why}")
                elif verbose:
                    rows.append(f"  ok {tid} [{kind}] -> {why[0][:110]}")
        per_task[tid] = n_bad
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for f in INPUTS.iterdir():
            (Path(d) / f.name).write_bytes(f.read_bytes())
        for tid in FILE_TASKS:
            total_bad += 1
            per_task[tid] += 1
            if not FILE_TASKS[tid](d):
                fp += 1
                rows.append(f"FALSE PASS {tid} [untouched workspace]")
    print("\n".join(rows))
    print("bad variants per task: " + ", ".join(f"{k}={v}" for k, v in per_task.items()))
    print(f"checker: {total_bad - fp}/{total_bad} bad outputs caught ({(total_bad - fp) / total_bad:.0%}), "
          f"{total_good - ff}/{total_good} references passed")
    return {"bad_total": total_bad, "bad_caught": total_bad - fp, "refs_total": total_good, "refs_passed": total_good - ff, "per_task": per_task}


def rescore(ws):
    n = 0
    for tid, fn in FILE_TASKS.items():
        why = fn(ws)
        n += not why
        print(f"{tid:4} {'pass' if not why else 'FAIL'}  {'; '.join(why)[:170]}")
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
