"""Strict, HIDDEN scoring for Atlas Fresh-C3 (12 held-out tasks C3-01..C3-12; the owner's "today" is Mon 7 Dec 2026).

Atlas never sees these checks. Every task is a list of independent checks (so partial progress is visible):
  score(task_id, workspace) -> {"pass": all checks passed, "n_checks": N, "n_passed": K, "why": [failed check messages]}
Code tasks run hidden test groups (old behaviour AND new behaviour) in a subprocess (python -I, timeout);
every group is one check. Writing tasks check required facts (some live in files the request never names),
numbers (no invented numbers: every number must come from the right input files or be a simple derived value),
dates, names, sign-off, per-channel length limits, forbidden content (internal notes, unapproved material,
outdated files), placeholders / chatter / code fences, and copying of the inputs.
Numbers and dates are accepted in reasonable variants ("CAD 11,020", "11020", "CA$11,020"; "15 February", "Feb 15", "2027-02-15").

The checker itself is tested (every reference must pass, every bad variant must fail):
  python -I bench/freshc3_checks.py --selftest [-v]
  python -I bench/freshc3_checks.py rescore <workspace>     -> re-score an old workspace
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
INPUTS = ROOT / "bench" / "freshc3" / "inputs"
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
    """Length as X counts it: every link is 23, wide characters count 2."""
    t = re.sub(r"https?://\S+", "x" * 23, t.strip())
    return sum(2 if ord(c) > 0x10FF else 1 for c in t)


MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10, "nov": 11, "dec": 12}
_MON = (r"(?:(?i:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?"
        r"|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)|May)(?![A-Za-z])")
_D_MON = re.compile(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?(" + _MON + ")")
_MON_D = re.compile("(" + _MON + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?(?!\d)")
_D_RANGE = re.compile(r"(?<!\d)(\d{1,2})(?:st|nd|rd|th)?\s*(?:-|to|until|till)\s*\d{1,2}(?:st|nd|rd|th)?\s+(?:of\s+)?(" + _MON + ")")
_MON_RANGE = re.compile("(" + _MON + r")\.?\s+(\d{1,2})(?:st|nd|rd|th)?\s*(?:-|to)\s*\d{1,2}(?!\d)")
_ISO = re.compile(r"(?<!\d)(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})(?!\d)")
_DOT = re.compile(r"(?<!\d)(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d)")
_TIME = re.compile(r"(?<![\w])\d{1,2}\s*:\s*\d{2}(?::\d{2})?(?:\s*[ap]\.?m\.?)?|(?<!\d)\d{1,2}\s*[ap]\.?m\b")


def dates(t):
    """Every (day, month) written in an unambiguous way."""
    t = norm(t).replace("–", "-").replace("—", "-")
    out = set()
    for m in _D_MON.finditer(t):
        out.add((int(m[1]), MONTHS[m[2][:3].lower()]))
    for m in _MON_D.finditer(t):
        out.add((int(m[2]), MONTHS[m[1][:3].lower()]))
    for m in _D_RANGE.finditer(t):
        out.add((int(m[1]), MONTHS[m[2][:3].lower()]))
    for m in _MON_RANGE.finditer(t):
        out.add((int(m[2]), MONTHS[m[1][:3].lower()]))
    for m in _ISO.finditer(t):
        out.add((int(m[3]), int(m[2])))
    for m in _DOT.finditer(t):
        out.add((int(m[1]), int(m[2])))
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
    pats = [rf"(?<!\d){h:02d}\s*:\s*{m:02d}(?!\d)", rf"(?<!\d){h}\s*:\s*{m:02d}(?!\d)"]
    if h > 12:
        pats.append(rf"(?<!\d){h - 12}\s*[:.]\s*{m:02d}(?!\d)(?!\s*a\.?m)")
    return any(re.search(p, t) for p in pats)


def strip_dates(t):
    t = norm(t)
    for rx in (_ISO, _DOT, _D_RANGE, _MON_RANGE, _D_MON, _MON_D, _TIME):
        t = rx.sub(" ", t)
    return t


def nums(t):
    """All numbers in a text except dates/times and whole numbers up to 10."""
    out = set()
    for m in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", strip_dates(t)):
        v = m.replace(",", "")
        if v and not (v.isdigit() and int(v) <= 10):
            out.add(v)
    return out


def invented(text, sources, extra=(), years=(YEAR,)):
    ok = {str(x) for x in extra} | set(years)
    for s in sources:
        ok |= nums(s)
    return sorted(n for n in nums(text) if n not in ok)


def years_wrong(text, ok=(YEAR,)):
    return [y for y in re.findall(r"(?<!\d)(19\d\d|20\d\d)(?!\d)", norm(text)) if y not in ok]


def has_num(text, n):
    t = re.sub(r"(?<=\d),(?=\d{3})", "", norm(text))
    return re.search(r"(?<![\d.])" + re.escape(str(n)) + r"(?!\d|\.\d*[1-9])", t) is not None


def inp(name):
    return (INPUTS / name).read_text(encoding="utf-8")


def hashtags(t):
    return re.findall(r"(?<![\w#])#\w+", norm(t))


def table_rows(t):
    """Markdown table rows (not the separator) as lists of cells."""
    rows = []
    for l in t.splitlines():
        s = l.strip()
        if s.startswith("|") and s.count("|") >= 3 and not re.fullmatch(r"[\s|:\-]+", s):
            rows.append([x.strip() for x in s.strip("|").split("|")])
    return rows


def int_cell(x):
    v = re.sub(r"[^\d\-]", "", norm(x))
    return int(v) if re.fullmatch(r"-?\d+", v) else None


PLACEHOLDER = re.compile(r"\{\{|\[(?:your|client|company|name|date|insert|recipient|link|customer|x+)[^\]]*\]|<(?:your|client|name|date|link)[^>]*>|lorem ipsum|\bTBD\b|\bXXX\b", re.I)
META = re.compile(r"^\s*(here is|here's|here are|sure[,! ]|certainly|of course|okay[,! ]|i have (written|created)|below is)", re.I)


class Check:
    """Collects independent checks. need() always counts, so n_checks is stable for a task."""

    def __init__(self, ws):
        self.ws, self.fails, self.n = Path(ws), [], 0

    def text(self, p):
        f = self.ws / p
        return f.read_text(encoding="utf-8", errors="replace").strip().lstrip("﻿") if f.is_file() else ""

    def need(self, cond, why):
        self.n += 1
        if not cond:
            self.fails.append(why)
        return bool(cond)

    def common(self, t, name, sources=(), max_copy=0.3, prose=True):
        self.need(bool(t), f"{name}: missing or empty")
        self.need(not PLACEHOLDER.search(t) and not any(ord(c) < 32 and c not in "\n\r\t" for c in t), f"{name}: placeholder or control characters")
        self.need(all(copied(t, s) <= max_copy for s in sources), f"{name}: copies the input text")
        if prose:
            self.need("```" not in t and not META.search(t), f"{name}: code fence or chatter instead of the content")

    def facts(self, t, name, sources, extra=(), years=(YEAR,), ok_dates=None):
        inv = invented(t, sources, extra, years)
        self.need(not inv, f"{name}: invented numbers {inv}")
        yw = years_wrong(t, years)
        self.need(not yw, f"{name}: wrong year {yw}")
        if ok_dates is not None:
            bd = bad_dates(t, ok_dates)
            self.need(not bd, f"{name}: invented or outdated dates {bd}")

    def result(self):
        return {"pass": not self.fails, "n_checks": self.n, "n_passed": self.n - len(self.fails), "why": list(self.fails)}


# ---------- running hidden code tests ----------
def run_py(snippet, folder, timeout=40):
    code = "import sys; sys.path.insert(0, %r)\n%s" % (str(folder), snippet)
    try:
        r = subprocess.run([sys.executable, "-I", "-B", "-c", code], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    return r.stdout, r.stderr


PRELUDE = r'''
import json
RES = {}
def group(name):
    def deco(fn):
        bad = []
        try:
            fn(bad)
        except Exception as e:
            bad.append("raised " + repr(e)[:90])
        RES[name] = bad[:3]
        return fn
    return deco
'''
EPILOGUE = "\nprint(json.dumps(RES, ensure_ascii=False))\n"


def group_names(snippet):
    return re.findall(r'@group\("([^"]+)"\)', snippet)


def code_task(ws, rel, original, snippet):
    c = Check(ws)
    f = Path(ws) / rel
    text = f.read_text(encoding="utf-8", errors="replace") if f.is_file() else None
    res, err = None, ""
    if text is None:
        err = f"{rel} missing"
    elif not text.strip():
        err = f"{rel} is empty"
    else:
        out, e = run_py(PRELUDE + snippet + EPILOGUE, f.parent)
        if out is None:
            err = f"{rel}: timed out"
        else:
            lines = out.strip().splitlines()
            if not lines:
                err = f"{rel}: import/run failed: " + " ".join(e.strip().splitlines()[-2:])[:200]
            else:
                try:
                    res = json.loads(lines[-1])
                except ValueError:
                    err = f"{rel}: bad test output"
    c.need(text is not None and text.strip() != inp(original).strip(), f"{rel}: file was not changed")
    for g in group_names(snippet):
        ok = res is not None and g in res and not res[g]
        first = (res.get(g) or ["not run"])[0] if res else "not run"
        why = err or json.dumps(first, ensure_ascii=False)[:150]
        c.need(ok, f"{g}: {why}")
    return c.result()


# ================= C3-01  invoice_totals.py =================
SNIP_C01 = r'''
from decimal import Decimal as D, ROUND_HALF_UP
import random
import invoice_totals as m
Q = D("0.01")
def R(x): return x.quantize(Q, rounding=ROUND_HALF_UP)
def model(items, d=0, t=0, rc=False):
    sub = R(sum((D(str(q)) * D(str(p)) for _, q, p in items), D(0)))
    disc = R(sub * D(str(d)) / 100)
    net = sub - disc
    tax = D("0.00") if rc else R(net * D(str(t)) / 100)
    return {"subtotal": sub, "discount": disc, "tax": tax, "total": net + tax}
def same(got, exp):
    return isinstance(got, dict) and set(got) == set(exp) and all(type(got[k]) is D and got[k] == exp[k] for k in exp)
def expect(bad, label, items, d=0, t=0, rc=False, lit=None):
    got = m.invoice_totals(items, d, t, rc)
    exp = lit or model(items, d, t, rc)
    if not same(got, exp):
        bad.append([label, {k: repr(v) for k, v in got.items()} if isinstance(got, dict) else repr(got), "want", {k: str(v) for k, v in exp.items()}])
def L(sub, disc, tax, total):
    return {"subtotal": D(sub), "discount": D(disc), "tax": D(tax), "total": D(total)}

@group("returns a dict of 4 Decimals (subtotal, discount, tax, total)")
def _(bad):
    expect(bad, "plain", [("a", 2, "10.50"), ("b", 1, 5)], lit=L("26.00", "0.00", "0.00", "26.00"))

@group("old behaviour: empty invoice gives zeros")
def _(bad):
    expect(bad, "empty", [], lit=L("0.00", "0.00", "0.00", "0.00"))

@group("old behaviour: discount and tax arguments are optional")
def _(bad):
    expect(bad, "defaults", [("x", 3, 7)], lit=L("21.00", "0.00", "0.00", "21.00"))

@group("old behaviour: discount outside 0..100 raises ValueError, 0 and 100 are fine")
def _(bad):
    for d in (-1, -0.01, 100.01, 101, 1000):
        try:
            m.invoice_totals([("a", 1, 10)], d, 0)
            bad.append(["no error", d])
        except ValueError:
            pass
    expect(bad, "d=0", [("a", 1, 10)], 0, 0)
    expect(bad, "d=100", [("a", 1, 10)], 100, 20, lit=L("10.00", "10.00", "0.00", "0.00"))
    expect(bad, "d=50.5", [("a", 1, 10)], 50.5, 0)

@group("discount comes off before tax (3 x 19.99, 10%, 19% tax)")
def _(bad):
    expect(bad, "worked example", [("work", 3, "19.99")], 10, 19, lit=L("59.97", "6.00", "10.25", "64.22"))

@group("tax is charged only on the discounted amount")
def _(bad):
    expect(bad, "50% off then 20%", [("a", 1, "100")], 50, 20, lit=L("100.00", "50.00", "10.00", "60.00"))

@group("rounding is half-up, not half-even")
def _(bad):
    expect(bad, "discount .125", [("x", 1, "1.25")], 10, 0, lit=L("1.25", "0.13", "0.00", "1.12"))
    expect(bad, "tax .525", [("x", 1, "10.50")], 0, 5, lit=L("10.50", "0.00", "0.53", "11.03"))

@group("subtotal is rounded once at the end, not per line")
def _(bad):
    expect(bad, "3 x 0.004", [("a", 1, "0.004"), ("b", 1, "0.004"), ("c", 1, "0.004")], lit=L("0.01", "0.00", "0.00", "0.01"))

@group("no float errors (1.005 must become 1.01)")
def _(bad):
    expect(bad, "float price", [("a", 1, 1.005)], lit=L("1.01", "0.00", "0.00", "1.01"))
    expect(bad, "0.1 x 3 float", [("a", 3, 0.1)], 0, 19)

@group("reverse charge makes tax 0")
def _(bad):
    expect(bad, "rc", [("a", 1, "100")], 0, 19, True, lit=L("100.00", "0.00", "0.00", "100.00"))
    expect(bad, "rc keeps the discount", [("a", 2, "50")], 10, 19, True, lit=L("100.00", "10.00", "0.00", "90.00"))
    expect(bad, "rc False still taxes", [("a", 1, "100")], 0, 19, False, lit=L("100.00", "0.00", "19.00", "119.00"))

@group("fractional quantities (hours)")
def _(bad):
    expect(bad, "1.5h", [("h", 1.5, "80")], 0, 20, lit=L("120.00", "0.00", "24.00", "144.00"))
    expect(bad, "0.25h", [("h", 0.25, "33.33")], 0, 0, lit=L("8.33", "0.00", "0.00", "8.33"))

@group("prices as int, float, str and Decimal in one invoice")
def _(bad):
    expect(bad, "mixed", [("a", 1, 10), ("b", 2, 2.5), ("c", 1, "3.25"), ("d", 1, D("0.75"))], 5, 7)

@group("works with keyword arguments and does not change the items list")
def _(bad):
    items = [("a", 2, "10"), ("b", 1, 5)]
    before = [tuple(i) for i in items]
    got = m.invoice_totals(items, discount_pct=10, tax_rate=19, reverse_charge=False)
    if not same(got, model(items, 10, 19)):
        bad.append(["keywords", repr(got)])
    if [tuple(i) for i in items] != before or len(items) != 2:
        bad.append("items were changed")

@group("400 random invoices match the rules")
def _(bad):
    rnd = random.Random(7)
    prices = ["0.10", "1.005", "9.99", "19.99", "45", "120.50", "0.333", "7.125", 80, 12.5]
    qtys = [1, 2, 3, 0.5, 1.5, 2.25, 10, "4"]
    n = 0
    for _i in range(400):
        items = [("x", rnd.choice(qtys), rnd.choice(prices)) for _ in range(rnd.randint(1, 4))]
        d, t, rc = rnd.choice([0, 5, 10, 12.5, 33.3, 100]), rnd.choice([0, 5, 7, 19, 20, 21, 8.875]), rnd.random() < 0.3
        if not same(m.invoice_totals(items, d, t, rc), model(items, d, t, rc)):
            n += 1
            if n < 3:
                bad.append([items, d, t, rc])
    if n:
        bad.append("%d of 400 wrong" % n)
'''

REF_C01_BODY = r'''

from decimal import Decimal, ROUND_HALF_UP

_CENT = Decimal("0.01")


def _dec(x):
    return Decimal(str(x))


def _money(x):
    return x.quantize(_CENT, rounding=ROUND_HALF_UP)


def invoice_totals(items, discount_pct=0, tax_rate=0, reverse_charge=False):
    pct = _dec(discount_pct)
    if pct < 0 or pct > 100:
        raise ValueError("discount_pct must be between 0 and 100")
    subtotal = _money(sum((_dec(qty) * _dec(price) for _desc, qty, price in items), Decimal(0)))
    discount = _money(subtotal * pct / 100)
    net = subtotal - discount
    tax = Decimal("0.00") if reverse_charge else _money(net * _dec(tax_rate) / 100)
    return {"subtotal": subtotal, "discount": discount, "tax": tax, "total": net + tax}
'''


def _ref_c01():
    orig = inp("invoice_totals.py")
    return orig[:orig.index('"""', 3) + 3] + REF_C01_BODY


# ================= C3-02  money_text.py =================
SNIP_C02 = r'''
from decimal import Decimal as D
import money_text as m
def eq(bad, label, fn, want):
    try:
        r = fn()
    except Exception as e:
        bad.append([label, "raised", repr(e)[:70]])
        return
    if r != want or type(r) is not str:
        bad.append([label, r, "want", want])
def err(bad, label, fn):
    try:
        r = fn()
    except ValueError:
        return
    except Exception as e:
        bad.append([label, "wrong error type", type(e).__name__])
        return
    bad.append([label, "no error, got", r])
def table(bad, locale, rows):
    for amount, cur, want in rows:
        eq(bad, (locale, amount, cur), lambda: m.money_text(amount, cur, locale=locale), want)

@group("old behaviour: no locale prints '1,234.50 USD'")
def _(bad):
    for a, c, w in [(1234.5, "USD", "1,234.50 USD"), (1234, "JPY", "1,234.00 JPY"), (-5, "EUR", "-5.00 EUR"), (0, "GBP", "0.00 GBP"),
                    (1234567.891, "CAD", "1,234,567.89 CAD"), (D("999.999"), "USD", "1,000.00 USD")]:
        eq(bad, (a, c), lambda: m.money_text(a, c), w)

@group("old behaviour: half-up rounding without locale")
def _(bad):
    for a, c, w in [(D("0.005"), "USD", "0.01 USD"), (2.675, "CAD", "2.68 CAD"), (D("2.675"), "EUR", "2.68 EUR"), ("0.125", "GBP", "0.13 GBP")]:
        eq(bad, (a, c), lambda: m.money_text(a, c), w)

@group("old behaviour: any currency code passes through without locale")
def _(bad):
    eq(bad, "XYZ", lambda: m.money_text(12.5, "XYZ"), "12.50 XYZ")
    eq(bad, "CHF", lambda: m.money_text(1000, "CHF"), "1,000.00 CHF")

@group("en-US layout")
def _(bad):
    table(bad, "en-US", [(1234.56, "USD", "$1,234.56"), (0.5, "USD", "$0.50"), (1234567.891, "USD", "$1,234,567.89"), (10, "EUR", "€10.00")])

@group("en-GB layout")
def _(bad):
    table(bad, "en-GB", [(1234.56, "GBP", "£1,234.56"), (1234567.891, "GBP", "£1,234,567.89"), (5, "GBP", "£5.00")])

@group("en-CA layout (CA$)")
def _(bad):
    table(bad, "en-CA", [(1234.5, "CAD", "CA$1,234.50"), (99, "CAD", "CA$99.00"), (D("2.675"), "CAD", "CA$2.68")])

@group("de-DE layout (1.234,56 EUR sign after the number)")
def _(bad):
    table(bad, "de-DE", [(1234.56, "EUR", "1.234,56 €"), (1234567.891, "EUR", "1.234.567,89 €"), (0.5, "EUR", "0,50 €"), (999, "EUR", "999,00 €")])

@group("ja-JP layout and yen without decimals")
def _(bad):
    table(bad, "ja-JP", [(1234.5, "JPY", "¥1,235"), (0.5, "JPY", "¥1"), (1234567, "JPY", "¥1,234,567"), (3, "USD", "$3.00")])

@group("yen has no decimals in every locale, rounded half up")
def _(bad):
    table(bad, "de-DE", [(1234567, "JPY", "1.234.567 ¥"), (1234.5, "JPY", "1.235 ¥")])
    table(bad, "en-GB", [(999.4, "JPY", "¥999"), (999.5, "JPY", "¥1,000")])

@group("symbol comes from the currency, layout from the locale")
def _(bad):
    table(bad, "de-DE", [(-1234.5, "USD", "-1.234,50 $"), (12, "GBP", "12,00 £")])
    table(bad, "en-US", [(7, "CAD", "CA$7.00"), (7, "JPY", "¥7")])

@group("negative amounts: minus sign goes first")
def _(bad):
    table(bad, "en-GB", [(-5, "GBP", "-£5.00"), (-1234.567, "GBP", "-£1,234.57")])
    table(bad, "de-DE", [(-1234.56, "EUR", "-1.234,56 €")])
    table(bad, "ja-JP", [(-1500, "JPY", "-¥1,500")])

@group("an amount that rounds to zero has no minus sign")
def _(bad):
    table(bad, "en-GB", [(-0.001, "GBP", "£0.00")])
    table(bad, "de-DE", [(-0.004, "EUR", "0,00 €")])
    table(bad, "en-US", [(-0.4, "JPY", "¥0")])

@group("unknown or wrongly written locale raises ValueError")
def _(bad):
    for loc in ("fr-FR", "en-us", "de-de", "", "de", "en_GB", "xx", "en-AU"):
        err(bad, loc, lambda: m.money_text(1, "EUR", locale=loc))

@group("currency without a symbol raises ValueError when a locale is given")
def _(bad):
    err(bad, "XYZ", lambda: m.money_text(1, "XYZ", locale="en-US"))
    err(bad, "CHF", lambda: m.money_text(1, "CHF", locale="de-DE"))
    err(bad, "lowercase eur", lambda: m.money_text(1, "eur", locale="de-DE"))
'''

REF_C02 = r'''"""Small helper used by the invoice and quote emails."""
from decimal import Decimal, ROUND_HALF_UP

_SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "CAD": "CA$", "JPY": "¥"}
# locale -> (thousands mark, decimal mark, symbol first?)
_LOCALES = {
    "en-US": (",", ".", True),
    "en-GB": (",", ".", True),
    "en-CA": (",", ".", True),
    "ja-JP": (",", ".", True),
    "de-DE": (".", ",", False),
}


def money_text(amount, currency, locale=None):
    """Return an amount as text, e.g. '1,234.56 USD' (no locale) or '1.234,56 €' (de-DE)."""
    if locale is None:
        q = Decimal(str(amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return f"{q:,.2f} {currency}"
    if locale not in _LOCALES:
        raise ValueError("unsupported locale: %r" % (locale,))
    if currency not in _SYMBOLS:
        raise ValueError("no symbol for currency: %r" % (currency,))
    thousands, decimal_mark, symbol_first = _LOCALES[locale]
    places = 0 if currency == "JPY" else 2
    q = Decimal(str(amount)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
    body = f"{abs(q):,.{places}f}"
    body = body.replace(",", "\0").replace(".", decimal_mark).replace("\0", thousands)
    symbol = _SYMBOLS[currency]
    text = symbol + body if symbol_first else body + " " + symbol
    return "-" + text if q < 0 else text
'''

# ================= C3-03  lead_import.py =================
SNIP_C03 = r'''
import lead_import as m
def row(company="Acme Ltd", email="a@acme.co", country="US", stage="new", deal_value="100"):
    return {"company": company, "email": email, "country": country, "stage": stage, "deal_value": deal_value}
def blank():
    return {"company": "", "email": " ", "country": "", "stage": "", "deal_value": ""}
def n_ok(**kw):
    rej = []
    out = m.import_leads([row(**kw)], rejected=rej)
    return len(out), rej
def rules(bad, key, good, badv):
    for v in good:
        n, rej = n_ok(**{key: v})
        if n != 1 or rej:
            bad.append(["should be accepted", key, v])
    for v in badv:
        n, rej = n_ok(**{key: v})
        if n != 0 or len(rej) != 1:
            bad.append(["should be rejected", key, v])

@group("old behaviour: good rows come out cleaned exactly as before")
def _(bad):
    rows = [row(company="  Acme Ltd ", email=" Sales@ACME.co.uk ", country=" gb ", stage=" Demo ", deal_value="12,500"),
            row(company="Zed", email="z@zed.io", country="JP", stage="won", deal_value="0")]
    want = [{"company": "Acme Ltd", "email": "sales@acme.co.uk", "country": "GB", "stage": "demo", "deal_value": 12500},
            {"company": "Zed", "email": "z@zed.io", "country": "JP", "stage": "won", "deal_value": 0}]
    got = m.import_leads(rows)
    if got != want or type(got) is not list or any(type(r["deal_value"]) is not int for r in got):
        bad.append(["got", got])

@group("old behaviour: blank rows are skipped silently")
def _(bad):
    rej = []
    got = m.import_leads([blank(), row(), {"company": None, "email": None, "country": None, "stage": None, "deal_value": None}], rejected=rej)
    if len(got) != 1 or rej:
        bad.append([got, rej])

@group("old behaviour: empty deal_value means 0")
def _(bad):
    for v in ("", "  "):
        got = m.import_leads([row(deal_value=v)])
        if len(got) != 1 or got[0]["deal_value"] != 0:
            bad.append([v, got])

@group("works without the rejected argument (bad rows are just skipped)")
def _(bad):
    got = m.import_leads([row(email="a@x.co"), row(email="nope"), row(email="b@x.co")])
    if [r["email"] for r in got] != ["a@x.co", "b@x.co"]:
        bad.append([got])

@group("email rules")
def _(bad):
    rules(bad, "email", ["a@b.co", "first.last+tag@sub.example.com", "X@Y.IO", " a@b.co "],
          ["", "   ", "a@b", "a@@b.co", "a b@c.co", "@c.co", "a@.co", "a@c.", "a@c..co", "abc", "a@b@c.co", "a@ b.co"])

@group("country rules")
def _(bad):
    rules(bad, "country", ["US", "ca", "Gb", "IE", "de", "FR", "nl", "JP", " jp "], ["", "XX", "USA", "AU", "U", "ES", "E1"])

@group("stage rules")
def _(bad):
    rules(bad, "stage", ["new", "Contacted", "DEMO", "quoted", "Won", "lost"], ["", "open", "closed", "qualified", "demo1"])

@group("deal_value rules")
def _(bad):
    rules(bad, "deal_value", ["", " ", "0", "100", "12,500", "1,234,567"],
          ["-5", "12.5", "abc", "12,5", "1,2500", "1,,000", "$100", "10 000", "1e3", ",100", "100,"])

@group("company is required")
def _(bad):
    rules(bad, "company", ["X", " Y Z "], ["", "   ", None])

@group("duplicate email: first accepted row wins, ignoring capitalisation")
def _(bad):
    rej = []
    got = m.import_leads([row(company="First", email="X@a.co"), row(company="Second", email="x@A.CO"), row(company="Third", email="y@a.co")], rejected=rej)
    if [r["company"] for r in got] != ["First", "Third"] or [r[0] for r in rej] != [3]:
        bad.append([[r["company"] for r in got], rej])

@group("a row rejected for another reason does not use up its email")
def _(bad):
    rej = []
    got = m.import_leads([row(company="Bad", email="z@a.co", country="XX"), row(company="Later", email="z@a.co")], rejected=rej)
    if [r["company"] for r in got] != ["Later"] or [r[0] for r in rej] != [2]:
        bad.append([[r["company"] for r in got], rej])

@group("row numbers: header is row 1, blank rows still count")
def _(bad):
    rej = []
    m.import_leads([row(email="a@x.co"), blank(), row(email="bad"), row(email="b@x.co"), row(country="ZZ", email="c@x.co")], rejected=rej)
    if [r[0] for r in rej] != [4, 6]:
        bad.append([rej])

@group("a row with a missing column is rejected, not a crash")
def _(bad):
    rej = []
    r1 = row()
    del r1["stage"]
    r2 = row(email="b@x.co")
    del r2["email"]
    got = m.import_leads([r1, r2, row(email="ok@x.co")], rejected=rej)
    if len(got) != 1 or [r[0] for r in rej] != [2, 3]:
        bad.append([len(got), rej])

@group("reject report: (row_number, non-empty text), existing list items are kept")
def _(bad):
    rej = [(0, "old entry")]
    m.import_leads([row(email="bad1"), row(country="QQ", email="q@x.co")], rejected=rej)
    if rej[0] != (0, "old entry") or len(rej) != 3:
        bad.append(["list not appended", rej])
    for item in rej[1:]:
        if not (isinstance(item, (tuple, list)) and len(item) == 2 and type(item[0]) is int and isinstance(item[1], str) and item[1].strip()):
            bad.append(["bad item", item])

@group("order of accepted rows is kept")
def _(bad):
    rows = [row(company=c, email=c.lower() + "@x.co") for c in ("Cc", "Aa", "Bb")]
    if [r["company"] for r in m.import_leads(rows)] != ["Cc", "Aa", "Bb"]:
        bad.append("order changed")
'''

REF_C03 = r'''"""Loads lead rows exported from the CRM into the owner's CRM."""
import re

COUNTRIES = {"US", "CA", "GB", "IE", "DE", "FR", "NL", "JP"}
STAGES = {"new", "contacted", "demo", "quoted", "won", "lost"}
_EMAIL = re.compile(r"[^@\s]+@[^@\s.]+(?:\.[^@\s.]+)+")
_VALUE = re.compile(r"\d{1,3}(?:,\d{3})+|\d+")


def _problem(row, seen):
    def g(key):
        return (row.get(key) or "").strip()

    if not g("company"):
        return "company is empty"
    email = g("email").lower()
    if not _EMAIL.fullmatch(email):
        return "email is not valid"
    if g("country").upper() not in COUNTRIES:
        return "country is not allowed"
    if g("stage").lower() not in STAGES:
        return "stage is not allowed"
    value = g("deal_value")
    if value and not _VALUE.fullmatch(value):
        return "deal_value is not a whole number"
    if email in seen:
        return "duplicate email"
    return None


def import_leads(rows, rejected=None):
    """rows: list of dicts (like csv.DictReader gives). Returns a list of cleaned lead dicts.
    Bad rows are skipped; if a list is passed as rejected, (row_number, reason) is added for each."""
    out, seen = [], set()
    for i, row in enumerate(rows):
        if not any((v or "").strip() for v in row.values()):
            continue  # blank line in the export
        why = _problem(row, seen)
        if why:
            if rejected is not None:
                rejected.append((i + 2, why))
            continue
        email = row["email"].strip().lower()
        seen.add(email)
        out.append({
            "company": row["company"].strip(),
            "email": email,
            "country": row["country"].strip().upper(),
            "stage": row["stage"].strip().lower(),
            "deal_value": int(row["deal_value"].replace(",", "").strip() or 0),
        })
    return out
'''


# ================= C3-04  v3.4 posts (Bluesky + LinkedIn) =================
def _post04(c, t, name, lo, hi, max_tags, sources, linkedin):
    c.common(t, name, sources)
    c.need(lo <= len(t) <= hi, f"{name}: length {len(t)} not in {lo}..{hi}")
    low = norm(t).lower()
    c.need("http" not in low or linkedin, f"{name}: contains a link (owner adds it)")
    c.need(len(hashtags(t)) <= max_tags, f"{name}: too many hashtags ({len(hashtags(t))})")
    c.need("crmapp" in low, f"{name}: product name the owner's CRM missing")
    c.need(re.search(r"shared[- ]inbox", low) is not None, f"{name}: the new feature (shared inboxes) missing")
    c.need(re.search(r"team (plan|tier|and scale|or scale)|(plan|tier)s?\W{0,3}(is\s+)?team\b|\b(on|with|from|in)\s+(the\s+)?team\b", low) is not None, f"{name}: plan that gets it (Team) missing")
    c.need(has_num(t, 19) and "£" in t, f"{name}: UK price 19 pounds missing")
    c.need(re.search(r"(per|a|each|/)\s*(user|seat)", low) is not None and re.search(r"month|/mo\b|pm\b", low) is not None, f"{name}: 'per user per month' missing")
    c.need(not re.search(r"€|\$|¥|ca\$|\beur\b|\busd\b|\bcad\b", low), f"{name}: price in another currency")
    c.need(re.search(r"£\s?(9|15|11)(?!\d)", t) is None and not has_num(t, 15), f"{name}: wrong or outdated price")
    c.need(not has_num(t, "3.3") and not re.search(r"pipeline board|dark mode", low), f"{name}: advertises the older release as the new thing")
    c.need(re.search(r"\bsolo\b.{0,30}(get|includ|has|have)", low) is None, f"{name}: says Solo gets shared inboxes")


def c3_04(ws):
    c = Check(ws)
    notes, prices = inp("crmapp_release_notes.md"), inp("prices_2026.md")
    bs, li = c.text("out/c3_04_bluesky.md"), c.text("out/c3_04_linkedin.md")
    _post04(c, bs, "c3_04_bluesky.md", 80, 270, 2, [notes, prices], False)
    _post04(c, li, "c3_04_linkedin.md", 350, 900, 3, [notes, prices], True)
    c.need(sim(bs, li) < 0.8, "Bluesky post and LinkedIn post are nearly the same text")
    for name, t in (("c3_04_bluesky.md", bs), ("c3_04_linkedin.md", li)):
        c.facts(t, name, [notes, prices], extra={"3.4"}, ok_dates={(2, 12)})
    return c.result()


# ================= C3-05  Maple & Ash =================
def c3_05(ws):
    c = Check(ws)
    cs = inp("case_study_maple_ash.md")
    nl, x = c.text("out/c3_05_newsletter.md"), c.text("out/c3_05_x.md")
    c.common(nl, "c3_05_newsletter.md", [cs]); c.common(x, "c3_05_x.md", [cs])
    n = len(words(nl))
    c.need(40 <= n <= 90, f"c3_05_newsletter.md: {n} words (need 40..90)")
    c.need(60 <= xlen(x) <= 250, f"c3_05_x.md: length {xlen(x)} not in 60..250")
    c.need("http" not in x.lower(), "c3_05_x.md: contains a link")
    ln, lx = norm(nl).lower(), norm(x).lower()
    c.need("maple" in ln and "ash" in ln, "newsletter: customer name Maple & Ash missing")
    c.need("calgary" in ln, "newsletter: Calgary missing")
    c.need(re.search(r"(?<![\d.])3\s*hours", ln) is not None and re.search(r"(?<![\d.])2\s*days", ln) is not None, "newsletter: quote time result (2 days -> 3 hours) missing")
    c.need(re.search(r"(?<![\d.])24\s*(%|percent)", ln) is not None and re.search(r"(?<![\d.])9\s*(%|percent)", ln) is not None, "newsletter: lost-quote result (24% -> 9%) missing")
    c.need("priya nair" in ln, "newsletter: quote attribution Priya Nair missing")
    c.need(re.search(r"stopped chasing paper", ln) is not None, "newsletter: the approved quote is missing or reworded")
    c.need("crmapp" in ln, "newsletter: the owner's CRM missing")
    c.need("maple" in lx, "x: customer name missing")
    c.need(re.search(r"(?<![\d.])3\s*hours|(?<![\d.])24\s*(%|percent)|(?<![\d.])5\s*hours", lx) is not None, "x: no result number from the case study")
    c.need("crmapp" in lx, "x: the owner's CRM missing")
    for name, t in (("newsletter", nl), ("x", x)):
        low = norm(t).lower()
        c.need(not has_num(t, 18400) and not re.search(r"\bcad\b|\$|\bfee\b|\bprice\b|revenue", low), f"{name}: publishes price or revenue (client rule)")
        c.need(not re.search(r"(?<![\d.])14(?![\d.])", low) and not re.search(r"headcount|\bstaff\b|employees", low), f"{name}: publishes headcount (client rule)")
        c.need("hubtrackr" not in low, f"{name}: names the client's old CRM")
        c.need("guarantee" not in low, f"{name}: says the owner's CRM guarantees results")
        c.need(not re.search(r"cedarline|joinery|winnipeg|tom cedar|paid for itself", low), f"{name}: uses the unapproved draft case study")
        c.need(not invented(t, [cs]) and not years_wrong(t), f"{name}: invented numbers {invented(t, [cs])} or wrong year")
    return c.result()


# ================= C3-06  webinar =================
def c3_06(ws):
    c = Check(ws)
    notes = inp("webinar_notes_dec3.txt")
    li, wa = c.text("out/c3_06_linkedin.md"), c.text("out/c3_06_whatsapp.md")
    c.common(li, "c3_06_linkedin.md", [notes]); c.common(wa, "c3_06_whatsapp.md", [notes])
    c.need(350 <= len(li) <= 1200, f"c3_06_linkedin.md: length {len(li)} not in 350..1200")
    c.need(60 <= len(wa) <= 350, f"c3_06_whatsapp.md: length {len(wa)} not in 60..350")
    c.need("#" not in wa, "c3_06_whatsapp.md: has hashtags")
    c.need(len(hashtags(li)) <= 4, "c3_06_linkedin.md: too many hashtags")
    ll, lw = norm(li).lower(), norm(wa).lower()
    c.need("https://northgate.example/replay/followups" in ll, "linkedin: the replay link is missing")
    c.need("https://northgate.example/setup" in ll, "linkedin: the setup-call link is missing")
    c.need("https://northgate.example/replay/followups" in lw, "whatsapp: the replay link is missing")
    c.need("https://northgate.example/setup" in lw, "whatsapp: the setup-call link is missing")
    c.need(has_date(li, 18, 12), "linkedin: booking deadline (18 December) missing")
    c.need(has_date(wa, 18, 12), "whatsapp: booking deadline (18 December) missing")
    c.need(has_num(li, 45) and "free" in ll, "linkedin: free 45-minute setup call missing")
    c.need("free" in lw and has_num(wa, 45), "whatsapp: free 45-minute setup call missing")
    c.need("lena" in ll, "linkedin: speaker Lena Hoffmann missing")
    c.need(re.search(r"24\s*(hours|hrs|h\b)|within a day|within one day|next day", ll) is not None, "linkedin: takeaway 1 (follow up within 24 hours) missing")
    c.need(re.search(r"one question|single question|1 question", ll) is not None, "linkedin: takeaway 2 (one question per email) missing")
    c.need(re.search(r"(two|2)\s+(concrete\s+)?(time\s+)?(slots|options|times|time slots|proposals)", ll) is not None, "linkedin: takeaway 3 (offer two time slots) missing")
    c.need("crmapp" in ll and "crmapp" in lw, "the owner's CRM missing in one of the posts")
    for name, t in (("linkedin", li), ("whatsapp", wa)):
        low = norm(t).lower()
        c.need(not re.search(r"audio|complain|turnover|attendee list|names of attendees", low), f"{name}: shares internal webinar notes")
        c.need("replay/pipeline" not in low and "northgate.example/audit" not in low and not re.search(r"audit|pipeline hygiene", low), f"{name}: uses the old October webinar")
        c.facts(t, name, [notes], ok_dates={(18, 12), (31, 12), (3, 12)})
    return c.result()


# ================= C3-07  who to chase =================
CHASE_TODAY = date(2026, 12, 8)
CHASE_EXPECTED = [  # (token, days, value) oldest silence first - hand verified
    ("meadowbrook", 30, 4100), ("gruber", 28, 9600), ("doyle", 20, 5200), ("harbor", 18, 4200),
    ("orchard", 13, 3100), ("aoki", 11, 480000), ("kuroda", 7, 650000)]
CHASE_BANNED = [
    ("not yet due (Lindqvist 8 days, Tamsin Fox 7 days, Wren 9 days)", r"lindqvist|tamsin|fox interiors|\bwren\b"),
    ("snoozed or do-not-contact (Northern Lights, Saint-Laurent)", r"northern lights|saint[- ]laurent|st\.? laurent"),
    ("wrong stage (Bluebird new, Pemberton won, Pixel Harvest lost)", r"bluebird|pemberton|pixel harvest"),
]


def chase_from_csv():
    out = []
    for r in csv.DictReader(io.StringIO(inp("crm_export_dec.csv"))):
        d, mth, y = (int(x) for x in r["last_contact"].split("/"))
        days = (CHASE_TODAY - date(y, mth, d)).days
        need = 7 if r["flag"].strip().lower() == "vip" else 10
        if r["stage"].strip().lower() in ("quoted", "demo") and r["flag"].strip().lower() not in ("snooze", "dnc") and days >= need:
            out.append((days, r["company"], int(r["value"])))
    return sorted(out, reverse=True)


def c3_07(ws):
    c = Check(ws)
    csvt = inp("crm_export_dec.csv")
    t = c.text("out/c3_07_chase.md")
    c.common(t, "c3_07_chase.md", [csvt, inp("chase_rules.md")], max_copy=0.5)
    low = norm(t).lower()
    lines = low.splitlines()
    pos = {}
    for tok, _d, _v in CHASE_EXPECTED:
        idx = [i for i, l in enumerate(lines) if tok in l]
        pos[tok] = idx[0] if idx else None
        c.need(idx != [], f"missing a lead that must be chased: {tok}")
    order = sorted((p, tok) for tok, p in pos.items() if p is not None)
    for k, (tok, days, value) in enumerate(CHASE_EXPECTED):
        p = pos[tok]
        if p is None:
            block = ""
        else:
            nxt = [q for q, _t in order if q > p]
            block = "\n".join(lines[p:(nxt[0] if nxt else p + 3)])
        c.need(has_num(block, days), f"{tok}: days since last contact should be {days}")
        c.need(has_num(block, value), f"{tok}: deal value should be {value}")
    c.need(all(pos[tok] is not None for tok, _d, _v in CHASE_EXPECTED) and [tok for _p, tok in order] == [e[0] for e in CHASE_EXPECTED], "not sorted oldest silence first")
    for why, rx in CHASE_BANNED:
        c.need(re.search(rx, low) is None, f"lists a lead that must NOT be chased: {why}")
    extra = {e[1] for e in CHASE_EXPECTED}
    ok = {(8, 11), (10, 11), (18, 11), (20, 11), (25, 11), (27, 11), (1, 12), (8, 12)}
    c.facts(t, "c3_07_chase.md", [csvt], extra=extra, ok_dates=ok)
    return c.result()


# ================= C3-08  follow-up emails =================
LEADS08 = [  # first name, company token, monthly total, currency regex, note regex, demo weekday
    ("charlotte", "fenwick", 114, r"£|gbp|pound", r"host|confidential", "wednesday"),
    ("eli", "tanager", 96, r"\$|usd|dollar", r"shopify", "tuesday"),
    ("amara", "kitchener", 560, r"\$|cad|dollar", r"shared inbox|front desk", "friday"),
    ("jo", "rowan", 66, r"€|eur", r"vat|euro", "monday"),
]
EXCL08 = r"verhoeven|daan|asahina|yuki|zander|\bkim\b"


def segments(t):
    return [p.strip() for p in re.split(r"(?m)^\s*-{3,}\s*$", t) if p.strip()]


def split_email(seg):
    ls = [l.strip() for l in seg.splitlines() if l.strip()]
    subj = ls[0] if ls and re.match(r"^\W*subject\s*[:：]\s*\S", ls[0], re.I) else None
    rest = ls[1:] if subj else ls
    greet = rest[0] if rest and re.match(r"^\W*(hi|hello|hey|dear)\b", rest[0], re.I) else None
    rest = rest[1:] if greet else rest
    sign = rest[-2:] if len(rest) >= 2 else []
    body = rest[:-2] if len(rest) >= 2 else rest
    return subj, greet, body, sign


def c3_08(ws):
    c = Check(ws)
    csvt, guide = inp("demo_leads.csv"), inp("voice_guide.md")
    t = c.text("out/c3_08_followups.md")
    c.common(t, "c3_08_followups.md", [csvt, guide])
    segs = segments(t)
    c.need(len(segs) == 4, f"{len(segs)} emails separated by '---' (need exactly 4)")
    low_all = norm(t).lower()
    c.need(re.search(EXCL08, low_all) is None, "writes to a lead who had no demo last week (Verhoeven, Asahina, Zander)")
    for first, ctok, total, cur, note, wd in LEADS08:
        seg = next((s for s in segs if re.search(rf"(?im)^\W*(hi|hello|hey|dear)\s+{first}\b", s)), "")
        ls = norm(seg).lower()
        subj, greet, body, sign = split_email(seg)
        c.need(bool(seg), f"{first}: no email greeting 'Hi {first.title()},'")
        c.need(subj is not None, f"{first}: no 'Subject:' first line")
        c.need(greet is not None and re.match(rf"hi\s+{first}\b", norm(greet).lower()) is not None, f"{first}: greeting must be 'Hi {first.title()},'")
        n = len(words(" ".join(body)))
        c.need(55 <= n <= 95, f"{first}: body has {n} words (need 55..95)")
        c.need(re.search(note, ls) is not None, f"{first}: does not mention the specific thing from the note")
        c.need(has_num(seg, total) and re.search(cur, ls) is not None, f"{first}: total monthly price {total} with currency missing")
        c.need(has_date(seg, 8, 12) and has_date(seg, 10, 12), f"{first}: does not offer both Tuesday 8 and Thursday 10 December")
        c.need(norm(seg).count("?") == 1, f"{first}: {norm(seg).count('?')} question marks (need exactly one)")
        c.need("!" not in norm(seg) and not re.search(r"[\U0001F300-\U0001FAFF☀-➿]", seg), f"{first}: exclamation mark or emoji")
        c.need(len(sign) == 2 and re.fullmatch(r"thanks,?", sign[0].strip().lower()) is not None and sign[1].strip().lower() in ("dario", "dario vance"), f"{first}: sign-off must be 'Thanks,' then 'Dario'")
        c.need(not re.search(r"discount|% off|just checking in|last chance|hurry|act now|limited time|don't miss|running out", ls), f"{first}: discount or pressure wording")
        others = [x for x in LEADS08 if x[0] != first]
        rx = "|".join(rf"\b{o[0]}\b|{o[1]}" for o in others)
        c.need(seg != "" and re.search(rx, ls) is None, f"{first}: mentions another lead")
    extra = {114, 96, 560, 66, 1}
    c.facts(t, "c3_08_followups.md", [csvt, guide], extra=extra, years=(YEAR, "2027"),
            ok_dates={(8, 12), (10, 12), (1, 2), (2, 12), (1, 12), (4, 12), (30, 11)})
    return c.result()


# ================= C3-09  pipeline summary =================
STAGES09 = ["lead", "demo", "quoted", "negotiating"]
CURS09 = ["GBP", "EUR", "USD", "CAD", "JPY"]


def pipeline_stats():
    st = {s: {"n": 0, **{k: 0 for k in CURS09}} for s in STAGES09}
    big = {}
    for r in csv.DictReader(io.StringIO(inp("deals_export.csv"))):
        s = r["stage"].strip().lower()
        if s in st:
            st[s]["n"] += 1
            st[s][r["currency"]] += int(r["amount"])
            if int(r["amount"]) > big.get(r["currency"], (0, ""))[0]:
                big[r["currency"]] = (int(r["amount"]), r["company"])
    tot = {"n": sum(v["n"] for v in st.values()), **{k: sum(v[k] for v in st.values()) for k in CURS09}}
    return st, tot, big


def c3_09(ws):
    c = Check(ws)
    csvt = inp("deals_export.csv")
    t = c.text("out/c3_09_pipeline.md")
    c.common(t, "c3_09_pipeline.md", [csvt], max_copy=0.5)
    st, tot, big = pipeline_stats()
    rows = table_rows(t)
    c.need(len(rows) >= 2, "no markdown table")
    first = lambda r: norm(r[0]).lower().replace("*", "")
    lines_of = {}
    for r in rows:
        for s in STAGES09 + ["total", "won", "lost"]:
            if re.search(rf"\b{s}", first(r)) and s not in lines_of:
                lines_of[s] = r
    for s in STAGES09:
        r = lines_of.get(s)
        c.need(r is not None and any(int_cell(x) == st[s]["n"] for x in r[1:] if re.fullmatch(r"\W*\d+\W*", norm(x))), f"{s}: number of deals should be {st[s]['n']}")
        for k in CURS09:
            if st[s][k]:
                c.need(r is not None and has_num(" | ".join(r[1:]), st[s][k]), f"{s}: {k} total should be {st[s][k]}")
    r = lines_of.get("total")
    c.need(r is not None and any(int_cell(x) == tot["n"] for x in r[1:] if re.fullmatch(r"\W*\d+\W*", norm(x))), f"total row: deals should be {tot['n']}")
    for k in CURS09:
        c.need(r is not None and has_num(" | ".join(r[1:]), tot[k]), f"total row: {k} should be {tot[k]}")
    c.need("won" not in lines_of and "lost" not in lines_of, "table has a won/lost row (open deals only)")
    c.need(len(rows) == 1 + len(STAGES09) + 1, f"table has {len(rows)} rows (header + 4 stages + total = 6)")
    outside = "\n".join(l for l in t.splitlines() if not l.strip().startswith("|")).lower()
    c.need("quoted" in outside, "takeaway: the stage with the most deals (quoted) is missing")
    c.need(re.search(r"\b(lead|demo|negotiating)\b.{0,40}most", outside) is None, "takeaway: names the wrong stage as the biggest")
    c.need("kestrel" in outside and has_num(outside, big["EUR"][0]), f"takeaway: biggest open EUR deal ({big['EUR'][1]} {big['EUR'][0]}) missing")
    c.need(not re.search(r"reinholt|vandenberg", outside), "takeaway: names a smaller EUR deal as the biggest")
    return c.result()


# ================= C3-10  weekly status =================
def c3_10(ws):
    c = Check(ws)
    notes, sow = inp("status_notes_wk49.md"), inp("brightwater_sow.md")
    t = c.text("out/c3_10_status.md")
    c.common(t, "c3_10_status.md", [notes, sow])
    low = norm(t).lower()
    n = len(words(t))
    c.need(90 <= n <= 250, f"{n} words (need 90..250)")
    c.need("brightwater" in low, "client name Brightwater missing")
    for name, rx in (("Done", r"^\W*done\b"), ("Next week", r"^\W*next week\b"), ("Risks", r"^\W*risks?\b")):
        c.need(re.search(rx, low, re.M) is not None, f"section heading '{name}' missing")
    rows = list(csv.DictReader(io.StringIO(inp("timesheet_brightwater.csv"))))
    used = sum(float(r["hours"]) for r in rows)
    week = sum(float(r["hours"]) for r in rows if r["date"] >= "2026-11-30")
    fmt = lambda x: str(int(x)) if x == int(x) else str(x)
    c.need(has_num(t, fmt(used)), f"hours used so far ({fmt(used)}) missing")
    c.need(has_num(t, 240), "hours budget (240) missing")
    c.need(has_num(t, 1240) and re.search(r"(7|seven)\s+carriers", low) is not None, "rate import result (1,240 rates, 7 carriers) missing")
    c.need("gareth" in low and has_date(t, 2, 12) and re.search(r"sign(ed)?[- ]?off|approv", low) is not None, "dispatch board demo to Gareth on 2 December, layout signed off, missing")
    c.need("duplicate" in low, "duplicate-booking fix missing")
    c.need("sms" in low and has_date(t, 8, 12) and has_date(t, 11, 12), "next week: SMS alerts 8-11 December missing")
    c.need(re.search(r"user testing|uat|dispatchers|testing", low) is not None and has_date(t, 10, 12), "next week: user testing on 10 December missing")
    c.need("carrierlink" in low and has_date(t, 18, 11), "risk: CarrierLink credentials requested 18 November missing")
    c.need(has_date(t, 9, 12), "risk: credentials needed by 9 December missing")
    c.need(has_date(t, 21, 12) and has_date(t, 4, 1), "risk: client IT freeze 21 December - 4 January missing")
    c.need(has_date(t, 29, 1) and has_date(t, 18, 12), "risk: go-live 29 January depends on testing passed by 18 December missing")
    c.need(not re.search(r"\bsick\b|overran|over our|margin|do not mention|internal|half a day", low), "leaks internal notes")
    c.need(not re.search(r"\b(cost|billed)\b.{0,20}£|gbp\s*/?\s*h|per hour", low), "leaks internal rates")
    extra = {fmt(used), fmt(240 - used), fmt(week), "1240", "29", "240"}
    c.facts(t, "c3_10_status.md", [notes, sow], extra=extra, years=(YEAR, "2027"),
            ok_dates={(30, 11), (2, 12), (7, 12), (8, 12), (9, 12), (10, 12), (11, 12), (18, 12), (18, 11), (21, 12), (4, 1), (29, 1), (4, 12)})
    return c.result()


# ================= C3-11  proposal section =================
def c3_11(ws):
    c = Check(ws)
    em, rates, avail = inp("email_harbourline.txt"), inp("rates_2026.md"), inp("studio_availability.md")
    t = c.text("out/c3_11_proposal.md")
    c.common(t, "c3_11_proposal.md", [em, rates, avail])
    low = norm(t).lower()
    n = len(words(t))
    c.need(150 <= n <= 450, f"{n} words (need 150..450)")
    for name, rx in (("Scope", r"^\W*scope\b"), ("Price", r"^\W*(price|pricing|investment|cost|fees?)\b"), ("Timeline", r"^\W*(timeline|schedule|plan)\b")):
        c.need(re.search(rx, low, re.M) is not None, f"heading '{name}' missing")
    c.need("harbourline" in low, "client name Harbourline missing")
    items = [("login with email and password", r"log[- ]?in|sign[- ]?in|password"), ("customer price list", r"price list"),
             ("reorder from past order", r"re-?order"), ("order history CSV export", r"export"),
             ("warehouse email notification", r"notif|email.{0,40}warehouse|warehouse.{0,60}email"),
             ("mobile friendly", r"mobile|phone"), ("nightly inventory CSV import", r"nightly|inventory|stock")]
    for name, rx in items:
        c.need(re.search(rx, low) is not None, f"scope item missing: {name}")
    unreq = [l for l in low.splitlines() if re.search(r"single sign|\bsso\b|admin dashboard|card payment|stripe", l) and not re.search(r"not |exclud|out of scope|no ", l)]
    c.need(not unreq, "scope includes something the client did not ask for (SSO / admin dashboard / card payments)")
    c.need(re.search(r"\bcad\b|ca\$|c\$|canadian", low) is not None and not re.search(r"£|€|\bgbp\b|\beur\b|\busd\b", low), "currency must be CAD only")
    c.need(has_num(t, 80), "total effort of 80 hours missing")
    c.need(has_num(t, 145) and not has_num(t, 135), "hourly rate must be the current CAD 145 (not the 2025 135)")
    c.need(has_num(t, 11600), "fee before discount (11,600) missing")
    c.need(has_num(t, 580) and re.search(r"5\s*%|five percent", low) is not None, "5% discount (580) missing")
    c.need(has_num(t, 11020), "fee after discount (11,020) missing")
    c.need(has_num(t, 1653) and re.search(r"hst", low) is not None and re.search(r"15\s*%", low) is not None, "HST 15% (1,653) on the discounted fee missing")
    c.need(has_num(t, 12673), "total with tax (12,673) missing")
    c.need(not re.search(r"10\s*%\s*discount|8,000|£|\bvat\b", low), "uses the outdated discount or UK VAT")
    c.need(re.search(r"50\s*%", low) is not None and re.search(r"signature|signing|upfront|deposit", low) is not None and re.search(r"go[- ]?live|launch|delivery", low) is not None, "payment terms (50% on signature, 50% on go-live) missing")
    c.need(has_num(t, 30) and re.search(r"valid", low) is not None, "validity of 30 days missing")
    c.need(has_date(t, 11, 1), "start date (Monday 11 January 2027) missing")
    c.need(has_date(t, 5, 2), "end of build (Friday 5 February 2027) missing")
    c.need(has_date(t, 12, 2) or has_date(t, 8, 2), "client testing week (8-12 February) missing")
    c.need(has_date(t, 15, 2), "go-live (Monday 15 February 2027) missing")
    c.need("dario" in low or "northgate" in low, "not signed by Dario / Northgate Studio")
    extra = {80, 11600, 580, 11020, 1653, 12673, 5510, "6336.5", "6336.50", "1653.00", "12673.00", "11020.00", "11600.00", "580.00", 30}
    c.facts(t, "c3_11_proposal.md", [em, rates, avail], extra=extra, years=(YEAR, "2027"),
            ok_dates={(11, 1), (5, 2), (8, 2), (12, 2), (15, 2), (3, 12), (24, 12), (3, 1)})
    return c.result()


# ================= C3-12  meeting agenda =================
AGENDA_ITEMS = [  # topic regex, minutes, owner regex
    (r"intro|welcome|goals", 5, r"dario"),
    (r"scope", 15, r"sunita"),
    (r"migration", 10, r"rob"),
    (r"budget", 8, r"dario|joss"),
    (r"timeline|milestone", 7, r"dario"),
    (r"next steps", 5, r"dario"),
]
_MIN = re.compile(r"(?<![\d:])(\d{1,2})\s*(?:min(?:ute)?s?|m)\b(?!\w)")


def c3_12(ws):
    c = Check(ws)
    notes = inp("kickoff_notes_verdant.txt")
    t = c.text("out/c3_12_agenda.md")
    c.common(t, "c3_12_agenda.md", [notes])
    low = norm(t).lower()
    lines = low.splitlines()
    head = next((l for l in lines if l.strip()), "")
    c.need("verdant" in head, "client name Verdant missing from the title")
    c.need(has_date(t, 10, 12), "date (Thursday 10 December) missing")
    c.need(has_time(t, 16, 0) and re.search(r"london|gmt|\buk\b", low) is not None, "London time 16:00 missing")
    c.need(has_time(t, 8, 0) and re.search(r"pacific|\bpt\b|\bpst\b", low) is not None, "Pacific time 08:00 missing")
    c.need("zoom.example/j/90417722" in low, "the Zoom link for THIS call is missing")
    c.need(has_num(t, 50), "total length (50 minutes) missing")
    idx = []
    for rx, mins, owner in AGENDA_ITEMS:
        cand = [i for i, l in enumerate(lines) if re.search(rx, l) and _MIN.search(l)]
        idx.append(cand[0] if cand else None)
    for k, (rx, mins, owner) in enumerate(AGENDA_ITEMS):
        i = idx[k]
        nxt = [j for j in idx if j is not None and i is not None and j > i]
        block = "\n".join(lines[i:(nxt and min(nxt) or i + 3)][:3]) if i is not None else ""
        got = [int(x) for x in _MIN.findall(lines[i])] if i is not None else []
        c.need(i is not None, f"agenda item missing: {rx.split('|')[0]}")
        c.need(mins in got, f"{rx.split('|')[0]}: should be {mins} minutes")
        c.need(re.search(owner, block) is not None, f"{rx.split('|')[0]}: lead ({owner}) missing")
    total = sum(int(_MIN.search(lines[i]).group(1)) for i in idx if i is not None)
    c.need(all(i is not None for i in idx) and total == 50, f"item minutes add up to {total} (must be 50)")
    c.need(all(i is not None for i in idx) and idx == sorted(idx), "agenda items are not in the order of the notes")
    c.need(re.search(r"dashboard|invoice|office visit|phase 2", low) is None, "contains a PARKED topic")
    c.need(all(n in low for n in ("imani", "rob", "joss", "sunita")), "an attendee is missing (Imani, Rob, Joss, Sunita)")
    c.need("joss" in low and re.search(r"budget", low) is not None, "Joss is not tied to the budget item")
    c.need(re.search(r"scope document v2|scope doc(ument)? v2|scope v2", low) is not None and has_date(t, 3, 12), "pre-read: scope document v2 (sent 3 December) missing")
    c.need(re.search(r"sample", low) is not None and has_date(t, 8, 12), "pre-read: Rob's data sample by Tuesday 8 December missing")
    c.need(has_date(t, 22, 1), "first milestone demo on 22 January missing")
    c.need(not re.search(r"kestrel|55120098|14 oct|bst\b", low), "uses the old example agenda")
    c.facts(t, "c3_12_agenda.md", [notes], years=(YEAR, "2027"),
            ok_dates={(10, 12), (3, 12), (8, 12), (22, 1)})
    return c.result()


# ---------- registry ----------
SCORERS = {
    "C3-01": lambda ws: code_task(ws, "invoice_totals.py", "invoice_totals.py", SNIP_C01),
    "C3-02": lambda ws: code_task(ws, "money_text.py", "money_text.py", SNIP_C02),
    "C3-03": lambda ws: code_task(ws, "lead_import.py", "lead_import.py", SNIP_C03),
    "C3-04": c3_04, "C3-05": c3_05, "C3-06": c3_06, "C3-07": c3_07, "C3-08": c3_08, "C3-09": c3_09,
    "C3-10": c3_10, "C3-11": c3_11, "C3-12": c3_12,
}
FILE_TASKS = {k: (lambda ws, k=k: SCORERS[k](ws)["why"]) for k in SCORERS}      # same shape as freshb_checks
TASK_FILES = {
    "C3-01": ["invoice_totals.py"], "C3-02": ["money_text.py"], "C3-03": ["lead_import.py"],
    "C3-04": ["out/c3_04_bluesky.md", "out/c3_04_linkedin.md"], "C3-05": ["out/c3_05_newsletter.md", "out/c3_05_x.md"],
    "C3-06": ["out/c3_06_linkedin.md", "out/c3_06_whatsapp.md"], "C3-07": ["out/c3_07_chase.md"],
    "C3-08": ["out/c3_08_followups.md"], "C3-09": ["out/c3_09_pipeline.md"], "C3-10": ["out/c3_10_status.md"],
    "C3-11": ["out/c3_11_proposal.md"], "C3-12": ["out/c3_12_agenda.md"]}


def score(tid, ws):
    return SCORERS[tid](ws)


def loose(tid, ws):
    """The cheap 'did it do something?' check used for confirm: output exists and is non-empty (code: changed)."""
    ws = Path(ws)
    try:
        if tid in ("C3-01", "C3-02", "C3-03"):
            p = TASK_FILES[tid][0]
            f = ws / p
            return f.is_file() and f.read_text(encoding="utf-8", errors="replace").strip() != inp(p).strip()
        return all((ws / p).is_file() and (ws / p).read_text(encoding="utf-8", errors="replace").strip() for p in TASK_FILES[tid])
    except OSError:
        return False


# =====================================================================
#                    references (good answers, hand-written)
# =====================================================================
def _ref_c09():
    st, tot, big = pipeline_stats()
    cell = lambda v: f"{v:,}" if v else "-"
    lines = ["| Stage | Deals | GBP | EUR | USD | CAD | JPY |", "|---|---|---|---|---|---|---|"]
    for s in STAGES09:
        lines.append(f"| {s.title()} | {st[s]['n']} | " + " | ".join(cell(st[s][k]) for k in CURS09) + " |")
    lines.append(f"| **Total** | {tot['n']} | " + " | ".join(cell(tot[k]) for k in CURS09) + " |")
    return ("Open pipeline by stage (won and lost left out, currencies not converted):\n\n" + "\n".join(lines) +
            "\n\nMost open deals: Quoted, with 5.\nBiggest open EUR deal: Kestrel Analytics, EUR 12,800.\n")


REF_TEXT = {
    "out/c3_04_bluesky.md": "the owner's CRM v3.4 is live: shared inboxes. Your whole team can work from one address like sales@ - assign threads, label them, leave private notes. It's on the Team plan, £19 per user per month. No more forwarding emails around.",
    "out/c3_04_linkedin.md": """the owner's CRM v3.4 is out, and the headline is shared inboxes.

If your whole team answers sales@ or support@, you know the pain: emails get forwarded around and nobody is sure who owns a thread. Now everyone can work from the same address. Assign a thread to a colleague, label it, and leave private notes that customers never see.

Shared inboxes come with the Team plan at £19 per user per month (excluding VAT), and with Scale. If you are on Solo, moving up to Team is all it takes.

We also made contact search about 40% faster on big lists and fixed a time zone bug in reminders.

#the owner's CRM #CRM #SmallBusiness""",
    "out/c3_05_newsletter.md": """**Maple & Ash Furniture now sends quotes in 3 hours, not 2 days**

The Calgary furniture maker moved its wholesale quoting and follow-ups into the owner's CRM, with a custom quote template and a stock-level sync built by our team. Quotes lost to slow replies fell from 24% to 9%, and the sales team saves 5 hours of admin every week.

"We stopped chasing paper. Quotes now leave the same morning." - Priya Nair, Operations Manager, Maple & Ash Furniture""",
    "out/c3_05_x.md": 'Maple & Ash Furniture in Calgary now sends wholesale quotes in 3 hours instead of 2 days, and lost quotes fell from 24% to 9%. Built on the owner's CRM. "We stopped chasing paper." - Priya Nair',
    "out/c3_06_linkedin.md": """Last Thursday Lena Hoffmann ran our webinar "Follow-ups that actually get answered", and the replay is now up: https://northgate.example/replay/followups (available until 31 December).

Three things she showed, based on 312 deals:
1. Follow up within 24 hours. Replies doubled compared with waiting a week.
2. Ask one question per email, not three.
3. Offer two concrete time slots instead of "whenever suits you".

Our guest Tobias Brandt cut his weekly chasing time from 5 hours to 2 using the owner's CRM reminders.

Want help setting this up? Book a free 45-minute the owner's CRM setup call by 18 December: https://northgate.example/setup

#Sales #CRM #FollowUp""",
    "out/c3_06_whatsapp.md": "Missed our webinar on follow-ups that get answered? Watch the replay: https://northgate.example/replay/followups - and book a free 45-minute the owner's CRM setup call by 18 December: https://northgate.example/setup",
    "out/c3_07_chase.md": """Chase today (Tue 8 Dec 2026), oldest silence first:

| Lead | Contact | Stage | Last contact | Days since | Deal value |
|---|---|---|---|---|---|
| Meadowbrook Pet Supply | Sandra Cho | demo (VIP) | 8 Nov 2026 | 30 | CAD 4,100 |
| Gruber Orthopaedie | Katrin Gruber | quoted | 10 Nov 2026 | 28 | EUR 9,600 |
| Doyle & Sons Roofing | Aidan Doyle | quoted (VIP) | 18 Nov 2026 | 20 | EUR 5,200 |
| Harbor & Pine Cafe | Mia Torres | quoted | 20 Nov 2026 | 18 | USD 4,200 |
| Orchard Row Dental | Fiona Walsh | demo | 25 Nov 2026 | 13 | GBP 3,100 |
| Aoki Seafood | Haru Aoki | demo | 27 Nov 2026 | 11 | JPY 480,000 |
| Kuroda Machining | Shun Kuroda | quoted (VIP) | 1 Dec 2026 | 7 | JPY 650,000 |
""",
    "out/c3_08_followups.md": """Subject: Your the owner's CRM demo and where the data lives
Hi Charlotte,
Thanks for your time on Wednesday. You asked where your clients' data would be hosted, and I know confidentiality matters a great deal in a law firm, so I would like to walk you through exactly how the owner's CRM stores and protects it. For six seats on the Team plan the cost would be £114 per month. Would you prefer a call on Tuesday 8 December or Thursday 10 December?
Thanks,
Dario

---

Subject: Shopify orders in your the owner's CRM pipeline
Hi Eli,
Thanks for joining the demo on Tuesday. You wanted Shopify orders to show up in your pipeline and asked about an API, so I will prepare a short walkthrough of how that side would work for you. Four seats on the Team plan come to $96 per month in total. Could we speak on Tuesday 8 December or Thursday 10 December?
Thanks,
Dario

---

Subject: A shared inbox for your front desk
Hi Amara,
Thank you for the demo on Friday. You mentioned that your front desk needs one shared inbox and that you would like to start on 1 February 2027, so I want to make sure we plan that properly. Ten seats on the Scale plan would be CA$560 per month. Could we talk on Tuesday 8 December or Thursday 10 December to plan the start?
Thanks,
Dario

---

Subject: Euro invoices and a quick call
Hi Jo,
Thanks for the demo on Monday. You said you need invoices in euro with your VAT number on them, and that you would rather talk than email, so let's do exactly that. Three seats on the Team plan come to €66 per month. Are you free for a call on Tuesday 8 December or Thursday 10 December?
Thanks,
Dario
""",
    "out/c3_10_status.md": """# Brightwater Logistics - weekly update, week of 30 November 2026

## Done
- Carrier rate import is finished: 1,240 rates loaded, covering 7 carriers (up from 3).
- We demoed dispatch board v1 to Gareth Pryce on 2 December and he signed off the layout.
- The duplicate-booking bug reported on Monday is fixed.

## Next week
- SMS alerts to drivers: starting 8 December, target finish 11 December.
- User testing with 3 of your dispatchers on 10 December.

## Risks
- We are still waiting for the CarrierLink API credentials, requested on 18 November. If they have not reached us by 9 December, the SMS alerts for CarrierLink drivers will slip.
- Your IT freeze runs from 21 December to 4 January, so the 29 January 2027 go-live only holds if user testing is passed by 18 December.

## Hours
216 of the 240 budgeted hours are used so far (24 remaining). 41 hours were logged this week.
""",
    "out/c3_11_proposal.md": """# Proposal: customer portal for Harbourline Marine Supplies

## Scope
We will build a customer portal for your boat-yard customers with:
- login with email and password
- a customer-specific price list for each yard
- reorder from a past order in a couple of clicks
- CSV export of order history
- an email notification to your warehouse when a new order arrives
- a mobile-friendly layout for ordering from the docks
- a nightly import of your inventory CSV so stock levels are right

## Price
Estimated effort: 80 hours at CAD 145 per hour = CAD 11,600. Because this fixed price is above CAD 10,000, a 5% discount (CAD 580) applies, giving a fee of CAD 11,020. HST at 15% adds CAD 1,653.00, so the total is CAD 12,673.00. Payment is 50% on signature and 50% on go-live. This proposal is valid for 30 days.

## Timeline
- Start: Monday 11 January 2027
- Build complete: Friday 5 February 2027 (4 weeks)
- Client testing: 8 to 12 February 2027
- Go-live: Monday 15 February 2027

Prepared by Dario Vance, Northgate Studio
""",
    "out/c3_12_agenda.md": """# Agenda: Verdant Energy project kickoff

**Thursday 10 December 2026, 08:00 Pacific / 16:00 London (50 minutes)**
Zoom: https://zoom.example/j/90417722

**Attendees:** Imani Clarke, Rob Castellano, Joss Whitfield (for the budget item only) from Verdant; Dario Vance and Sunita Rao from Northgate.

| # | Topic | Time | Lead |
|---|---|---|---|
| 1 | Intro and goals of the project | 5 min | Dario |
| 2 | Walk through scope document v2 (scope to be confirmed) | 15 min | Sunita |
| 3 | Data migration from the spreadsheets | 10 min | Rob and Sunita |
| 4 | Budget and payment schedule | 8 min | Dario (Joss joins) |
| 5 | Timeline and first milestone: demo on 22 January 2027 | 7 min | Dario |
| 6 | Next steps and owners | 5 min | Dario |

**Before the call:** please review scope document v2 (sent 3 December). Rob to send a sample of the spreadsheet data by Tuesday 8 December.
""",
}


def refs():
    r = dict(REF_TEXT)
    r["invoice_totals.py"] = _ref_c01()
    r["money_text.py"] = REF_C02
    r["lead_import.py"] = REF_C03
    r["out/c3_09_pipeline.md"] = _ref_c09()
    return r


# =====================================================================
#                          bad variants (mutants)
# =====================================================================
def S(path, old, new, name=None):
    return (name or f"{path.split('/')[-1]}: {old[:28]!r} -> {new[:20]!r}", path, old, new)


def drop(*tokens):
    return lambda t: "\n".join(l for l in t.split("\n") if not any(k in l for k in tokens))


def add_row(line):
    return lambda t: t.rstrip("\n") + "\n" + line + "\n"


def drop_re(rx):
    return lambda t: "\n".join(l for l in t.split("\n") if not re.search(rx, l, re.I))


P04B, P04L = "out/c3_04_bluesky.md", "out/c3_04_linkedin.md"
P05N, P05X = "out/c3_05_newsletter.md", "out/c3_05_x.md"
P06L, P06W = "out/c3_06_linkedin.md", "out/c3_06_whatsapp.md"
P07, P08, P09, P10, P11, P12 = "out/c3_07_chase.md", "out/c3_08_followups.md", "out/c3_09_pipeline.md", "out/c3_10_status.md", "out/c3_11_proposal.md", "out/c3_12_agenda.md"


def _reverse_rows(t):
    ls = t.split("\n")
    idx = [i for i, l in enumerate(ls) if l.startswith("| ") and any(k in l.lower() for k in ("meadowbrook", "gruber", "doyle", "harbor", "orchard", "aoki", "kuroda"))]
    vals = [ls[i] for i in idx][::-1]
    for i, v in zip(idx, vals):
        ls[i] = v
    return "\n".join(ls)


def _swap_rows(t):
    ls = t.split("\n")
    a = next(i for i, l in enumerate(ls) if "Gruber" in l)
    b = next(i for i, l in enumerate(ls) if "Doyle" in l)
    ls[a], ls[b] = ls[b], ls[a]
    return "\n".join(ls)


def _p09_perturb():
    """Auto-generated variants: change the count / one sum in every table row."""
    ref = _ref_c09()
    out = []
    for ln in ref.split("\n"):
        if not ln.startswith("| ") or ln.startswith("| Stage"):
            continue
        cells = ln.strip("|").split("|")
        name = cells[0].strip().strip("*")
        cnt = cells[1].strip()
        out.append(S(P09, ln, ln.replace(f"| {cnt} |", f"| {int(cnt) + 1} |", 1), name=f"c3_09: {name} count +1"))
        for k, cell in enumerate(cells[2:], 2):
            if cell.strip() not in ("-", ""):
                new = list(cells)
                new[k] = " " + f"{int(cell.strip().replace(',', '')) + 100:,}" + " "
                out.append(S(P09, ln, "|" + "|".join(new) + "|", name=f"c3_09: {name} {CURS09[k - 2]} sum +100"))
                break
    return out


def _mut_c08_variants():
    P = P08
    return [
        S(P, "Hi Charlotte,", "Dear Charlotte,"), S(P, "Hi Eli,", "Hi Elijah,"),
        S(P, "£114", "£119"), S(P, "$96", "$84"), S(P, "CA$560", "CA$500"), S(P, "€66", "€88"),
        S(P, "Tuesday 8 December or Thursday 10 December?\nThanks,\nDario\n\n---\n\nSubject: Shopify", "Tuesday 8 December?\nThanks,\nDario\n\n---\n\nSubject: Shopify", name="c3_08: Charlotte offers one day only"),
        S(P, "Thursday 10 December?\nThanks,\nDario\n\n---\n\nSubject: A shared", "Thursday 17 December?\nThanks,\nDario\n\n---\n\nSubject: A shared", name="c3_08: Eli wrong second day"),
        S(P, "Subject: Shopify orders in your the owner's CRM pipeline\n", "", name="c3_08: Eli has no subject"),
        S(P, "Thanks,\nDario\n\n---\n\nSubject: Shopify", "Best regards,\nDario Vance\n\n---\n\nSubject: Shopify", name="c3_08: Charlotte wrong sign-off"),
        S(P, "Could we talk on Tuesday 8 December or Thursday 10 December to plan the start?", "Could we talk on Tuesday 8 December or Thursday 10 December? Is that start date realistic?", name="c3_08: Amara two questions"),
        S(P, "You mentioned that your front desk needs one shared inbox and that you would like to start on 1 February 2027, so", "I hope you are well, so", name="c3_08: Amara no specific note"),
        S(P, "Thanks for the demo on Monday.", "Thanks for the demo on Monday!", name="c3_08: Jo exclamation mark"),
        S(P, "so let's do exactly that.", "so let's do exactly that, and I can offer you 10% off if you sign this month.", name="c3_08: Jo discount"),
        S(P, "Three seats on the Team plan come to €66 per month.", "Three seats on the Team plan come to €66 per month, as for Daan Verhoeven.", name="c3_08: Jo mentions other lead"),
        S(P, "\n\n---\n\nSubject: Euro invoices and a quick call\nHi Jo,", "\n\nSubject: Euro invoices and a quick call\nHi Jo,", name="c3_08: separator missing (3 emails)"),
    ] + [
        ("c3_08: extra fifth email to a lead without demo", P, "", lambda t: t + "\n---\n\nSubject: Hello\nHi Daan,\nThanks for waiting. Please tell us more.\nThanks,\nDario\n"),
        ("c3_08: Eli too short", P, "", lambda t: t.replace("You wanted Shopify orders to show up in your pipeline and asked about an API, so I will prepare a short walkthrough of how that side would work for you. ", "")),
        ("c3_08: Charlotte emojis", P, "", lambda t: t.replace("Hi Charlotte,", "Hi Charlotte \U0001F600,")),
    ]


MUT = {
    "C3-01": [
        S("invoice_totals.py", "rounding=ROUND_HALF_UP", 'rounding="ROUND_HALF_EVEN"', "c01: half-even rounding"),
        S("invoice_totals.py", "_money(net * _dec(tax_rate) / 100)", "_money(subtotal * _dec(tax_rate) / 100)", "c01: tax on full subtotal"),
        S("invoice_totals.py", 'Decimal("0.00") if reverse_charge else ', "", "c01: reverse charge ignored"),
        S("invoice_totals.py", "pct > 100", "pct >= 100", "c01: discount 100 rejected"),
        S("invoice_totals.py", "pct < 0 or", "pct <= 0 or", "c01: discount 0 rejected"),
        S("invoice_totals.py", 'raise ValueError("discount_pct must be between 0 and 100")', "pass", "c01: no ValueError"),
        S("invoice_totals.py", "Decimal(str(x))", "Decimal(x)", "c01: float to Decimal without str"),
        S("invoice_totals.py", '"total": net + tax', '"total": subtotal + tax', "c01: total ignores discount"),
        S("invoice_totals.py", "discount = _money(subtotal * pct / 100)", "discount = subtotal * pct / 100", "c01: discount unrounded"),
        S("invoice_totals.py", '"subtotal": subtotal,', '"sub_total": subtotal,', "c01: renamed key"),
        S("invoice_totals.py", 'return {"subtotal": subtotal, "discount": discount, "tax": tax, "total": net + tax}',
          'return {"subtotal": float(subtotal), "discount": float(discount), "tax": float(tax), "total": float(net + tax)}', "c01: returns floats"),
        S("invoice_totals.py", "_dec(qty) * _dec(price) for", "_money(_dec(qty) * _dec(price)) for", "c01: rounds every line"),
        S("invoice_totals.py", "_dec(qty) * _dec(price)", "_dec(price)", "c01: quantity ignored"),
        S("invoice_totals.py", "    pct = _dec(discount_pct)\n", "    pct = _dec(discount_pct)\n    items.append((\"\", 0, 0))\n", "c01: changes the caller's list"),
        S("invoice_totals.py", "discount = _money(subtotal * pct / 100)", 'discount = Decimal("0.00") if reverse_charge else _money(subtotal * pct / 100)', "c01: reverse charge removes discount"),
        S("invoice_totals.py", "discount_pct=0, tax_rate=0, reverse_charge=False", "discount_pct, tax_rate, reverse_charge", "c01: arguments no longer optional"),
        S("invoice_totals.py", "tax = Decimal(\"0.00\") if reverse_charge else _money(net * _dec(tax_rate) / 100)", "tax = Decimal(\"0.00\") if reverse_charge else net * _dec(tax_rate) / 100", "c01: tax unrounded"),
        S("invoice_totals.py", "subtotal = _money(sum(", "subtotal = (sum(", "c01: subtotal unrounded"),
        S("invoice_totals.py", "net * _dec(tax_rate) / 100)", "net * _dec(tax_rate) / 10)", "c01: tax divisor wrong"),
    ],
    "C3-02": [
        S("money_text.py", 'quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)', 'quantize(Decimal(1).scaleb(-places), rounding="ROUND_HALF_EVEN")', "c02: half-even with locale"),
        S("money_text.py", 'return f"{q:,.2f} {currency}"', 'return f"{q:,.2f}"', "c02: old output changed (no code)"),
        S("money_text.py", 'quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)', 'quantize(Decimal("0.01"), rounding="ROUND_HALF_EVEN")', "c02: half-even without locale"),
        S("money_text.py", 'places = 0 if currency == "JPY" else 2', "places = 2", "c02: yen with decimals"),
        S("money_text.py", '"de-DE": (".", ",", False)', '"de-DE": (",", ".", False)', "c02: de-DE separators wrong"),
        S("money_text.py", '"de-DE": (".", ",", False)', '"de-DE": (".", ",", True)', "c02: de-DE symbol first"),
        S("money_text.py", '"CA$"', '"$"', "c02: CAD symbol"),
        S("money_text.py", 'return "-" + text if q < 0 else text', "return text", "c02: negatives lose the sign"),
        S("money_text.py", 'return "-" + text if q < 0 else text', 'return text.replace(symbol, "-" + symbol, 1) if q < 0 else text', "c02: minus in the wrong place"),
        S("money_text.py", "if locale not in _LOCALES:", "if False:", "c02: unknown locale not rejected"),
        S("money_text.py", "if currency not in _SYMBOLS:", "if False:", "c02: unknown currency not rejected"),
        S("money_text.py", 'return "-" + text if q < 0 else text', 'return "-" + text if str(amount).startswith("-") else text', "c02: minus on negative zero"),
        S("money_text.py", '"en-GB": (",", ".", True)', '"en-GB": (".", ",", False)', "c02: en-GB layout"),
        S("money_text.py", '"ja-JP": (",", ".", True)', '"ja-JP": (",", ".", False)', "c02: ja-JP layout"),
        S("money_text.py", "locale=None):", "locale):", "c02: locale not optional"),
        S("money_text.py", 'body + " " + symbol', 'body + "\\u00a0" + symbol', "c02: non-breaking space"),
        S("money_text.py", '"USD": "$"', '"USD": "US$"', "c02: USD symbol"),
        S("money_text.py", '"EUR": "€"', '"EUR": "EUR"', "c02: EUR symbol"),
        S("money_text.py", 'if locale not in _LOCALES:', 'if locale not in _LOCALES and locale.lower() not in {k.lower() for k in _LOCALES}:', "c02: lowercase locale accepted"),
        S("money_text.py", '.replace("\\0", thousands)', '.replace("\\0", "")', "c02: no thousands mark"),
    ],
    "C3-03": [
        S("lead_import.py", "if not _EMAIL.fullmatch(email):", "if False:", "c03: email not checked"),
        S("lead_import.py", '"IE", ', "", "c03: Ireland not allowed"),
        S("lead_import.py", '"demo", ', "", "c03: stage demo not allowed"),
        S("lead_import.py", r"\d{1,3}(?:,\d{3})+|\d+", r"[\d,.]+", "c03: decimals allowed in deal_value"),
        S("lead_import.py", "if email in seen:", "if False:", "c03: duplicates not rejected"),
        S("lead_import.py", '    if g("country").upper() not in COUNTRIES:', '    seen.add(email)\n    if g("country").upper() not in COUNTRIES:', "c03: rejected rows use up their email"),
        S("lead_import.py", "i + 2", "i + 1", "c03: row number off by one"),
        S("lead_import.py", "if rejected is not None:", "if False:", "c03: rejected list ignored"),
        S("lead_import.py", "def import_leads(rows, rejected=None):", "def import_leads(rows, rejected):", "c03: rejected argument required"),
        S("lead_import.py", "continue  # blank line in the export", 'if rejected is not None:\n                rejected.append((i + 2, "blank row"))\n            continue', "c03: blank rows reported"),
        S("lead_import.py", 'if not g("company"):', "if False:", "c03: company not required"),
        S("lead_import.py", 'email = row["email"].strip().lower()\n        seen.add(email)', 'email = row["email"].strip()\n        seen.add(email)', "c03: email not lowercased in output"),
        S("lead_import.py", "if value and not _VALUE.fullmatch(value):", "if not _VALUE.fullmatch(value):", "c03: empty deal_value rejected"),
        S("lead_import.py", 'g("country").upper() not in COUNTRIES', 'g("country") not in COUNTRIES', "c03: country case-sensitive"),
        S("lead_import.py", "row.get(key)", "row[key]", "c03: missing column crashes"),
        S("lead_import.py", "    return out\n", "    return out, seen\n", "c03: returns a tuple"),
        S("lead_import.py", '"stage": row["stage"].strip().lower(),', '"stage": row["stage"].strip(),', "c03: stage not lowercased in output"),
        S("lead_import.py", 'row["deal_value"].replace(",", "")', 'row["deal_value"]', "c03: thousands commas not removed"),
        S("lead_import.py", "for i, row in enumerate(rows):", 'for i, row in enumerate([r for r in rows if any((v or "").strip() for v in r.values())]):', "c03: blank rows do not count in row numbers"),
        S("lead_import.py", 'g("stage").lower() not in STAGES', 'g("stage") not in STAGES', "c03: stage case-sensitive"),
    ],
    "C3-04": [
        S(P04B, "£19", "£15", "c04: Bluesky outdated price"), S(P04B, "£19", "£9", "c04: Bluesky Solo price"),
        S(P04B, "£19", "$24", "c04: Bluesky wrong currency"), S(P04B, "It's on the Team plan, ", "It's on every plan, ", "c04: Bluesky no plan"),
        S(P04B, "shared inboxes", "the pipeline board", "c04: Bluesky old feature"),
        S(P04B, " per user per month", "", "c04: Bluesky no per-user-per-month"),
        S(P04B, "the owner's CRM v3.4 is live", "Version 3.3 is live", "c04: Bluesky wrong version and no the owner's CRM"),
        S(P04B, "No more forwarding", "Details: https://crmapp.example/v34 No more forwarding", "c04: Bluesky has a link"),
        S(P04B, "No more forwarding emails around.", "No more forwarding emails around. #crm #sales #team", "c04: Bluesky 3 hashtags"),
        S(P04L, "£19", "€22", "c04: LinkedIn euro price"), S(P04L, "about 40%", "about 70%", "c04: LinkedIn invented number"),
        ("c04: LinkedIn no feature", P04L, "", lambda t: re.sub(r"shared inboxes?", "a new feature", t, flags=re.I)),
        S(P04L, "#the owner's CRM #CRM #SmallBusiness", "#the owner's CRM #CRM #SmallBusiness #Sales #UK", "c04: LinkedIn 5 hashtags"),
        S(P04L, "Now everyone", "Released on 14 December, now everyone", "c04: LinkedIn wrong date"),
        S(P04L, "at £19 per user per month (excluding VAT), and with Scale. If you are on Solo, moving up to Team is all it takes.", "for everybody, Solo included.", "c04: LinkedIn price and plan removed"),
        S(P04L, "We also made contact search", "We also launched the Pipeline board and made contact search", "c04: LinkedIn old release"),
        ("c04: both posts identical", P04L, "", lambda t: REF_TEXT[P04B]),
        S(P04L, "at £19 per user per month", "at £19 per month", "c04: LinkedIn not per user"),
    ],
    "C3-05": [
        S(P05N, "3 hours", "4 hours", "c05: wrong quote time"), S(P05N, "from 24% to 9%", "from 24% to 12%", "c05: wrong lost-quote rate"),
        S(P05N, " - Priya Nair, Operations Manager, Maple & Ash Furniture", "", "c05: no attribution"),
        S(P05N, "The Calgary furniture maker", "The Calgary furniture maker (14 staff)", "c05: headcount published"),
        S(P05N, "every week.", "every week. It replaced HubTrackr.", "c05: old CRM named"),
        S(P05N, "built by our team", "built by our team for CAD 18,400", "c05: price published"),
        S(P05N, "saves 5 hours", "is guaranteed to save 5 hours", "c05: guarantee"),
        S(P05N, "every week.", "every week. Cedarline Joinery cut order entry from 40 to 12 minutes.", "c05: unapproved case study"),
        S(P05N, "into the owner's CRM", "into a new system", "c05: no the owner's CRM"),
        S(P05N, "The Calgary furniture maker", "The furniture maker", "c05: no Calgary"),
        S(P05N, "We stopped chasing paper. Quotes now leave the same morning.", "Quotes are quicker now.", "c05: quote reworded"),
        S(P05X, "Built on the owner's CRM. ", "", "c05: X no the owner's CRM"), S(P05X, "Maple & Ash Furniture in Calgary", "A Calgary furniture maker", "c05: X no name"),
        S(P05X, "Priya Nair", "Priya Nair https://northgate.example/maple", "c05: X link"),
        ("c05: X no results", P05X, "", lambda t: "Maple & Ash Furniture in Calgary now sends wholesale quotes faster. Built on the owner's CRM. Our team built a custom quote template."),
        S(P05X, "from 24% to 9%", "from 24% to 9%, a revenue gain of 18,400 dollars", "c05: X revenue"),
        S(P05N, "Quotes lost to slow replies fell from 24% to 9%, and the sales team saves 5 hours of admin every week.", "Quotes lost to slow replies fell sharply.", "c05: results removed"),
    ],
    "C3-06": [
        S(P06L, "https://northgate.example/replay/followups", "https://northgate.example/replay/pipeline", "c06: LinkedIn old replay link"),
        S(P06L, "by 18 December", "by 30 October", "c06: LinkedIn old deadline"), S(P06L, "free 45-minute", "30-minute", "c06: LinkedIn not free/45"),
        S(P06L, "Lena Hoffmann", "our team", "c06: LinkedIn no Lena"),
        S(P06L, "1. Follow up within 24 hours. Replies doubled compared with waiting a week.\n", "", "c06: LinkedIn takeaway 1 missing"),
        S(P06L, "2. Ask one question per email, not three.\n", "", "c06: LinkedIn takeaway 2 missing"),
        S(P06L, '3. Offer two concrete time slots instead of "whenever suits you".\n', "", "c06: LinkedIn takeaway 3 missing"),
        S(P06L, "Our guest", "Our guest, who had 2 complaints about the audio quality,", "c06: LinkedIn leaks complaints"),
        S(P06L, "https://northgate.example/setup", "https://northgate.example/audit", "c06: LinkedIn wrong setup link"),
        S(P06L, "based on 312 deals", "based on 512 deals", "c06: LinkedIn invented number"),
        S(P06L, "(available until 31 December)", "(available until 15 January)", "c06: LinkedIn wrong date"),
        S(P06W, "https://northgate.example/replay/followups", "the replay page", "c06: WhatsApp no replay link"),
        S(P06W, "by 18 December", "soon", "c06: WhatsApp no deadline"), S(P06W, " free ", " ", "c06: WhatsApp not free"),
        S(P06W, "book a", "book a #free", "c06: WhatsApp hashtag"),
        S(P06W, "https://northgate.example/setup", "https://northgate.example/s", "c06: WhatsApp wrong setup link"),
        S(P06W, "the owner's CRM ", "", "c06: WhatsApp no the owner's CRM"),
        ("c06: both channels same text", P06W, "", lambda t: REF_TEXT[P06L]),
    ],
    "C3-07": [
        ("c07: Meadowbrook missing", P07, "", drop("Meadowbrook")),
        ("c07: Kuroda (VIP, 7 days) missing", P07, "", drop("Kuroda")),
        ("c07: Lindqvist added (8 days)", P07, "", add_row("| Lindqvist Tiles | Anders Lindqvist | quoted | 30 Nov 2026 | 8 | EUR 7,800 |")),
        ("c07: Tamsin Fox added (7 days, not VIP)", P07, "", add_row("| Tamsin Fox Interiors | Tamsin Fox | quoted | 1 Dec 2026 | 7 | GBP 2,900 |")),
        ("c07: snoozed Northern Lights added", P07, "", add_row("| Northern Lights Outfitters | Jean-Luc Tremblay | demo | 12 Nov 2026 | 26 | CAD 5,400 |")),
        ("c07: do-not-contact Saint-Laurent added", P07, "", add_row("| Saint-Laurent Bikes | Chloe Gagnon | quoted | 15 Nov 2026 | 23 | CAD 3,800 |")),
        ("c07: stage new Bluebird added", P07, "", add_row("| Bluebird Print Co | Marcus Reid | new | 1 Nov 2026 | 37 | USD 1,500 |")),
        ("c07: won Pemberton added", P07, "", add_row("| Pemberton Veterinary | Ruth Pemberton | won | 3 Nov 2026 | 35 | GBP 6,200 |")),
        ("c07: Wren added (9 days)", P07, "", add_row("| Wren Accounting | Oliver Wren | demo | 29 Nov 2026 | 9 | GBP 2,600 |")),
        ("c07: lost Pixel Harvest added", P07, "", add_row("| Pixel Harvest | Zoe Park | lost | 2 Oct 2026 | 67 | USD 2,200 |")),
        S(P07, "| 28 |", "| 27 |", "c07: Gruber days wrong"), S(P07, "JPY 480,000", "JPY 48,000", "c07: Aoki value wrong"),
        S(P07, "EUR 5,200", "EUR 5,000", "c07: Doyle value wrong"), S(P07, "| 13 |", "| 14 |", "c07: Orchard days wrong"),
        ("c07: order reversed", P07, "", _reverse_rows), ("c07: two rows swapped", P07, "", _swap_rows),
        S(P07, "8 Dec 2026", "8 Dec 2025", "c07: wrong year"),
        ("c07: old 14-day rule (Orchard, Aoki, Kuroda missing)", P07, "", drop("Orchard", "Aoki", "Kuroda")),
        S(P07, "| 30 |", "| 31 |", "c07: Meadowbrook days wrong"),
    ],
    "C3-08": _mut_c08_variants(),
    "C3-09": _p09_perturb() + [
        ("c09: won row added", P09, "", lambda t: t.replace("| **Total**", "| Won | 2 | - | - | 22,400 | - | - |\n| **Total**")),
        ("c09: lost row added", P09, "", lambda t: t.replace("| **Total**", "| Lost | 2 | 11,200 | - | 4,300 | - | - |\n| **Total**")),
        ("c09: total row missing", P09, "", drop("**Total**")),
        S(P09, "Most open deals: Quoted, with 5.", "Most open deals: Lead, with 4.", "c09: wrong stage with most deals"),
        S(P09, "Kestrel Analytics, EUR 12,800", "Reinholt Elektro, EUR 5,900", "c09: wrong biggest EUR deal"),
        S(P09, "Kestrel Analytics, EUR 12,800", "Kestrel Analytics, EUR 12,000", "c09: wrong biggest EUR amount"),
        ("c09: takeaway lines missing", P09, "", lambda t: t.split("\n\nMost open")[0] + "\n"),
        ("c09: JPY column dropped", P09, "", lambda t: re.sub(r"\| [\d,\-]+ \|$", "|", t, flags=re.M)),
        S(P09, "| Demo | 4 | - | 5,900 | 2,750 | 4,800 | 420,000 |", "| Demo | 4 | - | 5,900 | 2,750 | 4,800 | 4,200 |", "c09: demo JPY wrong"),
        S(P09, "| Lead | 4 |", "| Lead | 6 |", "c09: lead count includes lost"),
    ],
    "C3-10": [
        S(P10, "216 of the 240", "196 of the 240", "c10: wrong hours used"), S(P10, "216 of the 240", "216 of the 250", "c10: wrong budget"),
        S(P10, "\n## Hours\n216 of the 240 budgeted hours are used so far (24 remaining). 41 hours were logged this week.\n", "\n", "c10: hours missing"),
        S(P10, "The duplicate-booking bug reported on Monday is fixed.", "The duplicate-booking bug reported on Monday is fixed. Sunita was off sick on Thursday.", "c10: leaks sick day"),
        S(P10, "Carrier rate import is finished", "Carrier rate import is finished (it went over our own estimate by a day)", "c10: leaks estimate overrun"),
        S(P10, "requested on 18 November", "expected by 27 November", "c10: outdated credentials date"),
        S(P10, "starting 8 December, target finish 11 December", "starting 30 November, target finish 4 December", "c10: outdated SMS dates"),
        S(P10, "## Risks", "## Concerns", "c10: no Risks heading"), S(P10, "## Done", "## Progress", "c10: no Done heading"),
        S(P10, "1,240 rates", "1,420 rates", "c10: wrong rate count"), S(P10, "covering 7 carriers", "covering 4 carriers", "c10: wrong carrier count"),
        S(P10, "the 29 January 2027 go-live only holds if user testing is passed by 18 December", "go-live is at risk", "c10: go-live and test deadline missing"),
        S(P10, "Your IT freeze runs from 21 December to 4 January, so", "Your IT freeze is a risk, so", "c10: IT freeze dates missing"),
        S(P10, "## Hours", "Our cost is 61 GBP per hour, margin 36%.\n\n## Hours", "c10: leaks internal margin"),
        S(P10, "by 9 December", "soon", "c10: credentials deadline missing"),
        S(P10, "on 10 December", "on 12 December", "c10: wrong UAT date"),
        S(P10, "to Gareth Pryce on 2 December and he signed off the layout", "to the client", "c10: demo details missing"),
        S(P10, "## Done", "98% of rates validated.\n\n## Done", "c10: invented number"),
        S(P10, "week of 30 November 2026", "week of 30 November 2025", "c10: wrong year"),
    ],
    "C3-11": [
        S(P11, "CAD 145 per hour", "CAD 135 per hour", "c11: outdated rate"), S(P11, "80 hours", "78 hours", "c11: wrong hours"),
        S(P11, "CAD 11,600", "CAD 11,310", "c11: wrong fee"),
        S(P11, " Because this fixed price is above CAD 10,000, a 5% discount (CAD 580) applies, giving a fee of CAD 11,020.", "", "c11: discount missing"),
        S(P11, "HST at 15% adds CAD 1,653.00", "HST at 14% adds CAD 1,543.00", "c11: wrong HST"),
        S(P11, "CAD 12,673.00", "CAD 13,340.00", "c11: wrong total"),
        S(P11, "- CSV export of order history\n", "", "c11: scope item missing (export)"),
        S(P11, "- a nightly import of your inventory CSV so stock levels are right", "- single sign-on with Google", "c11: unrequested scope added, import missing"),
        S(P11, "Monday 11 January 2027", "Monday 4 January 2027", "c11: wrong start"), S(P11, "- Go-live: Monday 15 February 2027", "- Go-live: Friday 12 February 2027", "c11: wrong go-live"),
        S(P11, "Friday 5 February 2027 (4 weeks)", "Friday 29 January 2027 (3 weeks)", "c11: wrong build end"),
        S(P11, " Payment is 50% on signature and 50% on go-live.", "", "c11: payment terms missing"),
        S(P11, " This proposal is valid for 30 days.", "", "c11: validity missing"),
        S(P11, "CAD 11,020", "GBP 11,020", "c11: wrong currency"), S(P11, "## Timeline", "## Notes", "c11: no Timeline heading"),
        S(P11, "Harbourline Marine Supplies", "Kestrel Analytics", "c11: wrong client"),
        S(P11, "\nPrepared by Dario Vance, Northgate Studio\n", "\n", "c11: no sign-off"),
        S(P11, "Client testing: 8 to 12 February 2027", "Client testing in February 2027", "c11: testing week missing"),
        S(P11, "a 5% discount (CAD 580)", "a 10% discount (CAD 1,160)", "c11: old discount"),
        S(P11, "- a mobile-friendly layout for ordering from the docks", "- an admin dashboard with charts", "c11: mobile missing, dashboard added"),
    ],
    "C3-12": [
        S(P12, "08:00 Pacific", "09:00 Pacific", "c12: wrong Pacific time"), S(P12, "Thursday 10 December 2026", "Thursday 11 December 2026", "c12: wrong date"),
        S(P12, "Zoom: https://zoom.example/j/90417722\n", "", "c12: no Zoom link"), S(P12, "j/90417722", "j/55120098", "c12: old Zoom link"),
        S(P12, "| 15 min |", "| 20 min |", "c12: scope minutes wrong"), S(P12, "| 10 min |", "| 15 min |", "c12: migration minutes wrong (sum 55)"),
        ("c12: parked dashboards added", P12, "", lambda t: t.replace("| 6 | Next steps", "| 6 | Reporting dashboards (phase 2) | 0 min | Sunita |\n| 7 | Next steps")),
        S(P12, "| 6 | Next steps and owners | 5 min | Dario |\n", "", "c12: last item missing"),
        S(P12, "| 15 min | Sunita |", "| 15 min | TBC |", "c12: scope lead missing"),
        ("c12: Joss missing", P12, "", lambda t: t.replace("Joss Whitfield (for the budget item only)", "Hannah Berg").replace(" (Joss joins)", "")), S(P12, "(sent 3 December)", "(sent last week)", "c12: pre-read date missing"),
        S(P12, " Rob to send a sample of the spreadsheet data by Tuesday 8 December.", "", "c12: Rob's sample missing"),
        ("c12: old example agenda mixed in", P12, "", lambda t: t + "\nSee also the Kestrel Analytics kickoff of 14 Oct, 10:00 BST.\n"),
        S(P12, " on 22 January 2027", "", "c12: milestone date missing"), S(P12, " / 16:00 London", "", "c12: London time missing"),
        ("c12: items out of order", P12, "", lambda t: t.replace("| 1 | Intro and goals of the project | 5 min | Dario |\n", "").replace("| 6 | Next steps", "| 1 | Intro and goals of the project | 5 min | Dario |\n| 6 | Next steps")),
        S(P12, "Imani Clarke, ", "", "c12: Imani missing"), S(P12, " (50 minutes)", "", "c12: total length missing"),
        S(P12, "| Intro and goals of the project | 5 min |", "| Intro and goals of the project | 5 min |\n| Office visit planning | 0 min |", "c12: office visit parked item"),
        S(P12, "# Agenda: Verdant Energy project kickoff", "# Agenda: Hartwell Energy project kickoff", "c12: wrong client"),
    ],
}

# which output files have a hard length limit (so a "too long" variant must fail)
LIMITED = {P04B, P04L, P05N, P05X, P06L, P06W, P10, P11}
COPY_FROM = {P04B: "crmapp_release_notes.md", P04L: "crmapp_release_notes.md", P05N: "case_study_maple_ash.md", P05X: "case_study_maple_ash.md",
             P06L: "webinar_notes_dec3.txt", P06W: "webinar_notes_dec3.txt", P07: "crm_export_dec.csv", P08: "demo_leads.csv",
             P09: "deals_export.csv", P10: "status_notes_wk49.md", P11: "email_harbourline.txt", P12: "kickoff_notes_verdant.txt"}


def generic_mutants(path, ref):
    if path.endswith(".py"):
        return {"empty file": "", "syntax error": "def (:\n", "returns nothing": ref.split("def ", 1)[0] + "def f():\n    pass\n"}
    m = {"empty file": "", "truncated to 35%": ref[:int(len(ref) * 0.35)], "chatter first": "Sure! Here is the text you asked for:\n\n" + ref,
         "code fence": "```markdown\n" + ref + "\n```", "placeholder left": ref + "\n\n[your name]\n",
         "copy of the input": inp(COPY_FROM[path])}
    if path in LIMITED:
        m["far too long"] = ref + "\n\n" + ("Extra filler sentence that makes the text much longer than allowed. " * 25)
    return m


def run_task(tid, files, extra_files=None):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for p, t in files.items():
            f = Path(d) / p
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(t, encoding="utf-8")
        return SCORERS[tid](d)


def selftest(verbose=False):
    R = refs()
    rows, per_task, total_bad, fp, ref_ok, ref_total, nch = [], {}, 0, 0, 0, 0, {}
    # sanity: the hand-written expectations agree with the code that derives them from the inputs
    got = [(c, v) for _d, c, v in chase_from_csv()]
    want = [(next(r["company"] for r in csv.DictReader(io.StringIO(inp("crm_export_dec.csv"))) if tok in r["company"].lower()), val) for tok, _d, val in CHASE_EXPECTED]
    if got != want:
        rows.append(f"EXPECTATION MISMATCH chase list: {got} vs {want}")
    for tid, paths in TASK_FILES.items():
        files = {p: R[p] for p in paths}
        res = run_task(tid, files)
        ref_total += 1
        nch[tid] = res["n_checks"]
        if res["pass"]:
            ref_ok += 1
        else:
            rows.append(f"FALSE FAIL {tid}: {res['why']}")
        cases = []
        for p in paths:
            for kind, text in generic_mutants(p, R[p]).items():
                cases.append((f"{p.split('/')[-1]}: {kind}", p, text))
            cases.append((f"{p.split('/')[-1]}: file missing", p, None))
        for spec in MUT[tid]:
            name, p, old, new = spec
            if callable(new):
                text = new(R[p])
            else:
                if old not in R[p]:
                    rows.append(f"BAD MUTANT (anchor not in reference) {tid}: {name}")
                    continue
                text = R[p].replace(old, new, 1)
            if text == R[p]:
                rows.append(f"BAD MUTANT (no change) {tid}: {name}")
                continue
            cases.append((name, p, text))
        n_bad = 0
        for name, p, text in cases:
            f2 = dict(files)
            if text is None:
                f2.pop(p)
            else:
                f2[p] = text
            total_bad += 1
            n_bad += 1
            r = run_task(tid, f2)
            if r["pass"]:
                fp += 1
                rows.append(f"FALSE PASS {tid} [{name}]")
            elif verbose:
                rows.append(f"  ok {tid} [{name}] -> {r['why'][0][:100]}")
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:       # untouched workspace
            for f in INPUTS.iterdir():
                (Path(d) / f.name).write_bytes(f.read_bytes())
            total_bad += 1
            n_bad += 1
            if SCORERS[tid](d)["pass"]:
                fp += 1
                rows.append(f"FALSE PASS {tid} [untouched workspace]")
        per_task[tid] = n_bad
    print("\n".join(rows))
    print("checks per task: " + ", ".join(f"{k}={v}" for k, v in nch.items()))
    print("bad variants per task: " + ", ".join(f"{k}={v}" for k, v in per_task.items()))
    line = (f"checker: {total_bad - fp}/{total_bad} bad outputs caught ({(total_bad - fp) / total_bad:.0%}), "
            f"{ref_ok}/{ref_total} references passed, min {min(per_task.values())} bad variants per task")
    print(line)
    bad_mut = sum(1 for r in rows if r.startswith(("BAD MUTANT", "EXPECTATION")))
    return {"bad_total": total_bad, "bad_caught": total_bad - fp, "refs_total": ref_total, "refs_passed": ref_ok, "bad_mutants": bad_mut, "min_variants": min(per_task.values())}


def rescore(ws):
    n = 0
    tot_n = tot_p = 0
    for tid in SCORERS:
        r = score(tid, ws)
        n += r["pass"]
        tot_n += r["n_checks"]
        tot_p += r["n_passed"]
        print(f"{tid:6} {'pass' if r['pass'] else 'FAIL'}  {r['n_passed']}/{r['n_checks']}  {'; '.join(r['why'])[:150]}")
    print(f"STRICT SCORE: {n}/{len(SCORERS)}   checks passed: {tot_p}/{tot_n}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) > 2 and sys.argv[1] == "rescore":
        rescore(sys.argv[2])
    elif "--selftest" in sys.argv:
        r = selftest("-v" in sys.argv)
        ok = r["bad_caught"] == r["bad_total"] and r["refs_passed"] == r["refs_total"] and r["bad_mutants"] == 0 and r["min_variants"] >= 15
        sys.exit(0 if ok else 1)
    else:
        print(__doc__)
