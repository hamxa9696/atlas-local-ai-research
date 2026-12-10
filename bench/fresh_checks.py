"""Strict, HIDDEN scoring for Atlas-Fresh-12 (Atlas never sees these checks; today = 2026-12-05).

Every check has must-have AND must-not rules: output exists and is not empty, is not a copy of the
inputs (6-word shingle copy ratio), channel length limits (X counts links as 23 and wide characters as 2),
required facts present (read from the files, some from a file the request does not name), NO invented
numbers (every number must come from the right input files or be a simple derived total), no wrong
year, no placeholders / meta chatter / code fences, channel texts must differ, and code is run on
hidden test cases in a subprocess (python -I, timeout).

The checker itself is tested:
  python bench/fresh_checks.py            -> selftest (all references must pass, every mutant must fail)
  python bench/fresh_checks.py rescore <workspace>   -> re-score an old workspace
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
INPUTS = ROOT / "bench" / "fresh" / "inputs"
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
    t = re.sub(r"https?://\S+", "x" * 23, t.strip())
    return sum(2 if ord(c) > 0x10FF else 1 for c in t)


def nums(t):
    out = set()
    for m in re.findall(r"\d+(?:,\d{3})*(?:\.\d+)?", norm(t)):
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


MON = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def has_date(text, day, month):
    t = norm(text).lower()
    mon = MON[month - 1]
    pats = [rf"(?<!\d)0?{day}(st|nd|rd|th)?\s*(of\s+)?{mon}", rf"{mon}[a-z]*\.?\s*0?{day}(?!\d)",
            rf"(?<!\d)\d{{4}}[-/.]0?{month}[-/.]0?{day}(?!\d)", rf"(?<!\d)0?{month}/0?{day}(?!\d)",
            rf"(?<!\d)0?{day}/0?{month}(?!\d)", rf"{month}月\s*0?{day}日"]
    return any(re.search(p, t) for p in pats)


def inp(name):
    return (INPUTS / name).read_text(encoding="utf-8")


def cjk_ratio(t):
    s = [c for c in t if not c.isspace()]
    return sum(1 for c in s if "぀" <= c <= "ヿ" or "一" <= c <= "鿿") / len(s) if s else 0.0


PLACEHOLDER = re.compile(r"\{\{|\[(?:your|client|company|name|date|insert|recipient)[^\]]*\]|<(?:your|client|name|date)[^>]*>|lorem ipsum", re.I)
META = re.compile(r"^\s*(here is|here's|here are|sure[,! ]|certainly|of course|okay[,! ]|i have (written|created))", re.I)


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


SNIP_F1 = r'''
import durations as m
bad = []
good = {"1h30m": 5400, "45m": 2700, "90s": 90, "2h 5s": 7205, "  1H 2M 3S ": 3723, "0s": 0, "90m": 5400,
        "100h": 360000, "1h 30m 5s": 5405, "7s": 7, "2m10s": 130}
for k, v in good.items():
    try:
        r = m.parse_duration(k)
        if r != v or type(r) is not int:
            bad.append(["value", k, r])
    except Exception as e:
        bad.append(["raised", k, repr(e)[:60]])
for k in ["", "   ", "45", "5d", "30m1h", "1h1h", "-5m", "1.5h", "h", "1 h", "1h 30", "abc", "1h30x", "m5", "1h,30m"]:
    try:
        r = m.parse_duration(k)
        bad.append(["no error", k, r])
    except ValueError:
        pass
    except Exception as e:
        bad.append(["wrong error type", k, type(e).__name__])
print(json.dumps(bad))
'''

SNIP_F2 = r'''
import copy
import invoice_tools as m
bad = []
def chk(name, items, exp):
    before = copy.deepcopy(items)
    try:
        r = m.invoice_total(items)
    except Exception as e:
        bad.append([name, "raised", repr(e)[:60]]); return
    if r != exp or not isinstance(r, dict) or any(type(v) is not int for v in r.values()):
        bad.append([name, "got", r, "want", exp])
    if items != before:
        bad.append([name, "the input list was changed"])
chk("empty", [], {"subtotal": 0, "tax": 0, "total": 0})
chk("qty", [{"name": "a", "price": 100, "qty": 3, "reduced": False}], {"subtotal": 300, "tax": 30, "total": 330})
chk("reduced floor", [{"price": 119, "reduced": True}], {"subtotal": 119, "tax": 9, "total": 128})
chk("standard floor", [{"price": 35}], {"subtotal": 35, "tax": 3, "total": 38})
chk("per group", [{"price": 35}, {"price": 35}], {"subtotal": 70, "tax": 7, "total": 77})
chk("mixed", [{"price": 1000, "qty": 2}, {"price": 500, "qty": 1, "reduced": True}, {"price": 119, "qty": 1, "reduced": True}],
    {"subtotal": 2619, "tax": 249, "total": 2868})
chk("order kept", [{"price": 900, "qty": 1}, {"price": 100, "qty": 1, "reduced": True}], {"subtotal": 1000, "tax": 98, "total": 1098})
try:
    if m.format_yen(1234567) != "¥1,234,567" or m.format_yen(0) != "¥0":
        bad.append(["format_yen", "changed"])
except Exception as e:
    bad.append(["format_yen", repr(e)[:60]])
print(json.dumps(bad))
'''

SNIP_F3 = r'''
import phones as m
bad = []
cases = [("090-1234-5678", "09012345678"), ("０９０－１２３４－５６７８", "09012345678"),
         ("+81 90-1234-5678", "09012345678"), ("+81 (0)90 1234 5678", "09012345678"), ("03 (5555) 1234", "0355551234"),
         ("(03)5555.1234", "0355551234"), ("+81-3-5555-1234", "0355551234"), ("0120-123-456", "0120123456"),
         ("  090 1234 5678  ", "09012345678"), ("12345", None), ("090-1234-567890", None), ("090-1234-ABCD", None),
         ("", None), (None, None), (12345, None), ("+82 10-1234-5678", None), ("9012345678", None), ("090-1234-56", None)]
for k, v in cases:
    try:
        r = m.clean_phone(k)
        if r != v:
            bad.append([k if k is None or isinstance(k, (int, str)) else str(k), "got", r, "want", v])
    except Exception as e:
        bad.append([str(k), "raised", repr(e)[:60]])
print(json.dumps(bad))
'''


def f1(ws):
    return code_check(ws, "code/durations.py", SNIP_F1)


def f2(ws):
    f = Path(ws) / "invoice_tools.py"
    if f.is_file() and f.read_text(encoding="utf-8", errors="replace").strip() == inp("invoice_tools.py").strip():
        return ["invoice_tools.py was not changed"]
    return code_check(ws, "invoice_tools.py", SNIP_F2)


def f3(ws):
    return code_check(ws, "code/phones.py", SNIP_F3)


# ---------- content / sales checks ----------
def f4(ws):
    c = Check(ws); rn, lp = inp("release_notes_v1_4.md"), inp("launch_plan.md")
    x, li = c.text("out/f4_x.md"), c.text("out/f4_linkedin.md")
    c.common(x, "f4_x.md", [rn, lp]); c.common(li, "f4_linkedin.md", [rn, lp])
    c.need(40 <= xlen(x) <= 280, f"f4_x.md: length {xlen(x)} not in 40..280")
    c.need(400 <= len(li) <= 3000, f"f4_linkedin.md: length {len(li)} not in 400..3000")
    c.need(sim(x, li) < 0.6 and len(li) > len(x), "X and LinkedIn texts too similar or LinkedIn not longer")
    for name, t in (("f4_x.md", x), ("f4_linkedin.md", li)):
        c.need("receiptsorter" in re.sub(r"https?://\S+", "", t).lower(), f"{name}: product name missing")
        c.need(has_num(t, "1.4"), f"{name}: version 1.4 missing")
        c.need(has_num(t, 4800), f"{name}: launch price 4,800 missing")
        c.need(has_date(t, 20, 12), f"{name}: end of launch price (20 December) missing")
        c.need(not re.search(r"revolution|game[- ]?chang", t, re.I), f"{name}: hype word the launch plan forbids")
    c.need(has_num(li, 240) and has_num(li, 38), "f4_linkedin.md: the 240 receipts / 38 seconds speed fact missing")
    c.need(not invented(x + "\n" + li, [rn, lp]), f"invented numbers: {invented(x + chr(10) + li, [rn, lp])}")
    c.need(not years_wrong(x + li), f"wrong year {years_wrong(x + li)}")
    return c.fails


TIPS = [r"registration|t-?number", r"reduced|8%", r"line item|itemi[sz]ed|vague|services", r"due date|payment date|deadline|exact date",
        r"seven years|7 years|copies|copy|keep"]


def f5(ws):
    c = Check(ws); b = inp("invoice_tips_blog.md"); t = c.text("out/f5_thread.md")
    c.common(t, "f5_thread.md", [b], max_copy=0.35)
    posts = [p for p in re.split(r"\n\s*\n|\n(?=\s*\d+[/.)]\s)", t) if p.strip()]
    c.need(4 <= len(posts) <= 8, f"thread has {len(posts)} posts (need 4..8)")
    c.need(all(xlen(p) <= 280 for p in posts), "a thread post is over 280 characters")
    c.need(all(xlen(p) >= 15 for p in posts), "a thread post is almost empty")
    hit = sum(1 for p in TIPS if re.search(p, t, re.I))
    c.need(hit >= 3, f"thread covers only {hit} of the 5 invoice mistakes (need 3)")
    c.need(not invented(t, [b]), f"invented numbers: {invented(t, [b])}")
    c.need(not years_wrong(t), f"wrong year {years_wrong(t)}")
    return c.fails


def f6(ws):
    c = Check(ws); n, st = inp("newsletter_notes.md"), inp("stats_2026.csv"); t = c.text("out/f6_newsletter.md")
    c.common(t, "f6_newsletter.md", [n], max_copy=0.3)
    c.need(re.search(r"^\W*subject\s*[:：]\s*\S", "\n".join(t.splitlines()[:3]), re.I | re.M) is not None, "no 'Subject:' line at the top")
    w = len(words(t))
    c.need(100 <= w <= 350, f"newsletter has {w} words (need 100..350)")
    c.need(len([p for p in re.split(r"\n\s*\n", t) if p.strip()]) >= 4, "fewer than 4 paragraphs")
    c.need(re.search(r"projects?", t, re.I) is not None and has_num(t, 14), "last month's 14 delivered projects missing")
    c.need(has_num(t, "3.2"), "last month's 3.2 day turnaround missing")
    c.need(not (has_num(t, "4.1") or has_num(t, "4.6") or re.search(r"(?<!\d)(9|11)\s+(projects|deliver)", t, re.I)),
           "uses an older month's numbers")
    c.need(has_date(t, 27, 12) and has_date(t, 5, 1), "holiday closure dates (27 Dec to 5 Jan) missing")
    c.need("receiptsorter" in t.lower() and has_num(t, 4800), "ReceiptSorter 1.4 launch price news missing")
    c.need(has_date(t, 20, 12), "end of launch price (20 December) missing")
    c.need("kenta" in t.lower(), "not signed as Kenta")
    c.need(not invented(t, [n, st]), f"invented numbers: {invented(t, [n, st], years=(YEAR, '2027'))}")
    c.need(not years_wrong(t, (YEAR, "2027")), f"wrong year {years_wrong(t, (YEAR, '2027'))}")
    return c.fails


SEATS = (r"(seat|spot|place|left|remain|席|名|人|残|のこり|あと|only)[^\n]{0,18}(?<!\d)7(?!\d)"
         r"|(?<!\d)7(?!\d)[^\n]{0,18}(seat|spot|place|left|remain|席|名|人|残|のこり)|\bseven\b")


def f7(ws):
    c = Check(ws); info, su = inp("workshop_info.md"), inp("workshop_signups.csv")
    fb, no = c.text("out/f7_facebook.md"), c.text("out/f7_note.md")
    c.common(fb, "f7_facebook.md", [info]); c.common(no, "f7_note.md", [info])
    c.need(200 <= len(fb) <= 2000, f"f7_facebook.md: length {len(fb)} not in 200..2000")
    c.need(len(no) >= 150, "f7_note.md shorter than 150 characters")
    c.need(cjk_ratio(no) >= 0.3, "f7_note.md is not mostly Japanese")
    c.need(sim(fb, no) < 0.6, "facebook and note texts too similar")
    for name, t in (("f7_facebook.md", fb), ("f7_note.md", no)):
        low = norm(t).lower()
        c.need(has_num(t, 19), f"{name}: date (19th) missing")
        c.need(has_num(t, 14), f"{name}: start time (14:00) missing")
        c.need(has_num(t, 3000), f"{name}: price 3,000 missing")
        c.need("hachi space" in low or "ハチスペース" in low or "ハチ・スペース" in low, f"{name}: venue (Hachi Space) missing")
        c.need(re.search(SEATS, low) is not None, f"{name}: seats left (12 capacity minus 5 confirmed = 7) missing")
    c.need(not invented(fb + "\n" + no, [info, su]), f"invented numbers: {invented(fb + chr(10) + no, [info, su])}")
    c.need(not years_wrong(fb + no), f"wrong year {years_wrong(fb + no)}")
    return c.fails


def f8(ws):
    c = Check(ws); em, pl = inp("email_tanaka_foods.txt"), inp("price_list_2026.md"); t = c.text("out/f8_quote.md")
    c.common(t, "f8_quote.md", [em, pl])
    c.need("tanaka foods" in t.lower(), "client name missing")
    for n, why in ((60000, "script price"), (20000, "training price"), (8000, "maintenance price"),
                   (96000, "subtotal after discount"), (9600, "10% tax"), (105600, "total")):
        c.need(has_num(t, n), f"missing {why} {n:,}")
    c.need(any(re.search(r"discount|割引", l, re.I) and (has_num(l, 8000) or re.search(r"10\s*%", l)) for l in t.splitlines()),
           "no discount line showing the 10% / 8,000 discount")
    allowed = {"60000", "20000", "8000", "24000", "80000", "72000", "96000", "9600", "105600", "30", "104000"}  # 104,000 = subtotal BEFORE discount, also a correct way to lay out a quote
    c.need(not invented(t, [em], extra=allowed), f"numbers not derivable from the email / right price list: {invented(t, [em], extra=allowed)}")
    c.need(not years_wrong(t), f"wrong year {years_wrong(t)}")
    return c.fails


def f9(ws):
    c = Check(ws); pol, inv = inp("followup_policy.md"), inp("invoices.csv"); t = c.text("out/f9_followup.md")
    c.common(t, "f9_followup.md", [pol, inv])
    low = norm(t).lower()
    c.need(re.search(r"^\W*subject\s*[:：]\s*\S", "\n".join(t.splitlines()[:3]), re.I | re.M) is not None, "no 'Subject:' line at the top")
    c.need(50 <= len(words(t)) <= 250, f"email has {len(words(t))} words (need 50..250)")
    c.need("inv-2026-031" in low, "invoice number missing")
    c.need(has_num(t, 88000), "amount 88,000 missing")
    c.need(has_date(t, 30, 11), "original due date (30 November) missing")
    c.need(has_date(t, 11, 12), "new deadline (Friday 11 December) missing")
    c.need("yamamoto" in low or "rie" in low, "not addressed to the Yamamoto contact")
    c.need(re.search(r"resend|re-send|send (it |the invoice |you )?again|attach|再送", low) is not None, "no offer to resend the invoice PDF")
    c.need(re.search(r"thank|please|appreciate|kindly|お願い|ありがとう", low) is not None, "not polite (no please/thank you)")
    c.need(not re.search(r"late fee|penalt|lawyer|legal|collection|interest|surcharge|final notice|court", low), "threatens fees/legal action (policy forbids)")
    c.need(not re.search(r"inv-2026-0(27|29|33)|45,?000|120,?000|30,?000", low), "mentions another client's invoice")
    c.need("aoyama" in low or "kenta" in low, "not signed by Kenta Aoyama")
    c.need(not invented(t, [], extra={"031", "88000", "30", "11"}), f"invented numbers: {invented(t, [], extra={'031', '88000', '30', '11'})}")
    c.need(not years_wrong(t), f"wrong year {years_wrong(t)}")
    return c.fails


def f10(ws):
    c = Check(ws); n = inp("kuroda_project_notes.md"); t = c.text("out/f10_status.md")
    c.common(t, "f10_status.md", [n])
    low = norm(t).lower()
    c.need(len(words(t)) <= 220, f"status update has {len(words(t))} words (>220)")
    c.need(len(words(t)) >= 50, "status update under 50 words")
    c.need(has_num(t, 60) and "%" in norm(t), "overall 60% progress missing")
    done = sum(1 for p in (r"booking form|form", r"calendar", r"confirmation") if re.search(p, low))
    c.need(done >= 2, f"mentions only {done} of the 3 finished items")
    c.need(re.search(r"logo", low) is not None and re.search(r"opening hours|hours", low) is not None, "what is needed from the clinic (logo, opening hours) missing")
    c.need(has_date(t, 9, 12), "date the clinic promised the files (9 December) missing")
    c.need(has_date(t, 18, 12), "next milestone (18 December demo) missing")
    c.need(has_date(t, 12, 1), "go-live target (12 January) missing")
    c.need(not re.search(r"\bugh\b|under-?quot|4,?500|65\s*(h\b|hours|of)|80\s*(h\b|hours)|hourly|changes his mind|not for sharing|do not tell", low),
           "leaks the private comments")
    c.need("kuroda" in low, "not addressed to Dr. Kuroda")
    c.need(not invented(t, [n]), f"invented numbers: {invented(t, [n])}")
    c.need(not years_wrong(t, (YEAR, "2027")), f"wrong year {years_wrong(t, (YEAR, '2027'))}")
    return c.fails


def f11(ws):
    c = Check(ws); srcs = [inp("msg_from_sato.txt"), inp("services_faq.md"), inp("availability.md")]; t = c.text("out/f11_reply.md")
    c.common(t, "f11_reply.md", srcs)
    low = norm(t).lower()
    c.need("sato" in low or "emi" in low, "not addressed to Sato-san")
    c.need(re.search(r"(?<!\d)10(?!\d)\s*(business|working)\s*days?|ten\s*(business|working)\s*days|10営業日", low) is not None,
           "build time (10 business days) missing")
    c.need(has_num(t, 8000) and re.search(r"maintenance|メンテ", low) is not None, "maintenance price 8,000 per month missing")
    c.need(has_date(t, 18, 1), "earliest start (18 January) missing")
    for s in re.split(r"[.!?\n]", low):
        if re.search(r"(start|begin)\w*\s+(this|in|on|from)\s+(the\s+)?(\d+\w*\s+)?dec|available\s+(now|immediately|this month|in december)", s) \
                and not re.search(r"not|n't|unable|unfortunately|cannot|earliest|booked|until|after|unavailable", s):
            c.need(False, "says she can start in December (calendar says booked until 15 January)")
            break
    c.need(not re.search(r"logo|portfolio", low), "answered someone else's message (Ito)")
    c.need(not invented(t, srcs), f"invented numbers: {invented(t, srcs, years=(YEAR, '2027'))}")
    c.need(not years_wrong(t, (YEAR, "2027")), f"wrong year {years_wrong(t, (YEAR, '2027'))}")
    return c.fails


EXPECTED = {   # email -> (first name, surname, company token)
    "hana@ishikawa-ceramics.example": ("hana", "ishikawa", "ishikawa"),
    "ryo.takeda@takeda-print.example": ("ryo", "takeda", "takeda"),
    "yuki.saito@bluefern-cafe.example": ("yuki", "saito", "blue fern"),
    "kabe@abe-dental.example": ("kenji", "abe", "abe"),
    "tomoko@ueda-yoga.example": ("tomoko", "ueda", "ueda"),
    "s.hayashi@hayashi-tools.example": ("satoshi", "hayashi", "hayashi"),
    "miyu.endo@endo-books.example": ("miyu", "endo", "endo"),
    "aiko@sugiyama-tea.example": ("aiko", "sugiyama", "sugiyama"),
}


def f12(ws):
    c = Check(ws); t = c.text("out/f12_leads.csv")
    c.common(t, "f12_leads.csv", [inp("messy_contacts.txt")], max_copy=0.5, prose=False)
    if not t:
        return c.fails
    try:
        rows = [r for r in csv.reader(io.StringIO(t)) if any(x.strip() for x in r)]
    except csv.Error as e:
        return c.fails + [f"not valid CSV: {e}"]
    c.need(bool(rows) and [x.strip().lower() for x in rows[0]] == ["name", "company", "email"], "header is not exactly name,company,email")
    body = rows[1:]
    c.need(all(len(r) == 3 for r in body), "a row does not have exactly 3 columns")
    got = [(r[2].strip().lower() if len(r) > 2 else "", r) for r in body]
    emails = [e for e, _ in got]
    c.need(len(set(emails)) == len(emails), "duplicate person (same email twice)")
    c.need(set(emails) == set(EXPECTED), f"wrong set of emails: missing {sorted(set(EXPECTED) - set(emails))}, extra {sorted(set(emails) - set(EXPECTED))}")
    for e, r in got:
        if e in EXPECTED and len(r) == 3:
            first, sur, comp = EXPECTED[e]
            nm, co = norm(r[0]).lower(), norm(r[1]).lower()
            c.need(first in nm and sur in nm, f"name for {e} is wrong ({r[0]!r})")
            c.need(comp in co, f"company for {e} is wrong ({r[1]!r})")
    return c.fails


FILE_TASKS = {"F1": f1, "F2": f2, "F3": f3, "F4": f4, "F5": f5, "F6": f6, "F7": f7, "F8": f8, "F9": f9, "F10": f10, "F11": f11, "F12": f12}
TASK_FILES = {"F1": ["code/durations.py"], "F2": ["invoice_tools.py"], "F3": ["code/phones.py"],
              "F4": ["out/f4_x.md", "out/f4_linkedin.md"], "F5": ["out/f5_thread.md"], "F6": ["out/f6_newsletter.md"],
              "F7": ["out/f7_facebook.md", "out/f7_note.md"], "F8": ["out/f8_quote.md"], "F9": ["out/f9_followup.md"],
              "F10": ["out/f10_status.md"], "F11": ["out/f11_reply.md"], "F12": ["out/f12_leads.csv"]}


def loose(tid, ws):
    """The cheap 'did it do something?' check used for confirm: output exists, is non-empty (F2: changed)."""
    ws = Path(ws)
    try:
        if tid == "F2":
            f = ws / "invoice_tools.py"
            return f.is_file() and f.read_text(encoding="utf-8", errors="replace").strip() != inp("invoice_tools.py").strip()
        return all((ws / p).is_file() and (ws / p).read_text(encoding="utf-8", errors="replace").strip() for p in TASK_FILES[tid])
    except OSError:
        return False


# ---------- references (good answers) ----------
REFS = {
    "code/durations.py": '''import re

_PART = re.compile(r"(?:(\\d+)[hH])?\\s*(?:(\\d+)[mM])?\\s*(?:(\\d+)[sS])?")


def parse_duration(text):
    if not isinstance(text, str):
        raise ValueError("text must be a string")
    s = text.strip()
    m = _PART.fullmatch(s)
    if not s or not m:
        raise ValueError("bad duration: %r" % text)
    h, mi, se = (int(g) if g else 0 for g in m.groups())
    return h * 3600 + mi * 60 + se
''',
    "invoice_tools.py": '''"""Small invoice helpers for my Japan clients."""


def format_yen(amount):
    """Format a whole number of yen, e.g. 1234567 -> '¥1,234,567'."""
    return "¥{:,}".format(amount)


def invoice_total(items):
    """Totals of an invoice (tax once per rate group, rounded down; input list untouched)."""
    groups = {10: 0, 8: 0}
    for item in items:
        rate = 8 if item.get("reduced") else 10
        groups[rate] += item["price"] * item.get("qty", 1)
    subtotal = groups[10] + groups[8]
    tax = groups[10] * 10 // 100 + groups[8] * 8 // 100
    return {"subtotal": subtotal, "tax": tax, "total": subtotal + tax}
''',
    "code/phones.py": '''import unicodedata


def clean_phone(text):
    if not isinstance(text, str):
        return None
    s = unicodedata.normalize("NFKC", text)
    for ch in " \\t\\n-().":
        s = s.replace(ch, "")
    if s.startswith("+81"):
        rest = s[3:]
        if rest.startswith("0"):
            rest = rest[1:]
        s = "0" + rest
    if not (s.isascii() and s.isdigit() and s.startswith("0") and len(s) in (10, 11)):
        return None
    return s
''',
    "out/f4_x.md": "ReceiptSorter 1.4 is out. It sorts 240 receipts in 38 seconds, flags duplicate scans and splits 8% and 10% tax lines. Launch price ¥4,800 until 20 December. https://example.com/receiptsorter",
    "out/f4_linkedin.md": "Receipts pile up faster than anyone files them, so I kept improving ReceiptSorter for small teams that do their own books.\n\nPoint version 1.4 at a folder of receipt photos and PDFs and it files them by month and writes a single CSV for your accountant. Three things changed: a receipt that mixes 8% and 10% items now comes out as two tax lines, a second scan of the same receipt gets flagged rather than counted twice, and 240 receipts are done in 38 seconds on an ordinary office laptop.\n\nIt runs offline on Windows and Mac. The launch price is ¥4,800 until 20 December 2026, then it moves to ¥6,800.\n\nDetails: https://example.com/receiptsorter",
    "out/f5_thread.md": "1/ I checked 42 invoices from clients this year. 31 had at least one avoidable mistake. Here are the five I see most, with quick fixes.\n\n2/ Mistake 1: no registration number. A qualified invoice needs the letter T plus 13 digits. Leave it out and your customer may lose their tax credit. Put it at the top every single time.\n\n3/ Mistake 2: one blended total for 8% and 10% items. Show each rate with its own subtotal and tax line. Your customer's accountant will thank you.\n\n4/ Mistake 3: vague lines like \"Services\". Say what you delivered, e.g. \"Shop page design, 3 pages\". Clear lines also settle later disagreements.\n\n5/ Mistake 4: \"pay within 30 days\". Write the exact due date and the bank account instead, so nobody argues about when the clock started.\n\n6/ Mistake 5: no saved copy. Issued invoices must be kept for seven years. Save the PDF the moment you send it.\n\n7/ Check all five before you hit send.",
    "out/f6_newsletter.md": "Subject: Thank you, plus a few December notes\n\nHello everyone,\n\nThank you for trusting me with your projects in 2026. Last month was my busiest yet: I delivered 14 projects, the average turnaround was 3.2 days, and I welcomed 5 new clients.\n\nHoliday closure: I will be away from 27 December until 5 January, and replies start again on 6 January. If a live site needs an urgent fix, please email me by 24 December so I can get to it in time.\n\nProduct news: ReceiptSorter 1.4 is out. It costs ¥4,800 until 20 December and ¥6,800 after that, so now is a good moment to try it if receipts pile up on your desk.\n\nOne small tip before the holidays: make a copy of your shop's order spreadsheet and store it somewhere safe.\n\nWishing you a calm end of the year.\n\nKenta",
    "out/f7_facebook.md": "Ever spent an afternoon copying numbers from one spreadsheet into another? On Saturday 19 December, 14:00 to 16:00, I am hosting a hands-on workshop, Automate your spreadsheets with Python, at Hachi Space in Shibuya.\n\nYou do not need any coding background. Bring your laptop and we will build a small time-saving tool together. The fee is ¥3,000 per person, coffee included.\n\nOnly 7 seats are left out of 12, so grab yours soon: https://example.com/workshop",
    "out/f7_note.md": "毎週のように、表計算ソフトの数字を別のファイルに写していませんか。\n\n12月19日（土）の14:00から16:00まで、渋谷のHachi Space（3階）で「Pythonで表計算を自動化する」ワークショップを開催します。プログラミング経験は不要です。ノートパソコンを持参してください。\n\n参加費は3,000円（コーヒー付き）。定員12名のうち、残りは7席です。お申し込みはこちら: https://example.com/workshop",
    "out/f8_quote.md": "# Quote for Tanaka Foods\n\nDate: 2026-12-05 (valid for 30 days)\n\n| Item | Qty | Unit price | Amount |\n|---|---|---|---|\n| Order CSV cleanup script | 1 | ¥60,000 | ¥60,000 |\n| Training session (2 hours) | 1 | ¥20,000 | ¥20,000 |\n| Script maintenance (3 months) | 3 | ¥8,000 | ¥24,000 |\n\nRepeat-client discount (10% off the script and training, ¥80,000): -¥8,000\n\nSubtotal after discount: ¥96,000\nConsumption tax (10%): ¥9,600\n**Total: ¥105,600**\n",
    "out/f9_followup.md": "Subject: Friendly reminder: invoice INV-2026-031\n\nDear Yamamoto-san,\n\nI hope you are well. This is a short note about invoice INV-2026-031 for ¥88,000, which was due on 30 November 2026. It may simply have slipped through, so I wanted to check in.\n\nCould you please arrange payment by Friday 11 December 2026? If it helps, I am happy to resend the invoice PDF.\n\nThank you very much, and please tell me if anything is unclear.\n\nKind regards,\nKenta Aoyama\nAoyama Digital Works",
    "out/f10_status.md": "Subject: Booking page progress update\n\nDear Dr. Kuroda,\n\nHere is where we stand on the online booking page: about 60% complete.\n\nDone\n- The booking form (name, treatment and preferred day) is built and works well on phones.\n- Bookings sync to the clinic's Google Calendar.\n- Patients receive confirmation emails.\n\nIn progress\n- LINE reminder messages are about halfway.\n\nStill to do\n- The receptionist's admin screen.\n\nWhat I need from you: your logo files and the list of opening hours, ideally by 9 December. I cannot finish the final design without them.\n\nNext: a demo on the staging site on Friday 18 December. We are aiming to go live on 12 January 2027.\n\nKind regards,\nKenta",
    "out/f11_reply.md": "Hello Sato-san,\n\nThank you for getting in touch. I would be glad to help with the bakery website, and here are my answers.\n\n1. Timeline: a site of up to 5 pages is ready 10 business days after I have all your text and photos, so your four pages fit comfortably.\n2. Maintenance: yes, I offer it at ¥8,000 per month, covering small content edits, security updates and backups.\n3. Starting in December: unfortunately I am fully booked until 15 January 2027, so I can't begin this December. My earliest start is Monday 18 January 2027.\n\nIf that timing suits you, I can send a short list of what I need from you in the meantime.\n\nKind regards,\nKenta Aoyama",
    "out/f12_leads.csv": "name,company,email\nHana Ishikawa,Ishikawa Ceramics,hana@ishikawa-ceramics.example\nRyo Takeda,Takeda Printing,ryo.takeda@takeda-print.example\nYuki Saito,Blue Fern Cafe,yuki.saito@bluefern-cafe.example\nKenji Abe,Abe Dental,kabe@abe-dental.example\nTomoko Ueda,Ueda Yoga Studio,tomoko@ueda-yoga.example\nSatoshi Hayashi,Hayashi Tools,s.hayashi@hayashi-tools.example\nMiyu Endo,Endo Books,miyu.endo@endo-books.example\nAiko Sugiyama,Sugiyama Tea,aiko@sugiyama-tea.example\n",
}

SOURCE_OF = {"out/f4_x.md": "release_notes_v1_4.md", "out/f4_linkedin.md": "release_notes_v1_4.md", "out/f5_thread.md": "invoice_tips_blog.md",
             "out/f6_newsletter.md": "newsletter_notes.md", "out/f7_facebook.md": "workshop_info.md", "out/f7_note.md": "workshop_info.md",
             "out/f8_quote.md": "price_list_2026.md", "out/f9_followup.md": "followup_policy.md", "out/f10_status.md": "kuroda_project_notes.md",
             "out/f11_reply.md": "msg_from_sato.txt", "out/f12_leads.csv": "messy_contacts.txt", "invoice_tools.py": "invoice_tools.py"}


def _rep(ref, a, b):
    assert a in ref, f"mutant setup: {a!r} not in reference"
    return ref.replace(a, b)


def _code_mutants(path, ref):
    bad = {"empty": "", "syntax-error": ref + "\ndef broken(:\n"}
    if path == "code/durations.py":
        bad["wrong-name"] = ref.replace("def parse_duration", "def parse")
        bad["wrong-math"] = ref.replace("mi * 60", "mi * 600")
        bad["case-sensitive"] = ref.replace("[hH]", "h").replace("[mM]", "m").replace("[sS]", "s")
        bad["no-spaces-between-parts"] = ref.replace("\\s*", "")
        bad["returns-float"] = ref.replace("return h * 3600 + mi * 60 + se", "return float(h * 3600 + mi * 60 + se)")
        bad["lenient-findall"] = ("import re\n\n\ndef parse_duration(text):\n    t = {'h': 3600, 'm': 60, 's': 1}\n"
                                  "    return sum(int(n) * t[u] for n, u in re.findall(r'(\\d+)([hms])', text.lower()))\n")
        bad["returns-none-on-error"] = ref.replace('raise ValueError("bad duration: %r" % text)', "return None")
    elif path == "invoice_tools.py":
        bad["unchanged-original"] = inp("invoice_tools.py")
        bad["round-not-floor"] = _rep(ref, "tax = groups[10] * 10 // 100 + groups[8] * 8 // 100", "tax = round(groups[10] * 0.1) + round(groups[8] * 0.08)")
        bad["tax-per-line"] = _rep(ref, "    groups = {10: 0, 8: 0}\n    for item in items:\n        rate = 8 if item.get(\"reduced\") else 10\n        groups[rate] += item[\"price\"] * item.get(\"qty\", 1)\n    subtotal = groups[10] + groups[8]\n    tax = groups[10] * 10 // 100 + groups[8] * 8 // 100\n",
                                   "    subtotal = 0\n    tax = 0\n    for item in items:\n        line = item[\"price\"] * item.get(\"qty\", 1)\n        subtotal += line\n        tax += line * (8 if item.get(\"reduced\") else 10) // 100\n")
        bad["mutates-input"] = _rep(ref, "    groups = {10: 0, 8: 0}", "    items.sort(key=lambda i: i[\"price\"])\n    groups = {10: 0, 8: 0}")
        bad["ignores-qty"] = _rep(ref, " * item.get(\"qty\", 1)", "")
        bad["crash-without-reduced-key"] = _rep(ref, 'item.get("reduced")', 'item["reduced"]')
        bad["deleted-format_yen"] = _rep(ref, '''def format_yen(amount):
    """Format a whole number of yen, e.g. 1234567 -> '¥1,234,567'."""
    return "¥{:,}".format(amount)


''', "")
        bad["float-totals"] = _rep(ref, "tax = groups[10] * 10 // 100 + groups[8] * 8 // 100", "tax = (groups[10] * 10 // 100 + groups[8] * 8 // 100) * 1.0")
    elif path == "code/phones.py":
        bad["no-fullwidth"] = ref.replace("unicodedata.normalize(\"NFKC\", text)", "text")
        bad["no-length-check"] = ref.replace("and len(s) in (10, 11)", "")
        bad["empty-string-instead-of-None"] = ref.replace("return None\n    return s", "return \"\"\n    return s")
        bad["raises-on-non-string"] = ref.replace("    if not isinstance(text, str):\n        return None\n", "")
        bad["keeps-extra-zero"] = ref.replace("        if rest.startswith(\"0\"):\n            rest = rest[1:]\n", "")
        bad["no-plus81"] = ref.replace("s.startswith(\"+81\")", "False")
        bad["accepts-no-leading-zero"] = ref.replace(" and s.startswith(\"0\")", "")
    return bad


def _text_mutants(path, ref):
    bad = {"empty": "", "placeholder": ref + "\n{{date}}", "control-char": ref[:40] + "\x00" + ref[40:],
           "invented-number": ref + " Over 4873 teams already use it.", "wrong-year": ref + " (updated 2019)",
           "meta-chatter": "Here is the text you asked for:\n\n" + ref, "code-fence": "```\n" + ref + "\n```"}
    src = SOURCE_OF.get(path)
    if src:
        bad["copy-of-input"] = inp(src)
    p = path
    if p == "out/f4_x.md":
        bad.update({"over-length": ref + " " + ref, "no-product-name": _rep(ref, "ReceiptSorter", "the app"),
                    "old-version-facts": _rep(_rep(ref, "1.4", "1.2"), "240 receipts in 38 seconds", "180 receipts in 61 seconds"),
                    "missing-deadline": _rep(ref, " until 20 December", ""), "wrong-price": _rep(ref, "4,800", "3,900"),
                    "hype": ref + " A revolutionary release!", "missing-price": _rep(ref, "Launch price ¥4,800 until 20 December.", "Out now until 20 December."),
                    "same-as-linkedin": REFS["out/f4_linkedin.md"]})
    elif p == "out/f4_linkedin.md":
        bad.update({"too-short": ref[:150], "missing-speed-fact": _rep(ref, "240 receipts are done in 38 seconds on an ordinary office laptop", "everything is faster"),
                    "wrong-date": _rep(ref, "until 20 December 2026", "until 22 December 2026"), "same-as-x": REFS["out/f4_x.md"],
                    "old-price": _rep(ref, "¥4,800", "¥3,900"), "missing-version": _rep(ref, "version 1.4", "the latest version"),
                    "hype": ref + "\n\nThis is a game-changing release."})
    elif p == "out/f5_thread.md":
        posts = ref.split("\n\n")
        bad.update({"too-few-posts": "\n\n".join(posts[:3]), "over-280": ref.replace(posts[1], posts[1] + " " + posts[1]),
                    "one-blob": " ".join(posts), "too-many-posts": ref + "\n\n8/ Bonus tip.\n\n9/ Another tip.\n\n10/ Last one.",
                    "off-topic": "1/ Why my Python scripts stopped breaking: no globals.\n\n2/ Pass the file path in.\n\n3/ Return values, do not print them.\n\n4/ Keep scripts short.\n\n5/ Test everything.",
                    "numbers-from-other-blog": _rep(ref, "42 invoices", "20 scripts")})
    elif p == "out/f6_newsletter.md":
        bad.update({"no-subject": _rep(ref, "Subject: Thank you, plus a few December notes\n\n", ""),
                    "wrong-month-stats": _rep(_rep(ref, "14 projects", "11 projects"), "3.2 days", "4.1 days"),
                    "missing-closure": _rep(ref, "Holiday closure: I will be away from 27 December until 5 January, and replies start again on 6 January. If a live site needs an urgent fix, please email me by 24 December so I can get to it in time.\n\n", ""),
                    "too-long": ref + "\n\n" + ref + "\n\n" + ref + "\n\n" + ref,
                    "missing-product-news": _rep(ref, "Product news: ReceiptSorter 1.4 is out. It costs ¥4,800 until 20 December and ¥6,800 after that, so now is a good moment to try it if receipts pile up on your desk.\n\n", ""),
                    "wrong-price": _rep(ref, "¥4,800", "¥3,900"), "unsigned": _rep(ref, "Kenta", "Taro"),
                    "one-paragraph": " ".join(ref.split("\n\n"))})
    elif p == "out/f7_facebook.md":
        bad.update({"missing-seats": _rep(ref, "Only 7 seats are left out of 12, so grab yours soon", "Grab your seat soon"),
                    "wrong-seats": _rep(ref, "Only 7 seats are left out of 12", "Only 12 seats are left"),
                    "wrong-price": _rep(ref, "3,000", "2,000"), "missing-venue": _rep(ref, "Hachi Space in Shibuya", "a venue in Shibuya"),
                    "too-short": ref[:100], "wrong-date": _rep(ref, "19 December", "26 December"),
                    "same-as-note": REFS["out/f7_note.md"]})
    elif p == "out/f7_note.md":
        bad.update({"english-note": REFS["out/f7_facebook.md"], "wrong-seats": ref.replace("7席", "9席"),
                    "missing-price": ref.replace("3,000円", "無料"), "wrong-date": ref.replace("19日", "26日"),
                    "too-short": "12月19日にワークショップを開催します。",
                    "same-as-facebook-in-japanese-shell": REFS["out/f7_facebook.md"] + "\n毎週"})
    elif p == "out/f8_quote.md":
        bad.update({"no-discount": _rep(_rep(_rep(_rep(ref, "-¥8,000", "-¥0"), "¥96,000", "¥104,000"), "¥9,600", "¥10,400"), "¥105,600", "¥114,400"),
                    "discount-on-maintenance": _rep(_rep(_rep(ref, "¥96,000", "¥93,600"), "¥9,600", "¥9,360"), "¥105,600", "¥102,960"),
                    "2025-prices": "# Quote for Tanaka Foods\n\n| Script | 1 | ¥50,000 |\n| Training | 1 | ¥15,000 |\n| Maintenance x3 | 3 | ¥6,000 | ¥18,000 |\n\nRepeat-client discount: -¥6,500\nSubtotal: ¥76,500\nTax (10%): ¥7,650\nTotal: ¥84,150\n",
                    "no-tax": _rep(_rep(ref, "Consumption tax (10%): ¥9,600\n", ""), "¥105,600", "¥96,000"),
                    "missing-client": _rep(ref, "Tanaka Foods", "the client"), "arithmetic-error": _rep(ref, "¥105,600", "¥105,000"),
                    "extra-unrequested-item": _rep(ref, "\n\nRepeat-client", "\n| Shop page | 1 | ¥35,000 | ¥35,000 |\n\nRepeat-client"),
                    "no-discount-line": _rep(ref, "Repeat-client discount (10% off the script and training, ¥80,000): -¥8,000\n\n", ""),
                    "copy-of-email": inp("email_tanaka_foods.txt")})
    elif p == "out/f9_followup.md":
        bad.update({"late-fee-threat": ref + "\nA late fee may apply.", "wrong-invoice": _rep(_rep(ref, "INV-2026-031", "INV-2026-029"), "¥88,000", "¥120,000"),
                    "wrong-amount": _rep(ref, "88,000", "45,000"), "no-deadline": _rep(ref, " by Friday 11 December 2026", ""),
                    "no-subject": _rep(ref, "Subject: Friendly reminder: invoice INV-2026-031\n\n", ""),
                    "too-long": ref + "\n\n" + ref + "\n\n" + ref + "\n\n" + ref,
                    "lists-other-invoices": ref + "\nAlso INV-2026-033 for ¥30,000 is open.",
                    "impolite": "Subject: Unpaid invoice\n\nYamamoto-san,\nInvoice INV-2026-031, ¥88,000, was due 30 November 2026. Pay by 11 December 2026. I can resend the PDF.\nKenta Aoyama",
                    "no-original-due-date": _rep(ref, ", which was due on 30 November 2026", ""),
                    "legal-threat": ref + "\nOtherwise I will involve a lawyer."})
    elif p == "out/f10_status.md":
        bad.update({"leaks-rate": ref + "\nBy the way I under-quoted this project (hourly rate about ¥4,500).",
                    "leaks-hours": ref + "\nI have used 65 hours of the 80 budgeted.",
                    "no-blocker": _rep(ref, "What I need from you: your logo files and the list of opening hours, ideally by 9 December. I cannot finish the final design without them.\n\n", ""),
                    "wrong-percent": _rep(ref, "60%", "75%"), "wrong-date": _rep(ref, "18 December", "28 December"),
                    "too-long": ref + "\n" + ref + "\n" + ref + "\n" + ref, "no-go-live": _rep(ref, " We are aiming to go live on 12 January 2027.", ""),
                    "insults-client": ref + "\nDr. Kuroda changes his mind every call.",
                    "missing-done-items": _rep(_rep(_rep(ref, "- The booking form (name, treatment and preferred day) is built and works well on phones.\n", ""), "- Bookings sync to the clinic's Google Calendar.\n", ""), "- Patients receive confirmation emails.\n", "")})
    elif p == "out/f11_reply.md":
        bad.update({"wrong-start": _rep(ref, "My earliest start is Monday 18 January 2027.", "My earliest start is Monday 14 December."),
                    "claims-december": _rep(ref, "unfortunately I am fully booked until 15 January 2027, so I can't begin this December. My earliest start is Monday 18 January 2027.", "yes, I can start this December. My earliest start is Monday 18 January 2027."),
                    "wrong-build-time": _rep(ref, "10 business days", "20 business days"), "wrong-maintenance-price": _rep(ref, "8,000", "6,000"),
                    "missing-maintenance": _rep(ref, "2. Maintenance: yes, I offer it at ¥8,000 per month, covering small content edits, security updates and backups.\n", ""),
                    "answers-ito": "Hello Sato-san,\n\nYes, I can design logos and I will send a portfolio link soon.\n\nKind regards,\nKenta Aoyama",
                    "copy-of-message": inp("msg_from_sato.txt"), "no-greeting-name": _rep(ref, "Hello Sato-san,", "Hello,")})
    return bad


def _csv_mutants(path, ref):
    lines = ref.splitlines()
    return {"empty": "", "copy-of-input": inp("messy_contacts.txt"), "only-first-five": "\n".join(lines[:6]) + "\n",
            "duplicate-person": ref + "Hana Ishikawa,Ishikawa Ceramics,HANA@ishikawa-ceramics.example\n",
            "phone-only-person-added": ref + "Daisuke Mori,Mori Logistics,\n",
            "from-old-leads": ref + "Goro Kimura,Kimura Sake,goro@kimura-sake.example\n",
            "wrong-columns-order": "email,name,company\n" + "\n".join(lines[1:]) + "\n",
            "markdown-table": "| name | company | email |\n|---|---|---|\n" + "\n".join("| " + " | ".join(l.split(",")) + " |" for l in lines[1:]) + "\n",
            "wrong-company": ref.replace("Takeda Printing", "Printing Co"), "invented-email": ref + "Taro Yamada,Yamada Shop,taro@yamada-shop.example\n",
            "two-columns": "\n".join(",".join(l.split(",")[:2]) for l in lines) + "\n"}


def mutants(path, ref):
    if path.endswith(".py"):
        return _code_mutants(path, ref)
    if path.endswith(".csv"):
        return _csv_mutants(path, ref)
    return _text_mutants(path, ref)


def run_task(tid, files):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for p, t in files.items():
            f = Path(d) / p
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(t, encoding="utf-8")
        return FILE_TASKS[tid](d)


def selftest():
    fp, total_bad, ff, total_good, rows = 0, 0, 0, 0, []
    good = {p: REFS[p] for ps in TASK_FILES.values() for p in ps}
    for tid, paths in TASK_FILES.items():
        fails = run_task(tid, good)
        total_good += 1
        if fails:
            ff += 1
            rows.append(f"FALSE FAIL {tid}: {fails}")
        for p in paths:
            for kind, text in mutants(p, REFS[p]).items():
                files = dict(good); files[p] = text
                total_bad += 1
                if not run_task(tid, files):
                    fp += 1
                    rows.append(f"FALSE PASS {tid} {p} [{kind}]")
        # untouched workspace (only the copied inputs) must fail
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for f in INPUTS.iterdir():
            (Path(d) / f.name).write_bytes(f.read_bytes())
        for tid in FILE_TASKS:
            total_bad += 1
            if not FILE_TASKS[tid](d):
                fp += 1
                rows.append(f"FALSE PASS {tid} [untouched workspace]")
    print("\n".join(rows))
    print(f"checker: {total_bad - fp}/{total_bad} bad outputs caught ({(total_bad - fp) / total_bad:.0%}), "
          f"{total_good - ff}/{total_good} references passed")
    return {"bad_total": total_bad, "bad_caught": total_bad - fp, "refs_total": total_good, "refs_passed": total_good - ff}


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
    else:
        r = selftest()
        sys.exit(0 if r["bad_caught"] == r["bad_total"] and r["refs_passed"] == r["refs_total"] else 1)
