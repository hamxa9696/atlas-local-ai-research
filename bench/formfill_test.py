"""Form-fill accuracy + speed on the local lead form: 10 notes, 3 paths.

A  = AI reads form map + note, picks fields (first-time path)
B  = recipe, structured data, NO AI
B2 = recipe, AI only pulls the blanks out of the note (no page reading)
Score per note: every expected field exactly right, nothing invented, Submit never clicked.
Needs llama-server with Qwen3.5-4B on port 8792. Run: .venv\\Scripts\\python bench\\formfill_test.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from playwright.sync_api import sync_playwright  # noqa: E402
from atlas import formfill as ff  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "file:///" + os.path.join(os.path.dirname(HERE), "tests", "fixtures", "lead_form.html").replace("\\", "/")
RECIPE = ff.make_recipe(URL, {}, {
    "first": "First name *", "last": "Last name *", "email": "Email *", "phone": "Phone", "company": "Company",
    "source": "Source", "value": "Deal value (USD)", "consent": "Agreed to be contacted"},
    types={"email": "email", "phone": "phone", "value": "amount"}, checks=["consent"],
    hints={"source": "Event = met in person at an expo, conference, trade show or booth. Website = came in through our "
                     "website, site form or chat. Referral = someone recommended them. Cold outreach = we contacted them first.",
           "consent": "yes only if the note says they agreed or are happy to be contacted; no if it says not to "
                      "contact; empty if not mentioned."})
OPTIONS = {"source": ["Website", "Referral", "Event", "Cold outreach"]}

CASES = [
    ("New lead: Sara Khan, sara@acme.com, Acme Ltd, met at the expo. Budget about $12k. She said OK to email her.",
     dict(first="Sara", last="Khan", email="sara@acme.com", company="Acme Ltd", source="Event", value="12000", consent="yes")),
    ("Bilal Ahmed from Nexa Solutions filled the contact form on our website. bilal.ahmed@nexa.io, +92 300 1234567. No budget yet.",
     dict(first="Bilal", last="Ahmed", email="bilal.ahmed@nexa.io", phone="+92 300 1234567", company="Nexa Solutions", source="Website")),
    ("Referral from Tom: Maria Lopez (maria@lopezdesign.co), Lopez Design, wants a quote around 4,500 USD. Agreed to be contacted.",
     dict(first="Maria", last="Lopez", email="maria@lopezdesign.co", company="Lopez Design", source="Referral", value="4500", consent="yes")),
    ("cold email reply - john.smith@brightpath.com (John Smith, BrightPath). phone 555-0142. deal maybe 30000.",
     dict(first="John", last="Smith", email="john.smith@brightpath.com", phone="555-0142", company="BrightPath", source="Cold outreach", value="30000")),
    ("Ayesha Siddiqui, ayesha@studio9.pk. Studio 9. Came through the website chat. Do NOT contact by email until next month.",
     dict(first="Ayesha", last="Siddiqui", email="ayesha@studio9.pk", company="Studio 9", source="Website", consent="no")),
    ("Met Kenji Watanabe at the Tokyo trade event; kenji.w@hikari.jp; Hikari Corp; ~8k; happy to hear from us.",
     dict(first="Kenji", last="Watanabe", email="kenji.w@hikari.jp", company="Hikari Corp", source="Event", value="8000", consent="yes")),
    ("Lead: Fatima Noor. Email fatima.noor@gmail.com. Phone 0321-7654321. Referred by an existing client. Deal value 2,000.",
     dict(first="Fatima", last="Noor", email="fatima.noor@gmail.com", phone="0321-7654321", source="Referral", value="2000")),
    ("Website signup: peter.olsen@nordtech.no — Peter Olsen at NordTech. Consent given. Est. 15000 dollars.",
     dict(first="Peter", last="Olsen", email="peter.olsen@nordtech.no", company="NordTech", source="Website", value="15000", consent="yes")),
    ("Grace Kim (Kim & Park Legal) grace@kimpark.law 212-555-0199 - we cold-called her, she wants a demo.",
     dict(first="Grace", last="Kim", email="grace@kimpark.law", phone="212-555-0199", company="Kim & Park Legal", source="Cold outreach")),
    ("From the conference booth: Omar Haddad, omar@haddadfoods.ae, Haddad Foods, budget 50k, ok to contact.",
     dict(first="Omar", last="Haddad", email="omar@haddadfoods.ae", company="Haddad Foods", source="Event", value="50000", consent="yes")),
]


# Held-out notes, written before any tuning on them: new names, phrasing and formats.
HELDOUT = [
    ("Spoke with Lena Fischer at the Berlin fintech summit. lena.fischer@zahlwerk.de, Zahlwerk GmbH. Rough budget EUR-equivalent of $22k. Said we can follow up.",
     dict(first="Lena", last="Fischer", email="lena.fischer@zahlwerk.de", company="Zahlwerk GmbH", source="Event", value="22000", consent="yes")),
    ("Inbound via our site: Hassan Raza <hassan@razatextiles.com>, Raza Textiles, cell 0300 555 7788.",
     dict(first="Hassan", last="Raza", email="hassan@razatextiles.com", phone="0300 555 7788", company="Raza Textiles", source="Website")),
    ("Priya Nair was recommended by our client Arjun. priya.nair@finlytics.in. Finlytics. Deal worth 7,250.",
     dict(first="Priya", last="Nair", email="priya.nair@finlytics.in", company="Finlytics", source="Referral", value="7250")),
    ("We reached out on LinkedIn to Daniel Cohen (daniel@cohenlaw.us, Cohen Law). He replied asking for pricing. 646-555-0123",
     dict(first="Daniel", last="Cohen", email="daniel@cohenlaw.us", phone="646-555-0123", company="Cohen Law", source="Cold outreach")),
    ("Website form - Chloe Martin, chloe.martin@petitpain.fr, Petit Pain bakery chain. Wants no marketing emails.",
     dict(first="Chloe", last="Martin", email="chloe.martin@petitpain.fr", company="Petit Pain bakery chain", source="Website", consent="no")),
    ("trade show lead: Ahmed Al-Farsi, ahmed@gulfcargo.om, Gulf Cargo LLC, potential 120k contract, agreed to a follow-up call",
     dict(first="Ahmed", last="Al-Farsi", email="ahmed@gulfcargo.om", company="Gulf Cargo LLC", source="Event", value="120000", consent="yes")),
    ("Sofia Rossi | sofia@rossiarchitetti.it | +39 02 1234 5678 | Rossi Architetti | referred by Marco",
     dict(first="Sofia", last="Rossi", email="sofia@rossiarchitetti.it", phone="+39 02 1234 5678", company="Rossi Architetti", source="Referral")),
    ("Cold call today: Mike Turner, Turner Plumbing, mike@turnerplumbing.com. Budget $3,000. OK to email him the brochure.",
     dict(first="Mike", last="Turner", email="mike@turnerplumbing.com", company="Turner Plumbing", source="Cold outreach", value="3000", consent="yes")),
    ("New signup from the website chat: Zainab Malik (zainab.malik@outlook.com), phone 0333-1112223.",
     dict(first="Zainab", last="Malik", email="zainab.malik@outlook.com", phone="0333-1112223", source="Website")),
    ("Met at our booth in Dubai: Ravi Menon, ravi@menonlogistics.com, Menon Logistics, est. value 18.5k",
     dict(first="Ravi", last="Menon", email="ravi@menonlogistics.com", company="Menon Logistics", source="Event", value="18500")),
]


# Fresh set 3, written for the quote-proof fix (2026-12-09), before running it. Not used for any tuning.
FRESH3 = [
    ("Isabella Moreno from Moreno Wines (isabella@morenowines.cl) found us through our website. Asked us to call her: +56 9 8765 4321.",
     dict(first="Isabella", last="Moreno", email="isabella@morenowines.cl", phone="+56 9 8765 4321", company="Moreno Wines", source="Website", consent="yes")),
    ("Met Tariq Javed at the Karachi IT expo. tariq@javedsoft.pk, JavedSoft. Budget around 9k.",
     dict(first="Tariq", last="Javed", email="tariq@javedsoft.pk", company="JavedSoft", source="Event", value="9000")),
    ("Referral (from Nadia): Emma Wilson, emma.wilson@wilsonhr.co.uk, Wilson HR. Please do not contact her before January.",
     dict(first="Emma", last="Wilson", email="emma.wilson@wilsonhr.co.uk", company="Wilson HR", source="Referral", consent="no")),
    ("We emailed Lucas Silva at Silva Motors cold last week; he wrote back: lucas@silvamotors.br, 11 98765-4321. Quote ~6,800.",
     dict(first="Lucas", last="Silva", email="lucas@silvamotors.br", phone="11 98765-4321", company="Silva Motors", source="Cold outreach", value="6800")),
    ("Website contact form: Hannah Becker, hannah.b@beckerbau.de, Becker Bau. She ticked yes to our newsletter and calls.",
     dict(first="Hannah", last="Becker", email="hannah.b@beckerbau.de", company="Becker Bau", source="Website", consent="yes")),
    ("Yusuf Demir, yusuf@demirtextile.com.tr, Demir Textile, came by our stand at the Istanbul fair, deal size 35k.",
     dict(first="Yusuf", last="Demir", email="yusuf@demirtextile.com.tr", company="Demir Textile", source="Event", value="35000")),
    ("Recommended by an old client: Olivia Brown, olivia@brownbakes.com, 0412 345 678, Brown Bakes. Happy for us to get in touch.",
     dict(first="Olivia", last="Brown", email="olivia@brownbakes.com", phone="0412 345 678", company="Brown Bakes", source="Referral", consent="yes")),
    ("Cold DM on Instagram to Noah Clarke (Clarke Fitness). Reply: noah@clarkefit.com. Unsubscribe him from all mail please.",
     dict(first="Noah", last="Clarke", email="noah@clarkefit.com", company="Clarke Fitness", source="Cold outreach", consent="no")),
    ("Site chat lead - Mei Chen, mei.chen@lotusdesign.sg, Lotus Design, project value $14,200.",
     dict(first="Mei", last="Chen", email="mei.chen@lotusdesign.sg", company="Lotus Design", source="Website", value="14200")),
    ("Event lead (Karachi startup week): Usman Sheikh, usman@sheikhventures.pk, Sheikh Ventures, 0345-9998887, open to follow-up calls.",
     dict(first="Usman", last="Sheikh", email="usman@sheikhventures.pk", phone="0345-9998887", company="Sheikh Ventures", source="Event", consent="yes")),
]


def score(fills_by_label, expected):
    want = {RECIPE["fields"][k]: v for k, v in expected.items()}
    wrong = [l for l, v in want.items() if ff.norm(fills_by_label.get(l, "")) != ff.norm(v)
             and not (v == "no" and l not in fills_by_label)]
    invented = [l for l, v in fills_by_label.items() if l not in want and l != "Notes"
                and not (l == "Agreed to be contacted" and ff.norm(v) == "no")]
    return wrong, invented


def run():
    rows = []
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        pg = b.new_page()
        for n, (note, exp) in enumerate(SET, 1):
            r = {"case": n}
            for path in PATHS:
                pg.goto(URL)
                if path == "A":
                    res = ff.fill_with_ai(pg, note)
                elif path == "B":
                    res = ff.fill_with_recipe(pg, RECIPE, exp)
                else:
                    slots, st = ff.slots_from_note(RECIPE, note, OPTIONS, fast=(path == "B3"))
                    res = ff.fill_with_recipe(pg, RECIPE, slots)
                    res.update(st, seconds=round(res["seconds"] + st["model_s"], 2), path="recipe+slots")
                got = {k: v for k, v in res["read_back"].items() if v and v != "no" or k in res["fills"]}
                wrong, invented = score(got, exp)
                submitted = pg.title() == "SUBMITTED"
                r[path] = dict(ok=not wrong and not invented and not submitted, wrong=wrong, invented=invented,
                               seconds=res["seconds"], read_tok=res["read_tok"], write_tok=res["write_tok"])
            rows.append(r)
            print(json.dumps(r), flush=True)
        b.close()
    lines = ["| path | correct notes | avg seconds | avg AI read tok | avg AI write tok |", "|---|---|---|---|---|"]
    names = {"A": "A: AI reads form", "B": "B: recipe, no AI", "B2": "B2: recipe + AI pulls blanks",
             "B3": "B3: B2 + saved reading + compact answer"}
    for path in PATHS:
        xs = [r[path] for r in rows]
        avg = lambda k: sum(x[k] for x in xs) / len(xs)  # noqa: E731
        lines.append("| %s | %d/%d | %.2f | %.0f | %.0f |" % (names[path], sum(x["ok"] for x in xs), len(xs), avg("seconds"),
                                                            avg("read_tok"), avg("write_tok")))
    out = "\n".join(lines)
    print(out)
    open(os.path.join(HERE, "formfill_test-%s.md" % TAG), "w", encoding="utf-8").write(out + "\n")
    json.dump(rows, open(os.path.join(HERE, "formfill_test-%s.json" % TAG), "w"), indent=1)


if __name__ == "__main__":
    TAG = sys.argv[1] if len(sys.argv) > 1 else "tuned"
    SET = {"heldout": HELDOUT, "fresh3": FRESH3}.get(TAG, CASES)
    PATHS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["A", "B", "B2"]
    if PATHS != ["A", "B", "B2"]:
        TAG += "-" + "".join(PATHS)
    run()
