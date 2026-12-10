"""Follow-up dates for the owner's CRM.

How it SHOULD work:
1. add_business_days(start, n) returns the date that is n business days after `start`
   (a datetime.date). A business day is Monday to Friday and not listed in HOLIDAYS.
   Counting starts on the day AFTER `start`. n == 0 returns `start` itself (even if it
   is a weekend or a holiday). n must be a whole number (an int, but not True/False)
   that is 0 or more; anything else raises ValueError.
2. followup_date(last_contact, stage) = add_business_days(last_contact, WAIT_DAYS[stage]).
   The stage is not case-sensitive and spaces around it are ignored ("  Quoted " works).
   A stage that is unknown, or is not text, raises ValueError.
3. is_business_day(d) says whether a date counts as a business day (rule 1).
"""
from datetime import date, timedelta

# Company holidays (ISO dates): public holidays plus our year-end break.
HOLIDAYS = {
    "2026-12-29", "2026-12-30", "2026-12-31",
    "2027-01-01", "2027-01-02", "2027-01-03", "2027-01-11",
    "2027-02-11", "2027-02-23", "2027-03-22",
}

WAIT_DAYS = {"new": 2, "quoted": 5, "negotiating": 3}


def is_business_day(d):
    return d.weekday() <= 5 and d not in HOLIDAYS


def add_business_days(start, n):
    d = start
    while n > 0:
        d = d + timedelta(days=1)
        if is_business_day(d):
            n -= 1
    return d


def followup_date(last_contact, stage):
    return add_business_days(last_contact, WAIT_DAYS[stage])
