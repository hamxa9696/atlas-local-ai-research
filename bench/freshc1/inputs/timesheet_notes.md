# Timesheet notes

My freelancers send hours in all kinds of ways. I need two helpers:

    parse_duration(text) -> int      (minutes)
    format_minutes(minutes) -> str

## parse_duration: formats that must work

Units are not case sensitive, spaces around numbers and units are fine, and full-width digits (like １時間３０分)
are fine. Whole text may have spaces around it.

- Hours and minutes: "1h30m", "1h 30m", "2h", "45m", "75m" (75 minutes is fine on its own), "1h0m"
- Words: "45 min", "45 mins", "45 minutes", "1 hour", "2 hrs", "2 hr", "1 hour 30 minutes", "3 hours 5 mins"
- Clock style: "1:30" means 1 hour 30 minutes, "0:45", "12:05". Minutes are always two digits and below 60.
- Decimal hours: "1.5h", "0.25 hours", "2.5 hrs". The European comma works too: "1,5h". Decimals are only allowed
  with hours (not with minutes, not together with a minutes part). Round to the nearest whole minute, halves go up
  ("0.125h" is 7.5 minutes, so 8).
- Japanese: "1時間30分", "2時間", "45分", "1.5時間"

Result is a plain int. "0m" is 0 and is fine.

## parse_duration: what must be rejected (ValueError)

- empty text or only spaces
- a number with no unit ("90", "1.5"), or a unit missing on the end part ("1h 30")
- minutes part of 60 or more when hours are given ("1h75m"), or clock minutes of 60+ ("1:75")
- the same unit twice ("1h 2h"), or minutes before hours ("30m 1h")
- negative values
- anything longer than 24 hours (1440 minutes). Exactly 24h is fine.
- unknown units (days, seconds), and any extra text
If the text is not a str: TypeError.

## format_minutes

    0 -> "0m"   45 -> "45m"   60 -> "1h"   90 -> "1h 30m"   125 -> "2h 5m"   1440 -> "24h"

Whole minutes only: not an int (floats, bools, text) is a TypeError; below 0 or above 1440 is a ValueError.
format_minutes and parse_duration must round-trip: parse_duration(format_minutes(n)) == n.
