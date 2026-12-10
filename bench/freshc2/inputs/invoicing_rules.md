# Invoice numbers (new scheme, from 1 December 2026)

Function: next_invoice_number(client, issue_date, existing=None) -> str, in code/invoice_no.py

Format: CODE-YYMM-NNN, for example KEST-2612-004

- CODE is the client code: 2 to 5 ASCII letters. The number always shows it in capitals.
  The caller may pass it in any letter case and with spaces around it ("  kest "); those are ignored.
  Anything else (digits, spaces or dashes inside, accents, empty, too short, too long) is a ValueError.
- YYMM is the two-digit year and the month of the issue date (December 2026 -> 2612).
- NNN is a running number for THAT client in THAT month: 3 digits, starting at 001.
  The next number is the highest existing number for that client and month, plus 1.
  Gaps are left alone (never fill them in); the order of the list does not matter.
- existing is a list (tuple or set also fine) of strings, or None (= nothing yet). It is never changed.
  An entry counts only if, after trimming spaces and line breaks around it, it matches the format above exactly
  (capital letters, 2-5 letters, YYMM, 3 digits). Everything else is ignored: old formats, credit notes
  (they start with CN-), typos, lower-case codes, blank strings and entries that are not text.
  Another client's numbers never count, even if the code starts the same (KES vs KEST).
- issue_date is a datetime.date; a datetime.datetime is accepted too (use its date part). Years 2000 to 2099 only
  (else ValueError). Anything that is not a date at all (for example a text like "2026-12-07") is a TypeError.
  A client that is not text is a TypeError.
- If the highest existing number is already 999, raise ValueError (no numbers left that month).
