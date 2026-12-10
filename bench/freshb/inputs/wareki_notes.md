# Japanese-era dates in the owner's CRM (wareki)

Customers in Japan often want dates in era style. The eras the owner's CRM supports:

| Era | Kanji | First day | Last day |
|---|---|---|---|
| Reiwa | 令和 | 2019-05-01 | (still running) |
| Heisei | 平成 | 1989-01-08 | 2019-04-30 |
| Showa | 昭和 | 1926-12-25 | 1989-01-07 |

Anything before 1926-12-25 is not supported: raise `ValueError`.

Output format: `<era><year>年<month>月<day>日` with plain digits and NO zero padding, e.g. 令和8年12月5日.
The first year of an era is written 元年 instead of 1年, e.g. 令和元年5月1日.
Year of era = calendar year - (calendar year of the era's first day) + 1.

Accepted input: a `datetime.date` or `datetime.datetime`, OR text like "2026-12-05" or "2026/12/05" (the month and day may have 1 or 2 digits, full-width digits are fine, spaces around the text are fine).
Everything else raises `ValueError`: None, numbers, impossible dates such as "2026-02-30", empty text, other text formats ("5 Dec 2026", "2026.12.05").
