# Yen amounts in the spreadsheets customers send me

`parse_yen(text)` turns ONE cell into a whole number of yen (an `int`).

Accepted:
- Plain numbers: "1200" and "1,200". Commas are only thousands separators: after the first group there must be exactly 3 digits per group ("1,200,000" is fine).
- A yen mark before the number: "¥1,200", "￥1,200" (wide yen sign) or "JPY 1,200" (any capitals).
- A yen word after the number: "1,200円" or "1200 yen" (any capitals).
- Only ONE yen marker per cell ("¥1,200円" is an error).
- Spaces are allowed around the number next to the marker ("JPY 1,200", "1,200 円") and at both ends of the cell, nowhere else.
- Full-width digits and letters count as normal ones ("１，２００円").
- Negative amounts: a minus sign "-" or "−" or an accounting triangle "△" / "▲" written at the very start of the cell ("-¥500", "△1,200円", "▲300").
- Kanji units straight after the number: 万 (10,000) and 千 (1,000), for example "3万円" = 30000, "1.5万円" = 15000, "2千" = 2000, "0.55千円" = 550. A decimal point is only allowed together with 万 or 千, there must be digits before it, and the result must be a whole number of yen ("1.23456万" is an error because it would be 12345.6 yen).

Everything else raises `ValueError`: empty or blank cells, a marker with no number ("¥", "円"), other letters or symbols, wrong comma groups ("12,00", "1,2000"), decimals without a unit ("1200.5"), a sign anywhere except the start ("¥-500"), and anything that is not a string (None, 1200, 12.5 ...).
