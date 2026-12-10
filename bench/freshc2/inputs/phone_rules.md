# Phone numbers in the owner's CRM (rules for normalize_phone)

Function: normalize_phone(raw, default_country) -> str, in code/phone.py
Goal: store every phone number as E.164 text, e.g. +442079460958, and nothing else.

default_country is exactly one of "US", "GB", "AU", "DE", "JP" (capital letters). Anything else, including
None or lower case, is a ValueError. raw that is not text is a TypeError.

| country | code | national number (after removing the trunk 0) | trunk prefix |
|---------|------|-----------------------------------------------|--------------|
| US      | 1    | exactly 10 digits, first digit 2-9            | none (see 6) |
| GB      | 44   | exactly 10 digits                             | 0            |
| AU      | 61   | exactly 9 digits                              | 0            |
| DE      | 49   | 10 or 11 digits                               | 0            |
| JP      | 81   | 9 or 10 digits                                | 0            |

Steps:
1. Trim spaces around the text.
2. An extension at the very end is split off first: "x204", "ext 204", "ext. 204" or "extension 204"
   (any letter case, spaces optional) with 1 to 6 digits. The result then ends with ";ext=204".
3. What is left may contain only digits, spaces, dots, dashes, round brackets and ONE plus sign at the very start.
   Anything else (letters, slashes, a plus anywhere else, ...) is a ValueError.
4. A leading "00" means the same as "+" (international prefix).
5. If there is a plus: the country comes from the digits after it, and only these five codes exist: 1, 44, 49, 61, 81
   (any other code is a ValueError). For GB/AU/DE/JP a single 0 right after the country code is dropped
   ("+44 (0)20 7946 0958" is the same as "+44 20 7946 0958"). default_country is ignored for the digits but must still be valid.
6. No plus: the country is default_country. For GB/AU/DE/JP one leading 0 is dropped if there is one.
   For US a leading 1 is dropped when (and only when) there are 11 digits.
7. Check the national length (and for the US the first digit) against the table; if it does not fit, ValueError.
8. Result = "+" + country code + national digits (+ ";ext=" + extension digits if there was one).
Empty input, or nothing but an extension, is a ValueError.
