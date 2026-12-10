# CRM import cleaner: what I want

Customers send me contact lists from old tools. the owner's CRM's importer is fussy, so I want one function:

    clean_contacts(csv_text) -> str

It takes the CSV text (a str), cleans it and returns new CSV text. If the argument is not a str: TypeError.

## Reading
- The text may start with a BOM (﻿). Delimiter is a comma, normal CSV quoting (quoted fields may contain
  commas, quotes and line breaks). Lines may end with \n or \r\n. First row is the header.
- Match headers ignoring case, surrounding spaces, and treating "_" "-" and spaces as the same:
  name = "name" or "full name"; email = "email", "e-mail", "email address" or "mail"; country = "country";
  phone = "phone", "tel" or "telephone"; last contact = "last contact", "last_contact" or "last contacted".
  Other columns are ignored. A missing column means empty values. Rows shorter than the header: missing cells are empty.

## Cleaning
- name: trim and squeeze every run of whitespace (spaces, tabs, line breaks) to one space. Keep the capital letters.
- email: trim and make lowercase. Valid = no whitespace inside, exactly one "@", something before the "@", and a domain
  that contains a dot which is not the first or last character. **A row without a valid email is dropped.**
- country: turn into the 2-letter code. Ignore case, dots and extra spaces ("U.S." works).
  JP: japan, jp, jpn | US: united states, united states of america, usa, us | GB: united kingdom, uk, gb, great britain,
  england | DE: germany, de, deutschland | FR: france, fr. Anything else becomes empty.
- phone: remove spaces, "-", "." and brackets. A leading "00" becomes "+". Keep a leading "+". If anything else than digits
  is left (letters...) the phone becomes empty. Fewer than 7 digits also becomes empty.
- last contact: accept 2026-11-03, 2026/11/03, 03/11/2026 (day first!), "3 Nov 2026" and "3 November 2026" (month names in
  any case). Write it as YYYY-MM-DD. Impossible dates (31/04/2026) or any other format become empty.
- Duplicates = same cleaned email. Keep one row: the one with the most recent last contact (a real date beats an empty
  one). If it is a tie, keep the first one in the file.

## Output
- Header exactly: name,email,country,phone,last_contact
- Rows sorted by email (plain alphabetical order of the text). Lines end with \n, including the last line, also when
  there are no rows (then the output is just the header line).
- Fields with commas, quotes or line breaks are quoted the normal CSV way.
