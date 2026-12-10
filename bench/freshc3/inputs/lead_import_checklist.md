# Lead import checklist (current - November 2026)

A row is rejected (skipped, not loaded) if it breaks ANY of these rules. Values are checked after trimming spaces.

1. company must not be empty.
2. email must not be empty and must look like name@domain.tld: exactly one @, nothing before or after it is empty,
   no spaces, and the part after the @ has at least one dot with text on both sides of every dot
   (so a@b.co is fine; a@b, a@@b.co, a b@c.co, a@.co, a@c. and a@c..co are not).
3. country must be one of: US, CA, GB, IE, DE, FR, NL, JP (any capitalisation is fine; we store it in capitals).
4. stage must be one of: new, contacted, demo, quoted, won, lost (any capitalisation; we store lowercase).
5. deal_value may be empty (that means 0). If it is filled in it must be a whole number of 0 or more: digits only,
   thousands commas allowed only in the right places (12,500 is fine; 12,5 and 1,2500 are not). No decimals, no minus sign, no letters.
6. The same email (ignoring capitalisation) may only be loaded once per import. The FIRST accepted row wins and
   later rows with that email are rejected. Only accepted rows count for this: a row rejected for another reason
   does not "use up" its email.

Blank rows (every cell empty) are silently skipped and are NOT counted as rejects.
Row numbers in reject reports count like the spreadsheet: the header is row 1, so the first data row is row 2.
Blank rows still take a row number.
