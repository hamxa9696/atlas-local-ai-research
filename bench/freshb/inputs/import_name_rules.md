# the owner's CRM customer-name import: cleaning rules

When I import customer lists, the names arrive messy. `normalize_name(text)` must return ONE clean name string.

1. If `text` is not a string (None, a number, bytes, a list ...), raise `TypeError`.
2. Convert full-width and half-width characters to their normal form (Unicode NFKC). Example: "ＴＡＮＡＫＡ" becomes "TANAKA", and half-width katakana "ﾀﾅｶ" becomes "タナカ".
3. Replace every run of whitespace (spaces, tabs, new lines, the Japanese wide space) by ONE normal space, and trim both ends.
4. Remove ONE honorific from the very end of the name:
   - Japanese: 様, さん, 殿 (also when written with no space before it).
   - Latin letters: "san" or "sama" in any capitals, but ONLY when it is separated from the name by a space or a hyphen ("Tanaka-san", "Tanaka san"). "Hasan" and "Susan" must stay exactly as they are.
   After removing it, trim spaces (and a trailing hyphen) from the end. Never remove more than one honorific. If nothing is left, return "" (an empty string).
5. If what remains uses only plain English letters (A-Z, a-z), spaces and hyphens, write it in Title Case: the first letter of every word, and of every part after a hyphen, is a capital and all other letters are small ("tanaka TARO" -> "Tanaka Taro", "mary-JANE watson" -> "Mary-Jane Watson"). Any other name (Japanese characters, apostrophes, digits, accents, dots ...) keeps its letters exactly as they are.

Always return a `str`.
