# clean_phone rules

`clean_phone(text)` tidies a Japanese phone number that a client typed by hand into plain digits.

1. If `text` is not a string, return `None`.
2. Convert full-width characters to normal ones (for example `０９０` becomes `090`, and a full-width hyphen or bracket becomes a normal one).
3. Remove spaces, hyphens `-`, round brackets `(` `)` and dots `.`.
4. If the result starts with `+81`, drop the `+81`. If a `0` comes right after it, drop that one `0` too. Then put a single `0` in front. So `+81 90-1234-5678` and `+81 (0)90 1234 5678` both become `09012345678`.
5. The final result must be only digits, start with `0`, and be 10 or 11 digits long. If it is not, return `None` (never raise an error).

Examples
- `090-1234-5678` -> `09012345678`
- `03 (5555) 1234` -> `0355551234`
- `+81-3-5555-1234` -> `0355551234`
- `12345` -> `None`
- `+82 10-1234-5678` -> `None`
