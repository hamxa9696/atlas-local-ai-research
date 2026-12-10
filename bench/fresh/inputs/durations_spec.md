# parse_duration: spec

Write `parse_duration(text)`. It turns a short duration string into a whole number of seconds (an `int`).

## Format
- A duration has up to three parts, always in this order: hours (`h`), minutes (`m`), seconds (`s`). Examples: `"1h30m"`, `"45m"`, `"90s"`, `"2h 5s"`.
- Each part is a whole number immediately followed by its unit letter. The unit letter can be lower or upper case (`"1H"` works).
- Parts may be separated by spaces. Spaces before the first part and after the last part are ignored.
- Numbers can be bigger than 59: `"90m"` is 5400 seconds. `"0s"` is valid and gives 0.

## Errors
Raise `ValueError` for anything else. For example:
- an empty or blank string
- a number with no unit (`"45"`) or a unit with no number (`"h"`)
- an unknown unit (`"5d"`)
- parts in the wrong order (`"30m1h"`)
- the same unit twice (`"1h1h"`)
- negative or decimal numbers (`"-5m"`, `"1.5h"`)
- a space between a number and its unit (`"1 h"`)
- any other text
