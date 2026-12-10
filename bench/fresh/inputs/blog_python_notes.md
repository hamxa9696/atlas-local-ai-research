# Why my small scripts stopped breaking

(Draft, not published. Different topic from the invoice post.)

Last spring I rewrote 9 of my small Python utilities. The biggest change: no more global variables. Every function takes what it needs and returns what it makes.

The result was boring in the best way. Bugs per month went from 6 to 1, and I could finally write tests in under 20 lines each.

Three habits that helped:
- Pass the file path in, never hard-code it.
- Return a value instead of printing it.
- Keep each script under 150 lines, or split it.
