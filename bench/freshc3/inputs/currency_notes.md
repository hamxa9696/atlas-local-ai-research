# Currency formats for emails and invoices (current, November 2026)

This is how money_text(amount, currency, locale=...) should print money.

**Locales we support** (spelled exactly like this, capital letters matter): en-US, en-GB, en-CA, de-DE, ja-JP.
Any other locale is an error (ValueError).

**Symbols:** USD $, EUR €, GBP £, CAD CA$, JPY ¥.
With a locale, a currency that is not in this list is an error (ValueError).
The symbol comes from the CURRENCY, the layout comes from the LOCALE. (So en-US with EUR prints €10.00.)

**Layout**
- en-US, en-GB, en-CA, ja-JP: symbol first, no space, comma for thousands, dot for decimals.
  Examples: $1,234.56   £1,234.56   CA$1,234.50
- de-DE: dot for thousands, comma for decimals, symbol AFTER the number with one normal space.
  Example: 1.234,56 €

**Decimals:** JPY has no decimals in any locale: round half up to whole yen. ¥1,235 (en/ja), 1.235 ¥ (de-DE).
Every other currency: 2 decimals, rounded half up.

**Negative amounts:** the minus sign goes first of all: -£1,234.56, -1.234,56 €.
If the amount rounds to zero there is no minus sign at all.

**No locale given:** the function must behave exactly as it does today. The old invoice emails depend on that.
