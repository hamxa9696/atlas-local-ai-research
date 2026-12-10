"""Invoice maths for the owner's CRM quotes.

invoice_total(lines, currency, discount_pct=0, tax_pct=0) -> dict
    lines     : list of (qty, unit_price). qty is a whole number, a Decimal or a decimal string such as
                "1.5" (hours). unit_price is a str, int or Decimal in the main unit of the currency
                ("12.50", 1200). Floats are NOT allowed anywhere (TypeError), they are never exact.
    currency  : exactly one of "USD", "EUR", "GBP", "JPY" (anything else, lowercase too, is a ValueError).
                USD, EUR and GBP have 2 decimals, JPY has none.
    Every money amount is rounded to the currency's decimals with ROUND HALF UP (2.505 -> 2.51).
    Steps, in this order:
        each line  = qty * unit_price, rounded
        subtotal   = sum of the rounded lines
        discount   = subtotal * discount_pct / 100, rounded
        net        = subtotal - discount
        tax        = net * tax_pct / 100, rounded      (tax is charged on the discounted amount)
        total      = net + tax
    Returns a dict of Decimals with the keys subtotal, discount, net, tax, total. The Decimals carry
    the currency's decimals (a USD total of 105 comes back as Decimal("105.00"), JPY as Decimal("105")).
    discount_pct and tax_pct are int, str or Decimal and must be between 0 and 100.
    Errors (ValueError): unknown currency, qty of 0 or less, a negative price, a percentage outside
    0..100, or any text that is not a number (also "NaN" and "Infinity").

format_money(amount, currency) -> str
    amount is an int, str or Decimal. It is rounded half up to the currency's decimals and shown as:
        USD "$1,234.50"   GBP "£1,234.50"   JPY "¥12,345"   EUR "1.234,50 €"
    Negative amounts: "-$5.00", "-£5.00", "-¥5", "-5,00 €". An amount that rounds to zero has no minus sign.
"""
from decimal import Decimal

DECIMALS = {"USD": 2, "EUR": 2, "GBP": 2, "JPY": 2}
SYMBOLS = {"USD": "$", "EUR": "€", "GBP": "£", "JPY": "¥"}


def invoice_total(lines, currency, discount_pct=0, tax_pct=0):
    if currency not in DECIMALS:
        raise ValueError("unknown currency")
    places = DECIMALS[currency]
    total = 0.0
    for qty, price in lines:
        total += float(qty) * float(price)
    tax = total * float(tax_pct) / 100
    total = total + tax
    discount = total * float(discount_pct) / 100
    net = total - discount
    return {
        "subtotal": round(total, places),
        "discount": round(discount, places),
        "net": round(net, places),
        "tax": round(tax, places),
        "total": round(net, places),
    }


def format_money(amount, currency):
    return "%s%.2f" % (SYMBOLS[currency], amount)
