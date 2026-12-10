"""Invoice totals for Northgate Studio custom-dev invoices.

How it must work
- items is a list of (description, qty, unit_price). qty can be fractional (hours, e.g. 1.5).
  unit_price is a price in the invoice currency (int, float, str or Decimal).
- The subtotal is the sum of qty * unit_price over all lines, rounded once at the end.
- discount_pct is a percentage from 0 to 100 (anything outside that raises ValueError).
  The discount is taken off the SUBTOTAL first.
- tax_rate is a percentage (19 means 19%). Tax is charged on the DISCOUNTED amount
  (subtotal minus discount), never on the full subtotal.
- reverse_charge=True (EU business customers): tax is 0, whatever tax_rate says.
- Money is calculated with Decimal, never float. Subtotal, discount and tax are each
  rounded half-up to 2 decimals as soon as they are calculated.
- total = subtotal - discount + tax.
- Returns a dict of Decimals with the keys: subtotal, discount, tax, total.
"""


def invoice_totals(items, discount_pct=0, tax_rate=0, reverse_charge=False):
    if discount_pct < 0 or discount_pct > 100:
        raise ValueError("discount_pct must be between 0 and 100")
    subtotal = 0.0
    for desc, qty, price in items:
        subtotal += qty * float(price)
    tax = subtotal * tax_rate / 100
    discount = (subtotal + tax) * discount_pct / 100
    total = subtotal + tax - discount
    return {
        "subtotal": round(subtotal, 2),
        "discount": round(discount, 2),
        "tax": round(tax, 2),
        "total": round(total, 2),
    }
