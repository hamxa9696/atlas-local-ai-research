"""Small helper used by the invoice and quote emails."""
from decimal import Decimal, ROUND_HALF_UP


def money_text(amount, currency):
    """Return an amount as text, e.g. '1,234.56 USD'."""
    q = Decimal(str(amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return f"{q:,.2f} {currency}"
