"""Small invoice helpers for my Japan clients."""


def format_yen(amount):
    """Format a whole number of yen, e.g. 1234567 -> '¥1,234,567'."""
    return "¥{:,}".format(amount)


def invoice_total(items):
    """Work out the totals of an invoice.

    items is a list of dicts like {"name": "Logo", "price": 3000, "qty": 2, "reduced": True}
    - price is the yen price of ONE unit (a whole number)
    - qty is how many units; if it is missing it counts as 1
    - reduced is True for items taxed at 8%; if it is missing the item is taxed at 10%

    Rules (Japanese invoice rules):
    - Add up the prices (price * qty) of the 10% items and, separately, of the 8% items.
    - Tax is worked out ONCE per rate group on that group's total, and rounded DOWN
      to a whole yen (not once per line).
    - subtotal = all prices added up, tax = 10% group tax + 8% group tax, total = subtotal + tax.
    - Return a dict {"subtotal": int, "tax": int, "total": int}. An empty list gives all zeros.
    - The function must not change the list it is given.
    """
    items.sort(key=lambda i: i["price"])
    subtotal = 0
    tax = 0
    for item in items:
        line = item["price"]
        rate = 0.08 if item["reduced"] else 0.10
        subtotal += line
        tax += round(line * rate)
    return {"subtotal": subtotal, "tax": tax, "total": subtotal + tax}
