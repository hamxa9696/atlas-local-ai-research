"""Loads lead rows exported from the CRM into the owner's CRM."""


def import_leads(rows):
    """rows: list of dicts (like csv.DictReader gives). Returns a list of cleaned lead dicts."""
    out = []
    for row in rows:
        if not any((v or "").strip() for v in row.values()):
            continue  # blank line in the export
        out.append({
            "company": row["company"].strip(),
            "email": row["email"].strip().lower(),
            "country": row["country"].strip().upper(),
            "stage": row["stage"].strip().lower(),
            "deal_value": int(row["deal_value"].replace(",", "").strip() or 0),
        })
    return out
