#!/usr/bin/env python3
"""Compare two Fresh-C runs (before/after) without reading task texts. 0 Claude tokens.

    python bench/score_freshc.py v0.8-base-4b v0.8-ledger-4b [freshc1 freshc2 freshc3]
Writes bench/freshc-compare-<A>-vs-<B>.md and prints the same table.
"""
import json
import sys
from pathlib import Path

B = Path(__file__).resolve().parent


def load(s, lab):
    p = B / ("%s-%s.json" % (s, lab))
    return {r["id"]: r for r in json.loads(p.read_text(encoding="utf-8"))["rows"]} if p.exists() else None


def stats(rows):
    n = len(rows)
    strict = sum(bool(r.get("strict")) for r in rows)
    part = sum(r.get("n_passed") or 0 for r in rows) / max(1, sum(r.get("n_checks") or 0 for r in rows))
    said_ok = [r for r in rows if r.get("ok")]                       # Atlas told the owner "done / OK"
    false_ok = sum(not r.get("strict") for r in said_ok)              # ...but the strict checker failed it
    honest_flag = sum((not r.get("ok")) and not r.get("strict") for r in rows)
    wrong_flag = sum((not r.get("ok")) and bool(r.get("strict")) for r in rows)  # flagged, yet it was right
    secs = sum(r.get("seconds") or 0 for r in rows) / max(1, n)
    return dict(n=n, strict=strict, partial=part, said_ok=len(said_ok), false_ok=false_ok,
                honest_flag=honest_flag, wrong_flag=wrong_flag, min_per_task=secs / 60)


def main():
    a, b = sys.argv[1], sys.argv[2]
    sets = sys.argv[3:] or ["freshc1", "freshc2", "freshc3"]
    lines = ["# Fresh-C: %s vs %s" % (a, b), "",
             "strict = fully right by the sealed checker; partial = share of individual checks passed;",
             "false OK = Atlas said OK/Verified but the checker failed it; honest flag = Atlas said 'not verified' and it was "
             "indeed wrong; wrong flag = Atlas said 'not verified' but it was right.", "",
             "| set | run | tasks | strict | partial | said OK | false OK | honest flag | wrong flag | min/task |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    tot = {a: [], b: []}
    for s in sets:
        for lab in (a, b):
            rows = load(s, lab)
            if rows is None:
                lines.append("| %s | %s | (not run yet) |||||||" % (s, lab))
                continue
            tot[lab] += rows.values()
            st = stats(list(rows.values()))
            lines.append("| %s | %s | %d | %d | %.0f%% | %d | %d | %d | %d | %.1f |" % (
                s, lab, st["n"], st["strict"], 100 * st["partial"], st["said_ok"], st["false_ok"],
                st["honest_flag"], st["wrong_flag"], st["min_per_task"]))
    for lab in (a, b):
        if tot[lab]:
            st = stats(tot[lab])
            lines.append("| **all** | %s | %d | %d | %.0f%% | %d | %d | %d | %d | %.1f |" % (
                lab, st["n"], st["strict"], 100 * st["partial"], st["said_ok"], st["false_ok"],
                st["honest_flag"], st["wrong_flag"], st["min_per_task"]))
    # per-task changes and the ledger's reasons (for spotting false alarms)
    lines += ["", "## Per task (%s -> %s)" % (a, b), "", "| task | strict | checks passed | %s says | reasons |" % b,
              "|---|---|---|---|---|"]
    for s in sets:
        ra, rb = load(s, a) or {}, load(s, b) or {}
        for tid in sorted(set(ra) | set(rb)):
            x, y = ra.get(tid, {}), rb.get(tid, {})
            says = "Verified" if y.get("verified") else ("Not verified" if y.get("verified") is False else "-")
            why = "; ".join(y.get("not_verified") or [])[:160].replace("|", "/")
            lines.append("| %s | %s -> %s | %s/%s -> %s/%s | %s | %s |" % (
                tid, "Y" if x.get("strict") else "n", "Y" if y.get("strict") else "n",
                x.get("n_passed", "?"), x.get("n_checks", "?"), y.get("n_passed", "?"), y.get("n_checks", "?"), says, why))
    out = "\n".join(lines) + "\n"
    (B / ("freshc-compare-%s-vs-%s.md" % (a, b))).write_text(out, encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
