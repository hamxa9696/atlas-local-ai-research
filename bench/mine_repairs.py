"""Mine bench result files: which kinds of caught mistakes Atlas fixes, which it never fixes, and where the time goes.
    python bench/mine_repairs.py bench/freshc*-v0.9-step3-4b.json ...
Reads only; 0 AI calls. Categories are coarse keyword groups so no single task is tuned for."""
import collections, json, re, sys

CATS = [
    ("form: greeting/sign-off", r"greet|sign-?off|signed|last two lines|salutation"),
    ("form: length/count", r"words? \(need|too long|too short|characters|limit \d+|need exactly|at most|at least|question mark|bullet|lines"),
    ("form: subject/heading/format", r"subject|heading|start with|json|csv|format|column|header"),
    ("copying source", r"cop(y|ies) the (source|input)|word-for-word|too similar|own text"),
    ("missing fact", r"missing|not found|mention"),
    ("invented / wrong number", r"numbers? not found|invent|unsure|second read|wrong"),
    ("private / forbidden content", r"private|internal|leak|price|budget|discount|must not"),
    ("code: tests/compile", r"code|tests?|compile|assert|hidden case|raised"),
    ("did not finish", r"did not finish|cut off|timeout|context"),
]
def cat(s):
    s = s.lower()
    for name, rx in CATS:
        if re.search(rx, s):
            return name
    return "other"

caught = collections.Counter(); fixed = collections.Counter(); hidden = collections.Counter()
calls_s = collections.Counter(); calls_n = collections.Counter(); esc = collections.Counter()
ntask = 0
for f in sys.argv[1:]:
    d = json.load(open(f, encoding="utf-8"))
    for r in d.get("rows", []):
        ntask += 1
        for c in r.get("calls", []):
            k = c["kind"].split(":")[0]
            calls_s[k] += c.get("s", 0); calls_n[k] += 1
        for w in r.get("strict_why", []):
            hidden[cat(w.split(":", 1)[-1])] += 1
        for st in r.get("steps", []):
            if not str(st.get("action", "")).startswith("write"):
                continue
            first = st.get("fails_first")
            final = st.get("fails", []) or []
            comp = st.get("compile") or {}
            firsts = comp.get("fails") if comp else None
            # what was caught at first check: prefer explicit list, else final + 'repaired' info
            seen = set(cat(x) for x in (st.get("fails_seen") or final))
            if st.get("repaired"):
                seen |= {"(repaired something)"}
            for x in final:
                caught[cat(x)] += 1
            e = st.get("escalate")
            if e:
                esc["8B kept" if e.get("kept") == "8b" else ("8B skipped" if e.get("skipped") else "4B kept")] += 1
tot = sum(calls_s.values())
print(f"tasks: {ntask}\n")
print("Mistakes still flagged at the END (Atlas caught them but did not fix them):")
for k, v in caught.most_common(): print(f"  {v:4d}  {k}")
print("\nMistakes the sealed checker found (hidden reasons), by kind:")
for k, v in hidden.most_common(): print(f"  {v:4d}  {k}")
print("\nWhere AI time goes (share of all AI seconds, calls):")
for k, v in calls_s.most_common(): print(f"  {100*v/tot:5.1f}%  {k:12s} {calls_n[k]} calls, {v/max(calls_n[k],1):.0f} s each")
print("\n8B escalation outcomes:", dict(esc))
