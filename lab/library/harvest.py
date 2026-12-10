#!/usr/bin/env python3
"""Atlas research library collector (standard library only, no Claude, no API keys).

    python lab/library/harvest.py              collect/refresh everything (polite: ~3 s between arXiv calls)
    python lab/library/harvest.py --per 50     fewer papers per topic
    python lab/library/harvest.py --no-cites   skip citation counts (Semantic Scholar)
    python lab/library/harvest.py --index      only rebuild the markdown indexes from papers.json

Sources: the public arXiv API (export.arxiv.org) for titles/summaries/links, and the public Semantic
Scholar API for citation counts. Only paper metadata is stored (no PDFs). Output in lab/library/:
    papers.json        every paper (id, title, year, authors, summary, topics, area, citations)
    INDEX.md           top papers per area (ranked by citations per year, then recency)
    areas/<area>.md    longer ranked list per area
Incremental: papers already in papers.json are kept; re-running adds new ones and refreshes counts.
"""
import argparse
import json
import math
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB = HERE / "papers.json"
UA = "atlas-research-library/0.1 (personal research index)"

# area -> topics (arXiv search phrases). Chosen to cover "make AI fast, accurate, cheap, sustainable".
AREAS = {
    "0-owner-curated": [],
    "1-accuracy-agents": [
        "LLM agent skill library", "tool use language model agent", "ReAct reasoning acting",
        "self-reflection language agent", "program-aided language model", "code generation test-based selection",
        "self-consistency decoding", "verifier reward model reasoning", "process reward model",
        "task decomposition language model planning", "retrieval augmented generation", "LLM hallucination detection",
        "semantic entropy uncertainty", "conformal prediction language models", "LLM calibration confidence",
        "prompt optimization compiler language model", "small language model agent", "LLM self-repair code",
        "constrained generation structured output", "test-time compute scaling",
    ],
    "2-speed-decoding": [
        "speculative decoding", "draft model verification decoding", "Medusa decoding heads",
        "EAGLE speculative sampling", "lookahead decoding", "multi-token prediction",
        "prompt lookup decoding", "parallel decoding language model", "diffusion language model",
        "early exit transformer inference", "layer skipping inference LLM", "token pruning inference",
    ],
    "3-memory-caching": [
        "KV cache compression", "KV cache quantization", "prefix caching LLM serving", "KV cache reuse retrieval",
        "context compression language model", "long context efficient attention", "memory augmented language model",
        "linear attention recurrent language model", "state space model language",
    ],
    "4-compression": [
        "post-training quantization LLM", "low-bit quantization large language model", "1-bit LLM",
        "vector quantization LLM weights", "pruning large language models", "knowledge distillation small language model",
        "low-rank adaptation quantization error", "mixed precision quantization sensitivity", "sparse activation LLM inference",
    ],
    "5-hardware": [
        "LLM inference CPU", "LLM inference on device mobile", "memory bandwidth bound LLM inference",
        "LLM inference flash memory", "processing in memory LLM", "hot cold neurons GPU CPU hybrid inference",
        "LLM inference energy efficiency", "accelerator design transformer inference", "integrated GPU LLM inference",
    ],
    "6-systems-communication": [
        "LLM serving system throughput", "paged attention memory management", "continuous batching LLM",
        "offloading LLM inference", "distributed inference edge devices", "LLM cascade routing",
        "model routing small large language model", "speculative execution agent tools", "LLM compiler kernel fusion",
    ],
    "7-learning-adaptation": [
        "mixture of experts efficient", "parameter efficient fine-tuning", "continual learning language model",
        "learning from human feedback efficient", "self-improving language model", "in-context learning examples selection",
        "synthetic data training small model", "personalized language model user",
    ],
    "8-data-evaluation": [
        "LLM evaluation benchmark contamination", "agent benchmark software engineering", "LLM as a judge reliability",
        "data selection efficient training", "benchmark held-out generalization overfitting",
    ],
    "9-sustainability-economics": [
        "energy consumption large language models", "carbon footprint AI inference", "green AI efficiency",
        "cost efficient LLM inference", "scaling laws inference compute",
    ],
}

NS = {"a": "http://www.w3.org/2005/Atom"}


def get(url, data=None, headers=None, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers={"User-Agent": UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001
            wait = 5 * (i + 1) * (3 if "429" in str(e) else 1)
            print("  retry in %ds (%s)" % (wait, str(e)[:80]), flush=True)
            time.sleep(wait)
    return None


def arxiv(topic, n):
    q = urllib.parse.urlencode({"search_query": 'all:"%s"' % topic, "start": 0, "max_results": n,
                                "sortBy": "relevance"})
    raw = get("http://export.arxiv.org/api/query?" + q)
    if not raw:
        return []
    out = []
    for e in ET.fromstring(raw).findall("a:entry", NS):
        aid = e.findtext("a:id", "", NS).rsplit("/abs/", 1)[-1]
        aid = aid.split("v")[0] if aid[:4].isdigit() else aid.rsplit("v", 1)[0]
        out.append({
            "id": aid,
            "title": " ".join(e.findtext("a:title", "", NS).split()),
            "year": int(e.findtext("a:published", "0000", NS)[:4] or 0),
            "authors": [a.findtext("a:name", "", NS) for a in e.findall("a:author", NS)][:6],
            "summary": " ".join(e.findtext("a:summary", "", NS).split()),
            "url": "https://arxiv.org/abs/" + aid,
        })
    return out


def cites(db):
    ids = list(db)
    for i in range(0, len(ids), 400):
        chunk = ids[i:i + 400]
        raw = get("https://api.semanticscholar.org/graph/v1/paper/batch?fields=citationCount,venue",
                  data=json.dumps({"ids": ["arXiv:" + x for x in chunk]}).encode(),
                  headers={"Content-Type": "application/json"})
        if raw:
            for pid, rec in zip(chunk, json.loads(raw)):
                if rec:
                    db[pid]["citations"] = rec.get("citationCount")
                    db[pid]["venue"] = rec.get("venue") or ""
        print("  citations %d/%d" % (min(i + 400, len(ids)), len(ids)), flush=True)
        time.sleep(4)


def score(p, now=2026):
    c = p.get("citations") or 0
    age = max(1, now - p["year"] + 1)
    return math.log1p(c / age) + 0.15 * max(0, 3 - (now - p["year"]))


def first_sentences(s, n=260):
    s = s.strip()
    cut = s[:n]
    return cut if len(s) <= n else cut.rsplit(" ", 1)[0] + "..."


def write_index(db):
    (HERE / "areas").mkdir(exist_ok=True)
    lines = ["# Atlas research library: index", "",
             "%d papers from arXiv, ranked inside each area by citations per year (influence) plus a small "
             "bonus for recent work. Rebuilt by `python lab/library/harvest.py`. Hand-picked notes: CORE.md." % len(db), ""]
    for area in AREAS:
        ps = sorted((p for p in db.values() if area in p["areas"]), key=score, reverse=True)
        lines += ["## %s (%d papers) - [full list](areas/%s.md)" % (area, len(ps), area), ""]
        for p in ps[:15]:
            lines.append("- [%s](%s) (%d, %s cites)" % (p["title"], p["url"], p["year"], p.get("citations", "?")))
        lines.append("")
        al = ["# %s" % area, ""]
        for p in ps[:300]:
            al += ["- **[%s](%s)** (%d, %s cites; topics: %s)" % (p["title"], p["url"], p["year"],
                                                                p.get("citations", "?"), ", ".join(p["topics"][:3])),
                   "  %s" % first_sentences(p["summary"])]
        (HERE / "areas" / ("%s.md" % area)).write_text("\n".join(al) + "\n", encoding="utf-8")
    (HERE / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=100)
    ap.add_argument("--no-cites", action="store_true")
    ap.add_argument("--index", action="store_true")
    ap.add_argument("--ids", help="file of arXiv ids (one per line) to add as area 0-owner-curated")
    a = ap.parse_args()
    db = json.loads(DB.read_text(encoding="utf-8")) if DB.exists() else {}
    if a.ids:
        ids = [x.split()[0] for x in open(a.ids, encoding="utf-8") if x.strip()]
        for i in range(0, len(ids), 40):
            raw = get("http://export.arxiv.org/api/query?" + urllib.parse.urlencode({"id_list": ",".join(ids[i:i + 40]), "max_results": 40}))
            for e in ET.fromstring(raw).findall("a:entry", NS) if raw else []:
                aid = e.findtext("a:id", "", NS).rsplit("/abs/", 1)[-1].rsplit("v", 1)[0]
                rec = db.setdefault(aid, {"id": aid, "title": " ".join(e.findtext("a:title", "", NS).split()),
                                          "year": int(e.findtext("a:published", "0000", NS)[:4] or 0),
                                          "authors": [x.findtext("a:name", "", NS) for x in e.findall("a:author", NS)][:6],
                                          "summary": " ".join(e.findtext("a:summary", "", NS).split()),
                                          "url": "https://arxiv.org/abs/" + aid, "topics": [], "areas": []})
                for k, v in (("areas", "0-owner-curated"), ("topics", "owner list 2026-12-06")):
                    if v not in rec[k]:
                        rec[k].append(v)
            time.sleep(3.1)
        if not a.no_cites:
            cites(db)
        DB.write_text(json.dumps(db, ensure_ascii=False), encoding="utf-8")
        a.index = True
    if not a.index:
        topics = [(ar, t) for ar, ts in AREAS.items() for t in ts]
        for k, (area, topic) in enumerate(topics, 1):
            got = arxiv(topic, a.per)
            for p in got:
                rec = db.setdefault(p["id"], {**p, "topics": [], "areas": []})
                if topic not in rec["topics"]:
                    rec["topics"].append(topic)
                if area not in rec["areas"]:
                    rec["areas"].append(area)
            print("[%d/%d] %-45s +%d (library %d)" % (k, len(topics), topic, len(got), len(db)), flush=True)
            DB.write_text(json.dumps(db, ensure_ascii=False), encoding="utf-8")
            time.sleep(3.1)
        if not a.no_cites:
            cites(db)
            DB.write_text(json.dumps(db, ensure_ascii=False), encoding="utf-8")
    write_index(db)
    print("DONE: %d papers; see lab/library/INDEX.md" % len(db))


if __name__ == "__main__":
    main()
