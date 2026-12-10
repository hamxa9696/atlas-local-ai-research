"""How much smaller is a page map than what agents usually read?

Opens each page in the installed Microsoft Edge (Playwright, headless), then compares approx tokens of:
  raw HTML  |  visible text  |  page map
Writes bench/pagemap_size.md and prints the table. Run with the project venv:
  .venv\\Scripts\\python bench\\pagemap_size.py [url ...]
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from playwright.sync_api import sync_playwright  # noqa: E402
from atlas.pagemap import read_page, approx_tokens  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIXTURE = "file:///" + os.path.join(os.path.dirname(HERE), "tests", "fixtures", "lead_form.html").replace("\\", "/")
DEFAULT = [FIXTURE, "https://en.wikipedia.org/wiki/Special:Search", "https://github.com/login",
           "https://news.ycombinator.com/"]


def main(urls):
    rows = []
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge", headless=True)
        pg = b.new_page()
        for u in urls:
            try:
                pg.goto(u, wait_until="domcontentloaded", timeout=30000)
                html = pg.content()
                text = pg.evaluate("() => document.body.innerText")
                t0 = time.perf_counter()
                data, m = read_page(pg)
                ms = (time.perf_counter() - t0) * 1000
                rows.append((u, approx_tokens(html), approx_tokens(text), approx_tokens(m), len(data["items"]), ms))
                if u == FIXTURE:
                    print(m)
            except Exception as e:  # report real failures
                rows.append((u, 0, 0, 0, 0, -1))
                print("FAIL", u, e)
        b.close()
    lines = ["| page | raw HTML tok | visible text tok | page map tok | controls | map ms | smaller than HTML |",
             "|---|---|---|---|---|---|---|"]
    for u, h, t, m, n, ms in rows:
        name = "local lead form" if u == FIXTURE else u
        lines.append("| %s | %d | %d | %d | %d | %.0f | %s |" % (name, h, t, m, n, ms, ("%.0fx" % (h / m)) if m else "-"))
    out = "\n".join(lines)
    print(out)
    open(os.path.join(HERE, "pagemap_size.md"), "w", encoding="utf-8").write(out + "\n")


if __name__ == "__main__":
    main(sys.argv[1:] or DEFAULT)
