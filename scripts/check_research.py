"""Check research/*/*.qmd against bib/articles.json.

The CV lists come from bib/articles.json; each research page repeats the
paper's title, DOI and citation details in its front matter. Run this after
editing either side:

    python3 scripts/check_research.py

It reports research pages whose DOI is missing from the bibliography, titles
or journal details that disagree, and articles with a DOI but no page.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
norm = lambda s: re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()

bib = {e["DOI"].lower(): e for e in json.loads((ROOT / "bib/articles.json").read_text()) if e.get("DOI")}
problems, seen = [], set()

for page in sorted((ROOT / "research").glob("*/*.qmd")):
    fm = re.match(r"\A---\n(.*?)\n---\n", page.read_text(), re.S).group(1)
    get = lambda k: (m := re.search(rf'^\s*{k}: "?(.*?)"?\s*$', fm, re.M)) and m.group(1)
    doi = (get("doi") or "").lower()
    rel = page.relative_to(ROOT)
    if doi not in bib:
        problems.append(f"{rel}: DOI {doi or '(none)'} not in bib/articles.json")
        continue
    seen.add(doi)
    e = bib[doi]
    if norm(get("title")) != norm(e["title"]):
        problems.append(f"{rel}: title differs from bib\n    page: {get('title')}\n    bib:  {e['title']}")
    for key in ["container-title", "volume", "issue", "page", "number"]:
        if (get(key) or None) != (e.get(key) or None):
            problems.append(f"{rel}: {key} is {get(key)!r}, bib has {e.get(key)!r}")

for doi in sorted(set(bib) - seen):
    problems.append(f"no research page for {doi} ({bib[doi]['title'][:60]}...)")

print("\n".join(problems) or "research pages match bib/articles.json")
sys.exit(1 if any("not in bib" in p or "differs" in p or " is " in p for p in problems) else 0)
