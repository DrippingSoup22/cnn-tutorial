"""Check the internal links of the rendered book: every href to a page of `_book/` must exist, with its #anchor.

Run from the repo root after a render:  python3 book/check_links.py
"""
import re
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlparse

BOOK = Path("_book")


class Collector(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids, self.links = set(), []

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if "id" in attributes:
            self.ids.add(attributes["id"])
        if tag == "a" and attributes.get("href"):
            self.links.append(attributes["href"])
        if tag in ("img", "script", "link") and (attributes.get("src") or attributes.get("href")):
            self.links.append(attributes.get("src") or attributes.get("href"))


pages = {path: Collector() for path in BOOK.rglob("*.html")}
for path, collector in pages.items():
    collector.feed(path.read_text())
problems = 0
for path, collector in sorted(pages.items()):
    for href in collector.links:
        parsed = urlparse(href)
        if parsed.scheme or href.startswith(("mailto:", "#/", "javascript:")):
            continue
        target = path if not parsed.path else (path.parent / unquote(parsed.path)).resolve()
        try:
            relative = target.relative_to(BOOK.resolve()) if target.is_absolute() else target
        except ValueError:
            print(f"{path}: link leaves the book: {href}")
            problems += 1
            continue
        file = BOOK / relative if target.is_absolute() else target
        if not file.exists():
            print(f"{path}: broken link {href}")
            problems += 1
        elif parsed.fragment and file.suffix == ".html" and parsed.fragment not in pages.get(file, Collector()).ids and file in pages:
            print(f"{path}: missing anchor {href}")
            problems += 1
print(f"{len(pages)} pages checked, {problems} problem(s)")
sys.exit(1 if problems else 0)
