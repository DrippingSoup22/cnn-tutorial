"""Post-render step: remove the "Appendix A — " prefix that Quarto puts before the lab notebook titles.

The notebooks are appendix chapters of the book, so Quarto letters them A to D, which collides with the book's own appendix
letters (A Tools, B Glossary, C Running, E References). The sidebar shows them unlettered; this makes their page titles
match. Only the pages in `_book/lab/` are touched.
"""
import re
from pathlib import Path

PREFIX = re.compile(r"Appendix [A-Z]\s*(?:\u2014|&mdash;|&#8212;)?\s*")

for page in sorted((Path(__file__).resolve().parent.parent / "_book" / "lab").glob("*.html")):
    text = page.read_text()
    fixed = PREFIX.sub("", text)
    if fixed != text:
        page.write_text(fixed)
