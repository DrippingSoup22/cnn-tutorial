"""Check that the book prose is impersonal: no first or second person, no personal details.

Run from the repo root:  .venv/bin/python book/check_voice.py [page.qmd ...]
Looks at the prose (without code cells, inline Python, shortcodes and URLs). Exit status 1 on any hit.
"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from check_numbers import ROOT, prose_of  # noqa: E402

PERSONAL = re.compile(r"\b(we|we're|we've|we'll|us|our|ours|ourselves|you|you're|you've|you'll|your|yours|yourself|"
                      r"let's|i|i'm|i've|my|mine|me)\b|\bat home\b|\bhome (gpu|machine|computer)\b|Daniele|Magagnoli",
                      re.IGNORECASE)


def main(pages: list[str]) -> int:
    paths = [Path(p) for p in pages] if pages else sorted([*(ROOT / "book").glob("*.qmd"), ROOT / "index.qmd"])
    hits = 0
    for path in paths:
        text = prose_of(path.read_text())
        text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
        for number, line in enumerate(text.splitlines(), 1):
            for match in PERSONAL.finditer(line):
                if match.group(0) == "i" or match.group(0) == "I":
                    if not re.search(r"(?<![\w-])I(?![\w-])", line):
                        continue
                print(f"{path.name}: '{match.group(0)}' in: {line.strip()[:110]}")
                hits += 1
    print(f"{len(paths)} page(s) checked, {hits} hit(s)")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
