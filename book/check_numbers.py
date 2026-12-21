"""Check that the numbers left in the prose of the book pages come from the data.

Run from the repo root:  .venv/bin/python book/check_numbers.py [page.qmd ...]

For every page it takes the prose (without code cells, inline Python, front matter, URLs and citations) and
looks at each "result-like" number: a number with a decimal point, a percentage, or an integer written with
thousands separators. Such a number must be one of

- a value (or its absolute value, rounded to 0, 1 or 2 decimals) in a `book/data/*.csv`,
- a number printed in the text outputs of a notebook in `chapters/`,
- a token listed for that page in `book/check_allowed.txt` (typed facts: constants of the setup, arithmetic,
  numbers from papers; every line says why).

It also checks the Kept/Dropped labels of headings that carry an explicit id `{#step-<name>}` against the
`kept` column of the step tables. Exit status 1 if anything is unexplained.
"""
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULT_NUMBER = re.compile(r"(?<![\w.])[-+−]?\d{1,3}(?:,\d{3})+(?![\w])|(?<![\w.])[-+−]?\d+\.\d+%?|(?<![\w.])[-+−]?\d+%")


def normalize(token: str) -> str:
    """'+4.6', '−4.6' and '4.6%' all become '4.6'; thousands separators are removed."""
    return token.replace("−", "-").lstrip("+-").rstrip("%").replace(",", "")


def csv_numbers() -> set[str]:
    """Every number in the committed CSVs, in the formats a page may print."""
    found = set()
    for path in sorted((ROOT / "book" / "data").glob("*.csv")):
        table = pd.read_csv(path)
        for value in table.select_dtypes("number").to_numpy().ravel():
            if pd.isna(value):
                continue
            value = abs(float(value))
            for digits in (0, 1, 2):
                text = f"{value:.{digits}f}"
                found.add(text)
                found.add(text.rstrip("0").rstrip(".") if "." in text else text)
            if value == int(value):
                found.add(f"{int(value)}")
        # text columns can hold numbers too (e.g. a change such as {'widths': (16, 32)})
        for value in table.select_dtypes(exclude="number").to_numpy().ravel():
            found.update(normalize(token) for token in RESULT_NUMBER.findall(str(value)))
    return found


def notebook_numbers() -> set[str]:
    """Numbers printed in the text outputs of the chapter notebooks."""
    found = set()
    for path in sorted((ROOT / "chapters").glob("*.ipynb")):
        for cell in json.loads(path.read_text())["cells"]:
            for output in cell.get("outputs", []):
                text = "".join(output.get("text", [])) + "".join(output.get("data", {}).get("text/plain", []))
                for token in re.findall(r"\d[\d,]*\.?\d*", text):
                    found.add(token.rstrip(".").replace(",", ""))
                    found.add(normalize(token))
    return found


def allowed_tokens() -> dict[str, set[str]]:
    """`book/check_allowed.txt`: lines `page.qmd: token  # reason`; page `*` applies everywhere."""
    allowed: dict[str, set[str]] = {}
    path = ROOT / "book" / "check_allowed.txt"
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.split("#")[0].strip()
            if ":" in line:
                page, token = (part.strip() for part in line.split(":", 1))
                allowed.setdefault(page, set()).add(normalize(token))
    return allowed


def prose_of(text: str) -> str:
    """The page text without front matter, code cells, inline Python, shortcodes, HTML tags, URLs and citations."""
    text = re.sub(r"\A---.*?\n---\n", "", text, flags=re.S)
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"`\{python\}[^`]*`", " ", text)
    text = re.sub(r"`[^`]*`", " ", text)
    text = re.sub(r"\{\{<.*?>\}\}", " ", text, flags=re.S)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\[?@[\w:-]+\]?", " ", text)
    text = re.sub(r"\{#[^}]*\}", " ", text)
    return text


def verdict_problems(path: Path, text: str, step_tables: dict[str, pd.DataFrame]) -> list[str]:
    """Headings with an id `step-<name>` must carry the Kept/Dropped label the CSV says."""
    problems = []
    chapter = path.stem
    for heading in re.finditer(r"^#{2,4} .*\{#step-([\w-]+)\}\s*$", text, flags=re.M):
        name = heading.group(1).replace("-", "_")
        keys = [key for key in step_tables if chapter.startswith(key)]
        table = step_tables[max(keys, key=len)] if keys else None
        if table is None or name not in table.index:
            continue
        kept = bool(table.loc[name, "kept"])
        label = "verdict-kept" if kept else "verdict-dropped"
        wrong = "verdict-dropped" if kept else "verdict-kept"
        line = heading.group(0)
        if "verdict-start" in line:
            continue
        if label not in line or wrong in line:
            problems.append(f"{path.name}: heading '{name}' should be {'Kept' if kept else 'Dropped'} (CSV says kept={kept})")
    return problems


def main(pages: list[str]) -> int:
    known = csv_numbers() | notebook_numbers()
    allowed = allowed_tokens()
    step_tables = {}
    for csv_path in (ROOT / "book" / "data").glob("*_steps.csv"):
        key = csv_path.name.split("_")[0]
        step_tables[{"ch15": "ch1b"}.get(key, key)] = pd.read_csv(csv_path).set_index("step")
    paths = [Path(page) for page in pages] if pages else sorted([*(ROOT / "book").glob("*.qmd"), ROOT / "index.qmd"])
    failures = 0
    for path in paths:
        text = path.read_text()
        problems = verdict_problems(path, text, step_tables)
        for token in RESULT_NUMBER.findall(prose_of(text)):
            number = normalize(token)
            ok = number in known or number in allowed.get(path.name, set()) or number in allowed.get("*", set())
            if not ok:
                problems.append(f"{path.name}: number '{token}' is not in the CSVs, the notebook outputs or check_allowed.txt")
        for problem in problems:
            print(problem)
        failures += len(problems)
    print(f"{len(paths)} page(s) checked, {failures} problem(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
