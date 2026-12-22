"""Check that the numbers left in the prose of the book pages come from the data.

Run from the repo root:  .venv/bin/python book/check_numbers.py [page.qmd ...]

For every page it takes the prose (without code cells, inline Python, front matter, URLs and citations) and
looks at each "result-like" number: a number with a decimal point, a percentage, or an integer written with
thousands separators. Such a number must be one of

- a value (or its absolute value, rounded to 0, 1 or 2 decimals) in a `book/data/*.csv`,
- a number printed in the text outputs of a notebook in `chapters/`,
- a token listed for that page in `book/check_allowed.txt` (typed facts: constants of the setup, arithmetic,
  numbers from papers; every line says why).

It also checks that the section of each heading with an explicit id `{#step-<name>}` holds one `In this example`
paragraph whose class agrees with the `kept` column of the step tables. Exit status 1 if anything is unexplained.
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


# New page names (chapter 0, 1, 2 structure) and the old pages whose typed-number allowances they inherit.
ALIASES = {
    "c0-1-learning": ["learning"], "c0-2-cnn": ["cnn"], "c0-3-data": ["method"], "c0-4-rule": ["method"],
    "c1-1-first": ["ch1"], "c1-2-learning": ["ch1"], "c1-3-bigger": ["ch1"], "c1-4-finish": ["ch1"],
    "c1-5-start": ["ch1b-optimization", "ch1b-regularization", "ch1b-inference"],
    "c1-6-budget": ["ch1b-optimization", "ch1b-regularization", "ch1b-inference"],
    "c1-7-weights": ["ch1b-optimization", "ch1b-regularization", "ch1b-inference"],
    "c1-8-data": ["ch1b-optimization", "ch1b-regularization", "ch1b-inference"],
    "c1-9-after": ["ch1b-optimization", "ch1b-regularization", "ch1b-inference"],
    "c1-10-review": ["ch1b-optimization", "ch1b-regularization", "ch1b-inference"],
    "c3": ["ch3"], "c3-1-borrowed": ["ch3"], "c3-2-fine-tuning": ["ch3"], "c3-3-weights": ["ch3"],
    "c2-1-depth": ["ch2"], "c2-2-build": ["ch2"], "c2-3-compare": ["ch2"], "appendix-tools": ["tools"],
}


def step_table_key(stem: str) -> str:
    """Which step table a page's `{#step-...}` headings belong to ('ch1' for 1.1-1.4, 'ch1b' for 1.5-1.10)."""
    if stem.startswith("c3-"):
        return "ch3"
    if stem.startswith("c1-"):
        number = int(stem.split("-")[1])
        return "ch1" if number <= 4 else "ch1b"
    return stem


def allowed_for(allowed: dict, name: str) -> set:
    """Typed numbers allowed on a page: its own entries, those of the old pages it came from, and '*'."""
    stem = name.removesuffix(".qmd")
    sources = [name, *[f"{old}.qmd" for old in ALIASES.get(stem, [])], "*"]
    return set().union(*(allowed.get(source, set()) for source in sources))


# steps that decide nothing: they carry a plain "In this example" paragraph
UNDECIDED = {"baseline", "start", "epochs", "ensemble", "frozen_head", "scratch"}  # the last two: chapter 3's start of the chain and control


def verdict_problems(path: Path, text: str, step_tables: dict[str, pd.DataFrame]) -> list[str]:
    """The section of a heading `{#step-<name>}` holds exactly one `.in-example` paragraph, whose class agrees with the CSV.

    A result label in a heading is a problem.
    """
    problems = []
    chapter = step_table_key(path.stem)
    headings = list(re.finditer(r"^(#{2,4}) .*$", text, flags=re.M))
    for number, heading in enumerate(headings):
        if re.search(r'class="verdict', heading.group(0)):
            problems.append(f"{path.name}: a heading carries a result label: {heading.group(0)[:60]}")
        found = re.search(r"\{#step-([\w-]+)\}\s*$", heading.group(0))
        if not found:
            continue
        name = found.group(1).replace("-", "_")
        keys = [key for key in step_tables if chapter.startswith(key)]
        table = step_tables[max(keys, key=len)] if keys else None
        if table is None or name not in table.index:
            continue
        end = next((h.start() for h in headings[number + 1:] if len(h.group(1)) <= len(heading.group(1))), len(text))
        classes = re.findall(r"^::: \{\.in-example((?: \.[\w-]+)*)\}", text[heading.end():end], flags=re.M)
        if len(classes) != 1:
            problems.append(f"{path.name}: section '{name}' has {len(classes)} 'In this example' paragraphs, it needs exactly one")
            continue
        expected = "" if name in UNDECIDED \
            else " .used" if bool(table.loc[name, "kept"]) else " .not-used"
        if classes[0] != expected:
            problems.append(f"{path.name}: section '{name}' paragraph is '{classes[0].strip() or 'plain'}', "
                            f"expected '{expected.strip() or 'plain'}' (CSV says kept={bool(table.loc[name, 'kept'])})")
    return problems


def main(pages: list[str]) -> int:
    known = csv_numbers() | notebook_numbers()
    allowed = allowed_tokens()
    step_tables = {}
    for csv_path in (ROOT / "book" / "data").glob("*_steps.csv"):
        key = csv_path.name.split("_")[0]
        step_tables[{"ch15": "ch1b"}.get(key, key)] = pd.read_csv(csv_path).set_index("step")
    networks3 = pd.read_csv(ROOT / "book" / "data" / "ch3_networks.csv").set_index("name")  # chapter 3: its steps are the networks
    step_tables["ch3"] = networks3.assign(kept=networks3["result"] == "used")
    paths = [Path(page) for page in pages] if pages else sorted([*(ROOT / "book").glob("*.qmd"), ROOT / "index.qmd"])
    failures = 0
    for path in paths:
        text = path.read_text()
        problems = verdict_problems(path, text, step_tables)
        for token in RESULT_NUMBER.findall(prose_of(text)):
            number = normalize(token)
            ok = number in known or number in allowed_for(allowed, path.name)
            if not ok:
                problems.append(f"{path.name}: number '{token}' is not in the CSVs, the notebook outputs or check_allowed.txt")
        for problem in problems:
            print(problem)
        failures += len(problems)
    print(f"{len(paths)} page(s) checked, {failures} problem(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
