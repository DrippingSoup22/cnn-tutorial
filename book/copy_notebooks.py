"""Pre-render step: copy the executed chapter notebooks to `lab/` with a book title, for the appendix "D · Lab notebooks".

Quarto ignores an `.ipynb` that has a jupytext `.py` of the same name next to it, so the notebooks in `chapters/`
cannot be listed in the book directly. The copies in `lab/` are generated (not committed); pages still embed
cells from `chapters/*.ipynb`. Each copy gets a title (an unnumbered first heading, so Quarto adds no "Appendix A —" prefix that would clash with the
book's appendix letters), `search: false` (the raw notebooks stay out of the search results) and a banner that says it is a raw
record. The notebook's own duplicate top heading is dropped from the copy.
"""
import json
from pathlib import Path

TITLES = {
    "00_data": "Notebook 00 · data and tools (chapter 0)",
    "01_cnn_from_scratch": "Notebook 01 · a CNN from scratch (sections 1.1-1.4)",
    "01b_training_toolkit": "Notebook 01b · the training toolkit (sections 1.5-1.10)",
    "02_resnet": "Notebook 02 · residual networks (chapter 2)",
    "03_fine_tuning": "Notebook 03 · fine-tuning a pretrained network (chapter 3)",
}
# where the book text for each notebook starts (links are relative to lab/<name>.html)
BOOK_LINKS = {
    "00_data": "[chapter 0](../book/c0.html)",
    "01_cnn_from_scratch": "[section 1.1](../book/c1-1-first.html) to [section 1.4](../book/c1-4-finish.html)",
    "01b_training_toolkit": "[section 1.5](../book/c1-5-start.html) to [section 1.10](../book/c1-10-review.html)",
    "02_resnet": "[chapter 2](../book/c2.html)",
    "03_fine_tuning": "[chapter 3](../book/c3.html)",
}
BANNER = ("> **Raw lab record: not part of the reading path.** The text keeps the first person of the working notebook; "
          "its step numbers are the notebook's own. The book text for this notebook: {links}.")

# the notebooks start lists right after a sentence, as Jupyter and GitHub allow; Pandoc needs this extension for it
LISTS = "from: markdown+lists_without_preceding_blankline\n"
# the book hides code by default; the notebook pages show it, in closed boxes
CODE = "execute:\n  echo: true\nformat:\n  html:\n    code-fold: true\n"

root = Path(__file__).resolve().parent.parent
(root / "lab").mkdir(exist_ok=True)
for path in sorted((root / "chapters").glob("*.ipynb")):
    notebook = json.loads(path.read_text())
    front_matter = {"cell_type": "raw", "metadata": {}, "source": ["---\nsearch: false\n", LISTS, CODE, "---\n"]}
    title = {"cell_type": "markdown", "metadata": {}, "source": [f"# {TITLES.get(path.stem, path.stem)} {{.unnumbered}}"]}
    banner = {"cell_type": "markdown", "metadata": {},
              "source": [BANNER.format(links=BOOK_LINKS.get(path.stem, "see the chapters"))]}
    cells = notebook["cells"]
    if cells and cells[0]["cell_type"] == "markdown":
        # drop the notebook's own first line (its H1, "CNN TUTORIAL: ..."): the page title above already names the notebook
        source = "".join(cells[0]["source"])
        if source.startswith("# "):
            rest = source.split("\n", 1)[1].lstrip("\n") if "\n" in source else ""
            cells[0]["source"] = rest.splitlines(keepends=True)  # a list of lines: Quarto loses the line breaks of a plain string
    notebook["cells"] = [front_matter, title, banner, *cells]
    (root / "lab" / path.name).write_text(json.dumps(notebook, indent=1))
