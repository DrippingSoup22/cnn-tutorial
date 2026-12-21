"""Pre-render step: copy the executed chapter notebooks to `lab/` with a book title, for the appendix "D · Lab notebooks".

Quarto ignores an `.ipynb` that has a jupytext `.py` of the same name next to it, so the notebooks in `chapters/`
cannot be listed in the book directly. The copies in `lab/` are generated (not committed); pages still embed
cells from `chapters/*.ipynb`. Each copy gets a title and, as its first cell, a banner that says it is a raw record.
"""
import json
from pathlib import Path

TITLES = {
    "00_data": "Notebook 00 · data and tools (chapter 0)",
    "01_cnn_from_scratch": "Notebook 01 · a CNN from scratch (sections 1.1-1.4)",
    "01b_training_toolkit": "Notebook 01b · the training toolkit (sections 1.5-1.10)",
    "02_resnet": "Notebook 02 · residual networks (chapter 2)",
}
# where the book text for each notebook starts (links are relative to lab/<name>.html)
BOOK_LINKS = {
    "00_data": "[chapter 0](../book/c0.html)",
    "01_cnn_from_scratch": "[section 1.1](../book/c1-1-first.html) to [section 1.4](../book/c1-4-finish.html)",
    "01b_training_toolkit": "[section 1.5](../book/c1-5-start.html) to [section 1.10](../book/c1-10-review.html)",
    "02_resnet": "[chapter 2](../book/c2.html)",
}
BANNER = ("> **Raw lab record: not part of the reading path.** The text keeps the first person of the working notebook; "
          "its step numbers are the notebook's own. The book text for this notebook: {links}.")

root = Path(__file__).resolve().parent.parent
(root / "lab").mkdir(exist_ok=True)
for path in sorted((root / "chapters").glob("*.ipynb")):
    notebook = json.loads(path.read_text())
    front_matter = {"cell_type": "raw", "metadata": {}, "source": [f'---\ntitle: "{TITLES.get(path.stem, path.stem)}"\n---\n']}
    banner = {"cell_type": "markdown", "metadata": {},
              "source": [BANNER.format(links=BOOK_LINKS.get(path.stem, "see the chapters"))]}
    notebook["cells"] = [front_matter, banner, *notebook["cells"]]
    (root / "lab" / path.name).write_text(json.dumps(notebook, indent=1))
