"""Pre-render step: copy the executed chapter notebooks to `lab/` with a book title, for the appendix "Lab notebooks".

Quarto ignores an `.ipynb` that has a jupytext `.py` of the same name next to it, so the notebooks in `chapters/`
cannot be listed in the book directly. The copies in `lab/` are generated (not committed); pages still embed
cells from `chapters/*.ipynb`.
"""
import json
from pathlib import Path

TITLES = {
    "00_data": "Lab notebook: chapter 0, data and tools",
    "01_cnn_from_scratch": "Lab notebook: chapter 1, a CNN from scratch",
    "01b_training_toolkit": "Lab notebook: chapter 1.5, the training toolkit",
    "02_resnet": "Lab notebook: chapter 2, residual networks",
}

root = Path(__file__).resolve().parent.parent
(root / "lab").mkdir(exist_ok=True)
for path in sorted((root / "chapters").glob("*.ipynb")):
    notebook = json.loads(path.read_text())
    front_matter = {"cell_type": "raw", "metadata": {}, "source": [f'---\ntitle: "{TITLES.get(path.stem, path.stem)}"\n---\n']}
    notebook["cells"] = [front_matter, *notebook["cells"]]
    (root / "lab" / path.name).write_text(json.dumps(notebook, indent=1))
