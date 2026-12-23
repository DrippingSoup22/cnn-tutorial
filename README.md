# CNN tutorial

A tutorial that trains convolutional neural networks on CIFAR-100 one change at a time and
checks, with several seeds, whether each change really helps. Every image has two labels, so
every model is trained twice: on the 20 coarse classes and on the 100 fine classes. Keras 3 on
the PyTorch backend; each chapter is a Jupyter notebook generated from a Python script.

**Read it online: <https://drippingsoup22.github.io/cnn-tutorial/>**

## How it was made

The tutorial was made with Claude, Anthropic's AI assistant, which wrote most of the code and the text under the author's
direction. It is based on an earlier project of the author, a classifier of grocery products:
[grocery-cnn](https://github.com/DrippingSoup22/grocery-cnn).

## Chapters

| # | Chapter | Status |
|---|---------|--------|
| 0 | `chapters/00_data.py`: data and tools: dataset, splits, normalization, augmentation, data loaders, the training harness | written |
| 1 | `chapters/01_cnn_from_scratch.py`: a CNN from scratch, one change per step, each used or not used in the example by the rule (book sections 1.1 to 1.4) | written |
| 1.5 | `chapters/01b_training_toolkit.py`: the training toolkit on the same plain CNN, each tool tuned by a pilot and judged by the rule (book sections 1.5 to 1.10) | written |
| 2 | `chapters/02_resnet.py`: ResNet from scratch: the degradation problem shown on 20 and 56 layers, then residual networks built up to the size cap and compared with chapter 1.5's network (book chapter 2) | written |
| 3 | `chapters/03_fine_tuning.py`: fine-tuning a ResNet-50 pretrained on ImageNet: a frozen head, every layer, a faster head, a control from random weights, compared with chapter 2's network (book chapter 3) | written |

## Layout

```
cnn_tutorial/      the package the chapters use
  data.py          download, splits, statistics, transforms, datasets, data loaders
  training.py      seeds, the training harness with its on-disk cache, result tables
  plotting.py      image grids, training curves, comparison of experiments
  evaluation.py    the rule that decides whether a change is used, starting loss, accuracy of saved models on any split
  transfer.py      the ResNet-50 classifier on CIFAR images (pretrained or not) and the optimizer with two speeds
chapters/          one jupytext script (.py) per chapter, and the executed notebook (.ipynb)
book/, index.qmd    the Quarto book: pages, figure helpers, results files (book/data), checks
tests/             pytest tests of the package
```

The package must hold everything the data loader workers receive (datasets, transforms),
because workers are started with `forkserver`, which pickles what it sends.

## Setup

The setup needs Python 3.14.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu132
pip install -e . --no-deps
```

`requirements.txt` pins `torch==2.15.0+cu132` and `torchvision==0.29.2+cu132`. The `+cu132`
builds (CUDA 13.2) are not on PyPI; they are on PyTorch's own wheel index
(`https://download.pytorch.org/whl/cu132`), which is why the install line above names it. That
index lists these versions for Python 3.14 on Linux and Windows, but a clean install from scratch
was not repeated, so the line is the expected procedure, not a tested one.
A GPU is needed for the real training runs (the tutorial was written on an RTX 5080), and the
NVIDIA driver must support CUDA 13.2.
The `cuda-*` and `nvidia-*` packages in `requirements.txt` are the CUDA libraries that these
torch wheels depend on.

## Where data and results go

Everything outside the repository lives in one folder, `~/data/cnn-tutorial` by default. Set
`CNN_TUTORIAL_DATA_DIR` to use another one.

- `downloads/`: the CIFAR-100 archive (169 MB, downloaded once) and its extracted files, about 340 MB together.
- `runs/<experiment>/<label type>/seed_<n>/`: the saved runs (history, result, weights). A run
  that exists is not trained again; see chapter 0.

## Run a chapter

Chapters are written as jupytext "percent" scripts (`chapters/NN_name.py`): easy to edit and
to diff. Execute one into a notebook with

```bash
.venv/bin/jupytext --to ipynb --execute chapters/00_data.py
```

and open the result (`chapters/00_data.ipynb`) in Jupyter (`.venv/bin/jupyter lab`). The script
names the kernel `python3`, which is the one installed in `.venv`; `jupytext --set-kernel -`
does not work here, because it cannot match the venv's Python to a kernel. Chapter 0 runs in
under a minute when the data is already downloaded. The training times on an RTX 5080:

| Chapter | Runs | Time |
|---|---|---|
| 1 | 78 | about 70 minutes |
| 1.5 | about 106 | about 8 h 40 min |
| 2 | 47 | about 8 h, with compiled training |
| 3 | 42 | about 3 h, with compiled training (an estimate) |

Finished runs are cached, so executing a chapter again does not train again (chapter 1 then takes under a minute).

## The book

The chapters are also written up as a Quarto book (chapter 0 before the first network, chapter 1 in ten sections, chapter 2, chapter 3,
and appendices) that embeds the notebook results: `index.qmd`, `book/*.qmd`, configured in `_quarto.yml`. Numbers come from the
results files in `book/data/`, which the chapters write. The book never trains: it reads the saved runs, so
build it after the chapters have been run. It needs Quarto in the project environment
(`pip install quarto-cli` inside `.venv`).

```bash
book/build.sh        # copies the notebooks to lab/ and renders the book into _book/
```

The book numbers differ from the lab notebooks: its chapter 1 holds the notebooks `01` (sections 1.1 to 1.4) and `01b`
(sections 1.5 to 1.10; called "chapter 1.5" in the lab record). Details are in the appendix "Running the code".

The website is the content of `_book/`, pushed to the `gh-pages` branch; it does not update by itself.

## Tests

```bash
.venv/bin/python -m pytest -q
```

The data tests use the real CIFAR-100 files, so they download it the first time.

## Troubleshooting

- **The first run is slow at "Downloading data".** The archive is 169 MB, and the
  server at the University of Toronto can be slow (about 75 KB/s was seen). Wait; the download
  happens once and its checksum is verified.
- **Keras uses the wrong backend.** Keras needs `KERAS_BACKEND=torch` before it is imported.
  Importing `cnn_tutorial` first does it (and stops with an error if Keras already uses
  another backend).
- **A script that uses data loaders fails with `RuntimeError: An attempt has been made to start a new
  process ...` (and the main process then ends with a `ConnectionResetError`).** The loader workers start with `forkserver`, which imports your main script again.
  Put the code of a plain script under `if __name__ == "__main__":`. Notebooks do not need this.
- **Leftover processes after a hard kill.** If a run is killed with `SIGKILL`, its loader worker
  processes can stay alive. Check with `pgrep -af forkserver` that they are leftovers (no run
  is going on) and stop them with `pkill -f forkserver`.
- **A `.tmp_seed_*` folder in `runs/`.** It is the remains of an interrupted run. It is never
  read as a result and can be deleted.
- **"The definition of experiment ... changed".** A saved run no longer matches the model,
  optimizer, data or settings you passed. Use a new experiment name, or pass `retrain=True` to
  overwrite the saved run.
