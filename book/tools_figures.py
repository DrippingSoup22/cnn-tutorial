"""The table of the page book/appendix-tools.qmd: one row per tool tested in the first and second pass of chapter 1 and in chapter 2.

Verdicts and numbers come from the CSVs in `book/data`; the descriptions and the literature sentences are typed text.
Every literature sentence rests on a paper that was read (abstract or full text); the paper is linked from
`book/references.bib` through its citation key.
"""
import html
import re

import pandas as pd
from IPython.display import HTML, display

import bookkit as bk

FIRST_PASS, SECOND_PASS = [f"c1-{n}-" for n in range(1, 5)], [f"c1-{n}-" for n in range(5, 11)]


def page_of(anchor: str, pass_prefixes: list[str] | None = None) -> str:
    """The section page (`c1-3-bigger.qmd` ...) whose heading carries the id `{#anchor}`; ids such as `step-dropout`
    exist in both passes of chapter 1, so a pass can be given."""
    for path in sorted(bk.BOOK_DATA.parent.glob("c[123]-*.qmd")):
        if pass_prefixes and not path.name.startswith(tuple(pass_prefixes)):
            continue
        if re.search(r"^#{2,4} .*\{#" + re.escape(anchor) + r"\}\s*$", path.read_text(), flags=re.M):
            return path.name
    raise KeyError(f"no section page has a heading with id {anchor}")


# a tool tested in chapter 2 is named by its section id there
CH2_SECTION = {"size": "deeper-wider"}

# tool, what it does, first-pass steps, second-pass step, chapter 2 comparison ids (or the section id), literature keys
# (the first step or id of a list is the link target)
ROWS = [
    ("Depth and width", "more blocks, then more filters per block", ["depth", "width"], "size", None, ["simonyan2015vgg", "zagoruyko2016wide"]),
    ("Global average pooling", "averages each feature map before the dense layer", ["gap"], None, None, ["lin2014network"]),
    ("Two convolutions per block", "two small convolutions in a row before each pooling", ["double_conv"], None, None, ["simonyan2015vgg"]),
    ("Batch normalization", "rescales the values inside the network during training", ["batch_norm"], "batch_norm", None, ["ioffe2015batch"]),
    ("Learning rate", "the size of each update step", ["learning_rate"], "learning_rate", None, ["kingma2015adam", "goyal2017accurate"]),
    ("Cosine schedule (with warmup)", "lowers the learning rate along the run, after a gentle start", ["cosine"], "schedule", None, ["loshchilov2017sgdr", "goyal2017accurate"]),
    ("Crop and flip augmentation", "random shifts and mirror images of the training images", ["augmentation"], None, None, ["devries2017cutout"]),
    ("Label smoothing", "softens the target the loss asks for", ["label_smoothing"], None, None, ["muller2019label"]),
    ("Dropout", "switches off random units while training", ["dropout"], "dropout", None, ["srivastava2014dropout", "devries2017cutout", "ioffe2015batch"]),
    ("Weight decay", "pulls the weights gently towards zero at every update", ["weight_decay"], "weight_decay", None, ["loshchilov2019decoupled"]),
    ("He initialization", "scales the starting weights for ReLU", None, "he_init", None, ["he2015delving"]),
    ("Number of epochs", "how long the training runs", None, "epochs", None, ["yun2019cutmix", "zhang2018mixup"]),
    ("SGD with Nesterov momentum", "another optimizer, in place of Adam", None, "optimizer", None, ["wilson2017marginal"]),
    ("Cutout", "erases a random square of each training image", None, "cutout", None, ["devries2017cutout"]),
    ("TrivialAugment", "one random image operation per image, random strength", None, "trivial_augment", None, ["muller2021trivial"]),
    ("MixUp", "blends pairs of images and their labels", None, "mixing", None, ["zhang2018mixup", "yun2019cutmix"]),
    ("Average of the weights (EMA)", "evaluates a running average of the weights", None, "ema", None, ["izmailov2018averaging"]),
    ("Test-time augmentation", "averages the predictions for an image and its mirror image", None, "tta", "applied", ["simonyan2015vgg"]),
    ("Ensemble of the seeds", "averages the predictions of several trained networks", None, "ensemble", "applied", ["simonyan2015vgg", "hinton2015distilling"]),
    ("Residual connections", "each block learns a correction that is added to its input", None, None, ("shortcuts", ["A2", "A3", "A4"]), ["he2016deep"]),
    ("Pre-activation blocks", "batch normalization and ReLU come before each convolution", None, None, ("preactivation", ["B1"]), ["he2016identity"]),
    ("Depth against width (residual)", "how a fixed size budget is split between blocks and filters", None, None, ("size", ["B2"]), ["zagoruyko2016wide"]),
]

# the tools of chapter 3: tool, what it does, the step id (and the network of the CSV), a neutral label for a step that decides nothing, literature keys
ROWS3 = [
    ("Frozen backbone, new head", "borrowed weights stay fixed, only a new last layer trains", "frozen-head", "frozen_head", "Extra", ["yosinski2014transferable"]),
    ("Fine-tuning the whole network", "every layer trains from the borrowed weights, at a small rate", "unfrozen", "unfrozen", None, ["yosinski2014transferable", "howard2018universal"]),
    ("Batch normalization with batch statistics", "the borrowed backbone uses and updates the statistics of each batch", "batch-norm-training", "batch_norm_training", None, ["ioffe2015batch"]),
    ("Faster head (two learning rates)", "the new layer learns 10 times faster than the backbone", "two-speeds", "two_speeds", None, ["howard2018universal"]),
    ("Borrowed weights (the control)", "the same network from random weights, to see what the weights add", "scratch", "scratch", "Comparison", ["yosinski2014transferable"]),
]

# the rows of the table, grouped by the part of the pipeline they belong to
GROUPS = {
    "The network": ["Depth and width", "Global average pooling", "Two convolutions per block", "Batch normalization", "Dropout",
                    "He initialization", "Residual connections", "Pre-activation blocks", "Depth against width (residual)"],
    "Optimization and loss": ["Learning rate", "Cosine schedule (with warmup)", "Weight decay", "SGD with Nesterov momentum",
                              "Number of epochs", "Label smoothing"],
    "The data": ["Crop and flip augmentation", "Cutout", "TrivialAugment", "MixUp"],
    "Transfer learning (chapter 3)": [row[0] for row in ROWS3],
    "Prediction": ["Average of the weights (EMA)", "Test-time augmentation", "Ensemble of the seeds"],
}

# the typed sentences: what the literature usually finds
LITERATURE = {
    "Depth and width": "Adding 3 x 3 convolution layers improved ImageNet accuracy up to 16 to 19 layers [simonyan2015vgg]; wide, shallower residual networks beat very deep thin ones [zagoruyko2016wide].",
    "Global average pooling": "Replaces the dense layers of the head and is reported to overfit less [lin2014network].",
    "Two convolutions per block": "A deep stack of small filters beat a shallower network with larger filters [simonyan2015vgg].",
    "Batch normalization": "Allows much higher learning rates and in some cases removes the need for dropout [ioffe2015batch].",
    "Learning rate": "Adam's authors suggest 0.001 as a default [kingma2015adam]; for SGD with large batches, the rate was scaled with the batch size and started with a gradual warmup [goyal2017accurate].",
    "Cosine schedule (with warmup)": "Cosine annealing with restarts gave strong CIFAR results [loshchilov2017sgdr]; a short warmup is recommended when the steps are large [goyal2017accurate].",
    "Crop and flip augmentation": "The standard CIFAR recipe: pad by four pixels, crop at random, mirror [devries2017cutout].",
    "Label smoothing": "Reported to improve generalization and calibration [muller2019label].",
    "Dropout": "Reduces overfitting in dense layers [srivastava2014dropout], is weaker in convolution layers [devries2017cutout], and batch normalization can make it unnecessary [ioffe2015batch].",
    "Weight decay": "With Adam, an L2 penalty and weight decay differ; decoupling them improved Adam's generalization [loshchilov2019decoupled].",
    "He initialization": "Needed to train very deep ReLU networks (30 layers) where Xavier initialization stalls, with no clear accuracy gain for moderately deep ones [he2015delving].",
    "Number of epochs": "A setting, not a method; strong regularizers are reported to need longer training [yun2019cutmix, zhang2018mixup].",
    "SGD with Nesterov momentum": "Adaptive optimizers such as Adam often generalize worse than SGD on the networks tested [wilson2017marginal].",
    "Cutout": "Lowered the CIFAR-100 test error of ResNet-18 and WRN-28-10 [devries2017cutout].",
    "TrivialAugment": "Matched or beat AutoAugment and RandAugment on CIFAR-100, without any search [muller2021trivial].",
    "MixUp": "Improved CIFAR-100 results over 200 to 300 epochs, gaining more with larger models and longer training; too strong a mix underfits [zhang2018mixup, yun2019cutmix].",
    "Average of the weights (EMA)": "A decaying average of the weights performed comparably to ordinary SGD at convergence [izmailov2018averaging].",
    "Test-time augmentation": "Averaging the predictions for an image and its mirror image was part of the VGG evaluation [simonyan2015vgg].",
    "Ensemble of the seeds": "Averaging the predictions of several networks improves the result, at a higher cost at test time [simonyan2015vgg, hinton2015distilling].",
    "Residual connections": "Made networks of up to 152 layers trainable and more accurate with depth [he2016deep].",
    "Pre-activation blocks": "Reported to ease training and improve generalization, shown with a 1001-layer network on CIFAR [he2016identity].",
    "Frozen backbone, new head": "Features of a network trained on one dataset transfer to another, more so from the early layers than the late ones, and better than random features [yosinski2014transferable].",
    "Fine-tuning the whole network": "Initializing with transferred features gave a boost to generalization that lingers even after long fine-tuning [yosinski2014transferable]; staged unfreezing and a rate for each layer were proposed for language models [howard2018universal].",
    "Batch normalization with batch statistics": "A batch normalization layer uses the statistics of the batch while training and stored statistics when the network is used [ioffe2015batch].",
    "Faster head (two learning rates)": "Discriminative fine-tuning gives each layer its own learning rate [howard2018universal].",
    "Borrowed weights (the control)": "Transferring features, even from a distant task, was better than random weights [yosinski2014transferable].",
    "Depth against width (residual)": "Wide, shallow residual networks were reported to beat thin, very deep ones [zagoruyko2016wide].",
}


def _bib() -> dict:
    """Citation key -> (author text, year, url) read from `book/references.bib`."""
    entries = {}
    for block in re.split(r"\n(?=@)", (bk.BOOK_DATA.parent / "references.bib").read_text()):
        key = re.match(r"@\w+\{([^,]+),", block)
        if not key:
            continue
        author = re.search(r"author = \{(.*?)\},?\n", block, flags=re.S).group(1)
        surnames = [name.split(",")[0].replace("{", "").replace("}", "").replace("\\'a", "á").replace('\\"u', "ü") for name in author.split(" and ")]
        text = surnames[0] if len(surnames) == 1 else f"{surnames[0]} and {surnames[1]}" if len(surnames) == 2 else f"{surnames[0]} et al."
        year = re.search(r"year = \{(\d+)\}", block).group(1)
        url = re.search(r"url = \{(.*?)\}", block).group(1)
        entries[key.group(1)] = (text, year, url)
    return entries


def _cite(sentence: str, bib: dict) -> str:
    """Turn `[key, key]` in a sentence into links 'Author year'."""
    def replace(match):
        links = []
        for key in re.split(r",\s*", match.group(1)):
            text, year, url = bib[key]
            links.append(f'<a href="{url}">{html.escape(text)} {year}</a>')
        return "(" + "; ".join(links) + ")"
    return re.sub(r"\[([a-z0-9, ]+)\]", replace, html.escape(sentence, quote=False))


# the neutral labels of the chapter 2 sections that decide nothing (their section has a plain "In this example" paragraph)
CH2_NEUTRAL = {"shortcuts": "Demo", "plain-depth": "Demo", "final": "Comparison"}


def _ch2_label(section: str) -> tuple[str, str]:
    """The label (css class, word) of a chapter 2 section, read from the class of its "In this example" paragraph."""
    text = (bk.BOOK_DATA.parent / page_of("step-" + section)).read_text()
    start = re.search(r"^#{2,4} .*\{#step-" + re.escape(section) + r"\}\s*$", text, flags=re.M).end()
    match = re.search(r"^::: \{\.in-example( \.(used|not-used))?\}", text[start:], flags=re.M)
    if match.group(2) == "used":
        return "verdict-used", "Used"
    if match.group(2) == "not-used":
        return "verdict-notused", "Not used here"
    return "verdict-start", CH2_NEUTRAL[section]


def _pill(kept: bool | None, link: str = "", word: str = "") -> str:
    """A result label, linked to its section when a link is given; `kept=None` gives a neutral label with `word`."""
    css, label = ("verdict-start", word) if kept is None else ("verdict-used", "Used") if kept else ("verdict-notused", "Not used here")
    if word and kept is not None:
        label = word
    pill = f'<span class="verdict {css}">{label}</span>'
    return f'<a href="{link}" style="text-decoration:none">{pill}</a>' if link else pill


def _kept_ch1(steps: pd.DataFrame, names: list[str]) -> bool:
    return bool(steps.loc[names, "kept"].all())


def catalog_kept(tool_start: str) -> bool:
    """The result of a tool that is not a step of the table (test-time augmentation), from the second-pass catalog."""
    catalog = pd.read_csv(bk.BOOK_DATA / "ch15_catalog.csv")
    return catalog[catalog.tool.str.startswith(tool_start)].verdict.iloc[0].startswith("kept")


def _verdicts() -> dict[str, dict]:
    """The result cells of every tool (by tool name), read from the CSVs."""
    ch1, ch15 = bk.read_steps("ch1"), bk.read_steps("ch15")
    comparisons = pd.read_csv(bk.BOOK_DATA / "ch2_comparisons.csv").set_index("id")
    rows = {}
    for tool, what, steps1, step15, spec2, _ in ROWS:
        cells, final = {}, None
        if steps1:
            kept = _kept_ch1(ch1, steps1)
            cells["ch1"] = _pill(kept, f"{page_of('step-' + steps1[0].replace('_', '-'), FIRST_PASS)}#step-{steps1[0].replace('_', '-')}")
            final = kept
        if step15:
            link = f"{page_of('step-' + step15.replace('_', '-'), SECOND_PASS)}#step-{step15.replace('_', '-')}"
            if step15 == "ensemble":
                cells["ch15"], final = _pill(None, link, "Extra"), None
            elif step15 == "epochs":
                cells["ch15"], final = _pill(None, link, "Protocol"), True
            else:
                kept = bool(ch15.loc[step15, "kept"]) if step15 in ch15.index else catalog_kept("Test-time augmentation")
                cells["ch15"], final = _pill(kept, link), kept
        if spec2 == "applied":
            cells["ch2"] = "applied"
        elif spec2:
            section, ids = spec2
            section = CH2_SECTION.get(section, section)
            css, word = _ch2_label(section)
            cells["ch2"] = f'<a href="{page_of("step-" + section)}#step-{section}" style="text-decoration:none"><span class="verdict {css}">{word}</span></a>'
            kept = bool(comparisons.loc[ids, "kept_or_better"].all())
            if css == "verdict-start":
                final = None
                cells["final"] = f'<span class="verdict verdict-start">{word}</span>'
            else:
                final = kept
        if "final" in cells:
            pass
        elif step15 == "ensemble":
            cells["final"] = _pill(None, word="Extra")
        elif step15 == "epochs":
            cells["final"] = _pill(None, word="Protocol")
        else:
            cells["final"] = _pill(final)
        rows[tool] = cells
    return rows


def _verdicts3() -> dict[str, dict]:
    """The chapter 3 cells of the tools of `ROWS3`: the result of the step (from `ch3_networks.csv`) and the final result."""
    networks = pd.read_csv(bk.BOOK_DATA / "ch3_networks.csv").set_index("name")
    rows = {}
    for tool, _, section, network, neutral, _ in ROWS3:
        link = f"{page_of('step-' + section)}#step-{section}"
        if neutral:
            cell = _pill(None, link, neutral)
        else:
            cell = _pill(networks.loc[network, "result"] == "used", link)
        rows[tool] = {"ch3": cell, "final": cell}
    return rows


def mixup_note(steps: pd.DataFrame) -> str:
    """The MixUp result as a sentence (numbers from the step table of the second pass)."""
    row = steps.loc["mixing"]
    return (f"{bk.points(row['coarse_difference'])} points on the coarse labels and "
            f"{bk.points(row['fine_difference'])} points on the fine labels")


def mixed_precision_note() -> str:
    """The timing check of mixed precision, from the second-pass catalog (seconds per epoch of the two settings)."""
    catalog = pd.read_csv(bk.BOOK_DATA / "ch15_catalog.csv")
    note = catalog[catalog.tool == "Mixed precision"].verdict.iloc[0]
    first, second = re.search(r"\((\d+\.\d+) against (\d+\.\d+) s per epoch\)", note).groups()
    return f"{first} against {second} seconds per epoch for the two settings"


def tools_table() -> None:
    """The table of all tested tools, as HTML: rows grouped by part of the pipeline, one header row per group."""
    bib, verdicts = _bib(), {**_verdicts(), **_verdicts3()}
    rows = {tool: (what,) for tool, what, *_ in ROWS + ROWS3}
    columns = ("ch1", "ch15", "ch2", "ch3", "final")
    head = ("<tr><th>Tool</th><th>First pass<br><small>1.1&ndash;1.4</small></th><th>Second pass<br><small>1.5&ndash;1.10</small></th>"
            "<th>Chapter 2</th><th>Chapter 3</th><th>Final</th><th>What the literature usually finds</th></tr>")
    body = []
    cell = '<td class="verdict-cell">{}</td>'
    for group, tools in GROUPS.items():
        body.append(f'<tr class="group-row"><th colspan="7">{html.escape(group)}</th></tr>')
        for tool in tools:
            what = rows[tool][0]
            body.append(f"<tr><td><b>{html.escape(tool)}</b><br><small>{html.escape(what)}</small></td>"
                        + "".join(cell.format(verdicts[tool].get(name, "&ndash;")) for name in columns)
                        + f"<td>{_cite(LITERATURE[tool], bib)}</td></tr>")
    display(HTML('<table id="tools-table" class="table table-sm">'
                 '<colgroup><col style="width:19%"><col style="width:9%"><col style="width:9%"><col style="width:9%"><col style="width:9%"><col style="width:9%">'
                 f'<col style="width:36%"></colgroup><thead>{head}</thead><tbody>{"".join(body)}</tbody></table>'))
