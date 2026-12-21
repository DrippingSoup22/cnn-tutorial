"""Helpers for the book pages: numbers from the CSVs, curves from the saved histories, network diagrams.

The pages call these functions; they never train anything. Curves come from the `history.json` files in the
runs folder (`~/data/cnn-tutorial/runs`, or `CNN_TUTORIAL_RUNS_DIR`), the numbers from `book/data/*.csv`.
"""
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, Markdown, display
from matplotlib.patches import FancyBboxPatch, Rectangle

DATA_DIR = Path(os.environ.get("CNN_TUTORIAL_DATA_DIR", Path.home() / "data" / "cnn-tutorial"))
RUNS_DIR = Path(os.environ.get("CNN_TUTORIAL_RUNS_DIR", DATA_DIR / "runs"))
BOOK_DATA = Path(__file__).parent / "data"

# One palette for the whole book.
BLUE, ORANGE, GREEN, RED, GREY = "#1f6f9f", "#e07a1f", "#2e7d4f", "#b23a48", "#8a94a3"
TEAL, VIOLET = "#2a8f8f", "#7a4fa8"  # second and third hue: orange stays reserved for "new in this step"
SLAB, SLAB_EDGE = "#c9d9e8", "#5b7c99"
NEW_FILL, NEW_EDGE = "#f9d3a9", ORANGE
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.alpha": 0.25, "figure.dpi": 110, "savefig.dpi": 110, "axes.titleweight": "bold",
})

def photo_figure(figure) -> None:
    """Make a figure that holds photos readable on a light and on a dark page: transparent, mid-grey text.

    Other figures are drawn on white and inverted by the stylesheet in dark mode; photos must not be inverted,
    so their cells carry the class `no-invert`.
    """
    import matplotlib.text
    figure.patch.set_alpha(0)
    for text in figure.findobj(matplotlib.text.Text):
        text.set_color("#8b93a1")


# --------------------------------------------------------------------------------------------- numbers


def read_steps(chapter: str) -> pd.DataFrame:
    """The step table of a chapter (`book/data/<chapter>_steps.csv`), one row per step, indexed by step name."""
    table = pd.read_csv(BOOK_DATA / f"{chapter}_steps.csv")
    text_columns = list(table.select_dtypes(exclude=["number", "bool"]).columns)
    table[text_columns] = table[text_columns].fillna("")  # the first step has no reference and no verdict
    return table.set_index("step", drop=False)


def read_final(chapter: str) -> pd.DataFrame:
    """The final validation and test numbers of a chapter (`book/data/<chapter>_final.csv`)."""
    return pd.read_csv(BOOK_DATA / f"{chapter}_final.csv").set_index("label_set")


def points(value: float) -> str:
    """A difference in percentage points with its sign, e.g. '+4.6'."""
    return f"{value:+.1f}"


VERDICT_WORDS = {"better": "better", "worse": "worse", "same": "same"}


def verdict_label(kept: bool) -> str:
    """The HTML label for a heading: Kept or Dropped."""
    return ('<span class="verdict verdict-kept">Kept</span>' if kept
            else '<span class="verdict verdict-dropped">Dropped</span>')


def result_strip(steps: pd.DataFrame, step: str, note: str = "") -> None:
    """Show the result of a step: the verdict first, then both label sets with the change vs the previous step."""
    row = steps.loc[step]
    parts = []
    for label_type in ("coarse", "fine"):
        difference, threshold = row[f"{label_type}_difference"], row[f"{label_type}_threshold"]
        verdict = row[f"{label_type}_verdict"]
        if verdict == "":  # the first step has nothing to compare with
            chance = {"coarse": 5, "fine": 1}[label_type]
            parts.append(f'<span class="metric">{label_type} labels: <b>{row[f"{label_type}_mean"]:.1f}%</b> '
                         f'(guessing gives {chance}%)</span>')
            continue
        css = {"better": "gain-up", "worse": "gain-down", "same": "gain-same"}[verdict]
        parts.append(
            f'<span class="metric">{label_type} labels: <b>{row[f"{label_type}_mean"]:.1f}%</b> '
            f'(<span class="{css}">{points(difference)} points, {verdict}</span>; '
            f'a change counts above ±{threshold:.1f})</span>')
    first = ""
    if row["coarse_verdict"] != "":
        first = f'<span class="strip-verdict"><span class="strip-label">Verdict</span>{verdict_label(bool(row["kept"]))}</span>'
    display(HTML('<div class="result-strip">' + first + "".join(parts) + (f" {note}" if note else "") + "</div>"))


LEGEND_ITEMS = (
    ('<span class="swatch swatch-new"></span>', "orange: new in this step"),
    ('<span class="swatch"></span>', "blue: the network under test"),
    ('<span class="swatch swatch-prev"></span>', "dashed grey: the previous network or curve"),
    ('<span class="swatch swatch-pair"><i class="tall"></i><i class="wide"></i></span>',
     "tall slab = big image; wide slab = many filters"),
    ('<span class="verdict verdict-kept">Kept</span>', "green: the change helped beyond the noise"),
    ('<span class="verdict verdict-dropped">Dropped</span>', "red: not shown to help"),
    ('<span class="verdict verdict-start">Start</span>', "blue: a reference point, not a tested change"),
    ('<span class="verdict verdict-start">Extra</span>', "blue: a result reported without a verdict"),
    ('<span class="verdict verdict-start">Demonstration</span>', "blue: a published result repeated here"),
    ('<span class="verdict verdict-start">Comparison</span>', "blue: a measurement with no keep or drop"),
    ('<span class="verdict verdict-start">Protocol</span>', "blue: a setting kept whatever the test said (epochs)"),
)


def legend_html() -> str:
    """The legend of the colours and diagrams of the book, as HTML (the home page and the chapter landing pages show it)."""
    items = "".join(f"<li>{mark}<span>{text}</span></li>" for mark, text in LEGEND_ITEMS)
    return f'<div class="legend"><div class="legend-title">How to read the figures</div><ul>{items}</ul></div>'


def legend() -> None:
    """Display the legend in the output of a Python cell."""
    display(HTML(legend_html()))


# --------------------------------------------------------------------------------------------- curves


def _history(experiment: str, label_type: str) -> dict:
    """Mean validation accuracy per epoch of an experiment, averaged over its seeds."""
    runs = sorted((RUNS_DIR / experiment / label_type).glob("seed_*/history.json"))
    if not runs:
        raise FileNotFoundError(f"no saved runs for {experiment}/{label_type} in {RUNS_DIR}")
    histories = [json.loads(path.read_text()) for path in runs]
    epochs = min(len(h["val_accuracy"]) for h in histories)
    return {key: np.mean([h[key][:epochs] for h in histories], axis=0) for key in histories[0]}


def curve_vs_previous(new: str, previous: str | None, new_name: str, previous_name: str = "before",
                      metric: str = "val_accuracy", title: str = "") -> None:
    """Validation accuracy per epoch of this step against the previous one, coarse and fine side by side."""
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), sharex=True)
    for axis, label_type in zip(axes, ("coarse", "fine")):
        if previous is not None:
            old = _history(previous, label_type)[metric] * 100
            axis.plot(np.arange(1, len(old) + 1), old, color=GREY, linestyle="--", linewidth=2, label=previous_name)
        current = _history(new, label_type)[metric] * 100
        axis.plot(np.arange(1, len(current) + 1), current, color=BLUE, linewidth=2.4, label=new_name)
        axis.set(title=f"{label_type} labels", xlabel="epoch", ylabel="validation accuracy (%)")
        axis.legend(loc="lower right", frameon=False)
    if title:
        figure.suptitle(title, fontweight="bold")
    figure.tight_layout()
    plt.show()


def annotated_curve(experiment: str, label_type: str = "coarse") -> None:
    """Train and validation accuracy of one experiment, with the overfitting gap marked."""
    history = _history(experiment, label_type)
    epochs = np.arange(1, len(history["accuracy"]) + 1)
    train, validation = history["accuracy"] * 100, history["val_accuracy"] * 100
    peak = int(np.argmax(validation))
    figure, axis = plt.subplots(figsize=(8.4, 4.2))
    axis.plot(epochs, train, color=ORANGE, linewidth=2.4, label="training accuracy")
    axis.plot(epochs, validation, color=BLUE, linewidth=2.4, label="validation accuracy")
    axis.fill_between(epochs, validation, train, where=epochs >= peak + 1, color=ORANGE, alpha=0.12)
    axis.annotate("the network starts to memorize:\nvalidation stops rising, then falls",
                  xy=(peak + 1, validation[peak]), xytext=(peak + 4, validation[peak] - 30),
                  arrowprops=dict(arrowstyle="->", color="#555"), fontsize=10)
    axis.annotate("the gap grows: it knows the training\nimages better and better",
                  xy=(len(epochs) - 3, (train[-3] + validation[-3]) / 2), xytext=(len(epochs) - 21, 58),
                  arrowprops=dict(arrowstyle="->", color="#555"), fontsize=10)
    axis.set(xlabel="epoch (one pass over the training images)", ylabel="accuracy (%)", ylim=(0, 100))
    axis.legend(loc="upper left", frameon=False)
    figure.tight_layout()
    plt.show()


# --------------------------------------------------------------------------------------------- network diagrams

BASELINE_CONFIG = {
    "widths": (16, 32), "convs_per_stage": 1, "head": "flatten", "batch_norm": False, "dropout_rate": 0.0,
    "learning_rate": 1e-3, "schedule": "constant", "augmentation": False, "label_smoothing": 0.0,
    "weight_decay": None,
}


def _network_nodes(config: dict) -> list[dict]:
    """The tensors of the network of a configuration, left to right, each with a tag to compare two networks."""
    nodes = [dict(tag="input", kind="slab", channels=3, size=32, label="image", sub="3 × 32 × 32")]
    size = 32
    for stage, width in enumerate(config["widths"]):
        for conv in range(config["convs_per_stage"]):
            op = "conv\n+ BN" if config["batch_norm"] else "conv"
            nodes.append(dict(tag=f"conv{stage}.{conv}:{width}:{config['batch_norm']}", kind="slab", channels=width,
                              size=size, label=op, sub=f"{width} × {size}²"))
        size //= 2
        nodes.append(dict(tag=f"pool{stage}:{width}", kind="slab", channels=width, size=size, label="pool",
                          sub=f"{width} × {size}²", light=True))
    channels = config["widths"][-1]
    if config["head"] == "flatten":
        nodes.append(dict(tag=f"flatten:{channels * size * size}", kind="vector", length=channels * size * size,
                          label="flatten", sub=f"{channels * size * size:,}"))
    else:
        nodes.append(dict(tag=f"gap:{channels}", kind="vector", length=channels, label="average", sub=f"{channels}"))
    nodes.append(dict(tag=f"dense:{config['dropout_rate']}", kind="vector", length=128,
                      label="dense" + ("\n+ dropout" if config["dropout_rate"] else ""), sub="128"))
    nodes.append(dict(tag="output", kind="vector", length=100, label="softmax", sub="K classes"))
    return nodes


WIDE_NODES = 13  # the chapter 1 networks have at most 13 tensors and keep their approved layout


def _tag_set_changed(config: dict, previous: dict | None) -> set[str]:
    """Tags of the tensors that are new or different compared with the previous network."""
    if previous is None:
        return set()
    old_tags = {node["tag"] for node in _network_nodes(previous)}
    return {node["tag"] for node in _network_nodes(config)} - old_tags


def _wide_sub(sub: str) -> str:
    """The size line under a block of a wide diagram: channels, then image size, on two lines."""
    return sub.replace(" × 32 × 32", "\n32²").replace(" × ", "\n")


def _wide_node_size(node: dict) -> tuple[float, float]:
    """(height, width) of a block in the wide layout."""
    if node["kind"] == "slab":
        return 0.55 + 1.55 * node["size"] / 32, 0.12 + 0.04 * np.sqrt(node["channels"])
    return 0.35 + 0.28 * np.log10(max(node["length"], 10)), 0.15


def _text_points(node: dict, label_size: float, sub_size: float) -> float:
    """Rough width in points of the widest text line under a block (about 0.62 of the font size per character)."""
    lines = [(line, label_size) for line in node["label"].split("\n")]
    lines += [(line, sub_size) for line in _wide_sub(node["sub"]).split("\n")]
    return max(len(line) * size * 0.62 for line, size in lines) + 3


def network_diagram(config: dict, previous: dict | None = None, title: str = "", note: str = "") -> None:
    """Draw the network as a row of slabs (feature maps) and bars (vectors); what changed from `previous` is orange.

    A network with more than `WIDE_NODES` tensors (four blocks of two convolutions) is drawn in a tighter layout
    with the sizes written compactly, so the labels do not touch.
    """
    nodes = _network_nodes(config)
    changed = _tag_set_changed(config, previous)
    wide = len(nodes) > WIDE_NODES
    figure, axis = plt.subplots(figsize=(8.6, 3.3 if wide else 3.0))
    axis.axis("off")
    axis.grid(False)
    x, centre_y = 0.0, 0.0
    gap, slot_minimum = (0.1, 0.5) if wide else (0.2, 0.62)
    label_size, sub_size = (8.6, 7.8) if wide else (8.2, 7.4)
    if wide:
        sizes = [_wide_node_size(node) for node in nodes]
        text_points = [_text_points(node, label_size, sub_size) for node in nodes]
        units_per_point = 0.0175  # the wide figure is about 10 axis units for 560 points of width
        for _ in range(6):  # slots hold their text; the unit shrinks or grows with the total width, so repeat
            slots = [max(width, slot_minimum, points * units_per_point) for (_, width), points in zip(sizes, text_points)]
            units_per_point = (sum(slots) + gap * (len(nodes) - 1)) / 560
    previous_end = None
    for index, node in enumerate(nodes):
        is_new = node["tag"] in changed
        fill, edge = (NEW_FILL, NEW_EDGE) if is_new else (SLAB, SLAB_EDGE)
        if node["kind"] == "slab":
            height = 0.55 + 1.55 * node["size"] / 32
            width = (0.12 + 0.04 * np.sqrt(node["channels"])) if wide else (0.14 + 0.055 * np.sqrt(node["channels"]))
            if node.get("light") and not is_new:
                fill = "#e4edf5"
        else:
            height = 0.35 + 0.28 * np.log10(max(node["length"], 10))
            width = 0.15 if wide else 0.17
        label, sub = node["label"], node["sub"]
        slot = slots[index] if wide else max(width, slot_minimum)
        if wide:
            sub = _wide_sub(sub)
        left = x + (slot - width) / 2
        axis.add_patch(Rectangle((left, centre_y - height / 2), width, height, facecolor=fill, edgecolor=edge,
                                 linewidth=1.6, linestyle="--" if "dropout" in node["label"] else "-", zorder=3))
        if previous_end is not None:
            axis.annotate("", xy=(left - 0.04, centre_y), xytext=(previous_end + 0.04, centre_y),
                          arrowprops=dict(arrowstyle="-|>", color="#9aa4b1", lw=1), zorder=1)
        previous_end = left + width
        axis.text(left + width / 2, centre_y - 1.28, label, ha="center", va="top", fontsize=label_size,
                  color=NEW_EDGE if is_new else "#333", fontweight="bold" if is_new else "normal", linespacing=1.1)
        axis.text(left + width / 2, centre_y - 1.28 - (0.62 if wide else 0.46), sub,
                  ha="center", va="top", fontsize=sub_size, color="#666")
        x += slot + gap
    axis.set_xlim(-0.1, x - gap + 0.1)
    axis.set_ylim(-2.3 - (0.4 if wide else 0), 1.25)
    if title:
        axis.set_title(title, loc="left", fontsize=11.5)
    if previous is None:
        footer = "tall slab = big image, wide slab = many filters."
    elif changed:
        footer = "tall slab = big image, wide slab = many filters.  Orange = new in this step."
    else:
        footer = "The network looks the same as before: this step changes how it is trained, not what it is made of."
    if wide:
        footer += "  Under each block: channels, then image size."
    axis.text(0, -2.25 - (0.35 if wide else 0), footer + (f"  {note}" if note else ""), fontsize=7.8, color="#666")
    figure.tight_layout()
    plt.show()


# --------------------------------------------------------------------------------------------- step helpers


def chain(steps: pd.DataFrame) -> dict:
    """The network of every step and the network it is compared with: {step: (config, reference_config)}.

    Replays the chain from the CSV: each step changes one entry of the current configuration, and the
    configuration becomes the new reference only when the step was kept.
    """
    import ast
    current = dict(BASELINE_CONFIG)
    result = {}
    for name, row in steps.iterrows():
        if row["change"] == "-":
            result[name] = (dict(current), None)
            continue
        new = {**current, **ast.literal_eval(row["change"])}
        result[name] = (new, dict(current))
        if row["kept"]:
            current = new
    return result


def show_step(steps: pd.DataFrame, configs: dict, step: str, title: str, previous_name: str | None = None) -> None:
    """The two pictures every step shows: the network with the change in orange, then the curve against the previous step."""
    config, reference = configs[step]
    network_diagram(config, reference, title=title)
    row = steps.loc[step]
    if row["reference"]:
        reference_row = steps[steps["experiment"] == row["reference"]].iloc[0]
        curve_vs_previous(row["experiment"], row["reference"], new_name=step.replace("_", " "),
                          previous_name=previous_name or reference_row["step"].replace("_", " "))


def acc(steps: pd.DataFrame, step: str, label_type: str) -> str:
    """Validation accuracy in percent with one decimal, for inline use in prose."""
    return f"{steps.loc[step, f'{label_type}_mean']:.1f}"


def pp(steps: pd.DataFrame, step: str, label_type: str) -> str:
    """Change against the reference in percentage points with a sign, for inline use in prose."""
    return points(steps.loc[step, f"{label_type}_difference"])


def parameters(steps: pd.DataFrame, step: str, label_type: str = "fine") -> str:
    """Parameter count with thousands separators, for inline use in prose."""
    return f"{steps.loc[step, f'parameters_{label_type}']:,}"


# --------------------------------------------------------------------------------------------- summary


def summary_plot(steps: pd.DataFrame) -> None:
    """Validation accuracy of every step, coarse and fine: filled marker = kept, hollow marker = dropped."""
    figure, axes = plt.subplots(2, 1, figsize=(8.6, 5.4), sharex=True)
    x = np.arange(len(steps))
    for axis, label_type in zip(axes, ("coarse", "fine")):
        means, stds = steps[f"{label_type}_mean"].to_numpy(), steps[f"{label_type}_std"].to_numpy()
        for position, mean, std, kept in zip(x, means, stds, steps["kept"]):
            axis.errorbar(position, mean, yerr=std, color=BLUE, capsize=3, linewidth=1.4, zorder=2)
            axis.plot(position, mean, "o", markersize=9, markeredgecolor=BLUE, markeredgewidth=2,
                      markerfacecolor=BLUE if kept else "white", zorder=3)
        axis.set(ylabel=f"{label_type} validation\naccuracy (%)")
    axes[1].set_xticks(x, [name.replace("_", "\n") for name in steps["step"]], fontsize=8)
    axes[0].plot([], [], "o", color=BLUE, label="kept")
    axes[0].plot([], [], "o", markerfacecolor="white", markeredgecolor=BLUE, markeredgewidth=2, label="dropped")
    axes[0].legend(loc="lower right", frameon=False)
    figure.tight_layout()
    plt.show()


def final_table(final: pd.DataFrame) -> None:
    """The final validation and test accuracy (mean ± std over seeds) as a small table."""
    names = {"coarse": "coarse labels (20 classes)", "fine": "fine labels (100 classes)",
             "fine_as_coarse": "100-class network, asked the 20-class question"}
    lines = ["| model | validation | test |", "|---|---|---|"]
    for key, name in names.items():
        row = final.loc[key]
        lines.append(f"| {name} | {row['validation_mean']:.1f} ± {row['validation_std']:.1f} % | "
                     f"{row['test_mean']:.1f} ± {row['test_std']:.1f} % |")
    display(Markdown("\n".join(lines)))


# --------------------------------------------------------------------------------------------- chain of the second pass (1.5-1.10)

START_CONFIG_15 = {
    "initialization": "glorot", "batch_norm": False, "optimizer": ("adam", 1e-3), "epochs": 40, "schedule": "constant",
    "size": ((32, 64, 128), 2), "weight_decay_shrink": None, "dropout_rate": 0.0, "cutout": None,
    "trivial_augment": False, "mixing": None, "ema_momentum": None,
}


def _diagram_config_15(config: dict) -> dict:
    """The configuration of the second pass of chapter 1 (sections 1.5-1.10) in the form `network_diagram` draws (only the network part matters)."""
    widths, convs = config["size"]
    return {**BASELINE_CONFIG, "widths": tuple(widths), "convs_per_stage": convs, "head": "gap",
            "batch_norm": config["batch_norm"], "dropout_rate": config["dropout_rate"]}


def chain15(steps: pd.DataFrame) -> dict:
    """Like `chain`, for the step table of the second pass: {step: (diagram config, reference diagram config)}.

    The second pass of chapter 1 starts from the final network of the first pass. Only network changes (size, batch normalization,
    dropout) alter the diagram; the other steps change how the network is trained, and the diagram says so.
    """
    import ast
    current = dict(START_CONFIG_15)
    result = {}
    for name, row in steps.iterrows():
        if row["change"] == "-":
            result[name] = (_diagram_config_15(current), None)
            continue
        new = {**current, **ast.literal_eval(row["change"])}
        result[name] = (_diagram_config_15(new), _diagram_config_15(current))
        if row["kept"]:
            current = new
    return result
