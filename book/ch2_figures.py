"""Figures, tables and number helpers for chapter 2 (book/c2-*.qmd). Nothing here trains a network.

Numbers come from `book/data/ch2_*.csv`; curves from the saved histories read through `bookkit._history`.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, Markdown, display
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path

import bookkit as bk
from bookkit import BLUE, BOOK_DATA, GREEN, GREY, NEW_EDGE, NEW_FILL, ORANGE, RED, SLAB, SLAB_EDGE

# The configurations of the chapter: (blocks per stage, base width), shortcuts, block form.
PLAIN20 = {"size": (3, 16), "residual": False, "preactivation": False}
PLAIN56 = {**PLAIN20, "size": (9, 16)}
RESNET20 = {**PLAIN20, "residual": True}
RESNET56 = {**RESNET20, "size": (9, 16)}
PREACT56 = {**RESNET56, "preactivation": True}
FINAL = {**RESNET20, "size": (3, 64)}
FINAL_TWIN = {**FINAL, "residual": False}
LIGHT = "#e4edf5"


# --------------------------------------------------------------------------------------------- numbers


def one_decimal(value: float) -> str:
    """Round half up to one decimal (85.05 becomes 85.1, as in the notebook prose; Python's own format gives 85.0)."""
    from decimal import ROUND_HALF_UP, Decimal
    return str(Decimal(str(round(float(value), 6))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def read_networks() -> pd.DataFrame:
    """One row per network of the chapter (`ch2_networks.csv`), indexed by name."""
    return pd.read_csv(BOOK_DATA / "ch2_networks.csv").set_index("name", drop=False)


def read_comparisons() -> pd.DataFrame:
    """The eight comparisons judged by the rule (`ch2_comparisons.csv`), indexed by id (A1 ... F)."""
    return pd.read_csv(BOOK_DATA / "ch2_comparisons.csv").set_index("id", drop=False)


def read_pilots() -> pd.DataFrame:
    """The size pilot (`ch2_pilots.csv`)."""
    return pd.read_csv(BOOK_DATA / "ch2_pilots.csv")


def read_speed() -> pd.Series:
    """The speed check (`ch2_speed.csv`) as a series indexed by item."""
    return pd.read_csv(BOOK_DATA / "ch2_speed.csv").set_index("item")["value"]


def read_final_table() -> pd.DataFrame:
    """The final numbers with the mirror average (`ch2_final.csv`)."""
    return pd.read_csv(BOOK_DATA / "ch2_final.csv")


def val(networks: pd.DataFrame, name: str, label_type: str) -> str:
    """Validation accuracy (mean of 3 seeds, no mirror average) in percent, one decimal."""
    return one_decimal(networks.loc[name, f"{label_type}_validation_mean"])


def train(networks: pd.DataFrame, name: str, label_type: str) -> str:
    """Accuracy on the training images as they are (no augmentation), percent, one decimal."""
    return one_decimal(networks.loc[name, f"{label_type}_train_mean"])


def params(networks: pd.DataFrame, name: str, label_type: str = "fine") -> str:
    """Parameter count with thousands separators."""
    return f"{networks.loc[name, f'parameters_{label_type}']:,}"


def millions(networks: pd.DataFrame, name: str) -> str:
    """Parameter count (fine labels) in millions, two decimals."""
    return f"{networks.loc[name, 'parameters_fine'] / 1e6:.2f}"


def seconds(networks: pd.DataFrame, name: str) -> str:
    """Seconds per epoch."""
    return f"{networks.loc[name, 'seconds_per_epoch']:.2f}"


def change(comparisons: pd.DataFrame, comparison: str, label_type: str) -> str:
    """Difference of a comparison in percentage points with a sign."""
    return bk.points(comparisons.loc[comparison, f"{label_type}_difference"])


def threshold(comparisons: pd.DataFrame, comparison: str, label_type: str) -> str:
    """The noise threshold of a comparison, one decimal."""
    return one_decimal(comparisons.loc[comparison, f'{label_type}_threshold'])


def final_value(final: pd.DataFrame, model: str, label_set: str, column: str = "validation_mean") -> str:
    """One number of `ch2_final.csv` in percent, one decimal (mirror average applied where the table says so)."""
    return one_decimal(final[(final["model"] == model) & (final["label_set"] == label_set)][column].iloc[0])


def gain(networks: pd.DataFrame, new: str, old: str, label_type: str) -> float:
    """Difference of two networks' validation means (no mirror average), in points."""
    column = f"{label_type}_validation_mean"
    return float(networks.loc[new, column] - networks.loc[old, column])


def points_text(value: float) -> str:
    """A difference in points with a sign and one decimal."""
    return bk.points(value)


def generalization_gap(networks: pd.DataFrame, name: str, label_type: str) -> float:
    """Clean training accuracy minus validation accuracy, in points."""
    return float(networks.loc[name, f"{label_type}_train_mean"] - networks.loc[name, f"{label_type}_validation_mean"])


def comparison_strip(comparisons: pd.DataFrame, comparison: str, badge: str = "", note: str = "") -> None:
    """The one-line result of a comparison in the style of `bk.result_strip`, built from `ch2_comparisons.csv`.

    `badge` is "Kept" or "Dropped" for a step of the chain, empty for a demonstration or a diagnosis.
    """
    row = comparisons.loc[comparison]
    parts = []
    for label_type in ("coarse", "fine"):
        verdict = row[f"{label_type}_verdict"]
        css = {"better": "gain-up", "worse": "gain-down", "same": "gain-same"}[verdict]
        parts.append(
            f'<span class="metric">{label_type} labels: <b>{one_decimal(row[f"{label_type}_mean"])}%</b> '
            f'(<span class="{css}">{bk.points(row[f"{label_type}_difference"])} points, {verdict}</span> '
            f'against {one_decimal(row[f"{label_type}_reference_mean"])}%; a change counts above ±{one_decimal(row[f"{label_type}_threshold"])})</span>')
    if badge:
        parts.append(f'<span class="metric">{bk.verdict_label(badge == "Kept")}</span>')
    display(HTML('<div class="result-strip">' + "".join(parts) + (f" {note}" if note else "") + "</div>"))


# --------------------------------------------------------------------------------------------- tables


def starting_loss_table() -> None:
    """The starting loss of the three networks of 56 layers: mean (lowest to highest) over four seeds."""
    table = pd.read_csv(BOOK_DATA / "ch2_starting_losses.csv")
    lines = ["| network | mode | 20 classes (ln 20 = 3.00) | 100 classes (ln 100 = 4.61) |", "|---|---|---|---|"]
    for (network, mode), group in table.groupby(["network", "mode"], sort=False):
        cells = []
        for label_set in ("coarse", "fine"):
            row = group[group["label_set"] == label_set].iloc[0]
            cells.append(f"{row['mean']:.2f} ({row['min']:.2f} to {row['max']:.2f})")
        lines.append(f"| {network} | {mode} | {cells[0]} | {cells[1]} |")
    display(Markdown("\n".join(lines)))


def networks_table(networks: pd.DataFrame) -> None:
    """Layers, parameters, speed and validation accuracy of every network of the chapter."""
    lines = ["| network | layers | parameters | seconds per epoch | validation, coarse | validation, fine |",
             "|---|---|---|---|---|---|"]
    readable = {"plain20": "plain 20", "plain56": "plain 56", "resnet20": "residual 20", "resnet56": "residual 56",
                "chapter 1.5 final": "chapter 1, final network", "preactivation": "pre-activation 56", "size": "residual 3 × 64 (final)", "final plain twin": "plain twin 3 × 64"}
    for name, row in networks.iterrows():
        layers = "8 conv + 2 dense" if name.startswith("chapter 1.5") else row["layers"]
        lines.append(f"| {readable.get(name, name)} | {layers} | {row['parameters_fine']:,} | {row['seconds_per_epoch']:.2f} | "
                     f"{one_decimal(row['coarse_validation_mean'])} ± {one_decimal(row['coarse_validation_std'])} % | "
                     f"{one_decimal(row['fine_validation_mean'])} ± {one_decimal(row['fine_validation_std'])} % |")
    display(Markdown("\n".join(lines)))


def comparisons_table(comparisons: pd.DataFrame, ids: list[str]) -> None:
    """The comparisons judged by the rule, one row each: the change and its verdict on both label sets."""
    lines = ["| comparison | coarse labels | fine labels |", "|---|---|---|"]
    for key in ids:
        row = comparisons.loc[key]
        cells = [f"{bk.points(row[f'{kind}_difference'])} points ({row[f'{kind}_verdict']}, counts above ±{one_decimal(row[f'{kind}_threshold'])})"
                 for kind in ("coarse", "fine")]
        lines.append(f"| {row['change']} | {cells[0]} | {cells[1]} |")
    display(Markdown("\n".join(lines)))


def training_table(networks: pd.DataFrame, names: list[str], readable: dict[str, str]) -> None:
    """Accuracy on the training images as they are, against validation accuracy, for some networks."""
    lines = ["| network | training, coarse | validation, coarse | training, fine | validation, fine |", "|---|---|---|---|---|"]
    for name in names:
        lines.append(f"| {readable[name]} | {train(networks, name, 'coarse')} % | {val(networks, name, 'coarse')} % | "
                     f"{train(networks, name, 'fine')} % | {val(networks, name, 'fine')} % |")
    display(Markdown("\n".join(lines)))


def pilot_table(pilots: pd.DataFrame) -> None:
    """The size pilot as a table: parameters, speed and fine validation accuracy of each candidate."""
    lines = ["| blocks × base width | parameters | seconds per epoch | fine validation (one seed) |", "|---|---|---|---|"]
    for _, row in pilots[pilots["tool"] == "size"].iterrows():
        blocks, width = row["candidate"].split("x")
        lines.append(f"| {blocks} × {width}{' (picked)' if row['picked'] else ''} | {row['parameters']:,} | "
                     f"{row['seconds_per_epoch']:.2f} | {one_decimal(row['fine_validation'])} % |")
    display(Markdown("\n".join(lines)))


def final_test_table(final: pd.DataFrame) -> None:
    """Validation (with the mirror average) and test accuracy of the tutorial's networks, coarse and fine."""
    def number(model: str, label_set: str, column: str) -> str:
        rows = final[(final["model"] == model) & (final["label_set"] == label_set)]
        value = rows[column].iloc[0] if len(rows) else np.nan
        return "–" if pd.isna(value) else f"{one_decimal(value)} %"

    entries = [("chapter 1, first network (no mirror average)", "chapter 1 final", "coarse", "fine"),
               ("chapter 1, final network", "chapter 1.5 final", "coarse", "fine"),
               ("chapter 1, final network, ensemble of 3 seeds", "chapter 1.5 final", "coarse_ensemble", "fine_ensemble"),
               ("chapter 2, residual network", "chapter 2 final", "coarse", "fine"),
               ("chapter 2, ensemble of 3 seeds", "chapter 2 final", "coarse_ensemble", "fine_ensemble")]
    lines = ["| network | coarse, validation | coarse, test | fine, validation | fine, test |", "|---|---|---|---|---|"]
    for name, model, coarse, fine in entries:
        lines.append(f"| {name} | {number(model, coarse, 'validation_mean')} | {number(model, coarse, 'test_mean')} | "
                     f"{number(model, fine, 'validation_mean')} | {number(model, fine, 'test_mean')} |")
    display(Markdown("\n".join(lines)))


# --------------------------------------------------------------------------------------------- curves


def curve_vs(new: str, previous: str | None, new_name: str, previous_name: str, metric: str = "val_accuracy",
             title: str = "") -> None:
    """Accuracy per epoch of an experiment against another, coarse and fine side by side.

    `metric` is "val_accuracy" (images without augmentation) or "accuracy" (the augmented training images).
    """
    label = "validation accuracy (%)" if metric == "val_accuracy" else "training accuracy (%, augmented images)"
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharex=True)
    for axis, label_type in zip(axes, ("coarse", "fine")):
        if previous is not None:
            old = bk._history(previous, label_type)[metric] * 100
            axis.plot(np.arange(1, len(old) + 1), old, color=GREY, linestyle="--", linewidth=2, label=previous_name)
        current = bk._history(new, label_type)[metric] * 100
        axis.plot(np.arange(1, len(current) + 1), current, color=BLUE, linewidth=2.4, label=new_name)
        axis.set(title=f"{label_type} labels", xlabel="epoch", ylabel=label)
        axis.legend(loc="lower right", frameon=False)
    if title:
        figure.suptitle(title, fontweight="bold")
    figure.tight_layout()
    plt.show()


def square_curves(metric: str = "val_accuracy") -> None:
    """The four networks of the square in one picture: dashed = plain, solid = with shortcuts."""
    series = [("02_plain20", "plain 20", GREY, "--"), ("02_plain56", "plain 56", RED, "--"),
              ("02_resnet20", "residual 20", BLUE, "-"), ("02_resnet56", "residual 56", GREEN, "-")]
    label = "validation accuracy (%)" if metric == "val_accuracy" else "training accuracy (%, augmented images)"
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharex=True)
    for axis, label_type in zip(axes, ("coarse", "fine")):
        for experiment, name, colour, style in series:
            curve = bk._history(experiment, label_type)[metric] * 100
            axis.plot(np.arange(1, len(curve) + 1), curve, color=colour, linestyle=style, linewidth=2, label=name)
        axis.set(title=f"{label_type} labels", xlabel="epoch", ylabel=label)
    axes[0].legend(loc="lower right", frameon=False, fontsize=8.5)
    figure.tight_layout()
    plt.show()


# --------------------------------------------------------------------------------------------- network diagrams

STAGE_HEIGHTS = (1.7, 1.2, 0.8)  # the maps shrink from 32 to 16 to 8 pixels: the blocks get shorter
STAGE_SIZES = (32, 16, 8)


def _arrow(axis, x_from: float, x_to: float, y: float = 0.0) -> None:
    axis.annotate("", xy=(x_to, y), xytext=(x_from, y), arrowprops=dict(arrowstyle="-|>", color="#9aa4b1", lw=1), zorder=1)


def _shortcut(axis, left: float, right: float, top: float, colour: str, dashed: bool) -> None:
    """One shortcut arc over a block, from the block's input to its output."""
    path = Path([(left, top), ((left + right) / 2, top + 0.6), (right, top)], [Path.MOVETO, Path.CURVE3, Path.CURVE3])
    axis.add_patch(PathPatch(path, facecolor="none", edgecolor=colour, linewidth=1.5,
                             linestyle=(0, (3, 2)) if dashed else "-", zorder=2))
    axis.plot([right], [top], marker="o", markersize=3.5, color=colour, zorder=4)


def resnet_diagram(config: dict, previous: dict | None = None, title: str = "", note: str = "") -> None:
    """The residual network of a configuration: stem, three stages of blocks, shortcut arcs, head.

    What differs from `previous` is orange: the blocks when the size or the block form changed, the arcs when
    shortcuts were added.
    """
    blocks, width = config["size"]
    size_changed = previous is not None and previous["size"] != config["size"]
    form_changed = previous is not None and previous["preactivation"] != config["preactivation"]
    shortcut_changed = previous is not None and previous["residual"] != config["residual"]
    new_blocks = size_changed or form_changed
    block_fill, block_edge = (NEW_FILL, NEW_EDGE) if new_blocks else (SLAB, SLAB_EDGE)
    arc_colour = ORANGE if shortcut_changed else BLUE

    figure, axis = plt.subplots(figsize=(8.6, 3.3))
    axis.axis("off")
    axis.grid(False)
    x, gap, stage_width = 0.0, 0.3, 4.4

    def small_slab(label: str, sub: str, height: float = STAGE_HEIGHTS[0], light: bool = False, new: bool = False) -> None:
        nonlocal x
        fill, edge = (NEW_FILL, NEW_EDGE) if new else (LIGHT if light else SLAB, SLAB_EDGE)
        axis.add_patch(Rectangle((x, -height / 2), 0.32, height, facecolor=fill, edgecolor=edge, linewidth=1.6, zorder=3))
        axis.text(x + 0.16, -1.05, label, ha="center", va="top", fontsize=8.2, color="#333", linespacing=1.1)
        axis.text(x + 0.16, -1.05 - 0.5, sub, ha="center", va="top", fontsize=7.4, color="#666")
        x += 0.32

    small_slab("image", "3 × 32²")
    _arrow(axis, x + 0.02, x + 0.78)
    x += 0.8
    small_slab("stem\nconv", f"{width} × 32²", new=size_changed)
    for stage in range(3):
        _arrow(axis, x + 0.02, x + gap - 0.04)
        x += gap
        height, side, filters = STAGE_HEIGHTS[stage], STAGE_SIZES[stage], width * 2 ** stage
        block_gap = 0.07
        block_width = (stage_width - block_gap * (blocks + 1)) / blocks
        for block in range(blocks):
            left = x + block_gap + block * (block_width + block_gap)
            axis.add_patch(FancyBboxPatch((left, -height / 2), block_width, height, boxstyle="round,pad=0,rounding_size=0.05",
                                          facecolor=block_fill, edgecolor=block_edge, linewidth=1.5, zorder=3))
            if blocks <= 4:
                axis.text(left + block_width / 2, 0, "conv\nconv", ha="center", va="center", fontsize=8, color="#333", zorder=5)
            if block > 0:
                _arrow(axis, left - block_gap + 0.01, left - 0.01)
            if config["residual"]:
                _shortcut(axis, left - block_gap / 2, left + block_width + block_gap / 2, height / 2 + 0.03,
                          arc_colour, dashed=(stage > 0 and block == 0))
        centre = x + stage_width / 2
        label_colour = NEW_EDGE if size_changed else "#333"
        axis.text(centre, -1.05, f"stage {stage + 1}: {blocks} blocks", ha="center", va="top", fontsize=8.2,
                  color=label_colour, fontweight="bold" if size_changed else "normal")
        axis.text(centre, -1.05 - 0.5, f"{filters} filters, {side} × {side} maps", ha="center", va="top", fontsize=7.6, color="#666")
        x += stage_width
    _arrow(axis, x + 0.02, x + gap - 0.04)
    x += gap
    for label, sub, length in (("average", f"{width * 4}", 0.9), ("dense\nsoftmax", "K classes", 1.1)):
        axis.add_patch(Rectangle((x, -length / 2), 0.2, length, facecolor=SLAB, edgecolor=SLAB_EDGE, linewidth=1.6, zorder=3))
        axis.text(x + 0.1, -1.05, label, ha="center", va="top", fontsize=8.2, color="#333", linespacing=1.1)
        axis.text(x + 0.1, -1.05 - 0.5, sub, ha="center", va="top", fontsize=7.4, color="#666")
        x += 0.2
        if label == "average":
            _arrow(axis, x + 0.02, x + 0.78)
            x += 0.8
    axis.set_xlim(-0.1, x + 0.2)
    axis.set_ylim(-2.35, 1.95)
    if title:
        axis.set_title(title, loc="left", fontsize=11.5)
    if previous is None:
        footer = "Each box is a block of two convolutions."
    elif new_blocks or shortcut_changed:
        footer = "Each box is a block of two convolutions.  Orange = new in this step."
    else:
        footer = "Each box is a block of two convolutions."
    if config["residual"]:
        footer += "  Arcs = shortcuts (dashed where the size changes)."
    else:
        footer += "  No shortcuts: the signal crosses every convolution."
    axis.text(0, -2.3, footer + (f"  {note}" if note else ""), fontsize=7.8, color="#666")
    figure.tight_layout()
    plt.show()


def show_resnet_step(title: str, config: dict, previous: dict | None, experiment: str, previous_experiment: str | None,
                     new_name: str, previous_name: str, metric: str = "val_accuracy") -> None:
    """The two pictures of a step: the network with its change in orange, then the curve against the previous network."""
    resnet_diagram(config, previous, title=title)
    if previous_experiment is not None:
        curve_vs(experiment, previous_experiment, new_name, previous_name, metric=metric)


def reference_diagram(title: str) -> None:
    """The final network of chapter 1: four stages of two convolutions with batch normalization and max pooling, then
    global average pooling and two dense layers."""
    figure, axis = plt.subplots(figsize=(8.6, 3.0))
    axis.axis("off")
    axis.grid(False)
    x = 0.0

    def slab(height: float, label: str, sub: str, fill: str = SLAB, width: float = 0.3) -> None:
        nonlocal x
        axis.add_patch(Rectangle((x, -height / 2), width, height, facecolor=fill, edgecolor=SLAB_EDGE, linewidth=1.6, zorder=3))
        x += width

    def arrow(length: float = 0.25) -> None:
        nonlocal x
        _arrow(axis, x + 0.02, x + length - 0.03)
        x += length

    slab(1.7, "", "")
    for stage, (filters, side) in enumerate(zip((64, 128, 256, 512), (32, 16, 8, 4))):
        arrow()
        height = 0.55 + 1.15 * side / 32
        start = x
        slab(height, "", "")
        x += 0.1
        slab(height, "", "")
        x += 0.1
        slab(height * 0.8, "", "", fill=LIGHT, width=0.22)
        axis.text((start + x) / 2, -1.05, f"stage {stage + 1}\n2 conv + BN, pool", ha="center", va="top", fontsize=8.2, color="#333",
                  linespacing=1.1)
        axis.text((start + x) / 2, -1.05 - 0.6, f"{filters} filters, {side} × {side}", ha="center", va="top", fontsize=7.6, color="#666")
    arrow()
    for label, sub, length in (("average", "512", 0.9), ("dense", "128", 0.9), ("softmax", "K classes", 1.1)):
        axis.add_patch(Rectangle((x, -length / 2), 0.2, length, facecolor=SLAB, edgecolor=SLAB_EDGE, linewidth=1.6, zorder=3))
        axis.text(x + 0.1, -1.05, label, ha="center", va="top", fontsize=8.2, color="#333")
        axis.text(x + 0.1, -1.05 - 0.4, sub, ha="center", va="top", fontsize=7.6, color="#666")
        x += 0.2
        if label != "softmax":
            arrow(0.5)
    axis.set_xlim(-0.1, x + 0.2)
    axis.set_ylim(-2.2, 1.2)
    axis.set_title(title, loc="left", fontsize=11.5)
    figure.tight_layout()
    plt.show()


# --------------------------------------------------------------------------------------------- teaching illustrations

BLOCK_ROWS = {
    "plain": ("A plain block: the signal crosses both convolutions",
              ["conv", "BN", "ReLU", "conv", "BN", "ReLU"], False),
    "residual": ("A residual block: the input is added to the output of the two convolutions",
                 ["conv", "BN", "ReLU", "conv", "BN", "+", "ReLU"], True),
    "preactivation": ("A pre-activation block: BN and ReLU come before each convolution, nothing follows the addition",
                      ["BN", "ReLU", "conv", "BN", "ReLU", "conv", "+"], True),
}


def block_diagram(kinds: tuple[str, ...]) -> None:
    """Blocks as rows of boxes, with the shortcut as an arc around the convolutions.

    Against a plain block, the shortcut and the addition are orange; against a residual block, the moved BN and
    ReLU boxes of the pre-activation block are orange.
    """
    figure, axes = plt.subplots(len(kinds), 1, figsize=(8.6, 1.6 * len(kinds) + 0.2))
    axes = np.atleast_1d(axes)
    for axis, kind in zip(axes, kinds):
        title, tokens, shortcut = BLOCK_ROWS[kind]
        axis.axis("off")
        axis.grid(False)
        box_width, box_gap = 0.74, 0.3
        x = 0.0
        centres = []
        # the input and output markers
        axis.add_patch(Circle((x + 0.2, 0), 0.2, facecolor="white", edgecolor="#555", linewidth=1.4, zorder=3))
        axis.text(x + 0.2, 0, "x", ha="center", va="center", fontsize=9)
        input_x = x + 0.2
        x += 0.4 + box_gap
        for token in tokens:
            if token == "+":
                new = shortcut and "plain" in kinds
                axis.add_patch(Circle((x + 0.22, 0), 0.22, facecolor=NEW_FILL if new else "white",
                                      edgecolor=NEW_EDGE if new else "#555", linewidth=1.6, zorder=3))
                axis.text(x + 0.22, 0, "+", ha="center", va="center", fontsize=12, fontweight="bold")
                centres.append(x + 0.22)
                _arrow(axis, x - box_gap + 0.02, x - 0.01)
                x += 0.44 + box_gap
                continue
            moved = kind == "preactivation" and "residual" in kinds and token in ("BN", "ReLU")
            fill = NEW_FILL if moved else (SLAB if token == "conv" else LIGHT)
            edge = NEW_EDGE if moved else SLAB_EDGE
            axis.add_patch(FancyBboxPatch((x, -0.26), box_width, 0.52, boxstyle="round,pad=0,rounding_size=0.06",
                                          facecolor=fill, edgecolor=edge, linewidth=1.5, zorder=3))
            axis.text(x + box_width / 2, 0, token, ha="center", va="center", fontsize=9)
            _arrow(axis, x - box_gap + 0.02 if centres or x > 0.7 else input_x + 0.22, x - 0.01)
            centres.append(x + box_width / 2)
            x += box_width + box_gap
        axis.add_patch(Circle((x + 0.2 - box_gap + 0.02, 0), 0.2, facecolor="white", edgecolor="#555", linewidth=1.4, zorder=3))
        axis.text(x + 0.2 - box_gap + 0.02, 0, "out", ha="center", va="center", fontsize=7.6)
        _arrow(axis, x - box_gap + 0.03, x - box_gap + 0.0)
        end_x = x + 0.2 - box_gap + 0.02
        if shortcut:
            colour = ORANGE if "plain" in kinds else BLUE
            plus_x = centres[tokens.index("+")]
            path = Path([(input_x, 0.22), (input_x, 0.95), ((input_x + plus_x) / 2, 0.95), (plus_x, 0.95), (plus_x, 0.24)],
                        [Path.MOVETO, Path.LINETO, Path.LINETO, Path.LINETO, Path.LINETO])
            axis.add_patch(PathPatch(path, facecolor="none", edgecolor=colour, linewidth=2.2, zorder=2))
            axis.annotate("", xy=(plus_x, 0.24), xytext=(plus_x, 0.7), arrowprops=dict(arrowstyle="-|>", color=colour, lw=2))
            axis.text((input_x + plus_x) / 2, 1.05, "shortcut: the input is carried over unchanged", ha="center", va="bottom",
                      fontsize=8.2, color=colour if "plain" in kinds else "#333")
        axis.set_xlim(-0.2, end_x + 0.3)
        axis.set_ylim(-0.45, 1.4 if shortcut else 0.5)
        axis.set_title(title, loc="left", fontsize=10, pad=2)
    figure.tight_layout()
    plt.show()


def option_a_figure() -> None:
    """The shortcut where a stage halves the size and doubles the filters (option A): keep every second pixel, add zeros."""
    grid = np.arange(16).reshape(4, 4)
    kept = grid[1::2, 1::2]
    figure, axis = plt.subplots(figsize=(8.6, 3.0))
    axis.axis("off")
    axis.set_xlim(0, 21)
    axis.set_ylim(-1.6, 5.4)

    def draw(values, x0, y0, fills, cell=0.9):
        rows, columns = values.shape
        for r in range(rows):
            for c in range(columns):
                axis.add_patch(Rectangle((x0 + c * cell, y0 - (r + 1) * cell), cell, cell, facecolor=fills[r][c],
                                         edgecolor=SLAB_EDGE, linewidth=1))
                axis.text(x0 + (c + 0.5) * cell, y0 - (r + 0.5) * cell, f"{values[r, c]:g}", ha="center", va="center", fontsize=9)

    fills = [[NEW_FILL if (r % 2 == 1 and c % 2 == 1) else SLAB for c in range(4)] for r in range(4)]
    axis.text(0, 4.9, "input: 1 filter, 4 × 4", fontsize=9, fontweight="bold")
    draw(grid, 0, 4.5, fills)
    axis.annotate("", xy=(6.6, 2.7), xytext=(4.1, 2.7), arrowprops=dict(arrowstyle="-|>", color="#555"))
    axis.text(5.35, 3.15, "keep every\nsecond pixel", ha="center", fontsize=8.5, color="#444")
    axis.text(7.0, 4.9, "after: 2 × 2", fontsize=9, fontweight="bold")
    draw(kept, 7.0, 4.5, [[NEW_FILL] * 2] * 2)
    axis.annotate("", xy=(11.8, 3.4), xytext=(9.1, 3.4), arrowprops=dict(arrowstyle="-|>", color="#555"))
    axis.text(10.45, 3.85, "append as many\nzero filters", ha="center", fontsize=8.5, color="#444")
    axis.text(12.3, 4.9, "output: 2 filters, 2 × 2", fontsize=9, fontweight="bold")
    draw(kept, 12.3, 4.5, [[NEW_FILL] * 2] * 2)
    draw(np.zeros((2, 2), dtype=int), 15.0, 4.5, [["#eef1f5"] * 2] * 2)
    axis.text(12.3, 2.1, "copied pixels", fontsize=8.5, color="#444")
    axis.text(15.0, 2.1, "zeros", fontsize=8.5, color="#444")
    axis.text(0, -0.5, "No weights are learned here. The output has the shape of a block that halves the size and\n"
                       "doubles the filters, so the addition works.", fontsize=8.5, color="#444")
    figure.tight_layout()
    plt.show()


def size_pilot_bars(pilots: pd.DataFrame) -> None:
    """The size pilot: fine validation accuracy of each (blocks, width) candidate, with its parameters and speed."""
    candidates = pilots[pilots["tool"] == "size"]
    figure, axis = plt.subplots(figsize=(8.4, 3.2))
    positions = np.arange(len(candidates))
    colours = [ORANGE if picked else BLUE for picked in candidates["picked"]]
    bars = axis.bar(positions, candidates["fine_validation"], color=colours, width=0.55, zorder=3)
    for bar, (_, row) in zip(bars, candidates.iterrows()):
        axis.text(bar.get_x() + bar.get_width() / 2, row["fine_validation"] + 0.2,
                  f"{one_decimal(row['fine_validation'])}%", ha="center", fontsize=9, fontweight="bold")
        axis.text(bar.get_x() + bar.get_width() / 2, 70.6, f"{row['parameters'] / 1e6:.2f}M parameters\n{row['seconds_per_epoch']:.1f} s per epoch",
                  ha="center", fontsize=8, color="white", va="bottom")
    axis.set_xticks(positions, [f"{name.split('x')[0]} blocks,\nbase width {name.split('x')[1]}" for name in candidates["candidate"]], fontsize=8.5)
    axis.set(ylabel="fine validation accuracy (%)", ylim=(70, 81), title="Size pilot: one seed, fine labels, residual network")
    axis.grid(axis="x", visible=False)
    figure.tight_layout()
    plt.show()


def summary_networks(networks: pd.DataFrame) -> None:
    """Validation accuracy of every network, coarse and fine, with the seed spread; the filled dot is the chain's kept step."""
    order = ["chapter 1.5 final", "plain20", "plain56", "resnet20", "resnet56", "preactivation", "size", "final plain twin"]
    names = {"chapter 1.5 final": "chapter 1\nfinal", "plain20": "plain 20", "plain56": "plain 56", "resnet20": "residual\n20",
             "resnet56": "residual\n56", "preactivation": "pre-\nactivation\n56", "size": "residual\n3 × 64\n(final)", "final plain twin": "plain twin\n3 × 64"}
    figure, axes = plt.subplots(2, 1, figsize=(8.6, 5.2), sharex=True)
    for axis, label_type in zip(axes, ("coarse", "fine")):
        for position, name in enumerate(order):
            row = networks.loc[name]
            kept = name == "size"
            axis.errorbar(position, row[f"{label_type}_validation_mean"], yerr=row[f"{label_type}_validation_std"], color=BLUE,
                          capsize=3, linewidth=1.4, zorder=2)
            axis.plot(position, row[f"{label_type}_validation_mean"], "o", markersize=9, markeredgecolor=BLUE, markeredgewidth=2,
                      markerfacecolor=BLUE if kept else "white", zorder=3)
        axis.set(ylabel=f"{label_type} validation\naccuracy (%)")
    axes[1].set_xticks(range(len(order)), [names[name] for name in order], fontsize=8)
    axes[0].plot([], [], "o", color=BLUE, label="kept step of the chapter")
    axes[0].plot([], [], "o", markerfacecolor="white", markeredgecolor=BLUE, markeredgewidth=2,
                 label="demonstration, dropped step, reference or diagnosis")
    axes[0].legend(loc="lower right", frameon=False, fontsize=8)
    figure.tight_layout()
    plt.show()
