"""Figures, tables and number helpers for chapter 3 (book/c3-*.qmd). Nothing here trains a network.

Numbers come from `book/data/ch3_*.csv`; curves from the saved histories read through `bookkit._history`.
The helpers that chapter 2 already has (rounding, comparison strips, curves against a reference) are imported from there.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from matplotlib.patches import FancyBboxPatch, Rectangle

import bookkit as bk
from bookkit import BLUE, BOOK_DATA, GREY, NEW_EDGE, NEW_FILL, ORANGE, SLAB, SLAB_EDGE
from ch2_figures import change, comparison_strip, curve_vs, final_value, one_decimal, threshold  # noqa: F401 (used by the pages)

LIGHT = "#e4edf5"
FROZEN_FILL, FROZEN_EDGE = "#eceff3", "#9aa4b1"


# --------------------------------------------------------------------------------------------- numbers


def read_networks() -> pd.DataFrame:
    """One row per network of the chapter (`ch3_networks.csv`), indexed by name."""
    return pd.read_csv(BOOK_DATA / "ch3_networks.csv").set_index("name", drop=False)


def read_comparisons() -> pd.DataFrame:
    """The comparisons judged by the rule (`ch3_comparisons.csv`), indexed by id (S1, 2, 3, 4, C, F)."""
    return pd.read_csv(BOOK_DATA / "ch3_comparisons.csv", dtype={"id": str}).set_index("id", drop=False)


def read_pilots() -> pd.DataFrame:
    """The three pilots (`ch3_pilots.csv`): image size, learning rate, learning rate of the control."""
    return pd.read_csv(BOOK_DATA / "ch3_pilots.csv", dtype={"candidate": str})


def read_final() -> pd.DataFrame:
    """The final numbers with the mirror average (`ch3_final.csv`)."""
    return pd.read_csv(BOOK_DATA / "ch3_final.csv")


def read_long_control() -> pd.DataFrame:
    """The two long controls (`ch3_long_control.csv`), indexed by label set."""
    return pd.read_csv(BOOK_DATA / "ch3_long_control.csv").set_index("label_set")


def read_table() -> pd.DataFrame:
    """The table of the whole book (`ch3_tutorial_table.csv`), indexed by network."""
    return pd.read_csv(BOOK_DATA / "ch3_tutorial_table.csv").set_index("network", drop=False)


def val(networks: pd.DataFrame, name: str, label_type: str) -> str:
    """Validation accuracy (mean of 3 seeds, no mirror average) in percent, one decimal."""
    return one_decimal(networks.loc[name, f"{label_type}_validation_mean"])


def params(networks: pd.DataFrame, name: str, label_type: str = "fine") -> str:
    """Parameter count with thousands separators."""
    return f"{networks.loc[name, f'parameters_{label_type}']:,}"


def millions(networks: pd.DataFrame, name: str) -> str:
    """Parameter count (fine labels) in millions, one decimal."""
    return one_decimal(networks.loc[name, "parameters_fine"] / 1e6)


def seconds(networks: pd.DataFrame, name: str) -> str:
    """Seconds per epoch, one decimal."""
    return one_decimal(networks.loc[name, "seconds_per_epoch"])


def pilot_value(pilots: pd.DataFrame, tool: str, candidate: str, column: str = "fine_validation") -> float:
    """One number of a pilot row."""
    return float(pilots[(pilots["tool"] == tool) & (pilots["candidate"] == candidate)][column].iloc[0])


def pilot_accuracy(pilots: pd.DataFrame, tool: str, candidate: str) -> str:
    """Fine validation accuracy of one pilot candidate, percent, one decimal."""
    return one_decimal(pilot_value(pilots, tool, candidate))


def pilot_seconds(pilots: pd.DataFrame, tool: str, candidate: str) -> str:
    """Seconds per epoch of one pilot candidate, one decimal."""
    return one_decimal(pilot_value(pilots, tool, candidate, "seconds_per_epoch"))


def pilot_gain(pilots: pd.DataFrame, tool: str, new: str, old: str) -> str:
    """Difference of two pilot candidates in points, one decimal, no sign."""
    return one_decimal(pilot_value(pilots, tool, new) - pilot_value(pilots, tool, old))


def long_value(long: pd.DataFrame, label_set: str, column: str) -> str:
    """One number of the long control in percent, one decimal."""
    return one_decimal(long.loc[label_set, column])


def long_gap(long: pd.DataFrame, networks: pd.DataFrame, label_set: str) -> str:
    """How far the long control ends below the pretrained network's 10 epochs, in points."""
    return one_decimal(networks.loc["two_speeds", f"{label_set}_validation_mean"] - long.loc[label_set, "scratch_long_validation"])


def test_gain(final: pd.DataFrame, label_set: str, signed: bool = True) -> str:
    """Test accuracy of chapter 3's network minus chapter 2's, in points, one decimal."""
    def test(model: str) -> float:
        return float(final[(final["model"] == model) & (final["label_set"] == label_set)]["test_mean"].iloc[0])
    gain = test("chapter 3 final") - test("chapter 2 final")
    return bk.points(gain) if signed else one_decimal(gain)


def minutes(table: pd.DataFrame, network: str) -> str:
    """Minutes of the epochs of one network of the table of the whole book: seconds per epoch times epochs, rounded like every number."""
    return one_decimal(table.loc[network, "seconds_per_epoch"] * table.loc[network, "epochs"] / 60)


def ratio(first: float, second: float) -> str:
    """first / second with one decimal."""
    return one_decimal(first / second)


# --------------------------------------------------------------------------------------------- diagrams of the ResNet-50


def _arrow(axis, x_from: float, x_to: float, y: float = 0.0) -> None:
    axis.annotate("", xy=(x_to, y), xytext=(x_from, y), arrowprops=dict(arrowstyle="-|>", color="#9aa4b1", lw=1), zorder=1)


def _bracket(axis, x_from: float, x_to: float, y: float, text: str, colour: str, bold: bool = False) -> None:
    """A thin line over a group of blocks, with a text above it."""
    axis.plot([x_from, x_to], [y, y], color=colour, linewidth=2, solid_capstyle="butt", zorder=2)
    axis.plot([x_from, x_from], [y - 0.1, y], color=colour, linewidth=2, zorder=2)
    axis.plot([x_to, x_to], [y - 0.1, y], color=colour, linewidth=2, zorder=2)
    axis.text((x_from + x_to) / 2, y + 0.12, text, ha="center", va="bottom", fontsize=8.6, color=colour,
              fontweight="bold" if bold else "normal", linespacing=1.15)


def resnet50_diagram(title: str, backbone: str = "trained", new: tuple[str, ...] = (), brackets: bool = False,
                     rates: tuple[str, str] | None = None, note: str = "") -> None:
    """The ResNet-50 classifier of the chapter as a row of blocks: image, resizing, backbone (stem and four stages), average, head.

    `backbone` is "frozen" (hatched: its weights do not change) or "trained". `new` names what is orange in this step:
    "head", "backbone" (it trains now), "statistics" (batch normalization uses the batch statistics) or "rate" (the
    head learns faster). `brackets` marks what is borrowed and what is new; `rates` writes the learning rate of the
    backbone and of the head above them.
    """
    figure, axis = plt.subplots(figsize=(8.6, 3.5))
    axis.axis("off")
    axis.grid(False)
    x = 0.0
    frozen = backbone == "frozen"
    backbone_new = "backbone" in new

    def block(width: float, height: float, label: str, sub: str, fill: str, edge: str, hatch: str | None = None,
              label_colour: str = "#333", bold: bool = False) -> tuple[float, float]:
        nonlocal x
        axis.add_patch(Rectangle((x, -height / 2), width, height, facecolor=fill, edgecolor=edge, linewidth=1.6, zorder=3,
                                 hatch=hatch))
        axis.text(x + width / 2, -1.15, label, ha="center", va="top", fontsize=8.2, color=label_colour,
                  fontweight="bold" if bold else "normal", linespacing=1.1)
        axis.text(x + width / 2, -1.15 - 0.55, sub, ha="center", va="top", fontsize=7.4, color="#666", linespacing=1.1)
        start, x = x, x + width
        return start, x

    block(0.3, 0.55, "image", "3 × 32²", SLAB, SLAB_EDGE)
    _arrow(axis, x + 0.02, x + 0.45)
    x += 0.5
    block(0.3, 1.5, "resize", "3 × 128²", LIGHT, SLAB_EDGE)
    _arrow(axis, x + 0.02, x + 0.45)
    x += 0.5
    block(0.2, 1.5, "prepare", "no weights", LIGHT, SLAB_EDGE)
    _arrow(axis, x + 0.02, x + 0.45)
    x += 0.5
    if frozen:
        fill, edge, hatch = FROZEN_FILL, FROZEN_EDGE, "////"
    elif backbone_new:
        fill, edge, hatch = NEW_FILL, NEW_EDGE, None
    else:
        fill, edge, hatch = SLAB, SLAB_EDGE, None
    backbone_start = x
    stages = [("stem", "64 × 64²", 1.5, 0.3), ("stage 1", "256 × 32²", 1.3, 0.34), ("stage 2", "512 × 16²", 1.0, 0.42),
              ("stage 3", "1,024 × 8²", 0.75, 0.5), ("stage 4", "2,048 × 4²", 0.55, 0.58)]
    for index, (label, sub, height, width) in enumerate(stages):
        block(width, height, label, sub, fill, edge, hatch, label_colour=NEW_EDGE if backbone_new else "#333", bold=backbone_new)
        if index < len(stages) - 1:
            _arrow(axis, x + 0.01, x + 0.2)
            x += 0.22
    backbone_end = x
    _arrow(axis, x + 0.02, x + 0.45)
    x += 0.5
    block(0.2, 0.9, "average", "2,048", SLAB, SLAB_EDGE)
    _arrow(axis, x + 0.02, x + 0.45)
    x += 0.5
    head_new = "head" in new or "rate" in new
    head_start, head_end = block(0.2, 0.7, "head\n(dense, softmax)", "K classes", NEW_FILL if head_new else SLAB,
                                 NEW_EDGE if head_new else SLAB_EDGE, label_colour=NEW_EDGE if head_new else "#333", bold=head_new)
    top = 1.15
    if brackets:
        _bracket(axis, backbone_start, backbone_end, top, "backbone, 23.6 million weights\nBORROWED from ImageNet", BLUE, True)
        _bracket(axis, head_start - 0.1, head_end + 0.1, top, "head\nNEW, random start", NEW_EDGE, True)
    elif rates:
        _bracket(axis, backbone_start, backbone_end, top, f"backbone: learning rate {rates[0]}", NEW_EDGE if "backbone" in new else BLUE)
        _bracket(axis, head_start - 0.1, head_end + 0.1, top, f"head: learning rate {rates[1]}", NEW_EDGE if "rate" in new else BLUE, "rate" in new)
    elif frozen:
        _bracket(axis, backbone_start, backbone_end, top, "frozen: the weights do not change", GREY)
        _bracket(axis, head_start - 0.1, head_end + 0.1, top, "trains", NEW_EDGE, True)
    else:
        statistics = "statistics" in new
        _bracket(axis, backbone_start, backbone_end, top,
                 "batch normalization uses the batch statistics" if statistics else "every layer trains",
                 NEW_EDGE if backbone_new or statistics else BLUE, backbone_new or statistics)
        _bracket(axis, head_start - 0.1, head_end + 0.1, top, "trains", BLUE)
    axis.set_xlim(-0.1, x + 0.55)
    axis.set_ylim(-2.75, 2.1)
    axis.set_title(title, loc="left", fontsize=11.5, pad=10)
    footer = ("Hatched = frozen.  " if frozen else "") + "Orange = new in this step.  Block height follows the feature map, width the number of filters."
    axis.text(0, -2.7, footer + (f"  {note}" if note else ""), fontsize=7.6, color="#666")
    figure.tight_layout()
    plt.show()


def show_step(title: str, backbone: str, new: tuple[str, ...], experiment: str, previous_experiment: str | None, new_name: str,
              previous_name: str, rates: tuple[str, str] | None = None) -> None:
    """The two pictures of a step: the network with its change in orange, then the curve against the previous result."""
    resnet50_diagram(title, backbone=backbone, new=new, rates=rates)
    curve_vs(experiment, previous_experiment, new_name, previous_name)


def frozen_against_trained() -> None:
    """Two rows: step 1 trains only the head, step 2 trains every layer."""
    figure, axes = plt.subplots(2, 1, figsize=(8.6, 3.5))
    for axis, (title, frozen) in zip(axes, (("Step 1: only the new head learns", True), ("Step 2: every layer learns", False))):
        axis.axis("off")
        axis.grid(False)
        axis.set_xlim(0, 10)
        axis.set_ylim(-0.6, 0.75)
        axis.add_patch(FancyBboxPatch((0.2, -0.35), 6.6, 0.7, boxstyle="round,pad=0,rounding_size=0.08", linewidth=1.6, zorder=3,
                                      facecolor=FROZEN_FILL if frozen else NEW_FILL, edgecolor=FROZEN_EDGE if frozen else NEW_EDGE,
                                      hatch="////" if frozen else None))
        axis.text(3.5, 0, "backbone (borrowed)", ha="center", va="center", fontsize=9.5, zorder=5,
                  bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.85))
        axis.add_patch(FancyBboxPatch((7.2, -0.35), 2.5, 0.7, boxstyle="round,pad=0,rounding_size=0.08", linewidth=1.6, zorder=3,
                                      facecolor=NEW_FILL, edgecolor=NEW_EDGE))
        axis.text(8.45, 0, "head (new)", ha="center", va="center", fontsize=9.5, zorder=5)
        _arrow(axis, 6.85, 7.15)
        axis.text(0.2, 0.6, title, fontsize=10, fontweight="bold", va="bottom")
        axis.text(3.5, -0.55, "weights fixed" if frozen else "weights change a little at every update", ha="center",
                  fontsize=8.2, color="#666", va="top")
    figure.tight_layout()
    plt.show()


def two_speeds_figure() -> None:
    """Two lanes with the same number of updates: the head's steps are 10 times longer than the backbone's."""
    updates, backbone_step = 6, 0.25
    figure, axis = plt.subplots(figsize=(8.6, 2.5))
    axis.axis("off")
    axis.grid(False)
    axis.set_xlim(-0.2, 17.2)
    axis.set_ylim(-0.5, 2.3)
    for y, label, colour, step, sub in ((1.6, "backbone: already good, small steps", BLUE, backbone_step, "rate r"),
                                        (0.5, "head: new and random, steps 10 times longer", NEW_EDGE, 10 * backbone_step, "rate 10 × r")):
        axis.text(0, y + 0.3, label, fontsize=9.5, color=colour, fontweight="bold", va="bottom")
        for k in range(updates):
            axis.annotate("", xy=((k + 1) * step - step * 0.08, y), xytext=(k * step + step * 0.08, y),
                          arrowprops=dict(arrowstyle="-|>", color=colour, lw=1.4, mutation_scale=5 if step < 0.5 else 10, shrinkA=0, shrinkB=0))
        axis.text(updates * step + 0.25, y, sub, fontsize=8.5, color="#666", va="center")
    axis.text(0, -0.4, f"Each lane has {updates} arrows, one update per batch for both parts. The head's steps are 10 times longer,\n"
                       "so in the same number of updates it travels 10 times as far. Lengths are schematic.", fontsize=8, color="#666", va="top")
    figure.tight_layout()
    plt.show()


# --------------------------------------------------------------------------------------------- pilots and summary


def _plain_number(text: str) -> str:
    """'3e-05' as '0.00003' (and '32' as '32'), so that a tick is read without an exponent."""
    return np.format_float_positional(float(text), trim="-")


def pilot_bars(pilots: pd.DataFrame, tool: str, title: str, xlabel: str, ylim: tuple[float, float], names: dict | None = None,
               show_speed: bool = False) -> None:
    """The fine validation accuracy of each candidate of a pilot (one seed); the pick is orange."""
    rows = pilots[pilots["tool"] == tool]
    figure, axis = plt.subplots(figsize=(8.4, 3.0))
    positions = np.arange(len(rows))
    colours = [ORANGE if picked else BLUE for picked in rows["picked"]]
    bars = axis.bar(positions, rows["fine_validation"], color=colours, width=0.55, zorder=3)
    ylim = (0, ylim[1])  # bars start at 0, so that their heights compare
    for bar, (_, row) in zip(bars, rows.iterrows()):
        axis.text(bar.get_x() + bar.get_width() / 2, row["fine_validation"] + 0.01 * ylim[1], f"{one_decimal(row['fine_validation'])}%",
                  ha="center", fontsize=9, fontweight="bold")
        if show_speed:
            axis.text(bar.get_x() + bar.get_width() / 2, ylim[0] + 0.03 * ylim[1], f"{one_decimal(row['seconds_per_epoch'])} s\nper epoch",
                      ha="center", fontsize=8, color="#222", va="bottom",
                      bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="none", alpha=0.9))
    axis.set_xticks(positions, [(names or {}).get(c, _plain_number(c)) for c in rows["candidate"]])
    axis.set(ylabel="fine validation accuracy (%)", ylim=ylim, xlabel=xlabel, title=title)
    axis.grid(axis="x", visible=False)
    figure.tight_layout()
    plt.show()


def long_control_curves() -> None:
    """Validation accuracy per epoch: the control for 100 epochs (one seed), against the pretrained network's 10 epochs."""
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 3.5))
    for axis, label_type in zip(axes, ("coarse", "fine")):
        long = bk._history("03_scratch_long_S10", label_type)["val_accuracy"] * 100
        pretrained = bk._history("03_two_speeds", label_type)["val_accuracy"] * 100
        axis.plot(np.arange(1, len(long) + 1), long, color=GREY, linewidth=2, label="random weights, 100 epochs (1 seed)")
        axis.plot(np.arange(1, len(pretrained) + 1), pretrained, color=BLUE, linewidth=2.6, label="borrowed weights, 10 epochs")
        axis.axhline(pretrained[-1], color=BLUE, linestyle=":", linewidth=1.2)
        axis.set(title=f"{label_type} labels", xlabel="epoch", ylabel="validation accuracy (%)", ylim=(0, 100))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=8.5)
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    plt.show()


def summary_networks(networks: pd.DataFrame) -> None:
    """Validation accuracy of every network of the chapter, coarse and fine, with the seed spread; the filled dots are used steps."""
    order = ["chapter 2 final", "frozen_head", "unfrozen", "batch_norm_training", "two_speeds", "scratch"]
    names = {"chapter 2 final": "chapter 2\nfinal", "frozen_head": "step 1\nfrozen\nhead", "unfrozen": "step 2\nfine-tuned",
             "batch_norm_training": "step 3\nbatch\nstatistics", "two_speeds": "step 4\nfaster\nhead", "scratch": "step 5\ncontrol,\nrandom"}
    used = {"unfrozen", "two_speeds"}
    figure, axes = plt.subplots(2, 1, figsize=(8.6, 5.2), sharex=True)
    for axis, label_type in zip(axes, ("coarse", "fine")):
        for position, name in enumerate(order):
            row = networks.loc[name]
            axis.errorbar(position, row[f"{label_type}_validation_mean"], yerr=row[f"{label_type}_validation_std"], color=BLUE,
                          capsize=3, linewidth=1.4, zorder=2)
            axis.plot(position, row[f"{label_type}_validation_mean"], "o", markersize=9, markeredgecolor=BLUE, markeredgewidth=2,
                      markerfacecolor=BLUE if name in used else "white", zorder=3)
        axis.set(ylabel=f"{label_type} validation\naccuracy (%)")
    axes[1].set_xticks(range(len(order)), [names[name] for name in order], fontsize=8)
    axes[0].plot([], [], "o", color=BLUE, label="step used in the chapter")
    axes[0].plot([], [], "o", markerfacecolor="white", markeredgecolor=BLUE, markeredgewidth=2,
                 label="start, step not used, control or reference")
    axes[0].legend(loc="center right", frameon=False, fontsize=8)
    figure.tight_layout()
    plt.show()


# --------------------------------------------------------------------------------------------- tables

READABLE = {"chapter 2 final": "chapter 2 final (reference)", "frozen_head": "step 1, frozen head", "unfrozen": "step 2, fine-tuned",
            "batch_norm_training": "step 3, batch statistics", "two_speeds": "step 4, faster head", "scratch": "step 5, control from random weights"}


def networks_table(networks: pd.DataFrame) -> None:
    """Parameters, speed and validation accuracy of every network of the chapter."""
    lines = ["| network | parameters | image size | epochs | seconds per epoch | validation, coarse | validation, fine |",
             "|---|---|---|---|---|---|---|"]
    for name, row in networks.iterrows():
        lines.append(f"| {READABLE[name]} | {row['parameters_fine']:,} | {row['image_size']} | {row['epochs']} | {one_decimal(row['seconds_per_epoch'])} | "
                     f"{one_decimal(row['coarse_validation_mean'])} ± {one_decimal(row['coarse_validation_std'])} % | "
                     f"{one_decimal(row['fine_validation_mean'])} ± {one_decimal(row['fine_validation_std'])} % |")
    display(Markdown("\n".join(lines)))


def comparisons_table(comparisons: pd.DataFrame, ids: list[str]) -> None:
    """The comparisons judged by the rule: the question and its verdict on both label sets."""
    lines = ["| question | coarse labels | fine labels |", "|---|---|---|"]
    for key in ids:
        row = comparisons.loc[key]
        cells = [f"{bk.points(row[f'{kind}_difference'])} points ({row[f'{kind}_verdict']}, counts above ±{one_decimal(row[f'{kind}_threshold'])})"
                 for kind in ("coarse", "fine")]
        lines.append(f"| {row['question']} | {cells[0]} | {cells[1]} |")
    display(Markdown("\n".join(lines)))


def pilots_table(pilots: pd.DataFrame, tool: str, label: str) -> None:
    """A pilot as a table: candidate, speed and fine validation accuracy (one seed)."""
    lines = [f"| {label} | parameters | seconds per epoch | fine validation (one seed) |", "|---|---|---|---|"]
    for _, row in pilots[pilots["tool"] == tool].iterrows():
        lines.append(f"| {row['candidate']}{' (picked)' if row['picked'] else ''} | {row['parameters']:,} | "
                     f"{one_decimal(row['seconds_per_epoch'])} | {one_decimal(row['fine_validation'])} % |")
    display(Markdown("\n".join(lines)))


def tutorial_table(table: pd.DataFrame) -> None:
    """The final network of each chapter: size, cost and test accuracy."""
    names = {"chapter 1 final (no TTA)": "chapter 1, first network", "chapter 1.5 final (TTA)": "chapter 1, final network",
             "chapter 2 final (TTA)": "chapter 2, residual network", table.index[-1]: "chapter 3, fine-tuned ResNet-50"}

    def cell(value) -> str:
        return "–" if pd.isna(value) else f"{one_decimal(value)} %"

    lines = ["| network | parameters | image size | epochs | minutes (epochs only) | test, coarse | test, fine | 3-seed ensemble, coarse | 3-seed ensemble, fine |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, row in table.iterrows():
        lines.append(f"| {names[name]} | {row['parameters']:,} | {row['image_size']} | {row['epochs']} | {one_decimal(row['seconds_per_epoch'] * row['epochs'] / 60)} | "
                     f"{cell(row['test_coarse'])} | {cell(row['test_fine'])} | {cell(row['ensemble_test_coarse'])} | {cell(row['ensemble_test_fine'])} |")
    display(Markdown("\n".join(lines)))


def tests_table(final: pd.DataFrame) -> None:
    """Validation (with the mirror average) and test accuracy of chapter 3's network and chapter 2's."""
    def number(model: str, label_set: str, column: str) -> str:
        rows = final[(final["model"] == model) & (final["label_set"] == label_set)]
        value = rows[column].iloc[0] if len(rows) else np.nan
        return "–" if pd.isna(value) else f"{one_decimal(value)} %"

    entries = [("chapter 2, residual network", "chapter 2 final", "coarse", "fine"),
               ("chapter 2, ensemble of 3 seeds", "chapter 2 final", "coarse_ensemble", "fine_ensemble"),
               ("chapter 3, fine-tuned ResNet-50", "chapter 3 final", "coarse", "fine"),
               ("chapter 3, ensemble of 3 seeds", "chapter 3 final", "coarse_ensemble", "fine_ensemble")]
    lines = ["| network | coarse, validation | coarse, test | fine, validation | fine, test |", "|---|---|---|---|---|"]
    for name, model, coarse, fine in entries:
        lines.append(f"| {name} | {number(model, coarse, 'validation_mean')} | {number(model, coarse, 'test_mean')} | "
                     f"{number(model, fine, 'validation_mean')} | {number(model, fine, 'test_mean')} |")
    display(Markdown("\n".join(lines)))
