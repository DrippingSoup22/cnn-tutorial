"""Small teaching illustrations and result helpers for the pages 1.5 to 1.7 of chapter 1 (book/c1-5-start.qmd, c1-6-budget.qmd, c1-7-weights.qmd).

Nothing here trains a network: the figures are toys with made-up numbers, or read the pilot table.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

import bookkit as bk
from bookkit import BLUE, GREY, ORANGE, TEAL


def summary_value(item: str, label_type: str) -> float:
    """One number of `book/data/ch15_summary.csv` (for example 'start_validation', 'coarse')."""
    table = pd.read_csv(bk.BOOK_DATA / "ch15_summary.csv").set_index("item")
    return float(table.loc[item, label_type])


# ----------------------------------------------------------------------------------- step 1: He initialization


def he_vs_glorot(width: int = 256, layers: int = 8) -> None:
    """Left: the spread of starting weights of one layer. Right: how big the signal stays through ReLU layers."""
    rng = np.random.default_rng(0)
    fan_in, fan_out = 1152, 2304  # a 3 x 3 convolution from 128 to 256 channels
    glorot_limit = np.sqrt(6 / (fan_in + fan_out))
    glorot = rng.uniform(-glorot_limit, glorot_limit, 20000)
    he = rng.normal(0, np.sqrt(2 / fan_in), 20000)
    figure, (left, right) = plt.subplots(1, 2, figsize=(8.6, 3.1))
    bins = np.linspace(-0.2, 0.2, 60)
    left.hist(glorot, bins=bins, color=GREY, alpha=0.9, label="Glorot (Keras default)")
    left.hist(he, bins=bins, color=ORANGE, alpha=0.6, label="He")
    left.set(title="starting weights of one layer", xlabel="value of a weight", ylabel="number of weights")
    left.set_ylim(0, left.get_ylim()[1] * 1.3)  # room above the bars for the legend
    left.legend(frameon=False, fontsize=8, loc="upper right")
    signal = {}
    for name in ("Glorot", "He"):
        values = rng.normal(0, 1, (1000, width))
        sizes = [np.sqrt((values ** 2).mean())]
        for _ in range(layers):
            if name == "Glorot":
                limit = np.sqrt(6 / (width + width))
                weights = rng.uniform(-limit, limit, (width, width))
            else:
                weights = rng.normal(0, np.sqrt(2 / width), (width, width))
            values = np.maximum(values @ weights, 0)
            sizes.append(np.sqrt((values ** 2).mean()))
        signal[name] = sizes
    right.plot(signal["Glorot"], color=GREY, linewidth=2.4, marker="o", label="Glorot")
    right.plot(signal["He"], color=ORANGE, linewidth=2.4, marker="o", label="He")
    right.set(title="size of the signal after each ReLU layer", xlabel="layer", ylabel="typical size of a value")
    right.legend(frameon=False, fontsize=8)
    figure.text(0.5, -0.03, "Toy example: random numbers through a stack of dense layers with ReLU, to show the idea.",
                ha="center", fontsize=8, color="#666")
    figure.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------- step 2: batch normalization


def batch_norm_channels() -> None:
    """Four made-up channels with very different centre and spread, before and after batch normalization."""
    rng = np.random.default_rng(1)
    centres, spreads = [-4, 3, 9, 15], [1.0, 4.0, 2.0, 6.0]
    before = [rng.normal(c, s, 400) for c, s in zip(centres, spreads)]
    after = [(values - values.mean()) / values.std() for values in before]
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), sharey=True)
    for axis, data, title, colour in ((axes[0], before, "before: every channel on its own scale", GREY),
                                       (axes[1], after, "after: every channel centred, same spread", BLUE)):
        parts = axis.boxplot(data, widths=0.5, patch_artist=True, showfliers=False)
        for box in parts["boxes"]:
            box.set(facecolor=colour, alpha=0.7)
        for median in parts["medians"]:
            median.set(color=ORANGE, linewidth=2)
        axis.set(title=title, xlabel="channel", xticklabels=["1", "2", "3", "4"])
        axis.set_title(title, fontsize=10)
    axes[0].set_ylabel("value on a batch of images")
    figure.text(0.5, -0.03, "Made-up numbers, only to show the idea. The orange line is the median of each channel.",
                ha="center", fontsize=8, color="#666")
    figure.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------- step 5: schedule with warmup


def warmup_schedule(peak: float = 0.002, epochs: int = 100, warmup: int = 5) -> None:
    """The learning rate over the run: constant, cosine, and cosine with a warmup; and a zoom on the first epochs."""
    x = np.linspace(0, epochs, 1001)
    constant = np.full_like(x, peak)
    cosine = peak * 0.5 * (1 + np.cos(np.pi * x / epochs))
    warm = np.where(x < warmup, peak * x / warmup,
                    peak * 0.5 * (1 + np.cos(np.pi * (x - warmup) / (epochs - warmup))))
    figure, (full, zoom) = plt.subplots(1, 2, figsize=(8.6, 3.1), gridspec_kw={"width_ratios": [1.6, 1]})
    for axis in (full, zoom):
        axis.plot(x, constant, color=GREY, linestyle="--", linewidth=2, label="constant")
        axis.plot(x, cosine, color=GREY, linewidth=1.4, alpha=0.8, label="cosine, no warmup")
        axis.plot(x, warm, color=BLUE, linewidth=2.6, label="cosine with warmup")
        axis.set_xlabel("epoch")
    full.set(title="whole run", ylabel="learning rate")
    full.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.85))
    zoom.set(title="first epochs", xlim=(0, 10))
    zoom.axvspan(0, warmup, color=ORANGE, alpha=0.15)
    zoom.text(warmup / 2, peak * 0.1, "warmup", ha="center", fontsize=9, color=ORANGE)
    figure.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------- pilots


def pilot_bars(tool: str, title: str, labels: dict[str, str] | None = None) -> None:
    """The one-seed pilot of a tool: fine-label validation accuracy of every candidate as a dot; the pick in teal (orange is reserved for what is new in a step).

    Dots, not bars: the axis does not start at 0, and the length of a bar would exaggerate the differences.
    """
    table = pd.read_csv(bk.BOOK_DATA / "ch15_pilots.csv")
    rows = table[table["tool"] == tool]
    names = [(labels or {}).get(candidate, candidate) for candidate in rows["candidate"]]
    low, high = rows["fine_validation"].min() - 3, rows["fine_validation"].max() + 1.5
    figure, axis = plt.subplots(figsize=(8.0, 1.0 + 0.5 * len(rows)))
    positions = list(range(len(rows)))
    axis.hlines(positions, low, rows["fine_validation"], color="#bbb", linewidth=1)
    axis.scatter(rows["fine_validation"], positions, s=110, zorder=3,
                 color=[TEAL if picked else BLUE for picked in rows["picked"]])
    for position, value in zip(positions, rows["fine_validation"]):
        axis.text(value + 0.25, position, f"{value:.1f}%", va="center", fontsize=9)
    axis.set_yticks(positions, names)
    axis.set_ylim(len(rows) - 0.5, -0.5)
    axis.set_xlim(low, high)
    axis.set(title=title, xlabel=f"validation accuracy, fine labels, one seed (%); the axis starts at {low:.0f}")
    axis.grid(axis="y", visible=False)
    figure.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------- step 7: weight decay


def weight_decay_toy(learning_rate: float = 0.05, decay: float = 0.3, updates: int = 150) -> None:
    """Two weights over many updates, without and with weight decay: one is pushed to 1 by the loss, one is not used."""
    rng = np.random.default_rng(2)
    noise = rng.normal(0, 0.03, updates)
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), sharey=True)
    for axis, shrink, title in ((axes[0], 0.0, "without weight decay"), (axes[1], decay, "with weight decay")):
        useful, unused = 0.2, 0.8
        path_useful, path_unused = [useful], [unused]
        for step in range(updates):
            useful -= learning_rate * (useful - 1.0)           # the loss pulls this weight towards 1
            unused -= learning_rate * noise[step]              # the loss has almost no use for this one
            useful *= 1 - learning_rate * shrink               # the decay shrinks every weight a little
            unused *= 1 - learning_rate * shrink
            path_useful.append(useful)
            path_unused.append(unused)
        axis.plot(path_useful, color=BLUE, linewidth=2.4, label="weight the loss needs")
        axis.plot(path_unused, color=TEAL, linewidth=2.4, label="weight the loss hardly uses")
        axis.set(title=title, xlabel="update", ylim=(-0.05, 1.1))
    axes[0].set_ylabel("value of the weight")
    axes[0].legend(frameon=False, fontsize=8, loc="center right")
    figure.text(0.5, -0.03, "Toy example with two weights and made-up settings.", ha="center", fontsize=8, color="#666")
    figure.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------- step 8: SGD against Adam


def sgd_vs_adam_steps(learning_rate: float = 0.1) -> None:
    """The step taken by each of three weights with very different gradients, for SGD and for Adam (made-up gradients)."""
    gradients = np.array([0.01, 0.1, 1.0])
    names = ["small gradient\n(0.01)", "medium gradient\n(0.1)", "large gradient\n(1)"]
    sgd = learning_rate * gradients
    adam = np.full(3, learning_rate)
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), sharey=True)
    for axis, steps, title, colour in ((axes[0], sgd, "SGD: step = rate × gradient", GREY),
                                        (axes[1], adam, "Adam: about the same step for every weight", BLUE)):
        axis.bar(names, steps, color=colour, width=0.55)
        axis.set_yscale("log")
        axis.set_title(title, fontsize=10)
        axis.grid(axis="x", visible=False)
    axes[0].set_ylabel("size of the step")
    figure.text(0.5, -0.03, "Made-up gradients, learning rate 0.1. Momentum is left out to keep the idea simple.",
                ha="center", fontsize=8, color="#666")
    figure.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------- what was learned


def gains_table(steps: pd.DataFrame, names: list[str]) -> None:
    """The change of each judged step of the page against its reference, in points, with its result."""
    lines = ["| step | coarse labels | fine labels | result |", "|---|---|---|---|"]
    for name in names:
        row = steps.loc[name]
        lines.append(f"| {name.replace('_', ' ')} | {bk.points(row['coarse_difference'])} | "
                     f"{bk.points(row['fine_difference'])} | {'used' if row['kept'] else 'not used here'} |")
    display(Markdown("\n".join(lines)))


def used_gain(steps: pd.DataFrame, names: list[str], label_type: str) -> str:
    """The sum of the changes of the steps that are used in `names`, in points with a sign, for prose."""
    kept = [name for name in names if steps.loc[name, "kept"]]
    return bk.points(float(sum(steps.loc[name, f"{label_type}_difference"] for name in kept)))


# ----------------------------------------------------------------------------------- the memorizing gap (section 1.7)


def gap_curve(experiment: str, label_type: str = "fine") -> None:
    """Training and validation accuracy per epoch of one experiment, the gap between them shaded.

    Not a step figure, so teal marks the training accuracy and blue the validation accuracy; orange stays unused.
    """
    history = bk._history(experiment, label_type)
    epochs = np.arange(1, len(history["accuracy"]) + 1)
    train, validation = history["accuracy"] * 100, history["val_accuracy"] * 100
    figure, axis = plt.subplots(figsize=(8.0, 3.4))
    axis.plot(epochs, train, color=TEAL, linewidth=2.4, label="training accuracy")
    axis.plot(epochs, validation, color=BLUE, linewidth=2.4, label="validation accuracy")
    axis.fill_between(epochs, validation, train, color=TEAL, alpha=0.12)
    axis.text(40, 28, "the gap: known on the training\nimages, not on new ones", fontsize=8.5, color="#444", va="center")
    axis.set(xlabel="epoch", ylabel="accuracy (%)", ylim=(0, 105), xlim=(1, len(epochs)))
    axis.legend(loc="lower right", frameon=False)
    figure.tight_layout()
    plt.show()
