"""Figures and small tables for the page book/c0-3-data.qmd and c0-4-rule.qmd (data, normalization, noise, the keep/drop rule)."""
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display

import bookkit as bk
from bookkit import BLUE, GREY, ORANGE, RED, GREEN

CHANNELS = ("red", "green", "blue")


def _name(text: str) -> str:
    return text.replace("_", " ")


def hierarchy_table(cifar, coarse_classes: list[int]) -> None:
    """A markdown table: some coarse classes with their five fine classes, read from the data."""
    lines = ["| coarse class | its five fine classes |", "|---|---|"]
    for coarse in coarse_classes:
        fine = np.flatnonzero(cifar.coarse_label_of_fine_label == coarse)
        lines.append(f"| {_name(cifar.coarse_class_names[coarse])} | "
                     + ", ".join(_name(cifar.fine_class_names[f]) for f in fine) + " |")
    display(Markdown("\n".join(lines)))


def coarse_class_photos(cifar, coarse: int, per_class: int = 6) -> None:
    """One coarse class: a row of sample training images for each of its five fine classes."""
    fine_classes = np.flatnonzero(cifar.coarse_label_of_fine_label == coarse)
    figure, axes = plt.subplots(len(fine_classes), per_class, figsize=(8, 4.2))
    for row, fine in enumerate(fine_classes):
        picks = np.flatnonzero(cifar.train_fine_labels == fine)[:per_class]
        for column, index in enumerate(picks):
            axis = axes[row, column]
            axis.imshow(cifar.train_images[index].transpose(1, 2, 0))
            axis.axis("off")
            axis.grid(False)
        axes[row, 0].text(-0.15, 0.5, _name(cifar.fine_class_names[fine]), transform=axes[row, 0].transAxes,
                          ha="right", va="center", fontsize=10)
    figure.suptitle(f"coarse class: {_name(cifar.coarse_class_names[coarse])}", fontweight="bold", fontsize=11)
    figure.subplots_adjust(left=0.2, right=0.99, top=0.9, bottom=0.01, wspace=0.05, hspace=0.05)
    bk.photo_figure(figure)
    plt.show()


def split_counts(cifar, train_indices, validation_indices) -> dict:
    """Images per fine and per coarse class in the training and validation sets (the minimum equals the maximum)."""
    counts = {}
    for name, indices in (("training", train_indices), ("validation", validation_indices)):
        fine = np.bincount(cifar.train_fine_labels[indices], minlength=100)
        coarse = np.bincount(cifar.train_coarse_labels[indices], minlength=20)
        assert fine.min() == fine.max() and coarse.min() == coarse.max()
        counts[name] = (int(fine[0]), int(coarse[0]))
    return counts


def normalization_histogram(images: np.ndarray, mean: np.ndarray, std: np.ndarray, channel: int = 0) -> None:
    """Histogram of one colour channel of the training images, before and after the normalization."""
    pixels = images[:, channel].ravel() / 255
    normalized = (pixels - mean[channel]) / std[channel]
    figure, axes = plt.subplots(1, 2, figsize=(8, 3))
    axes[0].hist(pixels, bins=64, color=ORANGE)
    axes[0].set(title=f"before: values from 0 to 1\nmean {pixels.mean():.2f}, std {pixels.std():.2f}",
                xlabel=f"{CHANNELS[channel]} channel value", ylabel="pixels")
    axes[1].hist(normalized, bins=64, color=BLUE)
    axes[1].set(title=f"after normalization\nmean {abs(normalized.mean()):.1f}, std {normalized.std():.1f}",
                xlabel=f"{CHANNELS[channel]} channel, normalized")
    for axis in axes:
        axis.axvline(pixels.mean() if axis is axes[0] else 0, color="black", linestyle="--", linewidth=1)
        axis.set_yticks([])
    figure.tight_layout()
    plt.show()


def seed_curves(experiment: str = "01_baseline", label_type: str = "coarse") -> list[float]:
    """The validation curves of every seed of one experiment, read from each seed's history; returns the final scores."""
    paths = sorted((bk.RUNS_DIR / experiment / label_type).glob("seed_*/history.json"))
    figure, axes = plt.subplots(1, 2, figsize=(8, 3), gridspec_kw={"width_ratios": [2, 1]})
    finals = []
    for number, path in enumerate(paths):
        curve = np.array(json.loads(path.read_text())["val_accuracy"]) * 100
        axes[0].plot(np.arange(1, len(curve) + 1), curve, color=[BLUE, ORANGE, GREEN][number], linewidth=1.8,
                     label=f"seed {number}")
        finals.append(curve[-1])
    axes[0].set(xlabel="epoch", ylabel="validation accuracy (%)", title="same setup, three seeds")
    axes[0].legend(loc="lower right", frameon=False, fontsize=9)
    axes[1].scatter(np.zeros(len(finals)), finals, color=GREY, s=40)
    axes[1].axhline(np.mean(finals), color="black", linewidth=1, linestyle="--")
    axes[1].set(xlim=(-1, 1), xticks=[], title="final epoch, zoomed", ylabel="validation accuracy (%)")
    figure.tight_layout()
    plt.show()
    return finals


def rule_picture(steps: pd.DataFrame, used: str, not_used: str, reference_used: str, reference_not_used: str,
                 label_type: str = "coarse") -> None:
    """Two panels with the noise bands of two experiments (mean and standard deviation) and the threshold."""
    figure, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for axis, step, reference, verdict in ((axes[0], used, reference_used, "used"),
                                           (axes[1], not_used, reference_not_used, "not used here")):
        new, old = steps.loc[step], steps.loc[reference]
        spread = 1.2 * max(new[f"{label_type}_std"], old[f"{label_type}_std"])
        centre = new[f"{label_type}_mean"], old[f"{label_type}_mean"]
        low, high = min(centre) - 3.5 * spread, max(centre) + 3.5 * spread
        x = np.linspace(low, high, 400)
        for mean, std, colour, text in ((old[f"{label_type}_mean"], old[f"{label_type}_std"], GREY, "before the change"),
                                        (new[f"{label_type}_mean"], new[f"{label_type}_std"], BLUE, "after the change")):
            density = np.exp(-0.5 * ((x - mean) / std) ** 2) / std
            axis.fill_between(x, density, color=colour, alpha=0.35)
            axis.plot(x, density, color=colour, linewidth=1.5, label=text)
            axis.axvline(mean, color=colour, linewidth=1)
        top = axis.get_ylim()[1]
        difference, threshold = new[f"{label_type}_difference"], new[f"{label_type}_threshold"]
        start = old[f"{label_type}_mean"]
        axis.annotate("", xy=(start + difference, top * 1.05), xytext=(start, top * 1.05),
                      arrowprops=dict(arrowstyle="<->", color="black"), annotation_clip=False)
        axis.annotate("", xy=(start + np.sign(difference) * threshold, top * 0.97), xytext=(start, top * 0.97),
                      arrowprops=dict(arrowstyle="-", color=RED, linewidth=3), annotation_clip=False)
        axis.text(start + np.sign(difference) * threshold, top * 0.97, f"  threshold {threshold:.1f}  ", color=RED, va="center",
                  ha="left" if difference > 0 else "right", fontsize=9)
        axis.set(title=f"{step.replace('_', ' ')}: {verdict} (difference {difference:+.1f})", xlabel="validation accuracy (%)",
                 ylim=(0, top * 1.12))
        axis.set_yticks([])
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, frameon=False, fontsize=9)
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    plt.show()


def simulation(table: pd.DataFrame, quantity: str, setting: float = 0) -> float:
    """One number of `book/data/ch0_simulation.csv`."""
    row = table[(table.quantity == quantity) & (table.setting == setting)]
    return float(row.value.iloc[0])


def t4_upper_tail(value: float) -> float:
    """P(T > value) for a t distribution with 4 degrees of freedom (closed form)."""
    x = value ** 2 / (4 + value ** 2)
    return 0.5 - 0.75 * np.sqrt(x) * (1 - x / 3)
