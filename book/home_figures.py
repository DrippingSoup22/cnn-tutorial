"""Figures for the home page: a grid of CIFAR-100 images and the accuracy across the chapters."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bookkit import BLUE, BOOK_DATA, GREY, ORANGE, photo_figure


def read_overview() -> pd.DataFrame:
    """The test accuracy of each chapter's final model (`book/data/overview.csv`)."""
    return pd.read_csv(BOOK_DATA / "overview.csv", dtype={"chapter": str})


def overview_accuracy(overview: pd.DataFrame, chapter: str, label_set: str) -> str:
    """One accuracy as text, one decimal."""
    row = overview[(overview.chapter == chapter) & (overview.label_set == label_set)].iloc[0]
    return f"{row.test_accuracy:.1f}"


def image_grid(cifar, class_names: list[str], per_class: int = 6) -> None:
    """One row per fine class: its name, its coarse class and `per_class` training images."""
    rows = [cifar.fine_class_names.index(name) for name in class_names]
    fig, axes = plt.subplots(len(rows), per_class, figsize=(6.7, 1.0 * len(rows) + 0.3), squeeze=False)
    for row, fine in enumerate(rows):
        indices = np.flatnonzero(cifar.train_fine_labels == fine)[:per_class]
        coarse = cifar.coarse_class_names[cifar.coarse_label_of_fine_label[fine]]
        for column, index in enumerate(indices):
            axis = axes[row, column]
            axis.imshow(cifar.train_images[index].transpose(1, 2, 0))
            axis.set_xticks([]); axis.set_yticks([]); axis.grid(False)
            for spine in axis.spines.values():
                spine.set_visible(False)
        axes[row, 0].set_ylabel(f"{cifar.fine_class_names[fine].replace('_', ' ')}\n({coarse.replace('_', ' ')})",
                                rotation=0, ha="right", va="center", fontsize=10)
    fig.subplots_adjust(left=0.3, right=0.99, top=0.99, bottom=0.01, wspace=0.05, hspace=0.08)
    photo_figure(fig)
    for axis in axes[:, 0]:
        axis.yaxis.label.set_color("#a3aab7")  # a little lighter than the shared grey: readable on the dark page
    plt.show()


def progress_bars(overview: pd.DataFrame, names: dict[str, str]) -> None:
    """Grouped bars: test accuracy of the final model of each chapter, fine labels and coarse labels."""
    chapters = list(names)
    x = np.arange(len(chapters))
    fig, ax = plt.subplots(figsize=(6.7, 3.4))
    for offset, label_set, color, title in ((-0.2, "fine", BLUE, "100 fine classes"),
                                            (0.2, "coarse", ORANGE, "20 coarse classes")):
        values = [overview[(overview.chapter == c) & (overview.label_set == label_set)].test_accuracy.iloc[0]
                  for c in chapters]
        bars = ax.bar(x + offset, values, width=0.38, color=color, label=title)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 1, f"{value:.1f}", ha="center", fontsize=9)
    ax.axhline(5, color=GREY, linestyle="--", linewidth=1, label="guessing (5% coarse, 1% fine)")
    ax.set_xticks(x, [names[c] for c in chapters])
    ax.set_ylim(0, 100)
    ax.set_ylabel("test accuracy (%)")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    plt.show()
