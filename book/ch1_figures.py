"""Small teaching illustrations for sections 1.1 to 1.4 of chapter 1 (book/c1-1-first.qmd to c1-4-finish.qmd). Nothing here trains a network."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

import bookkit as bk
from bookkit import BLUE, GREEN, GREY, NEW_EDGE, NEW_FILL, ORANGE, RED, SLAB, SLAB_EDGE, photo_figure


def _clean(axis) -> None:
    axis.axis("off")
    axis.grid(False)


def _grid(axis, values, x0, y0, cell=1.0, fill=SLAB, edge=SLAB_EDGE, fontsize=9, fills=None):
    """Draw a small grid of numbers with its top-left corner at (x0, y0); returns nothing."""
    rows, columns = values.shape
    for r in range(rows):
        for c in range(columns):
            axis.add_patch(Rectangle((x0 + c * cell, y0 - (r + 1) * cell), cell, cell,
                                     facecolor=(fills[r][c] if fills is not None else fill), edgecolor=edge, linewidth=1))
            axis.text(x0 + (c + 0.5) * cell, y0 - (r + 0.5) * cell, f"{values[r, c]:g}", ha="center", va="center",
                      fontsize=fontsize)


# ----------------------------------------------------------------------------------- step 2: pooling


def flatten_vs_gap() -> None:
    """A 4 x 4 map becomes a list of 16 numbers (flatten) or, for three channels, one number each (average)."""
    rng = np.random.default_rng(3)
    maps = rng.integers(0, 9, size=(3, 4, 4))
    figure, axis = plt.subplots(figsize=(8.4, 3.3))
    _clean(axis)
    axis.set_xlim(0, 21)
    axis.set_ylim(-6.2, 6.4)
    # flatten: one channel, 16 numbers in a row-by-row list
    axis.text(0, 5.9, "Flatten: every place stays separate", fontweight="bold", fontsize=10)
    _grid(axis, maps[0], 0, 4.4)
    for index, value in enumerate(maps[0].ravel()):
        row, column = divmod(index, 8)
        axis.add_patch(Rectangle((column * 0.95, -1.3 - row * 0.95), 0.95, 0.95, facecolor=NEW_FILL, edgecolor=NEW_EDGE))
        axis.text(column * 0.95 + 0.475, -2.3 - row * 0.95 + 0.475, f"{value:g}", ha="center", va="center", fontsize=9)
    axis.annotate("", xy=(2.0, -1.3), xytext=(2.0, 0.3), arrowprops=dict(arrowstyle="-|>", color="#555"))
    axis.text(0, -4.7, "16 numbers, each tied\nto one place in the image", fontsize=9, color="#444")
    # global average pooling: three channels, one number each
    axis.text(10.0, 5.9, "Global average pooling: one number per channel", fontweight="bold", fontsize=9.5)
    for channel in range(3):
        x0 = 10.5 + channel * 3.4
        _grid(axis, maps[channel], x0, 4.4, cell=0.7, fontsize=7.5)
        mean = maps[channel].mean()
        axis.annotate("", xy=(x0 + 1.4, -0.9), xytext=(x0 + 1.4, 1.2), arrowprops=dict(arrowstyle="-|>", color="#555"))
        axis.add_patch(Rectangle((x0 + 0.65, -1.9), 1.5, 1.0, facecolor=NEW_FILL, edgecolor=NEW_EDGE))
        axis.text(x0 + 1.4, -1.4, f"{mean:.1f}", ha="center", va="center", fontsize=10, fontweight="bold")
        axis.text(x0 + 1.4, 4.6, f"channel {channel + 1}", ha="center", fontsize=8, color="#555")
    axis.text(10.5, -4.7, "3 channels give 3 numbers: how strongly each\npattern was found, wherever it was", fontsize=9,
              color="#444")
    figure.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------- step 3: batch normalization


def batch_norm_histograms() -> None:
    """Made-up activations of one channel before and after batch normalization."""
    rng = np.random.default_rng(0)
    before = rng.normal(3.0, 2.0, 5000)
    after = (before - before.mean()) / before.std()
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), sharey=True)
    for axis, values, title, colour in ((axes[0], before, "before: values far from 0, wide", GREY),
                                         (axes[1], after, "after: centred on 0, spread 1", BLUE)):
        axis.hist(values, bins=40, color=colour, alpha=0.85)
        axis.axvline(values.mean(), color=ORANGE, linewidth=2)
        axis.set(title=title, xlabel="value of one channel on a batch of images", xlim=(-6, 12))
        axis.set_title(title, fontsize=10)
        axis.text(0.97, 0.9, f"mean {values.mean():.1f}\nspread {values.std():.1f}", transform=axis.transAxes, ha="right",
                  va="top", fontsize=9)
    axes[0].set_ylabel("number of values")
    figure.text(0.5, -0.02, "Made-up numbers, only to show the idea. The orange line is the mean.", ha="center",
                fontsize=8, color="#666")
    figure.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------- step 4: learning rate


def lr_pilot_curves() -> None:
    """The three pilot runs (one seed) and the reference, validation accuracy per epoch, coarse labels."""
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 3.1), sharex=True)
    for axis, label_type in zip(axes, ("coarse", "fine")):
        old = bk._history("01_gap", label_type)["val_accuracy"] * 100
        axis.plot(np.arange(1, len(old) + 1), old, color=GREY, linestyle="--", linewidth=2, label="0.001: mean of 3 seeds (reference)")
        for rate, colour in ((0.003, BLUE), (0.01, ORANGE), (0.03, RED)):
            values = bk._history(f"01_lr_sweep_{rate}", label_type)["val_accuracy"] * 100
            axis.plot(np.arange(1, len(values) + 1), values, color=colour, linewidth=2, label=f"{rate}: 1 seed (seed 100)")
        axis.set(title=f"{label_type} labels", xlabel="epoch", ylabel="validation accuracy (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, ["learning rate " + label for label in labels], frameon=False, fontsize=8, ncol=2,
                  loc="lower center")
    figure.tight_layout(rect=(0, 0.14, 1, 1))
    plt.show()


# ----------------------------------------------------------------------------------- step 5: cosine


def schedule_curves(peak: float = 0.001, epochs: int = 40) -> None:
    """The learning rate over the training: constant and cosine."""
    t = np.linspace(0, epochs, 200)
    cosine = 0.5 * peak * (1 + np.cos(np.pi * t / epochs))
    figure, axis = plt.subplots(figsize=(7.6, 2.9))
    axis.plot(t, np.full_like(t, peak), color=GREY, linestyle="--", linewidth=2.2, label="constant (steps stay the same size)")
    axis.plot(t, cosine, color=BLUE, linewidth=2.4, label="cosine (big steps early, tiny steps late)")
    axis.set(xlabel="epoch", ylabel="learning rate", ylim=(0, peak * 1.15), xlim=(0, epochs))
    axis.legend(frameon=False, fontsize=9, loc="lower left")
    figure.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------- step 6: double convolutions


def stacked_filters() -> None:
    """Two 3 x 3 filters in a row: the second one sees a 5 x 5 patch of the original image."""
    figure, axis = plt.subplots(figsize=(8.2, 3.0))
    _clean(axis)
    axis.set_xlim(-0.3, 17.5)
    axis.set_ylim(-1.2, 5.9)

    def board(x0, y0, size, highlight, label, colour):
        for r in range(size):
            for c in range(size):
                is_on = highlight(r, c)
                axis.add_patch(Rectangle((x0 + c, y0 + (size - 1 - r)), 1, 1, facecolor=colour if is_on else "#f4f6f8",
                                         edgecolor=SLAB_EDGE if is_on else "#c5ccd4", linewidth=1))
        axis.text(x0 + size / 2, y0 - 0.6, label, ha="center", va="top", fontsize=8.8)

    board(0, 0.3, 5, lambda r, c: True, "the image: 5 x 5 pixels", SLAB)
    board(7.0, 1.3, 3, lambda r, c: True, "after the first 3 x 3 filter:\nthe 3 x 3 inner positions", SLAB)
    board(12.5, 2.3, 1, lambda r, c: True, "after the second\n3 x 3 filter: 1 value", NEW_FILL)
    axis.annotate("", xy=(6.8, 2.8), xytext=(5.2, 2.8), arrowprops=dict(arrowstyle="-|>", color="#555"))
    axis.annotate("", xy=(12.3, 2.8), xytext=(10.2, 2.8), arrowprops=dict(arrowstyle="-|>", color="#555"))
    axis.text(14.0, 2.8, "this one value sees\nthe whole 5 x 5 patch,\nwith a ReLU in between", va="center", fontsize=9)
    figure.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------- step 7: width


def width_toy() -> None:
    """Few and many filters: each tiny square is one 3 x 3 filter, a different pattern to look for."""
    rng = np.random.default_rng(5)
    figure, axes = plt.subplots(1, 2, figsize=(8.2, 2.6), gridspec_kw=dict(width_ratios=[1, 2]))
    for axis, count, title in ((axes[0], 8, "16 filters (before): shown as 8"), (axes[1], 16, "32 filters (now): shown as 16")):
        _clean(axis)
        columns = 4 if count == 8 else 8
        for index in range(count):
            row, column = divmod(index, columns)
            filt = rng.normal(size=(3, 3))
            inset = axis.inset_axes([column / columns, 1 - (row + 1) / 2, 0.9 / columns, 0.9 / 2])
            inset.imshow(filt, cmap="RdBu", vmin=-2.5, vmax=2.5)
            inset.axis("off")
        axis.set_title(title, fontsize=10)
    figure.text(0.5, -0.02, "Random patterns, only to show the idea: more filters means more kinds of patterns checked at once.",
                ha="center", fontsize=8, color="#666")
    figure.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------- step 8: augmentation


def augmentation_examples(seed: int = 7) -> None:
    """Four real CIFAR-100 training images, each with four random crop-and-flip variants."""
    from cnn_tutorial.data import load_cifar100  # imported here: it loads Keras and torch

    cifar = load_cifar100()
    rng = np.random.default_rng(seed)
    names = ("bus", "sunflower", "elephant", "apple")
    indices = [int(np.flatnonzero(np.array(cifar.fine_class_names)[cifar.train_fine_labels] == name)[0]) for name in names]
    figure, axes = plt.subplots(4, 5, figsize=(6.4, 5.4))
    for row, (name, index) in enumerate(zip(names, indices)):
        image = cifar.train_images[index].transpose(1, 2, 0)
        padded = np.pad(image, ((4, 4), (4, 4), (0, 0)))
        for column in range(5):
            if column == 0:
                shown = image
            else:
                top, left = rng.integers(0, 9, size=2)
                shown = padded[top:top + 32, left:left + 32]
                if rng.random() < 0.5:
                    shown = shown[:, ::-1]
            axes[row, column].imshow(shown)
            axes[row, column].axis("off")
        axes[row, 0].set_title(name, fontsize=8, loc="left")
    axes[0, 0].set_title("bus (original)", fontsize=8, loc="left")
    for column in range(1, 5):
        axes[0, column].set_title("altered copy", fontsize=8)
    figure.tight_layout()
    photo_figure(figure)
    plt.show()


# ----------------------------------------------------------------------------------- step 9: label smoothing


def label_smoothing_bars(classes: int = 20, epsilon: float = 0.1) -> None:
    """The target the network is asked to produce: hard (1 and 0) and smoothed."""
    hard = np.zeros(classes)
    hard[0] = 1.0
    smooth = hard * (1 - epsilon) + epsilon / classes
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 2.9), sharey=True)
    for axis, target, title in ((axes[0], hard, "hard target"), (axes[1], smooth, f"smoothed target (ε = {epsilon})")):
        colours = [ORANGE] + [BLUE] * (classes - 1)
        axis.bar(np.arange(1, classes + 1), target, color=colours)
        axis.set(title=title, xlabel="class (1 is the right one)", xticks=[1, 5, 10, 15, 20], ylim=(0, 1.12))
    axes[0].set_ylabel("probability asked for")
    axes[1].text(2.5, smooth[0] - 0.02, f"{smooth[0]:.3f}", color=ORANGE, fontweight="bold", va="top", fontsize=9)
    axes[1].text(5, 0.2, f"the 19 other classes: {smooth[1]:.3f} each\n(bars too short to see)", color=BLUE, fontsize=9)
    figure.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------- step 10: dropout


def dropout_schematic(rate: float = 0.3, units: int = 12) -> None:
    """The same layer at three training updates (random units off) and at prediction time (all on)."""
    rng = np.random.default_rng(11)
    titles = ["update 1", "update 2", "update 3", "when predicting: all on"]
    figure, axis = plt.subplots(figsize=(8.0, 2.9))
    _clean(axis)
    axis.set_xlim(-3.2, units + 0.5)
    axis.set_ylim(-0.7, 4.6)
    for row, title in enumerate(titles):
        y = 3.6 - row
        off = rng.random(units) < rate if row < 3 else np.zeros(units, bool)
        axis.text(-0.6, y, title, ha="right", va="center", fontsize=9)
        for unit in range(units):
            axis.add_patch(Circle((unit + 0.2, y), 0.33, facecolor="#e6e8ec" if off[unit] else SLAB,
                                  edgecolor="#b8bec7" if off[unit] else SLAB_EDGE, linewidth=1.4,
                                  linestyle="--" if off[unit] else "-"))
            if off[unit]:
                axis.plot([unit - 0.0, unit + 0.4], [y - 0.2, y + 0.2], color="#9aa2ad", linewidth=1)
    axis.text(0, -0.5, "Grey dashed units are switched off for that update; each update picks different ones.", fontsize=8.5,
              color="#555")
    figure.tight_layout()
    plt.show()


# ----------------------------------------------------------------------------------- step 11: weight decay


def weight_decay_pull(learning_rate: float = 0.001, weight_decay: float = 0.0712, steps: int = 14040) -> None:
    """A weight of 1 under weight decay when nothing else pushes on it: it shrinks by (1 - lr * wd) at each update."""
    t = np.arange(steps + 1)
    weight = (1 - learning_rate * weight_decay) ** t
    figure, axis = plt.subplots(figsize=(7.6, 2.9))
    axis.plot(t / 351, np.ones_like(t), color=GREY, linestyle="--", linewidth=2, label="no weight decay")
    axis.plot(t / 351, weight, color=BLUE, linewidth=2.4, label="weight decay, nothing pushing back")
    axis.annotate(f"about {weight[-1]:.2f} of its size", xy=(40, weight[-1]), xytext=(22, 0.72),
                  arrowprops=dict(arrowstyle="->", color="#555"), fontsize=9)
    axis.set(xlabel="epoch", ylabel="size of one weight (start = 1)", ylim=(0, 1.1), xlim=(0, 40))
    axis.legend(frameon=False, fontsize=9, loc="lower left")
    figure.tight_layout()
    plt.show()
