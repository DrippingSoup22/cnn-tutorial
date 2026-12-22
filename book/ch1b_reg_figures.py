"""Illustrations for sections 1.7 and 1.8 of chapter 1: dropout, the data tools and the memorizing gap (book/c1-7-weights.qmd, c1-8-data.qmd).

Photos come from CIFAR-100 (never trained on here); toy figures use made-up numbers. Nothing here trains a network.
"""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle

import bookkit as bk
from bookkit import BLUE, GREY, NEW_EDGE, ORANGE, RED, GREEN, SLAB, SLAB_EDGE, photo_figure

NAMES = ("bus", "sunflower", "elephant", "apple")


def _images(names=NAMES):
    """The first training image of each named class, as (name, height x width x 3 uint8 array)."""
    from cnn_tutorial.data import load_cifar100  # imported here: it loads Keras and torch

    cifar = load_cifar100()
    labels = np.array(cifar.fine_class_names)[cifar.train_fine_labels]
    return [(name, cifar.train_images[int(np.flatnonzero(labels == name)[0])].transpose(1, 2, 0)) for name in names]


# ------------------------------------------------------------------------------------------- numbers


def end_accuracy(experiment: str, label_type: str = "fine", kind: str = "accuracy") -> str:
    """Training ('accuracy') or validation ('val_accuracy') accuracy at the last epoch, in percent with one decimal."""
    return f"{bk._history(experiment, label_type)[kind][-1] * 100:.1f}"


def gap(experiment: str, label_type: str = "fine") -> str:
    """Training minus validation accuracy at the last epoch, in percentage points."""
    history = bk._history(experiment, label_type)
    return f"{(history['accuracy'][-1] - history['val_accuracy'][-1]) * 100:.1f}"


# ------------------------------------------------------------------------------------------- opening


def train_vs_validation(experiments: dict) -> None:
    """Training and validation accuracy at the last epoch for several experiments {name: experiment}, fine labels."""
    figure, axis = plt.subplots(figsize=(8.0, 3.2))
    x = np.arange(len(experiments))
    train = [bk._history(e, "fine")["accuracy"][-1] * 100 for e in experiments.values()]
    validation = [bk._history(e, "fine")["val_accuracy"][-1] * 100 for e in experiments.values()]
    axis.bar(x - 0.2, train, 0.4, color=ORANGE, label="training images")
    axis.bar(x + 0.2, validation, 0.4, color=BLUE, label="validation images")
    for position, a, b in zip(x, train, validation):
        axis.text(position - 0.2, a + 1, f"{a:.1f}", ha="center", fontsize=8.5)
        axis.text(position + 0.2, b + 1, f"{b:.1f}", ha="center", fontsize=8.5)
    axis.set(xticks=x, xticklabels=list(experiments), ylim=(0, 118), ylabel="accuracy at the last epoch (%)",
             title="Fine labels: what the network knows about the images it trains on and about new ones")
    axis.title.set_fontsize(9.5)
    axis.legend(loc="upper right", frameon=False, ncol=2, fontsize=8.5)
    figure.tight_layout()
    plt.show()


def memorizing_curve(experiment: str, label_type: str = "fine") -> None:
    """Training and validation accuracy per epoch of one experiment, the gap between them shaded."""
    history = bk._history(experiment, label_type)
    epochs = np.arange(1, len(history["accuracy"]) + 1)
    train, validation = history["accuracy"] * 100, history["val_accuracy"] * 100
    figure, axis = plt.subplots(figsize=(8.0, 3.4))
    axis.plot(epochs, train, color=ORANGE, linewidth=2.4, label="training accuracy")
    axis.plot(epochs, validation, color=BLUE, linewidth=2.4, label="validation accuracy")
    axis.fill_between(epochs, validation, train, color=ORANGE, alpha=0.12)
    axis.text(40, 28, "the gap: known on the training\nimages, not on new ones", fontsize=8.5,
              color="#444", va="center")
    axis.set(xlabel="epoch", ylabel="accuracy (%)", ylim=(0, 105), xlim=(1, len(epochs)))
    axis.legend(loc="lower right", frameon=False)
    figure.tight_layout()
    plt.show()


# ------------------------------------------------------------------------------------------- step 9: dropout


def dropout_network(rate: float = 0.3) -> None:
    """A tiny layer-by-layer network at one training update: dropped units and their connections are grey."""
    rng = np.random.default_rng(4)
    sizes = [4, 8, 8, 3]
    names = ["input", "hidden layer 1", "hidden layer 2\n(dropout here)", "output"]
    off = {2: rng.random(sizes[2]) < rate}
    off[2][[1, 5]] = True  # make sure some are visibly off
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.3))
    for axis, training in zip(axes, (True, False)):
        axis.axis("off")
        axis.grid(False)
        positions = [[(layer * 2.0, (count - 1) / 2 - i) for i in range(count)] for layer, count in enumerate(sizes)]
        active = [np.ones(count, bool) for count in sizes]
        if training:
            active[2] = ~off[2]
        for layer in range(len(sizes) - 1):
            for i, (x0, y0) in enumerate(positions[layer]):
                for j, (x1, y1) in enumerate(positions[layer + 1]):
                    live = active[layer][i] and active[layer + 1][j]
                    axis.plot([x0, x1], [y0, y1], color="#9aa7b6" if live else "#e3e6ea", linewidth=0.7 if live else 0.5,
                              zorder=1)
        for layer, count in enumerate(sizes):
            for i, (x, y) in enumerate(positions[layer]):
                live = active[layer][i]
                axis.add_patch(Circle((x, y), 0.26, facecolor=SLAB if live else "#f0f1f3",
                                      edgecolor=SLAB_EDGE if live else "#b8bec7", linewidth=1.4,
                                      linestyle="-" if live else "--", zorder=3))
            axis.text(layer * 2.0, -4.9, names[layer], ha="center", va="top", fontsize=8)
        axis.set_xlim(-0.5, 6.5)
        axis.set_ylim(-5.9, 4.2)
        axis.set_title("a training update: some units off" if training else "predicting: all units on", fontsize=9.5)
    figure.tight_layout()
    plt.show()


# ------------------------------------------------------------------------------------------- step 10: cutout


def cutout_examples(sides=(8, 12, 16), seed: int = 3) -> None:
    """Real images with a square cut out, for the three sizes of the pilot (filled with the mean colour of the data)."""
    import torch
    from cnn_tutorial.data import Cutout, compute_channel_mean_and_std, load_cifar100

    cifar = load_cifar100()
    mean, _ = compute_channel_mean_and_std(cifar.train_images)
    fill = tuple(float(value) for value in mean)  # the mean colour, on the 0 to 1 scale
    torch.manual_seed(seed)
    images = _images()
    figure, axes = plt.subplots(len(images), 1 + len(sides), figsize=(6.4, 5.6))
    for row, (name, image) in enumerate(images):
        tensor = torch.from_numpy(image.transpose(2, 0, 1).copy()).float() / 255
        axes[row, 0].imshow(image)
        if row == 0:
            axes[row, 0].set_title("original", fontsize=8)
        axes[row, 0].text(-0.06, 0.5, name, transform=axes[row, 0].transAxes, fontsize=8, ha="right", va="center")
        for column, side in enumerate(sides, start=1):
            cut = Cutout(side, fill)
            torch.manual_seed(seed * 100 + row * 10 + column)
            axes[row, column].imshow(cut(tensor).permute(1, 2, 0).numpy())
            if row == 0:
                axes[row, column].set_title(f"{side} × {side} pixels", fontsize=8)
    for axis in axes.ravel():
        axis.axis("off")
    figure.tight_layout()
    figure.subplots_adjust(left=0.14)
    photo_figure(figure)
    plt.show()


# ------------------------------------------------------------------------------------------- step 11: TrivialAugment

OPERATIONS = ["Identity", "ShearX", "ShearY", "TranslateX", "TranslateY", "Rotate", "Brightness", "Color",
              "Contrast", "Sharpness", "Posterize", "Solarize", "AutoContrast", "Equalize"]


def trivial_augment_operations(image_name: str = "sunflower", strength: int = 15) -> None:
    """The 14 operations of TrivialAugment (wide) applied to one real image at one fixed strength (0 to 30).

    In training, one operation and one strength are drawn at random for every image; here they are shown side by side.
    """
    import torch
    from torchvision.transforms import InterpolationMode
    from torchvision.transforms import v2

    augment = v2.TrivialAugmentWide()
    image = dict(_images((image_name,)))[image_name]
    tensor = torch.from_numpy(image.transpose(2, 0, 1).copy())
    figure, axes = plt.subplots(3, 5, figsize=(7.6, 5.0))
    axes[0, 0].imshow(image)
    axes[0, 0].set_title("original", fontsize=8, fontweight="bold")
    for axis, operation in zip(axes.ravel()[1:], OPERATIONS):
        magnitudes = augment._AUGMENTATION_SPACE[operation][0](augment.num_magnitude_bins, 32, 32)
        magnitude = 0.0 if magnitudes is None else float(magnitudes[strength])
        shown = augment._apply_image_or_video_transform(tensor, operation, magnitude, InterpolationMode.NEAREST,
                                                        fill={torch.Tensor: None})
        axis.imshow(shown.permute(1, 2, 0).numpy())
        axis.set_title(operation, fontsize=8)
    for axis in axes.ravel():
        axis.axis("off")
    figure.tight_layout()
    photo_figure(figure)
    plt.show()


# ------------------------------------------------------------------------------------------- step 12: mixing


def mixing_examples(first: str = "bus", second: str = "apple", lam: float = 0.6) -> None:
    """Two real images, their MixUp blend and their CutMix paste, with the mixed label of each."""
    images = dict(_images((first, second)))
    a, b = images[first].astype(float), images[second].astype(float)
    mixup = (lam * a + (1 - lam) * b).round().astype(np.uint8)
    side = int(round(32 * np.sqrt(1 - lam)))  # the pasted box covers 1 - lam of the area
    cutmix = a.copy()
    top, left = 6, 15
    bottom, right = min(top + side, 32), min(left + side, 32)  # the box may stick out of the image: clip it
    cutmix[top:bottom, left:right] = b[top:bottom, left:right]
    covered = (bottom - top) * (right - left) / 32 ** 2  # the label follows the pasted area, not the drawn box
    figure, axes = plt.subplots(1, 4, figsize=(8.0, 2.7))
    shown = [(a.astype(np.uint8), f"image A\n100% {first}"), (b.astype(np.uint8), f"image B\n100% {second}"),
             (mixup, f"MixUp\n{lam:.0%} {first} + {1 - lam:.0%} {second}"),
             (cutmix.astype(np.uint8), f"CutMix\n{1 - covered:.0%} {first} + {covered:.0%} {second}")]
    for axis, (picture, title) in zip(axes, shown):
        axis.imshow(picture)
        axis.set_title(title, fontsize=8.5)
        axis.axis("off")
    figure.tight_layout()
    photo_figure(figure)
    plt.show()


# ------------------------------------------------------------------------------------------- step 13: EMA


def ema_toy(momentum: float = 0.9, steps: int = 300) -> None:
    """A made-up weight that wanders around a slowly rising value, and its exponential moving average.

    Left: the noise stays large (a constant learning rate). Right: the noise shrinks to zero (a cosine schedule).
    """
    rng = np.random.default_rng(2)
    t = np.arange(steps)
    truth = 1 - np.exp(-t / 90)
    noise = rng.normal(size=steps)
    shrink = 0.5 * (1 + np.cos(np.pi * t / steps))
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 3.0), sharey=True)
    for axis, scale, title in ((axes[0], np.full(steps, 0.25), "rate stays high: the weight is noisy"),
                               (axes[1], 0.25 * shrink, "rate falls to zero: the noise dies away")):
        raw = truth + scale * noise
        average = np.zeros(steps)
        value = raw[0]
        for index in range(steps):
            value = momentum * value + (1 - momentum) * raw[index]
            average[index] = value
        axis.plot(t, raw, color=GREY, linewidth=1, label="the weight at each update")
        axis.plot(t, average, color=ORANGE, linewidth=2.4, label="its moving average")
        axis.set(title=title, xlabel="update")
        axis.title.set_fontsize(9.5)
    axes[0].set_ylabel("value of one weight (made up)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower right")
    figure.tight_layout()
    plt.show()


# ------------------------------------------------------------------------------------------- pilots and summary


def pilot_bars(tools: list[str], title_of: dict | None = None) -> None:
    """Fine validation accuracy of each pilot candidate (one seed), picked one in orange, one panel per tool."""
    pilots = pd.read_csv(bk.BOOK_DATA / "ch15_pilots.csv")
    figure, axes = plt.subplots(1, len(tools), figsize=(2.8 * len(tools) + 1.2, 2.9), squeeze=False)
    for axis, tool in zip(axes[0], tools):
        rows = pilots[pilots["tool"] == tool]
        colours = [ORANGE if picked else BLUE for picked in rows["picked"]]
        axis.bar(rows["candidate"].astype(str), rows["fine_validation"], color=colours)
        for position, value in enumerate(rows["fine_validation"]):
            axis.text(position, value + 0.15, f"{value:.1f}", ha="center", fontsize=8)
        axis.set(ylim=(rows["fine_validation"].min() - 3, rows["fine_validation"].max() + 1.2),
                 title=(title_of or {}).get(tool, tool), xlabel="candidate")
        axis.title.set_fontsize(9.5)
    axes[0][0].set_ylabel("fine validation accuracy (%)\n(one seed)")
    figure.tight_layout()
    plt.show()


def summary_changes(steps: pd.DataFrame, names: list[str]) -> None:
    """Change of each step against its reference, coarse and fine, with the threshold band; used = filled, not used here = hollow."""
    figure, axes = plt.subplots(1, 2, figsize=(8.6, 3.4), sharey=True)
    y = np.arange(len(names))[::-1]
    for axis, label_type in zip(axes, ("coarse", "fine")):
        for position, name in zip(y, names):
            row = steps.loc[name]
            difference, threshold = row[f"{label_type}_difference"], row[f"{label_type}_threshold"]
            axis.barh(position, 2 * threshold, left=-threshold, height=0.62, color="#e4e7ec", zorder=1)
            axis.plot(difference, position, "o", markersize=9, markeredgecolor=BLUE, markeredgewidth=2,
                      markerfacecolor=BLUE if row["kept"] else "white", zorder=3)
        axis.axvline(0, color="#555", linewidth=0.8)
        axis.set(title=f"{label_type} labels", xlabel="change vs the reference (points)")
        axis.title.set_fontsize(10)
    axes[0].set_yticks(y, [name.replace("_", " ") for name in names])
    axes[0].plot([], [], "o", color=BLUE, label="used")
    axes[0].plot([], [], "o", markerfacecolor="white", markeredgecolor=BLUE, markeredgewidth=2, label="not used here")
    axes[0].plot([], [], "s", color="#e4e7ec", markersize=10, label="noise band (the threshold)")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    figure.tight_layout()
    plt.show()
