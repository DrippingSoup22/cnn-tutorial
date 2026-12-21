"""Teaching figures for the page "How a network learns" (book/c0-1-learning.qmd). Nothing here trains a network.

Toy figures are drawn with made-up numbers on purpose (they show an idea); the two real curves come from
the saved histories through `bookkit._history`.
"""
import pickle

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

import bookkit as bk
from bookkit import BLUE, GREEN, GREY, NEW_EDGE, NEW_FILL, ORANGE, RED, SLAB, SLAB_EDGE


PURPLE = "#7b4fa3"


def _clean(axis) -> None:
    axis.axis("off")
    axis.grid(False)


# ------------------------------------------------------------------------------------ 1. image as numbers


def load_train_image(index: int = 9) -> tuple[np.ndarray, str]:
    """One CIFAR-100 training image (3, 32, 32) uint8 and its fine class name, read from the extracted archive."""
    folder = bk.DATA_DIR / "downloads" / "cifar-100-python" / "cifar-100-python"
    with open(folder / "train", "rb") as file:
        train = pickle.load(file, encoding="bytes")
    with open(folder / "meta", "rb") as file:
        meta = pickle.load(file, encoding="bytes")
    image = train[b"data"][index].reshape(3, 32, 32)
    return image, meta[b"fine_label_names"][train[b"fine_labels"][index]].decode()


def image_as_numbers(image: np.ndarray, name: str, top: int = 12, left: int = 12, size: int = 6) -> None:
    """The image enlarged, a patch of it with its numbers (green channel), and the R, G, B planes."""
    figure = plt.figure(figsize=(9.0, 3.4))
    grid = figure.add_gridspec(1, 3, width_ratios=[1, 1.35, 1.6], wspace=0.12)
    rgb = image.transpose(1, 2, 0)
    # 1. the whole image with the patch marked
    axis = figure.add_subplot(grid[0])
    axis.imshow(rgb, interpolation="nearest")
    axis.add_patch(Rectangle((left - 0.5, top - 0.5), size, size, fill=False, edgecolor=ORANGE, linewidth=2))
    axis.set_title(f"the image ({name})\n3 × 32 × 32 values", fontsize=9)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(False)
    # 2. the patch with the numbers of the green channel
    axis = figure.add_subplot(grid[1])
    patch = image[1, top:top + size, left:left + size]
    numbers = []
    axis.imshow(patch, cmap="Greens", vmin=0, vmax=255, interpolation="nearest")
    for row in range(size):
        for column in range(size):
            value = patch[row, column]
            numbers.append((axis.text(column, row, str(value), ha="center", va="center", fontsize=9,
                                      fontweight="bold"), value))
    axis.set_title(f"orange patch, green channel\n{size} × {size} pixels, each 0-255", fontsize=9)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.grid(False)
    # 3. the three colour planes
    inner = grid[2].subgridspec(1, 3, wspace=0.08)
    for channel, (name_, cmap) in enumerate((("red", "Reds"), ("green", "Greens"), ("blue", "Blues"))):
        axis = figure.add_subplot(inner[channel])
        axis.imshow(image[channel], cmap=cmap, vmin=0, vmax=255, interpolation="nearest")
        axis.set_title(f"{name_}\n32 × 32", fontsize=9)
        axis.set_xticks([])
        axis.set_yticks([])
        axis.grid(False)
    figure.subplots_adjust(left=0.01, right=0.99, top=0.82, bottom=0.04)
    bk.photo_figure(figure)
    for text, value in numbers:  # the numbers sit on the green cells, so they stay black
        text.set_color("black")
    plt.show()


# ------------------------------------------------------------------------------------ 2. parameters


def layer_diagram() -> None:
    """Three inputs, two neurons: each neuron is a weighted sum plus a bias. Counts the parameters."""
    figure, axis = plt.subplots(figsize=(8.0, 3.3))
    _clean(axis)
    axis.set_xlim(0, 10)
    axis.set_ylim(0, 5.2)
    inputs = [(1.0, 4.0), (1.0, 2.6), (1.0, 1.2)]
    neurons = [(5.0, 3.5), (5.0, 1.7)]
    for index, (x, y) in enumerate(inputs):
        axis.add_patch(Circle((x, y), 0.4, facecolor=SLAB, edgecolor=SLAB_EDGE, linewidth=1.6, zorder=3))
        axis.text(x, y, f"x{index + 1}", ha="center", va="center", fontsize=9, zorder=4)
    axis.text(1.0, 0.35, "inputs\n(3 numbers)", ha="center", fontsize=8.5, color="#444")
    for neuron, (nx, ny) in enumerate(neurons):
        axis.add_patch(Circle((nx, ny), 0.55, facecolor=NEW_FILL, edgecolor=NEW_EDGE, linewidth=1.8, zorder=3))
        axis.text(nx, ny, "sum", ha="center", va="center", fontsize=9, zorder=4)
        for x, y in inputs:
            axis.plot([x + 0.4, nx - 0.55], [y, ny + (y - ny) * 0.08], color=BLUE, linewidth=1.3, zorder=1)
        axis.text(nx + 0.75, ny, f"+ bias\n= output {neuron + 1}", ha="left", va="center", fontsize=8.5, color="#444")
    axis.text(3.0, 4.75, "each line carries a weight (a learned number)", fontsize=8.5, color=BLUE, ha="center")
    axis.text(5.0, 0.35, "one layer = 2 weighted sums", ha="center", fontsize=8.5, color="#444")
    axis.text(7.6, 4.45, "parameters:\n3 × 2 weights + 2 biases\n= 8", fontsize=10, fontweight="bold",
              ha="left", va="center", color="#333")
    figure.tight_layout()
    plt.show()


# ------------------------------------------------------------------------------------ 3. softmax and loss


def softmax(scores: np.ndarray) -> np.ndarray:
    exp = np.exp(scores - scores.max())
    return exp / exp.sum()


def loss_examples() -> dict:
    """Two toy predictions over 5 classes (class 2 is right): bars of probabilities and the loss of each."""
    classes = ["cat", "dog", "bus", "tree", "fish"]
    correct = 2
    predictions = {"good prediction": softmax(np.array([0.2, 0.0, 3.0, -0.5, 0.1])),
                   "bad prediction": softmax(np.array([2.5, 1.0, -0.3, 0.2, 0.0]))}
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), sharey=True)
    result = {}
    for axis, (title, probabilities) in zip(axes, predictions.items()):
        colours = [GREEN if index == correct else GREY for index in range(len(classes))]
        axis.bar(classes, probabilities, color=colours)
        shown = round(float(probabilities[correct]), 3)  # the loss is computed from the printed probability
        loss = -np.log(shown)
        result[title] = loss
        axis.set_ylim(0, 1.08)
        axis.set_title(title, fontsize=10)
        axis.text(0.97, 0.95, f"probability of the right class: {shown:.3f}\n"
                  f"loss = -ln({shown:.3f}) = {loss:.2f}", transform=axis.transAxes,
                  ha="right", va="top", fontsize=8.5,
                  bbox=dict(boxstyle="round", facecolor="white", edgecolor="#ccc"))
        axis.tick_params(labelsize=8.5)
    axes[0].set_ylabel("probability", fontsize=9)
    figure.text(0.5, 0.0, "green bar = the correct class (bus)", ha="center", fontsize=8.5, color="#444")
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    plt.show()
    return result


def chance_losses(class_counts: tuple[int, ...]) -> dict:
    """The loss of a network that gives every class the same probability: ln K."""
    return {k: float(np.log(k)) for k in class_counts}


# ------------------------------------------------------------------------------------ 4-5. descent


def _loss_curve(x):
    """A toy loss with one valley and a gentle bump on the left."""
    return 0.5 * (x - 2.0) ** 2 + 0.35 * np.sin(1.6 * x) + 1.0


def _slope(x, step=1e-4):
    return (_loss_curve(x + step) - _loss_curve(x - step)) / (2 * step)


def _path(start: float, learning_rate: float, updates: int) -> np.ndarray:
    points = [start]
    for _ in range(updates):
        points.append(points[-1] - learning_rate * _slope(points[-1]))
    return np.array(points)


def _draw_descent(axis, path: np.ndarray, colour: str, title: str) -> None:
    grid = np.linspace(-1.5, 5.5, 300)
    axis.plot(grid, _loss_curve(grid), color="#555", linewidth=2)
    axis.plot(path, _loss_curve(path), "-", color=colour, linewidth=1.2, alpha=0.7, zorder=3)
    axis.scatter(path, _loss_curve(path), s=34, color=colour, zorder=4)
    axis.scatter(path[:1], _loss_curve(path[:1]), s=80, facecolor="white", edgecolor=colour, linewidth=2, zorder=5)
    axis.set(xlabel="one weight", title=title)
    axis.set_ylim(0, 8)
    axis.set_xlim(-1.5, 5.5)
    axis.set_xticks([])
    axis.set_yticks([])


def descent_figure() -> None:
    """One weight, the loss as a hill-and-valley curve, and a few updates downhill."""
    figure, axis = plt.subplots(figsize=(8.0, 3.2))
    path = _path(-1.0, 0.25, 16)
    _draw_descent(axis, path, ORANGE, "")
    axis.set_ylabel("loss")
    axis.annotate("start: random weight,\nhigh loss", xy=(path[0], _loss_curve(path[0])), xytext=(-1.2, 6.9),
                  fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#555"))
    axis.annotate("each update: a small step\nin the downhill direction", xy=(path[2], _loss_curve(path[2])),
                  xytext=(1.5, 5.6), fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#555"))
    axis.annotate("after 16 updates: close to the\nbottom of the valley, a low loss", xy=(path[-1], _loss_curve(path[-1])),
                  xytext=(-1.3, 0.6),
                  fontsize=8.5, arrowprops=dict(arrowstyle="->", color="#555"))
    figure.tight_layout()
    plt.show()


def learning_rate_figure() -> None:
    """The same loss curve with a step that is too small, about right, and too big."""
    figure, axes = plt.subplots(1, 3, figsize=(9.0, 3.1), sharey=True)
    settings = [("too small", 0.03, 16, BLUE, "after 16 updates the weight\nhas hardly moved"),
                ("about right", 0.25, 16, GREEN, "reaches the bottom\nof the valley"),
                ("too big", 2.1, 8, RED, "jumps from side to side,\nthe loss stays high")]
    for axis, (name, learning_rate, updates, colour, note) in zip(axes, settings):
        path = _path(-1.0, learning_rate, updates)
        _draw_descent(axis, path, colour, f"learning rate {name}")
        axis.text(0.5, 0.4 if name == "too big" else 0.9, note, transform=axis.transAxes, ha="center", va="top", fontsize=8.5,
                  bbox=dict(boxstyle="round", facecolor="white", edgecolor="#ccc"))
    axes[0].set_ylabel("loss")
    figure.tight_layout()
    plt.show()


def real_lr_curves(experiments: dict[str, str], reference: str, reference_label: str) -> None:
    """Validation accuracy per epoch of one-seed pilot runs that differ only in the learning rate, and the
    three-seed mean of the book's own setting (blue, thick)."""
    figure, axis = plt.subplots(figsize=(8.0, 3.2))
    history = bk._history(reference, "coarse")["val_accuracy"] * 100
    axis.plot(np.arange(1, len(history) + 1), history, color=BLUE, linewidth=2.8, label=reference_label)
    for (experiment, label), colour in zip(experiments.items(), (GREEN, PURPLE, RED)):
        history = bk._history(experiment, "coarse")["val_accuracy"] * 100
        axis.plot(np.arange(1, len(history) + 1), history, color=colour, linewidth=1.8, label=label)
    axis.set(xlabel="epoch", ylabel="validation accuracy (%)")
    axis.legend(frameon=False, fontsize=9, loc="center right", bbox_to_anchor=(1.0, 0.32))
    figure.tight_layout()
    plt.show()


# ------------------------------------------------------------------------------------ 6. the loop


def _box(axis, x, y, width, height, text, fill=SLAB, edge=SLAB_EDGE, fontsize=9):
    axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle="round,pad=0.03,rounding_size=0.15",
                                  facecolor=fill, edgecolor=edge, linewidth=1.6))
    axis.text(x + width / 2, y + height / 2, text, ha="center", va="center", fontsize=fontsize, linespacing=1.25)


def _arrow(axis, start, end, rad=0.0):
    axis.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=14, color="#555", linewidth=1.4,
                                   connectionstyle=f"arc3,rad={rad}"))


def training_loop(batch: int, updates: int, epochs: int) -> None:
    """The training loop as four boxes in a circle; the numbers are those of chapter 1."""
    figure, axis = plt.subplots(figsize=(8.4, 3.4))
    _clean(axis)
    axis.set_xlim(0, 12)
    axis.set_ylim(0, 4.6)
    _box(axis, 0.2, 2.6, 2.6, 1.3, f"1. take a batch\n({batch} images)")
    _box(axis, 3.6, 2.6, 2.6, 1.3, "2. guess:\nthe network predicts")
    _box(axis, 7.0, 2.6, 2.4, 1.3, "3. measure\nthe loss")
    _box(axis, 7.0, 0.5, 2.4, 1.3, "4. adjust the weights\n(one update)", fill=NEW_FILL, edge=NEW_EDGE)
    _arrow(axis, (2.85, 3.25), (3.55, 3.25))
    _arrow(axis, (6.25, 3.25), (6.95, 3.25))
    _arrow(axis, (8.2, 2.55), (8.2, 1.85))
    _arrow(axis, (6.95, 1.15), (1.5, 2.55), rad=-0.25)
    axis.text(3.3, 0.55, "repeat with the next batch", fontsize=8.5, color="#444", ha="center", rotation=0)
    axis.text(10.0, 3.7, f"{updates} updates = about every\ntraining image seen once\n= 1 epoch", fontsize=9, va="top")
    axis.text(10.0, 1.7, f"chapter 1: {epochs} epochs", fontsize=9, va="top", fontweight="bold")
    figure.tight_layout()
    plt.show()


# ------------------------------------------------------------------------------------ 7. splits


def split_bar(train: int, validation: int, test: int) -> None:
    """One bar split into the three sets, with what each is for."""
    total = train + validation + test
    figure, axis = plt.subplots(figsize=(8.4, 2.6))
    _clean(axis)
    axis.set_xlim(0, total)
    axis.set_ylim(-1.8, 2.2)
    parts = [("training", train, BLUE, "the network learns from these"),
             ("validation", validation, ORANGE, "used to choose between versions"),
             ("test", test, GREEN, "kept hidden until the very end")]
    left = 0
    for level, (name, count, colour, note) in enumerate(parts):
        axis.add_patch(Rectangle((left, 0.3), count, 1.0, facecolor=colour, edgecolor="white", alpha=0.85))
        centre = left + count / 2
        if count > total * 0.1:
            axis.text(centre, 0.8, f"{name}\n{count:,}", ha="center", va="center", fontsize=9, color="white",
                      fontweight="bold")
        else:
            axis.text(centre, 1.4, f"{name} {count:,}", ha="center", va="bottom", fontsize=9, color="#333",
                      fontweight="bold")
        y = -0.15 - 0.6 * level
        axis.plot([centre, centre], [0.3, y + 0.05], color="#999", linewidth=0.8, zorder=0)
        axis.text(min(centre, total) if level == 0 else total, y, note, ha="center" if level == 0 else "right",
                  va="top", fontsize=8.5, color="#333")
        left += count
    axis.text(0, 1.9, f"{total:,} labelled images of the CIFAR-100 training and test files", fontsize=9, color="#444")
    figure.tight_layout()
    plt.show()


# ------------------------------------------------------------------------------------ 9. read a curve


def reading_guide(experiment: str = "01_depth") -> None:
    """A 2x2 reading guide: accuracy and loss, training and validation, with notes on what to look at."""
    history = bk._history(experiment, "coarse")
    epochs = np.arange(1, len(history["accuracy"]) + 1)
    figure, axes = plt.subplots(2, 2, figsize=(9.2, 6.0), sharex=True)
    for column, (kind, scale, unit) in enumerate((("accuracy", 100, "accuracy (%)"), ("loss", 1, "loss"))):
        training, validation = history[kind] * scale, history[f"val_{kind}"] * scale
        axis = axes[0, column]
        axis.plot(epochs, training, color=ORANGE, linewidth=2.2, label="training")
        axis.plot(epochs, validation, color=BLUE, linewidth=2.2, label="validation")
        axis.set(ylabel=unit, title=f"{kind}: training and validation")
        axis.legend(frameon=False, fontsize=8.5, loc="center right")
        axis = axes[1, column]
        axis.plot(epochs, training - validation if kind == "accuracy" else validation - training,
                  color=RED, linewidth=2.2)
        axis.axhline(0, color="#888", linewidth=1)
        axis.set(xlabel="epoch", ylabel="gap (points)" if kind == "accuracy" else "gap in loss",
                 title="the gap" if kind == "loss" else "the gap")
    peak = int(np.argmin(history["val_loss"]))
    top_left, top_right, bottom_left, bottom_right = axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1]
    best = int(np.argmax(history["val_accuracy"]))
    top_left.annotate("1. where does validation stop rising?\nthe best epoch shows when\nmemorizing starts",
                      xy=(epochs[best], history["val_accuracy"][best] * 100),
                      xytext=(epochs[len(epochs) // 3], history["val_accuracy"][best] * 100 - 21), fontsize=8,
                      arrowprops=dict(arrowstyle="->", color="#555"))
    top_right.annotate("2. when does validation loss turn\nupward? the network is memorizing",
                       xy=(epochs[peak], history["val_loss"][peak]),
                       xytext=(epochs[1], history["val_loss"].max() * 0.8), fontsize=8,
                       arrowprops=dict(arrowstyle="->", color="#555"))
    bottom_left.annotate("3. a growing gap means\noverfitting", xy=(epochs[-2], (history["accuracy"][-2] - history["val_accuracy"][-2]) * 100),
                         xytext=(epochs[len(epochs) // 2], 4),
                         fontsize=8, arrowprops=dict(arrowstyle="->", color="#555"))
    bottom_right.annotate("4. validation loss above\ntraining loss: the same story",
                          xy=(epochs[-2], history["val_loss"][-2] - history["loss"][-2]),
                          xytext=(epochs[len(epochs) // 2], 0.3),
                          fontsize=8, arrowprops=dict(arrowstyle="->", color="#555"))
    figure.tight_layout()
    plt.show()
