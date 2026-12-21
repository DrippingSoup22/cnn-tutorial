"""Figures and the saved model for the page `book/c0-2-cnn.qmd` (how a CNN sees). Nothing here trains a network."""
import json
from functools import lru_cache

import cnn_tutorial  # noqa: F401  (first: Keras with the torch backend, channels first)
import keras
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from numpy.lib.stride_tricks import sliding_window_view

import bookkit as bk
from bookkit import BLUE, GREEN, GREY, NEW_EDGE, NEW_FILL, ORANGE, RED, SLAB, SLAB_EDGE, photo_figure

from cnn_tutorial.data import (build_normalization_layer, compute_channel_mean_and_std, load_cifar100,
                               split_train_validation)
from cnn_tutorial.training import DEFAULT_RUNS_DIR

# The final configuration of chapter 1 (the experiment `01_label_smoothing`): widths, convolutions per block, head.
FINAL_EXPERIMENT = "01_label_smoothing"
FINAL_WIDTHS, FINAL_CONVS_PER_BLOCK = (32, 64, 128), 2


def _clean(axis) -> None:
    axis.axis("off")
    axis.grid(False)


# ------------------------------------------------------------------------------------------ data and model


@lru_cache(maxsize=1)
def data():
    """CIFAR-100, the training/validation split of chapter 1 and the channel statistics of the 45,000 training images."""
    cifar = load_cifar100()
    train_indices, validation_indices = split_train_validation(cifar.train_fine_labels, seed=0)
    mean, std = compute_channel_mean_and_std(cifar.train_images[train_indices])
    return cifar, validation_indices, mean, std


def validation_images(count: int):
    """The first `count` validation images (uint8, 3 x 32 x 32) and their fine labels."""
    cifar, validation_indices, _, _ = data()
    chosen = validation_indices[:count]
    return cifar.train_images[chosen], cifar.train_fine_labels[chosen]


def to_picture(image_uint8: np.ndarray) -> np.ndarray:
    """A 3 x 32 x 32 uint8 image as a 32 x 32 x 3 float array in [0, 1], ready for imshow."""
    return image_uint8.transpose(1, 2, 0) / 255


@lru_cache(maxsize=1)
def final_model() -> keras.Model:
    """The final network of chapter 1 with the weights of seed 0 (fine labels), rebuilt and loaded from the saved run."""
    _, _, mean, std = data()
    layers = [keras.Input((3, 32, 32)), build_normalization_layer(mean, std)]
    for width in FINAL_WIDTHS:
        for _ in range(FINAL_CONVS_PER_BLOCK):
            layers += [keras.layers.Conv2D(width, 3, padding="same"), keras.layers.ReLU()]
        layers.append(keras.layers.MaxPooling2D())
    layers += [keras.layers.GlobalAveragePooling2D(), keras.layers.Dense(128, activation="relu"),
               keras.layers.Dense(100, activation="softmax")]
    model = keras.Sequential(layers)
    model.load_weights(DEFAULT_RUNS_DIR / FINAL_EXPERIMENT / "fine" / "seed_0" / "model.weights.h5")
    return model


def check_model() -> float:
    """Check the loading: the rebuilt model must have the saved parameter count and reproduce the saved validation
    accuracy (within 0.1 point) on all validation images. Returns the saved accuracy (0 to 1)."""
    saved = json.loads((DEFAULT_RUNS_DIR / FINAL_EXPERIMENT / "fine" / "seed_0" / "result.json").read_text())
    model = final_model()
    images, labels = validation_images(len(data()[1]))
    predictions = model.predict(images.astype("float32") / 255, verbose=0).argmax(axis=1)
    measured = float((predictions == labels).mean())
    assert model.count_params() == saved["parameter_count"], "the rebuilt model differs from the saved one"
    weights = DEFAULT_RUNS_DIR / FINAL_EXPERIMENT / "fine" / "seed_0" / "model.weights.h5"
    _, _, mean, std = data()
    assert abs(measured - saved["validation_accuracy"]) < 0.001, (
        f"loading check failed: measured {measured}, saved {saved['validation_accuracy']}; weights {weights} "
        f"(modified {weights.stat().st_mtime}), {len(labels)} validation images, mean {mean.ravel()}, std {std.ravel()}")
    return saved["validation_accuracy"]


def layer_output(image_uint8: np.ndarray, layer_index: int) -> np.ndarray:
    """The output of one layer of the final model for one image, as an array (channels, height, width)."""
    model = final_model()
    probe = keras.Model(model.inputs, model.layers[layer_index].output)
    return np.asarray(probe.predict((image_uint8.astype("float32") / 255)[None], verbose=0))[0]


# ------------------------------------------------------------------------------------------ small helpers

SHOWN_IMAGE = 2  # index in the first 500 validation images: a castle, correctly classified by the final model


def shown_image() -> np.ndarray:
    """The one real image the page uses everywhere (uint8, 3 x 32 x 32)."""
    return validation_images(SHOWN_IMAGE + 1)[0][SHOWN_IMAGE]


def correlate(image: np.ndarray, kernel: np.ndarray, padding: int = 0) -> np.ndarray:
    """Slide `kernel` over `image` (stride 1) and sum the products at every position; `padding` rings of zeros."""
    padded = np.pad(image, padding)
    windows = sliding_window_view(padded, kernel.shape)
    return (windows * kernel).sum(axis=(-2, -1))


def _grid(axis, values, x0, y_top, cell=1.0, fill="white", edge=SLAB_EDGE, fontsize=10, fills=None, fmt="{:g}"):
    """A grid of numbers with its top-left corner at (x0, y_top)."""
    rows, columns = values.shape
    for r in range(rows):
        for c in range(columns):
            colour = fills[r][c] if fills is not None else fill
            axis.add_patch(Rectangle((x0 + c * cell, y_top - (r + 1) * cell), cell, cell, facecolor=colour,
                                     edgecolor=edge, linewidth=1))
            axis.text(x0 + (c + 0.5) * cell, y_top - (r + 0.5) * cell, fmt.format(values[r, c]), ha="center",
                      va="center", fontsize=fontsize)


def _outline(axis, x0, y_top, rows, columns, colour=ORANGE, cell=1.0, width=2.6):
    axis.add_patch(Rectangle((x0, y_top - rows * cell), columns * cell, rows * cell, fill=False, edgecolor=colour,
                             linewidth=width, zorder=5))


# ------------------------------------------------------------------------------------------ 1. convolution


def convolution_steps() -> None:
    """A 6 x 6 array, a 3 x 3 filter, the products at one position and the whole 4 x 4 result, computed."""
    image = np.array([[9, 9, 9, 1, 1, 1], [9, 8, 9, 1, 2, 1], [9, 9, 8, 1, 1, 1],
                      [8, 9, 9, 2, 1, 1], [9, 9, 9, 1, 1, 2], [9, 9, 8, 1, 1, 1]])
    kernel = np.array([[1, 0, -1], [1, 0, -1], [1, 0, -1]])
    result = correlate(image, kernel)
    row, column = 1, 1
    patch = image[row:row + 3, column:column + 3]
    products = patch * kernel
    assert products.sum() == result[row, column]
    figure, axis = plt.subplots(figsize=(8.6, 3.3))
    _clean(axis)
    axis.set_xlim(-0.3, 26.3)
    axis.set_ylim(-1.0, 8.0)
    titles = [(0, "image (6 × 6)"), (8.6, "filter (3 × 3)"), (13.0, "patch × filter"), (19.6, "result (4 × 4)")]
    for x, text in titles:
        axis.text(x, 7.4, text, fontsize=10, fontweight="bold")
    shade = [["#dbe7f1" if image[r, c] > 5 else "#f4f4f4" for c in range(6)] for r in range(6)]
    _grid(axis, image, 0, 7.0, fills=shade)
    _outline(axis, column, 7.0 - row, 3, 3)
    _grid(axis, kernel, 8.6, 5.5, fill=NEW_FILL, edge=NEW_EDGE)
    _grid(axis, products, 13.0, 5.5, fill="white")
    axis.text(14.5, 2.0, f"sum = {products.sum()}", ha="center", fontsize=10, fontweight="bold", color=ORANGE)
    axis.text(8.6, 2.0, "each patch value\nis multiplied by the\nfilter value above it", fontsize=9.5, color="#444", va="top")
    for x_start, x_end in ((6.2, 8.4), (12.1, 12.9), (16.2, 19.3)):
        axis.annotate("", xy=(x_end, 4.0), xytext=(x_start, 4.0), arrowprops=dict(arrowstyle="-|>", color="#777"))
    fills = [["#f9d3a9" if (r, c) == (row, column) else "white" for c in range(4)] for r in range(4)]
    _grid(axis, result, 19.6, 6.0, cell=1.2, fills=fills)
    _outline(axis, 19.6 + column * 1.2, 6.0 - row * 1.2, 1, 1, cell=1.2)
    axis.text(0, -0.9, "large and positive: the patch looks like the filter (bright left, dark right);\nnear zero or negative: it does not (negative means the opposite edge).",
              fontsize=9.5, color="#444")
    figure.tight_layout()
    plt.show()


def padding_figure() -> None:
    """Without padding a 3 x 3 filter shrinks a 5 x 5 image to 3 x 3; with a ring of zeros the size stays."""
    image = np.arange(1, 26).reshape(5, 5) % 7 + 1
    kernel = np.ones((3, 3)) / 9
    valid, same = correlate(image, kernel), correlate(image, kernel, padding=1)
    figure, axes = plt.subplots(1, 3, figsize=(8.6, 2.5))
    for axis in axes:
        _clean(axis)
        axis.set_aspect("equal")
    padded = np.pad(image, 1)
    shade = [["#e4e4e4" if (r in (0, 6) or c in (0, 6)) else "white" for c in range(7)] for r in range(7)]
    _grid(axes[0], padded, 0, 7, fills=shade, fontsize=9)
    axes[0].set_xlim(-0.2, 7.2), axes[0].set_ylim(-0.2, 7.2)
    axes[0].set_title("5 × 5 image with a ring of zeros", fontsize=10, fontweight="bold")
    _grid(axes[1], valid, 0, 3, fill=NEW_FILL, edge=NEW_EDGE, fontsize=9.5, fmt="{:.1f}")
    axes[1].set_xlim(-0.2, 3.2), axes[1].set_ylim(-0.2, 3.2)
    axes[1].set_title("no padding: result 3 × 3", fontsize=10, fontweight="bold")
    _grid(axes[2], same, 0, 5, fill=NEW_FILL, edge=NEW_EDGE, fontsize=9.5, fmt="{:.1f}")
    axes[2].set_xlim(-0.2, 5.2), axes[2].set_ylim(-0.2, 5.2)
    axes[2].set_title("with padding: result 5 × 5", fontsize=10, fontweight="bold")
    figure.tight_layout()
    plt.show()


def classic_filters(image_uint8: np.ndarray) -> None:
    """Three hand-made filters applied to the grey version of a real image (photo figure)."""
    grey = to_picture(image_uint8).mean(axis=2)
    filters = [("vertical edges", np.array([[1, 0, -1]] * 3)), ("horizontal edges", np.array([[1, 0, -1]] * 3).T),
               ("blur", np.ones((3, 3)) / 9)]
    figure, axes = plt.subplots(1, 4, figsize=(8.6, 3.0))
    axes[0].imshow(grey, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axes[0].set_title("image, in grey", fontsize=10)
    for axis, (name, kernel) in zip(axes[1:], filters):
        out = correlate(grey, kernel, padding=1)
        limit = max(abs(out).max(), 1e-9) if name != "blur" else 1
        axis.imshow(out, cmap="gray", vmin=-limit if name != "blur" else 0, vmax=limit, interpolation="nearest")
        axis.set_title(name, fontsize=10)
        shown = "\n".join(" ".join(f"{v:>2g}" if name != "blur" else "1/9" for v in row) for row in kernel)
        axis.set_xlabel(shown, fontsize=9.5, family="monospace")
    for axis in axes:
        axis.set_xticks([]), axis.set_yticks([])
        axis.grid(False)
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.tight_layout()
    photo_figure(figure)
    plt.show()


# ------------------------------------------------------------------------------------------ 2. feature maps


def _strongest(maps: np.ndarray, count: int) -> np.ndarray:
    """Indices of the `count` channels with the largest mean activation."""
    return np.argsort(maps.mean(axis=(1, 2)))[::-1][:count]


def feature_map_grids(image_uint8: np.ndarray) -> None:
    """Eight maps of the first block and eight of the last block of the real final model, for one real image."""
    early, late = layer_output(image_uint8, 2), layer_output(image_uint8, 14)
    figure = plt.figure(figsize=(8.6, 3.0))
    grid = figure.add_gridspec(2, 9, width_ratios=[2.2] + [1] * 8, wspace=0.06, hspace=0.35, left=0.02, right=0.98, top=0.93, bottom=0.02)
    axis = figure.add_subplot(grid[:, 0])
    axis.imshow(to_picture(image_uint8), interpolation="nearest")
    axis.set_title("the image", fontsize=10)
    axis.axis("off")
    for row, (maps, name) in enumerate(((early, f"first block: 8 of {len(early)} maps, {early.shape[1]} × {early.shape[2]}"),
                                        (late, f"last block: 8 of {len(late)} maps, {late.shape[1]} × {late.shape[2]}"))):
        for slot, channel in enumerate(_strongest(maps, 8)):
            axis = figure.add_subplot(grid[row, 1 + slot])
            axis.imshow(maps[channel], cmap="magma", interpolation="nearest")
            axis.axis("off")
            if slot == 0:
                axis.text(0, 1.06, name, transform=axis.transAxes, fontsize=10, va="bottom")
    photo_figure(figure)
    plt.show()


# ------------------------------------------------------------------------------------------ 3. ReLU


def relu_curve() -> None:
    """The ReLU function: negative inputs give 0, positive inputs pass unchanged."""
    x = np.linspace(-3, 3, 200)
    figure, axis = plt.subplots(figsize=(5.2, 2.8))
    axis.plot(x, np.maximum(x, 0), color=BLUE, linewidth=2.8)
    axis.axhline(0, color="#999", linewidth=0.8)
    axis.axvline(0, color="#999", linewidth=0.8)
    axis.annotate("negative in, zero out", xy=(-1.5, 0), xytext=(-2.9, 1.6), fontsize=10,
                  arrowprops=dict(arrowstyle="->", color="#555"))
    axis.annotate("positive: unchanged", xy=(2, 2), xytext=(-0.2, 2.6), fontsize=10,
                  arrowprops=dict(arrowstyle="->", color="#555"))
    axis.set(xlabel="value before ReLU", ylabel="value after ReLU")
    figure.tight_layout()
    plt.show()


def relu_before_after(image_uint8: np.ndarray, channels: tuple = (0, 1, 2)) -> None:
    """Three maps of the first convolution of the real final model before and after ReLU (blue negative, red positive)."""
    before, after = layer_output(image_uint8, 1), layer_output(image_uint8, 2)
    limit = np.abs(before[list(channels)]).max()
    figure, axes = plt.subplots(2, len(channels), figsize=(6.4, 4.4))
    for column, channel in enumerate(channels):
        for row, maps in enumerate((before, after)):
            axis = axes[row, column]
            axis.imshow(maps[channel], cmap="RdBu_r", vmin=-limit, vmax=limit, interpolation="nearest")
            axis.set_xticks([]), axis.set_yticks([])
            axis.grid(False)
            if column == 0:
                axis.set_ylabel(["before ReLU", "after ReLU"][row], fontsize=10)
            if row == 0:
                axis.set_title(f"filter {channel + 1}", fontsize=10)
    figure.tight_layout()
    photo_figure(figure)
    plt.show()


# ------------------------------------------------------------------------------------------ 4. pooling


def pooling_example() -> None:
    """A 4 x 4 array and its 2 x 2 max pooling, computed; the small shift of the strongest value changes nothing."""
    first = np.array([[1, 3, 2, 0], [4, 9, 1, 1], [0, 2, 7, 3], [1, 1, 5, 2]])
    shifted = first.copy()
    shifted[1, 1], shifted[0, 0] = 1, 9  # the strongest response moves one place, inside the same window
    palette = ["#cfe0ef", "#f9d3a9", "#d5ead9", "#f0d4d8"]
    figure, axis = plt.subplots(figsize=(8.6, 2.9))
    _clean(axis)
    axis.set_xlim(-0.2, 21.2)
    axis.set_ylim(-0.4, 5.6)
    for x0, array, title in ((0, first, "4 × 4 map"), (13.2, shifted, "same map, strongest value moved one place")):
        pooled = array.reshape(2, 2, 2, 2).max(axis=(1, 3))
        fills = [[palette[(r // 2) * 2 + c // 2] for c in range(4)] for r in range(4)]
        _grid(axis, array, x0 if x0 == 0 else x0 + 0, 5.0, fills=fills)
        _grid(axis, pooled, x0 + 5.2 if x0 == 0 else x0 + 5.2, 4.0, cell=1.0,
              fills=[[palette[r * 2 + c] for c in range(2)] for r in range(2)], fontsize=10)
        axis.text(x0, 5.25, title, fontsize=10, fontweight="bold")
        axis.annotate("", xy=(x0 + 5.0, 3.0), xytext=(x0 + 4.2, 3.0), arrowprops=dict(arrowstyle="-|>", color="#777"))
        axis.text(x0 + 5.2, 1.35, "2 × 2 result:\nmaximum of each colour", fontsize=9.5, color="#444", va="top")
    axis.text(10.0, 2.9, "→ same result", fontsize=10, color=ORANGE, fontweight="bold", ha="center")
    figure.tight_layout()
    plt.show()
    assert (first.reshape(2, 2, 2, 2).max(axis=(1, 3)) == shifted.reshape(2, 2, 2, 2).max(axis=(1, 3))).all()


# ------------------------------------------------------------------------------------------ 5. receptive field

# (kind, size, stride) of the layers of the baseline blocks; a third block is added in a later step of chapter 1
BLOCK = [("convolution", 3, 1), ("max pooling", 2, 2)]


def receptive_fields(blocks: int = 3) -> list[int]:
    """Receptive field (pixels per side) of one value after the convolution of each block, by the standard recursion.

    r grows by (size - 1) * jump at every layer, and the jump (distance in input pixels between two neighbouring
    values) is multiplied by the stride of the layer.
    """
    size, jump, result = 1, 1, []
    for _ in range(blocks):
        for kind, kernel, stride in BLOCK:
            size += (kernel - 1) * jump
            jump *= stride
            if kind == "convolution":
                result.append(size)
    return result


def receptive_field_figure(image_uint8: np.ndarray) -> None:
    """Nested squares on a real image: the part of the image seen by one value of block 1, 2 and 3 (photo figure)."""
    sizes = receptive_fields(3)
    figure, axis = plt.subplots(figsize=(4.8, 4.2))
    axis.imshow(to_picture(image_uint8), interpolation="nearest")
    centre = 15.5
    for size, colour, name in zip(sizes[::-1], (RED, ORANGE, "#ffe066"), ("block 3", "block 2", "block 1")):
        axis.add_patch(Rectangle((centre - size / 2 + (0.5 if size % 2 else 0), centre - size / 2 + (0.5 if size % 2 else 0)), size, size, fill=False,
                                 edgecolor=colour, linewidth=2.4, label=f"{name}: {size} × {size}"))
    axis.set_xticks([]), axis.set_yticks([])
    axis.grid(False)
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=10, handlelength=1.2,
                columnspacing=1.2)
    figure.tight_layout()
    photo_figure(figure)
    plt.show()


# ------------------------------------------------------------------------------------------ 6, 7. flatten and head


def baseline_parameters() -> dict:
    """Parameters per layer of the baseline network (fine labels), by arithmetic from its configuration."""
    widths, classes, size = bk.BASELINE_CONFIG["widths"], 100, 32
    counts, channels = {}, 3
    for index, width in enumerate(widths):
        counts[f"convolution {index + 1}"] = 3 * 3 * channels * width + width
        channels, size = width, size // 2
    flat = channels * size * size
    counts["dense"] = flat * 128 + 128
    counts["output"] = 128 * classes + classes
    return counts


def flatten_figure() -> None:
    """The final maps of the baseline (32 maps of 8 x 8) laid out as one row of 2,048 numbers."""
    widths = bk.BASELINE_CONFIG["widths"]
    channels, size = widths[-1], 32 // 2 ** len(widths)
    figure, axis = plt.subplots(figsize=(8.6, 2.6))
    _clean(axis)
    axis.set_xlim(0, 26)
    axis.set_ylim(-0.6, 4.6)
    for index in range(3):
        offset = index * 0.35
        axis.add_patch(Rectangle((0.3 + offset, 0.6 + offset), 3.2, 3.2, facecolor=SLAB, edgecolor=SLAB_EDGE, linewidth=1.3,
                                 zorder=index))
    axis.text(2.1, 0.0, f"{channels} maps of {size} × {size}", ha="center", fontsize=10)
    axis.annotate("", xy=(6.2, 2.2), xytext=(5.0, 2.2), arrowprops=dict(arrowstyle="-|>", color="#777"))
    axis.text(5.6, 2.7, "flatten", ha="center", fontsize=10, fontweight="bold")
    cells = 40
    for index in range(cells):
        axis.add_patch(Rectangle((6.5 + index * 0.47, 1.8), 0.47, 0.8, facecolor=NEW_FILL if index < cells else "white",
                                 edgecolor=NEW_EDGE, linewidth=0.8))
    axis.text(6.5 + cells * 0.47 / 2, 1.1, f"one row of {channels} × {size} × {size} = {channels * size * size:,} numbers"
              " (the first 40 drawn)", ha="center", fontsize=10)
    figure.tight_layout()
    plt.show()


def head_figure() -> None:
    """From the list of numbers to one score per class and then to probabilities (illustrative values)."""
    scores = np.array([2.3, 1.1, 0.2, -0.8, -1.5])
    probabilities = np.exp(scores) / np.exp(scores).sum()
    names = ["castle", "bridge", "house", "road", "sea"]
    flat = 32 * 8 * 8
    figure, axis = plt.subplots(figsize=(8.6, 2.9))
    _clean(axis)
    axis.set_xlim(0, 32)
    axis.set_ylim(-0.8, 4.6)
    boxes = [(0.2, 3.4, f"list of\n{flat:,}\nnumbers", SLAB), (9.4, 3.4, "128\nnumbers", SLAB)]
    for x, width, text, fill in boxes:
        axis.add_patch(Rectangle((x, 0.8), width, 2.8, facecolor=fill, edgecolor=SLAB_EDGE, linewidth=1.4))
        axis.text(x + width / 2, 2.2, text, ha="center", va="center", fontsize=10)
    axis.annotate("", xy=(9.2, 2.2), xytext=(3.8, 2.2), arrowprops=dict(arrowstyle="-|>", color="#777"))
    axis.text(6.5, 2.6, "dense layer", ha="center", fontsize=10, fontweight="bold")
    axis.text(6.5, 1.8, f"{flat:,} × 128\nweights", ha="center", fontsize=9.5, color="#444", va="top")
    axis.annotate("", xy=(18.4, 2.2), xytext=(13.0, 2.2), arrowprops=dict(arrowstyle="-|>", color="#777"))
    axis.text(15.7, 2.6, "output layer", ha="center", fontsize=10, fontweight="bold")
    axis.text(15.7, 1.8, "128 × K\nweights", ha="center", fontsize=9.5, color="#444", va="top")
    axis.text(19.0, 4.2, "one score per class,\nthen softmax: probabilities", fontsize=10, fontweight="bold", va="top")
    for index, (name, probability) in enumerate(zip(names, probabilities)):
        y = 2.9 - index * 0.62
        axis.text(19.0, y, name, fontsize=10, va="center")
        axis.add_patch(Rectangle((22.0, y - 0.2), 7.0 * probability, 0.4, facecolor=ORANGE if index == 0 else SLAB,
                                 edgecolor=SLAB_EDGE))
        axis.text(22.2 + 7.0 * probability, y, f"{probability:.2f}", fontsize=9.5, va="center")
    axis.text(0.2, -0.55, "illustrative values: K classes in the real network, only the largest are drawn", fontsize=9.5,
              color="#666")
    figure.tight_layout()
    plt.show()


# ------------------------------------------------------------------------------------------ the whole baseline


def annotated_baseline() -> None:
    """The baseline diagram with numbered badges: which section of the page explains which part."""
    original_show = plt.show
    plt.show = lambda *args, **kwargs: None  # `bk.network_diagram` shows its figure; the overlay is added first
    try:
        bk.network_diagram(bk.BASELINE_CONFIG, None, title="The baseline network and the sections that explain it")
    finally:
        plt.show = original_show
    figure = plt.gcf()
    axis = figure.axes[0]
    figure.set_size_inches(7.0, 3.6)
    nodes = bk._network_nodes(bk.BASELINE_CONFIG)
    x, spans = 0.0, []
    for node in nodes:  # the same layout rule as `network_diagram`
        width = 0.14 + 0.055 * np.sqrt(node["channels"]) if node["kind"] == "slab" else 0.17
        slot = max(width, 0.62)
        spans.append((x + (slot - width) / 2 + width / 2, node["tag"]))
        x += slot + 0.2
    badges = {"conv": "123", "pool": "4", "flatten": "6", "dense": "7", "output": "7"}
    top = 1.45
    for centre, tag in spans:
        key = next((k for k in badges if tag.startswith(k)), None)
        if key is None:
            continue
        text = badges[key]
        for index, character in enumerate(text):
            axis.text(centre + (index - (len(text) - 1) / 2) * 0.27, top, character, ha="center", va="center", fontsize=8,
                      fontweight="bold", color="white",
                      bbox=dict(boxstyle="circle,pad=0.22", facecolor=BLUE if character != "5" else GREEN, edgecolor="none"))
    first = next(c for c, t in spans if t.startswith("conv0.0"))
    last = next(c for c, t in spans if t.startswith("conv1.0"))  # the convolution of block 2
    axis.annotate("", xy=(last, 2.1), xytext=(first, 2.1), arrowprops=dict(arrowstyle="<->", color=GREEN, lw=1.4))
    axis.text((first + last) / 2, 2.25, "5", ha="center", va="center", fontsize=8, fontweight="bold", color="white",
              bbox=dict(boxstyle="circle,pad=0.22", facecolor=GREEN, edgecolor="none"))
    axis.set_ylim(-3.45, 2.7)
    legend = ("1 convolution   2 feature maps   3 ReLU   4 max pooling   5 receptive field (grows along the arrow)\n"
              "6 flatten   7 dense layer, the head, and the softmax output")
    axis.text(0, -2.55, legend, fontsize=8.5, color="#333", va="top")
    plt.show()
