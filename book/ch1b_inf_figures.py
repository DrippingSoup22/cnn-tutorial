"""Figures and small helpers for section 1.9 of chapter 1 (book/c1-9-after.qmd).

The flip illustration runs the saved final network of the second pass on the CPU for ONE image. Nothing is trained.
"""
import os

os.environ.setdefault("KERAS_BACKEND", "torch")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display

import bookkit as bk
from bookkit import BLUE, GREY, ORANGE

TTA_IMAGE_INDEX = 571  # a CHOSEN validation image: the network is wrong on the original and right on the mirror image and the average
FINAL_RUN = "15_trivial_augment"  # the last kept configuration: the final network of the second pass of chapter 1


# ----------------------------------------------------------------------------------- the final network, on one image


def _final_model(mean, std):
    """The final network of the second pass: 4 blocks of 2 convolutions (64, 128, 256, 512) with batch normalization."""
    import keras
    from cnn_tutorial.data import build_normalization_layer
    keras.config.set_image_data_format("channels_first")
    layers = [keras.Input((3, 32, 32)), build_normalization_layer(mean, std)]
    for width in (64, 128, 256, 512):
        for _ in range(2):
            layers += [keras.layers.Conv2D(width, 3, padding="same", use_bias=False),
                       keras.layers.BatchNormalization(axis=1), keras.layers.ReLU()]
        layers.append(keras.layers.MaxPooling2D())
    layers += [keras.layers.GlobalAveragePooling2D(), keras.layers.Dense(128, activation="relu"),
               keras.layers.Dense(100, activation="softmax")]
    return keras.Sequential(layers)


def _seed0_fine_model_and_data():
    """The saved fine-label network of seed 0, the validation images (scaled to 0-1, channels first) and their labels."""
    import torch
    from cnn_tutorial.data import compute_channel_mean_and_std, load_cifar100, split_train_validation
    cifar = load_cifar100()
    train, validation = split_train_validation(cifar.train_fine_labels, seed=0)
    mean, std = compute_channel_mean_and_std(cifar.train_images[train])
    model = _final_model(mean, std)
    model.load_weights(bk.RUNS_DIR / FINAL_RUN / "fine" / "seed_0" / "model.weights.h5")
    images = torch.from_numpy(cifar.train_images[validation]).float() / 255
    return model, images, cifar.train_fine_labels[validation], cifar


def flip_predictions(index: int = TTA_IMAGE_INDEX):
    """Image, true class and the 100 fine-class probabilities for the image, its mirror image and their average."""
    import torch
    model, images, labels, cifar = _seed0_fine_model_and_data()
    batch = images[index][None]
    original = model.predict(batch, verbose=0)[0]
    mirrored = model.predict(torch.flip(batch, dims=[3]), verbose=0)[0]
    return (images[index].numpy() * 255).round().astype(np.uint8), int(labels[index]), cifar.fine_class_names, original, mirrored


def tta_effect_on_validation() -> dict:
    """Seed 0, fine labels, all validation images: accuracy of the plain pass, the mirror pass and their average,
    and how many images the average fixes (wrong before, right after) and breaks (right before, wrong after)."""
    import torch
    model, images, labels, _ = _seed0_fine_model_and_data()

    def predict(batch):
        return np.concatenate([model.predict(batch[i:i + 500], verbose=0) for i in range(0, len(batch), 500)])

    plain, mirror = predict(images), predict(torch.flip(images, dims=[3]))
    right_plain, right_average = plain.argmax(1) == labels, ((plain + mirror) / 2).argmax(1) == labels
    return {"images": len(labels), "plain": 100 * right_plain.mean(), "mirror": 100 * (mirror.argmax(1) == labels).mean(),
            "average": 100 * right_average.mean(), "fixed": int((~right_plain & right_average).sum()),
            "broken": int((right_plain & ~right_average).sum())}


def flip_tta_example() -> None:
    """One validation image, its mirror image and the average: the top classes of each (own order), the true class in blue."""
    image, truth, names, original, mirrored = flip_predictions()
    average = (original + mirrored) / 2
    top_of = lambda probabilities: list(np.argsort(probabilities)[::-1][:3])
    figure, axes = plt.subplots(2, 3, figsize=(8.4, 4.4), gridspec_kw={"height_ratios": [1, 1.25]})
    pictures = [image.transpose(1, 2, 0), image.transpose(1, 2, 0)[:, ::-1], None]
    titles = ["the image", "its mirror image", "average of the two"]
    for column, (picture, title, probabilities) in enumerate(zip(pictures, titles, (original, mirrored, average))):
        picture_axis, bar_axis = axes[0, column], axes[1, column]
        picture_axis.axis("off")
        picture_axis.grid(False)
        if picture is not None:
            picture_axis.imshow(picture, interpolation="nearest")
        else:
            picture_axis.text(0.5, 0.5, "(p1 + p2) / 2", ha="center", va="center", fontsize=14, transform=picture_axis.transAxes)
        picture_axis.set_title(title, fontsize=10)
        top = top_of(probabilities)
        if truth not in top:
            top.append(truth)
        values = [probabilities[c] for c in top]
        colours = [BLUE if c == truth else GREY for c in top]
        bar_axis.barh(range(len(top)), values, color=colours)
        bar_axis.set_yticks(range(len(top)), [names[c].replace("_", " ") for c in top], fontsize=9)
        bar_axis.invert_yaxis()
        bar_axis.patch.set_alpha(0)
        bar_axis.grid(False)
        bar_axis.set_xlim(0, 1)
        bar_axis.set_xlabel("probability", fontsize=9)
        bar_axis.tick_params(axis="x", labelsize=8)
        for position, value in enumerate(values):
            bar_axis.text(value + 0.02, position, f"{value:.2f}", va="center", fontsize=8)
    figure.tight_layout()
    bk.photo_figure(figure)
    plt.show()


# ----------------------------------------------------------------------------------- numbers of the final CSVs


def tta_strip(final: pd.DataFrame) -> None:
    """The result of test-time augmentation on the validation images (same style as `bk.result_strip`)."""
    parts = []
    for label_type in ("coarse", "fine"):
        before, after = final.loc[f"{label_type}_without_tta"], final.loc[label_type]
        gain = after["validation_mean"] - before["validation_mean"]
        parts.append(f'<span class="metric">{label_type} labels: <b>{after["validation_mean"]:.1f}%</b> '
                     f'(<span class="gain-up">{bk.points(gain)} points</span> from {before["validation_mean"]:.1f}%)</span>')
    display(HTML('<div class="result-strip">' + "".join(parts) + bk.verdict_label(True) + "</div>"))


def ensemble_strip(final: pd.DataFrame) -> None:
    """The ensemble of the three seeds against a single network, both with the mirror average (validation)."""
    parts = []
    for label_type in ("coarse", "fine"):
        single, ensemble = final.loc[label_type], final.loc[f"{label_type}_ensemble"]
        gain = ensemble["validation_mean"] - single["validation_mean"]
        parts.append(f'<span class="metric">{label_type} labels: <b>{ensemble["validation_mean"]:.1f}%</b> '
                     f'(<span class="gain-up">{bk.points(gain)} points</span> over a single network)</span>')
    display(HTML('<div class="result-strip">' + "".join(parts) +
                 '<span class="metric"><span class="verdict verdict-start">Extra</span></span></div>'))


def prediction_ladder(final: pd.DataFrame) -> None:
    """Validation accuracy of one network, with the mirror average, and of the ensemble, for both label sets."""
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.2))
    labels = ["single\nnetwork", "+ mirror\naverage", "+ 3 seeds\naveraged"]
    for axis, label_type in zip(axes, ("coarse", "fine")):
        values = [final.loc[f"{label_type}_without_tta", "validation_mean"], final.loc[label_type, "validation_mean"],
                  final.loc[f"{label_type}_ensemble", "validation_mean"]]
        bars = axis.bar(range(3), values, color=[GREY, BLUE, ORANGE], width=0.6)
        for bar, value in zip(bars, values):
            axis.text(bar.get_x() + bar.get_width() / 2, value + 0.1, f"{value:.1f}", ha="center", fontsize=9)
        axis.set_xticks(range(3), labels, fontsize=9)
        axis.set_ylim(min(values) - 2, max(values) + 1.2)  # truncated axis: the page says so
        axis.set_title(f"{label_type} labels", fontsize=10)
        axis.set_ylabel("validation accuracy (%)" if label_type == "coarse" else "", fontsize=9)
    figure.tight_layout()
    plt.show()


def final_scores_table(final: pd.DataFrame) -> None:
    """Validation and test accuracy of the final model, with and without the mirror average, and of the ensemble."""
    def cell(row, column, spread):
        value = row[column]
        if pd.isna(value):
            return "not measured"
        std = row[spread]
        return f"{value:.1f} ± {std:.1f} %" if not pd.isna(std) else f"{value:.1f} %"

    names = [("coarse_without_tta", "coarse labels, single network, no mirror average"),
             ("coarse", "coarse labels, single network, mirror average"),
             ("coarse_ensemble", "coarse labels, ensemble of 3 seeds"),
             ("fine_without_tta", "fine labels, single network, no mirror average"),
             ("fine", "fine labels, single network, mirror average"),
             ("fine_ensemble", "fine labels, ensemble of 3 seeds"),
             ("fine_as_coarse", "100-class network, asked the 20-class question")]
    lines = ["| model | validation | test |", "|---|---|---|"]
    for key, name in names:
        row = final.loc[key]
        lines.append(f"| {name} | {cell(row, 'validation_mean', 'validation_std')} | {cell(row, 'test_mean', 'test_std')} |")
    from IPython.display import Markdown
    display(Markdown("\n".join(lines)))


def gains_by_part(summary: pd.DataFrame) -> None:
    """Validation gain of each part of the pipeline, summed over the kept steps, for both label sets."""
    parts = [("gain_network", "network"), ("gain_optimization", "optimization"), ("gain_data", "input data"),
             ("gain_prediction", "prediction")]
    figure, axes = plt.subplots(1, 2, figsize=(8.4, 3.0), sharey=True)
    for axis, label_type in zip(axes, ("coarse", "fine")):
        values = [summary.loc[key, label_type] for key, _ in parts]
        bars = axis.barh(range(4), values, color=[BLUE, BLUE, BLUE, ORANGE])
        for bar, value in zip(bars, values):
            axis.text(value + 0.15, bar.get_y() + bar.get_height() / 2, f"+{value:.1f}", va="center", fontsize=9)
        axis.set_yticks(range(4), [name for _, name in parts], fontsize=9)
        axis.invert_yaxis()
        axis.set_xlim(0, max(values) * 1.18)
        axis.set_title(f"{label_type} labels", fontsize=10)
        axis.set_xlabel("validation gain (points)", fontsize=9)
    figure.tight_layout()
    plt.show()
