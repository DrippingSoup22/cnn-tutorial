"""Plots: image grids, training curves of one experiment, comparison of experiments."""

import math
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from cnn_tutorial.training import LABEL_TYPES, ExperimentResult


def show_image_grid(images: np.ndarray | torch.Tensor, titles: list[str], columns: int = 8) -> Figure:
    """Draw images in a grid.

    Args:
        images: uint8 images in channels-first layout (N, 3, H, W), array or tensor.
        titles: one title per image.
        columns: images per row.

    Returns:
        The matplotlib figure.
    """
    rows = math.ceil(len(images) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(1.6 * columns, 1.8 * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, image, title in zip(axes.flat, images, titles):
        axis.imshow(np.asarray(image).transpose(1, 2, 0))
        axis.set_title(title, fontsize=8)
    figure.tight_layout()
    return figure


def _per_epoch_statistics(runs, metric: str):
    """Per-epoch mean, min and max of a metric over the runs still training at that epoch.

    Early stopping can end runs at different epochs, so later epochs average fewer runs.
    A diverged run logs NaN: it is ignored, and an epoch where every run is NaN gives NaN
    (a gap in the curve).
    """
    histories = [run.history[metric] for run in runs]
    columns = [[history[epoch] for history in histories if len(history) > epoch]
               for epoch in range(max(len(history) for history in histories))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # numpy warns about all-NaN columns
        return (np.array([np.nanmean(column) for column in columns]),
                np.array([np.nanmin(column) for column in columns]),
                np.array([np.nanmax(column) for column in columns]))


def _draw_curve(axis, runs, metric: str, label: str):
    """Draw the mean curve of a metric over runs with a shaded min-max band."""
    mean, lowest, highest = _per_epoch_statistics(runs, metric)
    epochs = np.arange(1, len(mean) + 1)
    (line,) = axis.plot(epochs, mean, label=label)
    axis.fill_between(epochs, lowest, highest, alpha=0.2, color=line.get_color())


def plot_training_curves(
    experiment_result: ExperimentResult, reference: ExperimentResult | None = None
) -> Figure:
    """Plot accuracy and loss of one experiment, for coarse and fine labels (2x2 axes).

    Each curve is the mean over seeds with a shaded min-max band. When early stopping makes
    seeds run for different numbers of epochs, each epoch averages the seeds still running.
    The titles give the final validation accuracy as mean ± sample std over seeds, or
    "(1 seed)" instead of the std when there is only one. Diverged (NaN) epochs are ignored.

    Args:
        experiment_result: The experiment to plot.
        reference: Another experiment (e.g. the one this step is compared with): its mean
            validation curves are drawn dashed in grey on the same axes, labelled with its name.

    Returns:
        The matplotlib figure.
    """
    figure, axes = plt.subplots(2, 2, figsize=(11, 8))
    for row, label_type in enumerate(LABEL_TYPES):
        runs = experiment_result.runs_for(label_type)
        mean = experiment_result.mean_validation_accuracy(label_type)
        std = experiment_result.std_validation_accuracy(label_type)
        for column, metric in enumerate(("accuracy", "loss")):
            axis = axes[row, column]
            _draw_curve(axis, runs, metric, "train")
            _draw_curve(axis, runs, f"val_{metric}", "validation")
            if reference is not None:
                reference_mean, _, _ = _per_epoch_statistics(reference.runs_for(label_type), f"val_{metric}")
                axis.plot(np.arange(1, len(reference_mean) + 1), reference_mean, linestyle="--", color="grey",
                          label=f"{reference.experiment_name} (validation)")
            title = f"{label_type} {metric}"
            if metric == "accuracy":
                spread = "(1 seed)" if np.isnan(std) else f"± {std:.3f}"
                title += f": validation {mean:.3f} {spread}"
            axis.set(title=title, xlabel="epoch", ylabel=metric)
            axis.xaxis.set_major_locator(MaxNLocator(integer=True))  # epochs are whole numbers
            axis.legend()
            axis.grid(alpha=0.3)
    figure.suptitle(experiment_result.experiment_name)
    figure.tight_layout()
    return figure


def plot_experiment_comparison(
    results: list[ExperimentResult], metric: str = "val_accuracy"
) -> Figure:
    """Plot the mean curve over seeds of several experiments, one axes per label type.

    Args:
        results: The experiments to compare.
        metric: A key of the run histories, e.g. "val_accuracy" or "val_loss".

    Returns:
        The matplotlib figure.
    """
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for axis, label_type in zip(axes, LABEL_TYPES):
        for result in results:
            _draw_curve(axis, result.runs_for(label_type), metric, result.experiment_name)
        axis.set(title=f"{label_type} {metric}", xlabel="epoch", ylabel=metric)
        axis.legend()
        axis.grid(alpha=0.3)
    figure.tight_layout()
    return figure


def plot_steps(results: list[ExperimentResult], kept: list[bool]) -> Figure:
    """Plot the final validation accuracy of each step of a chain, coarse and fine.

    Points are the mean over seeds with error bars of one sample standard deviation. Kept steps
    have filled markers, dropped steps hollow ones.

    Args:
        results: The experiments in chain order (without side experiments such as sweeps).
        kept: Whether each step was kept, same length as `results`.

    Returns:
        The matplotlib figure.
    """
    if len(results) != len(kept):
        raise ValueError(f"got {len(results)} experiments but {len(kept)} kept flags")
    positions = np.arange(len(results))
    figure, axis = plt.subplots(figsize=(max(6.0, 1.1 * len(results)), 5))
    for index, label_type in enumerate(LABEL_TYPES):
        color = f"C{index}"
        means = np.array([result.mean_validation_accuracy(label_type) for result in results])
        stds = np.nan_to_num([result.std_validation_accuracy(label_type) for result in results])
        axis.errorbar(positions, means, yerr=stds, fmt="none", capsize=3, color=color)
        axis.scatter(positions, means, facecolors=[color if keep else "none" for keep in kept],
                     edgecolors=color, zorder=3, label=label_type)
    axis.set_xticks(positions, [result.experiment_name for result in results], rotation=45, ha="right")
    axis.set(ylabel="final validation accuracy", title="Validation accuracy by step (filled: kept, hollow: dropped)")
    axis.legend()
    axis.grid(alpha=0.3)
    figure.tight_layout()
    return figure
