"""Decisions and evaluation: the keep/drop rule, the starting loss, accuracy of cached runs."""

import dataclasses
import math
from pathlib import Path
from typing import Callable

import keras
import numpy as np
from torch.utils.data import DataLoader

from cnn_tutorial.data import LabeledImageDataset
from cnn_tutorial.training import (
    DEFAULT_RUNS_DIR, LABEL_TYPES, ExperimentResult, _build_fresh_model, load_weights_for_evaluation,
    set_global_seed,
)

PREDICTION_BATCH_SIZE = 1000  # no training memory is needed, so a large batch is faster
DECIMALS = 9  # accuracies are multiples of 1/5000; rounding removes float noise, so +threshold and -threshold behave alike


@dataclasses.dataclass(frozen=True)
class Comparison:
    """The new experiment against the reference, on one label set.

    Attributes:
        difference: Mean validation accuracy of the new experiment minus the reference's.
        threshold: 2 times the pooled sample standard deviation: the smallest difference that
            counts as a real change.
        verdict: "better" if difference > threshold, "worse" if difference < -threshold,
            else "same" (meaning: not shown to differ with this many seeds).
    """

    difference: float
    threshold: float
    verdict: str


@dataclasses.dataclass(frozen=True)
class Decision:
    """Keep or drop a change.

    Attributes:
        keep: True if no label set is worse and at least one is better.
        comparisons: The `Comparison` per label type.
        reason: A short sentence with the numbers, in percentage points.
    """

    keep: bool
    comparisons: dict[str, Comparison]
    reason: str


def compare_experiments(new: ExperimentResult, reference: ExperimentResult, label_type: str) -> Comparison:
    """Compare two experiments on one label set with the fixed rule.

    difference = mean(new) - mean(reference) of the final validation accuracies over seeds;
    pooled = sqrt((s_new^2 + s_reference^2) / 2) with sample standard deviations; threshold = 2 * pooled.

    Args:
        new: The experiment with the change.
        reference: The experiment to beat.
        label_type: "coarse" or "fine".

    Returns:
        The `Comparison`.

    Raises:
        ValueError: If either experiment has fewer than 2 seeds for the label type.
    """
    spreads = []
    for result in (new, reference):
        if len(result.runs_for(label_type)) < 2:
            raise ValueError(
                f"The rule needs at least 2 seeds, but '{result.experiment_name}' has "
                f"{len(result.runs_for(label_type))} for {label_type}")
        spreads.append(result.std_validation_accuracy(label_type))
    difference = new.mean_validation_accuracy(label_type) - reference.mean_validation_accuracy(label_type)
    threshold = 2 * math.sqrt((spreads[0] ** 2 + spreads[1] ** 2) / 2)
    difference = round(difference, DECIMALS) + 0.0  # + 0.0 turns -0.0 into 0.0
    threshold = round(threshold, DECIMALS)
    verdict = "better" if difference > threshold else "worse" if difference < -threshold else "same"
    return Comparison(difference, threshold, verdict)


def decide_keep(new: ExperimentResult, reference: ExperimentResult) -> Decision:
    """Keep the change iff no label set is worse and at least one is better.

    Args:
        new: The experiment with the change.
        reference: The experiment of the current kept configuration.

    Returns:
        The `Decision`; see `compare_experiments` for the per-label-set rule.
    """
    comparisons = {label_type: compare_experiments(new, reference, label_type) for label_type in LABEL_TYPES}
    verdicts = [comparison.verdict for comparison in comparisons.values()]
    keep = "worse" not in verdicts and "better" in verdicts
    parts = [
        f"{label_type} {100 * comparison.difference:+.1f} points (threshold {100 * comparison.threshold:.1f}): "
        f"{comparison.verdict}"
        for label_type, comparison in comparisons.items()
    ]
    return Decision(keep, comparisons, "; ".join(parts) + (" → keep" if keep else " → drop"))


def untrained_loss(
    build_model: Callable[[int], keras.Model], dataset: LabeledImageDataset, loss: keras.losses.Loss | Callable,
    seed: int,
) -> float:
    """Loss of a freshly built, seeded model on one batch of a dataset (about ln K for K classes).

    Args:
        build_model: Builds a fresh model given the number of classes.
        dataset: Usually the validation dataset; its first images form the batch.
        loss: A Keras loss object or function.
        seed: Seed of the weight initialization.

    Returns:
        The mean loss over the batch.
    """
    set_global_seed(seed)
    model = _build_fresh_model(build_model, dataset.num_classes)
    images, labels = next(iter(DataLoader(dataset, batch_size=PREDICTION_BATCH_SIZE)))
    return float(keras.ops.convert_to_numpy(loss(labels, model.predict(images, verbose=0))))


def _predicted_classes(
    experiment_name: str, label_type: str, seed: int, build_model: Callable[[int], keras.Model],
    dataset: LabeledImageDataset, runs_dir: Path,
) -> np.ndarray:
    """Class with the highest predicted probability for every image of the dataset, in order."""
    model = load_weights_for_evaluation(experiment_name, label_type, seed, build_model, runs_dir)
    loader = DataLoader(dataset, batch_size=PREDICTION_BATCH_SIZE, shuffle=False, num_workers=0)
    return np.argmax(model.predict(loader, verbose=0), axis=1)


def _true_classes(dataset: LabeledImageDataset) -> np.ndarray:
    """The integer class labels of a dataset (the loader one-hot encodes them only when it serves them)."""
    return dataset.labels.numpy()


def evaluate_run(
    experiment_name: str, label_type: str, seed: int, build_model: Callable[[int], keras.Model],
    dataset: LabeledImageDataset, runs_dir: Path = DEFAULT_RUNS_DIR,
) -> float:
    """Accuracy of a cached run's saved model on a dataset.

    Only the accuracy is computed, never a loss, so experiments trained with different losses
    (smoothed or not) stay comparable.

    Args:
        experiment_name, label_type, seed: Identify the run.
        build_model: The factory the run used.
        dataset: The images to score, with the labels of `label_type`.
        runs_dir: Folder that holds all experiments.

    Returns:
        The fraction of images classified correctly.
    """
    predicted = _predicted_classes(experiment_name, label_type, seed, build_model, dataset, runs_dir)
    return float(np.mean(predicted == _true_classes(dataset)))


def _coarse_accuracy(predicted_fine: np.ndarray, coarse_label_of_fine_label, fine_dataset) -> float:
    """Accuracy of fine predictions mapped to their coarse class, against the coarse truth."""
    mapping = np.asarray(coarse_label_of_fine_label)
    return float(np.mean(mapping[predicted_fine] == mapping[_true_classes(fine_dataset)]))


def coarse_accuracy_of_fine_runs(
    experiment_result: ExperimentResult, build_model: Callable[[int], keras.Model],
    fine_dataset: LabeledImageDataset, coarse_label_of_fine_label, runs_dir: Path = DEFAULT_RUNS_DIR,
) -> list[float]:
    """Coarse accuracy of the fine models: each prediction is mapped to its superclass.

    Args:
        experiment_result: The experiment whose fine runs are scored.
        build_model: The factory the runs used.
        fine_dataset: Images with fine labels; the coarse truth is the mapping of the fine label.
        coarse_label_of_fine_label: Array or sequence giving the coarse class of each fine class.
        runs_dir: Folder that holds all experiments.

    Returns:
        One accuracy per fine run, in seed order.
    """
    return [
        _coarse_accuracy(
            _predicted_classes(run.experiment_name, "fine", run.seed, build_model, fine_dataset, runs_dir),
            coarse_label_of_fine_label, fine_dataset)
        for run in experiment_result.runs_for("fine")
    ]


def evaluate_final_model(
    experiment_result: ExperimentResult, build_model: Callable[[int], keras.Model],
    datasets_by_label_type: dict[str, dict], coarse_label_of_fine_label, runs_dir: Path = DEFAULT_RUNS_DIR,
) -> dict[str, list[float]]:
    """Test-set accuracy of every seed of an experiment.

    Args:
        experiment_result: The final experiment.
        build_model: The factory its runs used.
        datasets_by_label_type: Maps "coarse" and "fine" to the dict from `build_datasets`; the
            "test" datasets are scored.
        coarse_label_of_fine_label: The fine to coarse class mapping.
        runs_dir: Folder that holds all experiments.

    Returns:
        A dict with "coarse", "fine" and "fine_as_coarse" (the fine models scored on the coarse
        classes), each a list with one accuracy per seed.
    """
    test_sets = {label_type: datasets_by_label_type[label_type]["test"] for label_type in LABEL_TYPES}
    accuracies = {"coarse": [], "fine": [], "fine_as_coarse": []}
    for run in experiment_result.runs_for("coarse"):
        accuracies["coarse"].append(evaluate_run(
            run.experiment_name, "coarse", run.seed, build_model, test_sets["coarse"], runs_dir))
    for run in experiment_result.runs_for("fine"):
        predicted = _predicted_classes(  # once, for both scores
            run.experiment_name, "fine", run.seed, build_model, test_sets["fine"], runs_dir)
        accuracies["fine"].append(float(np.mean(predicted == _true_classes(test_sets["fine"]))))
        accuracies["fine_as_coarse"].append(_coarse_accuracy(predicted, coarse_label_of_fine_label, test_sets["fine"]))
    return accuracies
